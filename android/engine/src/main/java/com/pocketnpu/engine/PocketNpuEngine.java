package com.pocketnpu.engine;

import android.content.Context;
import android.net.Uri;
import android.os.ParcelFileDescriptor;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.File;
import java.io.IOException;
import java.text.SimpleDateFormat;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Date;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Consumer;

/**
 * Decoupled PocketNPU Engine controller.
 * Owns native JNI workers, SAF descriptors, local model storage discovery, inspection,
 * hardware probes, benchmark runs, and local API serving without depending on any UI classes.
 */
public final class PocketNpuEngine {
    public interface ResultCallback<T> {
        void onComplete(T value, String error);
    }

    private static final int MAX_LOG_LINES = 200;

    private final Context appContext;
    private final String appFilesDir;
    private final ExecutorService sessionWorker = Executors.newSingleThreadExecutor(r -> new Thread(r, "pnpu-session"));
    private final ExecutorService bgWorker = Executors.newFixedThreadPool(2, r -> new Thread(r, "pnpu-bg"));
    private final ArrayDeque<String> logBuffer = new ArrayDeque<>();
    private final LocalOpenAiServer httpServer;

    private volatile ManagedSession activeSession;
    private volatile BundleSpec activeSpec;
    private volatile BundleInspectResult activeInspect;
    private volatile EngineTurnResult lastTurnResult;
    private volatile HardwareDiagnostics lastHardware;

    public PocketNpuEngine(Context context) {
        this.appContext = context.getApplicationContext();
        this.appFilesDir = this.appContext.getFilesDir().getAbsolutePath();
        this.httpServer = new LocalOpenAiServer(this);
        log("Engine initialized (" + nativeVersionSafe() + ")");
    }

    public String nativeVersionSafe() {
        try {
            return PocketNpuNative.version();
        } catch (Throwable t) {
            return "pocketnpu (unavailable: " + t.getMessage() + ")";
        }
    }

    public LocalOpenAiServer server() {
        return httpServer;
    }

    public Context context() {
        return appContext;
    }

    public String appFilesDir() {
        return appFilesDir;
    }

    public synchronized void log(String line) {
        String ts = new SimpleDateFormat("HH:mm:ss", Locale.US).format(new Date());
        logBuffer.addFirst(ts + " · " + line);
        while (logBuffer.size() > MAX_LOG_LINES) logBuffer.removeLast();
    }

    public synchronized List<String> getLogs() {
        return new ArrayList<>(logBuffer);
    }

    public BundleSpec activeSpec() {
        return activeSpec;
    }

    public BundleInspectResult activeInspect() {
        return activeInspect;
    }

    public EngineTurnResult lastTurnResult() {
        return lastTurnResult;
    }

    public HardwareDiagnostics lastHardware() {
        return lastHardware;
    }

    public OperatingProfile activeProfile() {
        BundleSpec sp = activeSpec;
        return sp == null ? OperatingProfile.BALANCED : sp.profile;
    }

    public String activeModelLabel() {
        BundleInspectResult ins = activeInspect;
        if (ins != null && ins.modelName != null && !ins.modelName.isEmpty()) return ins.modelName;
        BundleSpec sp = activeSpec;
        return sp != null ? sp.displayName : "No model loaded";
    }

    public boolean isSessionReady() {
        ManagedSession s = activeSession;
        return s != null && s.ready && !s.closed.get();
    }

    public boolean isSessionBusy() {
        ManagedSession s = activeSession;
        return s != null && s.turnInFlight.get() && !s.closed.get();
    }

    public void probeHardwareAsync(ResultCallback<HardwareDiagnostics> cb) {
        bgWorker.execute(() -> {
            try {
                String raw = PocketNpuNative.hwReportBundle(appFilesDir);
                HardwareDiagnostics hw = HardwareDiagnostics.fromNativeBundle(raw);
                lastHardware = hw;
                cb.onComplete(hw, null);
            } catch (Throwable t) {
                cb.onComplete(null, t.getMessage());
            }
        });
    }

    public void runQuantBenchAsync(ResultCallback<String> cb) {
        bgWorker.execute(() -> {
            try {
                String raw = PocketNpuNative.quantBenchBundle(120, 150, appFilesDir);
                JSONObject obj = new JSONObject(raw);
                if (obj.has("error")) cb.onComplete(null, obj.getString("error"));
                else cb.onComplete(obj.optString("text", raw), null);
            } catch (Throwable t) {
                cb.onComplete(null, t.getMessage());
            }
        });
    }

    public void runVulkanBenchAsync(ResultCallback<String> cb) {
        bgWorker.execute(() -> {
            try {
                String raw = PocketNpuNative.vulkanBenchBundle();
                JSONObject obj = new JSONObject(raw);
                if (obj.has("error")) cb.onComplete(null, obj.getString("error"));
                else cb.onComplete(obj.optString("text", raw), null);
            } catch (Throwable t) {
                cb.onComplete(null, t.getMessage());
            }
        });
    }

    public void inspectBundleAsync(BundleSpec spec, ResultCallback<BundleInspectResult> cb) {
        bgWorker.execute(() -> {
            ArrayList<ParcelFileDescriptor> openFds = new ArrayList<>();
            try {
                String specJson = buildNativeSpecJson(spec, openFds);
                String raw = PocketNpuNative.inspectBundle(specJson, spec.profile.wireName, appFilesDir);
                BundleInspectResult parsed = BundleInspectResult.fromJson(raw);
                if (parsed.hasError()) {
                    log("Inspect failed (" + spec.displayName + "): " + parsed.error);
                    cb.onComplete(parsed, parsed.error);
                } else {
                    log("Inspected bundle " + parsed.modelName + " (" + parsed.primaryArch + ", "
                        + parsed.totalTensorsIndexed + " tensors)");
                    cb.onComplete(parsed, null);
                }
            } catch (Throwable t) {
                cb.onComplete(null, t.getMessage());
            } finally {
                closeFds(openFds);
            }
        });
    }

    public void stageSourcesToInternalAsync(BundleSpec spec, ResultCallback<BundleSpec> cb) {
        bgWorker.execute(() -> {
            try {
                ArrayList<BundleSource> staged = new ArrayList<>(spec.sources.size());
                for (BundleSource s : spec.sources) {
                    if (s.isSafUri()) {
                        File dst = StorageInspector.copySafUriToInternal(
                            appContext, Uri.parse(s.uriString), s.name);
                        staged.add(BundleSource.withExplicitRole(
                            BundleSource.fromFilePath(dst.getAbsolutePath(), dst.getName(), dst.length()),
                            s.roleHint));
                        log("Staged " + dst.getName() + " to internal flash (" + StorageInspector.formatBytes(dst.length()) + ")");
                    } else {
                        staged.add(s);
                    }
                }
                BundleSpec out = new BundleSpec(
                    spec.id, spec.displayName, staged, spec.profile, spec.mtpPolicy,
                    spec.cacheDir, spec.kvOverride, spec.contextLenOverride,
                    spec.allowRemoteStreaming, true
                );
                cb.onComplete(out, null);
            } catch (Throwable t) {
                cb.onComplete(null, t.getMessage());
            }
        });
    }

    /** Scan readable app-internal & app-external model directories and group multi-component bundles. */
    public List<BundleSpec> discoverLocalBundles() {
        ArrayList<File> ggufs = new ArrayList<>();
        ArrayList<File> expStores = new ArrayList<>();
        collectModelFiles(StorageInspector.internalModelsDir(appContext), ggufs, expStores);
        File ext = StorageInspector.externalModelsDir(appContext);
        if (ext != null) collectModelFiles(ext, ggufs, expStores);
        collectModelFiles(new File("/sdcard/Download/models"), ggufs, expStores);
        collectModelFiles(new File("/sdcard/Download"), ggufs, expStores);

        // Group files inside the same parent dir sharing model stem or primary shard, preserving standalone GGUFs.
        LinkedHashMap<String, ArrayList<File>> grouped = new LinkedHashMap<>();
        File sharedMmproj = null;
        File sharedMtp = null;
        for (File f : ggufs) {
            String lower = f.getName().toLowerCase(Locale.ROOT);
            if (lower.startsWith("mmproj")) sharedMmproj = f;
            else if (lower.startsWith("mtp-")) sharedMtp = f;
        }
        for (File f : ggufs) {
            String lower = f.getName().toLowerCase(Locale.ROOT);
            if (lower.startsWith("mmproj") || lower.startsWith("mtp-")) continue;
            if (lower.contains("-0000") && lower.contains("-of-") && !lower.contains("-00001-of-")) {
                continue; // Secondary shard will be auto-discovered by engine or sibling grouping
            }
            String parentKey = f.getParent() + "/" + stripShardSuffix(f.getName());
            ArrayList<File> list = grouped.computeIfAbsent(parentKey, k -> new ArrayList<>());
            list.add(f);
            // Attach secondary split shards in same dir
            String prefix = stripShardSuffix(f.getName()).toLowerCase(Locale.ROOT);
            for (File sib : ggufs) {
                if (sib == f || !sib.getParent().equals(f.getParent())) continue;
                String sLower = sib.getName().toLowerCase(Locale.ROOT);
                if (sLower.startsWith(prefix) && sLower.contains("-of-") && !list.contains(sib)) {
                    list.add(sib);
                }
            }
            if (prefix.contains("qwen4")) {
                if (sharedMmproj != null && !list.contains(sharedMmproj)) list.add(sharedMmproj);
                if (sharedMtp != null && !list.contains(sharedMtp)) list.add(sharedMtp);
            }
        }

        // If orphan aux components exist without a primary in the folder, show a dedicated entry for inspection visibility.
        if (grouped.isEmpty() && (sharedMmproj != null || sharedMtp != null)) {
            ArrayList<File> aux = new ArrayList<>();
            if (sharedMmproj != null) aux.add(sharedMmproj);
            if (sharedMtp != null) aux.add(sharedMtp);
            grouped.put("auxiliary/qwen4_components", aux);
        }

        ArrayList<BundleSpec> specs = new ArrayList<>();
        String cache = StorageInspector.cacheDir(appContext).getAbsolutePath();
        for (ArrayList<File> files : grouped.values()) {
            ArrayList<BundleSource> srcs = new ArrayList<>();
            for (File f : files) {
                srcs.add(BundleSource.fromFilePath(f.getAbsolutePath(), f.getName(), f.length()));
            }
            for (File exp : expStores) {
                if (exp.getParent().equals(files.get(0).getParent())) {
                    srcs.add(BundleSource.fromFilePath(exp.getAbsolutePath(), exp.getName(), exp.length()));
                }
            }
            String label = files.get(0).getName();
            if (files.size() > 1) label += " + " + (files.size() - 1) + " components";
            specs.add(new BundleSpec(
                "local:" + files.get(0).getAbsolutePath(),
                label,
                srcs,
                OperatingProfile.BALANCED,
                MtpPolicy.AUTO,
                cache,
                "",
                0,
                false,
                true
            ));
        }
        return specs;
    }

    public synchronized void openSession(BundleSpec spec, EngineCallbacks callbacks) {
        closeSession();
        activeSpec = spec;
        activeInspect = null;
        ManagedSession next = new ManagedSession(spec, callbacks);
        activeSession = next;
        callbacks.onSessionState(EngineCallbacks.SessionState.INSPECTING,
            "Inspecting " + spec.displayName + " (" + spec.profile.title + ")…");
        sessionWorker.execute(next::run);
    }

    public synchronized void closeSession() {
        ManagedSession s = activeSession;
        activeSession = null;
        if (s != null) s.close();
    }

    public boolean submitTurn(EngineTurnRequest req) {
        ManagedSession s = activeSession;
        if (s == null || !s.ready || s.closed.get()) return false;
        return s.offerTurn(req, null);
    }

    public EngineTurnResult executeBlockingTurn(EngineTurnRequest req) {
        return executeBlockingTurnWithTokens(req, null);
    }

    public EngineTurnResult executeBlockingTurnWithTokens(EngineTurnRequest req, Consumer<String> onToken) {
        ManagedSession s = activeSession;
        if (s == null || !s.ready || s.closed.get()) {
            return EngineTurnResult.fromNativePayload("{\"error\":\"Engine session not ready\"}");
        }
        CountDownLatch latch = new CountDownLatch(1);
        AtomicReference<EngineTurnResult> resRef = new AtomicReference<>();
        BlockingListener listener = new BlockingListener(onToken, r -> {
            resRef.set(r);
            latch.countDown();
        });
        if (!s.offerTurn(req, listener)) {
            return EngineTurnResult.fromNativePayload("{\"error\":\"Engine busy with another request\"}");
        }
        try {
            latch.await();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            s.cancelled.set(true);
            return EngineTurnResult.fromNativePayload("{\"error\":\"Interrupted waiting for turn\"}");
        }
        EngineTurnResult res = resRef.get();
        return res != null ? res : EngineTurnResult.fromNativePayload("{\"error\":\"No turn output\"}");
    }

    public void stopGeneration() {
        ManagedSession s = activeSession;
        if (s != null) {
            s.cancelled.set(true);
            s.callbacks.onSessionState(EngineCallbacks.SessionState.STOPPING, "Stopping generation…");
        }
    }

    public void requestLowMemoryTrim() {
        ManagedSession s = activeSession;
        if (s != null) s.pendingTrim.set(true);
        log("Scheduled low-memory cache trim before next turn");
    }

    public void shutdown() {
        httpServer.stop();
        closeSession();
        sessionWorker.shutdownNow();
        bgWorker.shutdownNow();
    }

    private String buildNativeSpecJson(BundleSpec spec, List<ParcelFileDescriptor> openFds)
        throws IOException, JSONException {
        JSONArray fdArr = new JSONArray();
        JSONArray pathArr = new JSONArray();
        String mmprojPath = null;
        String mtpPath = null;
        String plePath = null;
        String expStorePath = null;

        for (BundleSource src : spec.sources) {
            if (src.roleHint == BundleSource.RoleHint.EXP_STORE && !src.filePath.isEmpty()) {
                expStorePath = src.filePath;
                continue;
            }
            if (src.isSafUri()) {
                ParcelFileDescriptor pfd = appContext.getContentResolver()
                    .openFileDescriptor(Uri.parse(src.uriString), "r");
                if (pfd == null) {
                    throw new IOException("Cannot open SAF descriptor: " + src.name);
                }
                openFds.add(pfd);
                fdArr.put(new JSONObject().put("name", src.name).put("fd", pfd.getFd()));
            } else if (!src.filePath.isEmpty()) {
                if (src.roleHint == BundleSource.RoleHint.MMPROJ) mmprojPath = src.filePath;
                else if (src.roleHint == BundleSource.RoleHint.MTP) mtpPath = src.filePath;
                else if (src.roleHint == BundleSource.RoleHint.PLE) plePath = src.filePath;
                else pathArr.put(src.filePath);
            }
        }
        JSONObject obj = new JSONObject()
            .put("fds", fdArr)
            .put("paths", pathArr)
            .put("cache_dir", spec.cacheDir.isEmpty() ? StorageInspector.cacheDir(appContext).getAbsolutePath() : spec.cacheDir)
            .put("discover_siblings", spec.discoverSiblings)
            .put("offline_only", spec.profile == OperatingProfile.OFFLINE_ONLY)
            .put("mtp_policy", spec.mtpPolicy.wireName);
        if (mmprojPath != null) obj.put("mmproj_path", mmprojPath);
        if (mtpPath != null) obj.put("mtp_path", mtpPath);
        if (plePath != null) obj.put("ple_path", plePath);
        if (expStorePath != null) obj.put("exp_store_path", expStorePath);
        if (!spec.kvOverride.isEmpty()) obj.put("kv_dtype", spec.kvOverride);
        if (spec.contextLenOverride >= 16) obj.put("context_len", spec.contextLenOverride);
        if (spec.allowRemoteStreaming) obj.put("allow_remote_streaming", true);
        return obj.toString();
    }

    private static void closeFds(List<ParcelFileDescriptor> fds) {
        for (ParcelFileDescriptor pfd : fds) {
            try { pfd.close(); } catch (IOException ignored) {}
        }
    }

    private static void collectModelFiles(File dir, List<File> ggufs, List<File> expStores) {
        if (dir == null || !dir.isDirectory() || !dir.canRead()) return;
        File[] list = dir.listFiles();
        if (list == null) return;
        for (File f : list) {
            if (f.isDirectory()) {
                collectModelFiles(f, ggufs, expStores);
            } else if (f.isFile() && f.canRead()) {
                String n = f.getName().toLowerCase(Locale.ROOT);
                if (n.endsWith(".gguf")) ggufs.add(f);
                else if (n.endsWith(".pnpu-exp")) expStores.add(f);
            }
        }
    }

    private static String stripShardSuffix(String name) {
        int idx = name.toLowerCase(Locale.ROOT).indexOf("-00001-of-");
        if (idx > 0) return name.substring(0, idx);
        return name;
    }

    private static final class BlockingListener {
        final Consumer<String> onToken;
        final Consumer<EngineTurnResult> onDone;
        BlockingListener(Consumer<String> onToken, Consumer<EngineTurnResult> onDone) {
            this.onToken = onToken;
            this.onDone = onDone;
        }
    }

    private final class ManagedSession implements PocketNpuNative.ChatCallbacks {
        final BundleSpec spec;
        final EngineCallbacks callbacks;
        final AtomicBoolean closed = new AtomicBoolean(false);
        final AtomicBoolean cancelled = new AtomicBoolean(false);
        final AtomicBoolean turnInFlight = new AtomicBoolean(false);
        final AtomicBoolean pendingTrim = new AtomicBoolean(false);
        final ArrayBlockingQueue<String> requests = new ArrayBlockingQueue<>(1);
        volatile boolean ready = false;
        volatile byte[] pendingImagePacket;
        volatile BlockingListener activeBlocking;

        ManagedSession(BundleSpec spec, EngineCallbacks callbacks) {
            this.spec = spec;
            this.callbacks = callbacks;
        }

        synchronized boolean offerTurn(EngineTurnRequest req, BlockingListener blocking) {
            if (closed.get() || !ready || turnInFlight.get()) return false;
            try {
                EngineTurnRequest effective = pendingTrim.getAndSet(false)
                    ? new EngineTurnRequest(req.messagesJson, req.imagePacket, req.resetConversation,
                        req.contextLen, req.maxTokens, req.toolPlan, true, req.enableThinking)
                    : req;
                String json = effective.toNativeRequestJson();
                cancelled.set(false);
                pendingImagePacket = effective.imagePacket;
                activeBlocking = blocking;
                turnInFlight.set(true);
                if (!requests.offer(json)) {
                    turnInFlight.set(false);
                    activeBlocking = null;
                    return false;
                }
                if (blocking == null) {
                    callbacks.onSessionState(EngineCallbacks.SessionState.GENERATING, "Generating…");
                }
                return true;
            } catch (JSONException e) {
                turnInFlight.set(false);
                callbacks.onError("Invalid request: " + e.getMessage());
                return false;
            }
        }

        void close() {
            closed.set(true);
            cancelled.set(true);
            pendingImagePacket = null;
            BlockingListener b = activeBlocking;
            activeBlocking = null;
            if (b != null) {
                b.onDone.accept(EngineTurnResult.fromNativePayload("{\"error\":\"Session closed\"}"));
            }
            requests.clear();
            requests.offer("");
        }

        void run() {
            if (closed.get()) return;
            ArrayList<ParcelFileDescriptor> openFds = new ArrayList<>();
            try {
                String specJson = buildNativeSpecJson(spec, openFds);
                String inspectRaw = PocketNpuNative.inspectBundle(specJson, spec.profile.wireName, appFilesDir);
                BundleInspectResult inspect = BundleInspectResult.fromJson(inspectRaw);
                if (closed.get()) return;
                activeInspect = inspect;
                callbacks.onBundleInspected(inspect);
                if (inspect.hasError()) {
                    log("Bundle rejected: " + inspect.error);
                    callbacks.onSessionState(EngineCallbacks.SessionState.ERROR, inspect.error);
                    callbacks.onError(inspect.error);
                    return;
                }

                callbacks.onSessionState(EngineCallbacks.SessionState.LOADING,
                    "Loading " + inspect.modelName + " (" + inspect.memoryMode + ")…");
                log("Opening " + inspect.modelName + " [" + inspect.primaryArch + "] mode=" + inspect.memoryMode);
                String failure = PocketNpuNative.runBundleChatSession(
                    specJson, spec.profile.wireName, appFilesDir, this);
                if (failure != null && !closed.get()) {
                    log("Engine session stopped: " + failure);
                    ready = false;
                    turnInFlight.set(false);
                    BlockingListener b = activeBlocking;
                    activeBlocking = null;
                    if (b != null) b.onDone.accept(EngineTurnResult.fromNativePayload(
                        "{\"error\":" + JSONObject.quote(failure) + "}"));
                    callbacks.onSessionState(EngineCallbacks.SessionState.ERROR, failure);
                    callbacks.onError(failure);
                }
            } catch (Throwable t) {
                if (!closed.get()) {
                    String msg = t.getMessage() == null ? "Could not start engine session." : t.getMessage();
                    log("Session failure: " + msg);
                    callbacks.onSessionState(EngineCallbacks.SessionState.ERROR, msg);
                    callbacks.onError(msg);
                }
            } finally {
                closeFds(openFds);
            }
        }

        @Override
        public String nextRequest() {
            try {
                String next = requests.take();
                return closed.get() || next.isEmpty() ? null : next;
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return null;
            }
        }

        @Override
        public byte[] nextImagePacket() {
            byte[] pkt = pendingImagePacket;
            pendingImagePacket = null;
            return pkt;
        }

        @Override
        public void onReady() {
            if (closed.get()) return;
            ready = true;
            log("Engine ready: " + activeModelLabel());
            callbacks.onSessionState(EngineCallbacks.SessionState.READY, "");
        }

        @Override
        public void onToken(String piece) {
            if (closed.get()) return;
            BlockingListener b = activeBlocking;
            if (b != null) {
                if (b.onToken != null) b.onToken.accept(piece);
            } else {
                callbacks.onToken(piece);
            }
        }

        @Override
        public void onResult(String payload) {
            turnInFlight.set(false);
            EngineTurnResult res = EngineTurnResult.fromNativePayload(payload);
            lastTurnResult = res;
            if (!res.hasError()) {
                log(String.format(Locale.US,
                    "Turn complete: %d tok @ %.1f t/s (hit=%.0f%% io=%.1f MiB)",
                    res.generatedTokens, res.decodeTps, res.expertHitPercent(),
                    res.storageBytesRead / (1024.0 * 1024.0)));
            } else {
                log("Turn error: " + res.error);
            }
            BlockingListener b = activeBlocking;
            activeBlocking = null;
            if (b != null) {
                b.onDone.accept(res);
                return;
            }
            if (!closed.get()) {
                callbacks.onSessionState(EngineCallbacks.SessionState.READY, "");
                callbacks.onTurnComplete(res);
            }
        }

        @Override
        public boolean isCancelled() {
            return cancelled.get() || closed.get();
        }
    }
}
