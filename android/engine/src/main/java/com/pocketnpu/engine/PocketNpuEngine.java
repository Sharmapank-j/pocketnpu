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
                String primaryPath = null;
                String primaryName = null;
                for (BundleSource s : staged) {
                    if (!s.filePath.isEmpty()
                            && s.roleHint != BundleSource.RoleHint.MMPROJ
                            && s.roleHint != BundleSource.RoleHint.MTP
                            && s.roleHint != BundleSource.RoleHint.PLE
                            && s.roleHint != BundleSource.RoleHint.EXP_STORE) {
                        primaryPath = s.filePath;
                        primaryName = s.name;
                        break;
                    }
                }
                String nextId = primaryPath != null ? ("local:" + primaryPath) : spec.id;
                String nextName = primaryName != null
                    ? (staged.size() > 1 ? primaryName + " + " + (staged.size() - 1) + " components" : primaryName)
                    : spec.displayName;
                BundleSpec out = new BundleSpec(
                    nextId, nextName, staged, spec.profile, spec.mtpPolicy,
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
        java.util.HashSet<String> seenPaths = new java.util.HashSet<>();
        collectModelFiles(StorageInspector.internalModelsDir(appContext), ggufs, expStores, seenPaths);
        File ext = StorageInspector.externalModelsDir(appContext);
        if (ext != null) collectModelFiles(ext, ggufs, expStores, seenPaths);
        collectModelFiles(new File("/sdcard/Download/models"), ggufs, expStores, seenPaths);
        collectModelFiles(new File("/sdcard/Download"), ggufs, expStores, seenPaths);

        // Group files inside the same parent dir sharing model stem or primary shard, preserving standalone GGUFs.
        LinkedHashMap<String, ArrayList<File>> byDir = new LinkedHashMap<>();
        for (File f : ggufs) {
            String dir = f.getParent() == null ? "" : f.getParent();
            byDir.computeIfAbsent(dir, k -> new ArrayList<>()).add(f);
        }

        LinkedHashMap<String, ArrayList<File>> grouped = new LinkedHashMap<>();
        for (ArrayList<File> dirFiles : byDir.values()) {
            ArrayList<File> mmprojs = new ArrayList<>();
            ArrayList<File> mtps = new ArrayList<>();
            ArrayList<File> ples = new ArrayList<>();
            ArrayList<File> primaries = new ArrayList<>();
            for (File f : dirFiles) {
                String lower = f.getName().toLowerCase(Locale.ROOT);
                if (lower.startsWith("mmproj")) {
                    mmprojs.add(f);
                } else if (lower.startsWith("mtp-")) {
                    mtps.add(f);
                } else if (lower.startsWith("ple-")) {
                    ples.add(f);
                } else {
                    primaries.add(f);
                }
            }

            if (primaries.isEmpty()) {
                ArrayList<File> aux = new ArrayList<>();
                aux.addAll(mmprojs);
                aux.addAll(mtps);
                aux.addAll(ples);
                if (!aux.isEmpty()) {
                    grouped.put("auxiliary/" + aux.get(0).getParent() + "/" + aux.get(0).getName(), aux);
                }
                continue;
            }

            LinkedHashMap<String, ArrayList<File>> dirGroups = new LinkedHashMap<>();
            for (File f : primaries) {
                String lower = f.getName().toLowerCase(Locale.ROOT);
                if (lower.contains("-0000") && lower.contains("-of-") && !lower.contains("-00001-of-")) {
                    continue; // Secondary shard added to the matching -00001 group below.
                }
                String stem = stripShardSuffix(f.getName());
                String key = f.getParent() + "/" + stem;
                ArrayList<File> list = dirGroups.computeIfAbsent(key, k -> new ArrayList<>());
                list.add(f);
                String prefix = stem.toLowerCase(Locale.ROOT);
                for (File sib : primaries) {
                    if (sib == f) continue;
                    String sLower = sib.getName().toLowerCase(Locale.ROOT);
                    if (sLower.startsWith(prefix) && sLower.contains("-of-") && !list.contains(sib)) {
                        list.add(sib);
                    }
                }
            }

            // Fallback in case a secondary shard exists without shard 00001.
            if (dirGroups.isEmpty()) {
                for (File f : primaries) {
                    String stem = stripShardSuffix(f.getName());
                    dirGroups.computeIfAbsent(f.getParent() + "/" + stem, k -> new ArrayList<>()).add(f);
                }
            }

            boolean singleModelInDir = dirGroups.size() == 1;
            File parentDir = primaries.get(0).getParentFile();
            String dirNameLower = parentDir == null ? "" : parentDir.getName().toLowerCase(Locale.ROOT);
            boolean sharedFlatDir = dirNameLower.equals("download")
                || dirNameLower.equals("downloads")
                || dirNameLower.equals("models")
                || dirNameLower.equals("files");

            for (ArrayList<File> list : dirGroups.values()) {
                String primaryLower = stripShardSuffix(list.get(0).getName()).toLowerCase(Locale.ROOT);
                attachMatchingCompanions(list, mmprojs, primaryLower, singleModelInDir, !sharedFlatDir);
                attachMatchingCompanions(list, mtps, primaryLower, singleModelInDir, !sharedFlatDir);
                attachMatchingCompanions(list, ples, primaryLower, singleModelInDir, !sharedFlatDir);
                grouped.put(list.get(0).getAbsolutePath(), list);
            }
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

    private static void attachMatchingCompanions(
        ArrayList<File> dst,
        ArrayList<File> candidates,
        String primaryLower,
        boolean singleModelInDir,
        boolean dedicatedFolder
    ) {
        if (candidates.isEmpty()) return;
        ArrayList<File> matched = new ArrayList<>();
        String pBase = stripQuantTag(primaryLower);
        for (File c : candidates) {
            String cBase = stripQuantTag(stripCompanionPrefix(c.getName().toLowerCase(Locale.ROOT)));
            if (!cBase.isEmpty() && (pBase.equals(cBase) || pBase.startsWith(cBase) || cBase.startsWith(pBase))) {
                matched.add(c);
            }
        }
        ArrayList<File> chosen = !matched.isEmpty()
            ? matched
            : ((singleModelInDir || dedicatedFolder) ? candidates : new ArrayList<>());
        for (File c : chosen) {
            if (!dst.contains(c)) dst.add(c);
        }
    }

    private static String stripCompanionPrefix(String lowerName) {
        String s = lowerName.endsWith(".gguf") ? lowerName.substring(0, lowerName.length() - 5) : lowerName;
        for (String p : new String[]{"mmproj-", "mmproj_", "mtp-", "mtp_", "ple-", "ple_"}) {
            if (s.startsWith(p)) {
                s = s.substring(p.length());
                break;
            }
        }
        if (s.equals("mmproj") || s.equals("mtp") || s.equals("ple")) return "";
        return s;
    }

    private static String stripQuantTag(String s) {
        if (s.endsWith(".gguf")) s = s.substring(0, s.length() - 5);
        int dash = s.lastIndexOf('-');
        if (dash >= 0) {
            String tail = s.substring(dash + 1);
            if (tail.startsWith("q") || tail.startsWith("iq") || tail.equals("f16") || tail.equals("f32") || tail.equals("bf16")) {
                return s.substring(0, dash);
            }
        }
        return s;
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

    public synchronized void unloadModel(EngineCallbacks callbacks) {
        closeSession();
        activeSpec = null;
        activeInspect = null;
        lastTurnResult = null;
        log("Model unloaded");
        if (callbacks != null) {
            callbacks.onSessionState(EngineCallbacks.SessionState.IDLE, "");
        }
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
                if (src.roleHint == BundleSource.RoleHint.EXP_STORE) {
                    expStorePath = "/proc/self/fd/" + pfd.getFd();
                } else {
                    fdArr.put(new JSONObject().put("name", src.name).put("fd", pfd.getFd()));
                }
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

    private static void collectModelFiles(
        File dir,
        List<File> ggufs,
        List<File> expStores,
        java.util.Set<String> seenPaths
    ) {
        if (dir == null || !dir.isDirectory() || !dir.canRead()) return;
        File[] list = dir.listFiles();
        if (list == null) return;
        for (File f : list) {
            if (f.isDirectory()) {
                collectModelFiles(f, ggufs, expStores, seenPaths);
            } else if (f.isFile() && f.canRead()) {
                String key;
                try {
                    key = f.getCanonicalPath();
                } catch (IOException e) {
                    key = f.getAbsolutePath();
                }
                if (!seenPaths.add(key)) continue;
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
