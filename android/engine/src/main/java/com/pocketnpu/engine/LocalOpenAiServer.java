package com.pocketnpu.engine;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.Inet4Address;
import java.net.InetAddress;
import java.net.NetworkInterface;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.SecureRandom;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Enumeration;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Zero-dependency OpenAI-compatible HTTP server hosted by {@link PocketNpuEngine}.
 * Shares the currently loaded engine session to avoid duplicate RAM allocation on mobile devices.
 */
public final class LocalOpenAiServer {
    public static final class RequestLogEntry {
        public final long timestampMs;
        public final String method;
        public final String path;
        public final int status;
        public final long latencyMs;
        public final int tokens;
        public final String note;

        RequestLogEntry(long timestampMs, String method, String path, int status, long latencyMs, int tokens, String note) {
            this.timestampMs = timestampMs;
            this.method = method;
            this.path = path;
            this.status = status;
            this.latencyMs = latencyMs;
            this.tokens = tokens;
            this.note = note;
        }
    }

    public static final class StatusSnapshot {
        public final boolean running;
        public final String host;
        public final int port;
        public final String lanIp;
        public final boolean authEnabled;
        public final String activeModel;
        public final int activeClients;
        public final long totalRequests;
        public final double avgLatencyMs;
        public final double lastDecodeTps;
        public final int rateLimitPerMin;
        public final List<RequestLogEntry> logs;

        StatusSnapshot(
            boolean running, String host, int port, String lanIp, boolean authEnabled,
            String activeModel, int activeClients, long totalRequests, double avgLatencyMs,
            double lastDecodeTps, int rateLimitPerMin, List<RequestLogEntry> logs
        ) {
            this.running = running;
            this.host = host;
            this.port = port;
            this.lanIp = lanIp;
            this.authEnabled = authEnabled;
            this.activeModel = activeModel;
            this.activeClients = activeClients;
            this.totalRequests = totalRequests;
            this.avgLatencyMs = avgLatencyMs;
            this.lastDecodeTps = lastDecodeTps;
            this.rateLimitPerMin = rateLimitPerMin;
            this.logs = Collections.unmodifiableList(logs);
        }
    }

    private static final int MAX_HEADER_BYTES = 32 * 1024;
    private static final int MAX_BODY_BYTES = 1024 * 1024;
    private static final int MAX_LOGS = 64;

    private final PocketNpuEngine engine;
    private final AtomicBoolean running = new AtomicBoolean(false);
    private final AtomicInteger activeClients = new AtomicInteger(0);
    private final AtomicLong totalRequests = new AtomicLong(0);
    private final AtomicLong totalLatencyMs = new AtomicLong(0);
    private volatile double lastDecodeTps = 0.0;

    private volatile ServerSocket serverSocket;
    private ExecutorService acceptExec;
    private ExecutorService clientExec;

    private volatile String bindHost = "127.0.0.1";
    private volatile int port = 8080;
    private volatile String authToken = "";
    private volatile int rateLimitPerMin = 60;

    private final ArrayDeque<Long> windowTimestamps = new ArrayDeque<>();
    private final ArrayDeque<RequestLogEntry> logs = new ArrayDeque<>();

    LocalOpenAiServer(PocketNpuEngine engine) {
        this.engine = engine;
    }

    public static String generateApiKey() {
        byte[] raw = new byte[24];
        new SecureRandom().nextBytes(raw);
        StringBuilder sb = new StringBuilder("pnpu_");
        for (byte b : raw) sb.append(String.format(Locale.US, "%02x", b & 0xff));
        return sb.toString();
    }

    public synchronized void start(boolean lanAccess, int port, String bearerToken, int rateLimitPerMin) throws IOException {
        if (running.get()) return;
        String cleanToken = bearerToken == null ? "" : bearerToken.trim();
        if (lanAccess && cleanToken.length() < 12) {
            throw new IOException("LAN access requires a Bearer API key of at least 12 characters.");
        }
        int safePort = (port >= 1024 && port <= 65535) ? port : 8080;
        String host = lanAccess ? "0.0.0.0" : "127.0.0.1";
        ServerSocket ss = new ServerSocket(safePort, 16, InetAddress.getByName(host));
        this.serverSocket = ss;
        this.bindHost = host;
        this.port = ss.getLocalPort();
        this.authToken = cleanToken;
        this.rateLimitPerMin = Math.max(1, rateLimitPerMin);
        this.running.set(true);
        this.acceptExec = Executors.newSingleThreadExecutor(r -> new Thread(r, "pnpu-http-accept"));
        this.clientExec = Executors.newFixedThreadPool(4, r -> new Thread(r, "pnpu-http-worker"));
        this.engine.log("Server listening on http://" + this.bindHost + ":" + this.port);
        acceptExec.execute(this::acceptLoop);
    }

    public synchronized void updateAuthToken(String bearerToken) throws IOException {
        String cleanToken = bearerToken == null ? "" : bearerToken.trim();
        if (running.get() && "0.0.0.0".equals(bindHost) && cleanToken.length() < 12) {
            throw new IOException("LAN access requires a Bearer API key of at least 12 characters.");
        }
        this.authToken = cleanToken;
        if (running.get()) {
            this.engine.log("Updated server Bearer API key live.");
        }
    }

    public synchronized void updateRateLimit(int rateLimitPerMin) {
        this.rateLimitPerMin = Math.max(1, rateLimitPerMin);
    }

    public synchronized void stop() {
        running.set(false);
        ServerSocket ss = serverSocket;
        serverSocket = null;
        if (ss != null) {
            try { ss.close(); } catch (IOException ignored) {}
        }
        if (acceptExec != null) acceptExec.shutdownNow();
        if (clientExec != null) clientExec.shutdownNow();
        acceptExec = null;
        clientExec = null;
        engine.log("Server stopped");
    }

    public StatusSnapshot snapshot() {
        long tot = totalRequests.get();
        double avg = tot > 0 ? totalLatencyMs.get() / (double) tot : 0.0;
        ArrayList<RequestLogEntry> copy;
        synchronized (logs) {
            copy = new ArrayList<>(logs);
        }
        return new StatusSnapshot(
            running.get(),
            bindHost,
            port,
            detectLanIpv4(),
            !authToken.isEmpty(),
            engine.activeModelLabel(),
            activeClients.get(),
            tot,
            avg,
            lastDecodeTps,
            rateLimitPerMin,
            copy
        );
    }

    private void acceptLoop() {
        while (running.get()) {
            ServerSocket ss = serverSocket;
            if (ss == null || ss.isClosed()) break;
            try {
                Socket client = ss.accept();
                if (clientExec != null) {
                    clientExec.execute(() -> handleClient(client));
                } else {
                    client.close();
                }
            } catch (IOException e) {
                if (running.get()) engine.log("Server accept error: " + e.getMessage());
            }
        }
    }

    private void handleClient(Socket socket) {
        activeClients.incrementAndGet();
        long t0 = System.currentTimeMillis();
        String method = "?";
        String path = "?";
        int status = 500;
        int tokens = 0;
        String note = "";
        try {
            socket.setSoTimeout(30_000);
            InputStream in = new BufferedInputStream(socket.getInputStream());
            OutputStream out = socket.getOutputStream();

            HttpRequest req = readRequest(in);
            if (req == null) {
                return;
            }
            method = req.method;
            path = req.path;

            if (!checkRateLimit()) {
                status = 429;
                note = "rate_limited";
                writeJson(out, 429, errorJson("Rate limit exceeded", "rate_limit"));
                return;
            }

            if ("OPTIONS".equals(method)) {
                status = 204;
                String hdr = "HTTP/1.1 204 No Content\r\n"
                    + "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                    + "Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
                    + (!"0.0.0.0".equals(bindHost) ? "Access-Control-Allow-Origin: *\r\n" : "")
                    + "Content-Length: 0\r\nConnection: close\r\n\r\n";
                out.write(hdr.getBytes(StandardCharsets.US_ASCII));
                out.flush();
                return;
            }

            if (path.startsWith("/v1/") && !authToken.isEmpty()) {
                String auth = req.header("authorization");
                String expected = "Bearer " + authToken;
                if (auth == null || !MessageDigest.isEqual(
                    auth.getBytes(StandardCharsets.UTF_8),
                    expected.getBytes(StandardCharsets.UTF_8))) {
                    status = 401;
                    note = "unauthorized";
                    writeJson(out, 401, errorJson("Unauthorized: invalid or missing Bearer token", "unauthorized"));
                    return;
                }
            }

            if ("GET".equals(method) && "/health".equals(path)) {
                status = 200;
                JSONObject h = new JSONObject()
                    .put("status", engine.isSessionReady() ? "ready" : "idle")
                    .put("model", engine.activeModelLabel())
                    .put("profile", engine.activeProfile().wireName);
                writeJson(out, 200, h.toString());
            } else if ("GET".equals(method) && "/v1/models".equals(path)) {
                status = 200;
                JSONArray data = new JSONArray();
                if (engine.isSessionReady()) {
                    data.put(new JSONObject()
                        .put("id", engine.activeModelLabel())
                        .put("object", "model")
                        .put("owned_by", "pocketnpu-ondevice"));
                }
                writeJson(out, 200, new JSONObject().put("object", "list").put("data", data).toString());
            } else if ("POST".equals(method) && ("/v1/chat/completions".equals(path) || "/v1/completions".equals(path))) {
                if (!engine.isSessionReady()) {
                    status = 503;
                    note = "no_model_loaded";
                    writeJson(out, 503, errorJson("No model loaded in PocketNPU Engine. Load a bundle in Models first.", "model_not_ready"));
                    return;
                }
                JSONObject body = new JSONObject(req.body);
                JSONArray rawMessages = "/v1/chat/completions".equals(path)
                    ? body.optJSONArray("messages")
                    : new JSONArray().put(new JSONObject().put("role", "user").put("content", body.optString("prompt", "")));
                if (rawMessages == null || rawMessages.length() == 0) {
                    status = 400;
                    writeJson(out, 400, errorJson("Missing messages or prompt", "invalid_request"));
                    return;
                }
                NormalizedChat norm = normalizeMessages(rawMessages);
                int maxTok = Math.max(16, Math.min(1024, body.optInt("max_tokens", 256)));
                boolean stream = body.optBoolean("stream", false);
                boolean reset = body.optBoolean("reset", true);
                BundleSpec spec = engine.activeSpec();
                int ctxLen = (spec != null && spec.contextLenOverride >= 16) ? spec.contextLenOverride : 2048;

                EngineTurnRequest turnReq = new EngineTurnRequest(
                    norm.messages.toString(), norm.imagePacket, reset, ctxLen, maxTok, false, false, null
                );
                if (stream) {
                    EngineTurnResult res = writeSseTurn(out, turnReq, body.optString("model", engine.activeModelLabel()));
                    status = res.hasError() ? 500 : 200;
                    tokens = res.generatedTokens;
                    note = res.hasError() ? res.error : "sse";
                } else {
                    EngineTurnResult res = engine.executeBlockingTurn(turnReq);
                    if (res.hasError()) {
                        status = 500;
                        note = res.error;
                        writeJson(out, 500, errorJson(res.error, "engine_error"));
                    } else {
                        status = 200;
                        tokens = res.generatedTokens;
                        if (res.decodeTps > 0) lastDecodeTps = res.decodeTps;
                        if ("/v1/chat/completions".equals(path)) {
                            writeJson(out, 200, chatCompletionJson(res, engine.activeModelLabel()));
                        } else {
                            writeJson(out, 200, completionJson(res, engine.activeModelLabel()));
                        }
                    }
                }
            } else {
                status = 404;
                writeJson(out, 404, errorJson("Route not found: " + method + " " + path, "not_found"));
            }
        } catch (Exception e) {
            status = 500;
            note = e.getMessage() == null ? "error" : e.getMessage();
            try {
                writeJson(socket.getOutputStream(), 500, errorJson(note, "server_error"));
            } catch (IOException ignored) {}
        } finally {
            activeClients.decrementAndGet();
            long dt = Math.max(1L, System.currentTimeMillis() - t0);
            if (!"?".equals(method)) {
                totalRequests.incrementAndGet();
                totalLatencyMs.addAndGet(dt);
                appendLog(new RequestLogEntry(t0, method, path, status, dt, tokens, note));
            }
            try { socket.close(); } catch (IOException ignored) {}
        }
    }

    private EngineTurnResult writeSseTurn(OutputStream out, EngineTurnRequest req, String modelId) throws Exception {
        String hdr = "HTTP/1.1 200 OK\r\n"
            + "Content-Type: text/event-stream; charset=utf-8\r\n"
            + "Cache-Control: no-cache\r\n"
            + (!"0.0.0.0".equals(bindHost) ? "Access-Control-Allow-Origin: *\r\n" : "")
            + "Connection: close\r\n\r\n";
        out.write(hdr.getBytes(StandardCharsets.US_ASCII));
        out.flush();
        String id = "chatcmpl-" + System.currentTimeMillis();
        EngineTurnResult res = engine.executeBlockingTurnWithTokens(req, piece -> {
            try {
                JSONObject delta = new JSONObject().put("content", piece);
                JSONObject choice = new JSONObject().put("index", 0).put("delta", delta);
                JSONObject chunk = new JSONObject()
                    .put("id", id)
                    .put("object", "chat.completion.chunk")
                    .put("model", modelId)
                    .put("choices", new JSONArray().put(choice));
                out.write(("data: " + chunk + "\n\n").getBytes(StandardCharsets.UTF_8));
                out.flush();
            } catch (Exception ignored) {}
        });
        if (res.hasError()) {
            out.write(("data: " + errorJson(res.error, "engine_error") + "\n\n").getBytes(StandardCharsets.UTF_8));
        } else {
            if (res.decodeTps > 0) lastDecodeTps = res.decodeTps;
            JSONObject stopChoice = new JSONObject()
                .put("index", 0)
                .put("delta", new JSONObject())
                .put("finish_reason", "length".equals(res.stopReason) ? "length" : "stop");
            JSONObject endChunk = new JSONObject()
                .put("id", id)
                .put("object", "chat.completion.chunk")
                .put("model", modelId)
                .put("choices", new JSONArray().put(stopChoice));
            out.write(("data: " + endChunk + "\n\n").getBytes(StandardCharsets.UTF_8));
        }
        out.write("data: [DONE]\n\n".getBytes(StandardCharsets.US_ASCII));
        out.flush();
        return res;
    }

    private static final class NormalizedChat {
        final JSONArray messages;
        final byte[] imagePacket;
        NormalizedChat(JSONArray messages, byte[] imagePacket) {
            this.messages = messages;
            this.imagePacket = imagePacket;
        }
    }

    private static NormalizedChat normalizeMessages(JSONArray rawMessages) throws Exception {
        JSONArray out = new JSONArray();
        byte[] lastImage = null;
        for (int i = 0; i < rawMessages.length(); i++) {
            JSONObject m = rawMessages.optJSONObject(i);
            if (m == null) continue;
            String role = m.optString("role", "user");
            Object contentObj = m.opt("content");
            if (contentObj instanceof JSONArray) {
                JSONArray parts = (JSONArray) contentObj;
                StringBuilder textBuf = new StringBuilder();
                for (int j = 0; j < parts.length(); j++) {
                    JSONObject part = parts.optJSONObject(j);
                    if (part == null) continue;
                    String ptype = part.optString("type", "");
                    if ("text".equals(ptype) || "input_text".equals(ptype)) {
                        String txt = part.optString("text", "");
                        if (!txt.isEmpty()) {
                            if (textBuf.length() > 0) textBuf.append('\n');
                            textBuf.append(txt);
                        }
                    } else if ("image_url".equals(ptype) && i == rawMessages.length() - 1) {
                        JSONObject iu = part.optJSONObject("image_url");
                        String url = iu != null ? iu.optString("url", "") : part.optString("image_url", "");
                        byte[] pkt = decodeDataUrlImage(url);
                        if (pkt != null) lastImage = pkt;
                    }
                }
                out.put(new JSONObject().put("role", role).put("content", textBuf.toString()));
            } else {
                out.put(new JSONObject().put("role", role).put("content", m.optString("content", "")));
            }
        }
        return new NormalizedChat(out, lastImage);
    }

    private static byte[] decodeDataUrlImage(String url) {
        if (url == null) return null;
        int comma = url.indexOf(',');
        if (!url.startsWith("data:image/") || comma < 0) return null;
        String meta = url.substring(0, comma).toLowerCase(Locale.ROOT);
        if (!meta.contains(";base64")) return null;
        try {
            byte[] decoded = android.util.Base64.decode(url.substring(comma + 1), android.util.Base64.DEFAULT);
            return VisionPreprocessor.decodeImageBytesToPacket(decoded);
        } catch (Throwable ignored) {
            return null;
        }
    }

    private static String chatCompletionJson(EngineTurnResult res, String modelId) throws Exception {
        JSONObject msg = new JSONObject().put("role", "assistant").put("content", res.text);
        JSONObject choice = new JSONObject()
            .put("index", 0)
            .put("message", msg)
            .put("finish_reason", "length".equals(res.stopReason) ? "length" : "stop");
        JSONObject usage = new JSONObject()
            .put("prompt_tokens", res.promptTokens)
            .put("completion_tokens", res.generatedTokens)
            .put("total_tokens", res.promptTokens + res.generatedTokens);
        return new JSONObject()
            .put("id", "chatcmpl-" + System.currentTimeMillis())
            .put("object", "chat.completion")
            .put("created", System.currentTimeMillis() / 1000L)
            .put("model", modelId)
            .put("choices", new JSONArray().put(choice))
            .put("usage", usage)
            .toString();
    }

    private static String completionJson(EngineTurnResult res, String modelId) throws Exception {
        JSONObject choice = new JSONObject()
            .put("index", 0)
            .put("text", res.text)
            .put("finish_reason", "length".equals(res.stopReason) ? "length" : "stop");
        JSONObject usage = new JSONObject()
            .put("prompt_tokens", res.promptTokens)
            .put("completion_tokens", res.generatedTokens)
            .put("total_tokens", res.promptTokens + res.generatedTokens);
        return new JSONObject()
            .put("id", "cmpl-" + System.currentTimeMillis())
            .put("object", "text_completion")
            .put("model", modelId)
            .put("choices", new JSONArray().put(choice))
            .put("usage", usage)
            .toString();
    }

    private static String errorJson(String msg, String code) {
        try {
            return new JSONObject().put("error", new JSONObject().put("message", msg).put("type", code)).toString();
        } catch (Exception e) {
            return "{\"error\":{\"message\":\"error\"}}";
        }
    }

    private synchronized boolean checkRateLimit() {
        long now = System.currentTimeMillis();
        long cutoff = now - 60_000L;
        while (!windowTimestamps.isEmpty() && windowTimestamps.peekFirst() < cutoff) {
            windowTimestamps.removeFirst();
        }
        if (windowTimestamps.size() >= rateLimitPerMin) return false;
        windowTimestamps.addLast(now);
        return true;
    }

    private void appendLog(RequestLogEntry entry) {
        synchronized (logs) {
            logs.addFirst(entry);
            while (logs.size() > MAX_LOGS) logs.removeLast();
        }
    }

    private static final class HttpRequest {
        final String method;
        final String path;
        final java.util.HashMap<String, String> headers;
        final String body;

        HttpRequest(String method, String path, java.util.HashMap<String, String> headers, String body) {
            this.method = method;
            this.path = path;
            this.headers = headers;
            this.body = body;
        }

        String header(String k) {
            return headers.get(k.toLowerCase(Locale.ROOT));
        }
    }

    private static HttpRequest readRequest(InputStream in) throws IOException {
        ByteArrayOutputStream hdrBuf = new ByteArrayOutputStream();
        int state = 0;
        while (hdrBuf.size() < MAX_HEADER_BYTES) {
            int b = in.read();
            if (b < 0) return null;
            hdrBuf.write(b);
            if (state == 0 && b == '\r') state = 1;
            else if (state == 1 && b == '\n') state = 2;
            else if (state == 2 && b == '\r') state = 3;
            else if (state == 3 && b == '\n') break;
            else state = (b == '\r') ? 1 : 0;
        }
        String raw = hdrBuf.toString("UTF-8");
        String[] lines = raw.split("\r\n");
        if (lines.length == 0) return null;
        String[] reqLine = lines[0].split(" ");
        if (reqLine.length < 2) return null;
        String method = reqLine[0].toUpperCase(Locale.ROOT);
        String fullPath = reqLine[1];
        int q = fullPath.indexOf('?');
        String path = q >= 0 ? fullPath.substring(0, q) : fullPath;

        java.util.HashMap<String, String> headers = new java.util.HashMap<>();
        int contentLen = 0;
        for (int i = 1; i < lines.length; i++) {
            int col = lines[i].indexOf(':');
            if (col <= 0) continue;
            String k = lines[i].substring(0, col).trim().toLowerCase(Locale.ROOT);
            String v = lines[i].substring(col + 1).trim();
            headers.put(k, v);
            if ("content-length".equals(k)) {
                try { contentLen = Integer.parseInt(v); } catch (NumberFormatException ignored) {}
            }
        }
        if (contentLen < 0 || contentLen > MAX_BODY_BYTES) {
            throw new IOException("HTTP body exceeds 1 MiB limit");
        }
        byte[] bodyBytes = new byte[contentLen];
        int read = 0;
        while (read < contentLen) {
            int n = in.read(bodyBytes, read, contentLen - read);
            if (n < 0) break;
            read += n;
        }
        return new HttpRequest(method, path, headers, new String(bodyBytes, 0, read, StandardCharsets.UTF_8));
    }

    private static void writeJson(OutputStream out, int code, String json) throws IOException {
        byte[] payload = json.getBytes(StandardCharsets.UTF_8);
        String reason = code == 200 ? "OK" : code == 401 ? "Unauthorized" : code == 429 ? "Too Many Requests"
            : code == 503 ? "Service Unavailable" : code == 404 ? "Not Found" : "Error";
        String hdr = "HTTP/1.1 " + code + " " + reason + "\r\n"
            + "Content-Type: application/json; charset=utf-8\r\n"
            + "Content-Length: " + payload.length + "\r\n"
            + "Connection: close\r\n\r\n";
        out.write(hdr.getBytes(StandardCharsets.US_ASCII));
        out.write(payload);
        out.flush();
    }

    private static String detectLanIpv4() {
        try {
            Enumeration<NetworkInterface> nics = NetworkInterface.getNetworkInterfaces();
            while (nics != null && nics.hasMoreElements()) {
                NetworkInterface nic = nics.nextElement();
                if (!nic.isUp() || nic.isLoopback()) continue;
                Enumeration<InetAddress> addrs = nic.getInetAddresses();
                while (addrs.hasMoreElements()) {
                    InetAddress addr = addrs.nextElement();
                    if (addr instanceof Inet4Address && !addr.isLoopbackAddress()) {
                        return addr.getHostAddress();
                    }
                }
            }
        } catch (Exception ignored) {}
        return "127.0.0.1";
    }
}
