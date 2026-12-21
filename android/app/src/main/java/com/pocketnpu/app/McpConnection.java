package com.pocketnpu.app;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.Proxy;
import java.net.URI;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Locale;

/** Request-scoped Streamable HTTP MCP client. Tool calls are supplied by the settings UI. */
final class McpConnection implements AutoCloseable {
    private static final String OFFERED_VERSION = "2025-11-25";
    private static final int MAX_RESPONSE_BYTES = 512 * 1024;
    private final URL endpoint;
    private final String bearer;
    private String sessionId;
    private String version;
    private long nextId = 1;

    static URL endpoint(String text) throws Exception {
        URI uri = new URI(text.trim());
        String host = uri.getHost();
        String scheme = uri.getScheme();
        if (uri.getPort() == 0 || uri.getPort() > 65535) throw new IOException("Invalid server port.");
        if (host == null || uri.getUserInfo() != null || uri.getFragment() != null || uri.getQuery() != null) {
            throw new IOException("Enter a server URL without credentials, a query, or a fragment.");
        }
        boolean local = "127.0.0.1".equals(host) || "localhost".equalsIgnoreCase(host)
            || "[::1]".equals(host);
        if (!"https".equalsIgnoreCase(scheme) && !("http".equalsIgnoreCase(scheme) && local)) {
            throw new IOException("Use HTTPS for remote servers. HTTP is available on localhost.");
        }
        return uri.toURL();
    }

    McpConnection(URL endpoint, String bearer) throws Exception {
        this.endpoint = endpoint(endpoint.toExternalForm());
        this.bearer = bearer.trim();
        if (!this.bearer.isEmpty() && !"https".equalsIgnoreCase(endpoint.getProtocol())) {
            throw new IOException("Bearer tokens require HTTPS.");
        }
        if (!this.bearer.matches("[!-~]*")) throw new IOException("Invalid bearer token.");
        JSONObject info = new JSONObject().put("name", "PocketNPU").put("version", "0.1.1");
        JSONObject params = new JSONObject().put("protocolVersion", OFFERED_VERSION)
            .put("capabilities", new JSONObject()).put("clientInfo", info);
        try {
            JSONObject initialize = call("initialize", params);
            version = initialize.optString("protocolVersion");
            if (!version.equals(OFFERED_VERSION) && !version.equals("2025-06-18")
                    && !version.equals("2025-03-26")) {
                throw new IOException("The server uses an unsupported MCP protocol version.");
            }
            JSONObject capabilities = initialize.optJSONObject("capabilities");
            if (capabilities == null || capabilities.optJSONObject("tools") == null) {
                throw new IOException("The MCP server does not advertise tools.");
            }
            post(new JSONObject().put("jsonrpc", "2.0").put("method", "notifications/initialized"), 0);
        } catch (Exception error) {
            close();
            throw error;
        }
    }

    ArrayList<Tool> listTools() throws Exception {
        ArrayList<Tool> tools = new ArrayList<>();
        String cursor = "";
        for (int page = 0; page < 8; page++) {
            JSONObject params = new JSONObject();
            if (!cursor.isEmpty()) params.put("cursor", cursor);
            JSONObject result = call("tools/list", params);
            JSONArray rows = result.getJSONArray("tools");
            for (int i = 0; i < rows.length(); i++) {
                JSONObject tool = rows.getJSONObject(i);
                String name = tool.getString("name");
                if (!name.isEmpty()) {
                    tools.add(new Tool(name, tool.optString("description"), tool.optJSONObject("inputSchema")));
                }
                if (tools.size() >= 128) return tools;
            }
            String next = result.optString("nextCursor", "");
            if (next.isEmpty() || next.equals(cursor)) break;
            cursor = next;
        }
        return tools;
    }

    String run(Tool tool, JSONObject arguments) throws Exception {
        JSONObject result = call("tools/call",
            new JSONObject().put("name", tool.name).put("arguments", arguments));
        if (result.optBoolean("isError")) {
            throw new IOException("The MCP tool reported an error.");
        }
        StringBuilder output = new StringBuilder();
        JSONArray content = result.optJSONArray("content");
        if (content != null) {
            for (int i = 0; i < content.length() && output.length() < 6000; i++) {
                JSONObject part = content.optJSONObject(i);
                if (part != null && "text".equals(part.optString("type"))) {
                    if (output.length() > 0) output.append('\n');
                    output.append(ChatStorage.shorten(part.optString("text"), 6000 - output.length()));
                }
            }
        }
        if (output.length() == 0 && result.optJSONObject("structuredContent") != null) {
            output.append(ChatStorage.shorten(result.getJSONObject("structuredContent").toString(2), 6000));
        }
        String text = output.toString().trim();
        if (text.isEmpty()) throw new IOException("The tool returned no text or structured result.");
        return text;
    }

    private JSONObject call(String method, JSONObject params) throws Exception {
        long id = nextId++;
        JSONObject message = new JSONObject().put("jsonrpc", "2.0").put("id", id)
            .put("method", method).put("params", params);
        JSONObject reply = post(message, id);
        if (reply.has("error")) {
            JSONObject error = reply.optJSONObject("error");
            String detail = error == null ? "" : ChatStorage.shorten(error.optString("message"), 240);
            throw new IOException(detail.isEmpty() ? "The MCP request failed." : detail);
        }
        return reply.getJSONObject("result");
    }

    private JSONObject post(JSONObject message, long id) throws Exception {
        HttpURLConnection connection = open("POST");
        try {
            byte[] bytes = message.toString().getBytes(StandardCharsets.UTF_8);
            connection.setRequestProperty("Content-Type", "application/json");
            connection.setDoOutput(true);
            connection.setFixedLengthStreamingMode(bytes.length);
            try (OutputStream output = connection.getOutputStream()) {
                output.write(bytes);
            }
            int code = connection.getResponseCode();
            if (code < 200 || code >= 300) {
                if (code == 404 && sessionId != null) {
                    sessionId = null;
                    throw new IOException("The MCP session expired. Reconnect before running a tool.");
                }
                throw new IOException("The server returned HTTP " + code + ".");
            }
            if (version == null) {
                String serverSession = connection.getHeaderField("MCP-Session-Id");
                if (serverSession != null && !serverSession.matches("[!-~]{1,1024}")) {
                    throw new IOException("Invalid MCP session ID.");
                }
                sessionId = serverSession;
            }
            if (id == 0) return null;
            String type = connection.getContentType();
            boolean sse = type != null && type.toLowerCase(Locale.ROOT).contains("text/event-stream");
            try (InputStream input = new LimitedInput(connection.getInputStream(), MAX_RESPONSE_BYTES)) {
                if (sse) return readEvents(input, id);
                ByteArrayOutputStream body = new ByteArrayOutputStream();
                byte[] buffer = new byte[4096];
                int size;
                while ((size = input.read(buffer)) >= 0) body.write(buffer, 0, size);
                JSONObject reply = new JSONObject(body.toString("UTF-8"));
                if (matches(reply, id)) return reply;
                throw new IOException("The server returned an unrelated MCP response.");
            }
        } finally {
            connection.disconnect();
        }
    }

    private static boolean matches(JSONObject reply, long id) {
        Object responseId = reply.opt("id");
        return "2.0".equals(reply.optString("jsonrpc"))
            && (responseId instanceof Integer || responseId instanceof Long)
            && ((Number) responseId).longValue() == id;
    }

    private static JSONObject readEvents(InputStream input, long id) throws Exception {
        BufferedReader reader = new BufferedReader(new InputStreamReader(input, StandardCharsets.UTF_8));
        StringBuilder data = new StringBuilder();
        String line;
        while ((line = reader.readLine()) != null) {
            if (line.isEmpty()) {
                if (data.length() == 0) continue;
                JSONObject reply = new JSONObject(data.toString());
                if (matches(reply, id)) return reply;
                data.setLength(0);
            } else if (line.startsWith("data:") || line.equals("data")) {
                if (data.length() > 0) data.append('\n');
                if (line.length() >= 5) data.append(line.substring(line.startsWith("data: ") ? 6 : 5));
            }
        }
        if (data.length() > 0) {
            JSONObject reply = new JSONObject(data.toString());
            if (matches(reply, id)) return reply;
        }
        throw new IOException("The MCP event stream closed before the reply.");
    }

    private HttpURLConnection open(String method) throws IOException {
        HttpURLConnection connection = (HttpURLConnection) endpoint.openConnection(Proxy.NO_PROXY);
        connection.setInstanceFollowRedirects(false);
        connection.setRequestMethod(method);
        connection.setConnectTimeout(6000);
        connection.setReadTimeout(12000);
        connection.setRequestProperty("Accept", "application/json, text/event-stream");
        if (version != null) connection.setRequestProperty("MCP-Protocol-Version", version);
        if (sessionId != null) connection.setRequestProperty("MCP-Session-Id", sessionId);
        if (!bearer.isEmpty()) connection.setRequestProperty("Authorization", "Bearer " + bearer);
        return connection;
    }

    @Override
    public void close() {
        if (sessionId == null) return;
        try {
            HttpURLConnection connection = open("DELETE");
            try {
                connection.setReadTimeout(3000);
                connection.getResponseCode();
            } finally {
                connection.disconnect();
            }
        } catch (IOException ignored) {
            // The server will expire sessions it cannot close explicitly.
        } finally {
            sessionId = null;
        }
    }

    static final class Tool {
        final String name;
        final String description;
        final JSONObject schema;
        Tool(String name, String description, JSONObject schema) {
            this.name = name;
            this.description = description;
            this.schema = schema;
        }
    }

    private static final class LimitedInput extends FilterInputStream {
        private int remaining;
        private final long deadline = System.nanoTime() + 20_000_000_000L;

        LimitedInput(InputStream input, int size) {
            super(input);
            remaining = size;
        }

        private void check() throws IOException {
            if (System.nanoTime() > deadline) throw new IOException("The MCP server took too long to reply.");
            if (remaining < 0) throw new IOException("The MCP response exceeds the size limit.");
        }

        @Override public int read() throws IOException {
            check();
            int value = in.read();
            if (value >= 0) remaining--;
            check();
            return value;
        }

        @Override public int read(byte[] bytes, int offset, int length) throws IOException {
            check();
            int size = in.read(bytes, offset, Math.min(length, remaining + 1));
            if (size > 0) remaining -= size;
            check();
            return size;
        }
    }
}
