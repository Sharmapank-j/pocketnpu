package com.pocketnpu.app;

import org.json.JSONArray;
import org.json.JSONObject;
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.io.IOException;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Locale;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;

/** On-device MCP integration test with an ephemeral loopback server and no user configuration. */
public final class DeviceMcpSmoke {
    private static void check(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }

    private static void serve(ServerSocket listener) throws Exception {
        String[] methods = {"initialize", "notifications/initialized", "tools/list", "tools/list",
            "tools/call", "tools/call", "tools/call", "tools/call", "DELETE"};
        for (int step = 0; step < methods.length; step++) {
            try (Socket socket = listener.accept()) {
                socket.setSoTimeout(5000);
                BufferedReader input = new BufferedReader(new InputStreamReader(
                    socket.getInputStream(), StandardCharsets.UTF_8));
                String request = input.readLine();
                boolean delete = methods[step].equals("DELETE");
                check(request.startsWith((delete ? "DELETE" : "POST") + " /mcp "), "Unexpected HTTP method");
                HashMap<String,String> headers = new HashMap<>();
                for (String line; (line = input.readLine()) != null && !line.isEmpty();) {
                    int colon = line.indexOf(':');
                    headers.put(line.substring(0, colon).toLowerCase(Locale.ROOT), line.substring(colon + 1).trim());
                }
                if (step > 0) {
                    check("test-session".equals(headers.get("mcp-session-id")), "Session missing");
                    check("2025-06-18".equals(headers.get("mcp-protocol-version")), "Negotiation failed");
                }
                String body = "";
                String status = "200 OK";
                String type = "application/json";
                if (!delete) {
                    int length = Integer.parseInt(headers.get("content-length"));
                    check(length > 0 && length < 4096, "Unexpected request length");
                    // All requests in this fixture are ASCII.
                    char[] chars = new char[length];
                    for (int n = 0; n < length;) {
                        int read = input.read(chars, n, length - n);
                        if (read < 0) throw new IOException("Premature EOF");
                        n += read;
                    }
                    JSONObject msg = new JSONObject(new String(chars));
                    check(methods[step].equals(msg.getString("method")), "Wrong request sequence");
                    JSONObject result = new JSONObject();
                    if (step == 0) {
                        result.put("protocolVersion", "2025-06-18")
                            .put("capabilities", new JSONObject().put("tools", new JSONObject()));
                    } else if (step == 1) {
                        check(!msg.has("id"), "Notification incorrectly has an ID");
                        status = "202 Accepted";
                    } else if (step == 2 || step == 3) {
                        if (step == 2) result.put("nextCursor", "page2");
                        else check("page2".equals(msg.getJSONObject("params").getString("cursor")), "Missing cursor");
                        result.put("tools", new JSONArray().put(new JSONObject().put("name", step == 2 ? "echo" : "fixture")
                            .put("inputSchema", new JSONObject().put("type", "object"))));
                    } else {
                        JSONObject params = msg.getJSONObject("params");
                        check("echo".equals(params.getString("name")), "Unknown tool");
                        check("ORCHID".equals(params.getJSONObject("arguments").getString("value")), "Arguments changed");
                        if (step == 4) result.put("content", new JSONArray().put(
                            new JSONObject().put("type", "text").put("text", "ORCHID")));
                        if (step == 5) result.put("structuredContent", new JSONObject().put("code", "TULIP"));
                        if (step == 6) result.put("isError", true);
                    }
                    if (step != 1) {
                        JSONObject reply = new JSONObject().put("jsonrpc","2.0").put("id",msg.getLong("id"))
                            .put("result", result);
                        if (step == 7) reply.put("id", msg.getLong("id") + 0.5);
                        body = reply.toString();
                        if (step == 4) {
                            type = "text/event-stream";
                            body = ": keepalive\n\ndata: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}\n\n"
                                + "event: message\ndata: " + body + "\n\n";
                        }
                    }
                }
                byte[] data = body.getBytes(StandardCharsets.UTF_8);
                String header = "HTTP/1.1 " + status + "\r\nContent-Type: " + type + "\r\n"
                    + (step == 0 ? "MCP-Session-Id: test-session\r\n" : "")
                    + "Connection: close\r\nContent-Length: " + data.length + "\r\n\r\n";
                socket.getOutputStream().write(header.getBytes(StandardCharsets.US_ASCII));
                socket.getOutputStream().write(data);
                socket.getOutputStream().flush();
            }
        }
    }

    public static void main(String[] ignored) throws Exception {
        for (String invalid : new String[]{"http://example.invalid/mcp", "https://user@example.invalid",
                "http://127.0.0.1:0/", "https://example.invalid/?token=test"}) {
            try {
                McpConnection.endpoint(invalid);
                throw new AssertionError("Invalid endpoint allowed");
            } catch (IOException expected) { /* required */ }
        }
        try (ServerSocket listener = new ServerSocket(0, 4, InetAddress.getByName("127.0.0.1"))) {
            listener.setSoTimeout(10000);
            FutureTask<Void> task = new FutureTask<>(() -> { serve(listener); return null; });
            Thread thread = new Thread(task, "mcp-test");
            thread.setDaemon(true);
            thread.start();
            URL endpoint = McpConnection.endpoint("http://127.0.0.1:" + listener.getLocalPort() + "/mcp");
            try (McpConnection client = new McpConnection(endpoint, "")) {
                ArrayList<McpConnection.Tool> tools = client.listTools();
                check(tools.size() == 2 && tools.get(0).schema != null, "Tool discovery");
                JSONObject args = new JSONObject().put("value", "ORCHID");
                check(client.run(tools.get(0), args).equals("ORCHID"), "SSE result");
                check(client.run(tools.get(0), args).contains("TULIP"), "Structured result");
                for (String reason : new String[]{"reported an error", "unrelated"}) {
                    try {
                        client.run(tools.get(0), args);
                        throw new AssertionError("Accepted invalid tool response");
                    } catch (IOException expected) {
                        check(expected.getMessage().contains(reason), "Unexpected MCP error " + expected);
                    }
                }
            }
            task.get(12, TimeUnit.SECONDS);
        }
        System.out.println("MCP PASS: endpoint rules, negotiation, session, pagination, SSE, structured output, failed call, mismatched ID, DELETE");
    }
}
