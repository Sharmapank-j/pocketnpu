package com.pocketnpu.tests;

import android.os.ParcelFileDescriptor;
import com.pocketnpu.engine.EngineTurnRequest;
import com.pocketnpu.engine.PocketNpuNative;
import java.io.File;
import org.json.JSONObject;

/** One local chat turn using the installed application's DEX and JNI bridge. */
public final class DeviceChatSmoke implements PocketNpuNative.ChatCallbacks {
    private boolean ready;
    private boolean sent;
    private String result;
    private int pieces;
    private final String request;

    private DeviceChatSmoke() throws Exception {
        request = new EngineTurnRequest(
                "[{\"role\":\"user\",\"content\":\"What is the capital of France?\"}]",
                null, true, 512, 32, false, false, false).toNativeRequestJson();
    }

    public String nextRequest() {
        if (sent) return null;
        sent = true;
        return request;
    }

    public void onReady() { ready = true; }
    public void onToken(String piece) { if (!piece.isEmpty()) pieces++; }
    public void onResult(String payload) { result = payload; }
    public boolean isCancelled() { return false; }

    public static void main(String[] args) throws Exception {
        DeviceChatSmoke test = new DeviceChatSmoke();
        try (ParcelFileDescriptor fd = ParcelFileDescriptor.open(
                new File(args[0]), ParcelFileDescriptor.MODE_READ_ONLY)) {
            String error = PocketNpuNative.runChatSession(fd.getFd(), args[1], test);
            if (error != null) throw new IllegalStateException(error);
        }
        if (!test.ready || test.result == null) throw new IllegalStateException("Missing chat callback");
        JSONObject data = new JSONObject(test.result);
        if (data.has("error")) throw new IllegalStateException(data.getString("error"));
        JSONObject report = data.getJSONObject("report");
        int count = report.getInt("generated_tokens");
        if (count < 1 || test.pieces < 1) throw new IllegalStateException("No tokens streamed");
        System.out.println("PocketNPU " + PocketNpuNative.version() + " generated " + count
                + " tokens and streamed " + test.pieces + " pieces");
        System.out.println(report.optString("text"));
    }
}
