package com.pocketnpu.app;

import android.app.SearchManager;
import android.content.ComponentName;
import android.content.Intent;
import android.database.sqlite.SQLiteDatabase;
import android.graphics.Bitmap;
import android.os.ParcelFileDescriptor;
import android.provider.CalendarContract;

import com.pocketnpu.engine.EngineTurnRequest;
import com.pocketnpu.engine.PocketNpuNative;
import com.pocketnpu.engine.VisionPreprocessor;

import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Collections;
import java.util.ArrayList;
import java.util.Locale;

/** Checks installed classes with private test data. Never dispatches an intent. */
public final class DeviceFeatureSmoke implements PocketNpuNative.ChatCallbacks {
    private final ArrayList<String> requests = new ArrayList<>();
    private final ArrayList<String> replies = new ArrayList<>();
    private int next, pieces;
    private boolean ready;

    public String nextRequest() { return next < requests.size() ? requests.get(next++) : null; }
    public void onReady() { ready = true; }
    public void onToken(String piece) { if (!piece.isEmpty()) pieces++; }
    public void onResult(String payload) { replies.add(payload); }
    public boolean isCancelled() { return false; }

    private static void check(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }

    private static ToolRequest plan(String tool, String value) throws Exception {
        String json = new JSONObject().put("tool", tool).put("value", value)
            .put("subject", "A & B").put("body", "Test").toString();
        ToolRequest request = ToolRequest.parse(json);
        check(request != null && request.value.equals(value), "Plan " + tool);
        return request;
    }

    private static void tools() throws Exception {
        check(ToolRequest.parse("{\"tool\":\"unknown\",\"value\":\"sample\"}") == null, "Unknown plan");
        check(ToolRequest.parse("{\"tool\":\"open_app\",\"value\":\"x\"} extra") == null, "Trailing plan");
        plan("open_app", "PocketNPU");
        ComponentName selected = new ComponentName("com.pocketnpu.app", "com.pocketnpu.app.MainActivity");
        Intent app = ToolRequest.launchApp(selected);
        check(app.hasCategory(Intent.CATEGORY_LAUNCHER) && selected.equals(app.getComponent()), "App launcher");
        Intent map = plan("find_place", "A & B").handoff();
        check(Intent.ACTION_VIEW.equals(map.getAction()) && map.getDataString().equals("geo:0,0?q=A%20%26%20B"), "Map");
        Intent web = plan("web_search", "sample").handoff();
        check(Intent.ACTION_WEB_SEARCH.equals(web.getAction()) && "sample".equals(web.getStringExtra(SearchManager.QUERY)), "Search");
        Intent email = plan("draft_email", "test@example.invalid").handoff();
        check(Intent.ACTION_SENDTO.equals(email.getAction()) && email.getDataString().contains("subject=A%20%26%20B"), "Email");
        try {
            plan("draft_email", "not an address").handoff();
            throw new AssertionError("Invalid address accepted");
        } catch (IllegalArgumentException expected) { /* required */ }
        Intent event = plan("calendar_event", "Sample event").handoff();
        check(Intent.ACTION_INSERT.equals(event.getAction()) && CalendarContract.Events.CONTENT_URI.equals(event.getData())
            && "vnd.android.cursor.dir/event".equals(event.getType())
            && "Sample event".equals(event.getStringExtra(CalendarContract.Events.TITLE)), "Calendar");
        Intent share = plan("share_text", "Test message").handoff();
        Intent target = share.getParcelableExtra(Intent.EXTRA_INTENT);
        // Xiaomi wraps ACTION_SEND in its own system chooser.
        boolean chooser = Intent.ACTION_CHOOSER.equals(share.getAction())
            || "miui.intent.action.MIUI_CHOOSER".equals(share.getAction());
        check(chooser && target != null && Intent.ACTION_SEND.equals(target.getAction())
            && "text/plain".equals(target.getType())
            && "Test message".equals(target.getStringExtra(Intent.EXTRA_TEXT)), "Share");
        System.out.println("TOOLS PASS: six reviewed intents, invalid email, unsupported and malformed model plans");
    }

    private static String photo() throws Exception {
        Bitmap image = Bitmap.createBitmap(224, 224, Bitmap.Config.ARGB_8888);
        try {
            int[] pixels = new int[224 * 224];
            for (int i = 0; i < pixels.length; i++) {
                int x = i % 224, y = i / 224;
                pixels[i] = 0xff000000 | x << 16 | y << 8 | (x ^ y);
            }
            image.setPixels(pixels, 0, 224, 0, 0, 224, 224);
            ByteArrayOutputStream encoded = new ByteArrayOutputStream();
            check(image.compress(Bitmap.CompressFormat.PNG, 100, encoded), "PNG");
            byte[] packet = VisionPreprocessor.decodeImageBytesToPacket(encoded.toByteArray());
            ByteBuffer input = ByteBuffer.wrap(packet).order(ByteOrder.LITTLE_ENDIAN);
            check(input.getInt() == 224 && input.getInt() == 224 && input.remaining() == 224 * 224 * 3, "Image dimensions");
            check(packet[11] == 1 && packet[12] == 0 && packet[13] == 1, "RGB order");
            check(VisionPreprocessor.decodeImageBytesToPacket(new byte[]{0,1,2}) == null, "Corrupt image");
            String evidence = VisionPreprocessor.classifyCrop(image);
            check(evidence.contains("Top object match:") && evidence.contains("Only object labels"), "Classifier");
            image.eraseColor(0xffcc5500);
            check(!evidence.equals(VisionPreprocessor.classifyCrop(image)), "Classifier ignored image");
            System.out.println("PHOTO PASS: generated PNG, RGB packet, malformed bytes and distinct SqueezeNet results");
            return evidence;
        } finally { image.recycle(); }
    }

    private void add(TurnContext context) throws Exception {
        requests.add(new EngineTurnRequest(context.messages.toString(), null, true, 1024, 32,
            false, false, false).toNativeRequestJson());
    }

    private void retrieval(File dir) throws Exception {
        DeviceHistorySmoke ctx = new DeviceHistorySmoke(dir);
        File db = ctx.getDatabasePath("");
        check(!db.exists(), "Test directory already contains data");
        try (ChatStorage storage = new ChatStorage(ctx)) {
            storage.addDocument("weather.txt", "On Friday it will be sunny.");
            storage.addDocument("inventory.md", "The Juniper locker access word is ORCHID.");
            String q = "What is the Juniper locker access word? Reply with just the word.";
            ArrayList<ChatStorage.Excerpt> retrieved = storage.retrieve(q);
            check(retrieved.size() == 1 && "inventory.md".equals(retrieved.get(0).name), "RAG ranking");
            check(storage.retrieve("zzqvpub").isEmpty(), "Unrelated RAG match");
            TurnContext turn = new TurnContext(q, Collections.emptyList(), retrieved, "", "", "");
            check(turn.sources.equals("[1] inventory.md · section 1") && turn.messages.toString().contains("ORCHID"), "RAG source");
            add(turn);
            storage.deleteDocument(retrieved.get(0).docId);
            check(storage.retrieve("Juniper").isEmpty(), "Deleted document was retrieved");
            try {
                storage.addDocument("empty.md", "  ");
                throw new AssertionError("Empty document accepted");
            } catch (IllegalArgumentException expected) { /* required */ }
            TurnContext ref = new TurnContext("What is the code?", Collections.emptyList(), Collections.emptyList(),
                "Tool returned: MINT", "Use short replies.", "Be concise.");
            check(ref.messages.getJSONObject(0).getString("content").contains("Use short replies.")
                && ref.messages.getJSONObject(1).getString("content").contains("MINT"), "Memory and tool inclusion");
            System.out.println("RAG PASS: ranking, no-match, citation, deletion, empty input, memory and tool inclusion");
        } finally { SQLiteDatabase.deleteDatabase(db); }
    }

    public static void main(String[] args) throws Exception {
        File dir = new File(args[1]).getCanonicalFile();
        check(dir.getPath().matches("/data/local/tmp/pnpu-chat-[a-zA-Z0-9]{6}"), "Expected isolated directory");
        tools();
        DeviceFeatureSmoke suite = new DeviceFeatureSmoke();
        suite.retrieval(dir);
        String evidence = photo();
        suite.add(new TurnContext("What is the top object label?\n\n" + evidence,
            Collections.emptyList(), Collections.emptyList(), "", "", ""));
        try (ParcelFileDescriptor fd = ParcelFileDescriptor.open(new File(args[0]), ParcelFileDescriptor.MODE_READ_ONLY)) {
            String error = PocketNpuNative.runChatSession(fd.getFd(), dir.getPath(), suite);
            if (error != null) throw new IllegalStateException(error);
        }
        check(suite.ready && suite.pieces > 0 && suite.replies.size() == 2, "Missing chat callbacks");
        for (int i = 0; i < suite.replies.size(); i++) {
            JSONObject response = new JSONObject(suite.replies.get(i));
            if (response.has("error")) throw new IllegalStateException(response.getString("error"));
            JSONObject report = response.getJSONObject("report");
            String text = report.getString("text");
            System.out.println((i == 0 ? "RAG" : "Photo-label") + " response: " + ChatStorage.shorten(text, 140));
            check(!text.trim().isEmpty() && report.getInt("generated_tokens") > 0, "Empty reply");
            if (i == 0) check(text.toUpperCase(Locale.ROOT).contains("ORCHID"), "Missing retrieved code");
        }
    }
}
