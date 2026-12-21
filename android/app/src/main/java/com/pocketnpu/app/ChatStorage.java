package com.pocketnpu.app;

import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.database.sqlite.SQLiteDatabase;
import android.database.sqlite.SQLiteOpenHelper;

import org.json.JSONException;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Date;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

final class ChatStorage extends SQLiteOpenHelper {
    static final int MAX_DOCUMENT_BYTES = 128 * 1024;
    static final int MAX_DOCUMENTS = 16;
    private static final int CHUNK_SIZE = 650;
    private static final int OVERLAP = 100;
    private static final Pattern WORD = Pattern.compile("[\\p{L}\\p{N}]{2,}");
    private static final Set<String> COMMON = new HashSet<>(Arrays.asList(
        "a", "an", "and", "are", "can", "do", "for", "from", "how", "in", "is", "it", "me",
        "of", "on", "or", "tell", "the", "to", "was", "what", "when", "where", "which", "who", "with"
    ));

    ChatStorage(Context context) {
        super(context.getApplicationContext(), "pocketnpu_chat.db", null, 1);
    }

    @Override
    public void onConfigure(SQLiteDatabase db) {
        db.setForeignKeyConstraintsEnabled(true);
    }

    @Override
    public void onCreate(SQLiteDatabase db) {
        db.execSQL("CREATE TABLE chats (_id INTEGER PRIMARY KEY, title TEXT NOT NULL, updated INTEGER NOT NULL)");
        db.execSQL("CREATE TABLE messages (_id INTEGER PRIMARY KEY, chat INTEGER NOT NULL REFERENCES chats(_id) ON DELETE CASCADE, role TEXT NOT NULL, body TEXT NOT NULL, sources TEXT NOT NULL DEFAULT '')");
        db.execSQL("CREATE INDEX messages_chat ON messages(chat, _id)");
        db.execSQL("CREATE TABLE documents (_id INTEGER PRIMARY KEY, name TEXT NOT NULL, body TEXT NOT NULL)");
    }

    @Override
    public void onUpgrade(SQLiteDatabase db, int from, int to) {
        throw new IllegalStateException("No migration from " + from + " to " + to);
    }

    long saveTurn(long chat, String user, String photoEvidence, String assistant, String sources, int branchTrim) {
        SQLiteDatabase db = getWritableDatabase();
        db.beginTransaction();
        try {
            ContentValues updated = new ContentValues();
            updated.put("updated", System.currentTimeMillis());
            if (branchTrim > 0) {
                // Copy the prefix and save the new exchange atomically. Never truncate the source.
                long source = chat;
                long count = android.database.DatabaseUtils.longForQuery(db,
                    "SELECT COUNT(*) FROM messages WHERE chat=?", args(source));
                long keep = count - 2L * branchTrim;
                if (source == 0 || keep < 0 || (keep & 1) != 0) throw new IllegalStateException("Invalid branch point");
                updated.put("title", "Branch · " + shorten(compact(user), 66));
                chat = db.insertOrThrow("chats", null, updated);
                db.execSQL("INSERT INTO messages(chat, role, body, sources) "
                    + "SELECT ?, role, body, sources FROM messages WHERE chat=? ORDER BY _id LIMIT ?",
                    new Object[]{chat, source, keep});
            } else if (chat == 0) {
                String title = compact(user);
                updated.put("title", shorten(title, 76));
                chat = db.insertOrThrow("chats", null, updated);
            } else if (db.update("chats", updated, "_id=?", args(chat)) != 1) {
                throw new IllegalStateException("This chat was deleted.");
            }
            insertMessage(db, chat, "user", user, photoEvidence);
            insertMessage(db, chat, "assistant", assistant, sources);
            db.setTransactionSuccessful();
            return chat;
        } finally {
            db.endTransaction();
        }
    }

    private static void insertMessage(SQLiteDatabase db, long chat, String role, String text, String sources) {
        ContentValues values = new ContentValues();
        values.put("chat", chat);
        values.put("role", role);
        values.put("body", text);
        values.put("sources", sources);
        db.insertOrThrow("messages", null, values);
    }

    ArrayList<JSONObject> readChat(long id) {
        ArrayList<JSONObject> messages = new ArrayList<>();
        if (id == 0) return messages;
        try (Cursor cursor = getReadableDatabase().query("messages", new String[] {"role", "body", "sources"},
                "chat=?", args(id), null, null, "_id")) {
            while (cursor.moveToNext()) {
                String role = cursor.getString(0);
                String body = cursor.getString(1);
                String sources = cursor.getString(2);
                if ("user".equals(role) && sources.isEmpty() && body.endsWith(" Only object labels were inferred.")) {
                    int photo = body.lastIndexOf("\n\nPhoto (center crop). Top object match: ");
                    if (photo >= 0 && body.indexOf(". Classifier score: ", photo) >= 0) {
                        sources = body.substring(photo + 2);
                        body = body.substring(0, photo);
                    }
                }
                messages.add(new JSONObject().put("role", role).put("content", body).put("sources", sources));
            }
        } catch (JSONException error) {
            throw new IllegalStateException(error);
        }
        return messages;
    }

    ArrayList<Entry> chats() {
        return searchChats("");
    }

    ArrayList<Entry> searchChats(String query) {
        ArrayList<Entry> result = new ArrayList<>();
        String q = query == null ? "" : query.trim();
        Cursor cursor = q.isEmpty()
            ? getReadableDatabase().query("chats", new String[] {"_id", "title", "updated"},
                null, null, null, null, "updated DESC, _id DESC")
            : getReadableDatabase().rawQuery(
                "SELECT DISTINCT c._id, c.title, c.updated FROM chats c LEFT JOIN messages m ON m.chat=c._id "
                + "WHERE c.title LIKE ? OR m.body LIKE ? ORDER BY c.updated DESC, c._id DESC",
                new String[] {"%" + q + "%", "%" + q + "%"});
        try (Cursor c = cursor) {
            while (c.moveToNext()) {
                String detail = java.text.DateFormat.getDateTimeInstance(
                    java.text.DateFormat.MEDIUM, java.text.DateFormat.SHORT).format(new Date(c.getLong(2)));
                result.add(new Entry(c.getLong(0), c.getString(1), detail));
            }
        }
        return result;
    }

    int chatCount() {
        try (Cursor c = getReadableDatabase().rawQuery("SELECT COUNT(*) FROM chats", null)) {
            return c.moveToFirst() ? c.getInt(0) : 0;
        }
    }

    int documentCount() {
        try (Cursor c = getReadableDatabase().rawQuery("SELECT COUNT(*) FROM documents", null)) {
            return c.moveToFirst() ? c.getInt(0) : 0;
        }
    }

    void clearAllChats() {
        getWritableDatabase().delete("chats", null, null);
    }

    void deleteChat(long id) {
        getWritableDatabase().delete("chats", "_id=?", args(id));
    }

    void renameChat(long id, String name) {
        String title = compact(name);
        if (title.isEmpty()) return;
        ContentValues values = new ContentValues();
        values.put("title", shorten(title, 76));
        getWritableDatabase().update("chats", values, "_id=?", args(id));
    }

    String exportChatMarkdown(long chatId) {
        if (chatId == 0) return "";
        String title = "PocketNPU Conversation";
        try (Cursor c = getReadableDatabase().query("chats", new String[] {"title"}, "_id=?", args(chatId), null, null, null)) {
            if (c.moveToFirst()) title = c.getString(0);
        }
        StringBuilder md = new StringBuilder("# ").append(title).append("\n\n");
        ArrayList<JSONObject> msgs = readChat(chatId);
        for (JSONObject m : msgs) {
            String role = "user".equals(m.optString("role")) ? "User" : "PocketNPU";
            md.append("## ").append(role).append("\n\n").append(m.optString("content", "")).append("\n\n");
            String src = m.optString("sources", "");
            if (!src.isEmpty()) {
                md.append("_Sources: ").append(src).append("_\n\n");
            }
        }
        return md.toString().trim();
    }

    void clearAllDocuments() {
        getWritableDatabase().delete("documents", null, null);
    }

    ArrayList<Entry> documents() {
        ArrayList<Entry> result = new ArrayList<>();
        try (Cursor cursor = getReadableDatabase().query("documents",
                new String[] {"_id", "name", "length(body)"}, null, null, null, null, "_id DESC")) {
            while (cursor.moveToNext()) {
                result.add(new Entry(cursor.getLong(0), cursor.getString(1), cursor.getInt(2) + " characters"));
            }
        }
        return result;
    }

    void addDocument(String name, String text) {
        if (text == null || text.trim().isEmpty() || text.length() > MAX_DOCUMENT_BYTES
                || text.getBytes(java.nio.charset.StandardCharsets.UTF_8).length > MAX_DOCUMENT_BYTES) {
            throw new IllegalArgumentException("Choose nonempty UTF-8 text up to 128 KiB.");
        }
        SQLiteDatabase db = getWritableDatabase();
        db.beginTransaction();
        try {
            try (Cursor cursor = db.rawQuery("SELECT COUNT(*) FROM documents", null)) {
                if (cursor.moveToFirst() && cursor.getInt(0) >= MAX_DOCUMENTS) {
                    throw new IllegalStateException("Remove a document before importing another.");
                }
            }
            ContentValues values = new ContentValues();
            values.put("name", shorten(name, 160));
            values.put("body", text);
            db.insertOrThrow("documents", null, values);
            db.setTransactionSuccessful();
        } finally {
            db.endTransaction();
        }
    }

    void deleteDocument(long id) {
        getWritableDatabase().delete("documents", "_id=?", args(id));
    }

    ArrayList<Excerpt> retrieve(String question) {
        Set<String> keywords = new HashSet<>();
        Matcher query = WORD.matcher(question.toLowerCase(Locale.ROOT));
        while (query.find() && keywords.size() < 48) {
            if (!COMMON.contains(query.group())) keywords.add(query.group());
        }
        ArrayList<Excerpt> result = new ArrayList<>();
        if (keywords.isEmpty()) return result;

        ArrayList<Excerpt> matches = new ArrayList<>();
        HashMap<String, Integer> frequencies = new HashMap<>();
        int chunkCount = 0;
        try (Cursor cursor = getReadableDatabase().query("documents",
                new String[] {"_id", "name", "body"}, null, null, null, null, "_id DESC")) {
            while (cursor.moveToNext()) {
                long docId = cursor.getLong(0);
                String name = cursor.getString(1);
                String text = cursor.getString(2);
                int start = 0;
                int section = 1;
                while (start < text.length()) {
                    int end = Math.min(start + CHUNK_SIZE, text.length());
                    if (end < text.length()) {
                        int boundary = text.lastIndexOf(' ', end);
                        if (boundary > start + CHUNK_SIZE / 2) end = boundary;
                        if (Character.isLowSurrogate(text.charAt(end))) end--;
                    }
                    String chunk = text.substring(start, end).trim();
                    HashMap<String, Integer> hits = new HashMap<>();
                    Matcher words = WORD.matcher(chunk.toLowerCase(Locale.ROOT));
                    while (words.find()) {
                        String word = words.group();
                        if (keywords.contains(word)) hits.merge(word, 1, Integer::sum);
                    }
                    for (String word : hits.keySet()) frequencies.merge(word, 1, Integer::sum);
                    if (!hits.isEmpty()) matches.add(new Excerpt(docId, name, section, chunk, hits));
                    chunkCount++;
                    if (end == text.length()) break;
                    start = end - OVERLAP;
                    if (Character.isLowSurrogate(text.charAt(start))) start++;
                    section++;
                }
            }
        }
        for (Excerpt match : matches) {
            for (Map.Entry<String, Integer> hit : match.hits.entrySet()) {
                match.score += Math.log1p((double) chunkCount / frequencies.get(hit.getKey()))
                    * Math.min(hit.getValue(), 3);
            }
        }
        matches.sort((a, b) -> Double.compare(b.score, a.score));
        for (Excerpt match : matches) {
            boolean overlapping = false;
            for (Excerpt selected : result) {
                if (selected.docId == match.docId && Math.abs(selected.section - match.section) <= 1) {
                    overlapping = true;
                    break;
                }
            }
            if (overlapping) continue;
            result.add(match);
            if (result.size() == 3) break;
        }
        return result;
    }

    static String compact(String text) {
        return text.replaceAll("\\s+", " ").trim();
    }

    static String shorten(String text, int max) {
        if (max <= 0) return "";
        if (text.length() <= max) return text;
        int end = max - 1;
        if (end > 0 && Character.isHighSurrogate(text.charAt(end - 1))) end--;
        return text.substring(0, end) + "…";
    }

    private static String[] args(long id) { return new String[] {Long.toString(id)}; }

    static final class Entry {
        final long id;
        final String name;
        final String detail;
        Entry(long id, String name, String detail) {
            this.id = id;
            this.name = name;
            this.detail = detail;
        }
    }

    static final class Excerpt {
        final long docId;
        final String name;
        final int section;
        final String text;
        final HashMap<String, Integer> hits;
        double score;
        Excerpt(long docId, String name, int section, String text, HashMap<String, Integer> hits) {
            this.docId = docId;
            this.name = name;
            this.section = section;
            this.text = text;
            this.hits = hits;
        }
    }
}
