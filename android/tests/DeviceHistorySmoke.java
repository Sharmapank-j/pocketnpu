package com.pocketnpu.app;

import android.content.Context;
import android.content.ContextWrapper;
import android.database.DatabaseErrorHandler;
import android.database.sqlite.SQLiteDatabase;
import java.io.File;

/** Exercises the installed app's storage code in a shell-owned, disposable directory. */
public final class DeviceHistorySmoke extends ContextWrapper {
    private final File folder;

    private DeviceHistorySmoke(File folder) {
        super(null);
        this.folder = folder;
    }

    @Override public Context getApplicationContext() { return this; }
    @Override public File getDatabasePath(String name) { return new File(folder, "history.db"); }
    @Override public SQLiteDatabase openOrCreateDatabase(String name, int mode,
            SQLiteDatabase.CursorFactory factory, DatabaseErrorHandler handler) {
        return SQLiteDatabase.openOrCreateDatabase(getDatabasePath(name).getPath(), factory, handler);
    }

    private static void check(boolean ok, String description) {
        if (!ok) throw new AssertionError(description);
    }

    public static void main(String[] args) throws Exception {
        File dir = new File(args[0]).getCanonicalFile();
        if (!dir.getPath().matches("/data/local/tmp/pnpu-chat-[a-zA-Z0-9]{6}")) {
            throw new IllegalArgumentException("Expected isolated history test folder");
        }
        DeviceHistorySmoke ctx = new DeviceHistorySmoke(dir);
        File db = ctx.getDatabasePath("");
        if (db.exists()) throw new IllegalStateException("Test database already exists");
        try (ChatStorage storage = new ChatStorage(ctx)) {
            long original = storage.saveTurn(0, "First", "", "One", "source", 0);
            storage.saveTurn(original, "Second", "", "Two", "", 0);
            storage.saveTurn(original, "Third", "", "Three", "", 0);
            long branch = storage.saveTurn(original, "Second edited", "", "Alternate", "", 2);
            check(branch != original, "Branch reused the original");
            check(storage.readChat(original).size() == 6, "Original was modified");
            check(storage.readChat(branch).size() == 4, "Incorrect prefix");
            check(storage.readChat(branch).get(1).getString("sources").equals("source"), "Source lost");
            check(storage.readChat(branch).get(3).getString("content").equals("Alternate"), "Wrong branch");
            long first = storage.saveTurn(original, "First", "", "Revised", "", 3);
            check(storage.readChat(first).size() == 2, "First-turn regeneration");
            try {
                storage.saveTurn(original, "bad", "", "bad", "", 4);
                throw new AssertionError("Invalid branch accepted");
            } catch (IllegalStateException expected) {
                check(storage.chats().size() == 3, "Unexpected chat after failed branch");
            }
            storage.renameChat(branch, "Unique title");
            check(storage.searchChats("Unique").size() == 1, "Rename or search failed");
            check(storage.exportChatMarkdown(branch).contains("Alternate"), "Export failed");
            storage.deleteChat(branch);
            check(storage.chats().size() == 2 && storage.readChat(original).size() == 6, "Delete crossed chats");
            System.out.println("Isolated history passed: edit, branch, regenerate, rollback, rename, search, export, delete.");
        } finally {
            SQLiteDatabase.deleteDatabase(db);
        }
    }
}
