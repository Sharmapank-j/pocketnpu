package com.pocketnpu.app;

import android.app.SearchManager;
import android.content.ComponentName;
import android.content.Intent;
import android.net.Uri;
import android.provider.CalendarContract;

import org.json.JSONException;
import org.json.JSONObject;
import org.json.JSONTokener;


/** Parse suggestions and prepare reviewable Android handoffs. This class never launches anything. */
final class ToolRequest {
    final String tool, value, subject, body;

    ToolRequest(String tool, String value, String subject, String body) {
        this.tool = tool;
        this.value = value;
        this.subject = subject;
        this.body = body;
    }

    static ToolRequest parse(String generation) {
        String text = generation.trim();
        if (text.startsWith("~~~") || text.startsWith("```")) {
            int line = text.indexOf('\n');
            String end = text.substring(0, 3);
            if (line < 0 || !text.endsWith(end) || line >= text.length() - 3) return null;
            text = text.substring(line + 1, text.length() - 3).trim();
        }
        try {
            JSONTokener reader = new JSONTokener(text);
            Object parsed = reader.nextValue();
            if (!(parsed instanceof JSONObject) || reader.nextClean() != 0) return null;
            JSONObject call = (JSONObject) parsed;
            if (!(call.opt("tool") instanceof String) || !(call.opt("value") instanceof String)) return null;
            String name = call.getString("tool");
            if (!name.matches("open_app|find_place|web_search|draft_email|calendar_event|share_text")) return null;
            String value = call.getString("value").trim();
            if (value.isEmpty() || value.length() > ("share_text".equals(name) ? 8192 : 512)) return null;
            return new ToolRequest(name, value, optional(call, "subject"), optional(call, "body"));
        } catch (JSONException invalid) {
            return null;
        }
    }

    private static String optional(JSONObject call, String field) {
        Object value = call.opt(field);
        return value instanceof String ? ChatStorage.shorten((String) value, 8192) : "";
    }

    static Intent launchApp(ComponentName selected) {
        return Intent.makeMainActivity(selected);
    }

    Intent handoff() {
        if (value.trim().isEmpty()) throw new IllegalArgumentException("Enter a value first.");
        switch (tool) {
            case "find_place":
                return new Intent(Intent.ACTION_VIEW, Uri.parse("geo:0,0?q=" + Uri.encode(value)));
            case "web_search":
                return new Intent(Intent.ACTION_WEB_SEARCH).putExtra(SearchManager.QUERY, value);
            case "draft_email":
                if (!android.util.Patterns.EMAIL_ADDRESS.matcher(value).matches()) {
                    throw new IllegalArgumentException("Enter one email address.");
                }
                Uri mail = Uri.parse("mailto:" + Uri.encode(value, "@") + "?subject=" + Uri.encode(subject)
                    + "&body=" + Uri.encode(body));
                return new Intent(Intent.ACTION_SENDTO, mail)
                    .putExtra(Intent.EXTRA_EMAIL, new String[] {value})
                    .putExtra(Intent.EXTRA_SUBJECT, subject).putExtra(Intent.EXTRA_TEXT, body);
            case "calendar_event":
                return new Intent(Intent.ACTION_INSERT)
                    .setDataAndType(CalendarContract.Events.CONTENT_URI, "vnd.android.cursor.dir/event")
                    .putExtra(CalendarContract.Events.TITLE, value);
            case "share_text":
                return Intent.createChooser(new Intent(Intent.ACTION_SEND).setType("text/plain")
                    .putExtra(Intent.EXTRA_TEXT, value), null);
            default:
                throw new IllegalArgumentException("Choose a supported tool.");
        }
    }
}
