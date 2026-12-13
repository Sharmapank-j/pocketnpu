package com.pocketnpu.app;

import android.app.Dialog;
import android.app.SearchManager;
import android.content.ActivityNotFoundException;
import android.content.ComponentName;
import android.content.Intent;
import android.content.pm.ResolveInfo;
import android.graphics.Color;
import android.graphics.drawable.ColorDrawable;
import android.net.Uri;
import android.provider.CalendarContract;
import android.text.Editable;
import android.text.InputFilter;
import android.text.InputType;
import android.text.TextWatcher;
import android.view.Gravity;
import android.view.View;
import android.view.Window;
import android.view.WindowManager;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ListView;
import android.widget.ScrollView;
import android.widget.TextView;
import java.text.Collator;
import java.text.DateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.TimeZone;
import org.json.JSONException;
import org.json.JSONObject;
import org.json.JSONTokener;

/** Native Android handoffs. Model suggestions and manual selections use the same editable forms. */
final class PhoneActions {
    enum Tool {
        APP("open_app", "Open an app", "App name", "Open", R.drawable.tool_apps, "open app ", "launch app ", "launch "),
        MAP("find_place", "Find a place", "Place or address", "Open map", R.drawable.tool_place, "find on maps ", "map of ", "directions to "),
        WEB("web_search", "Search the web", "Search terms", "Search", R.drawable.tool_search, "search the web for ", "web search ", "search online for "),
        EMAIL("draft_email", "Draft an email", "Recipient email address", "Open email draft", R.drawable.tool_mail, "draft email to ", "draft an email to ", "email "),
        EVENT("calendar_event", "Create an event", "Event title", "Open calendar", R.drawable.tool_calendar, "create an event ", "calendar event "),
        SHARE("share_text", "Share text", "Text to share", "Choose destination", R.drawable.tool_share, "share text ", "share this text ");

        final String id, title, hint, submit;
        final int icon;
        final String[] commands;
        Tool(String id, String title, String hint, String submit, int icon, String... commands) {
            this.id = id;
            this.title = title;
            this.hint = hint;
            this.submit = submit;
            this.icon = icon;
            this.commands = commands;
        }
    }

    static final String PLAN_INSTRUCTION =
        "Choose one Android tool for the user's request. Return only a JSON object with string fields " +
        "tool and value. open_app takes an app name, find_place a place or address, web_search a query, " +
        "draft_email a recipient email address (optional fields subject and body), calendar_event an event " +
        "title, and share_text the text to share. Use only details supplied by the user. " +
        "For unsupported requests return {\"tool\":\"none\",\"value\":\"\"}." +
        " If the user mentions a map, address or directions, select find_place. " +
        "If they want to use a named application, select open_app. Use web_search only for an online search. " +
        "Examples: \"Show Central Park on a map\" -> {\"tool\":\"find_place\",\"value\":\"Central Park\"}. " +
        "\"I want to use the clock application\" -> {\"tool\":\"open_app\",\"value\":\"Clock\"}.";

    private final MainActivity activity;
    private Dialog sheet;

    PhoneActions(MainActivity activity) {
        this.activity = activity;
    }

    void close() {
        if (sheet != null) sheet.dismiss();
        sheet = null;
    }

    void show() {
        LinearLayout body = column();
        if (activity.modelReadyForActions()) {
            row(body, "Describe an action", R.drawable.chat_core, true, activity::enterActionMode);
        }
        for (Tool tool : Tool.values()) {
            row(body, tool.title, tool.icon, false, () -> form(tool, "", "", "", ""));
        }
        row(body, "Local date and time", R.drawable.tool_time, false, this::time);
        row(body, "Connected MCP tools", R.drawable.chat_tools, false, activity::openMcpTools);
        open("Tools", body);
    }

    /** Fast paths for explicit commands. Ordinary conversation stays with the model. */
    boolean command(String request) {
        String text = request.trim();
        String lower = text.toLowerCase(Locale.ROOT);
        if (lower.startsWith("please ")) {
            text = text.substring(7).trim();
            lower = text.toLowerCase(Locale.ROOT);
        }
        for (Tool tool : Tool.values()) {
            for (String prefix : tool.commands) {
                if (lower.startsWith(prefix) && text.length() > prefix.length()) {
                    form(tool, text.substring(prefix.length()).trim(), "", "", request);
                    return true;
                }
            }
        }
        return false;
    }

    boolean suggestion(String generation, String request) {
        String text = generation.trim();
        if (text.startsWith("~~~") || text.startsWith("```")) {
            int line = text.indexOf('\n');
            String end = text.substring(0, 3);
            if (line < 0 || !text.endsWith(end) || line >= text.length()-3) return false;
            text = text.substring(line + 1, text.length() - 3).trim();
        }
        try {
            JSONTokener reader = new JSONTokener(text);
            Object parsed = reader.nextValue();
            if (!(parsed instanceof JSONObject) || reader.nextClean() != 0) return false;
            JSONObject call = (JSONObject) parsed;
            Object name = call.opt("tool");
            Object value = call.opt("value");
            if (!(name instanceof String) || !(value instanceof String) || ((String)value).length() > 8192) return false;
            for (Tool tool : Tool.values()) {
                if (tool.id.equals(name)) {
                    form(tool, (String)value, optional(call, "subject"), optional(call, "body"), request);
                    return true;
                }
            }
        } catch (JSONException ignored) {
            // The caller keeps the request and presents the manual tools.
        }
        return false;
    }

    private static String optional(JSONObject call, String field) {
        Object value = call.opt(field);
        return value instanceof String ? ChatStorage.shorten((String) value, 8192) : "";
    }

    private void form(Tool tool, String value, String subject, String bodyText, String command) {
        if (tool == Tool.APP) {
            apps(value, command);
            return;
        }
        LinearLayout body = column();
        EditText input = field(body, tool.hint, value, tool == Tool.SHARE, tool == Tool.EMAIL);
        EditText mailSubject = tool == Tool.EMAIL ? field(body, "Subject", subject, false, false) : null;
        EditText mailBody = tool == Tool.EMAIL ? field(body, "Message", bodyText, true, false) : null;
        Button go = button(body, tool.submit);
        go.setOnClickListener(v -> {
            String arg = input.getText().toString().trim();
            if (arg.isEmpty()) { input.setError(tool.hint); input.requestFocus(); return; }
            Intent intent;
            String status;
            switch (tool) {
                case MAP:
                    intent = new Intent(Intent.ACTION_VIEW, Uri.parse("geo:0,0?q=" + Uri.encode(arg)));
                    status = "Opened the map.";
                    break;
                case WEB:
                    intent = new Intent(Intent.ACTION_WEB_SEARCH).putExtra(SearchManager.QUERY, arg);
                    status = "Opened web search.";
                    break;
                case EMAIL:
                    if (!android.util.Patterns.EMAIL_ADDRESS.matcher(arg).matches()) {
                        input.setError("Enter one email address."); input.requestFocus(); return;
                    }
                    String title = mailSubject.getText().toString();
                    String message = mailBody.getText().toString();
                    Uri mail = Uri.parse("mailto:" + Uri.encode(arg, "@") + "?subject=" + Uri.encode(title)
                        + "&body=" + Uri.encode(message));
                    intent = new Intent(Intent.ACTION_SENDTO, mail)
                        .putExtra(Intent.EXTRA_SUBJECT, title).putExtra(Intent.EXTRA_TEXT, message);
                    status = "Opened the email draft.";
                    break;
                case EVENT:
                    intent = new Intent(Intent.ACTION_INSERT, CalendarContract.Events.CONTENT_URI)
                        .putExtra(CalendarContract.Events.TITLE, arg);
                    status = "Opened the calendar draft.";
                    break;
                case SHARE:
                    intent = shareIntent(arg);
                    status = "Opened sharing options.";
                    break;
                default: throw new AssertionError(tool);
            }
            launch(intent, status, command, go);
        });
        open(tool.title, body);
    }

    void shareReply(String reply, View source) {
        launch(shareIntent(reply), "Opened sharing options.", "", source);
    }

    private static Intent shareIntent(String text) {
        return Intent.createChooser(new Intent(Intent.ACTION_SEND).setType("text/plain")
            .putExtra(Intent.EXTRA_TEXT, text), null);
    }

    private void launch(Intent intent, String status, String command, View source) {
        try {
            activity.startActivity(intent);
            close();
            activity.actionLaunched(command, status);
        } catch (ActivityNotFoundException | SecurityException error) {
            if (source instanceof Button) ((Button) source).setError("No app on this device can open this action.");
            else activity.showFeedback("No app on this device can open this action.", true);
        }
    }

    private static final class AppEntry {
        final ComponentName component;
        final String name;
        AppEntry(String name, ComponentName component) { this.name = name; this.component = component; }
        @Override public String toString() { return name; }
    }

    private void apps(String initial, String command) {
        LinearLayout body = column();
        EditText query = field(body, "Search installed apps", initial, false, false);
        ListView list = new ListView(activity);
        list.setNestedScrollingEnabled(true);
        list.setContentDescription("Installed apps");
        body.addView(list, -1, Math.min(activity.dp(330), activity.getResources().getDisplayMetrics().heightPixels / 3));
        TextView empty = activity.label("Finding apps…", 14, MainActivity.MUTED, false);
        body.addView(empty);
        list.setEmptyView(empty);
        open("Open an app", body);
        activity.runLocal(() -> {
            Intent launcher = new Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER);
            List<AppEntry> entries = new ArrayList<>();
            for (ResolveInfo info : activity.getPackageManager().queryIntentActivities(launcher, 0)) {
                if (info.activityInfo == null || !info.activityInfo.exported
                        || activity.getPackageName().equals(info.activityInfo.packageName)) continue;
                ComponentName component = new ComponentName(info.activityInfo.packageName, info.activityInfo.name);
                entries.add(new AppEntry(info.loadLabel(activity.getPackageManager()).toString(), component));
            }
            Collator order = Collator.getInstance();
            entries.sort((a,b) -> order.compare(a.name,b.name));
            activity.postIfActive(() -> {
                if (!list.isAttachedToWindow()) return;
                ArrayAdapter<AppEntry> adapter = new ArrayAdapter<>(activity, android.R.layout.simple_list_item_1, entries);
                empty.setText("No matching apps.");
                list.setAdapter(adapter);
                adapter.getFilter().filter(query.getText());
                query.addTextChangedListener(new TextWatcher() {
                    public void beforeTextChanged(CharSequence t, int s, int n, int a) {}
                    public void onTextChanged(CharSequence t, int s, int b, int n) { adapter.getFilter().filter(t); }
                    public void afterTextChanged(Editable e) {}
                });
                list.setOnItemClickListener((parent, view, index, id) -> {
                    AppEntry app = adapter.getItem(index);
                    if (app == null) return;
                    Intent open = Intent.makeMainActivity(app.component);
                    launch(open, "Opened " + app.name + ".", command, view);
                });
            });
        });
    }

    private void time() {
        LinearLayout body = column();
        String value = DateFormat.getDateTimeInstance(DateFormat.FULL, DateFormat.SHORT).format(new Date())
            + " (" + TimeZone.getDefault().getID() + ")";
        TextView date = activity.label(value, 18, MainActivity.TEXT, false);
        date.setTextIsSelectable(true);
        body.addView(date);
        button(body, "Use in chat").setOnClickListener(v -> {
            close();
            activity.attachToolResult("Local date and time", value);
        });
        open("Local date and time", body);
    }

    private LinearLayout column() {
        LinearLayout column = new LinearLayout(activity);
        column.setOrientation(LinearLayout.VERTICAL);
        return column;
    }

    private void row(LinearLayout body, String title, int icon, boolean primary, Runnable action) {
        TextView row = activity.label(title, 16, primary ? MainActivity.ACCENT : MainActivity.TEXT, true);
        row.setMinHeight(activity.dp(52));
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setPadding(activity.dp(12), activity.dp(7), activity.dp(12), activity.dp(7));
        row.setCompoundDrawablesRelative(activity.tinted(icon, 21, primary ? MainActivity.ACCENT : MainActivity.MUTED),
            null, activity.tinted(R.drawable.chat_next, 16, MainActivity.MUTED), null);
        row.setCompoundDrawablePadding(activity.dp(12));
        row.setBackground(activity.touchSurface(MainActivity.SURFACE, 14, MainActivity.LINE));
        row.setOnClickListener(v -> { close(); action.run(); });
        row.setFocusable(true);
        LinearLayout.LayoutParams bounds = new LinearLayout.LayoutParams(-1, -2);
        bounds.bottomMargin = activity.dp(5);
        body.addView(row, bounds);
    }

    private EditText field(LinearLayout parent, String label, String value, boolean multiline, boolean email) {
        EditText field = new EditText(activity);
        field.setHint(label);
        field.setContentDescription(label);
        field.setTextColor(MainActivity.TEXT);
        field.setHintTextColor(MainActivity.MUTED);
        field.setTextSize(16);
        field.setSingleLine(!multiline);
        field.setMinHeight(activity.dp(50));
        field.setMaxLines(multiline ? 5 : 1);
        field.setInputType(InputType.TYPE_CLASS_TEXT | (email ? InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS :
            multiline ? InputType.TYPE_TEXT_FLAG_MULTI_LINE : InputType.TYPE_TEXT_FLAG_CAP_SENTENCES));
        field.setFilters(new InputFilter[]{new InputFilter.LengthFilter(multiline ? 8192 : 512)});
        field.setText(value);
        parent.addView(field, -1, -2);
        return field;
    }

    private Button button(LinearLayout body, String label) {
        Button button = new Button(activity);
        button.setText(label);
        button.setAllCaps(false);
        button.setTextColor(0xff101716);
        button.setBackground(activity.touchSurface(MainActivity.ACCENT, 16, MainActivity.ACCENT));
        LinearLayout.LayoutParams bounds = new LinearLayout.LayoutParams(-1, -2);
        bounds.topMargin = activity.dp(10);
        body.addView(button, bounds);
        return button;
    }

    private void open(String title, LinearLayout body) {
        close();
        Dialog current = new Dialog(activity);
        current.requestWindowFeature(Window.FEATURE_NO_TITLE);
        LinearLayout panel = column();
        panel.setFocusableInTouchMode(true);
        panel.setPadding(activity.dp(16),activity.dp(10),activity.dp(16),activity.dp(16));
        panel.setBackground(activity.surface(MainActivity.SURFACE, 24, MainActivity.LINE));
        LinearLayout head = new LinearLayout(activity);
        head.setGravity(Gravity.CENTER_VERTICAL);
        TextView heading = activity.label(title, 22, MainActivity.TEXT, true);
        heading.setAccessibilityHeading(true);
        head.addView(heading,new LinearLayout.LayoutParams(0,-2,1));
        android.widget.ImageButton dismiss = activity.iconButton("Close tools", R.drawable.tool_close, false);
        dismiss.setBackground(activity.touchSurface(MainActivity.SURFACE,24,MainActivity.SURFACE));
        dismiss.setOnClickListener(v -> current.dismiss());
        head.addView(dismiss, activity.dp(48), activity.dp(48));
        panel.addView(head, -1, -2);
        ScrollView scroll = new ScrollView(activity);
        scroll.setFillViewport(false);
        scroll.addView(body);
        panel.addView(scroll, new LinearLayout.LayoutParams(-1, -2, 1));
        current.setContentView(panel);
        current.setOnDismissListener(d -> { if (sheet == current) sheet = null; });
        sheet = current;
        Window window = current.getWindow();
        window.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
        window.setGravity(Gravity.BOTTOM | Gravity.CENTER_HORIZONTAL);
        window.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE
            | WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_HIDDEN);
        window.setLayout(Math.min(activity.dp(580), activity.getResources().getDisplayMetrics().widthPixels), -2);
        current.show();
        panel.requestFocus();
        activity.reveal(panel, 14);
    }
}

