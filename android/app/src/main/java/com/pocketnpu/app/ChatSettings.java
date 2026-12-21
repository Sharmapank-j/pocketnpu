package com.pocketnpu.app;

import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.net.Uri;
import android.text.InputFilter;
import android.text.InputType;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Switch;
import android.widget.TextView;

import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

final class ChatSettings {
    static final int PICK_DOCUMENTS = 2;
    private final MainActivity activity;
    private final SharedPreferences preferences;
    private final ChatStorage storage;
    private final ExecutorService network = Executors.newSingleThreadExecutor();
    private AlertDialog panel;

    ChatSettings(MainActivity activity, SharedPreferences preferences, ChatStorage storage) {
        this.activity = activity;
        this.preferences = preferences;
        this.storage = storage;
    }

    void conversationSettings() {
        LinearLayout content = column();
        action(content, "Chat history", v -> {
            panel.dismiss();
            activity.showHistory();
        });
        heading(content, "Memory");
        Switch memory = toggle(content, "Use memory across chats", preferences.getBoolean("memory_on", false));
        EditText notes = field(content, "Memory notes", preferences.getString("memory", ""), 1000, 3);
        notes.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE
            | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        notes.setContentDescription("Memory notes");
        openPage("Conversation", content, false, "Save memory", () -> {
            preferences.edit().putBoolean("memory_on", memory.isChecked())
                .putString("memory", notes.getText().toString().trim()).apply();
            activity.showFeedback("Memory saved.", false);
        });
    }

    void documentSettings() {
        LinearLayout content = column();
        content.addView(activity.label("Find matching passages on this device and show their sources below each reply.", 14, MainActivity.MUTED, false));
        Switch rag = toggle(content, "Search imported documents", preferences.getBoolean("rag_on", false));
        rag.setOnCheckedChangeListener((v, checked) -> preferences.edit().putBoolean("rag_on", checked).apply());
        String formats = "UTF-8 text, Markdown or CSV · " + ChatStorage.MAX_DOCUMENTS
            + " files · " + ChatStorage.MAX_DOCUMENT_BYTES / 1024 + " KiB per file";
        TextView limits = activity.label(formats, 14, MainActivity.MUTED, false);
        limits.setPadding(0, activity.dp(4), 0, activity.dp(8));
        content.addView(limits);
        action(content, "Import text documents", v -> {
            panel.dismiss();
            Intent picker = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            picker.addCategory(Intent.CATEGORY_OPENABLE);
            picker.setType("*/*");
            picker.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
            activity.startActivityForResult(picker, PICK_DOCUMENTS);
        });
        action(content, "Manage documents", v -> documents());
        heading(content, "Test document search");
        EditText query = field(content, "Search for a phrase", "", 256, 1);
        TextView preview = activity.label("", 13, MainActivity.MUTED, false);
        preview.setTextIsSelectable(true);
        preview.setPadding(0, activity.dp(12), 0, 0);
        action(content, "Preview matching passages", v -> {
            String term = query.getText().toString().trim();
            if (term.isEmpty()) {
                query.setError("Enter a search term.");
                return;
            }
            preview.setText("Searching locally…");
            activity.runLocal(() -> {
                ArrayList<ChatStorage.Excerpt> matches = storage.retrieve(term);
                StringBuilder result = new StringBuilder();
                for (ChatStorage.Excerpt match : matches) {
                    if (result.length() > 0) result.append("\n\n");
                    result.append(match.name).append(" · section ").append(match.section)
                        .append("\n").append(ChatStorage.shorten(match.text, 260));
                }
                activity.postIfActive(() -> {
                    if (preview.isAttachedToWindow()) preview.setText(result.length() == 0
                        ? "No matching passages in imported documents." : result.toString());
                });
            });
        });
        content.addView(preview);
        openPage("Document search (RAG)", content, false, null, null);
    }

    void mcpSettings() {
        LinearLayout settings = column();
        settings.addView(activity.label("Discover tools on a server you trust. Review each call before sending it. Tokens are used for this connection only.", 14, MainActivity.MUTED, false));
        heading(settings, "Server connection");
        EditText url = field(settings, "Server URL", preferences.getString("mcp_endpoint", ""), 2048, 1);
        url.setId(R.id.mcp_endpoint);
        url.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        url.setContentDescription("MCP server URL");
        TextView message = activity.label("", 14, activity.tokens().error, false);
        message.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        message.setVisibility(View.GONE);
        message.setPadding(0, activity.dp(4), 0, 0);
        settings.addView(message, -1, -2);
        url.addTextChangedListener(new android.text.TextWatcher() {
            public void beforeTextChanged(CharSequence text, int start, int count, int after) {}
            public void onTextChanged(CharSequence text, int start, int before, int count) {}
            public void afterTextChanged(android.text.Editable text) { message.setVisibility(View.GONE); }
        });
        EditText token = field(settings, "Bearer token (optional)", "", 4096, 1);
        token.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        token.setContentDescription("MCP bearer token");
        token.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
        token.setSaveEnabled(false);
        Button discover = action(settings, "Discover tools", null);
        Button clear = action(settings, "Clear saved server", v -> {
            preferences.edit().remove("mcp_endpoint").apply();
            url.setText("");
            token.setText("");
            v.setVisibility(View.GONE);
            activity.showFeedback("Saved MCP server cleared.", false);
        });
        if (url.length() == 0) clear.setVisibility(View.GONE);
        discover.setOnClickListener(v -> {
            String endpoint = url.getText().toString().trim();
            String bearer = token.getText().toString();
            final java.net.URL target;
            try {
                target = McpConnection.endpoint(endpoint);
            } catch (Exception invalid) {
                message.setVisibility(View.VISIBLE);
                message.setText(endpoint.isEmpty() ? "Enter the MCP server URL."
                    : invalid instanceof java.net.URISyntaxException ? "Check the server URL for invalid characters."
                    : errorMessage(invalid));
                return;
            }
            final AlertDialog page = panel;
            token.setText("");
            message.setVisibility(View.GONE);
            discover.setText("Discovering tools…");
            discover.setEnabled(false);
            clear.setEnabled(false);
            url.setEnabled(false);
            token.setEnabled(false);
            network.execute(() -> {
                try (McpConnection connection = new McpConnection(target, bearer)) {
                    ArrayList<McpConnection.Tool> tools = connection.listTools();
                    activity.postIfActive(() -> {
                        if (panel != page || !page.isShowing()) return;
                        preferences.edit().putString("mcp_endpoint", endpoint).apply();
                        page.dismiss();
                        showTools(target, bearer, tools);
                    });
                } catch (Exception failure) {
                    activity.postIfActive(() -> {
                        if (panel != page || !page.isShowing()) return;
                        discover.setText("Discover tools");
                        discover.setEnabled(true);
                        clear.setEnabled(true);
                        url.setEnabled(true);
                        token.setEnabled(true);
                        message.setVisibility(View.VISIBLE);
                        message.setText(errorMessage(failure));
                    });
                }
            });
        });

        openPage("MCP tools", settings, false, null, null);
    }

    static final String[] PROFILE_VALUES = {
        "balanced", "max-performance", "battery-saver", "low-ram",
        "ultra-low-ram", "storage-streaming", "offline-only", "cloud-assisted"
    };
    static final String[] PROFILE_LABELS = {
        "Balanced (adaptive default)", "Max performance", "Battery saver",
        "Low RAM (~128-300 MiB cache)", "Ultra-low RAM (~32-128 MiB cache)",
        "Storage streaming", "Offline only", "Cloud assisted"
    };
    static final String[] MTP_VALUES = {"auto", "enable", "disable"};
    static final String[] MTP_LABELS = {"Auto (safe <=8 GiB default)", "Force enable", "Force disable"};

    private static int indexOfString(String[] arr, String target) {
        for (int i = 0; i < arr.length; i++) {
            if (arr[i].equals(target)) return i;
        }
        return 0;
    }

    void generationSettings() {
        LinearLayout content = column();
        heading(content, "Model bundle");
        content.addView(activity.label(activity.modelDescription(), 14, MainActivity.MUTED, false));
        Button model = action(content, "Choose GGUF model or shards", v -> {
            panel.dismiss();
            activity.pickModel();
        });
        model.setId(R.id.choose_model);

        heading(content, "Operating profile");
        String curProfile = preferences.getString("operating_profile", "balanced");
        android.widget.Spinner profileSpinner = choices(content, PROFILE_LABELS, indexOfString(PROFILE_VALUES, curProfile));
        profileSpinner.setContentDescription("Operating profile");

        heading(content, "Speculative MTP head");
        String curMtp = preferences.getString("mtp_policy", "auto");
        android.widget.Spinner mtpSpinner = choices(content, MTP_LABELS, indexOfString(MTP_VALUES, curMtp));
        mtpSpinner.setContentDescription("Speculative MTP head");

        heading(content, "Context window");
        android.widget.Spinner context = choices(content, new String[]{"1,024 tokens", "2,048 tokens", "4,096 tokens", "8,192 tokens"},
            Integer.numberOfTrailingZeros(preferences.getInt("context_length", 2048)) - 10);
        heading(content, "Maximum reply");
        android.widget.Spinner length = choices(content, new String[]{"64 tokens", "128 tokens", "256 tokens", "512 tokens", "1,024 tokens"},
            Integer.numberOfTrailingZeros(preferences.getInt("reply_limit", 256)) - 6);
        heading(content, "Custom instructions");
        EditText instructions = field(content, "How should PocketNPU respond?",
            preferences.getString("instructions", ""), 1500, 3);
        context.setContentDescription("Context window");
        length.setContentDescription("Maximum reply");
        instructions.setContentDescription("Custom instructions");
        openPage("Generation settings", content, false, "Save", () -> {
            String nextProfile = PROFILE_VALUES[profileSpinner.getSelectedItemPosition()];
            String nextMtp = MTP_VALUES[mtpSpinner.getSelectedItemPosition()];
            int curCtx = preferences.getInt("context_length", 2048);
            int nextCtx = 1024 << context.getSelectedItemPosition();
            boolean reloadNeeded = !nextProfile.equals(curProfile) || !nextMtp.equals(curMtp) || nextCtx != curCtx;
            preferences.edit()
                .putString("operating_profile", nextProfile)
                .putString("mtp_policy", nextMtp)
                .putInt("context_length", nextCtx)
                .putInt("reply_limit", 64 << length.getSelectedItemPosition())
                .putString("instructions", instructions.getText().toString().trim()).apply();
            if (reloadNeeded) activity.reloadSavedModel();
        });
    }

    private void openPage(String title, LinearLayout content, boolean home, String saveLabel, Runnable save) {
        if (panel != null) panel.dismiss();
        content.setFocusableInTouchMode(true);
        ScrollView scroll = new ScrollView(activity);
        scroll.setBackgroundColor(activity.tokens().bgPrimary);
        scroll.addView(content);
        AlertDialog.Builder dialog = new AlertDialog.Builder(activity, activity.tokens().isDark ? android.R.style.Theme_Material_Dialog_Alert : android.R.style.Theme_Material_Light_Dialog_Alert).setTitle(title).setView(scroll);
        if (home) {
            dialog.setPositiveButton("Done", null);
        } else {
            dialog.setNegativeButton(save == null ? "Done" : "Cancel", null);
            if (save != null) {
                dialog.setPositiveButton(saveLabel, (d, w) -> {
                    save.run();
                });
            }
        }
        panel = dialog.create();
        panel.setOnDismissListener(d -> activity.refreshSettings());
        panel.setCanceledOnTouchOutside(home);
        panel.getWindow().setSoftInputMode(android.view.WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE
            | android.view.WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_HIDDEN);
        panel.show();
        panel.getWindow().setBackgroundDrawable(activity.surface(activity.tokens().bgPrimary, 22, MainActivity.LINE));
        content.requestFocus();
    }

    private android.widget.Spinner choices(LinearLayout parent, String[] options, int selected) {
        android.widget.Spinner spinner = new android.widget.Spinner(activity);
        com.pocketnpu.app.ui.UiKit.styleSpinner(spinner, activity.tokens(), options, selected);
        parent.addView(spinner, -1, -2);
        return spinner;
    }

    void close() {
        if (panel != null) panel.dismiss();
        network.shutdownNow();
    }

    private void showTools(java.net.URL target, String bearer, ArrayList<McpConnection.Tool> tools) {
        if (tools.isEmpty()) {
            activity.showFeedback("This server returned no tools.", false);
            return;
        }
        activity.chatScreen().setStatus("", false);
        String[] names = new String[tools.size()];
        for (int i = 0; i < names.length; i++) names[i] = tools.get(i).name;
        new AlertDialog.Builder(activity, activity.tokens().isDark ? android.R.style.Theme_Material_Dialog_Alert : android.R.style.Theme_Material_Light_Dialog_Alert).setTitle("MCP tools · " + target.getHost())
            .setItems(names, (dialog, index) -> configureTool(target, bearer, tools.get(index)))
            .setNegativeButton("Close", null).show();
    }

    private void configureTool(java.net.URL target, String bearer, McpConnection.Tool tool) {
        LinearLayout content = column();
        ScrollView scroll = new ScrollView(activity);
        scroll.setBackgroundColor(activity.tokens().bgPrimary);
        scroll.addView(content);
        if (!tool.description.isEmpty()) {
            content.addView(activity.label(ChatStorage.shorten(tool.description, 1200), 14, MainActivity.TEXT, false));
        }
        if (tool.schema != null) {
            TextView schema = activity.label(ChatStorage.shorten(tool.schema.toString(), 1800), 13, MainActivity.MUTED, false);
            schema.setTextIsSelectable(true);
            content.addView(schema);
        }
        EditText arguments = field(content, "JSON arguments", "{}", 8192, 4);
        arguments.setId(R.id.mcp_arguments);
        arguments.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE
            | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        AlertDialog dialog = new AlertDialog.Builder(activity, activity.tokens().isDark ? android.R.style.Theme_Material_Dialog_Alert : android.R.style.Theme_Material_Light_Dialog_Alert)
            .setTitle(ChatStorage.shorten(tool.name, 96))
            .setView(scroll).setNegativeButton("Cancel", null)
            .setPositiveButton("Review call", null).create();
        dialog.show();
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v -> {
            try {
                org.json.JSONTokener parser = new org.json.JSONTokener(arguments.getText().toString());
                Object parsed = parser.nextValue();
                if (!(parsed instanceof JSONObject) || parser.nextClean() != 0) throw new JSONException("Invalid arguments");
                JSONObject args = (JSONObject) parsed;
                dialog.dismiss();
                reviewCall(target, bearer, tool, args);
            } catch (JSONException error) {
                arguments.setError("Enter a JSON object such as {}.");
            }
        });
    }

    private void reviewCall(java.net.URL target, String bearer, McpConnection.Tool tool, JSONObject args) {
        new AlertDialog.Builder(activity, activity.tokens().isDark ? android.R.style.Theme_Material_Dialog_Alert : android.R.style.Theme_Material_Light_Dialog_Alert).setTitle("Run " + ChatStorage.shorten(tool.name, 80) + "?")
            .setMessage("Send these arguments to " + target.toExternalForm() + "?\n\n" + args)
            .setNegativeButton("Cancel", null).setPositiveButton("Run tool", (d, w) -> {
                activity.showFeedback("Running MCP tool…", false);
                network.execute(() -> {
                    try (McpConnection connection = new McpConnection(target, bearer)) {
                        String output = connection.run(tool, args);
                        activity.postIfActive(() -> new AlertDialog.Builder(activity, activity.tokens().isDark ? android.R.style.Theme_Material_Dialog_Alert : android.R.style.Theme_Material_Light_Dialog_Alert)
                            .setTitle(ChatStorage.shorten(tool.name, 96))
                            .setMessage(output)
                            .setNegativeButton("Close", null)
                            .setPositiveButton("Attach to next message", (r, b) ->
                                activity.attachToolResult(tool.name, output)).show());
                    } catch (Exception failure) {
                        activity.postIfActive(() -> activity.showFeedback(errorMessage(failure), true));
                    }
                });
            }).show();
    }

    private void documents() {
        final AlertDialog page = panel;
        activity.runLocal(() -> {
            ArrayList<ChatStorage.Entry> docs = storage.documents();
            activity.postIfActive(() -> {
                if (panel != page || !page.isShowing()) return;
                String[] labels = new String[docs.size()];
                for (int i = 0; i < labels.length; i++) {
                    labels[i] = docs.get(i).name + "\n" + docs.get(i).detail;
                }
                AlertDialog.Builder dialog = new AlertDialog.Builder(activity, activity.tokens().isDark ? android.R.style.Theme_Material_Dialog_Alert : android.R.style.Theme_Material_Light_Dialog_Alert).setTitle("Imported documents")
                    .setNegativeButton("Done", null);
                if (docs.isEmpty()) dialog.setMessage("Import UTF-8 text, Markdown, or CSV files up to 128 KB each.");
                else dialog.setItems(labels, (d, i) -> {
                    ChatStorage.Entry doc = docs.get(i);
                    new AlertDialog.Builder(activity, activity.tokens().isDark ? android.R.style.Theme_Material_Dialog_Alert : android.R.style.Theme_Material_Light_Dialog_Alert).setTitle("Remove document?")
                        .setMessage(doc.name).setNegativeButton("Cancel", null)
                        .setPositiveButton("Remove", (confirm, button) -> activity.runLocal(() -> {
                            storage.deleteDocument(doc.id);
                            activity.postIfActive(() -> activity.showFeedback("Document removed.", false));
                        })).show();
                });
                dialog.show();
            });
        });
    }

    void importDocuments(Intent data) {
        ArrayList<Uri> uris = new ArrayList<>();
        if (data.getClipData() != null) {
            for (int i = 0; i < Math.min(ChatStorage.MAX_DOCUMENTS, data.getClipData().getItemCount()); i++) {
                Uri uri = data.getClipData().getItemAt(i).getUri();
                if (uri != null && !uris.contains(uri)) uris.add(uri);
            }
        } else if (data.getData() != null) {
            uris.add(data.getData());
        }
        if (uris.isEmpty()) return;
        activity.runLocal(() -> {
            int count = 0;
            String lastError = "";
            for (Uri uri : uris) {
                try {
                    storage.addDocument(activity.fileName(uri, "Imported text"), readText(uri));
                    count++;
                } catch (Exception error) {
                    lastError = errorMessage(error);
                }
            }
            String feedback = count + " document" + (count == 1 ? "" : "s") + " imported."
                + (lastError.isEmpty() ? "" : " " + lastError);
            boolean failed = count == 0;
            activity.postIfActive(() -> {
                activity.refreshSettings();
                activity.showFeedback(feedback, failed);
            });
        });
    }

    private String readText(Uri uri) throws IOException {
        try (InputStream stream = activity.getContentResolver().openInputStream(uri)) {
            if (stream == null) throw new IOException("Could not open the selected file.");
            ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            byte[] block = new byte[4096];
            int count;
            while ((count = stream.read(block)) != -1) {
                if (bytes.size() + count > ChatStorage.MAX_DOCUMENT_BYTES) {
                    throw new IOException("Choose a text file of 128 KB or less.");
                }
                bytes.write(block, 0, count);
            }
            final String decoded;
            try {
                decoded = StandardCharsets.UTF_8.newDecoder().decode(ByteBuffer.wrap(bytes.toByteArray())).toString();
            } catch (java.nio.charset.CharacterCodingException invalid) {
                throw new IOException("Choose a UTF-8 text file.");
            }
            String text = (decoded.startsWith("\uFEFF") ? decoded.substring(1) : decoded).trim();
            if (text.isEmpty() || text.chars().anyMatch(c -> c < 32 && c != 9 && c != 10 && c != 13)
                    || text.startsWith("%PDF-")) {
                throw new IOException("Choose a text, Markdown, or CSV file with content.");
            }
            return text;
        }
    }

    private LinearLayout column() {
        LinearLayout view = new LinearLayout(activity);
        view.setOrientation(LinearLayout.VERTICAL);
        int inset = activity.dp(21);
        view.setPadding(inset, activity.dp(8), inset, inset);
        return view;
    }

    private void heading(LinearLayout parent, String title) {
        TextView heading = activity.label(title, 15, activity.tokens().accentSecondary, true);
        heading.setPadding(0, activity.dp(18), 0, activity.dp(5));
        heading.setAccessibilityHeading(true);
        parent.addView(heading, -1, -2);
    }

    private Button action(LinearLayout parent, String text, View.OnClickListener listener) {
        Button button = activity.button(text, false);
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(-1, -2);
        button.setMinHeight(activity.dp(48));
        params.topMargin = activity.dp(8);
        parent.addView(button, params);
        button.setOnClickListener(listener);
        return button;
    }

    private Switch toggle(LinearLayout parent, String text, boolean checked) {
        Switch view = new Switch(activity);
        com.pocketnpu.app.ui.UiKit.styleSwitch(view, activity.tokens());
        view.setText(text);
        view.setTextColor(MainActivity.TEXT);
        view.setChecked(checked);
        view.setMinHeight(activity.dp(48));
        parent.addView(view, -1, -2);
        return view;
    }

    private EditText field(LinearLayout parent, String hint, String value, int max, int lines) {
        EditText view = new EditText(activity);
        view.setHint(hint);
        view.setText(value);
        view.setTextColor(MainActivity.TEXT);
        view.setHintTextColor(MainActivity.MUTED);
        view.setTextSize(15);
        view.setImeOptions(android.view.inputmethod.EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING);
        view.setSingleLine(lines == 1);
        view.setMinHeight(activity.dp(48));
        view.setMinLines(lines);
        view.setMaxLines(lines == 1 ? 1 : Math.max(lines, 5));
        view.setFilters(new InputFilter[] {new InputFilter.LengthFilter(max)});
        view.setPadding(activity.dp(12), activity.dp(8), activity.dp(12), activity.dp(8));
        view.setBackground(activity.surface(MainActivity.SURFACE, 10, MainActivity.LINE));
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(-1, -2);
        params.topMargin = activity.dp(8);
        parent.addView(view, params);
        return view;
    }

    private static String errorMessage(Exception error) {
        String detail = error.getMessage();
        return detail == null || detail.isEmpty() ? "The operation failed." : ChatStorage.shorten(detail, 240);
    }
}
