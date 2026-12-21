package com.pocketnpu.app;

import android.app.AlertDialog;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Typeface;
import android.net.Uri;
import android.speech.RecognizerIntent;
import android.text.Editable;
import android.text.InputFilter;
import android.text.InputType;
import android.text.TextWatcher;
import android.text.TextUtils;
import android.view.Gravity;
import android.view.View;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.InputMethodManager;
import android.widget.EditText;
import android.widget.ImageButton;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import com.pocketnpu.app.ui.DesignTokens;
import com.pocketnpu.app.ui.MarkdownRenderer;
import com.pocketnpu.app.ui.UiKit;
import com.pocketnpu.engine.BundleInspectResult;
import com.pocketnpu.engine.EngineCallbacks;
import com.pocketnpu.engine.EngineTurnRequest;
import com.pocketnpu.engine.EngineTurnResult;
import com.pocketnpu.engine.StorageInspector;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.Locale;

/**
 * Conversational AI screen with streaming Markdown/math/code blocks, reasoning toggle,
 * edit/regenerate/copy actions, multimodal attachments, and expandable live inference telemetry.
 */
final class ChatScreen {
    private static final int MAX_HISTORY_TURNS = 24;
    static final int PICK_PHOTO = 3;
    static final int PICK_VOICE = 4;

    private final MainActivity activity;
    private DesignTokens t;

    private ScrollView scroll;
    private LinearLayout messages;
    private View welcome;
    private TextView modelChipText, modelMetaText, statusView, telemetrySummary, telemetryDetail;
    private View telemetryCard, chatHeader, spacer;
    private LinearLayout composer, controls;
    private boolean compactTyping;
    private boolean telemetryExpanded = false;
    private TextView modeChip, sharedChip, attachedChip, photoChip;
    private ImageButton addPhoto, voiceBtn, sendBtn, toolsBtn, historyBtn, newChatBtn;
    private EditText input;

    private final ArrayList<JSONObject> history = new ArrayList<>();
    private final StringBuilder streamBuf = new StringBuilder();
    private long lastStreamRenderMs = 0L;
    private TextView activeStreamBubble;
    private LinearLayout activeStreamRow;
    private View activeUserRow;

    private long chatId;
    private int branchTrim;
    private boolean restoringChat;
    private final android.util.LongSparseArray<String> drafts = new android.util.LongSparseArray<>();
    private final android.util.LongSparseArray<Integer> draftBranches = new android.util.LongSparseArray<>();
    private TextView branchChip;
    private int renderedChars;
    private boolean followOutput = true;
    private View modelSelector;

    boolean isBusy() { return busy || loadingChat || readingPhoto; }

    void saveState(android.os.Bundle state) {
        state.putString("draft_text", busy && pendingDraft != null ? pendingDraft : input.getText().toString());
        state.putInt("branch_trim", branchTrim);
        state.putLong("draft_chat", chatId);
        state.putBoolean("details_open", telemetryExpanded);
    }

    void restoreState(android.os.Bundle state, long savedChat) {
        if (state == null || state.getLong("draft_chat") != savedChat) return;
        restoringChat = savedChat != 0;
        input.setText(state.getString("draft_text", ""));
        input.setSelection(input.length());
        branchTrim = state.getInt("branch_trim", 0);
        telemetryExpanded = state.getBoolean("details_open");
        telemetryDetail.setVisibility(telemetryExpanded ? View.VISIBLE : View.GONE);
        updateActions();
    }
    private boolean resetOnNextTurn = true;
    private long preparationId;
    private boolean busy, preparing, saving, loadingChat, readingPhoto, actionMode;
    private String pendingUser = "";
    private String pendingDraft = null;
    private String pendingTool = "";
    private String pendingSources = "";
    private String toolAttachment = "";
    private String photoEvidence = "";
    private byte[] photoPacket;
    private android.graphics.Bitmap photoThumbnail;
    private String photoName = "";
    private String attachedToolName = "";
    private boolean noDocumentMatches;
    private String sharedText = "";
    private Uri sharedImage;
    private String planningRequest;

    ChatScreen(MainActivity activity, DesignTokens t) {
        this.activity = activity;
        this.t = t;
    }

    View buildView(DesignTokens tokens) {
        String draft = input == null ? "" : input.getText().toString();
        this.t = tokens;
        LinearLayout root = new LinearLayout(activity);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(t.bgPrimary);

        // Top Bar
        LinearLayout header = new LinearLayout(activity);
        chatHeader = header;
        header.setGravity(Gravity.CENTER_VERTICAL);
        header.setBackgroundColor(t.bgSecondary);
        header.setPadding(dp(8), dp(6), dp(8), dp(6));

        historyBtn = UiKit.iconButton(activity, t, "Search chat history", R.drawable.chat_history, false);
        historyBtn.setId(R.id.chat_history);
        historyBtn.setOnClickListener(v -> showHistory());
        header.addView(historyBtn, dp(48), dp(48));

        LinearLayout modelPill = new LinearLayout(activity);
        modelPill.setOrientation(LinearLayout.VERTICAL);
        modelPill.setMinimumHeight(dp(48));
        modelPill.setGravity(Gravity.CENTER_VERTICAL);
        modelPill.setPadding(dp(10), dp(4), dp(10), dp(4));
        modelPill.setBackground(UiKit.touchSurface(activity, t, t.surface, 12, t.border));
        modelPill.setOnClickListener(v -> activity.navigateTo(MainActivity.Tab.MODELS));
        modelSelector = modelPill;
        modelChipText = UiKit.label(activity, activity.engine().activeModelLabel(), 14, t.textPrimary, true);
        modelChipText.setSingleLine(true);
        modelChipText.setEllipsize(TextUtils.TruncateAt.END);
        modelMetaText = UiKit.label(activity, "Choose a model", 12, t.textSecondary, false);
        modelMetaText.setSingleLine(true);
        modelMetaText.setEllipsize(TextUtils.TruncateAt.END);
        LinearLayout selector = new LinearLayout(activity);
        selector.setGravity(Gravity.CENTER_VERTICAL);
        selector.addView(modelChipText, new LinearLayout.LayoutParams(0, -2, 1));
        ImageView chevron = new ImageView(activity);
        chevron.setImageDrawable(UiKit.tintedIcon(activity, R.drawable.chat_chevron, 18, t.textSecondary));
        selector.addView(chevron, dp(18), dp(18));
        modelPill.addView(selector);
        modelPill.addView(modelMetaText);
        LinearLayout.LayoutParams mplp = new LinearLayout.LayoutParams(0, -2, 1f);
        mplp.setMarginStart(dp(6));
        mplp.setMarginEnd(dp(6));
        header.addView(modelPill, mplp);

        newChatBtn = UiKit.iconButton(activity, t, "New chat", R.drawable.chat_compose, false);
        newChatBtn.setId(R.id.new_chat);
        newChatBtn.setOnClickListener(v -> resetChat());
        header.addView(newChatBtn, dp(48), dp(48));
        root.addView(header);
        root.addView(UiKit.divider(activity, t));

        // Expandable Live Inference Performance Bar
        LinearLayout teleCard = new LinearLayout(activity);
        teleCard.setOrientation(LinearLayout.VERTICAL);
        teleCard.setBackgroundColor(t.bgSecondary);
        teleCard.setPadding(dp(14), dp(6), dp(14), dp(6));
        teleCard.setMinimumHeight(dp(44));
        teleCard.setGravity(Gravity.CENTER_VERTICAL);
        teleCard.setOnClickListener(v -> {
            telemetryExpanded = !telemetryExpanded;
            telemetryDetail.setVisibility(telemetryExpanded ? View.VISIBLE : View.GONE);
            refreshHeaderAndTelemetry();
        });
        telemetrySummary = UiKit.label(activity, "", 12, t.textSecondary, false);
        telemetryDetail = UiKit.monoLabel(activity, "", 11, t.textSecondary);
        telemetryDetail.setVisibility(telemetryExpanded ? View.VISIBLE : View.GONE);
        telemetryDetail.setPadding(0, dp(3), 0, 0);
        teleCard.addView(telemetrySummary);
        teleCard.addView(telemetryDetail);
        telemetryCard = teleCard;
        root.addView(teleCard);

        // Conversation Scroll Area
        scroll = new ScrollView(activity);
        scroll.setId(R.id.conversation);
        scroll.setFillViewport(true);
        scroll.setClipToPadding(false);
        scroll.setPadding(dp(14), dp(14), dp(14), dp(14));
        messages = new LinearLayout(activity);
        messages.setOrientation(LinearLayout.VERTICAL);
        welcome = buildWelcomeView();
        messages.addView(welcome, new LinearLayout.LayoutParams(-1, -2, 1f));
        scroll.addView(messages);
        scroll.setOnScrollChangeListener((v, x, y, oldX, oldY) -> {
            if (y != oldY) followOutput = !v.canScrollVertically(1);
        });
        root.addView(scroll, new LinearLayout.LayoutParams(-1, 0, 1f));

        // Status / Attachment Chips / Composer
        root.addView(UiKit.divider(activity, t));
        LinearLayout bottom = new LinearLayout(activity);
        bottom.setOrientation(LinearLayout.VERTICAL);
        bottom.setBackgroundColor(t.bgPrimary);
        bottom.setPadding(dp(12), dp(8), dp(12), dp(8));

        statusView = UiKit.label(activity, "", 12, t.textSecondary, false);
        statusView.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        statusView.setPadding(dp(4), 0, dp(4), dp(6));
        statusView.setVisibility(View.GONE);
        bottom.addView(statusView);

        modeChip = chip("Phone action  ×", v -> { actionMode = false; updateActions(); });
        bottom.addView(modeChip);
        branchChip = chip("New branch · Cancel  ×", v -> {
            branchTrim = 0;
            input.setText("");
            setStatus("", false);
            updateActions();
        });
        bottom.addView(branchChip);
        sharedChip = chip("", v -> useShare());
        bottom.addView(sharedChip);
        attachedChip = chip("Tool attached  ×", v -> { toolAttachment = ""; attachedChip.setVisibility(View.GONE); updateActions(); });
        bottom.addView(attachedChip);
        photoChip = chip("", v -> clearPhoto());
        photoChip.setMaxLines(3);
        photoChip.setEllipsize(TextUtils.TruncateAt.END);
        photoChip.setCompoundDrawablePadding(dp(12));
        bottom.addView(photoChip);

        composer = new LinearLayout(activity);
        composer.setOrientation(LinearLayout.VERTICAL);
        composer.setPadding(dp(4), dp(4), dp(4), dp(4));
        composer.setBackground(UiKit.shape(activity, t.surface, 22, t.border, 1));

        controls = new LinearLayout(activity);
        controls.setGravity(Gravity.CENTER_VERTICAL);
        toolsBtn = UiKit.iconButton(activity, t, "Phone tools & actions", R.drawable.chat_tools, false);
        toolsBtn.setId(R.id.chat_tools);
        toolsBtn.setOnClickListener(v -> activity.phoneActions().show());
        controls.addView(toolsBtn, dp(48), dp(48));

        addPhoto = UiKit.iconButton(activity, t, "Attach photo", R.drawable.chat_photo, false);
        addPhoto.setId(R.id.attach_photo);
        addPhoto.setOnClickListener(v -> pickPhoto());
        controls.addView(addPhoto, dp(48), dp(48));

        input = new EditText(activity);
        input.setId(R.id.chat_input);
        input.setTextColor(t.textPrimary);
        input.setHintTextColor(t.textSecondary);
        input.setTextSize(15);
        input.setMinHeight(dp(48));
        input.setSaveEnabled(false);
        input.setMaxLines(5);
        input.setPadding(dp(12), dp(10), dp(12), dp(6));
        input.setHint("Message PocketNPU…");
        input.setFilters(new InputFilter[] { new InputFilter.LengthFilter(8192) });
        input.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        input.setImeOptions(EditorInfo.IME_ACTION_SEND | EditorInfo.IME_FLAG_NO_EXTRACT_UI | EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING);
        input.setBackgroundColor(android.graphics.Color.TRANSPARENT);
        input.setOnEditorActionListener((v, act, ev) -> {
            if (act != EditorInfo.IME_ACTION_SEND || !sendBtn.isEnabled() || busy) return false;
            sendMessage();
            return true;
        });
        input.addTextChangedListener(new TextWatcher() {
            public void beforeTextChanged(CharSequence s, int st, int c, int a) {}
            public void onTextChanged(CharSequence s, int st, int b, int c) { updateActions(); }
            public void afterTextChanged(Editable s) {}
        });
        composer.addView(input, new LinearLayout.LayoutParams(-1, -2));
        spacer = new View(activity);
        controls.addView(spacer, new LinearLayout.LayoutParams(0, 1, 1f));

        if (speechSupported()) {
            voiceBtn = UiKit.iconButton(activity, t, "Voice input", R.drawable.chat_mic, false);
            voiceBtn.setOnClickListener(v -> startVoiceInput());
            controls.addView(voiceBtn, dp(48), dp(48));
        }

        sendBtn = UiKit.iconButton(activity, t, "Send", R.drawable.chat_send, true);
        sendBtn.setId(R.id.send_message);
        sendBtn.setOnClickListener(v -> {
            if (preparing) {
                ++preparationId;
                completeTurn("Generation stopped.", false);
            } else if (busy) {
                activity.engine().stopGeneration();
            } else {
                sendMessage();
            }
        });
        controls.addView(sendBtn, dp(48), dp(48));
        composer.addView(controls);
        bottom.addView(composer);
        root.addView(bottom);

        refreshHeaderAndTelemetry();
        refreshTelemetryVisibility();
        restoreViewsAfterRebuild();
        input.setText(draft);
        input.setSelection(input.length());
        if (!history.isEmpty()) scrollToEnd();
        updateActions();
        return root;
    }

    private void restoreViewsAfterRebuild() {
        if (messages == null) return;
        if (chatId != 0 && history.isEmpty() && !busy && !loadingChat) {
            loadChat(chatId);
            return;
        }
        if (!history.isEmpty()) {
            welcome.setVisibility(View.GONE);
            for (JSONObject item : history) {
                boolean isUsr = "user".equals(item.optString("role"));
                String body = item.optString("prompt_raw", item.optString("content"));
                String src = item.optString("sources");
                if (isUsr) {
                    addUserBubble(body, src);
                } else {
                    LinearLayout row = createAssistantContainer();
                    String prevPending = pendingSources;
                    pendingSources = src;
                    renderFinalAssistantRow(row, body);
                    pendingSources = prevPending;
                }
            }
        }
        if (!toolAttachment.isEmpty() && attachedChip != null) {
            attachedChip.setText(attachedToolName + " · Attached  ×");
            attachedChip.setVisibility(View.VISIBLE);
        }
        if (photoPacket != null || !photoEvidence.isEmpty()) {
            renderPhoto();
        }

    }

    private View buildWelcomeView() {
        LinearLayout box = new LinearLayout(activity);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setGravity(Gravity.CENTER_VERTICAL);
        box.setPadding(dp(4), dp(12), dp(4), dp(12));
        ImageView mark = new ImageView(activity);
        mark.setImageDrawable(UiKit.tintedIcon(activity, R.drawable.chat_core, 30, t.accentSecondary));
        mark.setBackground(UiKit.shape(activity, t.userBubbleBg, 16, 0, 0));
        mark.setPadding(dp(10), dp(10), dp(10), dp(10));
        box.addView(mark, dp(50), dp(50));
        TextView title = UiKit.label(activity, "How can I help?", 26, t.textPrimary, true);
        title.setPadding(0, dp(14), 0, dp(6));
        box.addView(title);
        TextView tag = UiKit.label(activity, "Chat with a model on this device.", 14, t.textSecondary, false);
        tag.setPadding(0, 0, 0, dp(20));
        box.addView(tag);
        box.addView(welcomeRow("Choose a model", "Browse your library or import GGUF files", R.drawable.chat_core, v -> activity.navigateTo(MainActivity.Tab.MODELS)));
        box.addView(welcomeRow("Add a photo", "Use image input or local object labels", R.drawable.chat_photo, v -> pickPhoto()));
        box.addView(welcomeRow("Explore tools", "Phone actions, drafts and MCP connections", R.drawable.chat_tools, v -> activity.phoneActions().show()));
        return box;
    }

    private View welcomeRow(String title, String sub, int icon, View.OnClickListener click) {
        LinearLayout row = new LinearLayout(activity);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setMinimumHeight(dp(56));
        row.setPadding(dp(14), dp(10), dp(14), dp(10));
        row.setBackground(UiKit.touchSurface(activity, t, t.surface, 14, t.border));
        row.setOnClickListener(click);
        ImageView iv = new ImageView(activity);
        iv.setImageDrawable(UiKit.tintedIcon(activity, icon, 22, t.accentSecondary));
        row.addView(iv, dp(24), dp(24));
        LinearLayout labels = new LinearLayout(activity);
        labels.setOrientation(LinearLayout.VERTICAL);
        labels.setPadding(dp(12), 0, dp(8), 0);
        labels.addView(UiKit.label(activity, title, 14, t.textPrimary, true));
        labels.addView(UiKit.label(activity, sub, 12, t.textSecondary, false));
        row.addView(labels, new LinearLayout.LayoutParams(0, -2, 1f));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
        lp.bottomMargin = dp(8);
        row.setLayoutParams(lp);
        return row;
    }

    void adaptLayout(boolean typing) {
        if (composer == null || input == null) return;
        android.content.res.Configuration cfg = activity.getResources().getConfiguration();
        boolean wide = cfg.screenWidthDp >= 600 && cfg.screenHeightDp < 600;
        int orientation = wide ? LinearLayout.HORIZONTAL : LinearLayout.VERTICAL;
        if (composer.getOrientation() != orientation) {
            composer.setOrientation(orientation);
            spacer.setVisibility(wide ? View.GONE : View.VISIBLE);
            composer.setGravity(Gravity.CENTER_VERTICAL);
            input.setLayoutParams(wide ? new LinearLayout.LayoutParams(0, -2, 1f)
                : new LinearLayout.LayoutParams(-1, -2));
            controls.setLayoutParams(new LinearLayout.LayoutParams(wide ? -2 : -1, -2));
        }
        compactTyping = typing && cfg.screenHeightDp < 600;
        input.setMaxLines(compactTyping ? 2 : wide ? 3 : 5);
        chatHeader.setVisibility(compactTyping ? View.GONE : View.VISIBLE);
        refreshTelemetryVisibility();
    }

    void refreshTelemetryVisibility() {
        if (telemetryCard == null) return;
        boolean zen = activity.preferences().getBoolean("zen_mode", false);
        telemetryCard.setVisibility(zen || compactTyping ? View.GONE : View.VISIBLE);
    }

    void refreshHeaderAndTelemetry() {
        if (modelChipText == null) return;
        String label = activity.engine().activeModelLabel();
        modelChipText.setText(label);
        renderPhoto();
        BundleInspectResult ins = activity.engine().activeInspect();
        boolean ready = activity.engine().isSessionReady();
        String state = ready ? "Ready" : ins != null && ins.hasError() ? "Load failed"
            : activity.engine().activeSpec() == null ? "Choose a model" : "Loading";
        String meta = ready && ins != null ? "●  Ready  ·  " + ins.primaryArch : state;
        modelMetaText.setText(meta);
        modelMetaText.setTextColor(ready ? t.success : t.textSecondary);
        modelSelector.setContentDescription(label + ", " + state + ". Change model");
        EngineTurnResult last = activity.engine().lastTurnResult();
        if (ready && last != null && !last.hasError()) {
            int used = last.promptTokens + last.generatedTokens;
            String sum = String.format(Locale.US, "%.1f tok/s  ·  %.0f ms first token  ·  %d/%d",
                last.decodeTps, last.ttftMs, used, last.contextCapacity);
            telemetrySummary.setText(sum);
            telemetryDetail.setText(String.format(Locale.US,
                "Prefill: %.1f t/s | Experts: hit %.0f%% (%d/%d) | IO: %s (%d ops) | Vision: %d tok | Thermal: %s",
                last.prefillTps, last.expertHitPercent(), last.expertHits, last.expertRequests,
                StorageInspector.formatBytes(last.storageBytesRead), last.storageReadOps,
                last.multimodalTokensUsed, last.thermalRegime));
        } else if (ins != null && !ins.hasError()) {
            telemetrySummary.setText(activity.engine().activeProfile().title + "  ·  "
                + ins.maxContextLen + " context  ·  " + ins.kvDtype);
            telemetryDetail.setText(String.format(Locale.US,
                "Threads: %d prefill / %d decode / %d IO · Cache budget: %s · %s",
                ins.prefillThreads, ins.decodeThreads, ins.ioThreads,
                StorageInspector.formatBytes(ins.expertCacheBudgetBytes), ins.mtpReason));
        } else {
            telemetrySummary.setText("Select a model to start a local chat");
            telemetryDetail.setText("");
        }
        teleCardState();
    }

    private void teleCardState() {
        String summary = telemetrySummary.getText().toString();
        boolean available = telemetryDetail.length() > 0;
        telemetrySummary.setText(summary + (available ? telemetryExpanded ? "   ⌃" : "   ⌄" : ""));
        telemetryCard.setClickable(available);
        telemetryDetail.setVisibility(available && telemetryExpanded ? View.VISIBLE : View.GONE);
    }

    void onEngineState(EngineCallbacks.SessionState state, String msg) {
        refreshHeaderAndTelemetry();
        if (state == EngineCallbacks.SessionState.READY) {
            setStatus("", false);
        } else if (state == EngineCallbacks.SessionState.ERROR) {
            setStatus(msg, true);
        } else if (!msg.isEmpty()) {
            setStatus(msg, false);
        }
        updateActions();
    }

    void onBundleInspected(BundleInspectResult ins) {
        refreshHeaderAndTelemetry();
        if (ins != null && !ins.warnings.isEmpty()) {
            setStatus(ins.warnings.get(0), false);
        }
    }

    void onTokenPiece(String piece) {
        if (!busy || saving || planningRequest != null || activeStreamRow == null || activeStreamBubble == null) return;
        streamBuf.append(piece);
        long now = android.os.SystemClock.uptimeMillis();
        if (now - lastStreamRenderMs >= 55L || piece.contains("\n")) {
            lastStreamRenderMs = now;
            if (activeStreamRow.getVisibility() != View.VISIBLE) activeStreamRow.setVisibility(View.VISIBLE);
            activeStreamBubble.append(streamBuf, renderedChars, streamBuf.length());
            renderedChars = streamBuf.length();
            if (followOutput) scrollToEnd();
        }
    }

    void onTurnComplete(EngineTurnResult res) {
        if (planningRequest != null) {
            finishPlan(res);
            return;
        }
        if (!busy || saving || activeStreamRow == null) return;
        if (res.hasError()) {
            completeTurn(res.error, true);
            return;
        }
        BundleInspectResult model = activity.engine().activeInspect();
        if (photoPacket != null && model != null && model.hasMmproj && res.multimodalTokensUsed == 0) {
            completeTurn("No image tokens were processed. Check the projector or remove the photo.", true);
            return;
        }
        String text = res.text;
        String feedback = "cancelled".equals(res.stopReason) ? "Generation stopped."
            : ("context_full".equals(res.stopReason) || "context_limit".equals(res.stopReason))
                ? "Context full. Start a new chat or shorten prompt."
            : res.omittedTurns > 0 ? "Earlier messages trimmed outside context."
            : noDocumentMatches ? "No matching documents. This answer used no local excerpts."
            : "";
        if (text.trim().isEmpty()) {
            completeTurn(feedback.isEmpty() ? "Model returned an empty reply." : feedback, false);
            return;
        }
        activeStreamRow.setVisibility(View.VISIBLE);
        renderFinalAssistantRow(activeStreamRow, text);
        if (!pendingTool.isEmpty() && pendingTool.equals(toolAttachment)) {
            toolAttachment = "";
            attachedChip.setVisibility(View.GONE);
        }
        String evidence = res.multimodalTokensUsed > 0 ? "Image processed with "
            + res.multimodalTokensUsed + " vision tokens." : photoEvidence;
        refreshHeaderAndTelemetry();
        saving = true;
        updateActions();
        long prevId = chatId;
        int trim = branchTrim;
        String usr = pendingUser;
        String src = pendingSources;
        activity.runLocal(() -> {
            try {
                long id = activity.storage().saveTurn(prevId, usr, evidence, text, src, trim);
                activity.preferences().edit().putLong("active_chat", id).apply();
                activity.postIfActive(() -> {
                    clearPhoto();
                    drafts.remove(prevId);
                    draftBranches.remove(prevId);
                    chatId = id;
                    branchTrim = 0;
                    if (trim == 0) {
                        try {
                            history.add(msgJson("user", withPhoto(usr, evidence)).put("prompt_raw", usr).put("sources", evidence));
                            history.add(msgJson("assistant", text).put("sources", src));
                        } catch (JSONException ignored) {}
                        if (history.size() > MAX_HISTORY_TURNS * 2) history.subList(0, 2).clear();
                    }
                    completeTurn(feedback, false);
                    if (trim > 0) {
                        loadChat(id);
                        activity.showFeedback("Saved as a new branch. Original chat kept.", false);
                    }
                });
            } catch (RuntimeException e) {
                activity.postIfActive(() -> {
                    saving = false;
                    completeTurn("Could not save this reply. Your original chat is unchanged.", true);
                });
            }
        });
    }

    void onEngineError(String err) {
        if (planningRequest != null) {
            planningRequest = null;
            busy = false;
            setStatus(err, true);
        } else if (busy && !saving && activeStreamRow != null) completeTurn(err, true);
        else setStatus(err, true);
        updateActions();
    }

    private void sendMessage() {
        String draft = input.getText().toString().trim();
        if (busy || readingPhoto || loadingChat || (draft.isEmpty() && photoPacket == null && photoEvidence.isEmpty())) return;
        if (branchTrim == 0 && photoPacket == null && photoEvidence.isEmpty() && toolAttachment.isEmpty() && activity.phoneActions().command(draft)) return;
        if (!activity.engine().isSessionReady()) {
            activity.showFeedback("Select or load a GGUF model first.", false);
            activity.navigateTo(MainActivity.Tab.MODELS);
            return;
        }
        if (actionMode && branchTrim == 0) {
            planAction(draft);
            return;
        }
        String question = draft.isEmpty() ? "What is shown in this photo?" : draft;
        BundleInspectResult ins = activity.engine().activeInspect();
        boolean vit = ins != null && ins.hasMmproj;
        if (photoPacket != null && !vit && photoEvidence.isEmpty()) {
            setStatus("Photo labels unavailable. Use a vision model or remove the photo.", true);
            return;
        }
        String text = vit ? question : withPhoto(question, photoEvidence);
        String displayAttachment = vit && photoPacket != null ? "Vision image attached" : photoEvidence;
        pendingDraft = draft;
        pendingUser = question;
        pendingTool = toolAttachment;
        pendingSources = "";
        busy = true;
        preparing = true;
        welcome.setVisibility(View.GONE);
        activeUserRow = addUserBubble(question, displayAttachment);
        activeStreamRow = createAssistantContainer();
        activeStreamRow.setVisibility(View.GONE);
        streamBuf.setLength(0);
        renderedChars = 0;
        followOutput = true;
        lastStreamRenderMs = 0L;
        input.setText("");
        hideKeyboard();
        setStatus("Preparing turn…", false);
        updateActions();
        scrollToEnd();

        ArrayList<JSONObject> prevTurns = new ArrayList<>(history);
        String notes = activity.preferences().getBoolean("memory_on", false) ? activity.preferences().getString("memory", "") : "";
        boolean search = activity.preferences().getBoolean("rag_on", false);
        int ctxLen = activity.preferences().getInt("context_length", 2048);
        int maxTok = activity.preferences().getInt("reply_limit", 256);
        String instructions = activity.preferences().getString("instructions", "");
        boolean think = activity.preferences().getBoolean("enable_thinking", true);
        int trim = branchTrim;
        long sourceChat = chatId;
        boolean reset = resetOnNextTurn || trim > 0;
        byte[] pkt = vit ? photoPacket : null;
        long preparation = ++preparationId;
        String tools = pendingTool;

        activity.runLocal(() -> {
            try {
                if (trim > 0) {
                    ArrayList<JSONObject> original = activity.storage().readChat(sourceChat);
                    int end = original.size() - 2 * trim;
                    prevTurns.clear();
                    prevTurns.addAll(original.subList(Math.max(0, end - MAX_HISTORY_TURNS * 2), end));
                }
                ArrayList<ChatStorage.Excerpt> excerpts = search ? activity.storage().retrieve(question) : new ArrayList<>();
                TurnContext context = new TurnContext(text, prevTurns, excerpts, tools, notes, instructions);
                EngineTurnRequest req = new EngineTurnRequest(
                    context.messages.toString(), pkt, reset, ctxLen, maxTok, false, false, think);
                activity.postIfActive(() -> {
                    if (!preparing || preparation != preparationId) return;
                    if (activity.engine().submitTurn(req)) {
                        preparing = false;
                        pendingSources = context.sources;
                        noDocumentMatches = search && excerpts.isEmpty();
                        resetOnNextTurn = false;
                        setStatus(noDocumentMatches ? "No matching documents · Generating without excerpts…"
                            : excerpts.isEmpty() ? "Generating…" : "Using " + excerpts.size() + " local excerpt(s)…", false);
                    } else {
                        completeTurn("Engine busy or unavailable.", true);
                    }
                });
            } catch (Exception e) {
                activity.postIfActive(() -> {
                    if (preparing && preparation == preparationId) completeTurn("Failed preparing message.", true);
                });
            }
        });
    }

    private static final class Prompt {
        final String text;
        final boolean photo;
        Prompt(String text, boolean photo) {
            this.text = text;
            this.photo = photo;
        }
    }

    private LinearLayout addUserBubble(String text, String evidence) {
        LinearLayout row = new LinearLayout(activity);
        row.setTag(new Prompt(text, !evidence.isEmpty()));
        row.setOrientation(LinearLayout.VERTICAL);
        row.setGravity(Gravity.END);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
        lp.bottomMargin = dp(12);
        row.setPaddingRelative(dp(36), 0, 0, 0);

        TextView body = UiKit.label(activity, text, 15, t.textPrimary, false);
        body.setPadding(dp(14), dp(10), dp(14), dp(10));
        body.setBackground(UiKit.shape(activity, t.userBubbleBg, 16, t.border, 1));
        body.setTextIsSelectable(true);
        row.addView(body, new LinearLayout.LayoutParams(-2, -2));
        if (!evidence.isEmpty()) {
            String note = evidence.startsWith("Image processed") || evidence.startsWith("Vision image")
                ? evidence : "Photo · Object labels only";
            row.addView(UiKit.label(activity, note, 11, t.textSecondary, false));
        }

        LinearLayout acts = new LinearLayout(activity);
        acts.setGravity(Gravity.END);
        TextView copy = microAction("Copy", v -> UiKit.copyToClipboard(activity, "Prompt", text));
        TextView edit = microAction("Edit", v -> {
            beginBranch(row, false);
        });
        acts.addView(edit);
        acts.addView(copy);
        row.addView(acts);
        messages.addView(row, lp);
        return row;
    }

    private LinearLayout createAssistantContainer() {
        LinearLayout row = new LinearLayout(activity);
        row.setOrientation(LinearLayout.VERTICAL);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
        lp.bottomMargin = dp(14);
        row.addView(UiKit.label(activity, "PocketNPU", 12, t.accentSecondary, true));
        TextView live = UiKit.label(activity, "", 15, t.textPrimary, false);
        live.setLineSpacing(dp(3), 1f);
        live.setTextIsSelectable(true);
        live.setPadding(0, dp(4), 0, dp(4));
        row.addView(live);
        activeStreamBubble = live;
        messages.addView(row, lp);
        return row;
    }

    private void renderFinalAssistantRow(LinearLayout row, String text) {
        row.removeAllViews();
        row.addView(UiKit.label(activity, "PocketNPU", 12, t.accentSecondary, true));
        LinearLayout mdBox = new LinearLayout(activity);
        mdBox.setOrientation(LinearLayout.VERTICAL);
        mdBox.setPadding(0, dp(4), 0, dp(4));
        MarkdownRenderer.renderInto(activity, mdBox, text, t);
        row.addView(mdBox);
        if (!pendingSources.isEmpty()) {
            row.addView(UiKit.label(activity, "Sources · " + pendingSources, 11, t.textSecondary, false));
        }
        LinearLayout acts = new LinearLayout(activity);
        acts.addView(microAction("Copy", v -> UiKit.copyToClipboard(activity, "Reply", text)));
        acts.addView(microAction("Share", v -> activity.phoneActions().shareReply(text, v)));
        acts.addView(microAction("Regenerate", v -> {
            int index = messages.indexOfChild(row);
            if (index < 2) return;
            View userRow = messages.getChildAt(index - 1);
            beginBranch(userRow, true);
        }));
        row.addView(acts);
    }

    private void beginBranch(View userRow, boolean regenerate) {
        if (isBusy() || chatId == 0 || !(userRow.getTag() instanceof Prompt)) return;
        Prompt prompt = (Prompt) userRow.getTag();
        if (input.length() != 0 || actionMode || !toolAttachment.isEmpty() || photoPacket != null || !photoEvidence.isEmpty()) {
            activity.showFeedback("Finish or clear the current draft first.", false);
            return;
        }
        int index = messages.indexOfChild(userRow);
        if (index < 1 || index % 2 != 1) return;
        branchTrim = (messages.getChildCount() - index) / 2;
        input.setText(prompt.text);
        input.setSelection(input.length());
        if (regenerate && !prompt.photo) {
            sendMessage();
        } else {
            if (prompt.photo) setStatus("Reattach the photo to include it in this branch.", false);
            input.requestFocus();
            input.post(() -> ((InputMethodManager) activity.getSystemService(MainActivity.INPUT_METHOD_SERVICE))
                .showSoftInput(input, InputMethodManager.SHOW_IMPLICIT));
        }
    }

    private TextView microAction(String title, View.OnClickListener click) {
        TextView tv = UiKit.label(activity, title, 12, t.textSecondary, true);
        tv.setMinHeight(dp(48));
        tv.setMinWidth(dp(48));
        tv.setGravity(Gravity.CENTER);
        tv.setBackground(UiKit.touchSurface(activity, t, 0, 12, 0));
        tv.setPadding(dp(8), dp(6), dp(8), dp(6));
        tv.setOnClickListener(click);
        return tv;
    }

    private void completeTurn(String feedback, boolean error) {
        if (!saving) {
            if (activeUserRow != null) messages.removeView(activeUserRow);
            if (activeStreamRow != null) messages.removeView(activeStreamRow);
            welcome.setVisibility(messages.getChildCount() == 1 ? View.VISIBLE : View.GONE);
        }
        if (!saving) resetOnNextTurn = true;
        String draft = saving ? "" : pendingDraft;
        pendingDraft = null;
        pendingUser = "";
        pendingTool = "";
        pendingSources = "";
        activeUserRow = null;
        activeStreamRow = null;
        activeStreamBubble = null;
        preparing = false;
        saving = false;
        busy = false;
        if (draft != null) input.setText(draft);
        setStatus(feedback, error);
        updateActions();
    }

    void resetChat() {
        if (busy || loadingChat || readingPhoto) return;
        if (chatId != 0) rememberDraft();
        else drafts.remove(0);
        history.clear();
        branchTrim = 0;
        actionMode = false;
        clearPhoto();
        toolAttachment = "";
        attachedChip.setVisibility(View.GONE);
        resetOnNextTurn = true;
        chatId = 0;
        activity.preferences().edit().remove("active_chat").apply();
        while (messages.getChildCount() > 1) messages.removeViewAt(messages.getChildCount() - 1);
        welcome.setVisibility(View.VISIBLE);
        input.setText(drafts.get(0, ""));
        input.setSelection(input.length());
        setStatus("", false);
        updateActions();
    }

    void showHistory() {
        if (busy || loadingChat) return;
        LinearLayout box = new LinearLayout(activity);
        box.setOrientation(LinearLayout.VERTICAL);
        int p = dp(16);
        box.setPadding(p, dp(8), p, p);
        EditText q = UiKit.searchInput(activity, t, "Search saved conversations…");
        box.addView(q);
        LinearLayout list = new LinearLayout(activity);
        list.setOrientation(LinearLayout.VERTICAL);
        list.setPadding(0, dp(10), 0, 0);
        ScrollView sv = new ScrollView(activity);
        sv.addView(list);
        box.addView(sv, -1, dp(320));

        AlertDialog.Builder hDlg = new AlertDialog.Builder(activity, t.isDark ? android.R.style.Theme_Material_Dialog_Alert : android.R.style.Theme_Material_Light_Dialog_Alert)
            .setTitle("Chat history")
            .setView(box)
            .setNegativeButton("Close", null);
        if (!history.isEmpty()) {
            hDlg.setPositiveButton("Export Markdown", (d, w) -> exportCurrentChat());
        }
        AlertDialog dlg = hDlg.create();
        final Runnable[] refreshRef = new Runnable[1];
        refreshRef[0] = () -> {
            String term = q.getText().toString();
            activity.runLocal(() -> {
                ArrayList<ChatStorage.Entry> rows = activity.storage().searchChats(term);
                activity.postIfActive(() -> {
                    if (!dlg.isShowing() || !term.equals(q.getText().toString())) return;
                    list.removeAllViews();
                    if (rows.isEmpty()) {
                        list.addView(UiKit.label(activity, "No matching conversations.", 13, t.textSecondary, false));
                        return;
                    }
                    for (ChatStorage.Entry e : rows) {
                        LinearLayout row = new LinearLayout(activity);
                        row.setOrientation(LinearLayout.VERTICAL);
                        row.setPadding(dp(10), dp(10), dp(10), dp(10));
                        row.setBackground(UiKit.touchSurface(activity, t, t.surface, 10, t.border));
                        row.addView(UiKit.label(activity, e.name, 14, t.textPrimary, true));
                        row.addView(UiKit.label(activity, e.detail, 11, t.textSecondary, false));
                        row.setOnClickListener(v -> { dlg.dismiss(); loadChat(e.id); });
                        TextView manage = microAction("Rename", v -> {
                            EditText title = UiKit.searchInput(activity, t, "Conversation title");
                            title.setText(e.name);
                            title.setSelectAllOnFocus(true);
                            title.setFilters(new InputFilter[]{new InputFilter.LengthFilter(76)});
                            new AlertDialog.Builder(activity, t.isDark ? android.R.style.Theme_Material_Dialog_Alert : android.R.style.Theme_Material_Light_Dialog_Alert).setTitle("Rename chat").setView(title)
                                .setNegativeButton("Cancel", null).setPositiveButton("Save", (dialog, which) -> {
                                    String value = title.getText().toString();
                                    activity.runLocal(() -> {
                                        activity.storage().renameChat(e.id, value);
                                        activity.postIfActive(refreshRef[0]);
                                    });
                                }).show();
                        });
                        LinearLayout options = new LinearLayout(activity);
                        options.addView(manage);
                        options.addView(microAction("Delete", v -> row.performLongClick()));
                        row.addView(options);
                        row.setOnLongClickListener(v -> {
                            new AlertDialog.Builder(activity)
                                .setTitle("Delete conversation?")
                                .setMessage(e.name)
                                .setNegativeButton("Cancel", null)
                                .setPositiveButton("Delete", (cd, cw) -> activity.runLocal(() -> {
                                    activity.storage().deleteChat(e.id);
                                    activity.postIfActive(() -> {
                                        if (chatId == e.id) resetChat();
                                        drafts.remove(e.id);
                                        draftBranches.remove(e.id);
                                        activity.showFeedback("Conversation deleted.", false);
                                        if (dlg.isShowing() && refreshRef[0] != null) {
                                            refreshRef[0].run();
                                        }
                                    });
                                }))
                                .show();
                            return true;
                        });
                        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
                        lp.bottomMargin = dp(6);
                        list.addView(row, lp);
                    }
                });
            });
        };
        q.addTextChangedListener(new TextWatcher() {
            public void beforeTextChanged(CharSequence s, int a, int b, int c) {}
            public void onTextChanged(CharSequence s, int a, int b, int c) { refreshRef[0].run(); }
            public void afterTextChanged(Editable s) {}
        });
        dlg.show();
        dlg.getWindow().setBackgroundDrawable(UiKit.shape(activity, t.bgSecondary, 22, 0, 0));
        refreshRef[0].run();
    }

    private void rememberDraft() {
        if (input.length() == 0) {
            drafts.remove(chatId);
            draftBranches.remove(chatId);
        } else {
            drafts.put(chatId, input.getText().toString());
            draftBranches.put(chatId, branchTrim);
        }
    }

    void loadChat(long id) {
        if (id == 0 || busy || loadingChat) return;
        if (id != chatId && !restoringChat) {
            rememberDraft();
            branchTrim = draftBranches.get(id, 0);
            input.setText(drafts.get(id, ""));
            input.setSelection(input.length());
            clearPhoto();
            toolAttachment = "";
            attachedChip.setVisibility(View.GONE);
            actionMode = false;
        }
        restoringChat = false;
        loadingChat = true;
        updateActions();
        activity.runLocal(() -> {
            try {
                ArrayList<JSONObject> saved = activity.storage().readChat(id);
                activity.postIfActive(() -> {
                    while (messages.getChildCount() > 1) messages.removeViewAt(messages.getChildCount() - 1);
                    history.clear();
                    chatId = saved.isEmpty() ? 0 : id;
                    resetOnNextTurn = true;
                    activity.preferences().edit().putLong("active_chat", chatId).apply();
                    for (JSONObject item : saved) {
                        boolean isUsr = "user".equals(item.optString("role"));
                        String body = item.optString("content");
                        String src = item.optString("sources");
                        if (isUsr) {
                            addUserBubble(body, src);
                        } else {
                            LinearLayout row = createAssistantContainer();
                            pendingSources = src;
                            renderFinalAssistantRow(row, body);
                            pendingSources = "";
                        }
                    }
                    int first = Math.max(0, saved.size() - MAX_HISTORY_TURNS * 2);
                    for (int i = first; i < saved.size(); i++) history.add(saved.get(i));
                    welcome.setVisibility(saved.isEmpty() ? View.VISIBLE : View.GONE);
                    loadingChat = false;
                    updateActions();
                    scrollToEnd();
                });
            } catch (RuntimeException e) {
                activity.postIfActive(() -> { loadingChat = false; updateActions(); });
            }
        });
    }

    void pickPhoto() {
        Intent picker = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        picker.addCategory(Intent.CATEGORY_OPENABLE);
        picker.setType("image/*");
        activity.startActivityForResult(picker, PICK_PHOTO);
    }

    void loadPhotoUri(Uri uri) {
        readingPhoto = true;
        setStatus("Preparing photo for Engine…", false);
        updateActions();
        activity.runLocal(() -> {
            try {
                PhotoInput photo = PhotoInput.classify(activity.getContentResolver(), uri);
                activity.postIfActive(() -> {
                    photoEvidence = photo.evidence;
                    photoPacket = photo.packet;
                    photoThumbnail = photo.thumbnail;
                    photoName = activity.fileName(uri, "Photo");
                    renderPhoto();
                    readingPhoto = false;
                    setStatus("", false);
                    updateActions();
                });
            } catch (Exception e) {
                activity.postIfActive(() -> {
                    readingPhoto = false;
                    activity.showFeedback("Cannot read image.", true);
                    updateActions();
                });
            }
        });
    }

    private void renderPhoto() {
        if (photoChip == null || photoPacket == null) return;
        BundleInspectResult model = activity.engine().activeInspect();
        String mode = model != null && model.hasMmproj ? "Vision input"
            : photoEvidence.isEmpty() ? "Needs a vision model" : "Object labels only";
        photoChip.setText(ChatStorage.shorten(photoName, 36) + "   ×\n" + mode);
        photoChip.setContentDescription("Remove photo " + photoName + ". " + mode);
        photoChip.setVisibility(View.VISIBLE);
        if (photoThumbnail != null) {
            android.graphics.drawable.BitmapDrawable thumb =
                new android.graphics.drawable.BitmapDrawable(activity.getResources(), photoThumbnail);
            thumb.setBounds(0, 0, dp(42), dp(42));
            photoChip.setCompoundDrawablesRelative(thumb, null, null, null);
        }
    }

    private void clearPhoto() {
        photoEvidence = "";
        photoPacket = null;
        photoThumbnail = null;
        photoName = "";
        if (photoChip != null) photoChip.setCompoundDrawablesRelative(null, null, null, null);
        if (photoChip != null) photoChip.setVisibility(View.GONE);
        updateActions();
    }

    void enterActionMode() {
        if (!modelReadyForActions()) return;
        if (branchTrim != 0 || !toolAttachment.isEmpty() || photoPacket != null) {
            activity.showFeedback("Finish the current draft or remove its attachments first.", false);
            return;
        }
        actionMode = true;
        updateActions();
        input.requestFocus();
    }

    boolean modelReadyForActions() {
        return activity.engine().isSessionReady() && !busy && !readingPhoto && !loadingChat;
    }

    void attachToolResult(String name, String output) {
        if (isBusy() || branchTrim != 0) {
            activity.showFeedback("Finish the current turn before attaching a result.", false);
            return;
        }
        attachedToolName = ChatStorage.shorten(name, 36);
        toolAttachment = "Tool " + name + " returned:\n" + ChatStorage.shorten(output, 1000);
        actionMode = false;
        attachedChip.setText(attachedToolName + " · Attached  ×");
        attachedChip.setVisibility(View.VISIBLE);
        updateActions();
    }

    void receiveShare(Intent intent) {
        if (intent == null || !Intent.ACTION_SEND.equals(intent.getAction())) return;
        String type = intent.getType();
        if (type == null) return;
        if (type.startsWith("image/")) {
            Object st = intent.getParcelableExtra(Intent.EXTRA_STREAM);
            if (st instanceof Uri) sharedImage = (Uri) st;
        }
        CharSequence cs = intent.getCharSequenceExtra(Intent.EXTRA_TEXT);
        if (cs != null) sharedText = ChatStorage.shorten(cs.toString(), 4000);
        updateActions();
    }

    private void useShare() {
        if (sharedImage != null) { actionMode = false; loadPhotoUri(sharedImage); sharedImage = null; }
        if (!sharedText.isEmpty()) { input.append(sharedText); sharedText = ""; }
        updateActions();
    }

    private void planAction(String request) {
        try {
            JSONArray turns = new JSONArray().put(msgJson("system", PhoneActions.PLAN_INSTRUCTION)).put(msgJson("user", request));
            EngineTurnRequest req = new EngineTurnRequest(turns.toString(), null, true, 1024, 128, true, false, false);
            planningRequest = request;
            busy = true;
            resetOnNextTurn = true;
            hideKeyboard();
            setStatus("Planning tool action…", false);
            updateActions();
            if (!activity.engine().submitTurn(req)) {
                planningRequest = null;
                busy = false;
                setStatus("Engine busy.", true);
                updateActions();
            }
        } catch (Exception invalidPlan) {
            planningRequest = null;
            busy = false;
            setStatus("Could not prepare the action. Choose a tool manually.", true);
            updateActions();
        }
    }

    private void finishPlan(EngineTurnResult res) {
        String req = planningRequest;
        planningRequest = null;
        busy = false;
        updateActions();
        if ("cancelled".equals(res.stopReason)) {
            setStatus("Tool selection stopped.", false);
        } else if (res.hasError()) {
            setStatus(res.error, true);
        } else if (activity.phoneActions().suggestion(res.text, req)) {
            setStatus("Review suggested tool.", false);
        } else {
            activity.phoneActions().show();
        }
    }

    void setStatus(String txt, boolean err) {
        if (statusView == null) return;
        statusView.setText(txt);
        statusView.setTextColor(err ? t.error : t.textSecondary);
        statusView.setVisibility(txt == null || txt.isEmpty() ? View.GONE : View.VISIBLE);
    }

    void updateActions() {
        if (sendBtn == null) return;
        boolean ok = !busy && !loadingChat && !readingPhoto;
        historyBtn.setEnabled(ok);
        newChatBtn.setEnabled(ok);
        branchChip.setEnabled(ok);
        branchChip.setVisibility(branchTrim > 0 && !busy ? View.VISIBLE : View.GONE);
        toolsBtn.setEnabled(ok && branchTrim == 0);
        sharedChip.setEnabled(ok);
        attachedChip.setEnabled(ok);
        photoChip.setEnabled(ok);
        modeChip.setEnabled(ok);
        if (voiceBtn != null) voiceBtn.setEnabled(ok);
        addPhoto.setEnabled(ok && !actionMode);
        modeChip.setVisibility(actionMode ? View.VISIBLE : View.GONE);
        sharedChip.setVisibility((sharedImage != null || !sharedText.isEmpty()) ? View.VISIBLE : View.GONE);
        sharedChip.setText(sharedImage != null ? "Attach shared photo" : "Insert shared text");
        boolean hasPhoto = photoPacket != null || !photoEvidence.isEmpty();
        boolean canSend = !loadingChat && !readingPhoto && (busy ? !saving : (!input.getText().toString().trim().isEmpty() || hasPhoto));
        sendBtn.setImageResource(busy ? R.drawable.chat_stop : R.drawable.chat_send);
        String action = saving ? "Saving" : busy ? "Stop" : "Send";
        sendBtn.setContentDescription(action);
        sendBtn.setTooltipText(action);
        sendBtn.setEnabled(canSend);
        sendBtn.setAlpha(canSend ? 1f : 0.45f);
        input.setEnabled(ok);
        input.setHint(actionMode ? "Describe an Android action…" : "Message PocketNPU…");
    }

    private boolean speechSupported() {
        return activity.getPackageManager().queryIntentActivities(
            new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH), PackageManager.MATCH_DEFAULT_ONLY).size() > 0;
    }

    private void startVoiceInput() {
        try {
            Intent i = new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH);
            i.putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM);
            activity.startActivityForResult(i, PICK_VOICE);
        } catch (Exception ignored) {
            activity.showFeedback("Voice input unavailable on this device.", true);
        }
    }

    void onVoiceResult(Intent data) {
        if (data == null) return;
        ArrayList<String> matches = data.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS);
        if (matches != null && !matches.isEmpty() && input != null) {
            input.append(matches.get(0));
            input.setSelection(input.length());
        }
    }

    void handleActionLaunched(String command, String msg) {
        if (!command.isEmpty() && input.getText().toString().trim().equals(command)) input.setText("");
        actionMode = false;
        setStatus(msg, false);
        updateActions();
    }

    private TextView chip(String txt, View.OnClickListener click) {
        TextView tv = UiKit.label(activity, txt, 12, t.accentSecondary, true);
        tv.setMinHeight(dp(40));
        tv.setGravity(Gravity.CENTER_VERTICAL);
        tv.setPadding(dp(12), dp(4), dp(12), dp(4));
        tv.setBackground(UiKit.shape(activity, t.surfaceAlt, 12, t.border, 1));
        tv.setVisibility(View.GONE);
        tv.setOnClickListener(click);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-2, -2);
        lp.bottomMargin = dp(6);
        tv.setLayoutParams(lp);
        return tv;
    }

    private static JSONObject msgJson(String role, String content) {
        try { return new JSONObject().put("role", role).put("content", content); }
        catch (JSONException e) { throw new IllegalStateException(e); }
    }

    private static String withPhoto(String q, String ev) {
        return (ev == null || ev.isEmpty()) ? q : q + "\n\n" + ev;
    }

    private void scrollToEnd() {
        scroll.post(() -> {
            View c = scroll.getChildAt(0);
            if (c != null) scroll.scrollTo(0, c.getBottom());
        });
    }

    private void hideKeyboard() {
        InputMethodManager imm = (InputMethodManager) activity.getSystemService(MainActivity.INPUT_METHOD_SERVICE);
        if (imm != null && input != null) imm.hideSoftInputFromWindow(input.getWindowToken(), 0);
    }

    private void exportCurrentChat() {
        long targetId = chatId;
        if (targetId != 0) {
            activity.runLocal(() -> {
                String md = activity.storage().exportChatMarkdown(targetId);
                activity.postIfActive(() -> shareExportedMarkdown(md));
            });
            return;
        }
        StringBuilder md = new StringBuilder("# PocketNPU Conversation\n\n");
        for (JSONObject m : history) {
            String role = "user".equals(m.optString("role")) ? "User" : "PocketNPU";
            md.append("## ").append(role).append("\n\n")
              .append(m.optString("prompt_raw", m.optString("content", ""))).append("\n\n");
        }
        shareExportedMarkdown(md.toString().trim());
    }

    private void shareExportedMarkdown(String md) {
        if (md.isEmpty()) {
            activity.showFeedback("Nothing to export.", false);
            return;
        }
        UiKit.copyToClipboard(activity, "Markdown chat", md);
        activity.phoneActions().shareReply(md, newChatBtn);
    }

    private int dp(float v) { return DesignTokens.dp(activity, v); }
}
