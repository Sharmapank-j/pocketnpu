package com.pocketnpu.app;

import android.app.AlertDialog;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.Switch;
import android.widget.TextView;

import com.pocketnpu.app.ui.DesignTokens;
import com.pocketnpu.app.ui.UiKit;
import com.pocketnpu.engine.BundleInspectResult;
import com.pocketnpu.engine.StorageInspector;

import java.util.List;
import java.util.Locale;

/** Unified Settings, Storage Manager, Privacy Dashboard, RAG/MCP, and Developer Inspector. */
final class SettingsScreen {
    private final MainActivity activity;
    private DesignTokens t;
    private TextView cacheText, privacyStatsText, memoryState, docsState, mcpState;

    SettingsScreen(MainActivity activity, DesignTokens t) {
        this.activity = activity;
        this.t = t;
    }

    View buildView(DesignTokens tokens) {
        this.t = tokens;
        ScrollView sv = new ScrollView(activity);
        sv.setBackgroundColor(t.bgPrimary);
        LinearLayout page = new LinearLayout(activity);
        page.setOrientation(LinearLayout.VERTICAL);
        int p = DesignTokens.dp(activity, 14);
        page.setPadding(p, p, p, DesignTokens.dp(activity, 24));
        sv.addView(page);

        page.addView(UiKit.pageTitle(activity, t, "Settings"));
        TextView ver = UiKit.label(activity, "Engine  ·  " + activity.engine().nativeVersionSafe(), 13, t.textSecondary, false);
        ver.setPadding(0, DesignTokens.dp(activity, 2), 0, DesignTokens.dp(activity, 12));
        page.addView(ver);

        // Appearance Card
        LinearLayout uiCard = UiKit.card(activity, t);
        uiCard.addView(UiKit.label(activity, "Appearance", 15, t.textPrimary, true));
        Spinner themeSpin = new Spinner(activity);
        String curTheme = activity.preferences().getString("theme_mode", "amoled");
        DesignTokens.ThemeMode[] modes = DesignTokens.ThemeMode.values();
        String[] labels = new String[modes.length];
        int sel = 0;
        for (int i = 0; i < modes.length; i++) {
            labels[i] = modes[i].label;
            if (modes[i].wire.equals(curTheme)) sel = i;
        }
        UiKit.styleSpinner(themeSpin, t, labels, sel);
        uiCard.addView(themeSpin);
        themeSpin.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> a, View v, int pos, long id) {
                String next = modes[pos].wire;
                if (!next.equals(activity.preferences().getString("theme_mode", "amoled"))) {
                    if (activity.chatScreen().isBusy()) {
                        themeSpin.setSelection(DesignTokens.ThemeMode.fromWire(curTheme).ordinal());
                        activity.showFeedback("Finish the current turn before changing the theme.", false);
                        return;
                    }
                    activity.preferences().edit().putString("theme_mode", next).apply();
                    activity.applyThemeAndRefresh();
                }
            }
            public void onNothingSelected(android.widget.AdapterView<?> a) {}
        });

        Switch devSw = toggle("Developer tools", activity.preferences().getBoolean("developer_mode", false));
        devSw.setOnCheckedChangeListener((b, c) -> {
            activity.preferences().edit().putBoolean("developer_mode", c).apply();
            activity.rebuildCurrentTab();
        });
        uiCard.addView(devSw);

        Switch zenSw = toggle("Hide chat performance stats", activity.preferences().getBoolean("zen_mode", false));
        zenSw.setOnCheckedChangeListener((b, c) -> {
            activity.preferences().edit().putBoolean("zen_mode", c).apply();
            activity.chatScreen().refreshTelemetryVisibility();
        });
        uiCard.addView(zenSw);
        page.addView(uiCard);

        // Chat preferences Card
        LinearLayout genCard = UiKit.card(activity, t);
        genCard.addView(UiKit.label(activity, "Chat preferences", 15, t.textPrimary, true));
        Button legacyGen = UiKit.secondaryButton(activity, t, "Context, reply length and instructions");
        legacyGen.setOnClickListener(v -> {
            if (activity.chatScreen().isBusy()) {
                activity.showFeedback("Finish this turn before changing generation settings.", false);
                return;
            }
            activity.legacySettings().generationSettings();
        });
        LinearLayout.LayoutParams lpTop = new LinearLayout.LayoutParams(-1, -2);
        lpTop.topMargin = DesignTokens.dp(activity, 8);
        genCard.addView(legacyGen, lpTop);
        memoryState = settingsRow(genCard, "Memory", R.drawable.chat_history,
            activity.legacySettings()::conversationSettings);
        docsState = settingsRow(genCard, "Document search · RAG", R.drawable.tool_search,
            activity.legacySettings()::documentSettings);
        mcpState = settingsRow(genCard, "MCP tools", R.drawable.chat_tools, activity::openMcpTools);
        page.addView(genCard);

        // Storage Manager Card
        LinearLayout stCard = UiKit.card(activity, t);
        stCard.addView(UiKit.label(activity, "Storage", 15, t.textPrimary, true));
        List<StorageInspector.StorageVolumeInfo> vols = StorageInspector.inspectVolumes(activity);
        for (StorageInspector.StorageVolumeInfo vol : vols) {
            LinearLayout row = new LinearLayout(activity);
            row.setOrientation(LinearLayout.VERTICAL);
            row.setPadding(DesignTokens.dp(activity, 10), DesignTokens.dp(activity, 8), DesignTokens.dp(activity, 10), DesignTokens.dp(activity, 8));
            row.setBackground(UiKit.shape(activity, t.bgSecondary, 10, t.border, 1));
            LinearLayout hdr = new LinearLayout(activity);
            hdr.addView(UiKit.label(activity, vol.label, 13, t.textPrimary, true), new LinearLayout.LayoutParams(0, -2, 1f));
            int badgeCol = vol.suitableForLiveInference ? t.success : t.warning;
            hdr.addView(UiKit.badge(activity, vol.suitableForLiveInference ? "LIVE STREAM OK" : "BACKING ONLY",
                badgeCol, (badgeCol & 0x00FFFFFF) | 0x1A000000, badgeCol));
            row.addView(hdr);
            String sz = vol.totalBytes > 0
                ? StorageInspector.formatBytes(vol.availableBytes) + " free / " + StorageInspector.formatBytes(vol.totalBytes) + " · Used: " + StorageInspector.formatBytes(vol.usedByModelsBytes)
                : "Used cache: " + StorageInspector.formatBytes(vol.usedByModelsBytes);
            row.addView(UiKit.monoLabel(activity, sz, 11, t.textSecondary));
            row.addView(UiKit.label(activity, vol.guidance, 11, t.textSecondary, false));
            LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(-1, -2);
            rlp.topMargin = DesignTokens.dp(activity, 8);
            stCard.addView(row, rlp);
        }
        cacheText = UiKit.monoLabel(activity, "Block cache: " + StorageInspector.formatBytes(StorageInspector.cacheUsedBytes(activity)), 12, t.textSecondary);
        cacheText.setPadding(0, DesignTokens.dp(activity, 8), 0, DesignTokens.dp(activity, 6));
        stCard.addView(cacheText);
        Button clearCacheBtn = UiKit.secondaryButton(activity, t, "Clear Block Cache");
        clearCacheBtn.setOnClickListener(v -> {
            long freed = StorageInspector.clearCache(activity);
            cacheText.setText("Block cache: 0 B (freed " + StorageInspector.formatBytes(freed) + ")");
            activity.showFeedback("Cleared block cache.", false);
        });
        stCard.addView(clearCacheBtn);
        page.addView(stCard);

        // Privacy & Security Card
        LinearLayout privCard = UiKit.card(activity, t);
        privCard.addView(UiKit.label(activity, "Privacy & Security", 15, t.textPrimary, true));
        boolean offline = "offline-only".equals(activity.preferences().getString("operating_profile", "balanced"));
        privCard.addView(UiKit.banner(activity, t,
            "Network telemetry: None · Inference mode: " + (offline ? "Strict Offline Only" : "Local On-Device Default"),
            t.success));
        privacyStatsText = UiKit.label(activity,
            "Stored conversations: " + activity.storage().chatCount()
            + " · RAG documents: " + activity.storage().documentCount()
            + " · Server running: " + activity.engine().server().snapshot().running,
            13, t.textSecondary, false);
        privacyStatsText.setPadding(0, 0, 0, DesignTokens.dp(activity, 8));
        privCard.addView(privacyStatsText);

        LinearLayout privRow = new LinearLayout(activity);
        Button delChatsBtn = UiKit.dangerButton(activity, t, "Clear Chats");
        delChatsBtn.setOnClickListener(v -> new AlertDialog.Builder(activity)
            .setTitle("Delete all conversations?")
            .setNegativeButton("Cancel", null)
            .setPositiveButton("Delete", (d, w) -> activity.runLocal(() -> {
                activity.storage().clearAllChats();
                activity.postIfActive(() -> {
                    activity.chatScreen().resetChat();
                    refresh();
                    activity.showFeedback("All chats deleted.", false);
                });
            })).show());
        LinearLayout.LayoutParams pr1 = new LinearLayout.LayoutParams(0, -2, 1f);
        pr1.setMarginEnd(DesignTokens.dp(activity, 6));
        privRow.addView(delChatsBtn, pr1);
        Button delDocsBtn = UiKit.dangerButton(activity, t, "Clear Docs");
        delDocsBtn.setOnClickListener(v -> new AlertDialog.Builder(activity)
            .setTitle("Delete all imported RAG documents?")
            .setNegativeButton("Cancel", null)
            .setPositiveButton("Delete", (d, w) -> activity.runLocal(() -> {
                activity.storage().clearAllDocuments();
                activity.postIfActive(() -> {
                    refresh();
                    activity.showFeedback("All imported documents deleted.", false);
                });
            })).show());
        LinearLayout.LayoutParams pr2 = new LinearLayout.LayoutParams(0, -2, 1f);
        pr2.setMarginEnd(DesignTokens.dp(activity, 6));
        privRow.addView(delDocsBtn, pr2);
        Button wizardBtn = UiKit.secondaryButton(activity, t, "Wizard");
        wizardBtn.setOnClickListener(v -> OnboardingDialog.show(activity, t));
        privRow.addView(wizardBtn, new LinearLayout.LayoutParams(0, -2, 1f));
        privCard.addView(privRow);
        page.addView(privCard);

        // Developer Mode Card
        if (activity.preferences().getBoolean("developer_mode", false)) {
            LinearLayout devCard = UiKit.card(activity, t);
            devCard.addView(UiKit.label(activity, "Developer Mode Diagnostics", 15, t.accentSecondary, true));
            Button logBtn = UiKit.secondaryButton(activity, t, "View Engine Logs");
            logBtn.setOnClickListener(v -> showEngineLogs());
            Button metaBtn = UiKit.secondaryButton(activity, t, "Inspect Loaded GGUF JSON");
            metaBtn.setOnClickListener(v -> showLoadedMetadata());
            Button exportBtn = UiKit.primaryButton(activity, t, "Copy Full Hardware & Engine Report");
            exportBtn.setOnClickListener(v -> {
                String report = buildExportReport();
                UiKit.copyToClipboard(activity, "PocketNPU Report JSON", report);
            });
            devCard.addView(logBtn, lpTop);
            devCard.addView(metaBtn, lpTop);
            devCard.addView(exportBtn, lpTop);
            page.addView(devCard);
        }
        return sv;
    }

    private Switch toggle(String text, boolean checked) {
        Switch s = new Switch(activity);
        UiKit.styleSwitch(s, t);
        s.setText(text);
        s.setTextColor(t.textPrimary);
        s.setChecked(checked);
        s.setMinHeight(DesignTokens.dp(activity, 48));
        return s;
    }

    private TextView settingsRow(LinearLayout card, String name, int icon, Runnable open) {
        LinearLayout row = new LinearLayout(activity);
        row.setGravity(android.view.Gravity.CENTER_VERTICAL);
        row.setFocusable(true);
        row.setOnClickListener(v -> open.run());
        row.setBackground(UiKit.touchSurface(activity, t, t.surface, 12, 0));
        int d = DesignTokens.dp(activity, 12);
        row.setPaddingRelative(0, d, 0, d);
        android.widget.ImageView image = new android.widget.ImageView(activity);
        image.setImageDrawable(UiKit.tintedIcon(activity, icon, 20, t.accentSecondary));
        row.addView(image, DesignTokens.dp(activity, 22), DesignTokens.dp(activity, 22));
        LinearLayout labels = new LinearLayout(activity);
        labels.setOrientation(LinearLayout.VERTICAL);
        labels.setPaddingRelative(d, 0, d, 0);
        labels.addView(UiKit.label(activity, name, 14, t.textPrimary, true));
        TextView detail = UiKit.label(activity, "", 12, t.textSecondary, false);
        labels.addView(detail);
        row.addView(labels, new LinearLayout.LayoutParams(0, -2, 1f));
        android.widget.ImageView arrow = new android.widget.ImageView(activity);
        arrow.setImageDrawable(UiKit.tintedIcon(activity, R.drawable.chat_next, 16, t.textSecondary));
        row.addView(arrow, DesignTokens.dp(activity, 16), DesignTokens.dp(activity, 16));
        card.addView(row);
        return detail;
    }

    void refresh() {
        if (memoryState != null) {
            memoryState.setText(activity.preferences().getBoolean("memory_on", false)
                ? "On · Saved notes added to chats" : "Off · Manage saved notes");
            int count = activity.storage().documentCount();
            docsState.setText((activity.preferences().getBoolean("rag_on", false) ? "On" : "Off")
                + " · " + count + (count == 1 ? " local file" : " local files"));
            mcpState.setText(activity.preferences().getString("mcp_endpoint", "").isEmpty()
                ? "Connect a server" : "Server saved · Discover tools");
        }
        if (cacheText != null) {
            cacheText.setText("Block cache: " + StorageInspector.formatBytes(StorageInspector.cacheUsedBytes(activity)));
        }
        if (privacyStatsText != null) {
            privacyStatsText.setText(
                "Stored conversations: " + activity.storage().chatCount()
                + " · RAG documents: " + activity.storage().documentCount()
                + " · Server running: " + activity.engine().server().snapshot().running
            );
        }
    }

    private void showEngineLogs() {
        List<String> lines = activity.engine().getLogs();
        String joined = lines.isEmpty() ? "No engine events recorded yet." : String.join("\n", lines);
        new AlertDialog.Builder(activity)
            .setTitle("Native & Engine Event Log")
            .setMessage(joined)
            .setPositiveButton("Copy", (d, w) -> UiKit.copyToClipboard(activity, "Engine logs", joined))
            .setNegativeButton("Close", null).show();
    }

    private void showLoadedMetadata() {
        BundleInspectResult ins = activity.engine().activeInspect();
        String body = ins == null ? "No bundle currently inspected." : ins.rawJson;
        new AlertDialog.Builder(activity)
            .setTitle("Loaded Bundle Metadata JSON")
            .setMessage(ChatStorage.shorten(body, 6000))
            .setPositiveButton("Copy Full JSON", (d, w) -> UiKit.copyToClipboard(activity, "Bundle JSON", body))
            .setNegativeButton("Close", null).show();
    }

    private String buildExportReport() {
        return "{\n"
            + "  \"engine\": " + org.json.JSONObject.quote(activity.engine().nativeVersionSafe()) + ",\n"
            + "  \"hardware\": " + (activity.engine().lastHardware() != null ? activity.engine().lastHardware().rawJson : "null") + ",\n"
            + "  \"bundle\": " + (activity.engine().activeInspect() != null ? activity.engine().activeInspect().rawJson : "null") + ",\n"
            + "  \"last_turn\": " + (activity.engine().lastTurnResult() != null ? activity.engine().lastTurnResult().rawPayload : "null") + "\n"
            + "}";
    }
}
