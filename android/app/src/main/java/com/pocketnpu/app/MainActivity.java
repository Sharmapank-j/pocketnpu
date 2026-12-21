package com.pocketnpu.app;

import android.app.Activity;
import android.content.ClipData;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.res.ColorStateList;
import android.database.Cursor;
import android.graphics.Typeface;
import android.graphics.drawable.Drawable;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.OpenableColumns;
import android.text.TextUtils;
import android.view.Gravity;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.ImageButton;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import com.pocketnpu.app.ui.DesignTokens;
import com.pocketnpu.app.ui.UiKit;
import com.pocketnpu.engine.BundleInspectResult;
import com.pocketnpu.engine.BundleSource;
import com.pocketnpu.engine.BundleSpec;
import com.pocketnpu.engine.EngineCallbacks;
import com.pocketnpu.engine.EngineTurnResult;
import com.pocketnpu.engine.MtpPolicy;
import com.pocketnpu.engine.OperatingProfile;
import com.pocketnpu.engine.PocketNpuEngine;
import com.pocketnpu.engine.StorageInspector;

import org.json.JSONArray;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * PocketNPU App Shell coordinating adaptive 5-destination navigation
 * (Chat, Models, Engine, Server, Settings) over the decoupled {@link PocketNpuEngine}.
 */
public final class MainActivity extends Activity implements EngineCallbacks {
    enum Tab {
        CHAT("Chat", R.drawable.nav_conversation),
        MODELS("Models", R.drawable.nav_library),
        ENGINE("Engine", R.drawable.chat_core),
        SERVER("Server", R.drawable.nav_server),
        SETTINGS("Settings", R.drawable.chat_settings);

        final String title;
        final int icon;
        Tab(String title, int icon) { this.title = title; this.icon = icon; }
    }

    static final int PICK_MODEL = 1;

    static int BACKGROUND = 0xFF000000;
    static int SURFACE = 0xFF141820;
    static int LINE = 0xFF273041;
    static int TEXT = 0xFFF1F5F9;
    static int MUTED = 0xFF94A3B8;
    static int ACCENT = 0xFF6366F1;

    private final ExecutorService localExec = Executors.newSingleThreadExecutor();
    private PocketNpuEngine engine;
    private ChatStorage storage;
    private ChatSettings legacySettings;
    private PhoneActions phoneActions;
    private SharedPreferences preferences;
    private DesignTokens tokens;

    private ChatScreen chatScreen;
    private ModelsScreen modelsScreen;
    private EngineScreen engineScreen;
    private ServerScreen serverScreen;
    private SettingsScreen settingsScreen;

    private FrameLayout contentHost;
    private LinearLayout shell;
    private boolean rail;
    private View navBarView;
    private View navDividerView;
    private final View[] tabViews = new View[Tab.values().length];
    private final LinearLayout[] navItems = new LinearLayout[Tab.values().length];
    private Tab activeTab = Tab.CHAT;

    @Override
    protected void onCreate(Bundle savedState) {
        super.onCreate(savedState);
        preferences = getSharedPreferences("chat", MODE_PRIVATE);
        storage = new ChatStorage(this);
        engine = new PocketNpuEngine(this);
        phoneActions = new PhoneActions(this);
        legacySettings = new ChatSettings(this, preferences, storage);

        applyThemeTokens();
        chatScreen = new ChatScreen(this, tokens);
        modelsScreen = new ModelsScreen(this, tokens);
        engineScreen = new EngineScreen(this, tokens);
        serverScreen = new ServerScreen(this, tokens);
        settingsScreen = new SettingsScreen(this, tokens);

        buildShell();
        if (savedState == null) {
            chatScreen.receiveShare(getIntent());
        } else {
            int ord = savedState.getInt("active_tab", 0);
            if (ord >= 0 && ord < Tab.values().length) navigateTo(Tab.values()[ord]);
        }

        long savedChat = preferences.getLong("active_chat", 0);
        chatScreen.restoreState(savedState, savedChat);
        if (savedChat != 0) chatScreen.loadChat(savedChat);

        if (!preferences.getBoolean("onboarding_done", false)) {
            OnboardingDialog.show(this, tokens);
        }
        reloadSavedModel();
    }

    private void applyThemeTokens() {
        tokens = DesignTokens.resolve(this, preferences.getString("theme_mode", "amoled"));
        BACKGROUND = tokens.bgPrimary;
        SURFACE = tokens.surface;
        LINE = tokens.border;
        TEXT = tokens.textPrimary;
        MUTED = tokens.textSecondary;
        ACCENT = tokens.accentPrimary;
    }

    void applyThemeAndRefresh() {
        applyThemeTokens();
        buildShell();
        navigateTo(activeTab);
    }

    void rebuildCurrentTab() {
        if (activeTab == Tab.SETTINGS && contentHost != null) {
            int idx = Tab.SETTINGS.ordinal();
            contentHost.removeView(tabViews[idx]);
            tabViews[idx] = settingsScreen.buildView(tokens);
            contentHost.addView(tabViews[idx], new FrameLayout.LayoutParams(-1, -1));
            navigateTo(Tab.SETTINGS);
        }
    }

    private void buildShell() {
        getWindow().setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE);
        getWindow().setStatusBarColor(tokens.bgSecondary);
        getWindow().setNavigationBarColor(tokens.bgSecondary);

        LinearLayout root = new LinearLayout(this);
        shell = root;
        root.setBackgroundColor(tokens.bgPrimary);

        if (Build.VERSION.SDK_INT >= 30) {
            getWindow().setDecorFitsSystemWindows(false);
            root.setOnApplyWindowInsetsListener((v, insets) -> {
                android.graphics.Insets bars = insets.getInsets(WindowInsets.Type.systemBars()
                    | WindowInsets.Type.displayCutout());
                android.graphics.Insets ime = insets.getInsets(WindowInsets.Type.ime());
                root.setPadding(bars.left, bars.top, bars.right, Math.max(bars.bottom, ime.bottom));
                boolean typing = ime.bottom > bars.bottom + dp(80);
                boolean hideNav = typing && (rail || activeTab == Tab.CHAT);
                navBarView.setVisibility(hideNav ? View.GONE : View.VISIBLE);
                navDividerView.setVisibility(hideNav ? View.GONE : View.VISIBLE);
                chatScreen.adaptLayout(typing);
                return WindowInsets.CONSUMED;
            });
        }

        contentHost = new FrameLayout(this);
        for (Tab tab : Tab.values()) {
            View v;
            switch (tab) {
                case CHAT: v = chatScreen.buildView(tokens); break;
                case MODELS: v = modelsScreen.buildView(tokens); break;
                case ENGINE: v = engineScreen.buildView(tokens); break;
                case SERVER: v = serverScreen.buildView(tokens); break;
                case SETTINGS: default: v = settingsScreen.buildView(tokens); break;
            }
            v.setVisibility(tab == activeTab ? View.VISIBLE : View.GONE);
            tabViews[tab.ordinal()] = v;
            contentHost.addView(v, new FrameLayout.LayoutParams(-1, -1));
        }

        arrangeNavigation();
        chatScreen.adaptLayout(false);
        setContentView(root);
        if (Build.VERSION.SDK_INT >= 30) {
            android.view.WindowInsetsController wic = getWindow().getInsetsController();
            if (wic != null) {
                int mask = android.view.WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS
                    | android.view.WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS;
                wic.setSystemBarsAppearance(tokens.isDark ? 0 : mask, mask);
            }
        }
        updateNavHighlight();
    }

    @Override
    public void onConfigurationChanged(android.content.res.Configuration configuration) {
        super.onConfigurationChanged(configuration);
        if (shell == null) return;
        // Keep the live chat, pending stream, model and inputs when the window rotates.
        if (rail != DesignTokens.useNavigationRail(this)) {
            arrangeNavigation();
            updateNavHighlight();
        }
        chatScreen.adaptLayout(false);
        shell.requestApplyInsets();
    }

    private void arrangeNavigation() {
        LinearLayout root = shell;
        rail = DesignTokens.useNavigationRail(this);
        root.removeAllViews();
        root.setOrientation(rail ? LinearLayout.HORIZONTAL : LinearLayout.VERTICAL);
        LinearLayout nav = new LinearLayout(this);
        nav.setOrientation(rail ? LinearLayout.VERTICAL : LinearLayout.HORIZONTAL);
        nav.setBackgroundColor(tokens.bgSecondary);
        int p = dp(4);
        nav.setPadding(p, p, p, p);
        for (Tab tab : Tab.values()) {
            LinearLayout item = buildNavItem(tab);
            navItems[tab.ordinal()] = item;
            nav.addView(item, rail
                ? new LinearLayout.LayoutParams(dp(84), dp(64))
                : new LinearLayout.LayoutParams(0, dp(56), 1f));
        }

        if (rail) {
            navDividerView = new View(this);
            android.widget.ScrollView railScroll = new android.widget.ScrollView(this);
            railScroll.setVerticalScrollBarEnabled(false);
            railScroll.setBackgroundColor(tokens.bgSecondary);
            railScroll.addView(nav, new FrameLayout.LayoutParams(-2, -2));
            navBarView = railScroll;
            root.addView(railScroll, new LinearLayout.LayoutParams(-2, -1));
            View div = navDividerView;
            div.setBackgroundColor(tokens.border);
            root.addView(div, new LinearLayout.LayoutParams(Math.max(1, dp(1)), -1));
            root.addView(contentHost, new LinearLayout.LayoutParams(0, -1, 1f));
        } else {
            navBarView = nav;
            navDividerView = UiKit.divider(this, tokens);
            root.addView(contentHost, new LinearLayout.LayoutParams(-1, 0, 1f));
            root.addView(navDividerView);
            root.addView(nav, new LinearLayout.LayoutParams(-1, -2));
        }
    }

    private LinearLayout buildNavItem(Tab tab) {
        LinearLayout item = new LinearLayout(this);
        item.setOrientation(LinearLayout.VERTICAL);
        item.setGravity(Gravity.CENTER);
        item.setFocusable(true);
        item.setContentDescription(tab.title);
        item.setOnClickListener(v -> navigateTo(tab));

        ImageView iv = new ImageView(this);
        iv.setImageDrawable(UiKit.tintedIcon(this, tab.icon, 20, tokens.textSecondary));
        TextView tv = UiKit.label(this, tab.title, 11, tokens.textSecondary, true);
        tv.setSingleLine(true);
        tv.setGravity(Gravity.CENTER);
        tv.setPadding(0, dp(2), 0, 0);
        item.addView(iv, dp(22), dp(22));
        item.addView(tv, new LinearLayout.LayoutParams(-2, -2));
        return item;
    }

    void navigateTo(Tab next) {
        boolean changed = activeTab != next;
        activeTab = next;
        if (changed) {
            View focused = getCurrentFocus();
            if (focused != null) {
                ((android.view.inputmethod.InputMethodManager) getSystemService(INPUT_METHOD_SERVICE))
                    .hideSoftInputFromWindow(focused.getWindowToken(), 0);
                focused.clearFocus();
            }
        }
        for (Tab tab : Tab.values()) {
            View v = tabViews[tab.ordinal()];
            if (v == null) continue;
            v.animate().cancel();
            v.setAlpha(1f);
            v.setTranslationY(0);
            v.setVisibility(tab == next ? View.VISIBLE : View.GONE);
            if (changed && tab == next && DesignTokens.animationsEnabled()) {
                v.setAlpha(.6f);
                v.setTranslationY(dp(5));
                v.animate().alpha(1f).translationY(0).setDuration(150)
                    .setInterpolator(new android.view.animation.DecelerateInterpolator()).start();
            }
        }
        engineScreen.setVisibleMonitoring(next == Tab.ENGINE);
        serverScreen.setVisibleMonitoring(next == Tab.SERVER);
        if (next == Tab.MODELS) modelsScreen.refreshCatalog();
        if (next == Tab.ENGINE) engineScreen.syncFromPreferences();
        if (next == Tab.SERVER) serverScreen.refresh();
        if (next == Tab.SETTINGS) settingsScreen.refresh();
        updateNavHighlight();
    }

    private void updateNavHighlight() {
        for (Tab tab : Tab.values()) {
            LinearLayout item = navItems[tab.ordinal()];
            if (item == null) continue;
            boolean sel = (tab == activeTab);
            int c = sel ? tokens.accentSecondary : tokens.textSecondary;
            ImageView iv = (ImageView) item.getChildAt(0);
            TextView tv = (TextView) item.getChildAt(1);
            iv.setColorFilter(c);
            tv.setTextColor(c);
            item.setSelected(sel);
            item.setBackground(UiKit.touchSurface(this, tokens, sel ? tokens.userBubbleBg : 0, 16, 0));
        }
    }

    void reloadSavedModel() {
        String prof = preferences.getString("operating_profile", "balanced");
        String mtp = preferences.getString("mtp_policy", "auto");
        String activeJson = preferences.getString("active_bundle_json", null);
        if (activeJson != null) {
            try {
                BundleSpec parsed = BundleSpec.fromPersistentJson(new JSONObject(activeJson));
                if (!parsed.sources.isEmpty()) {
                    BundleSpec updated = new BundleSpec(
                        parsed.id, parsed.displayName, parsed.sources,
                        OperatingProfile.fromWire(prof), MtpPolicy.fromWire(mtp),
                        StorageInspector.cacheDir(this).getAbsolutePath(),
                        preferences.getString("kv_override", ""),
                        preferences.getInt("context_length", 2048),
                        preferences.getBoolean("allow_remote_streaming", false),
                        parsed.discoverSiblings
                    );
                    loadBundleIntoEngine(updated);
                    return;
                }
            } catch (Exception ignored) {}
        }

        // Legacy preference fallback from v0.1.0-alpha.6
        String legacyBundle = preferences.getString("model_bundle_json", null);
        String legacyUri = preferences.getString("model_uri", null);
        ArrayList<BundleSource> srcs = new ArrayList<>();
        if (legacyBundle != null) {
            try {
                JSONArray arr = new JSONArray(legacyBundle);
                for (int i = 0; i < arr.length(); i++) {
                    JSONObject o = arr.getJSONObject(i);
                    srcs.add(BundleSource.fromSafUri(o.getString("uri"), o.optString("name", "model.gguf"), 0L));
                }
            } catch (Exception ignored) {}
        } else if (legacyUri != null) {
            srcs.add(BundleSource.fromSafUri(legacyUri, preferences.getString("model_name", "model.gguf"), 0L));
        }
        if (!srcs.isEmpty()) {
            loadBundleIntoEngine(new BundleSpec(
                "legacy:" + srcs.get(0).uriString,
                preferences.getString("model_name", srcs.get(0).name),
                srcs,
                OperatingProfile.fromWire(prof),
                MtpPolicy.fromWire(mtp),
                StorageInspector.cacheDir(this).getAbsolutePath(),
                "",
                preferences.getInt("context_length", 2048),
                false,
                false
            ));
        }
    }

    void loadBundleIntoEngine(BundleSpec spec) {
        try {
            preferences.edit().putString("active_bundle_json", spec.toPersistentJson().toString()).apply();
        } catch (Exception ignored) {}
        engine.openSession(spec, this);
    }

    void unloadActiveModel() {
        preferences.edit().remove("active_bundle_json").remove("model_bundle_json")
            .remove("model_uri").remove("model_name").apply();
        engine.unloadModel(this);
        modelsScreen.refreshCatalog();
        chatScreen.refreshHeaderAndTelemetry();
        engineScreen.refreshInferenceStats();
        serverScreen.refresh();
    }

    void onOnboardingProfileRecommended(String prevProfile) {
        engineScreen.syncFromPreferences();
        String nextProfile = preferences.getString("operating_profile", "balanced");
        if (engine.activeSpec() != null && !nextProfile.equals(prevProfile)) {
            reloadSavedModel();
        }
    }

    @Override
    public void onSessionState(SessionState state, String message) {
        postIfActive(() -> {
            chatScreen.onEngineState(state, message);
            if (state == SessionState.READY || state == SessionState.ERROR || state == SessionState.IDLE) {
                modelsScreen.refreshCatalog();
            }
            if (activeTab == Tab.SERVER) serverScreen.refresh();
            if (activeTab == Tab.ENGINE) engineScreen.refreshInferenceStats();
        });
    }

    @Override
    public void onBundleInspected(BundleInspectResult inspect) {
        postIfActive(() -> {
            chatScreen.onBundleInspected(inspect);
            modelsScreen.refreshCatalog();
        });
    }

    @Override
    public void onToken(String piece) {
        postIfActive(() -> chatScreen.onTokenPiece(piece));
    }

    @Override
    public void onTurnComplete(EngineTurnResult result) {
        postIfActive(() -> {
            chatScreen.onTurnComplete(result);
            engineScreen.refreshInferenceStats();
            if (activeTab == Tab.SERVER) serverScreen.refresh();
        });
    }

    @Override
    public void onError(String message) {
        postIfActive(() -> chatScreen.onEngineError(message));
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request == ChatScreen.PICK_PHOTO && result == RESULT_OK && data != null && data.getData() != null) {
            chatScreen.loadPhotoUri(data.getData());
            return;
        }
        if (request == ChatScreen.PICK_VOICE && result == RESULT_OK && data != null) {
            chatScreen.onVoiceResult(data);
            return;
        }
        if (request == ChatSettings.PICK_DOCUMENTS && result == RESULT_OK && data != null) {
            legacySettings.importDocuments(data);
            return;
        }
        if (request != PICK_MODEL || result != RESULT_OK || data == null) return;

        ArrayList<Uri> uris = new ArrayList<>();
        ClipData clip = data.getClipData();
        if (clip != null && clip.getItemCount() > 0) {
            for (int i = 0; i < clip.getItemCount(); i++) {
                Uri u = clip.getItemAt(i).getUri();
                if (u != null) uris.add(u);
            }
        } else if (data.getData() != null) {
            uris.add(data.getData());
        }
        if (uris.isEmpty()) return;

        ArrayList<String> names = new ArrayList<>(uris.size());
        long[] sizes = new long[uris.size()];
        for (int i = 0; i < uris.size(); i++) {
            Uri u = uris.get(i);
            names.add(fileName(u, "component_" + i + ".gguf"));
            sizes[i] = fileSize(u);
            try {
                getContentResolver().takePersistableUriPermission(u, Intent.FLAG_GRANT_READ_URI_PERMISSION);
            } catch (SecurityException ignored) {}
        }
        modelsScreen.handlePickedUris(uris, names, sizes);
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        chatScreen.receiveShare(intent);
        navigateTo(Tab.CHAT);
    }

    @Override
    protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        out.putInt("active_tab", activeTab.ordinal());
        chatScreen.saveState(out);
    }

    @Override
    public void onBackPressed() {
        if (activeTab != Tab.CHAT) navigateTo(Tab.CHAT);
        else super.onBackPressed();
    }

    @Override
    protected void onPause() {
        engineScreen.setVisibleMonitoring(false);
        serverScreen.setVisibleMonitoring(false);
        super.onPause();
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (activeTab == Tab.ENGINE) engineScreen.setVisibleMonitoring(true);
        if (activeTab == Tab.SERVER) serverScreen.setVisibleMonitoring(true);
    }

    @Override
    public void onTrimMemory(int level) {
        super.onTrimMemory(level);
        if (level >= TRIM_MEMORY_RUNNING_LOW && engine != null) {
            engine.requestLowMemoryTrim();
        }
    }

    @Override
    protected void onDestroy() {
        phoneActions.close();
        legacySettings.close();
        engine.shutdown();
        localExec.execute(storage::close);
        localExec.shutdown();
        super.onDestroy();
    }

    // Accessors and compatibility helpers for existing ChatSettings / PhoneActions
    PocketNpuEngine engine() { return engine; }
    DesignTokens tokens() { return tokens; }
    SharedPreferences preferences() { return preferences; }
    ChatStorage storage() { return storage; }
    PhoneActions phoneActions() { return phoneActions; }
    ChatSettings legacySettings() { return legacySettings; }
    ChatScreen chatScreen() { return chatScreen; }

    String fileName(Uri uri, String fallback) {
        try (Cursor cursor = getContentResolver().query(
                uri, new String[] { OpenableColumns.DISPLAY_NAME }, null, null, null)) {
            if (cursor != null && cursor.moveToFirst()) {
                String name = cursor.getString(0);
                if (name != null && !name.trim().isEmpty()) return name;
            }
        } catch (RuntimeException ignored) {}
        return fallback;
    }

    long fileSize(Uri uri) {
        try (Cursor cursor = getContentResolver().query(
                uri, new String[] { OpenableColumns.SIZE }, null, null, null)) {
            if (cursor != null && cursor.moveToFirst() && !cursor.isNull(0)) {
                return Math.max(0L, cursor.getLong(0));
            }
        } catch (RuntimeException ignored) {}
        return 0L;
    }

    String modelDescription() { return engine.activeModelLabel(); }
    boolean modelReadyForActions() { return chatScreen.modelReadyForActions(); }
    void pickModel() { navigateTo(Tab.MODELS); }
    void showHistory() { navigateTo(Tab.CHAT); chatScreen.showHistory(); }
    void enterActionMode() { navigateTo(Tab.CHAT); chatScreen.enterActionMode(); }
    void refreshSettings() {
        if (activeTab == Tab.SETTINGS) settingsScreen.refresh();
    }
    void openMcpTools() { legacySettings.mcpSettings(); }
    void attachToolResult(String name, String output) { navigateTo(Tab.CHAT); chatScreen.attachToolResult(name, output); }
    void actionLaunched(String request, String statusText) { chatScreen.handleActionLaunched(request, statusText); }

    void runLocal(Runnable action) {
        localExec.execute(() -> {
            try { action.run(); }
            catch (RuntimeException e) { postIfActive(() -> showFeedback("Could not update local storage.", true)); }
        });
    }

    void postIfActive(Runnable action) {
        runOnUiThread(() -> {
            if (!isFinishing() && !isDestroyed()) action.run();
        });
    }

    void showFeedback(String text, boolean error) {
        if (chatScreen != null && (activeTab == Tab.CHAT || error)) {
            chatScreen.setStatus(text, error);
        }
        Toast.makeText(this, text, Toast.LENGTH_SHORT).show();
    }

    int dp(float v) { return DesignTokens.dp(this, v); }
    TextView label(String txt, int sp, int col, boolean bold) { return UiKit.label(this, txt, sp, col, bold); }
    Button button(String txt, boolean primary) {
        return primary ? UiKit.primaryButton(this, tokens, txt) : UiKit.secondaryButton(this, tokens, txt);
    }
    GradientDrawable surface(int fill, int r, int stroke) { return UiKit.shape(this, fill, r, stroke, 1); }
    RippleDrawable touchSurface(int fill, int r, int stroke) { return UiKit.touchSurface(this, tokens, fill, r, stroke); }
    Drawable tinted(int res, int size, int col) { return UiKit.tintedIcon(this, res, size, col); }
    ImageButton iconButton(String name, int res, boolean primary) { return UiKit.iconButton(this, tokens, name, res, primary); }
    void reveal(View view, int offset) {
        if (!DesignTokens.animationsEnabled() || view == null) return;
        view.animate().cancel();
        view.setAlpha(0f);
        view.setTranslationY(dp(offset));
        view.animate().alpha(1f).translationY(0f).setDuration(150).start();
    }
}
