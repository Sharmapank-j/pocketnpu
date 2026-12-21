package com.pocketnpu.app;

import android.content.Intent;
import android.net.Uri;
import android.text.Editable;
import android.text.TextWatcher;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import com.pocketnpu.app.ui.DesignTokens;
import com.pocketnpu.app.ui.UiKit;
import com.pocketnpu.engine.BundleInspectResult;
import com.pocketnpu.engine.BundleSource;
import com.pocketnpu.engine.BundleSpec;
import com.pocketnpu.engine.OperatingProfile;
import com.pocketnpu.engine.StorageInspector;

import org.json.JSONArray;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;

/**
 * Multi-component GGUF Model Manager screen.
 * Groups split shards, vision projectors, MTP heads, and .pnpu-exp stores as cohesive bundles.
 */
final class ModelsScreen {
    private enum Filter { ALL, BUNDLES, DENSE, INTERNAL, FAVOURITES }

    private final MainActivity activity;
    private DesignTokens t;
    private LinearLayout root;
    private LinearLayout listContainer;
    private EditText searchBox;
    private Filter activeFilter = Filter.ALL;
    private boolean gridMode = false;
    private String queryText = "";
    private BundleSpec appendTargetBundle;
    private final HashMap<String, BundleInspectResult> cachedInspects = new HashMap<>();

    ModelsScreen(MainActivity activity, DesignTokens t) {
        this.activity = activity;
        this.t = t;
    }

    View buildView(DesignTokens tokens) {
        this.t = tokens;
        LinearLayout page = new LinearLayout(activity);
        page.setOrientation(LinearLayout.VERTICAL);
        page.setBackgroundColor(t.bgPrimary);

        LinearLayout header = new LinearLayout(activity);
        header.setOrientation(LinearLayout.VERTICAL);
        int p = DesignTokens.dp(activity, 14);
        header.setPadding(p, p, p, DesignTokens.dp(activity, 8));
        header.setBackgroundColor(t.bgSecondary);

        LinearLayout topRow = new LinearLayout(activity);
        topRow.setGravity(Gravity.CENTER_VERTICAL);
        TextView title = UiKit.pageTitle(activity, t, "Models");
        topRow.addView(title, new LinearLayout.LayoutParams(0, -2, 1f));

        Button gridBtn = UiKit.secondaryButton(activity, t, gridMode ? "List" : "Grid");
        gridBtn.setMinimumWidth(0);
        gridBtn.setOnClickListener(v -> {
            gridMode = !gridMode;
            gridBtn.setText(gridMode ? "List" : "Grid");
            refreshCatalog();
        });
        LinearLayout.LayoutParams gLp = new LinearLayout.LayoutParams(-2, -2);
        gLp.setMarginEnd(DesignTokens.dp(activity, 6));
        topRow.addView(gridBtn, gLp);

        header.addView(topRow);
        LinearLayout imports = new LinearLayout(activity);
        imports.setPadding(0, DesignTokens.dp(activity, 8), 0, 0);
        Button importBtn = UiKit.primaryButton(activity, t, "Import GGUF");
        importBtn.setOnClickListener(v -> pickModelFiles(null));
        LinearLayout.LayoutParams imLp = new LinearLayout.LayoutParams(-2, -2);
        imLp.setMarginEnd(DesignTokens.dp(activity, 6));
        imLp.width = 0;
        imLp.weight = 1;
        imports.addView(importBtn, imLp);

        Button urlBtn = UiKit.secondaryButton(activity, t, "Add URL");
        urlBtn.setMinimumWidth(0);
        urlBtn.setOnClickListener(v -> showAddRemoteUrlDialog());
        imports.addView(urlBtn);
        header.addView(imports);

        searchBox = UiKit.searchInput(activity, t, "Search models, architectures, shards…");
        LinearLayout.LayoutParams sLp = new LinearLayout.LayoutParams(-1, -2);
        sLp.topMargin = DesignTokens.dp(activity, 10);
        header.addView(searchBox, sLp);
        searchBox.setText(queryText);
        searchBox.setSelection(searchBox.length());
        searchBox.addTextChangedListener(new TextWatcher() {
            public void beforeTextChanged(CharSequence s, int start, int count, int after) {}
            public void onTextChanged(CharSequence s, int start, int before, int count) {
                queryText = s == null ? "" : s.toString().trim().toLowerCase(Locale.ROOT);
                refreshCatalog();
            }
            public void afterTextChanged(Editable s) {}
        });

        HorizontalScrollView filterScroll = new HorizontalScrollView(activity);
        filterScroll.setHorizontalScrollBarEnabled(false);
        LinearLayout chips = new LinearLayout(activity);
        chips.setPadding(0, DesignTokens.dp(activity, 10), 0, DesignTokens.dp(activity, 2));
        for (Filter f : Filter.values()) {
            String name = f.name().charAt(0) + f.name().substring(1).toLowerCase(Locale.ROOT);
            boolean sel = (f == activeFilter);
            TextView chip = UiKit.badge(
                activity, name,
                sel ? t.onAccent : t.textSecondary,
                sel ? t.accentPrimary : t.surface,
                sel ? t.accentPrimary : t.border
            );
            chip.setMinHeight(DesignTokens.dp(activity, 34));
            chip.setGravity(Gravity.CENTER_VERTICAL);
            chip.setOnClickListener(v -> {
                activeFilter = f;
                refreshCatalog();
                rebuildFilterChips(chips);
            });
            LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(-2, -2);
            clp.setMarginEnd(DesignTokens.dp(activity, 8));
            chips.addView(chip, clp);
        }
        filterScroll.addView(chips);
        header.addView(filterScroll);
        page.addView(header);
        page.addView(UiKit.divider(activity, t));

        ScrollView sv = new ScrollView(activity);
        listContainer = new LinearLayout(activity);
        listContainer.setOrientation(LinearLayout.VERTICAL);
        listContainer.setPadding(p, DesignTokens.dp(activity, 12), p, DesignTokens.dp(activity, 20));
        sv.addView(listContainer);
        page.addView(sv, new LinearLayout.LayoutParams(-1, 0, 1f));
        this.root = page;
        refreshCatalog();
        return page;
    }

    private void rebuildFilterChips(LinearLayout chips) {
        int i = 0;
        for (Filter f : Filter.values()) {
            TextView chip = (TextView) chips.getChildAt(i++);
            boolean sel = (f == activeFilter);
            chip.setTextColor(sel ? t.onAccent : t.textSecondary);
            chip.setBackground(UiKit.shape(activity, sel ? t.accentPrimary : t.surface, 99, sel ? t.accentPrimary : t.border, 1));
        }
    }

    void pickModelFiles(BundleSpec appendTo) {
        this.appendTargetBundle = appendTo;
        Intent picker = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        picker.setType("*/*");
        picker.addCategory(Intent.CATEGORY_OPENABLE);
        picker.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
        picker.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
        activity.startActivityForResult(picker, MainActivity.PICK_MODEL);
    }

    void handlePickedUris(ArrayList<Uri> uris, ArrayList<String> names, long[] sizes) {
        if (uris.isEmpty()) return;
        ArrayList<BundleSource> newSources = new ArrayList<>();
        for (int i = 0; i < uris.size(); i++) {
            long sz = (sizes != null && i < sizes.length) ? sizes[i] : 0L;
            newSources.add(BundleSource.fromSafUri(uris.get(i).toString(), names.get(i), sz));
        }
        BundleSpec merged;
        String profile = activity.preferences().getString("operating_profile", "balanced");
        String mtp = activity.preferences().getString("mtp_policy", "auto");
        String cache = StorageInspector.cacheDir(activity).getAbsolutePath();
        if (appendTargetBundle != null) {
            ArrayList<BundleSource> combined = new ArrayList<>(appendTargetBundle.sources);
            combined.addAll(newSources);
            merged = new BundleSpec(
                appendTargetBundle.id,
                appendTargetBundle.displayName + " (+" + newSources.size() + ")",
                combined,
                OperatingProfile.fromWire(profile),
                com.pocketnpu.engine.MtpPolicy.fromWire(mtp),
                cache,
                activity.preferences().getString("kv_override", ""),
                activity.preferences().getInt("context_length", 2048),
                activity.preferences().getBoolean("allow_remote_streaming", false),
                false
            );
            appendTargetBundle = null;
        } else {
            String title = names.size() == 1 ? names.get(0) : ChatStorage.shorten(names.get(0), 28) + " +" + (names.size() - 1);
            merged = new BundleSpec(
                "saf:" + uris.get(0),
                title,
                newSources,
                OperatingProfile.fromWire(profile),
                com.pocketnpu.engine.MtpPolicy.fromWire(mtp),
                cache,
                activity.preferences().getString("kv_override", ""),
                activity.preferences().getInt("context_length", 2048),
                activity.preferences().getBoolean("allow_remote_streaming", false),
                false
            );
        }
        saveBundleToCatalog(merged);
        activity.loadBundleIntoEngine(merged);
        refreshCatalog();
    }

    void refreshCatalog() {
        if (listContainer == null) return;
        listContainer.removeAllViews();

        List<BundleSpec> local = activity.engine().discoverLocalBundles();
        LinkedHashMap<String, BundleSpec> localById = new LinkedHashMap<>();
        for (BundleSpec l : local) localById.put(l.id, l);
        List<BundleSpec> saved = loadSavedCatalog();
        ArrayList<BundleSpec> all = new ArrayList<>();
        HashSet<String> seenIds = new HashSet<>();
        for (BundleSpec s : saved) {
            BundleSpec freshLocal = localById.get(s.id);
            if (freshLocal != null) {
                ArrayList<BundleSource> mergedSources = new ArrayList<>(freshLocal.sources);
                HashSet<String> keys = new HashSet<>();
                for (BundleSource fs : freshLocal.sources) {
                    keys.add(fs.filePath.isEmpty() ? fs.uriString : fs.filePath);
                }
                for (BundleSource extra : s.sources) {
                    String k = extra.filePath.isEmpty() ? extra.uriString : extra.filePath;
                    if (!k.isEmpty() && keys.add(k)) {
                        mergedSources.add(extra);
                    }
                }
                String label = freshLocal.displayName;
                if (mergedSources.size() > freshLocal.sources.size()) {
                    label = s.displayName;
                }
                all.add(new BundleSpec(
                    s.id,
                    label,
                    mergedSources,
                    s.profile,
                    s.mtpPolicy,
                    s.cacheDir.isEmpty() ? freshLocal.cacheDir : s.cacheDir,
                    s.kvOverride,
                    s.contextLenOverride,
                    s.allowRemoteStreaming,
                    s.discoverSiblings || freshLocal.discoverSiblings
                ));
            } else {
                all.add(s);
            }
            seenIds.add(s.id);
        }
        for (BundleSpec l : local) {
            if (!seenIds.contains(l.id)) all.add(l);
        }

        String internalRoot = StorageInspector.internalModelsDir(activity).getAbsolutePath();
        HashSet<String> favs = loadFavourites();
        ArrayList<BundleSpec> filtered = new ArrayList<>();
        for (BundleSpec spec : all) {
            boolean isMulti = spec.sources.size() > 1;
            boolean isInt = false;
            StringBuilder matchBuf = new StringBuilder(spec.displayName.toLowerCase(Locale.ROOT));
            BundleInspectResult known = cachedInspects.get(spec.id);
            if (activity.engine().activeSpec() != null && activity.engine().activeSpec().id.equals(spec.id)) {
                known = activity.engine().activeInspect();
            }
            if (known != null) matchBuf.append(' ').append(known.primaryArch.toLowerCase(Locale.ROOT))
                .append(' ').append(known.modelName.toLowerCase(Locale.ROOT));
            for (BundleSource s : spec.sources) {
                matchBuf.append(' ').append(s.name.toLowerCase(Locale.ROOT));
                if (!s.filePath.isEmpty() && (s.filePath.startsWith(internalRoot) || s.filePath.contains("/files/models"))) {
                    isInt = true;
                }
            }
            if (!queryText.isEmpty() && !matchBuf.toString().contains(queryText)) continue;
            if (activeFilter == Filter.BUNDLES && !isMulti) continue;
            if (activeFilter == Filter.DENSE && isMulti) continue;
            if (activeFilter == Filter.INTERNAL && !isInt) continue;
            if (activeFilter == Filter.FAVOURITES && !favs.contains(spec.id)) continue;
            filtered.add(spec);
        }

        BundleSpec selected = activity.engine().activeSpec();
        filtered.sort(java.util.Comparator.comparingInt(item ->
            selected != null && item.id.equals(selected.id) ? 0 : favs.contains(item.id) ? 1 : 2));
        if (filtered.isEmpty()) {
            LinearLayout empty = UiKit.card(activity, t);
            empty.addView(UiKit.label(activity, "No GGUF models found matching filters", 15, t.textPrimary, true));
            TextView sub = UiKit.label(activity,
                "Try a different search or filter, or import a local model.",
                13, t.textSecondary, false);
            sub.setPadding(0, DesignTokens.dp(activity, 6), 0, DesignTokens.dp(activity, 10));
            empty.addView(sub);
            Button pick = UiKit.primaryButton(activity, t, "Import GGUF Files / Bundle");
            pick.setOnClickListener(v -> pickModelFiles(null));
            empty.addView(pick);
            listContainer.addView(empty);
            return;
        }

        LinearLayout rowPair = null;
        boolean wide = gridMode && activity.getResources().getConfiguration().screenWidthDp >= 360;
        for (int i = 0; i < filtered.size(); i++) {
            View card = buildBundleCard(filtered.get(i), favs, wide);
            if (wide) {
                if (i % 2 == 0) {
                    rowPair = new LinearLayout(activity);
                    rowPair.setOrientation(LinearLayout.HORIZONTAL);
                    rowPair.setPadding(0, 0, 0, DesignTokens.dp(activity, 10));
                    LinearLayout.LayoutParams p1 = new LinearLayout.LayoutParams(0, -2, 1f);
                    p1.setMarginEnd(DesignTokens.dp(activity, 8));
                    rowPair.addView(card, p1);
                    listContainer.addView(rowPair);
                } else {
                    rowPair.addView(card, new LinearLayout.LayoutParams(0, -2, 1f));
                }
            } else {
                listContainer.addView(card);
            }
        }
    }

    private View buildBundleCard(BundleSpec spec, HashSet<String> favs, boolean compactCard) {
        LinearLayout card = UiKit.card(activity, t);
        if (compactCard) {
            int cp = DesignTokens.dp(activity, 10);
            card.setPadding(cp, cp, cp, cp);
        }
        BundleSpec curActive = activity.engine().activeSpec();
        boolean isActive = curActive != null && curActive.id.equals(spec.id) && activity.engine().isSessionReady();
        BundleInspectResult inspect = isActive && activity.engine().activeInspect() != null
            ? activity.engine().activeInspect() : cachedInspects.get(spec.id);

        LinearLayout hdr = new LinearLayout(activity);
        hdr.setGravity(Gravity.CENTER_VERTICAL);
        TextView name = UiKit.label(activity, inspect != null && !inspect.modelName.isEmpty() ? inspect.modelName : spec.displayName, 15, t.textPrimary, true);
        name.setMaxLines(2);
        name.setEllipsize(android.text.TextUtils.TruncateAt.END);
        if (compactCard) {
            name.setTextSize(14);
            name.setMinLines(2);
            name.setTooltipText(name.getText());
            hdr.addView(UiKit.label(activity, isActive ? "●  Ready" : spec.sources.size() > 1 ? "Bundle" : "Model",
                12, isActive ? t.success : t.textSecondary, true), new LinearLayout.LayoutParams(0, -2, 1f));
        } else hdr.addView(name, new LinearLayout.LayoutParams(0, -2, 1f));

        boolean isFav = favs.contains(spec.id);
        TextView star = UiKit.label(activity, isFav ? "★" : "☆", 18, isFav ? t.warning : t.textSecondary, true);
        star.setPadding(DesignTokens.dp(activity, 8), DesignTokens.dp(activity, 4), DesignTokens.dp(activity, 6), DesignTokens.dp(activity, 4));
        star.setMinWidth(DesignTokens.dp(activity, 48));
        star.setMinHeight(DesignTokens.dp(activity, 48));
        star.setGravity(Gravity.CENTER);
        star.setContentDescription((isFav ? "Unfavorite " : "Favorite ") + spec.displayName);
        star.setOnClickListener(v -> {
            toggleFavourite(spec.id);
            refreshCatalog();
        });
        hdr.addView(star);
        if (isActive) {
            card.setBackground(UiKit.shape(activity, t.surface, 16, t.accentSecondary, 1));
            TextView loaded = UiKit.badge(activity, "Ready", t.success, (t.success & 0x00FFFFFF) | 0x18000000, 0);
            if (!compactCard) hdr.addView(loaded);
        }
        card.addView(hdr);
        if (compactCard) card.addView(name);

        long totalBytes = 0;
        boolean hasSaf = false;
        for (BundleSource s : spec.sources) {
            totalBytes += s.sizeBytes;
            if (s.isSafUri()) hasSaf = true;
        }
        String subStr = (inspect != null && !inspect.primaryArch.isEmpty() ? inspect.primaryArch + " · " : "")
            + spec.sources.size() + (spec.sources.size() == 1 ? " file" : " components")
            + (totalBytes > 0 ? " · " + StorageInspector.formatBytes(totalBytes) : (inspect != null ? " · " + StorageInspector.formatBytes(inspect.totalWeightBytes) : ""))
            + (spec.id.startsWith("url:") ? " · Remote" : hasSaf ? " · Files" : " · Local");
        TextView sub = UiKit.label(activity, subStr, 12, t.textSecondary, false);
        sub.setPadding(0, DesignTokens.dp(activity, 3), 0, DesignTokens.dp(activity, 8));
        if (compactCard) sub.setMinLines(2);
        card.addView(sub);

        HorizontalScrollView compScroll = new HorizontalScrollView(activity);
        compScroll.setHorizontalScrollBarEnabled(false);
        LinearLayout compRow = new LinearLayout(activity);
        for (BundleSource s : spec.sources) {
            String role = s.roleHint.wire.toUpperCase(Locale.ROOT);
            int tone = s.roleHint == BundleSource.RoleHint.MMPROJ ? t.accentSecondary
                : s.roleHint == BundleSource.RoleHint.MTP ? t.warning
                : s.roleHint == BundleSource.RoleHint.EXP_STORE ? t.success : t.accentPrimary;
            TextView pill = UiKit.badge(activity, role + " · " + ChatStorage.shorten(s.name, 20),
                tone, (tone & 0x00FFFFFF) | 0x1A000000, tone);
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-2, -2);
            lp.setMarginEnd(DesignTokens.dp(activity, 6));
            compRow.addView(pill, lp);
        }
        compScroll.addView(compRow);
        if (spec.sources.size() > 1 && !compactCard) card.addView(compScroll);

        TextView assessView = UiKit.monoLabel(activity, "", 12, t.textSecondary);
        assessView.setPadding(0, DesignTokens.dp(activity, 8), 0, 0);
        assessView.setVisibility(View.GONE);
        if (inspect != null) {
            renderInspectSummary(inspect, assessView);
            if (!inspect.hasError()) assessView.setVisibility(View.GONE);
        }
        card.addView(assessView);

        int btnPadH = DesignTokens.dp(activity, compactCard ? 6 : 12);
        int btnPadV = DesignTokens.dp(activity, 10);
        Button loadBtn = UiKit.primaryButton(activity, t, isActive ? "Reload" : "Load");
        loadBtn.setSingleLine(false);
        loadBtn.setMinWidth(0);
        loadBtn.setMinimumWidth(0);
        loadBtn.setPadding(btnPadH, btnPadV, btnPadH, btnPadV);
        loadBtn.setOnClickListener(v -> {
            if (activity.chatScreen().isBusy()) {
                activity.showFeedback("Finish the current chat turn before switching models.", false);
                return;
            }
            String prof = activity.preferences().getString("operating_profile", "balanced");
            String mtp = activity.preferences().getString("mtp_policy", "auto");
            BundleSpec configured = new BundleSpec(
                spec.id, spec.displayName, spec.sources,
                OperatingProfile.fromWire(prof), com.pocketnpu.engine.MtpPolicy.fromWire(mtp),
                spec.cacheDir, activity.preferences().getString("kv_override", ""),
                activity.preferences().getInt("context_length", 2048),
                activity.preferences().getBoolean("allow_remote_streaming", false),
                spec.discoverSiblings
            );
            activity.loadBundleIntoEngine(configured);
            activity.navigateTo(MainActivity.Tab.CHAT);
        });

        Button assessBtn = UiKit.secondaryButton(activity, t, inspect != null ? "Details" : "Assess");
        assessBtn.setSingleLine(false);
        assessBtn.setMinWidth(0);
        assessBtn.setMinimumWidth(0);
        assessBtn.setPadding(btnPadH, btnPadV, btnPadH, btnPadV);
        assessBtn.setOnClickListener(v -> {
            BundleInspectResult details = inspect != null ? inspect : cachedInspects.get(spec.id);
            if (details != null && !details.hasError()) {
                if (assessView.getVisibility() == View.VISIBLE) {
                    assessView.setVisibility(View.GONE);
                    assessBtn.setText("Details");
                } else {
                    renderInspectSummary(details, assessView);
                    assessBtn.setText("Hide");
                }
                return;
            }
            assessBtn.setEnabled(false);
            assessView.setVisibility(View.VISIBLE);
            assessView.setText("Inspecting GGUF metadata & out-of-core schedule…");
            String prof = activity.preferences().getString("operating_profile", "balanced");
            BundleSpec configured = new BundleSpec(
                spec.id, spec.displayName, spec.sources,
                OperatingProfile.fromWire(prof), com.pocketnpu.engine.MtpPolicy.fromWire(activity.preferences().getString("mtp_policy", "auto")),
                spec.cacheDir, activity.preferences().getString("kv_override", ""),
                activity.preferences().getInt("context_length", 2048),
                activity.preferences().getBoolean("allow_remote_streaming", false), spec.discoverSiblings
            );
            activity.engine().inspectBundleAsync(configured, (res, err) -> activity.postIfActive(() -> {
                assessBtn.setEnabled(true);
                if (res != null) {
                    assessBtn.setText(res.hasError() ? "Retry" : "Hide");
                    cachedInspects.put(spec.id, res);
                    renderInspectSummary(res, assessView);
                } else {
                    assessView.setTextColor(t.error);
                    assessView.setText("Error: " + err);
                }
            }));
        });

        Button addBtn = UiKit.secondaryButton(activity, t, "+ Part");
        addBtn.setSingleLine(true);
        addBtn.setMinWidth(0);
        addBtn.setMinimumWidth(0);
        addBtn.setPadding(btnPadH, btnPadV, btnPadH, btnPadV);
        addBtn.setOnClickListener(v -> pickModelFiles(spec));

        Button trailingBtn = null;
        if (isActive) {
            trailingBtn = UiKit.dangerButton(activity, t, "Unload");
            trailingBtn.setSingleLine(true);
            trailingBtn.setMinWidth(0);
            trailingBtn.setMinimumWidth(0);
            trailingBtn.setPadding(btnPadH, btnPadV, btnPadH, btnPadV);
            trailingBtn.setOnClickListener(v -> {
                activity.unloadActiveModel();
                activity.showFeedback("Model unloaded from RAM.", false);
            });
        } else if (hasSaf || spec.id.startsWith("url:") || hasInternalFiles(spec)) {
            trailingBtn = UiKit.dangerButton(activity, t, "×");
            trailingBtn.setSingleLine(true);
            trailingBtn.setMinWidth(0);
            trailingBtn.setMinimumWidth(0);
            trailingBtn.setContentDescription("Remove bundle");
            trailingBtn.setOnClickListener(v -> confirmRemoveBundle(spec));
        }

        if (compactCard || activity.getResources().getConfiguration().fontScale > 1.15f) {
            LinearLayout row1 = new LinearLayout(activity);
            row1.setPadding(0, DesignTokens.dp(activity, 10), 0, 0);
            LinearLayout.LayoutParams r1a = new LinearLayout.LayoutParams(0, -2, 1f);
            r1a.setMarginEnd(DesignTokens.dp(activity, 6));
            row1.addView(loadBtn, r1a);
            row1.addView(assessBtn, new LinearLayout.LayoutParams(0, -2, 1f));
            card.addView(row1);

            LinearLayout row2 = new LinearLayout(activity);
            row2.setPadding(0, DesignTokens.dp(activity, 6), 0, 0);
            LinearLayout.LayoutParams r2a = new LinearLayout.LayoutParams(0, -2, 1f);
            if (trailingBtn != null) r2a.setMarginEnd(DesignTokens.dp(activity, 6));
            row2.addView(addBtn, r2a);
            if (trailingBtn != null) {
                row2.addView(trailingBtn, new LinearLayout.LayoutParams(0, -2, isActive ? 1f : 0.6f));
            }
            card.addView(row2);
        } else {
            LinearLayout actions = new LinearLayout(activity);
            actions.setPadding(0, DesignTokens.dp(activity, 10), 0, 0);
            LinearLayout.LayoutParams b1 = new LinearLayout.LayoutParams(0, -2, 1f);
            b1.setMarginEnd(DesignTokens.dp(activity, 6));
            actions.addView(loadBtn, b1);

            LinearLayout.LayoutParams b2 = new LinearLayout.LayoutParams(-2, -2);
            b2.setMarginEnd(DesignTokens.dp(activity, 6));
            actions.addView(assessBtn, b2);
            actions.addView(addBtn);

            if (trailingBtn != null) {
                LinearLayout.LayoutParams tlp = new LinearLayout.LayoutParams(-2, -2);
                tlp.setMarginStart(DesignTokens.dp(activity, 6));
                actions.addView(trailingBtn, tlp);
            }
            card.addView(actions);
        }

        if (hasSaf) {
            Button stageBtn = UiKit.secondaryButton(activity, t, "Copy to Internal App Flash (Fast OOC)");
            LinearLayout.LayoutParams stLp = new LinearLayout.LayoutParams(-1, -2);
            stLp.topMargin = DesignTokens.dp(activity, 6);
            stageBtn.setOnClickListener(v -> {
                stageBtn.setEnabled(false);
                stageBtn.setText("Copying to /data/files/models…");
                activity.engine().stageSourcesToInternalAsync(spec, (staged, err) -> activity.postIfActive(() -> {
                    if (staged != null) {
                        removeBundleFromCatalog(spec.id);
                        saveBundleToCatalog(staged);
                        BundleSpec cur = activity.engine().activeSpec();
                        if (cur != null && cur.id.equals(spec.id)) {
                            activity.loadBundleIntoEngine(staged);
                        }
                        refreshCatalog();
                        activity.showFeedback("Copied to internal flash.", false);
                    } else {
                        stageBtn.setEnabled(true);
                        stageBtn.setText("Copy to Internal App Flash (Fast OOC)");
                        activity.showFeedback("Copy failed: " + err, true);
                    }
                }));
            });
            card.addView(stageBtn, stLp);
        }
        return card;
    }

    private boolean hasInternalFiles(BundleSpec spec) {
        String intDir = StorageInspector.internalModelsDir(activity).getAbsolutePath();
        for (BundleSource s : spec.sources) {
            if (!s.filePath.isEmpty() && s.filePath.startsWith(intDir)) return true;
        }
        return false;
    }

    private void confirmRemoveBundle(BundleSpec spec) {
        boolean deleteInternal = hasInternalFiles(spec);
        new android.app.AlertDialog.Builder(activity)
            .setTitle("Remove model bundle?")
            .setMessage(deleteInternal
                ? "Remove " + spec.displayName + " from catalog and delete copied files in internal app flash?"
                : "Remove " + spec.displayName + " from saved catalog?")
            .setNegativeButton("Cancel", null)
            .setPositiveButton("Remove", (d, w) -> {
                if (deleteInternal) {
                    String intDir = StorageInspector.internalModelsDir(activity).getAbsolutePath();
                    for (BundleSource s : spec.sources) {
                        if (!s.filePath.isEmpty() && s.filePath.startsWith(intDir)) {
                            new java.io.File(s.filePath).delete();
                        }
                    }
                }
                removeBundleFromCatalog(spec.id);
                refreshCatalog();
                activity.showFeedback("Bundle removed.", false);
            })
            .show();
    }

    private void showAddRemoteUrlDialog() {
        EditText urlInput = UiKit.searchInput(activity, t, "https://.../model.gguf");
        urlInput.setInputType(android.text.InputType.TYPE_CLASS_TEXT | android.text.InputType.TYPE_TEXT_VARIATION_URI);
        LinearLayout box = new LinearLayout(activity);
        box.setOrientation(LinearLayout.VERTICAL);
        int p = DesignTokens.dp(activity, 16);
        box.setPadding(p, p, p, p);
        TextView note = UiKit.label(activity,
            "Streams tensors via HTTP Range into local block cache (never treats remote storage as RAM). HTTPS recommended.",
            12, t.textSecondary, false);
        note.setPadding(0, 0, 0, DesignTokens.dp(activity, 8));
        box.addView(note);
        box.addView(urlInput);
        new android.app.AlertDialog.Builder(activity)
            .setTitle("Add Remote GGUF URL")
            .setView(box)
            .setNegativeButton("Cancel", null)
            .setPositiveButton("Add & Load", (d, w) -> {
                String url = urlInput.getText().toString().trim();
                if (!url.startsWith("https://") && !url.startsWith("http://")) {
                    activity.showFeedback("Enter a valid https:// or http:// GGUF URL.", true);
                    return;
                }
                String name = url.substring(url.lastIndexOf('/') + 1);
                if (name.isEmpty() || !name.toLowerCase(Locale.ROOT).endsWith(".gguf")) {
                    name = "remote-model.gguf";
                }
                ArrayList<BundleSource> srcs = new ArrayList<>();
                srcs.add(BundleSource.fromFilePath(url, name, 0L));
                activity.preferences().edit().putBoolean("allow_remote_streaming", true).apply();
                String prof = activity.preferences().getString("operating_profile", "balanced");
                if ("offline-only".equals(prof)) {
                    prof = "cloud-assisted";
                    activity.preferences().edit().putString("operating_profile", prof).apply();
                }
                BundleSpec spec = new BundleSpec(
                    "url:" + url, name, srcs, OperatingProfile.fromWire(prof),
                    com.pocketnpu.engine.MtpPolicy.fromWire(activity.preferences().getString("mtp_policy", "auto")),
                    StorageInspector.cacheDir(activity).getAbsolutePath(),
                    activity.preferences().getString("kv_override", ""),
                    activity.preferences().getInt("context_length", 2048),
                    true,
                    false
                );
                saveBundleToCatalog(spec);
                activity.loadBundleIntoEngine(spec);
                refreshCatalog();
                activity.navigateTo(MainActivity.Tab.CHAT);
            })
            .show();
    }

    private void renderInspectSummary(BundleInspectResult r, TextView tv) {
        tv.setVisibility(View.VISIBLE);
        if (r.hasError()) {
            tv.setTextColor(t.error);
            tv.setText("Incompatible: " + r.error);
            return;
        }
        tv.setTextColor(t.textSecondary);
        StringBuilder sb = new StringBuilder();
        sb.append("Arch: ").append(r.primaryArch)
          .append(" | Tensors: ").append(r.totalTensorsIndexed)
          .append(" | Weights: ").append(StorageInspector.formatBytes(r.totalWeightBytes)).append('\n')
          .append("Mode: ").append(r.memoryMode)
          .append(" | Est. Cache: ").append(StorageInspector.formatBytes(r.expertCacheBudgetBytes))
          .append(" | KV: ").append(r.kvDtype).append(" (ctx ").append(r.maxContextLen).append(")\n")
          .append("MTP: ").append(r.mtpRecommended ? "Recommended" : "Not recommended")
          .append(" (").append(r.mtpReason).append(")\n");
        for (BundleInspectResult.ComponentInfo c : r.components) {
            sb.append(" • ").append(c.role).append(": ")
              .append(c.suitableForLiveWeights ? "Live-Ready" : "Backing-Only")
              .append(" [").append(c.storageKind).append(", ")
              .append(StorageInspector.formatBytes(c.fileBytes)).append("]\n");
        }
        for (String w : r.warnings) sb.append(" ! ").append(w).append('\n');
        tv.setText(sb.toString().trim());
    }

    private void saveBundleToCatalog(BundleSpec spec) {
        try {
            JSONArray cur = new JSONArray(activity.preferences().getString("saved_catalog_json", "[]"));
            JSONArray next = new JSONArray();
            next.put(spec.toPersistentJson());
            for (int i = 0; i < cur.length() && next.length() < 16; i++) {
                JSONObject o = cur.optJSONObject(i);
                if (o != null && !spec.id.equals(o.optString("id"))) next.put(o);
            }
            activity.preferences().edit().putString("saved_catalog_json", next.toString()).apply();
        } catch (Exception ignored) {}
    }

    private void removeBundleFromCatalog(String id) {
        try {
            JSONArray cur = new JSONArray(activity.preferences().getString("saved_catalog_json", "[]"));
            JSONArray next = new JSONArray();
            for (int i = 0; i < cur.length(); i++) {
                JSONObject o = cur.optJSONObject(i);
                if (o != null && !id.equals(o.optString("id"))) next.put(o);
            }
            activity.preferences().edit().putString("saved_catalog_json", next.toString()).apply();
        } catch (Exception ignored) {}
    }

    private List<BundleSpec> loadSavedCatalog() {
        ArrayList<BundleSpec> out = new ArrayList<>();
        try {
            JSONArray arr = new JSONArray(activity.preferences().getString("saved_catalog_json", "[]"));
            for (int i = 0; i < arr.length(); i++) {
                JSONObject o = arr.optJSONObject(i);
                if (o != null) out.add(BundleSpec.fromPersistentJson(o));
            }
        } catch (Exception ignored) {}
        return out;
    }

    private HashSet<String> loadFavourites() {
        return new HashSet<>(activity.preferences().getStringSet("favourite_bundles", new HashSet<>()));
    }

    private void toggleFavourite(String id) {
        HashSet<String> set = loadFavourites();
        if (!set.add(id)) set.remove(id);
        activity.preferences().edit().putStringSet("favourite_bundles", set).apply();
    }
}
