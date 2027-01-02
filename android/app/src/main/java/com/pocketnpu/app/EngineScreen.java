package com.pocketnpu.app;

import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Switch;
import android.widget.TextView;

import com.pocketnpu.app.ui.DesignTokens;
import com.pocketnpu.app.ui.MemBarView;
import com.pocketnpu.app.ui.SparklineView;
import com.pocketnpu.app.ui.UiKit;
import com.pocketnpu.engine.BundleInspectResult;
import com.pocketnpu.engine.EngineTurnResult;
import com.pocketnpu.engine.HardwareDiagnostics;
import com.pocketnpu.engine.MtpPolicy;
import com.pocketnpu.engine.OperatingProfile;
import com.pocketnpu.engine.StorageInspector;

import java.util.Locale;

/**
 * Real-time Engine, Hardware, Out-of-Core Data Flow, and Adaptive Profile dashboard.
 * All metrics come directly from native probes, /proc/meminfo, sysfs, and EngineTurnResult.
 */
final class EngineScreen {
    private final MainActivity activity;
    private DesignTokens t;
    private boolean monitoringActive = false;

    private TextView cpuVal, ramVal, ramSub, batVal, batSub, thermalVal, clockText, accelText;
    private SparklineView cpuSpark, tpsSpark;
    private MemBarView memBar;
    private TextView infDecode, infPrefill, infTtft, infCtx, infBackend, infCache, moeFlowText;
    private TextView layoutDetails;
    private java.lang.ref.WeakReference<EngineTurnResult> plottedTurn = new java.lang.ref.WeakReference<>(null);
    private TextView benchOutput;
    private android.widget.Spinner profSpinner, mtpSpinner, kvSpinner;
    private Switch thinkSw, remoteSw;
    private TextView profDesc;
    private boolean suppressControls = false;
    private final HardwareDiagnostics.CpuStatCursor cpuCursor = new HardwareDiagnostics.CpuStatCursor();

    private final Runnable pollTask = new Runnable() {
        @Override
        public void run() {
            if (!monitoringActive) return;
            refreshLiveSample();
            if (cpuVal != null) cpuVal.postDelayed(this, 1000L);
        }
    };

    EngineScreen(MainActivity activity, DesignTokens t) {
        this.activity = activity;
        this.t = t;
    }

    View buildView(DesignTokens tokens) {
        if (cpuVal != null) cpuVal.removeCallbacks(pollTask);
        plottedTurn.clear();
        this.t = tokens;
        ScrollView sv = new ScrollView(activity);
        sv.setBackgroundColor(t.bgPrimary);
        LinearLayout page = new LinearLayout(activity);
        page.setOrientation(LinearLayout.VERTICAL);
        int p = DesignTokens.dp(activity, 14);
        page.setPadding(p, p, p, DesignTokens.dp(activity, 24));
        sv.addView(page);

        TextView title = UiKit.pageTitle(activity, t, "Engine");
        page.addView(title);
        TextView sub = UiKit.label(activity, "Live device readings and last response", 12, t.textSecondary, false);
        sub.setPadding(0, DesignTokens.dp(activity, 2), 0, DesignTokens.dp(activity, 10));
        page.addView(sub);

        // Device Card
        LinearLayout hwCard = UiKit.card(activity, t);
        hwCard.addView(UiKit.label(activity, "Device", 15, t.textPrimary, true));
        LinearLayout row1 = twoColRow();
        LinearLayout cTile = UiKit.metricTile(activity, t, "CPU Load", "--%", "NEON/DotProd");
        cpuVal = (TextView) cTile.getChildAt(1);
        LinearLayout rTile = UiKit.metricTile(activity, t, "Available memory", "—", "App memory");
        ramVal = (TextView) rTile.getChildAt(1);
        ramSub = (TextView) rTile.getChildAt(2);
        addPair(row1, cTile, rTile);
        hwCard.addView(row1);

        LinearLayout row2 = twoColRow();
        LinearLayout bTile = UiKit.metricTile(activity, t, "Battery & Voltage", "--%", "Power");
        batVal = (TextView) bTile.getChildAt(1);
        batSub = (TextView) bTile.getChildAt(2);
        LinearLayout tTile = UiKit.metricTile(activity, t, "Battery temperature", "Unavailable", "Live reading");
        thermalVal = (TextView) tTile.getChildAt(1);
        addPair(row2, bTile, tTile);
        hwCard.addView(row2);

        memBar = new MemBarView(activity, t);
        LinearLayout.LayoutParams mbLp = new LinearLayout.LayoutParams(-1, DesignTokens.dp(activity, 10));
        mbLp.topMargin = DesignTokens.dp(activity, 10);
        hwCard.addView(memBar, mbLp);

        cpuSpark = new SparklineView(activity, t.accentSecondary, 100f);
        LinearLayout.LayoutParams spLp = new LinearLayout.LayoutParams(-1, DesignTokens.dp(activity, 46));
        spLp.topMargin = DesignTokens.dp(activity, 8);
        hwCard.addView(cpuSpark, spLp);

        clockText = UiKit.monoLabel(activity, "Clocks: reading sysfs…", 11, t.textSecondary);
        clockText.setPadding(0, DesignTokens.dp(activity, 6), 0, 0);
        hwCard.addView(clockText);
        accelText = UiKit.label(activity, "Accelerators: probing…", 12, t.textSecondary, false);
        accelText.setPadding(0, DesignTokens.dp(activity, 6), 0, 0);
        hwCard.addView(accelText);
        page.addView(hwCard);

        // Inference Telemetry Card
        LinearLayout infCard = UiKit.card(activity, t);
        infCard.addView(UiKit.label(activity, "Last inference", 15, t.textPrimary, true));
        LinearLayout r3 = twoColRow();
        LinearLayout dTile = UiKit.metricTile(activity, t, "Decode", "—", "Tokens per second");
        infDecode = (TextView) dTile.getChildAt(1);
        LinearLayout pTile = UiKit.metricTile(activity, t, "Prefill", "—", "Tokens per second");
        infPrefill = (TextView) pTile.getChildAt(1);
        addPair(r3, dTile, pTile);
        infCard.addView(r3);

        LinearLayout r4 = twoColRow();
        LinearLayout ttTile = UiKit.metricTile(activity, t, "First token", "—", "Includes setup");
        infTtft = (TextView) ttTile.getChildAt(1);
        LinearLayout cxTile = UiKit.metricTile(activity, t, "Expert cache", "—", "Hit rate / reads");
        infCache = (TextView) cxTile.getChildAt(1);
        addPair(r4, ttTile, cxTile);
        infCard.addView(r4);

        tpsSpark = new SparklineView(activity, t.accentPrimary, 40f);
        infCard.addView(tpsSpark, new LinearLayout.LayoutParams(-1, DesignTokens.dp(activity, 44)));

        infBackend = UiKit.monoLabel(activity, "Backend: Idle · Load a bundle in Models", 12, t.textSecondary);
        infBackend.setPadding(0, DesignTokens.dp(activity, 6), 0, 0);
        infCtx = UiKit.monoLabel(activity, "", 12, t.textSecondary);
        infCtx.setPadding(0, DesignTokens.dp(activity, 3), 0, 0);
        infCard.addView(infBackend);
        infCard.addView(infCtx);
        layoutDetails = UiKit.label(activity, "", 13, t.textSecondary, false);
        layoutDetails.setPadding(0, DesignTokens.dp(activity, 6), 0, 0);
        infCard.addView(layoutDetails);
        page.addView(infCard);

        // Expert streaming Card
        LinearLayout moeCard = UiKit.card(activity, t);
        moeCard.addView(UiKit.label(activity, "Expert streaming", 15, t.textPrimary, true));
        moeFlowText = UiKit.monoLabel(activity,
            "Storage -> Staging/ExpertCache -> Compute -> Evict & Recycle\nNo active out-of-core turn yet.",
            12, t.textSecondary);
        moeFlowText.setPadding(0, DesignTokens.dp(activity, 6), 0, 0);
        moeCard.addView(moeFlowText);
        page.addView(moeCard);

        // Adaptive Operating Profile Card
        LinearLayout profCard = UiKit.card(activity, t);
        profCard.addView(UiKit.label(activity, "Performance profile", 15, t.textPrimary, true));
        String curProf = activity.preferences().getString("operating_profile", "balanced");
        profSpinner = new android.widget.Spinner(activity);
        String[] profTitles = new String[OperatingProfile.values().length];
        int selIdx = 0;
        for (int i = 0; i < OperatingProfile.values().length; i++) {
            profTitles[i] = OperatingProfile.values()[i].title;
            if (OperatingProfile.values()[i].wireName.equals(curProf)) selIdx = i;
        }
        UiKit.styleSpinner(profSpinner, t, profTitles, selIdx);
        profCard.addView(profSpinner);

        profDesc = UiKit.label(activity, OperatingProfile.values()[selIdx].summary, 12, t.textSecondary, false);
        profDesc.setPadding(0, DesignTokens.dp(activity, 4), 0, DesignTokens.dp(activity, 8));
        profCard.addView(profDesc);
        profSpinner.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> p1, View v, int pos, long id) {
                OperatingProfile chosen = OperatingProfile.values()[pos];
                profDesc.setText(chosen.summary);
                if (suppressControls) return;
                String prev = activity.preferences().getString("operating_profile", "balanced");
                if (!prev.equals(chosen.wireName)) {
                    activity.preferences().edit().putString("operating_profile", chosen.wireName).apply();
                    activity.showFeedback("Profile set to " + chosen.title + ". Reloading model if open.", false);
                    activity.reloadSavedModel();
                }
            }
            public void onNothingSelected(android.widget.AdapterView<?> p1) {}
        });

        String curMtp = activity.preferences().getString("mtp_policy", "auto");
        mtpSpinner = new android.widget.Spinner(activity);
        String[] mtpTitles = new String[MtpPolicy.values().length];
        int mtpIdx = 0;
        for (int i = 0; i < MtpPolicy.values().length; i++) {
            mtpTitles[i] = MtpPolicy.values()[i].label;
            if (MtpPolicy.values()[i].wireName.equals(curMtp)) mtpIdx = i;
        }
        UiKit.styleSpinner(mtpSpinner, t, mtpTitles, mtpIdx);
        profCard.addView(mtpSpinner);
        mtpSpinner.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> p1, View v, int pos, long id) {
                if (suppressControls) return;
                MtpPolicy chosen = MtpPolicy.values()[pos];
                String prev = activity.preferences().getString("mtp_policy", "auto");
                if (!prev.equals(chosen.wireName)) {
                    activity.preferences().edit().putString("mtp_policy", chosen.wireName).apply();
                    activity.reloadSavedModel();
                }
            }
            public void onNothingSelected(android.widget.AdapterView<?> p1) {}
        });

        String[] kvLabels = {"KV Cache: Profile Auto", "KV Cache: F16 (Max Precision)", "KV Cache: Q8_0 (~50% KV RAM)"};
        String[] kvWires = {"", "F16", "Q8_0"};
        String curKv = activity.preferences().getString("kv_override", "");
        int kvIdx = "F16".equalsIgnoreCase(curKv) ? 1 : "Q8_0".equalsIgnoreCase(curKv) ? 2 : 0;
        kvSpinner = new android.widget.Spinner(activity);
        UiKit.styleSpinner(kvSpinner, t, kvLabels, kvIdx);
        profCard.addView(kvSpinner);
        kvSpinner.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> p1, View v, int pos, long id) {
                if (suppressControls) return;
                String chosen = kvWires[pos];
                String prev = activity.preferences().getString("kv_override", "");
                if (!prev.equalsIgnoreCase(chosen)) {
                    activity.preferences().edit().putString("kv_override", chosen).apply();
                    activity.showFeedback("KV cache set to " + (chosen.isEmpty() ? "Auto" : chosen) + ".", false);
                    activity.reloadSavedModel();
                }
            }
            public void onNothingSelected(android.widget.AdapterView<?> p1) {}
        });

        thinkSw = new Switch(activity);
        UiKit.styleSwitch(thinkSw, t);
        thinkSw.setText("Enable Qwen4 <think> reasoning tags");
        thinkSw.setTextColor(t.textPrimary);
        thinkSw.setChecked(activity.preferences().getBoolean("enable_thinking", true));
        thinkSw.setMinHeight(DesignTokens.dp(activity, 48));
        thinkSw.setOnCheckedChangeListener((b, ch) -> {
            if (!suppressControls) activity.preferences().edit().putBoolean("enable_thinking", ch).apply();
        });
        profCard.addView(thinkSw);

        remoteSw = new Switch(activity);
        UiKit.styleSwitch(remoteSw, t);
        remoteSw.setText("Allow HTTP/HTTPS range streaming");
        remoteSw.setTextColor(t.textPrimary);
        remoteSw.setChecked(activity.preferences().getBoolean("allow_remote_streaming", false));
        remoteSw.setMinHeight(DesignTokens.dp(activity, 48));
        remoteSw.setOnCheckedChangeListener((b, ch) -> {
            if (!suppressControls) {
                activity.preferences().edit().putBoolean("allow_remote_streaming", ch).apply();
                activity.reloadSavedModel();
            }
        });
        profCard.addView(remoteSw);

        LinearLayout actRow = new LinearLayout(activity);
        actRow.setGravity(Gravity.CENTER_VERTICAL);
        int padH = DesignTokens.dp(activity, 8);
        int padV = DesignTokens.dp(activity, 10);
        Button trimBtn = UiKit.secondaryButton(activity, t, "Trim");
        trimBtn.setSingleLine(true);
        trimBtn.setMinWidth(0);
        trimBtn.setMinimumWidth(0);
        trimBtn.setPadding(padH, padV, padH, padV);
        trimBtn.setOnClickListener(v -> {
            activity.engine().requestLowMemoryTrim();
            activity.showFeedback("Queued cache slab trim.", false);
        });
        LinearLayout.LayoutParams al1 = new LinearLayout.LayoutParams(0, -2, 1f);
        al1.setMarginEnd(DesignTokens.dp(activity, 6));
        actRow.addView(trimBtn, al1);

        Button benchBtn = UiKit.primaryButton(activity, t, "CPU Bench");
        benchBtn.setSingleLine(true);
        benchBtn.setMinWidth(0);
        benchBtn.setMinimumWidth(0);
        benchBtn.setPadding(padH, padV, padH, padV);
        LinearLayout.LayoutParams al2 = new LinearLayout.LayoutParams(0, -2, 1.2f);
        al2.setMarginEnd(DesignTokens.dp(activity, 6));
        actRow.addView(benchBtn, al2);

        Button vkBtn = UiKit.secondaryButton(activity, t, "Vulkan");
        vkBtn.setSingleLine(true);
        vkBtn.setMinWidth(0);
        vkBtn.setMinimumWidth(0);
        vkBtn.setPadding(padH, padV, padH, padV);
        actRow.addView(vkBtn, new LinearLayout.LayoutParams(0, -2, 1f));
        profCard.addView(actRow);

        benchOutput = UiKit.monoLabel(activity, "", 11, t.textSecondary);
        benchOutput.setPadding(0, DesignTokens.dp(activity, 8), 0, 0);
        benchOutput.setVisibility(View.GONE);
        profCard.addView(benchOutput);
        benchBtn.setOnClickListener(v -> {
            benchBtn.setEnabled(false);
            vkBtn.setEnabled(false);
            benchOutput.setVisibility(View.VISIBLE);
            benchOutput.setText("Benchmarking ARM64 NEON/DotProd kernels (Q4_0/Q4_K/Q5_K/Q6_K/Q8_0)…");
            activity.engine().runQuantBenchAsync((out, err) -> activity.postIfActive(() -> {
                benchBtn.setEnabled(true);
                vkBtn.setEnabled(true);
                benchOutput.setText(out != null ? out : "Benchmark error: " + err);
            }));
        });
        vkBtn.setOnClickListener(v -> {
            benchBtn.setEnabled(false);
            vkBtn.setEnabled(false);
            benchOutput.setVisibility(View.VISIBLE);
            benchOutput.setText("Benchmarking Vulkan compute shader parity & CPU crossover…");
            activity.engine().runVulkanBenchAsync((out, err) -> activity.postIfActive(() -> {
                benchBtn.setEnabled(true);
                vkBtn.setEnabled(true);
                benchOutput.setText(out != null ? out : "Vulkan bench error: " + err);
            }));
        });
        page.addView(profCard);

        activity.engine().probeHardwareAsync((hw, err) -> activity.postIfActive(() -> renderStaticHardware(hw)));
        refreshInferenceStats();
        if (monitoringActive) setVisibleMonitoring(true);
        return sv;
    }

    void syncFromPreferences() {
        if (profSpinner == null) return;
        suppressControls = true;
        try {
            String curProf = activity.preferences().getString("operating_profile", "balanced");
            for (int i = 0; i < OperatingProfile.values().length; i++) {
                if (OperatingProfile.values()[i].wireName.equals(curProf)) {
                    profSpinner.setSelection(i);
                    profDesc.setText(OperatingProfile.values()[i].summary);
                    break;
                }
            }
            String curMtp = activity.preferences().getString("mtp_policy", "auto");
            for (int i = 0; i < MtpPolicy.values().length; i++) {
                if (MtpPolicy.values()[i].wireName.equals(curMtp)) {
                    mtpSpinner.setSelection(i);
                    break;
                }
            }
            String curKv = activity.preferences().getString("kv_override", "");
            int kvIdx = "F16".equalsIgnoreCase(curKv) ? 1 : "Q8_0".equalsIgnoreCase(curKv) ? 2 : 0;
            if (kvSpinner != null) kvSpinner.setSelection(kvIdx);
            if (thinkSw != null) thinkSw.setChecked(activity.preferences().getBoolean("enable_thinking", true));
            if (remoteSw != null) remoteSw.setChecked(activity.preferences().getBoolean("allow_remote_streaming", false));
        } finally {
            suppressControls = false;
        }
    }

    void setVisibleMonitoring(boolean visible) {
        this.monitoringActive = visible;
        if (cpuVal != null) {
            cpuVal.removeCallbacks(pollTask);
            if (visible) {
                refreshInferenceStats();
                cpuVal.post(pollTask);
            }
        }
    }

    private void renderStaticHardware(HardwareDiagnostics hw) {
        if (hw == null || accelText == null) return;
        accelText.setText(String.format(Locale.US,
            "%s (%s) · %d cores · NEON=%b · DotProd=%b · zRAM=%d MiB\nGPU: %s\nNPU: %s",
            hw.deviceModel, hw.socModel, hw.logicalCores, hw.hasNeon, hw.hasDotProd, hw.zramTotalMiB,
            hw.gpuStatusReason, hw.npuStatusReason));
    }

    private void refreshLiveSample() {
        HardwareDiagnostics hw = activity.engine().lastHardware();
        int nCores = hw != null ? hw.logicalCores : Runtime.getRuntime().availableProcessors();
        HardwareDiagnostics.LiveSample s = HardwareDiagnostics.sampleLive(activity, nCores, cpuCursor);
        if (cpuVal != null) {
            cpuVal.setText(s.cpuUtilPercent >= 0 ? String.format(Locale.US, "%.0f%%", s.cpuUtilPercent) : "Restricted");
            if (s.cpuUtilPercent >= 0) cpuSpark.push((float) s.cpuUtilPercent);
        }
        if (ramVal != null && s.ramTotalMiB > 0) {
            long used = Math.max(0L, s.ramTotalMiB - s.ramAvailMiB);
            long otherUsed = Math.max(0L, used - s.processPssMiB);
            ramVal.setText(s.ramAvailMiB + " MiB");
            ramSub.setText(s.processPssMiB > 0 ? "App · " + s.processPssMiB + " MiB PSS" : "App PSS unavailable");
            // A configured cache limit is not measured memory usage.
            memBar.setFractions(
                otherUsed / (float) s.ramTotalMiB,
                s.processPssMiB / (float) s.ramTotalMiB,
                0f
            );
        }
        if (batVal != null) {
            batVal.setText((s.batteryPercent >= 0 ? s.batteryPercent + "%" : "--") + " · " + s.batteryMv + "mV");
            if (batSub != null) batSub.setText(s.charging ? "USB/AC Charging" : "On Battery");
        }
        if (thermalVal != null) {
            thermalVal.setText(Double.isNaN(s.batteryTempC) ? "Unavailable"
                : String.format(Locale.US, "%.1f°C", s.batteryTempC));
        }
        if (clockText != null) {
            boolean anyClk = false;
            StringBuilder sb = new StringBuilder("Clocks MHz: ");
            for (int i = 0; i < s.coreFreqMhz.length; i++) {
                if (s.coreFreqMhz[i] > 0) anyClk = true;
                if (i > 0) sb.append(" ");
                sb.append("c").append(i).append(":").append(s.coreFreqMhz[i]);
            }
            clockText.setText(anyClk ? sb.toString() : "Clocks: Restricted by kernel sysfs");
        }
        refreshInferenceStats();
    }

    void refreshInferenceStats() {
        if (infDecode == null) return;
        EngineTurnResult res = activity.engine().lastTurnResult();
        BundleInspectResult ins = activity.engine().activeInspect();
        if (ins != null && !ins.hasError()) {
            String primaryTier = "";
            boolean anyUnfit = false;
            for (BundleInspectResult.ComponentInfo ci : ins.components) {
                if ("main_primary".equalsIgnoreCase(ci.role) && primaryTier.isEmpty()) {
                    primaryTier = ci.storageKind;
                }
                if (!ci.suitableForLiveWeights && !ci.lazyOptional) anyUnfit = true;
            }
            if (primaryTier.isEmpty() && !ins.components.isEmpty()) {
                primaryTier = ins.components.get(0).storageKind;
            }
            String tierBadge = primaryTier.isEmpty() ? ""
                : (" · Storage: " + primaryTier + (anyUnfit ? " (not for live streaming)" : ""));
            infBackend.setText("Model: " + ins.modelName + " (" + ins.primaryArch + ") · Mode: " + ins.memoryMode
                + tierBadge
                + " · CPU: " + ins.prefillThreads + "P/" + ins.decodeThreads + "D/" + ins.ioThreads + " IO"
                + (ins.allowGpu ? " · GPU offload allowed" : " · GPU off"));
        } else {
            infBackend.setText("Backend: Idle · Load a bundle in Models");
        }
        if (ins == null || ins.hasError() || res == null || res.hasError()) {
            layoutDetails.setText("");
            infCtx.setText("");
            infDecode.setText("—");
            infPrefill.setText("—");
            infTtft.setText("—");
            infCache.setText("—");
            moeFlowText.setText("Storage -> Staging/ExpertCache -> Compute -> Evict & Recycle\nNo active out-of-core turn yet.");
            return;
        }
        String heat = "Engine thermal state · " + res.thermalRegime + " · " + res.thermalThrottleEvents + " pacing events";
        String layout = res.stripeBytes > 0
            ? String.format(Locale.US, "ARM64 decode layout · %.1f MiB · %.0f ms setup\n",
                res.stripeBytes / 1048576.0, res.stripeSetupMs) : "";
        layoutDetails.setText(layout + heat);
        infDecode.setText(String.format(Locale.US, "%.1f t/s", res.decodeTps));
        infPrefill.setText(String.format(Locale.US, "%.1f t/s", res.prefillTps));
        infTtft.setText(String.format(Locale.US, "%.0f ms", res.ttftMs));
        infCache.setText(res.expertRequests > 0
            ? String.format(Locale.US, "%.0f%% / %.1f MiB", res.expertHitPercent(), res.storageBytesRead / (1024.0 * 1024.0))
            : "No requests");
        // Polling the live hardware panel must not duplicate a completed turn.
        if (res.decodeTps > 0 && plottedTurn.get() != res) {
            tpsSpark.push((float) res.decodeTps);
            plottedTurn = new java.lang.ref.WeakReference<>(res);
        }
        infCtx.setText(String.format(Locale.US, "Context: %d / %d tok (reused=%d) | Vision tok=%d | MTP=%d/%d %s",
            res.promptTokens + res.generatedTokens, res.contextCapacity, res.reusedPromptTokens,
            res.multimodalTokensUsed, res.mtpAccepted, res.mtpDrafted,
            res.mtpDisabledReason.isEmpty() ? "" : "(" + res.mtpDisabledReason + ")"));
        moeFlowText.setText(String.format(Locale.US,
            "Storage (%d ops, %s) -> ExpertCache (%s / %s, %d hits, %d misses, %d evictions) -> Compute -> Prefetch %d/%d",
            res.storageReadOps, StorageInspector.formatBytes(res.storageBytesRead),
            StorageInspector.formatBytes(res.cacheResidentBytes), StorageInspector.formatBytes(res.cacheCapacityBytes),
            res.expertHits, res.expertMisses, res.expertEvictions, res.prefetchHits, res.prefetchIssued));
    }

    private LinearLayout twoColRow() {
        LinearLayout row = new LinearLayout(activity);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
        lp.topMargin = DesignTokens.dp(activity, 8);
        row.setLayoutParams(lp);
        return row;
    }

    private void addPair(LinearLayout row, View a, View b) {
        LinearLayout.LayoutParams l1 = new LinearLayout.LayoutParams(0, -2, 1f);
        l1.setMarginEnd(DesignTokens.dp(activity, 8));
        row.addView(a, l1);
        row.addView(b, new LinearLayout.LayoutParams(0, -2, 1f));
    }
}
