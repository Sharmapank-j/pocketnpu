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

    private TextView cpuVal, ramVal, batVal, batSub, thermalVal, clockText, accelText;
    private SparklineView cpuSpark, tpsSpark;
    private MemBarView memBar;
    private TextView infDecode, infPrefill, infTtft, infCtx, infBackend, infCache, moeFlowText;
    private TextView benchOutput;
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
        this.t = tokens;
        ScrollView sv = new ScrollView(activity);
        sv.setBackgroundColor(t.bgPrimary);
        LinearLayout page = new LinearLayout(activity);
        page.setOrientation(LinearLayout.VERTICAL);
        int p = DesignTokens.dp(activity, 14);
        page.setPadding(p, p, p, DesignTokens.dp(activity, 24));
        sv.addView(page);

        TextView title = UiKit.label(activity, "Engine & Hardware Monitor", 18, t.textPrimary, true);
        page.addView(title);
        TextView sub = UiKit.label(activity, "Live ARM64 telemetry · zero synthetic metrics", 12, t.textSecondary, false);
        sub.setPadding(0, DesignTokens.dp(activity, 2), 0, DesignTokens.dp(activity, 10));
        page.addView(sub);

        // Hardware Overview Card
        LinearLayout hwCard = UiKit.card(activity, t);
        hwCard.addView(UiKit.label(activity, "Hardware Overview", 15, t.textPrimary, true));
        LinearLayout row1 = twoColRow();
        LinearLayout cTile = UiKit.metricTile(activity, t, "CPU Load", "--%", "NEON/DotProd");
        cpuVal = (TextView) cTile.getChildAt(1);
        LinearLayout rTile = UiKit.metricTile(activity, t, "RAM / Process PSS", "-- MiB", "LPDDR + zRAM");
        ramVal = (TextView) rTile.getChildAt(1);
        addPair(row1, cTile, rTile);
        hwCard.addView(row1);

        LinearLayout row2 = twoColRow();
        LinearLayout bTile = UiKit.metricTile(activity, t, "Battery & Voltage", "--%", "Power");
        batVal = (TextView) bTile.getChildAt(1);
        batSub = (TextView) bTile.getChildAt(2);
        LinearLayout tTile = UiKit.metricTile(activity, t, "Thermals", "-- °C", "Regime");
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
        infCard.addView(UiKit.label(activity, "Live Inference Telemetry", 15, t.textPrimary, true));
        LinearLayout r3 = twoColRow();
        LinearLayout dTile = UiKit.metricTile(activity, t, "Decode Speed", "0.0 t/s", "Recent turn");
        infDecode = (TextView) dTile.getChildAt(1);
        LinearLayout pTile = UiKit.metricTile(activity, t, "Prefill Speed", "0.0 t/s", "TTFT");
        infPrefill = (TextView) pTile.getChildAt(1);
        addPair(r3, dTile, pTile);
        infCard.addView(r3);

        LinearLayout r4 = twoColRow();
        LinearLayout ttTile = UiKit.metricTile(activity, t, "TTFT / Ctx", "-- ms", "KV Cache");
        infTtft = (TextView) ttTile.getChildAt(1);
        LinearLayout cxTile = UiKit.metricTile(activity, t, "Cache Hit / Flash IO", "--%", "-- MiB");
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
        page.addView(infCard);

        // MoE & Out-of-Core Data Flow Card
        LinearLayout moeCard = UiKit.card(activity, t);
        moeCard.addView(UiKit.label(activity, "MoE & Out-of-Core Data Flow", 15, t.textPrimary, true));
        moeFlowText = UiKit.monoLabel(activity,
            "Storage -> Staging/ExpertCache -> Compute -> Evict & Recycle\nNo active out-of-core turn yet.",
            12, t.textSecondary);
        moeFlowText.setPadding(0, DesignTokens.dp(activity, 6), 0, 0);
        moeCard.addView(moeFlowText);
        page.addView(moeCard);

        // Adaptive Operating Profile Card
        LinearLayout profCard = UiKit.card(activity, t);
        profCard.addView(UiKit.label(activity, "Adaptive Operating Profiles", 15, t.textPrimary, true));
        String curProf = activity.preferences().getString("operating_profile", "balanced");
        android.widget.Spinner profSpinner = new android.widget.Spinner(activity);
        String[] profTitles = new String[OperatingProfile.values().length];
        int selIdx = 0;
        for (int i = 0; i < OperatingProfile.values().length; i++) {
            profTitles[i] = OperatingProfile.values()[i].title;
            if (OperatingProfile.values()[i].wireName.equals(curProf)) selIdx = i;
        }
        android.widget.ArrayAdapter<String> pa = new android.widget.ArrayAdapter<>(
            activity, android.R.layout.simple_spinner_item, profTitles);
        pa.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        profSpinner.setAdapter(pa);
        profSpinner.setSelection(selIdx);
        profSpinner.setMinimumHeight(DesignTokens.dp(activity, 48));
        profCard.addView(profSpinner);

        TextView profDesc = UiKit.label(activity, OperatingProfile.values()[selIdx].summary, 12, t.textSecondary, false);
        profDesc.setPadding(0, DesignTokens.dp(activity, 4), 0, DesignTokens.dp(activity, 8));
        profCard.addView(profDesc);
        profSpinner.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> p1, View v, int pos, long id) {
                OperatingProfile chosen = OperatingProfile.values()[pos];
                profDesc.setText(chosen.summary);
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
        android.widget.Spinner mtpSpinner = new android.widget.Spinner(activity);
        String[] mtpTitles = new String[MtpPolicy.values().length];
        int mtpIdx = 0;
        for (int i = 0; i < MtpPolicy.values().length; i++) {
            mtpTitles[i] = MtpPolicy.values()[i].label;
            if (MtpPolicy.values()[i].wireName.equals(curMtp)) mtpIdx = i;
        }
        android.widget.ArrayAdapter<String> ma = new android.widget.ArrayAdapter<>(
            activity, android.R.layout.simple_spinner_item, mtpTitles);
        ma.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        mtpSpinner.setAdapter(ma);
        mtpSpinner.setSelection(mtpIdx);
        mtpSpinner.setMinimumHeight(DesignTokens.dp(activity, 48));
        profCard.addView(mtpSpinner);
        mtpSpinner.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> p1, View v, int pos, long id) {
                MtpPolicy chosen = MtpPolicy.values()[pos];
                String prev = activity.preferences().getString("mtp_policy", "auto");
                if (!prev.equals(chosen.wireName)) {
                    activity.preferences().edit().putString("mtp_policy", chosen.wireName).apply();
                    activity.reloadSavedModel();
                }
            }
            public void onNothingSelected(android.widget.AdapterView<?> p1) {}
        });

        Switch thinkSw = new Switch(activity);
        thinkSw.setText("Enable Qwen4 <think> reasoning tags");
        thinkSw.setTextColor(t.textPrimary);
        thinkSw.setChecked(activity.preferences().getBoolean("enable_thinking", true));
        thinkSw.setMinHeight(DesignTokens.dp(activity, 48));
        thinkSw.setOnCheckedChangeListener((b, ch) -> activity.preferences().edit().putBoolean("enable_thinking", ch).apply());
        profCard.addView(thinkSw);

        LinearLayout actRow = new LinearLayout(activity);
        Button trimBtn = UiKit.secondaryButton(activity, t, "Trim Memory Now");
        trimBtn.setOnClickListener(v -> {
            activity.engine().requestLowMemoryTrim();
            activity.showFeedback("Queued cache slab trim.", false);
        });
        LinearLayout.LayoutParams al1 = new LinearLayout.LayoutParams(0, -2, 1f);
        al1.setMarginEnd(DesignTokens.dp(activity, 8));
        actRow.addView(trimBtn, al1);

        Button benchBtn = UiKit.primaryButton(activity, t, "Run CPU Quant Bench");
        actRow.addView(benchBtn, new LinearLayout.LayoutParams(0, -2, 1f));
        profCard.addView(actRow);

        benchOutput = UiKit.monoLabel(activity, "", 11, t.textSecondary);
        benchOutput.setPadding(0, DesignTokens.dp(activity, 8), 0, 0);
        benchOutput.setVisibility(View.GONE);
        profCard.addView(benchOutput);
        benchBtn.setOnClickListener(v -> {
            benchBtn.setEnabled(false);
            benchOutput.setVisibility(View.VISIBLE);
            benchOutput.setText("Benchmarking ARM64 NEON/DotProd kernels (Q4_0/Q4_K/Q5_K/Q6_K/Q8_0)…");
            activity.engine().runQuantBenchAsync((out, err) -> activity.postIfActive(() -> {
                benchBtn.setEnabled(true);
                benchOutput.setText(out != null ? out : "Benchmark error: " + err);
            }));
        });
        page.addView(profCard);

        activity.engine().probeHardwareAsync((hw, err) -> activity.postIfActive(() -> renderStaticHardware(hw)));
        refreshInferenceStats();
        return sv;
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
            ramVal.setText(s.ramAvailMiB + " free / " + s.processPssMiB + " MB PSS");
            BundleInspectResult ins = activity.engine().activeInspect();
            long cacheB = ins != null ? ins.expertCacheBudgetBytes / (1024L * 1024L) : 0L;
            memBar.setFractions(
                used / (float) s.ramTotalMiB,
                s.processPssMiB / (float) s.ramTotalMiB,
                cacheB / (float) s.ramTotalMiB
            );
        }
        if (batVal != null) {
            batVal.setText((s.batteryPercent >= 0 ? s.batteryPercent + "%" : "--") + " · " + s.batteryMv + "mV");
            if (batSub != null) batSub.setText(s.charging ? "USB/AC Charging" : "On Battery");
        }
        if (thermalVal != null) {
            EngineTurnResult tr = activity.engine().lastTurnResult();
            String reg = tr != null ? tr.thermalRegime : "normal";
            thermalVal.setText((!Double.isNaN(s.batteryTempC) ? String.format(Locale.US, "%.1f°C", s.batteryTempC) : "--")
                + " · " + reg);
        }
        if (clockText != null) {
            StringBuilder sb = new StringBuilder("Clocks MHz: ");
            for (int i = 0; i < s.coreFreqMhz.length; i++) {
                if (i > 0) sb.append(" ");
                sb.append("c").append(i).append(":").append(s.coreFreqMhz[i]);
            }
            clockText.setText(sb.toString());
        }
        refreshInferenceStats();
    }

    void refreshInferenceStats() {
        if (infDecode == null) return;
        EngineTurnResult res = activity.engine().lastTurnResult();
        BundleInspectResult ins = activity.engine().activeInspect();
        if (ins != null && !ins.hasError()) {
            infBackend.setText("Model: " + ins.modelName + " (" + ins.primaryArch + ") · Mode: " + ins.memoryMode
                + " · CPU: " + ins.prefillThreads + "P/" + ins.decodeThreads + "D/" + ins.ioThreads + " IO"
                + (ins.allowGpu ? " + Vulkan" : " (GPU off)"));
        }
        if (res == null || res.hasError()) return;
        infDecode.setText(String.format(Locale.US, "%.1f t/s", res.decodeTps));
        infPrefill.setText(String.format(Locale.US, "%.1f t/s", res.prefillTps));
        infTtft.setText(String.format(Locale.US, "%.0f ms", res.ttftMs));
        infCache.setText(res.expertRequests > 0
            ? String.format(Locale.US, "%.0f%% / %.1f MiB", res.expertHitPercent(), res.storageBytesRead / (1024.0 * 1024.0))
            : "Dense in RAM");
        if (res.decodeTps > 0) tpsSpark.push((float) res.decodeTps);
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
