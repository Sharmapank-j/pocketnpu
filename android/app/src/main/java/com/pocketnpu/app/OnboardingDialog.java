package com.pocketnpu.app;

import android.app.AlertDialog;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import com.pocketnpu.app.ui.DesignTokens;
import com.pocketnpu.app.ui.UiKit;
import com.pocketnpu.engine.HardwareDiagnostics;
import com.pocketnpu.engine.OperatingProfile;

/** First-launch hardware-aware setup wizard requiring zero account or cloud login. */
final class OnboardingDialog {
    private OnboardingDialog() {}

    static void show(MainActivity activity, DesignTokens t) {
        LinearLayout root = new LinearLayout(activity);
        root.setOrientation(LinearLayout.VERTICAL);
        int p = DesignTokens.dp(activity, 18);
        root.setPadding(p, p, p, p);
        root.setBackgroundColor(t.bgSecondary);

        TextView brand = UiKit.label(activity, "PocketNPU · Personal AI Runtime", 18, t.textPrimary, true);
        TextView tagline = UiKit.label(activity, "Your models. Your hardware. Your intelligence.", 13, t.accentSecondary, false);
        tagline.setPadding(0, DesignTokens.dp(activity, 2), 0, DesignTokens.dp(activity, 12));
        root.addView(brand);
        root.addView(tagline);

        TextView privacy = UiKit.banner(activity, t,
            "On-device inference: no account required, no telemetry sent, prompts stay local unless you explicitly connect an external MCP server.",
            t.accentPrimary);
        root.addView(privacy);

        LinearLayout hwCard = UiKit.card(activity, t);
        TextView hwTitle = UiKit.label(activity, "Hardware Detection", 14, t.textPrimary, true);
        TextView hwBody = UiKit.label(activity, "Probing ARM64 clusters, RAM, thermals & accelerators…", 13, t.textSecondary, false);
        hwBody.setPadding(0, DesignTokens.dp(activity, 6), 0, 0);
        hwCard.addView(hwTitle);
        hwCard.addView(hwBody);
        root.addView(hwCard);

        LinearLayout recCard = UiKit.card(activity, t);
        TextView recTitle = UiKit.label(activity, "Recommended Profile", 14, t.textPrimary, true);
        TextView recBody = UiKit.label(activity, "Balanced adaptive mode", 13, t.textSecondary, false);
        recBody.setPadding(0, DesignTokens.dp(activity, 6), 0, 0);
        recCard.addView(recTitle);
        recCard.addView(recBody);
        root.addView(recCard);

        LinearLayout btnRow = new LinearLayout(activity);
        Button importBtn = UiKit.primaryButton(activity, t, "Open Model Manager");
        Button skipBtn = UiKit.secondaryButton(activity, t, "Start Exploring");
        LinearLayout.LayoutParams lp1 = new LinearLayout.LayoutParams(0, -2, 1f);
        lp1.setMarginEnd(DesignTokens.dp(activity, 8));
        btnRow.addView(importBtn, lp1);
        btnRow.addView(skipBtn, new LinearLayout.LayoutParams(0, -2, 1f));
        root.addView(btnRow);

        ScrollView sv = new ScrollView(activity);
        sv.addView(root);
        AlertDialog dlg = new AlertDialog.Builder(activity).setView(sv).create();
        dlg.setCanceledOnTouchOutside(true);

        activity.engine().probeHardwareAsync((hw, err) -> activity.postIfActive(() -> {
            if (hw == null) {
                hwBody.setText("Probe unavailable: " + err);
                return;
            }
            HardwareDiagnostics.LiveSample live = HardwareDiagnostics.sampleLive(activity, hw.logicalCores, null);
            hwBody.setText(hw.deviceModel + " (" + hw.socModel + ")\n"
                + "CPU: " + hw.logicalCores + " cores · NEON=" + hw.hasNeon + " · DotProd=" + hw.hasDotProd + "\n"
                + "RAM: " + hw.totalRamMiB + " MiB total · " + live.ramAvailMiB + " MiB available · Budget ~" + hw.safeModelBudgetMiB + " MiB\n"
                + "GPU: " + hw.gpuStatusReason + "\n"
                + "NPU: " + hw.npuStatusReason);

            OperatingProfile rec = hw.totalRamMiB <= 6500 ? OperatingProfile.LOW_RAM : OperatingProfile.BALANCED;
            String prev = activity.preferences().getString("operating_profile", "");
            activity.preferences().edit().putString("operating_profile", rec.wireName).apply();
            recBody.setText(rec.title + " selected automatically for " + hw.totalRamMiB + " MiB device RAM.\n" + rec.summary);
            activity.onOnboardingProfileRecommended(prev);
        }));

        importBtn.setOnClickListener(v -> {
            activity.preferences().edit().putBoolean("onboarding_done", true).apply();
            dlg.dismiss();
            activity.navigateTo(MainActivity.Tab.MODELS);
        });
        skipBtn.setOnClickListener(v -> {
            activity.preferences().edit().putBoolean("onboarding_done", true).apply();
            dlg.dismiss();
        });
        dlg.show();
    }
}
