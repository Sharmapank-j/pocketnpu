package com.pocketnpu.app.ui;

import android.animation.ValueAnimator;
import android.content.Context;
import android.content.res.Configuration;

/**
 * PocketNPU visual design tokens supporting AMOLED Black (default), Dark Slate, Light,
 * and System-Adaptive Material-inspired themes.
 */
public final class DesignTokens {
    public enum ThemeMode {
        AMOLED("amoled", "AMOLED Black (Default)"),
        DARK("dark", "Dark Slate"),
        LIGHT("light", "Clean Light"),
        SYSTEM("system", "System Adaptive");

        public final String wire;
        public final String label;

        ThemeMode(String wire, String label) {
            this.wire = wire;
            this.label = label;
        }

        public static ThemeMode fromWire(String raw) {
            if (raw != null) {
                for (ThemeMode m : values()) {
                    if (m.wire.equalsIgnoreCase(raw.trim())) return m;
                }
            }
            return AMOLED;
        }
    }

    public final ThemeMode mode;
    public final boolean isDark;
    public final int bgPrimary;
    public final int bgSecondary;
    public final int surface;
    public final int surfaceAlt;
    public final int border;
    public final int accentPrimary;
    public final int accentSecondary;
    public final int textPrimary;
    public final int textSecondary;
    public final int success;
    public final int warning;
    public final int error;
    public final int userBubbleBg;
    public final int onAccent;

    private DesignTokens(
        ThemeMode mode, boolean isDark,
        int bgPrimary, int bgSecondary, int surface, int surfaceAlt, int border,
        int accentPrimary, int accentSecondary, int textPrimary, int textSecondary,
        int success, int warning, int error, int userBubbleBg, int onAccent
    ) {
        this.mode = mode;
        this.isDark = isDark;
        this.bgPrimary = bgPrimary;
        this.bgSecondary = bgSecondary;
        this.surface = surface;
        this.surfaceAlt = surfaceAlt;
        this.border = border;
        this.accentPrimary = accentPrimary;
        this.accentSecondary = accentSecondary;
        this.textPrimary = textPrimary;
        this.textSecondary = textSecondary;
        this.success = success;
        this.warning = warning;
        this.error = error;
        this.userBubbleBg = userBubbleBg;
        this.onAccent = onAccent;
    }

    public static DesignTokens resolve(Context ctx, String wireMode) {
        ThemeMode m = ThemeMode.fromWire(wireMode);
        ThemeMode effective = m;
        if (m == ThemeMode.SYSTEM) {
            int mask = ctx.getResources().getConfiguration().uiMode & Configuration.UI_MODE_NIGHT_MASK;
            effective = (mask == Configuration.UI_MODE_NIGHT_YES) ? ThemeMode.DARK : ThemeMode.LIGHT;
        }
        switch (effective) {
            case AMOLED:
                return new DesignTokens(
                    m, true,
                    0xFF000000, 0xFF0B0D10, 0xFF141820, 0xFF1B2028, 0xFF273041,
                    0xFF5955DA, 0xFF6ADCEB, 0xFFF1F5F9, 0xFF94A3B8,
                    0xFF22C55E, 0xFFF59E0B, 0xFFEF4444, 0xFF1E2238, 0xFFFFFFFF
                );
            case DARK:
                return new DesignTokens(
                    m, true,
                    0xFF0B0D10, 0xFF12161C, 0xFF1B2028, 0xFF232A36, 0xFF2F394A,
                    0xFF5955DA, 0xFF6ADCEB, 0xFFF1F5F9, 0xFF94A3B8,
                    0xFF22C55E, 0xFFF59E0B, 0xFFEF4444, 0xFF20253D, 0xFFFFFFFF
                );
            case LIGHT:
            default:
                return new DesignTokens(
                    m, false,
                    0xFFF8FAFC, 0xFFF1F5F9, 0xFFFFFFFF, 0xFFE2E8F0, 0xFFCBD5E1,
                    0xFF4F46E5, 0xFF07667B, 0xFF0F172A, 0xFF475569,
                    0xFF137043, 0xFF995700, 0xFFBD2437, 0xFFE0E7FF, 0xFFFFFFFF
                );
        }
    }

    public static int dp(Context ctx, float v) {
        return Math.round(v * ctx.getResources().getDisplayMetrics().density);
    }

    public static boolean useNavigationRail(Context ctx) {
        Configuration cfg = ctx.getResources().getConfiguration();
        return cfg.screenWidthDp >= 720 || cfg.smallestScreenWidthDp >= 600;
    }

    public static boolean animationsEnabled() {
        return ValueAnimator.areAnimatorsEnabled();
    }
}
