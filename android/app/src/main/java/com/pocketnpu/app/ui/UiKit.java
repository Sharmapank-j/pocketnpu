package com.pocketnpu.app.ui;

import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.res.ColorStateList;
import android.graphics.Typeface;
import android.graphics.drawable.Drawable;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.text.TextUtils;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.ImageButton;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

/** Reusable pure-Android component builders using {@link DesignTokens}. */
public final class UiKit {
    private UiKit() {}

    public static GradientDrawable shape(Context ctx, int fill, int radiusDp, int strokeColor, int strokeDp) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(fill);
        d.setCornerRadius(DesignTokens.dp(ctx, radiusDp));
        if (strokeDp > 0) d.setStroke(DesignTokens.dp(ctx, strokeDp), strokeColor);
        return d;
    }

    public static RippleDrawable touchSurface(Context ctx, DesignTokens t, int fill, int radiusDp, int strokeColor) {
        int ripple = (t.accentPrimary & 0x00FFFFFF) | 0x33000000;
        return new RippleDrawable(ColorStateList.valueOf(ripple), shape(ctx, fill, radiusDp, strokeColor, 1), null);
    }

    public static TextView label(Context ctx, String text, int sp, int color, boolean medium) {
        TextView tv = new TextView(ctx);
        tv.setText(text);
        tv.setTextSize(sp);
        tv.setTextColor(color);
        if (medium) tv.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        return tv;
    }

    public static TextView monoLabel(Context ctx, String text, int sp, int color) {
        TextView tv = new TextView(ctx);
        tv.setText(text);
        tv.setTextSize(sp);
        tv.setTextColor(color);
        tv.setTypeface(Typeface.MONOSPACE);
        return tv;
    }

    public static TextView pageTitle(Context ctx, DesignTokens t, String title) {
        TextView view = label(ctx, title, 24, t.textPrimary, true);
        view.setLetterSpacing(-0.025f);
        view.setAccessibilityHeading(true);
        return view;
    }

    public static void styleSwitch(android.widget.Switch control, DesignTokens t) {
        control.setTextSize(14);
        control.setSwitchPadding(DesignTokens.dp(control.getContext(), 12));
        int[][] states = {{android.R.attr.state_checked}, {}};
        control.setTrackTintList(new ColorStateList(states, new int[]{t.accentPrimary, t.border}));
        control.setThumbTintList(new ColorStateList(states, new int[]{t.onAccent, t.textSecondary}));
    }

    public static TextView sectionHeader(Context ctx, DesignTokens t, String title) {
        TextView tv = label(ctx, title, 13, t.accentSecondary, true);
        tv.setPadding(DesignTokens.dp(ctx, 2), DesignTokens.dp(ctx, 14), 0, DesignTokens.dp(ctx, 6));
        tv.setAccessibilityHeading(true);
        return tv;
    }

    public static LinearLayout card(Context ctx, DesignTokens t) {
        LinearLayout box = new LinearLayout(ctx);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(DesignTokens.dp(ctx, 14), DesignTokens.dp(ctx, 14), DesignTokens.dp(ctx, 14), DesignTokens.dp(ctx, 14));
        box.setBackground(shape(ctx, t.surface, 16, t.border, 1));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
        lp.bottomMargin = DesignTokens.dp(ctx, 10);
        box.setLayoutParams(lp);
        return box;
    }

    public static TextView badge(Context ctx, String text, int textColor, int bgColor, int strokeColor) {
        TextView b = new TextView(ctx);
        b.setText(text);
        b.setTextSize(11);
        b.setTextColor(textColor);
        b.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        b.setPadding(DesignTokens.dp(ctx, 8), DesignTokens.dp(ctx, 3), DesignTokens.dp(ctx, 8), DesignTokens.dp(ctx, 3));
        b.setBackground(shape(ctx, bgColor, 99, strokeColor, 1));
        b.setSingleLine(true);
        return b;
    }

    public static Button primaryButton(Context ctx, DesignTokens t, String text) {
        Button b = new Button(ctx);
        b.setAllCaps(false);
        b.setText(text);
        b.setTextSize(13);
        b.setTextColor(t.onAccent);
        b.setMinHeight(DesignTokens.dp(ctx, 48));
        b.setMinWidth(DesignTokens.dp(ctx, 64));
        b.setPadding(DesignTokens.dp(ctx, 14), 0, DesignTokens.dp(ctx, 14), 0);
        b.setBackground(touchSurface(ctx, t, t.accentPrimary, 12, t.accentPrimary));
        return b;
    }

    public static Button secondaryButton(Context ctx, DesignTokens t, String text) {
        Button b = new Button(ctx);
        b.setAllCaps(false);
        b.setText(text);
        b.setTextSize(13);
        b.setTextColor(t.textPrimary);
        b.setMinHeight(DesignTokens.dp(ctx, 48));
        b.setMinWidth(DesignTokens.dp(ctx, 64));
        b.setPadding(DesignTokens.dp(ctx, 14), 0, DesignTokens.dp(ctx, 14), 0);
        b.setBackground(touchSurface(ctx, t, t.surfaceAlt, 12, t.border));
        return b;
    }

    public static Button dangerButton(Context ctx, DesignTokens t, String text) {
        Button b = secondaryButton(ctx, t, text);
        b.setTextColor(t.error);
        b.setBackground(touchSurface(ctx, t, (t.error & 0x00FFFFFF) | 0x18000000, 12, t.error));
        return b;
    }

    public static LinearLayout metricTile(Context ctx, DesignTokens t, String title, String value, String sub) {
        LinearLayout cell = new LinearLayout(ctx);
        cell.setOrientation(LinearLayout.VERTICAL);
        cell.setPadding(DesignTokens.dp(ctx, 10), DesignTokens.dp(ctx, 10), DesignTokens.dp(ctx, 10), DesignTokens.dp(ctx, 10));
        cell.setBackground(shape(ctx, t.bgSecondary, 12, t.border, 1));
        TextView h = label(ctx, title, 11, t.textSecondary, false);
        h.setMaxLines(2);
        h.setEllipsize(TextUtils.TruncateAt.END);
        TextView v = monoLabel(ctx, value, 15, t.textPrimary);
        v.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        v.setMaxLines(2);
        v.setEllipsize(TextUtils.TruncateAt.END);
        v.setPadding(0, DesignTokens.dp(ctx, 2), 0, 0);
        cell.addView(h);
        cell.addView(v);
        if (sub != null && !sub.isEmpty()) {
            TextView s = label(ctx, sub, 11, t.textSecondary, false);
            s.setMaxLines(2);
            s.setEllipsize(TextUtils.TruncateAt.END);
            s.setPadding(0, DesignTokens.dp(ctx, 2), 0, 0);
            cell.addView(s);
        }
        return cell;
    }

    public static EditText searchInput(Context ctx, DesignTokens t, String hint) {
        EditText et = new EditText(ctx);
        et.setHint(hint);
        et.setTextColor(t.textPrimary);
        et.setHintTextColor(t.textSecondary);
        et.setTextSize(14);
        et.setSingleLine(true);
        et.setMinHeight(DesignTokens.dp(ctx, 48));
        et.setPadding(DesignTokens.dp(ctx, 14), 0, DesignTokens.dp(ctx, 14), 0);
        et.setBackground(shape(ctx, t.bgSecondary, 12, t.border, 1));
        return et;
    }

    public static ImageButton iconButton(Context ctx, DesignTokens t, String desc, int resId, boolean accent) {
        ImageButton btn = new ImageButton(ctx);
        btn.setImageResource(resId);
        btn.setScaleType(ImageView.ScaleType.FIT_CENTER);
        int p = DesignTokens.dp(ctx, 11);
        btn.setPadding(p, p, p, p);
        btn.setColorFilter(accent ? t.onAccent : t.textPrimary);
        btn.setBackground(touchSurface(ctx, t, accent ? t.accentPrimary : 0, 24, accent ? t.accentPrimary : 0));
        btn.setContentDescription(desc);
        btn.setTooltipText(desc);
        return btn;
    }

    public static Drawable tintedIcon(Context ctx, int resId, int sizeDp, int color) {
        Drawable d = ctx.getDrawable(resId).mutate();
        int px = DesignTokens.dp(ctx, sizeDp);
        d.setBounds(0, 0, px, px);
        d.setTint(color);
        return d;
    }

    public static View divider(Context ctx, DesignTokens t) {
        View v = new View(ctx);
        v.setBackgroundColor(t.border);
        v.setLayoutParams(new LinearLayout.LayoutParams(-1, Math.max(1, DesignTokens.dp(ctx, 1))));
        return v;
    }

    public static void copyToClipboard(Context ctx, String label, String text) {
        ClipboardManager cm = (ClipboardManager) ctx.getSystemService(Context.CLIPBOARD_SERVICE);
        if (cm != null) {
            cm.setPrimaryClip(ClipData.newPlainText(label, text));
            Toast.makeText(ctx, label + " copied.", Toast.LENGTH_SHORT).show();
        }
    }

    public static android.widget.ArrayAdapter<String> spinnerAdapter(Context ctx, DesignTokens t, String[] items) {
        return new android.widget.ArrayAdapter<String>(ctx, android.R.layout.simple_spinner_item, items) {
            @Override
            public View getView(int position, View convertView, android.view.ViewGroup parent) {
                View v = super.getView(position, convertView, parent);
                if (v instanceof TextView) {
                    TextView tv = (TextView) v;
                    tv.setTextColor(t.textPrimary);
                    tv.setTextSize(14);
                    tv.setSingleLine(true);
                    tv.setEllipsize(android.text.TextUtils.TruncateAt.END);
                    tv.setPadding(DesignTokens.dp(ctx, 10), DesignTokens.dp(ctx, 10), DesignTokens.dp(ctx, 28), DesignTokens.dp(ctx, 10));
                }
                return v;
            }

            @Override
            public View getDropDownView(int position, View convertView, android.view.ViewGroup parent) {
                View v = super.getDropDownView(position, convertView, parent);
                if (v instanceof TextView) {
                    TextView tv = (TextView) v;
                    tv.setTextColor(t.textPrimary);
                    tv.setBackgroundColor(t.bgSecondary);
                    tv.setTextSize(14);
                    tv.setMinimumHeight(DesignTokens.dp(ctx, 48));
                    tv.setGravity(Gravity.CENTER_VERTICAL);
                    tv.setPadding(DesignTokens.dp(ctx, 14), DesignTokens.dp(ctx, 10), DesignTokens.dp(ctx, 14), DesignTokens.dp(ctx, 10));
                }
                return v;
            }
        };
    }

    public static void styleSpinner(android.widget.Spinner s, DesignTokens t, String[] items, int selectedIdx) {
        s.setAdapter(spinnerAdapter(s.getContext(), t, items));
        if (selectedIdx >= 0 && selectedIdx < items.length) {
            s.setSelection(selectedIdx);
        }
        s.setMinimumHeight(DesignTokens.dp(s.getContext(), 48));
        s.setPopupBackgroundDrawable(new android.graphics.drawable.ColorDrawable(t.bgSecondary));
        if (s.getBackground() != null) {
            s.getBackground().mutate().setColorFilter(t.textSecondary, android.graphics.PorterDuff.Mode.SRC_ATOP);
        }
    }

    public static TextView banner(Context ctx, DesignTokens t, String msg, int toneColor) {
        TextView tv = label(ctx, msg, 12, t.textPrimary, false);
        tv.setPadding(DesignTokens.dp(ctx, 12), DesignTokens.dp(ctx, 10), DesignTokens.dp(ctx, 12), DesignTokens.dp(ctx, 10));
        tv.setBackground(shape(ctx, (toneColor & 0x00FFFFFF) | 0x1A000000, 12, toneColor, 1));
        tv.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
        lp.bottomMargin = DesignTokens.dp(ctx, 8);
        tv.setLayoutParams(lp);
        return tv;
    }
}
