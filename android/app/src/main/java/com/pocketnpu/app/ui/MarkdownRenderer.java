package com.pocketnpu.app.ui;

import android.content.Context;
import android.graphics.Typeface;
import android.text.SpannableStringBuilder;
import android.text.Spanned;
import android.text.style.BackgroundColorSpan;
import android.text.style.ForegroundColorSpan;
import android.text.style.RelativeSizeSpan;
import android.text.style.StyleSpan;
import android.text.style.TypefaceSpan;
import android.view.Gravity;
import android.view.View;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Lightweight zero-dependency Markdown, inline/block LaTeX notation, syntax-highlighted code block,
 * and collapsible reasoning (<think>) renderer optimized for low CPU/RAM churn during streaming.
 */
public final class MarkdownRenderer {
    private static final Pattern CODE_KEYWORDS = Pattern.compile(
        "\\b(fn|let|mut|pub|struct|enum|impl|if|else|for|while|return|import|from|def|class|const|async|await|try|catch|true|false|null|None|Some|Ok|Err)\\b"
    );

    private MarkdownRenderer() {}

    /** Fast plain-text streaming preview (avoids full block re-inflation while tokens stream). */
    public static CharSequence renderInlinePreview(String raw, DesignTokens t) {
        if (raw == null || raw.isEmpty()) return "";
        return formatRichProse(raw, t);
    }

    /** Full structured render into cards (reasoning toggle, prose, math blocks, copyable code cards). */
    public static void renderInto(Context ctx, LinearLayout container, String raw, DesignTokens t) {
        container.removeAllViews();
        if (raw == null || raw.isEmpty()) return;

        String body = raw;
        String thinking = "";
        int tStart = raw.indexOf("<think>");
        if (tStart >= 0) {
            int tEnd = raw.indexOf("</think>", tStart + 7);
            if (tEnd >= 0) {
                thinking = raw.substring(tStart + 7, tEnd).trim();
                body = (raw.substring(0, tStart) + "\n" + raw.substring(tEnd + 8)).trim();
            } else {
                thinking = raw.substring(tStart + 7).trim();
                body = raw.substring(0, tStart).trim();
            }
        }

        if (!thinking.isEmpty()) {
            container.addView(buildThinkingBlock(ctx, thinking, t));
        }

        String[] lines = body.split("\n", -1);
        StringBuilder prose = new StringBuilder();
        boolean inCode = false;
        String codeLang = "";
        StringBuilder codeBuf = new StringBuilder();

        for (String line : lines) {
            String trimmed = line.trim();
            if (trimmed.startsWith("```") || trimmed.startsWith("~~~")) {
                if (!inCode) {
                    flushProse(ctx, container, prose, t);
                    inCode = true;
                    codeLang = trimmed.substring(3).trim();
                    codeBuf.setLength(0);
                } else {
                    container.addView(buildCodeCard(ctx, codeLang, codeBuf.toString(), t));
                    inCode = false;
                    codeLang = "";
                }
            } else if (inCode) {
                if (codeBuf.length() > 0) codeBuf.append('\n');
                codeBuf.append(line);
            } else if (trimmed.startsWith("$$") && trimmed.endsWith("$$") && trimmed.length() > 4) {
                flushProse(ctx, container, prose, t);
                container.addView(buildMathBlock(ctx, trimmed.substring(2, trimmed.length() - 2).trim(), t));
            } else {
                if (prose.length() > 0) prose.append('\n');
                prose.append(line);
            }
        }
        if (inCode && codeBuf.length() > 0) {
            container.addView(buildCodeCard(ctx, codeLang, codeBuf.toString(), t));
        }
        flushProse(ctx, container, prose, t);
    }

    private static View buildThinkingBlock(Context ctx, String thinking, DesignTokens t) {
        LinearLayout wrap = new LinearLayout(ctx);
        wrap.setOrientation(LinearLayout.VERTICAL);
        wrap.setPadding(DesignTokens.dp(ctx, 10), DesignTokens.dp(ctx, 8), DesignTokens.dp(ctx, 10), DesignTokens.dp(ctx, 8));
        wrap.setBackground(UiKit.shape(ctx, t.bgSecondary, 12, t.border, 1));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
        lp.bottomMargin = DesignTokens.dp(ctx, 8);
        wrap.setLayoutParams(lp);

        TextView header = UiKit.label(ctx, "Reasoning (" + thinking.split("\\s+").length + " words)  ›", 12, t.accentSecondary, true);
        header.setMinHeight(DesignTokens.dp(ctx, 36));
        header.setGravity(Gravity.CENTER_VERTICAL);
        wrap.addView(header);

        TextView content = UiKit.label(ctx, thinking, 13, t.textSecondary, false);
        content.setVisibility(View.GONE);
        content.setPadding(0, DesignTokens.dp(ctx, 4), 0, 0);
        content.setTextIsSelectable(true);
        wrap.addView(content);

        header.setOnClickListener(v -> {
            boolean show = content.getVisibility() != View.VISIBLE;
            content.setVisibility(show ? View.VISIBLE : View.GONE);
            header.setText("Reasoning (" + thinking.split("\\s+").length + " words)  " + (show ? "⌄" : "›"));
        });
        return wrap;
    }

    private static View buildMathBlock(Context ctx, String expr, DesignTokens t) {
        TextView tv = UiKit.monoLabel(ctx, prettyMath(expr), 14, t.accentSecondary);
        tv.setPadding(DesignTokens.dp(ctx, 12), DesignTokens.dp(ctx, 8), DesignTokens.dp(ctx, 12), DesignTokens.dp(ctx, 8));
        tv.setBackground(UiKit.shape(ctx, t.bgSecondary, 10, t.border, 1));
        tv.setGravity(Gravity.CENTER_HORIZONTAL);
        tv.setTextIsSelectable(true);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
        lp.topMargin = DesignTokens.dp(ctx, 4);
        lp.bottomMargin = DesignTokens.dp(ctx, 6);
        tv.setLayoutParams(lp);
        return tv;
    }

    private static View buildCodeCard(Context ctx, String lang, String code, DesignTokens t) {
        LinearLayout box = new LinearLayout(ctx);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setBackground(UiKit.shape(ctx, t.bgSecondary, 12, t.border, 1));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
        lp.topMargin = DesignTokens.dp(ctx, 4);
        lp.bottomMargin = DesignTokens.dp(ctx, 8);
        box.setLayoutParams(lp);

        LinearLayout bar = new LinearLayout(ctx);
        bar.setGravity(Gravity.CENTER_VERTICAL);
        bar.setPadding(DesignTokens.dp(ctx, 12), DesignTokens.dp(ctx, 4), DesignTokens.dp(ctx, 8), DesignTokens.dp(ctx, 4));
        bar.setBackground(UiKit.shape(ctx, t.surfaceAlt, 12, t.border, 0));
        TextView langTv = UiKit.monoLabel(ctx, lang.isEmpty() ? "code" : lang.toLowerCase(Locale.ROOT), 11, t.textSecondary);
        bar.addView(langTv, new LinearLayout.LayoutParams(0, -2, 1f));
        TextView copyBtn = UiKit.label(ctx, "Copy", 12, t.accentSecondary, true);
        copyBtn.setPadding(DesignTokens.dp(ctx, 10), DesignTokens.dp(ctx, 6), DesignTokens.dp(ctx, 10), DesignTokens.dp(ctx, 6));
        copyBtn.setOnClickListener(v -> UiKit.copyToClipboard(ctx, "Code block", code));
        bar.addView(copyBtn);
        box.addView(bar);

        android.widget.HorizontalScrollView hsv = new android.widget.HorizontalScrollView(ctx);
        TextView codeTv = new TextView(ctx);
        codeTv.setTypeface(Typeface.MONOSPACE);
        codeTv.setTextSize(12);
        codeTv.setTextColor(t.textPrimary);
        codeTv.setTextIsSelectable(true);
        codeTv.setPadding(DesignTokens.dp(ctx, 12), DesignTokens.dp(ctx, 10), DesignTokens.dp(ctx, 12), DesignTokens.dp(ctx, 10));
        codeTv.setText(highlightCode(code, t));
        hsv.addView(codeTv);
        box.addView(hsv);
        return box;
    }

    private static void flushProse(Context ctx, LinearLayout container, StringBuilder prose, DesignTokens t) {
        String text = prose.toString().trim();
        prose.setLength(0);
        if (text.isEmpty()) return;
        TextView tv = new TextView(ctx);
        tv.setTextSize(15);
        tv.setTextColor(t.textPrimary);
        tv.setLineSpacing(DesignTokens.dp(ctx, 3), 1f);
        tv.setTextIsSelectable(true);
        tv.setText(formatRichProse(text, t));
        container.addView(tv, -1, -2);
    }

    private static CharSequence formatRichProse(String text, DesignTokens t) {
        SpannableStringBuilder sb = new SpannableStringBuilder();
        String[] lines = text.split("\n", -1);
        for (int li = 0; li < lines.length; li++) {
            if (li > 0) sb.append('\n');
            String line = lines[li];
            int start = sb.length();
            if (line.startsWith("### ")) {
                appendInline(sb, line.substring(4), t);
                sb.setSpan(new StyleSpan(Typeface.BOLD), start, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                sb.setSpan(new RelativeSizeSpan(1.08f), start, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            } else if (line.startsWith("## ")) {
                appendInline(sb, line.substring(3), t);
                sb.setSpan(new StyleSpan(Typeface.BOLD), start, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                sb.setSpan(new RelativeSizeSpan(1.16f), start, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            } else if (line.startsWith("# ")) {
                appendInline(sb, line.substring(2), t);
                sb.setSpan(new StyleSpan(Typeface.BOLD), start, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                sb.setSpan(new RelativeSizeSpan(1.25f), start, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            } else if (line.startsWith("- ") || line.startsWith("* ")) {
                sb.append("• ");
                appendInline(sb, line.substring(2), t);
            } else {
                appendInline(sb, line, t);
            }
        }
        return sb;
    }

    private static void appendInline(SpannableStringBuilder sb, String s, DesignTokens t) {
        int i = 0;
        while (i < s.length()) {
            char c = s.charAt(i);
            if (c == '`') {
                int end = s.indexOf('`', i + 1);
                if (end > i + 1) {
                    int st = sb.length();
                    sb.append(s, i + 1, end);
                    sb.setSpan(new TypefaceSpan("monospace"), st, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    sb.setSpan(new BackgroundColorSpan(t.surfaceAlt), st, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 1;
                    continue;
                }
            } else if (c == '$' && (i == 0 || s.charAt(i - 1) != '\\')) {
                int end = s.indexOf('$', i + 1);
                if (end > i + 1 && (end - i) < 120) {
                    int st = sb.length();
                    sb.append(prettyMath(s.substring(i + 1, end)));
                    sb.setSpan(new TypefaceSpan("monospace"), st, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    sb.setSpan(new ForegroundColorSpan(t.accentSecondary), st, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 1;
                    continue;
                }
            } else if (s.startsWith("**", i)) {
                int end = s.indexOf("**", i + 2);
                if (end > i + 2) {
                    int st = sb.length();
                    sb.append(s, i + 2, end);
                    sb.setSpan(new StyleSpan(Typeface.BOLD), st, sb.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    i = end + 2;
                    continue;
                }
            }
            sb.append(c);
            i++;
        }
    }

    private static CharSequence highlightCode(String code, DesignTokens t) {
        SpannableStringBuilder sb = new SpannableStringBuilder(code);
        Matcher kw = CODE_KEYWORDS.matcher(code);
        while (kw.find()) {
            sb.setSpan(new ForegroundColorSpan(t.accentPrimary), kw.start(), kw.end(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
        }
        String[] lines = code.split("\n", -1);
        int pos = 0;
        for (String line : lines) {
            int cIdx = line.indexOf("//");
            if (cIdx < 0) cIdx = line.indexOf('#');
            if (cIdx >= 0) {
                sb.setSpan(new ForegroundColorSpan(t.textSecondary), pos + cIdx, pos + line.length(), Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
            }
            pos += line.length() + 1;
        }
        return sb;
    }

    private static String prettyMath(String latex) {
        return latex
            .replace("\\times", "×")
            .replace("\\div", "÷")
            .replace("\\cdot", "·")
            .replace("\\leq", "≤")
            .replace("\\geq", "≥")
            .replace("\\neq", "≠")
            .replace("\\approx", "≈")
            .replace("\\infty", "∞")
            .replace("\\alpha", "α")
            .replace("\\beta", "β")
            .replace("\\sigma", "σ")
            .replace("\\sum", "Σ")
            .replace("\\sqrt", "√")
            .replace("\\to", "→");
    }
}
