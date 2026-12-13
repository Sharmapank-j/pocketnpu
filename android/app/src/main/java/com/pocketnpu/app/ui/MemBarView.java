package com.pocketnpu.app.ui;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.RectF;
import android.view.View;

/** Compact proportional bar showing physical RAM / process PSS / expert cache usage. */
public final class MemBarView extends View {
    private final Paint bgPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint seg1Paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint seg2Paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint seg3Paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final RectF rect = new RectF();
    private float frac1, frac2, frac3;

    public MemBarView(Context ctx, DesignTokens t) {
        super(ctx);
        bgPaint.setColor(t.bgSecondary);
        seg1Paint.setColor(t.accentPrimary);
        seg2Paint.setColor(t.accentSecondary);
        seg3Paint.setColor(t.warning);
    }

    public void setFractions(float sysUsed, float processPss, float cacheBudget) {
        frac1 = Math.max(0f, Math.min(1f, sysUsed));
        frac2 = Math.max(0f, Math.min(1f - frac1, processPss));
        frac3 = Math.max(0f, Math.min(1f - frac1 - frac2, cacheBudget));
        invalidate();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        float w = getWidth();
        float h = getHeight();
        float r = h * 0.5f;
        rect.set(0, 0, w, h);
        canvas.drawRoundRect(rect, r, r, bgPaint);

        float x = 0;
        if (frac1 > 0f) {
            float bw = w * frac1;
            rect.set(x, 0, x + bw, h);
            canvas.drawRoundRect(rect, r, r, seg1Paint);
            x += bw;
        }
        if (frac2 > 0f) {
            float bw = w * frac2;
            rect.set(x, 0, x + bw, h);
            canvas.drawRect(rect, seg2Paint);
            x += bw;
        }
        if (frac3 > 0f) {
            float bw = w * frac3;
            rect.set(x, 0, x + bw, h);
            canvas.drawRect(rect, seg3Paint);
        }
    }
}
