package com.pocketnpu.app.ui;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.Path;
import android.view.View;

/** Lightweight allocation-free canvas sparkline for live telemetry trends. */
public final class SparklineView extends View {
    private final float[] ring = new float[32];
    private int count = 0;
    private int head = 0;
    private final Paint linePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint fillPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint gridPaint = new Paint();
    private final Path path = new Path();
    private final Path fillPath = new Path();
    private float maxScale = 100f;

    public SparklineView(Context ctx, int strokeColor, float maxScale) {
        super(ctx);
        this.maxScale = Math.max(1f, maxScale);
        linePaint.setStyle(Paint.Style.STROKE);
        linePaint.setStrokeWidth(DesignTokens.dp(ctx, 2));
        linePaint.setStrokeCap(Paint.Cap.ROUND);
        linePaint.setStrokeJoin(Paint.Join.ROUND);
        linePaint.setColor(strokeColor);

        fillPaint.setStyle(Paint.Style.FILL);
        fillPaint.setColor((strokeColor & 0x00FFFFFF) | 0x26000000);

        gridPaint.setColor(0x2294A3B8);
        gridPaint.setStrokeWidth(1f);
    }

    public void push(float v) {
        ring[head] = Math.max(0f, v);
        head = (head + 1) % ring.length;
        if (count < ring.length) count++;
        invalidate();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        float w = getWidth();
        float h = getHeight();
        if (w <= 4 || h <= 4) return;
        canvas.drawLine(0, h * 0.5f, w, h * 0.5f, gridPaint);
        if (count < 2) return;

        float peak = maxScale;
        for (int i = 0; i < count; i++) {
            int idx = (head - count + i + ring.length) % ring.length;
            if (ring[idx] > peak) peak = ring[idx];
        }

        path.reset();
        fillPath.reset();
        float pad = DesignTokens.dp(getContext(), 3);
        float usableH = h - pad * 2f;
        float step = w / (float) (count - 1);
        for (int i = 0; i < count; i++) {
            int idx = (head - count + i + ring.length) % ring.length;
            float norm = Math.min(1f, ring[idx] / peak);
            float x = i * step;
            float y = pad + usableH * (1f - norm);
            if (i == 0) {
                path.moveTo(x, y);
                fillPath.moveTo(x, h);
                fillPath.lineTo(x, y);
            } else {
                path.lineTo(x, y);
                fillPath.lineTo(x, y);
            }
        }
        fillPath.lineTo((count - 1) * step, h);
        fillPath.close();
        canvas.drawPath(fillPath, fillPaint);
        canvas.drawPath(path, linePaint);
    }
}
