package com.pocketnpu.app.ui;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.view.View;

import java.nio.charset.StandardCharsets;

/**
 * Pure-Java ISO-18004 QR Code Version 3-L (29x29, up to 53 UTF-8 bytes) renderer for local server URLs.
 */
public final class QrCodeView extends View {
    private static final int SIZE = 29;
    private static final int DATA_CWS = 55;
    private static final int ECC_CWS = 15;
    private static final int[] GF_EXP = new int[512];
    private static final int[] GF_LOG = new int[256];

    static {
        int x = 1;
        for (int i = 0; i < 255; i++) {
            GF_EXP[i] = x;
            GF_LOG[x] = i;
            x <<= 1;
            if ((x & 0x100) != 0) x ^= 0x11D;
        }
        for (int i = 255; i < 512; i++) GF_EXP[i] = GF_EXP[i - 255];
    }

    private boolean[][] modules = new boolean[SIZE][SIZE];
    private final Paint fg = new Paint();
    private final Paint bg = new Paint();

    public QrCodeView(Context ctx) {
        super(ctx);
        fg.setColor(0xFF0B0D10);
        bg.setColor(0xFFFFFFFF);
    }

    public void setContent(String text) {
        this.modules = encodeV3L(text == null ? "" : text);
        invalidate();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        float w = getWidth();
        float h = getHeight();
        float dim = Math.min(w, h);
        canvas.drawRect(0, 0, w, h, bg);
        int quiet = 2;
        float cell = dim / (float) (SIZE + quiet * 2);
        float ox = (w - cell * SIZE) * 0.5f;
        float oy = (h - cell * SIZE) * 0.5f;
        for (int r = 0; r < SIZE; r++) {
            for (int c = 0; c < SIZE; c++) {
                if (modules[r][c]) {
                    canvas.drawRect(ox + c * cell, oy + r * cell, ox + (c + 1) * cell + 0.5f, oy + (r + 1) * cell + 0.5f, fg);
                }
            }
        }
    }

    private static int gfMul(int a, int b) {
        return (a == 0 || b == 0) ? 0 : GF_EXP[GF_LOG[a] + GF_LOG[b]];
    }

    private static int[] rsGenerator(int degree) {
        int[] gen = new int[degree + 1];
        gen[0] = 1;
        for (int i = 0; i < degree; i++) {
            for (int j = i + 1; j >= 1; j--) {
                gen[j] ^= gfMul(gen[j - 1], GF_EXP[i]);
            }
        }
        return gen;
    }

    private static boolean[][] encodeV3L(String text) {
        byte[] raw = text.getBytes(StandardCharsets.UTF_8);
        int len = Math.min(raw.length, 53);
        int[] cws = new int[DATA_CWS + ECC_CWS];
        byte[] bits = new byte[DATA_CWS * 8];
        int bp = 0;
        bp = pushBits(bits, bp, 0b0100, 4); // Byte mode
        bp = pushBits(bits, bp, len, 8);
        for (int i = 0; i < len; i++) bp = pushBits(bits, bp, raw[i] & 0xFF, 8);
        int rem = DATA_CWS * 8 - bp;
        if (rem > 0) bp = pushBits(bits, bp, 0, Math.min(4, rem));
        while ((bp & 7) != 0) bits[bp++] = 0;
        for (int i = 0; i < DATA_CWS; i++) {
            int v = 0;
            for (int b = 0; b < 8; b++) v = (v << 1) | bits[i * 8 + b];
            cws[i] = v;
        }
        for (int i = bp / 8; i < DATA_CWS; i++) {
            cws[i] = ((i - bp / 8) & 1) == 0 ? 0xEC : 0x11;
        }
        int[] gen = rsGenerator(ECC_CWS);
        int[] remPoly = new int[DATA_CWS + ECC_CWS];
        System.arraycopy(cws, 0, remPoly, 0, DATA_CWS);
        for (int i = 0; i < DATA_CWS; i++) {
            int factor = remPoly[i];
            if (factor != 0) {
                for (int j = 1; j <= ECC_CWS; j++) {
                    remPoly[i + j] ^= gfMul(gen[j], factor);
                }
            }
        }
        System.arraycopy(remPoly, DATA_CWS, cws, DATA_CWS, ECC_CWS);

        boolean[][] m = new boolean[SIZE][SIZE];
        boolean[][] fn = new boolean[SIZE][SIZE];
        placeFinder(m, fn, 0, 0);
        placeFinder(m, fn, 0, SIZE - 7);
        placeFinder(m, fn, SIZE - 7, 0);
        placeAlign(m, fn, 22, 22);
        for (int i = 8; i < SIZE - 8; i++) {
            m[6][i] = fn[6][i] = true;
            m[i][6] = fn[i][6] = true;
            m[6][i] = (i & 1) == 0;
            m[i][6] = (i & 1) == 0;
        }
        m[SIZE - 8][8] = true;
        fn[SIZE - 8][8] = true;
        reserveFormat(fn);

        // Zigzag bitstream placement + Mask 0 ((r + c) % 2 == 0)
        int bitIdx = 0;
        int totalBits = cws.length * 8;
        int dir = -1;
        int col = SIZE - 1;
        while (col > 0) {
            if (col == 6) col--;
            for (int step = 0; step < SIZE; step++) {
                int r = (dir == -1) ? (SIZE - 1 - step) : step;
                for (int dc = 0; dc < 2; dc++) {
                    int c = col - dc;
                    if (!fn[r][c]) {
                        boolean bit = false;
                        if (bitIdx < totalBits) {
                            bit = ((cws[bitIdx >> 3] >> (7 - (bitIdx & 7))) & 1) != 0;
                            bitIdx++;
                        }
                        if (((r + c) & 1) == 0) bit = !bit; // Mask 0
                        m[r][c] = bit;
                    }
                }
            }
            dir = -dir;
            col -= 2;
        }

        // Format info: EC Level L (01) + Mask 0 (000) -> 01000, BCH+XOR 0x5412 -> 0x77C4 (111011111000100)
        int fmt = 0x77C4;
        for (int i = 0; i <= 5; i++) setFmt(m, i, 8, (fmt >> i) & 1);
        setFmt(m, 7, 8, (fmt >> 6) & 1);
        setFmt(m, 8, 8, (fmt >> 7) & 1);
        setFmt(m, 8, 7, (fmt >> 8) & 1);
        for (int i = 9; i < 15; i++) setFmt(m, 8, 14 - i, (fmt >> i) & 1);
        for (int i = 0; i <= 7; i++) setFmt(m, 8, SIZE - 1 - i, (fmt >> i) & 1);
        for (int i = 8; i < 15; i++) setFmt(m, SIZE - 15 + i, 8, (fmt >> i) & 1);
        return m;
    }

    private static void setFmt(boolean[][] m, int r, int c, int bit) {
        m[r][c] = bit != 0;
    }

    private static int pushBits(byte[] dst, int pos, int val, int n) {
        for (int i = n - 1; i >= 0; i--) dst[pos++] = (byte) ((val >> i) & 1);
        return pos;
    }

    private static void placeFinder(boolean[][] m, boolean[][] fn, int r0, int c0) {
        for (int dr = -1; dr <= 7; dr++) {
            for (int dc = -1; dc <= 7; dc++) {
                int r = r0 + dr;
                int c = c0 + dc;
                if (r < 0 || r >= SIZE || c < 0 || c >= SIZE) continue;
                fn[r][c] = true;
                boolean on = (dr >= 0 && dr <= 6 && dc >= 0 && dc <= 6) && (
                    dr == 0 || dr == 6 || dc == 0 || dc == 6 || (dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4)
                );
                m[r][c] = on;
            }
        }
    }

    private static void placeAlign(boolean[][] m, boolean[][] fn, int cr, int cc) {
        for (int dr = -2; dr <= 2; dr++) {
            for (int dc = -2; dc <= 2; dc++) {
                fn[cr + dr][cc + dc] = true;
                m[cr + dr][cc + dc] = Math.abs(dr) == 2 || Math.abs(dc) == 2 || (dr == 0 && dc == 0);
            }
        }
    }

    private static void reserveFormat(boolean[][] fn) {
        for (int i = 0; i <= 8; i++) {
            fn[8][i] = true;
            fn[i][8] = true;
        }
        for (int i = 0; i < 8; i++) fn[8][SIZE - 1 - i] = true;
        for (int i = 0; i < 7; i++) fn[SIZE - 1 - i][8] = true;
    }
}
