package com.pocketnpu.engine;

import android.content.ContentResolver;
import android.graphics.Bitmap;
import android.graphics.ColorSpace;
import android.graphics.ImageDecoder;
import android.graphics.Rect;
import android.net.Uri;

import java.io.IOException;

/**
 * Image preprocessing and legacy SqueezeNet fallback classifier owned by the Engine component.
 * Emits both fallback label evidence (dense text-only GGUFs) and raw RGB packets for phased ViT (`mmproj`).
 */
public final class VisionPreprocessor {
    public static final class PreparedPhoto {
        public final String fallbackEvidence;
        public final Bitmap thumbnail;
        public final byte[] rgbPacket;
        public final int sourceWidth;
        public final int sourceHeight;

        PreparedPhoto(
            String fallbackEvidence,
            Bitmap thumbnail,
            byte[] rgbPacket,
            int sourceWidth,
            int sourceHeight
        ) {
            this.fallbackEvidence = fallbackEvidence;
            this.thumbnail = thumbnail;
            this.rgbPacket = rgbPacket;
            this.sourceWidth = sourceWidth;
            this.sourceHeight = sourceHeight;
        }
    }

    private VisionPreprocessor() {}

    public static PreparedPhoto prepareFromUri(ContentResolver resolver, Uri uri) throws IOException {
        int[] dims = new int[2];
        byte[] packet = decodeVisionPacket(resolver, uri, 512, dims);
        Bitmap bitmap = ImageDecoder.decodeBitmap(ImageDecoder.createSource(resolver, uri), (decoder, info, source) -> {
            int w = info.getSize().getWidth();
            int h = info.getSize().getHeight();
            if (w < 1 || h < 1 || (long) w * h > 64_000_000L || Math.max(w, h) > 64L * Math.min(w, h)) {
                throw new IllegalArgumentException("Choose a smaller photo with a less extreme aspect ratio.");
            }
            double scale = 256.0 / Math.min(w, h);
            int width = (int) Math.round(w * scale);
            int height = (int) Math.round(h * scale);
            decoder.setTargetSize(width, height);
            int x = (width - 224) / 2;
            int y = (height - 224) / 2;
            decoder.setCrop(new Rect(x, y, x + 224, y + 224));
            decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
            decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB));
        });
        try {
            int[] pixels = new int[224 * 224];
            bitmap.getPixels(pixels, 0, 224, 0, 0, 224, 224);
            byte[] rgb = new byte[pixels.length * 3];
            for (int i = 0; i < pixels.length; i++) {
                rgb[3 * i] = (byte) (pixels[i] >>> 16);
                rgb[3 * i + 1] = (byte) (pixels[i] >>> 8);
                rgb[3 * i + 2] = (byte) pixels[i];
            }
            String result = PocketNpuNative.describeImage(rgb);
            if (result == null || result.isEmpty()) {
                throw new IOException("Image recognition failed.");
            }
            return new PreparedPhoto(
                result,
                Bitmap.createScaledBitmap(bitmap, 88, 88, true),
                packet,
                dims[0],
                dims[1]
            );
        } finally {
            bitmap.recycle();
        }
    }

    private static byte[] decodeVisionPacket(
        ContentResolver resolver,
        Uri uri,
        int maxSide,
        int[] outDims
    ) throws IOException {
        Bitmap scaled = ImageDecoder.decodeBitmap(ImageDecoder.createSource(resolver, uri), (decoder, info, source) -> {
            int w = info.getSize().getWidth();
            int h = info.getSize().getHeight();
            outDims[0] = w;
            outDims[1] = h;
            if (w < 1 || h < 1 || (long) w * h > 64_000_000L) {
                throw new IllegalArgumentException("Invalid image size");
            }
            int longest = Math.max(w, h);
            if (longest > maxSide) {
                double r = (double) maxSide / (double) longest;
                decoder.setTargetSize(
                    Math.max(16, (int) Math.round(w * r)),
                    Math.max(16, (int) Math.round(h * r))
                );
            }
            decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
            decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB));
        });
        try {
            int w = scaled.getWidth();
            int h = scaled.getHeight();
            int[] px = new int[w * h];
            scaled.getPixels(px, 0, w, 0, 0, w, h);
            byte[] pkt = new byte[8 + px.length * 3];
            pkt[0] = (byte) (w & 0xff);
            pkt[1] = (byte) ((w >>> 8) & 0xff);
            pkt[2] = (byte) ((w >>> 16) & 0xff);
            pkt[3] = (byte) ((w >>> 24) & 0xff);
            pkt[4] = (byte) (h & 0xff);
            pkt[5] = (byte) ((h >>> 8) & 0xff);
            pkt[6] = (byte) ((h >>> 16) & 0xff);
            pkt[7] = (byte) ((h >>> 24) & 0xff);
            for (int i = 0; i < px.length; i++) {
                pkt[8 + 3 * i] = (byte) (px[i] >>> 16);
                pkt[8 + 3 * i + 1] = (byte) (px[i] >>> 8);
                pkt[8 + 3 * i + 2] = (byte) px[i];
            }
            return pkt;
        } finally {
            scaled.recycle();
        }
    }
}
