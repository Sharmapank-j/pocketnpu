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
            int width = Math.max(224, Math.min(4096, (int) Math.round(w * scale)));
            int height = Math.max(224, Math.min(4096, (int) Math.round(h * scale)));
            decoder.setTargetSize(width, height);
            int x = Math.max(0, (width - 224) / 2);
            int y = Math.max(0, (height - 224) / 2);
            decoder.setCrop(new Rect(x, y, x + 224, y + 224));
            decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
            decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB));
        });
        try {
            String result = classifyCrop(bitmap);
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

    /** Classify a 224 x 224 center crop. An empty result means the classifier was unavailable. */
    public static String classifyCrop(Bitmap bitmap) {
        if (bitmap.getWidth() != 224 || bitmap.getHeight() != 224) {
            throw new IllegalArgumentException("Expected a 224 x 224 photo crop.");
        }
        int[] pixels = new int[224 * 224];
        bitmap.getPixels(pixels, 0, 224, 0, 0, 224, 224);
        byte[] rgb = new byte[pixels.length * 3];
        for (int i = 0; i < pixels.length; i++) {
            rgb[3 * i] = (byte) (pixels[i] >>> 16);
            rgb[3 * i + 1] = (byte) (pixels[i] >>> 8);
            rgb[3 * i + 2] = (byte) pixels[i];
        }
        try {
            String result = PocketNpuNative.describeImage(rgb);
            return result == null ? "" : result.trim();
        } catch (RuntimeException | LinkageError unavailable) {
            return "";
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
            return bitmapToRgbPacket(scaled);
        } finally {
            scaled.recycle();
        }
    }

    public static byte[] decodeImageBytesToPacket(byte[] encoded) {
        if (encoded == null || encoded.length == 0) return null;
        android.graphics.BitmapFactory.Options opts = new android.graphics.BitmapFactory.Options();
        opts.inJustDecodeBounds = true;
        android.graphics.BitmapFactory.decodeByteArray(encoded, 0, encoded.length, opts);
        int w = opts.outWidth;
        int h = opts.outHeight;
        if (w < 1 || h < 1 || (long) w * h > 64_000_000L) return null;
        int longest = Math.max(w, h);
        int sample = 1;
        while ((longest / sample) > 1024) sample *= 2;
        android.graphics.BitmapFactory.Options decOpts = new android.graphics.BitmapFactory.Options();
        decOpts.inSampleSize = sample;
        decOpts.inPreferredConfig = Bitmap.Config.ARGB_8888;
        Bitmap raw = android.graphics.BitmapFactory.decodeByteArray(encoded, 0, encoded.length, decOpts);
        if (raw == null) return null;
        try {
            int rw = raw.getWidth();
            int rh = raw.getHeight();
            int rLongest = Math.max(rw, rh);
            if (rLongest > 512) {
                double r = 512.0 / (double) rLongest;
                Bitmap resized = Bitmap.createScaledBitmap(
                    raw,
                    Math.max(16, (int) Math.round(rw * r)),
                    Math.max(16, (int) Math.round(rh * r)),
                    true
                );
                try {
                    return bitmapToRgbPacket(resized);
                } finally {
                    if (resized != raw) resized.recycle();
                }
            }
            return bitmapToRgbPacket(raw);
        } finally {
            raw.recycle();
        }
    }

    private static byte[] bitmapToRgbPacket(Bitmap scaled) {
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
    }
}
