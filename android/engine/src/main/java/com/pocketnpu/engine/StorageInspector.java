package com.pocketnpu.engine;

import android.content.ContentResolver;
import android.content.Context;
import android.net.Uri;
import android.os.Environment;
import android.os.StatFs;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;

/**
 * Storage tier inspection, cache accounting, and safe SAF-to-internal staging owned by the Engine.
 */
public final class StorageInspector {
    public static final class StorageVolumeInfo {
        public final String label;
        public final String path;
        public final String tierName;
        public final boolean suitableForLiveInference;
        public final long totalBytes;
        public final long availableBytes;
        public final long usedByModelsBytes;
        public final String guidance;

        StorageVolumeInfo(
            String label, String path, String tierName, boolean suitableForLiveInference,
            long totalBytes, long availableBytes, long usedByModelsBytes, String guidance
        ) {
            this.label = label;
            this.path = path;
            this.tierName = tierName;
            this.suitableForLiveInference = suitableForLiveInference;
            this.totalBytes = totalBytes;
            this.availableBytes = availableBytes;
            this.usedByModelsBytes = usedByModelsBytes;
            this.guidance = guidance;
        }
    }

    private StorageInspector() {}

    public static File internalModelsDir(Context ctx) {
        File dir = new File(ctx.getFilesDir(), "models");
        if (!dir.exists()) dir.mkdirs();
        return dir;
    }

    public static File externalModelsDir(Context ctx) {
        File dir = ctx.getExternalFilesDir("models");
        if (dir != null && !dir.exists()) dir.mkdirs();
        return dir;
    }

    public static File cacheDir(Context ctx) {
        File dir = new File(ctx.getFilesDir(), "pnpu_cache");
        if (!dir.exists()) dir.mkdirs();
        return dir;
    }

    public static long cacheUsedBytes(Context ctx) {
        return dirBytes(cacheDir(ctx));
    }

    public static long clearCache(Context ctx) {
        long before = cacheUsedBytes(ctx);
        deleteChildren(cacheDir(ctx));
        return before;
    }

    public static List<StorageVolumeInfo> inspectVolumes(Context ctx) {
        ArrayList<StorageVolumeInfo> out = new ArrayList<>();
        File intModels = internalModelsDir(ctx);
        StatFs intStat = statSafe(intModels);
        out.add(new StorageVolumeInfo(
            "Internal App Flash (f2fs)",
            intModels.getAbsolutePath(),
            "InternalFlash",
            true,
            intStat != null ? intStat.getTotalBytes() : 0L,
            intStat != null ? intStat.getAvailableBytes() : 0L,
            dirBytes(intModels),
            "Recommended for live streaming & .pnpu-exp stores (no FUSE overhead, honors DONTNEED)."
        ));

        File[] extDirs = ctx.getExternalFilesDirs("models");
        if (extDirs != null) {
            for (int i = 0; i < extDirs.length; i++) {
                File dir = extDirs[i];
                if (dir == null) continue;
                boolean primary = (i == 0);
                boolean removable = !primary && Environment.isExternalStorageRemovable(dir);
                StatFs st = statSafe(dir);
                out.add(new StorageVolumeInfo(
                    primary ? "Shared App External (Android/data)" : "Removable Media (SD / OTG)",
                    dir.getAbsolutePath(),
                    removable ? "ExternalRemovable" : "ExternalScoped",
                    !removable,
                    st != null ? st.getTotalBytes() : 0L,
                    st != null ? st.getAvailableBytes() : 0L,
                    dirBytes(dir),
                    removable
                        ? "Backing / archive only. FAT32 4 GiB limit & high random latency."
                        : "Accessible via ADB/USB without SAF; FUSE-backed. Stage small models internally when possible."
                ));
            }
        }

        out.add(new StorageVolumeInfo(
            "Remote HTTP Range / Cloud Cache",
            cacheDir(ctx).getAbsolutePath(),
            "HttpRange",
            false,
            0L,
            intStat != null ? intStat.getAvailableBytes() : 0L,
            cacheUsedBytes(ctx),
            "Backing distribution with persistent block cache (" + formatMiB(cacheUsedBytes(ctx)) + " cached). Not RAM."
        ));
        return out;
    }

    public static File copySafUriToInternal(
        Context ctx,
        Uri uri,
        String filename
    ) throws IOException {
        ContentResolver cr = ctx.getContentResolver();
        String safeName = new File(filename == null || filename.isEmpty() ? "model.gguf" : filename).getName();
        File dst = new File(internalModelsDir(ctx), safeName);
        byte[] buf = new byte[256 * 1024];
        try (InputStream in = cr.openInputStream(uri);
             FileOutputStream out = new FileOutputStream(dst)) {
            if (in == null) throw new IOException("Cannot read selected URI");
            int n;
            while ((n = in.read(buf)) != -1) {
                out.write(buf, 0, n);
            }
        }
        return dst;
    }

    private static StatFs statSafe(File dir) {
        try {
            return new StatFs(dir.getAbsolutePath());
        } catch (Exception ignored) {
            return null;
        }
    }

    private static long dirBytes(File root) {
        if (root == null || !root.exists()) return 0L;
        if (root.isFile()) return root.length();
        File[] list = root.listFiles();
        if (list == null) return 0L;
        long sum = 0L;
        for (File f : list) sum += dirBytes(f);
        return sum;
    }

    private static void deleteChildren(File root) {
        if (root == null || !root.exists()) return;
        File[] list = root.listFiles();
        if (list == null) return;
        for (File f : list) {
            if (f.isDirectory()) deleteChildren(f);
            f.delete();
        }
    }

    public static String formatBytes(long bytes) {
        if (bytes <= 0) return "0 B";
        if (bytes >= 1024L * 1024L * 1024L) {
            return String.format(java.util.Locale.US, "%.2f GiB", bytes / (1024.0 * 1024.0 * 1024.0));
        }
        if (bytes >= 1024L * 1024L) {
            return String.format(java.util.Locale.US, "%.1f MiB", bytes / (1024.0 * 1024.0));
        }
        return String.format(java.util.Locale.US, "%.1f KiB", bytes / 1024.0);
    }

    private static String formatMiB(long bytes) {
        return String.format(java.util.Locale.US, "%.1f MiB", bytes / (1024.0 * 1024.0));
    }
}
