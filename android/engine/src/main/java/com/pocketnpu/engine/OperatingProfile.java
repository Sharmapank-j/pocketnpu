package com.pocketnpu.engine;

/** Adaptive execution profiles backed by native {@code OperatingProfile} scheduling. */
public enum OperatingProfile {
    BALANCED(
        "balanced",
        "Automatic (Balanced)",
        "Adapts thread budget, KV dtype, and expert cache (~300-640 MiB) to live RAM and thermals."
    ),
    MAX_PERFORMANCE(
        "max-performance",
        "Max Performance",
        "F16 KV, maximum threads and largest cache (~384-880 MiB). Highest heat and battery draw."
    ),
    BATTERY_SAVER(
        "battery-saver",
        "Battery Saver",
        "Limits threads and frequency pressure to preserve charge and minimize thermal throttling."
    ),
    LOW_RAM(
        "low-ram",
        "Low RAM",
        "Caps expert cache (~128-300 MiB) with Q8_0 KV to avoid Android lmkd background termination."
    ),
    ULTRA_LOW_RAM(
        "ultra-low-ram",
        "Ultra-Low RAM",
        "Full out-of-core streaming with minimal cache (~32-128 MiB) and 8 MiB staging arena."
    ),
    STORAGE_STREAMING(
        "storage-streaming",
        "Storage Streaming",
        "Separates model storage from RAM; prioritizes predictive UFS prefetch for >RAM MoE models."
    ),
    OFFLINE_ONLY(
        "offline-only",
        "Offline Only",
        "Disables remote HTTP/cloud range streaming cleanly while preserving full local inference."
    ),
    CLOUD_ASSISTED(
        "cloud-assisted",
        "Cloud Assisted",
        "Enables persistent local block cache + HTTP range reads for remote GGUF backing stores."
    );

    public final String wireName;
    public final String title;
    public final String summary;

    OperatingProfile(String wireName, String title, String summary) {
        this.wireName = wireName;
        this.title = title;
        this.summary = summary;
    }

    public static OperatingProfile fromWire(String raw) {
        if (raw != null) {
            String key = raw.trim().toLowerCase(java.util.Locale.ROOT);
            for (OperatingProfile p : values()) {
                if (p.wireName.equals(key)) return p;
            }
        }
        return BALANCED;
    }
}
