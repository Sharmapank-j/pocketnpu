package com.pocketnpu.engine;

/** Multi-Token Prediction (MTP) policy matching {@code pocketnpu_core::mtp::MtpPolicy}. */
public enum MtpPolicy {
    AUTO("auto", "Auto (safe default <= 8 GiB RAM)"),
    ENABLE("enable", "Force Enable (experimental/high-RAM)"),
    DISABLE("disable", "Force Disable");

    public final String wireName;
    public final String label;

    MtpPolicy(String wireName, String label) {
        this.wireName = wireName;
        this.label = label;
    }

    public static MtpPolicy fromWire(String raw) {
        if (raw != null) {
            String key = raw.trim().toLowerCase(java.util.Locale.ROOT);
            for (MtpPolicy m : values()) {
                if (m.wireName.equals(key)) return m;
            }
        }
        return AUTO;
    }
}
