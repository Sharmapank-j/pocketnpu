package com.pocketnpu.engine;

import org.json.JSONException;
import org.json.JSONObject;

/**
 * Immutable reference to a single GGUF file, SAF document URI, or remote URL component.
 */
public final class BundleSource {
    public enum RoleHint {
        AUTO("auto"),
        MAIN("main"),
        SHARD("shard"),
        MMPROJ("mmproj"),
        MTP("mtp"),
        PLE("ple"),
        EXP_STORE("exp-store");

        public final String wire;

        RoleHint(String wire) {
            this.wire = wire;
        }

        public static RoleHint fromWire(String s) {
            if (s != null) {
                for (RoleHint r : values()) {
                    if (r.wire.equalsIgnoreCase(s)) return r;
                }
            }
            return AUTO;
        }
    }

    public final String name;
    public final String uriString;
    public final String filePath;
    public final RoleHint roleHint;
    public final long sizeBytes;

    private BundleSource(String name, String uriString, String filePath, RoleHint roleHint, long sizeBytes) {
        this.name = name == null ? "model.gguf" : name;
        this.uriString = uriString == null ? "" : uriString;
        this.filePath = filePath == null ? "" : filePath;
        this.roleHint = roleHint == null ? RoleHint.AUTO : roleHint;
        this.sizeBytes = Math.max(0L, sizeBytes);
    }

    public static BundleSource fromSafUri(String uriString, String name, long sizeBytes) {
        return new BundleSource(name, uriString, "", inferRole(name), sizeBytes);
    }

    public static BundleSource fromFilePath(String path, String name, long sizeBytes) {
        String display = (name == null || name.isEmpty()) ? new java.io.File(path).getName() : name;
        return new BundleSource(display, "", path, inferRole(display), sizeBytes);
    }

    public static BundleSource withExplicitRole(BundleSource src, RoleHint hint) {
        return new BundleSource(src.name, src.uriString, src.filePath, hint, src.sizeBytes);
    }

    private static final java.util.regex.Pattern SHARD_PATTERN =
        java.util.regex.Pattern.compile(".*-\\d{5}-of-\\d{5}(?:\\.gguf)?$");

    public static RoleHint inferRole(String filename) {
        if (filename == null) return RoleHint.AUTO;
        String lower = filename.toLowerCase(java.util.Locale.ROOT);
        if (lower.endsWith(".pnpu-exp")) return RoleHint.EXP_STORE;
        if (lower.startsWith("mmproj") || lower.contains("-mmproj") || lower.contains("_mmproj")) {
            return RoleHint.MMPROJ;
        }
        if (lower.startsWith("mtp-") || lower.startsWith("mtp_") || lower.contains("-mtp") || lower.endsWith("mtp.gguf")) {
            return RoleHint.MTP;
        }
        if (lower.startsWith("ple-") || lower.startsWith("ple_") || lower.contains("-ple-") || lower.contains("-ple.") || lower.contains("_ple")) {
            return RoleHint.PLE;
        }
        if (SHARD_PATTERN.matcher(lower).matches() && !lower.contains("-00001-of-")) {
            return RoleHint.SHARD;
        }
        return RoleHint.AUTO;
    }

    public boolean isSafUri() {
        return !uriString.isEmpty();
    }

    public boolean isRemoteUrl() {
        String s = !filePath.isEmpty() ? filePath : uriString;
        return s.startsWith("https://") || s.startsWith("http://");
    }

    public JSONObject toJson() throws JSONException {
        return new JSONObject()
            .put("name", name)
            .put("uri", uriString)
            .put("path", filePath)
            .put("role", roleHint.wire)
            .put("size_bytes", sizeBytes);
    }

    public static BundleSource fromJson(JSONObject obj) {
        String name = obj.optString("name", "model.gguf");
        String uri = obj.optString("uri", "");
        String path = obj.optString("path", "");
        RoleHint role = obj.has("role") ? RoleHint.fromWire(obj.optString("role")) : inferRole(name);
        long sz = obj.optLong("size_bytes", 0L);
        return new BundleSource(name, uri, path, role, sz);
    }
}
