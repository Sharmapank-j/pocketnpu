package com.pocketnpu.engine;

import org.json.JSONArray;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/** Parsed multi-component bundle validation and schedule feasibility plan from native JNI. */
public final class BundleInspectResult {
    public static final class ComponentInfo {
        public final String role;
        public final String sourceId;
        public final String arch;
        public final String componentKind;
        public final long tensorCount;
        public final long fileBytes;
        public final long exactWeightsBytes;
        public final boolean lazyOptional;
        public final String discoveryNote;
        public final String storageKind;
        public final double estSeqMbS;
        public final double estRandLatencyUs;
        public final boolean suitableForLiveWeights;
        public final boolean isRemote;
        public final String filesystem;

        ComponentInfo(
            String role, String sourceId, String arch, String componentKind,
            long tensorCount, long fileBytes, long exactWeightsBytes, boolean lazyOptional,
            String discoveryNote, String storageKind, double estSeqMbS,
            double estRandLatencyUs, boolean suitableForLiveWeights, boolean isRemote,
            String filesystem
        ) {
            this.role = role;
            this.sourceId = sourceId;
            this.arch = arch;
            this.componentKind = componentKind;
            this.tensorCount = tensorCount;
            this.fileBytes = fileBytes;
            this.exactWeightsBytes = exactWeightsBytes;
            this.lazyOptional = lazyOptional;
            this.discoveryNote = discoveryNote;
            this.storageKind = storageKind;
            this.estSeqMbS = estSeqMbS;
            this.estRandLatencyUs = estRandLatencyUs;
            this.suitableForLiveWeights = suitableForLiveWeights;
            this.isRemote = isRemote;
            this.filesystem = filesystem;
        }
    }

    public final String error;
    public final String primaryArch;
    public final String modelName;
    public final long totalTensorsIndexed;
    public final long totalWeightBytes;
    public final boolean isSharded;
    public final int splitCount;
    public final boolean hasPleTable;
    public final boolean hasMmproj;
    public final boolean hasEmbeddedMtp;
    public final boolean hasExternalMtp;
    public final boolean redundantExternalMtp;
    public final List<String> warnings;
    public final List<ComponentInfo> components;
    public final String scheduleProfile;
    public final String memoryMode;
    public final long expertCacheBudgetBytes;
    public final long stagingArenaBytes;
    public final int maxContextLen;
    public final String kvDtype;
    public final int prefillThreads;
    public final int decodeThreads;
    public final int ioThreads;
    public final boolean enablePrefetch;
    public final boolean allowGpu;
    public final boolean allowNpu;
    public final boolean mtpRecommended;
    public final String mtpReason;
    public final String thermalRegime;
    public final List<String> scheduleNotes;
    public final String rawJson;

    private BundleInspectResult(
        String error, String primaryArch, String modelName, long totalTensorsIndexed,
        long totalWeightBytes, boolean isSharded, int splitCount, boolean hasPleTable,
        boolean hasMmproj, boolean hasEmbeddedMtp, boolean hasExternalMtp,
        boolean redundantExternalMtp, List<String> warnings, List<ComponentInfo> components,
        String scheduleProfile, String memoryMode, long expertCacheBudgetBytes,
        long stagingArenaBytes, int maxContextLen, String kvDtype, int prefillThreads,
        int decodeThreads, int ioThreads, boolean enablePrefetch, boolean allowGpu,
        boolean allowNpu, boolean mtpRecommended, String mtpReason, String thermalRegime,
        List<String> scheduleNotes, String rawJson
    ) {
        this.error = error;
        this.primaryArch = primaryArch;
        this.modelName = modelName;
        this.totalTensorsIndexed = totalTensorsIndexed;
        this.totalWeightBytes = totalWeightBytes;
        this.isSharded = isSharded;
        this.splitCount = splitCount;
        this.hasPleTable = hasPleTable;
        this.hasMmproj = hasMmproj;
        this.hasEmbeddedMtp = hasEmbeddedMtp;
        this.hasExternalMtp = hasExternalMtp;
        this.redundantExternalMtp = redundantExternalMtp;
        this.warnings = Collections.unmodifiableList(warnings);
        this.components = Collections.unmodifiableList(components);
        this.scheduleProfile = scheduleProfile;
        this.memoryMode = memoryMode;
        this.expertCacheBudgetBytes = expertCacheBudgetBytes;
        this.stagingArenaBytes = stagingArenaBytes;
        this.maxContextLen = maxContextLen;
        this.kvDtype = kvDtype;
        this.prefillThreads = prefillThreads;
        this.decodeThreads = decodeThreads;
        this.ioThreads = ioThreads;
        this.enablePrefetch = enablePrefetch;
        this.allowGpu = allowGpu;
        this.allowNpu = allowNpu;
        this.mtpRecommended = mtpRecommended;
        this.mtpReason = mtpReason;
        this.thermalRegime = thermalRegime;
        this.scheduleNotes = Collections.unmodifiableList(scheduleNotes);
        this.rawJson = rawJson;
    }

    public static BundleInspectResult fromJson(String json) {
        try {
            JSONObject root = new JSONObject(json);
            if (root.has("error")) {
                return errorResult(root.optString("error", "Inspection failed"), json);
            }
            JSONObject bundle = root.optJSONObject("bundle");
            if (bundle == null) return errorResult("Missing bundle report", json);
            JSONObject sched = root.optJSONObject("schedule");
            if (sched == null) sched = new JSONObject();

            ArrayList<String> warnings = toStringList(bundle.optJSONArray("live_streaming_warnings"));
            ArrayList<String> notes = toStringList(sched.optJSONArray("notes"));
            ArrayList<ComponentInfo> comps = new ArrayList<>();
            JSONArray compArr = bundle.optJSONArray("components");
            if (compArr != null) {
                for (int i = 0; i < compArr.length(); i++) {
                    JSONObject c = compArr.optJSONObject(i);
                    if (c == null) continue;
                    JSONObject st = c.optJSONObject("storage");
                    if (st == null) st = new JSONObject();
                    comps.add(new ComponentInfo(
                        optStr(c, "role", ""),
                        optStr(c, "source_id", ""),
                        optStr(c, "arch", ""),
                        optStr(c, "component_kind", ""),
                        c.optLong("tensor_count", 0),
                        c.optLong("file_bytes", 0),
                        c.optLong("exact_weights_bytes", 0),
                        c.optBoolean("is_lazy_optional", false),
                        optStr(c, "discovery_note", ""),
                        optStr(st, "kind", ""),
                        st.optDouble("est_seq_mb_s", 0.0),
                        st.optDouble("est_rand_latency_us", 0.0),
                        st.optBoolean("suitable_for_live_weights", true),
                        st.optBoolean("is_remote", false),
                        optStr(st, "filesystem", "")
                    ));
                }
            }
            return new BundleInspectResult(
                null,
                optStr(bundle, "primary_arch", ""),
                optStr(bundle, "model_name", "Model"),
                bundle.optLong("total_tensors_indexed", 0),
                bundle.optLong("total_weight_bytes", 0),
                bundle.optBoolean("is_sharded", false),
                bundle.optInt("split_count", 1),
                bundle.optBoolean("has_ple_table", false),
                bundle.optBoolean("has_mmproj", false),
                bundle.optBoolean("has_embedded_mtp", false),
                bundle.optBoolean("has_external_mtp", false),
                bundle.optBoolean("redundant_external_mtp", false),
                warnings,
                comps,
                optStr(sched, "profile", ""),
                optStr(sched, "memory_mode", ""),
                sched.optLong("expert_cache_budget_bytes", 0),
                sched.optLong("staging_arena_bytes", 0),
                sched.optInt("max_context_len", 0),
                optStr(sched, "kv_dtype", ""),
                sched.optInt("prefill_threads", 0),
                sched.optInt("decode_threads", 0),
                sched.optInt("io_threads", 0),
                sched.optBoolean("enable_prefetch", false),
                sched.optBoolean("allow_gpu", false),
                sched.optBoolean("allow_npu", false),
                sched.optBoolean("mtp_recommended", false),
                optStr(sched, "mtp_reason", ""),
                optStr(sched, "thermal_regime", "Normal"),
                notes,
                json
            );
        } catch (Exception e) {
            return errorResult("Failed parsing bundle report: " + e.getMessage(), json);
        }
    }

    private static String optStr(JSONObject obj, String key, String fallback) {
        if (obj == null || !obj.has(key) || obj.isNull(key)) return fallback;
        return obj.optString(key, fallback);
    }

    private static BundleInspectResult errorResult(String msg, String raw) {
        return new BundleInspectResult(
            msg, "", "", 0, 0, false, 0, false, false, false, false, false,
            Collections.emptyList(), Collections.emptyList(),
            "", "", 0, 0, 0, "", 0, 0, 0, false, false, false, false, "", "",
            Collections.emptyList(), raw
        );
    }

    private static ArrayList<String> toStringList(JSONArray arr) {
        ArrayList<String> out = new ArrayList<>();
        if (arr != null) {
            for (int i = 0; i < arr.length(); i++) {
                if (arr.isNull(i)) continue;
                String s = arr.optString(i, "");
                if (!s.isEmpty()) out.add(s);
            }
        }
        return out;
    }

    public boolean hasError() {
        return error != null && !error.isEmpty();
    }
}
