package com.pocketnpu.engine;

import org.json.JSONObject;

/** Parsed reply and real hardware/out-of-core execution telemetry from a completed turn. */
public final class EngineTurnResult {
    public final String error;
    public final String text;
    public final String stopReason;
    public final String arch;
    public final int omittedTurns;
    public final int promptTokens;
    public final int generatedTokens;
    public final int reusedPromptTokens;
    public final int contextCapacity;
    public final double ttftMs;
    public final double prefillTps;
    public final double decodeTps;
    public final String profile;
    public final String memoryMode;
    public final String thermalRegime;
    public final long expertRequests;
    public final long expertHits;
    public final long expertMisses;
    public final long expertEvictions;
    public final long storageBytesRead;
    public final long storageReadOps;
    public final long prefetchIssued;
    public final long prefetchHits;
    public final long cacheCapacityBytes;
    public final long cacheResidentBytes;
    public final int multimodalTokensUsed;
    public final String mmprojFallbackNote;
    public final String mtpDisabledReason;
    public final long mtpDrafted;
    public final long mtpAccepted;
    public final long reclaimedBytes;
    /** Allocated ARM64 weight tiles, separate from the expert cache. */
    public final long stripeBytes;
    public final double stripeSetupMs;
    public final int thermalThrottleEvents;
    public final String rawPayload;

    private EngineTurnResult(
        String error, String text, String stopReason, String arch,
        int omittedTurns, int promptTokens, int generatedTokens, int reusedPromptTokens,
        int contextCapacity, double ttftMs, double prefillTps, double decodeTps,
        String profile, String memoryMode, String thermalRegime,
        long expertRequests, long expertHits, long expertMisses, long expertEvictions,
        long storageBytesRead, long storageReadOps, long prefetchIssued, long prefetchHits,
        long cacheCapacityBytes, long cacheResidentBytes, int multimodalTokensUsed,
        String mmprojFallbackNote, String mtpDisabledReason,
        long mtpDrafted, long mtpAccepted, long reclaimedBytes, long stripeBytes, double stripeSetupMs,
        int thermalThrottleEvents, String rawPayload
    ) {
        this.error = error;
        this.text = text;
        this.stopReason = stopReason;
        this.arch = arch;
        this.omittedTurns = omittedTurns;
        this.promptTokens = promptTokens;
        this.generatedTokens = generatedTokens;
        this.reusedPromptTokens = reusedPromptTokens;
        this.contextCapacity = contextCapacity;
        this.ttftMs = ttftMs;
        this.prefillTps = prefillTps;
        this.decodeTps = decodeTps;
        this.profile = profile;
        this.memoryMode = memoryMode;
        this.thermalRegime = thermalRegime;
        this.expertRequests = expertRequests;
        this.expertHits = expertHits;
        this.expertMisses = expertMisses;
        this.expertEvictions = expertEvictions;
        this.storageBytesRead = storageBytesRead;
        this.storageReadOps = storageReadOps;
        this.prefetchIssued = prefetchIssued;
        this.prefetchHits = prefetchHits;
        this.cacheCapacityBytes = cacheCapacityBytes;
        this.cacheResidentBytes = cacheResidentBytes;
        this.multimodalTokensUsed = multimodalTokensUsed;
        this.mmprojFallbackNote = mmprojFallbackNote;
        this.mtpDisabledReason = mtpDisabledReason;
        this.mtpDrafted = mtpDrafted;
        this.mtpAccepted = mtpAccepted;
        this.reclaimedBytes = reclaimedBytes;
        this.stripeBytes = stripeBytes;
        this.stripeSetupMs = stripeSetupMs;
        this.thermalThrottleEvents = thermalThrottleEvents;
        this.rawPayload = rawPayload;
    }

    public static EngineTurnResult fromNativePayload(String payload) {
        try {
            JSONObject value = new JSONObject(payload);
            if (value.has("error")) {
                return new EngineTurnResult(
                    value.optString("error", "Unknown engine error"),
                    "", "error", "", 0, 0, 0, 0, 0, 0, 0, 0,
                    "", "", "normal", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    "", "", 0, 0, 0, 0, 0, 0, payload
                );
            }
            JSONObject rep = value.optJSONObject("report");
            if (rep == null) rep = new JSONObject();
            JSONObject tele = value.optJSONObject("bundle_telemetry");
            if (tele == null) tele = new JSONObject();
            JSONObject ts = tele.optJSONObject("tensor_store");
            if (ts == null) ts = new JSONObject();

            return new EngineTurnResult(
                null,
                optStr(rep, "text", ""),
                optStr(rep, "stop_reason", ""),
                optStr(rep, "arch", ""),
                value.optInt("omitted_turns", 0),
                rep.optInt("prompt_tokens", 0),
                rep.optInt("generated_tokens", 0),
                rep.optInt("reused_prompt_tokens", 0),
                rep.optInt("context_capacity", 0),
                rep.optDouble("ttft_ms", 0.0),
                rep.optDouble("prefill_tok_per_sec", 0.0),
                rep.optDouble("decode_tok_per_sec", 0.0),
                optStr(tele, "profile", ""),
                optStr(tele, "memory_mode", ""),
                optStr(tele, "thermal_regime", optStr(rep, "thermal_regime", "normal")),
                ts.optLong("expert_requests", 0),
                ts.optLong("expert_cache_hits", 0),
                ts.optLong("expert_cache_misses", 0),
                ts.optLong("expert_evictions", 0),
                ts.optLong("storage_bytes_read", 0),
                ts.optLong("storage_read_ops", 0),
                ts.optLong("prefetch_issued", 0),
                ts.optLong("prefetch_hits", 0),
                ts.optLong("cache_capacity_bytes", 0),
                ts.optLong("cache_resident_bytes", 0),
                tele.optInt("multimodal_tokens_used", 0),
                optStr(tele, "mmproj_fallback_note", ""),
                optStr(tele, "mtp_disabled_reason", ""),
                tele.optLong("mtp_drafted", 0),
                tele.optLong("mtp_accepted", 0),
                tele.optLong("low_memory_reclaimed_bytes", 0),
                rep.optLong("stripe_bytes", 0),
                rep.optDouble("stripe_setup_ms", 0),
                rep.optInt("thermal_throttle_events", 0),
                payload
            );
        } catch (Exception e) {
            return new EngineTurnResult(
                "Malformed engine response: " + e.getMessage(),
                "", "error", "", 0, 0, 0, 0, 0, 0, 0, 0,
                "", "", "normal", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                "", "", 0, 0, 0, 0, 0, 0, payload
            );
        }
    }

    private static String optStr(JSONObject obj, String key, String fallback) {
        if (obj == null || !obj.has(key) || obj.isNull(key)) return fallback;
        return obj.optString(key, fallback);
    }

    public boolean hasError() {
        return error != null && !error.isEmpty();
    }

    public double expertHitPercent() {
        return expertRequests > 0 ? (100.0 * expertHits / (double) expertRequests) : 0.0;
    }

    public double prefetchHitPercent() {
        return prefetchIssued > 0 ? (100.0 * prefetchHits / (double) prefetchIssued) : 0.0;
    }
}
