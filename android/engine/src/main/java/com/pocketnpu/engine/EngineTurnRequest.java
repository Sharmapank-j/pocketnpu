package com.pocketnpu.engine;

import org.json.JSONException;
import org.json.JSONObject;

/** Immutable turn request submitted to {@link PocketNpuEngine}. */
public final class EngineTurnRequest {
    public final String messagesJson;
    public final byte[] imagePacket;
    public final boolean resetConversation;
    public final int contextLen;
    public final int maxTokens;
    public final boolean toolPlan;
    public final boolean trimLowMemory;
    public final Boolean enableThinking;
    public final String reasoningEffort;
    public final Boolean enableGpuPrefill;

    public EngineTurnRequest(
        String messagesJson,
        byte[] imagePacket,
        boolean resetConversation,
        int contextLen,
        int maxTokens,
        boolean toolPlan,
        boolean trimLowMemory,
        Boolean enableThinking
    ) {
        this(
            messagesJson,
            imagePacket,
            resetConversation,
            contextLen,
            maxTokens,
            toolPlan,
            trimLowMemory,
            enableThinking,
            null,
            null
        );
    }

    public EngineTurnRequest(
        String messagesJson,
        byte[] imagePacket,
        boolean resetConversation,
        int contextLen,
        int maxTokens,
        boolean toolPlan,
        boolean trimLowMemory,
        Boolean enableThinking,
        String reasoningEffort,
        Boolean enableGpuPrefill
    ) {
        this.messagesJson = messagesJson;
        this.imagePacket = imagePacket;
        this.resetConversation = resetConversation;
        this.contextLen = contextLen;
        this.maxTokens = maxTokens;
        this.toolPlan = toolPlan;
        this.trimLowMemory = trimLowMemory;
        this.enableThinking = enableThinking;
        this.reasoningEffort = reasoningEffort;
        this.enableGpuPrefill = enableGpuPrefill;
    }

    public String toNativeRequestJson() throws JSONException {
        JSONObject obj = new JSONObject()
            .put("messages", new org.json.JSONArray(messagesJson))
            .put("reset", resetConversation)
            .put("context_len", contextLen)
            .put("max_tokens", maxTokens)
            .put("tool_plan", toolPlan)
            .put("trim_low_memory", trimLowMemory);
        if (enableThinking != null) {
            obj.put("enable_thinking", enableThinking.booleanValue());
        }
        if (reasoningEffort != null && !reasoningEffort.isEmpty()) {
            obj.put("reasoning_effort", reasoningEffort);
        }
        if (enableGpuPrefill != null) {
            obj.put("enable_gpu_prefill", enableGpuPrefill.booleanValue());
        }
        return obj.toString();
    }
}
