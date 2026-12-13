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
        this.messagesJson = messagesJson;
        this.imagePacket = imagePacket;
        this.resetConversation = resetConversation;
        this.contextLen = contextLen;
        this.maxTokens = maxTokens;
        this.toolPlan = toolPlan;
        this.trimLowMemory = trimLowMemory;
        this.enableThinking = enableThinking;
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
        return obj.toString();
    }
}
