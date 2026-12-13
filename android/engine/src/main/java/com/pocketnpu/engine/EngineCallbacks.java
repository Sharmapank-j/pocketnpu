package com.pocketnpu.engine;

/** Lifecycle and streaming token observer implemented by App UI / Server consumers. */
public interface EngineCallbacks {
    enum SessionState {
        IDLE,
        INSPECTING,
        LOADING,
        READY,
        GENERATING,
        STOPPING,
        ERROR
    }

    void onSessionState(SessionState state, String message);

    void onBundleInspected(BundleInspectResult inspect);

    void onToken(String piece);

    void onTurnComplete(EngineTurnResult result);

    void onError(String message);
}
