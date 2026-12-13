package com.pocketnpu.engine;

/**
 * Low-level JNI bridge to {@code libpocketnpu_jni.so}.
 * Restricted to {@code com.pocketnpu.engine}; app UI layers interact through {@link PocketNpuEngine}.
 */
public final class PocketNpuNative {
    static {
        System.loadLibrary("pocketnpu_jni");
    }

    private PocketNpuNative() {}

    public interface ChatCallbacks {
        String nextRequest();

        default byte[] nextImagePacket() {
            return null;
        }

        void onReady();

        void onToken(String piece);

        void onResult(String payload);

        boolean isCancelled();
    }

    public static native String version();

    public static native String hwReportBundle(String appFilesDir);

    public static native String quantBenchBundle(int warmupMs, int measureMs, String appFilesDir);

    public static native String vulkanBenchBundle();

    public static native String inspectBundle(
        String bundleSpecJson,
        String operatingProfile,
        String appFilesDir
    );

    public static native String describeImage(byte[] rgb);

    public static native String runChatSession(
        int ggufFd,
        String appFilesDir,
        ChatCallbacks callbacks
    );

    public static native String runBundleChatSession(
        String bundleSpecJson,
        String operatingProfile,
        String appFilesDir,
        ChatCallbacks callbacks
    );
}
