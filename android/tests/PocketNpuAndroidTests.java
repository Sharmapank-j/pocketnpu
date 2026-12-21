package com.pocketnpu.tests;

import com.pocketnpu.engine.BundleInspectResult;
import com.pocketnpu.engine.BundleSource;
import com.pocketnpu.engine.BundleSpec;
import com.pocketnpu.engine.EngineTurnResult;
import com.pocketnpu.engine.LocalOpenAiServer;
import com.pocketnpu.engine.MtpPolicy;
import com.pocketnpu.engine.OperatingProfile;

import org.json.JSONObject;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;

/** Regression & separation tests for {@code com.pocketnpu.engine} and APK architecture. */
public final class PocketNpuAndroidTests {
    public static void main(String[] args) throws Exception {
        boolean hostOnly = args.length > 0 && "--host".equals(args[0]);
        if (hostOnly) {
            testEngineHasNoAppImports();
        }
        testProfileAndMtpParsing();
        testApiKeyGeneration();
        if (!hostOnly) {
            testMultiComponentRoleInferenceAndPersistence();
            testBundleInspectAndTurnTelemetryParsing();
        } else {
            BundleSource mm = BundleSource.fromFilePath("/models/mmproj-F32.gguf", "mmproj-F32.gguf", 200);
            BundleSource mmMistral = BundleSource.fromFilePath("/models/mmproj-Ministral-3-3B-Instruct-2512-F16.gguf", "mmproj-Ministral-3-3B-Instruct-2512-F16.gguf", 400);
            BundleSource mtp = BundleSource.fromFilePath("/models/mtp-Qwen4-35B-A3B-Q8_0.gguf", "mtp-Qwen4-35B-A3B-Q8_0.gguf", 300);
            BundleSource ple = BundleSource.fromFilePath("/models/ple-qwen4.gguf", "ple-qwen4.gguf", 350);
            BundleSource exp = BundleSource.fromFilePath("/models/experts.pnpu-exp", "experts.pnpu-exp", 900);
            BundleSource shard1 = BundleSource.fromFilePath("/models/model-00001-of-00008.gguf", "model-00001-of-00008.gguf", 100);
            BundleSource shard4 = BundleSource.fromFilePath("/models/model-00004-of-00008.gguf", "model-00004-of-00008.gguf", 100);
            BundleSource simple = BundleSource.fromFilePath("/models/simple-llama-q4_k.gguf", "simple-llama-q4_k.gguf", 100);
            assert mm.roleHint == BundleSource.RoleHint.MMPROJ : "mmproj mismatch";
            assert mmMistral.roleHint == BundleSource.RoleHint.MMPROJ : "mistral mmproj mismatch";
            assert mtp.roleHint == BundleSource.RoleHint.MTP : "mtp mismatch";
            assert ple.roleHint == BundleSource.RoleHint.PLE : "ple mismatch";
            assert exp.roleHint == BundleSource.RoleHint.EXP_STORE : "exp-store mismatch";
            assert shard1.roleHint == BundleSource.RoleHint.AUTO : "shard 1 should be AUTO";
            assert shard4.roleHint == BundleSource.RoleHint.SHARD : "shard 4 should be SHARD";
            assert simple.roleHint == BundleSource.RoleHint.AUTO : "substring 'ple' must not misclassify";
        }
        System.out.println("PocketNpuAndroidTests (" + (hostOnly ? "host" : "art") + "): passed.");
    }

    private static void testEngineHasNoAppImports() throws Exception {
        Path engineDir = Paths.get("android/engine/src/main/java/com/pocketnpu/engine");
        assert Files.isDirectory(engineDir) : "Missing engine source directory";
        try (var stream = Files.walk(engineDir)) {
            for (Path p : (Iterable<Path>) stream.filter(f -> f.toString().endsWith(".java"))::iterator) {
                String src = Files.readString(p);
                assert !src.contains("com.pocketnpu.app") : "Circular dependency in " + p;
                assert !src.contains("android.widget.") : "UI widget leaked into engine " + p;
            }
        }
    }

    private static void testProfileAndMtpParsing() {
        assert OperatingProfile.fromWire("low-ram") == OperatingProfile.LOW_RAM;
        assert OperatingProfile.fromWire("ultra-low-ram") == OperatingProfile.ULTRA_LOW_RAM;
        assert OperatingProfile.fromWire("unknown") == OperatingProfile.BALANCED;
        assert MtpPolicy.fromWire("enable") == MtpPolicy.ENABLE;
        assert MtpPolicy.fromWire("disable") == MtpPolicy.DISABLE;
        assert MtpPolicy.fromWire(null) == MtpPolicy.AUTO;
    }

    private static void testMultiComponentRoleInferenceAndPersistence() throws Exception {
        BundleSource s1 = BundleSource.fromFilePath("/models/Qwen4-00001-of-00002.gguf", "Qwen4-00001-of-00002.gguf", 1000);
        BundleSource s2 = BundleSource.fromFilePath("/models/Qwen4-00002-of-00002.gguf", "Qwen4-00002-of-00002.gguf", 500);
        BundleSource mm = BundleSource.fromFilePath("/models/mmproj-F32.gguf", "mmproj-F32.gguf", 200);
        BundleSource mtp = BundleSource.fromFilePath("/models/mtp-Qwen4-35B-A3B-Q8_0.gguf", "mtp-Qwen4-35B-A3B-Q8_0.gguf", 300);
        BundleSource exp = BundleSource.fromFilePath("/models/experts.pnpu-exp", "experts.pnpu-exp", 900);

        assert s1.roleHint == BundleSource.RoleHint.AUTO;
        assert s2.roleHint == BundleSource.RoleHint.SHARD;
        assert mm.roleHint == BundleSource.RoleHint.MMPROJ;
        assert mtp.roleHint == BundleSource.RoleHint.MTP;
        assert exp.roleHint == BundleSource.RoleHint.EXP_STORE;

        BundleSpec spec = new BundleSpec(
            "test:qwen4", "Qwen4 Bundle", Arrays.asList(s1, s2, mm, mtp, exp),
            OperatingProfile.LOW_RAM, MtpPolicy.AUTO, "/cache", "q8_0", 2048, false, true);
        JSONObject persisted = spec.toPersistentJson();
        BundleSpec decoded = BundleSpec.fromPersistentJson(persisted);
        assert decoded.sources.size() == 5;
        assert decoded.profile == OperatingProfile.LOW_RAM;
        assert decoded.sources.get(2).roleHint == BundleSource.RoleHint.MMPROJ;
    }

    private static void testBundleInspectAndTurnTelemetryParsing() {
        BundleInspectResult err = BundleInspectResult.fromJson("{\"error\":\"mmproj standalone\"}");
        assert err.hasError() && err.error.contains("mmproj");

        String okJson = "{\"bundle\":{\"primary_arch\":\"qwen4exp\",\"model_name\":\"Qwen4-35B\","
            + "\"total_tensors_indexed\":303,\"total_weight_bytes\":8596814592,\"is_sharded\":true,"
            + "\"split_count\":2,\"has_ple_table\":true,\"has_mmproj\":true,\"has_embedded_mtp\":true,"
            + "\"has_external_mtp\":false,\"redundant_external_mtp\":false,\"live_streaming_warnings\":[],"
            + "\"components\":[{\"role\":\"main_primary\",\"source_id\":\"s1\",\"arch\":\"qwen4exp\","
            + "\"component_kind\":\"split_shard\",\"tensor_count\":302,\"file_bytes\":1024,\"exact_weights_bytes\":1000,"
            + "\"is_lazy_optional\":false,\"discovery_note\":\"explicit\",\"storage\":{\"kind\":\"InternalFlash\","
            + "\"est_seq_mb_s\":480.0,\"est_rand_latency_us\":180.0,\"suitable_for_live_weights\":true,"
            + "\"is_remote\":false,\"filesystem\":\"f2fs\"}}]},"
            + "\"schedule\":{\"profile\":\"LowRam\",\"memory_mode\":\"FullOutOfCore\","
            + "\"expert_cache_budget_bytes\":314572800,\"staging_arena_bytes\":8388608,\"max_context_len\":256,"
            + "\"kv_dtype\":\"Q8_0\",\"prefill_threads\":6,\"decode_threads\":2,\"io_threads\":1,"
            + "\"enable_prefetch\":true,\"allow_gpu\":false,\"allow_npu\":false,\"mtp_recommended\":false,"
            + "\"mtp_reason\":\"MTP disabled on 6 GiB\",\"thermal_regime\":\"Normal\",\"notes\":[]}}";
        BundleInspectResult ok = BundleInspectResult.fromJson(okJson);
        assert !ok.hasError();
        assert "qwen4exp".equals(ok.primaryArch);
        assert ok.hasMmproj && ok.hasPleTable;
        assert "FullOutOfCore".equals(ok.memoryMode);

        EngineTurnResult turn = EngineTurnResult.fromNativePayload(
            "{\"report\":{\"text\":\"Paris\",\"stop_reason\":\"eos\",\"arch\":\"qwen4exp\","
            + "\"prompt_tokens\":30,\"generated_tokens\":12,\"reused_prompt_tokens\":0,"
            + "\"context_capacity\":256,\"ttft_ms\":3380.0,\"prefill_tok_per_sec\":8.95,\"decode_tok_per_sec\":1.73},"
            + "\"bundle_telemetry\":{\"profile\":\"low-ram\",\"memory_mode\":\"FullOutOfCore\","
            + "\"mmproj_fallback_note\":null,\"mtp_disabled_reason\":null,"
            + "\"tensor_store\":{\"expert_requests\":654,\"expert_cache_hits\":516,\"storage_bytes_read\":307888128}}}");
        assert !turn.hasError();
        assert "Paris".equals(turn.text);
        assert turn.decodeTps > 1.7;
        assert turn.expertHitPercent() > 78.0;
        assert turn.mmprojFallbackNote.isEmpty();
        assert turn.mtpDisabledReason.isEmpty();
        assert turn.stripeBytes == 0 && turn.stripeSetupMs == 0 && turn.thermalThrottleEvents == 0;
        EngineTurnResult grouped = EngineTurnResult.fromNativePayload(
            "{\"report\":{\"stripe_bytes\":1030198272,\"stripe_setup_ms\":951.5,\"thermal_throttle_events\":2}}");
        assert !grouped.hasError();
        assert grouped.stripeBytes == 1030198272L && grouped.stripeSetupMs == 951.5;
        assert grouped.thermalThrottleEvents == 2;

        BundleInspectResult nullSched = BundleInspectResult.fromJson(
            "{\"bundle\":{\"primary_arch\":\"qwen2\",\"model_name\":null,\"total_tensors_indexed\":10,"
            + "\"total_weight_bytes\":1000,\"components\":[]},"
            + "\"schedule\":{\"mtp_reason\":null,\"kv_dtype\":null,\"thermal_regime\":null}}");
        assert !nullSched.hasError();
        assert "Model".equals(nullSched.modelName);
        assert nullSched.mtpReason.isEmpty() && nullSched.kvDtype.isEmpty();
        assert "Normal".equals(nullSched.thermalRegime);
    }

    private static void testApiKeyGeneration() {
        String k1 = LocalOpenAiServer.generateApiKey();
        String k2 = LocalOpenAiServer.generateApiKey();
        assert k1.startsWith("pnpu_") && k1.length() >= 48;
        assert !k1.equals(k2);
    }
}
