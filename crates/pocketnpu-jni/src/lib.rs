//! Android JNI bindings for PocketNPU.
//!
//! Exposes single-probe hardware profiling, GGUF header inspection (via file path or Android SAF fd),
//! Phase 2 compute/bandwidth microbenchmarks with cached scheduler calibration, and memory/cluster
//! execution planning to Android apps without external JNI crate dependencies.

use std::fmt::Write as _;
use std::os::raw::{c_char, c_double, c_int, c_void};
use std::panic::catch_unwind;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use pocketnpu_core::bench::{
    format_bench_text, format_quant_bench_text, run_benchmarks, run_quant_benchmarks, BenchConfig,
    BenchmarkReport, QuantBenchmarkReport,
};
use pocketnpu_core::bundle::BundleInputSpec;
use pocketnpu_core::gguf::read_gguf_meta;
#[cfg(unix)]
use pocketnpu_core::loader::verify_loader_on_fd;
use pocketnpu_core::loader::{
    format_loader_text, verify_loader_on_path, verify_loader_synthetic, LoaderVerificationReport,
    MappedGgufFile, MemoryGatePolicy,
};
use pocketnpu_core::memory::{KvCacheDtype, ModelBudgetInput, ModelFitAssessment};
use pocketnpu_core::mtp::MtpPolicy;
use pocketnpu_core::pool::ClusterPool;
use pocketnpu_core::quant::QuantType;
use pocketnpu_core::runner::{
    format_generation_summary, generate_from_mapped, run_synthetic_generation_selftest,
    GenerationConfig, GenerationResult,
};
use pocketnpu_core::runtime::{BundleInferenceSession, BundleSessionConfig};
use pocketnpu_core::sampler::SamplingParams;
use pocketnpu_core::scheduler::{ClusterExecutionPlan, OperatingProfile};
use pocketnpu_core::transformer::{
    format_mapped_probe_text, format_transformer_report, probe_mapped_gguf_transformer,
    run_transformer_parity_suite, MappedTransformerProbe, TransformerVerificationReport,
};
use pocketnpu_hw::report;
use pocketnpu_hw::HardwareProfile;
use pocketnpu_vulkan::{
    format_vulkan_report, run_vulkan_benchmarks_and_calibrate, VulkanBenchReport,
};
use serde::{Deserialize, Serialize};

pub mod c_api;
#[cfg(target_os = "android")]
mod chat;

/// Classify a center-cropped 224x224 sRGB photo.
/// # Safety
/// The VM supplies a valid JNI environment and a live byte-array reference.
#[cfg(target_os = "android")]
#[no_mangle]
pub unsafe extern "system" fn Java_com_pocketnpu_engine_PocketNpuNative_describeImage(
    env: JniEnv,
    _class: JClass,
    pixels: JObject,
) -> JString {
    if pixels.is_null() {
        return std::ptr::null_mut();
    }
    // GetArrayLength and GetByteArrayRegion from the JNI function table.
    let len: unsafe extern "system" fn(JniEnv, JObject) -> i32 =
        std::mem::transmute(jni_fn(env, 171));
    let region: unsafe extern "system" fn(JniEnv, JObject, i32, i32, *mut u8) =
        std::mem::transmute(jni_fn(env, 200));
    let n = len(env, pixels);
    if n != 224 * 224 * 3 {
        return std::ptr::null_mut();
    }
    let mut rgb = vec![0; n as usize];
    region(env, pixels, 0, n, rgb.as_mut_ptr());
    if clear_pending_jni_exception(env) {
        return std::ptr::null_mut();
    }
    match std::panic::catch_unwind(|| pocketnpu_core::vision::image_context(&rgb)) {
        Ok(Ok(text)) => rust_to_jstring(env, &text),
        _ => std::ptr::null_mut(),
    }
}

/// Raw JNIEnv pointer (`const struct JNINativeInterface**`).
pub type JniEnv = *mut *const *const c_void;
pub type JObject = *mut c_void;
pub type JClass = *mut c_void;
pub type JMethodID = *mut c_void;
pub type JString = *mut c_void;
pub type JBoolean = u8;

#[repr(C)]
union JValue {
    l: JObject,
    _pad: u64,
}

// Verified against Android NDK 27 `jni.h` via struct JNINativeInterface order.
const JNI_IDX_EXCEPTION_CLEAR: usize = 17;
const JNI_IDX_DELETE_LOCAL_REF: usize = 23;
const JNI_IDX_GET_OBJECT_CLASS: usize = 31;
const JNI_IDX_GET_METHOD_ID: usize = 33;
const JNI_IDX_CALL_VOID_METHOD_A: usize = 63;
const JNI_IDX_NEW_STRING: usize = 163;
const JNI_IDX_GET_STRING_LENGTH: usize = 164;
const JNI_IDX_GET_STRING_CHARS: usize = 165;
const JNI_IDX_RELEASE_STRING_CHARS: usize = 166;
const JNI_IDX_EXCEPTION_CHECK: usize = 228;

type ExceptionClearFn = unsafe extern "C" fn(JniEnv);
type ExceptionCheckFn = unsafe extern "C" fn(JniEnv) -> JBoolean;
type DeleteLocalRefFn = unsafe extern "C" fn(JniEnv, JObject);
type GetObjectClassFn = unsafe extern "C" fn(JniEnv, JObject) -> JClass;
type GetMethodIdFn =
    unsafe extern "C" fn(JniEnv, JClass, *const c_char, *const c_char) -> JMethodID;
type CallVoidMethodAFn = unsafe extern "C" fn(JniEnv, JObject, JMethodID, *const JValue);
type NewStringFn = unsafe extern "C" fn(JniEnv, *const u16, c_int) -> JString;
type GetStringLengthFn = unsafe extern "C" fn(JniEnv, JString) -> c_int;
type GetStringCharsFn = unsafe extern "C" fn(JniEnv, JString, *mut JBoolean) -> *const u16;
type ReleaseStringCharsFn = unsafe extern "C" fn(JniEnv, JString, *const u16);

static LAST_BENCH: OnceLock<Mutex<Option<BenchmarkReport>>> = OnceLock::new();

fn last_bench_cell() -> &'static Mutex<Option<BenchmarkReport>> {
    LAST_BENCH.get_or_init(|| Mutex::new(None))
}

#[derive(Serialize)]
struct AppPlanReport {
    source: String,
    model_arch: Option<String>,
    params_billions: f64,
    quant: String,
    context_len: usize,
    kv_dtype: String,
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    exact_weights_bytes: Option<u64>,
    kernel_strategy: String,
    fit: ModelFitAssessment,
    plan: ClusterExecutionPlan,
}

#[derive(Serialize)]
struct HwBundle {
    text: String,
    json_pretty: String,
    profile: HardwareProfile,
}

#[derive(Serialize)]
struct PlanBundle {
    text: String,
    json_pretty: String,
    report: AppPlanReport,
}

#[derive(Serialize)]
struct BenchBundle {
    text: String,
    json_pretty: String,
    report: BenchmarkReport,
}

#[derive(Serialize)]
struct LoaderBundle {
    text: String,
    json_pretty: String,
    source: String,
    report: LoaderVerificationReport,
}

#[derive(Serialize)]
struct QuantBundle {
    text: String,
    json_pretty: String,
    report: QuantBenchmarkReport,
}

#[derive(Serialize)]
struct TransformerBundle {
    text: String,
    json_pretty: String,
    report: TransformerVerificationReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    probe: Option<MappedTransformerProbe>,
}

#[derive(Serialize)]
struct RunGenerateBundle {
    text: String,
    json_pretty: String,
    report: GenerationResult,
}

#[derive(Serialize)]
struct VulkanBundle {
    text: String,
    json_pretty: String,
    report: VulkanBenchReport,
}

unsafe fn jni_fn(env: JniEnv, index: usize) -> *const c_void {
    let table = *env;
    *table.add(index)
}

unsafe fn jstring_to_rust(env: JniEnv, jstr: JString) -> Option<String> {
    if env.is_null() || jstr.is_null() {
        return None;
    }
    let len: GetStringLengthFn = std::mem::transmute(jni_fn(env, JNI_IDX_GET_STRING_LENGTH));
    let get: GetStringCharsFn = std::mem::transmute(jni_fn(env, JNI_IDX_GET_STRING_CHARS));
    let release: ReleaseStringCharsFn =
        std::mem::transmute(jni_fn(env, JNI_IDX_RELEASE_STRING_CHARS));
    let len = len(env, jstr) as usize;
    let ptr = get(env, jstr, std::ptr::null_mut());
    if ptr.is_null() {
        return None;
    }
    let text = String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len));
    release(env, jstr, ptr);
    Some(text)
}

unsafe fn rust_to_jstring(env: JniEnv, text: &str) -> JString {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    let units: Vec<_> = text.encode_utf16().collect();
    let Ok(len) = c_int::try_from(units.len()) else {
        return std::ptr::null_mut();
    };
    let new: NewStringFn = std::mem::transmute(jni_fn(env, JNI_IDX_NEW_STRING));
    new(env, units.as_ptr(), len)
}

/// Core hardware report formatter shared across JNI and host unit tests.
pub fn collect_hw_report(app_files_dir: Option<&str>, as_json: bool) -> String {
    let profile = collect_hw_profile(app_files_dir);
    if as_json {
        report::to_json(&profile)
    } else {
        report::format_text(&profile)
    }
}

/// Single-probe bundle returning human-readable text, pretty JSON, and structured profile together.
pub fn collect_hw_bundle(app_files_dir: Option<&str>) -> Result<String, String> {
    let profile = collect_hw_profile(app_files_dir);
    let text = report::format_text(&profile);
    let json_pretty = report::to_json(&profile);
    let bundle = HwBundle {
        text,
        json_pretty,
        profile,
    };
    serde_json::to_string(&bundle).map_err(|e| format!("Failed to serialize hw bundle: {e}"))
}

/// Execute Phase 2 microbenchmarks, store calibration for subsequent plans, and emit bundle JSON.
pub fn run_bench_bundle(
    warmup_ms: u64,
    measure_ms: u64,
    app_files_dir: Option<&str>,
) -> Result<String, String> {
    let hw = collect_hw_profile(app_files_dir);
    let cfg = BenchConfig {
        run_memcpy: true,
        run_gemv: true,
        run_dotprod: true,
        run_gemm: true,
        warmup_ms: warmup_ms.max(10),
        measure_ms: measure_ms.max(10),
    };
    let result = run_benchmarks(&hw, &cfg);
    if let Ok(mut guard) = last_bench_cell().lock() {
        *guard = Some(result.clone());
    }

    let text = format_bench_text(&result);
    let json_pretty = serde_json::to_string_pretty(&result)
        .map_err(|e| format!("Failed to serialize bench JSON: {e}"))?;
    let bundle = BenchBundle {
        text,
        json_pretty,
        report: result,
    };
    serde_json::to_string(&bundle).map_err(|e| format!("Failed to serialize bench bundle: {e}"))
}

/// Execute Phase 4 quantized kernel numerical parity & `.pnpu-pack` speedup benchmarks.
pub fn run_quant_bench_bundle(
    warmup_ms: u64,
    measure_ms: u64,
    app_files_dir: Option<&str>,
) -> Result<String, String> {
    let hw = collect_hw_profile(app_files_dir);
    let report = run_quant_benchmarks(&hw, warmup_ms.max(5), measure_ms.max(5));
    let text = format_quant_bench_text(&report);
    let json_pretty = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("Failed to serialize quant bench JSON: {e}"))?;
    let bundle = QuantBundle {
        text,
        json_pretty,
        report,
    };
    serde_json::to_string(&bundle).map_err(|e| format!("Failed to serialize quant bundle: {e}"))
}

/// Execute Phase 5 Transformer parity verification (Llama + Qwen2/2.5 + optional real GGUF `blk.0` probe).
pub fn run_transformer_verify_bundle(
    model_path: Option<&str>,
    gguf_fd: Option<i32>,
    kv_arg: &str,
    app_files_dir: Option<&str>,
) -> Result<String, String> {
    let hw = collect_hw_profile(app_files_dir);
    let plan = ClusterExecutionPlan::from_hardware(&hw);
    let pool = (!plan.decode_cores.is_empty()).then(|| ClusterPool::new(&plan.decode_cores));
    let work_dir = app_files_dir
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(Path::new);
    let kv_dtype = KvCacheDtype::parse(kv_arg).unwrap_or(KvCacheDtype::F16);

    let report =
        run_transformer_parity_suite(work_dir, &hw.cpu.isa, &hw.memory, pool.as_ref(), None)
            .map_err(|e| format!("Transformer parity suite failed: {e}"))?;

    let mut text = format_transformer_report(&report);
    let probe: Option<MappedTransformerProbe> = if let Some(fd) = gguf_fd.filter(|&f| f >= 0) {
        #[cfg(unix)]
        {
            let mapped = MappedGgufFile::from_fd(fd, &hw.memory, MemoryGatePolicy::Safe)
                .map_err(|e| format!("Failed to map GGUF fd {fd}: {e}"))?;
            let p = probe_mapped_gguf_transformer(&mapped, None, kv_dtype, 16, pool.as_ref(), None)
                .map_err(|e| format!("Real GGUF Transformer probe failed: {e}"))?;
            text.push('\n');
            text.push_str(&format_mapped_probe_text(&p));
            Some(p)
        }
        #[cfg(not(unix))]
        {
            let _ = fd;
            return Err("File descriptor Transformer probing requires Unix/Android".into());
        }
    } else if let Some(path) = model_path.map(str::trim).filter(|s| !s.is_empty()) {
        let mapped = MappedGgufFile::open(path, &hw.memory, MemoryGatePolicy::Safe)
            .map_err(|e| format!("Failed to map GGUF '{path}': {e}"))?;
        let p = probe_mapped_gguf_transformer(&mapped, None, kv_dtype, 16, pool.as_ref(), None)
            .map_err(|e| format!("Real GGUF Transformer probe failed: {e}"))?;
        text.push('\n');
        text.push_str(&format_mapped_probe_text(&p));
        Some(p)
    } else {
        None
    };

    #[derive(Serialize)]
    struct JsonPrettyView<'a> {
        report: &'a TransformerVerificationReport,
        #[serde(skip_serializing_if = "Option::is_none")]
        probe: Option<&'a MappedTransformerProbe>,
    }

    let json_pretty = serde_json::to_string_pretty(&JsonPrettyView {
        report: &report,
        probe: probe.as_ref(),
    })
    .map_err(|e| format!("Failed to serialize transformer JSON: {e}"))?;

    let bundle = TransformerBundle {
        text,
        json_pretty,
        report,
        probe,
    };
    serde_json::to_string(&bundle)
        .map_err(|e| format!("Failed to serialize transformer bundle: {e}"))
}

/// Execute Phase 7 live Vulkan 1.1 compute verification and CPU-vs-Vulkan crossover calibration.
pub fn run_vulkan_bench_bundle() -> Result<String, String> {
    let report = run_vulkan_benchmarks_and_calibrate();
    let text = format_vulkan_report(&report);
    let json_pretty = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("Failed to serialize vulkan JSON: {e}"))?;
    let bundle = VulkanBundle {
        text,
        json_pretty,
        report,
    };
    serde_json::to_string(&bundle).map_err(|e| format!("Failed to serialize vulkan bundle: {e}"))
}

/// Execute Phase 6 end-to-end streaming inference and return text + JSON telemetry bundle.
#[allow(clippy::too_many_arguments)]
pub fn run_generate_bundle(
    model_path: Option<&str>,
    gguf_fd: Option<i32>,
    prompt: &str,
    raw_prompt: bool,
    max_tokens: usize,
    context_len: usize,
    kv_arg: &str,
    temperature: f32,
    use_pack: bool,
    app_files_dir: Option<&str>,
) -> Result<String, String> {
    run_generate_bundle_with_callback(
        model_path,
        gguf_fd,
        prompt,
        Vec::new(),
        raw_prompt,
        max_tokens,
        context_len,
        kv_arg,
        temperature,
        use_pack,
        app_files_dir,
        |_| {},
    )
}

/// Execute Phase 6 end-to-end streaming inference with live `on_piece` callbacks.
#[allow(clippy::too_many_arguments)]
pub fn run_generate_bundle_with_callback<F>(
    model_path: Option<&str>,
    gguf_fd: Option<i32>,
    prompt: &str,
    chat_messages: Vec<pocketnpu_core::tokenizer::ChatMessage>,
    raw_prompt: bool,
    max_tokens: usize,
    context_len: usize,
    kv_arg: &str,
    temperature: f32,
    use_pack: bool,
    app_files_dir: Option<&str>,
    mut on_piece: F,
) -> Result<String, String>
where
    F: FnMut(&str),
{
    let hw = collect_hw_profile(app_files_dir);
    let cached_bench = last_bench_cell().lock().ok().and_then(|g| g.clone());
    let plan = ClusterExecutionPlan::from_hardware_calibrated(&hw, cached_bench.as_ref());
    let work_dir = app_files_dir
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(Path::new);
    let kv_dtype = KvCacheDtype::parse(kv_arg).unwrap_or(KvCacheDtype::F16);

    // C ABI callers can pass NaN or infinity directly.  Treat non-finite values
    // like a zero temperature so they cannot poison softmax sampling.
    let sampling = if temperature.is_finite() && temperature > 0.0 {
        SamplingParams {
            temperature,
            ..SamplingParams::default()
        }
    } else {
        SamplingParams::greedy()
    };
    let clean_prompt = if prompt.trim().is_empty() {
        if model_path.is_none() && gguf_fd.is_none() {
            "hello pocket".to_string()
        } else {
            "Hello! Briefly introduce yourself.".to_string()
        }
    } else {
        prompt.to_string()
    };

    let is_synthetic =
        gguf_fd.is_none_or(|f| f < 0) && model_path.is_none_or(|p| p.trim().is_empty());
    let gen_cfg = GenerationConfig {
        prompt: clean_prompt,
        system: None,
        chat_messages,
        raw_prompt: raw_prompt || is_synthetic,
        max_tokens: max_tokens.clamp(1, 512),
        context_len: context_len.clamp(8, 32768),
        kv_dtype,
        sampling,
        show_special: false,
    };

    let report = if let Some(fd) = gguf_fd.filter(|&f| f >= 0) {
        #[cfg(unix)]
        {
            let mapped = MappedGgufFile::from_fd(fd, &hw.memory, MemoryGatePolicy::Safe)
                .map_err(|e| format!("Failed to map GGUF fd {fd}: {e}"))?;
            let tok_data = mapped
                .tokenizer_data()
                .map_err(|e| format!("Failed to read GGUF tokenizer from fd {fd}: {e}"))?;
            generate_from_mapped(&mapped, None, &tok_data, &plan, &hw, &gen_cfg, |p| {
                on_piece(p)
            })
            .map_err(|e| format!("Generation failed: {e}"))?
        }
        #[cfg(not(unix))]
        {
            let _ = fd;
            return Err("File descriptor generation requires Unix/Android".into());
        }
    } else if let Some(path) = model_path.map(str::trim).filter(|s| !s.is_empty()) {
        let mapped = MappedGgufFile::open(path, &hw.memory, MemoryGatePolicy::Safe)
            .map_err(|e| format!("Failed to map GGUF '{path}': {e}"))?;
        let tok_data = mapped
            .tokenizer_data()
            .map_err(|e| format!("Failed to read GGUF tokenizer '{path}': {e}"))?;
        let auto_pack = format!("{path}.pnpu-pack");
        let packed = if use_pack && Path::new(&auto_pack).exists() {
            pocketnpu_core::pack::MappedPnpuPack::open(
                &auto_pack,
                &hw.memory,
                MemoryGatePolicy::Safe,
            )
            .ok()
        } else {
            None
        };
        generate_from_mapped(
            &mapped,
            packed.as_ref(),
            &tok_data,
            &plan,
            &hw,
            &gen_cfg,
            |p| on_piece(p),
        )
        .map_err(|e| format!("Generation failed: {e}"))?
    } else {
        run_synthetic_generation_selftest(work_dir, &hw, use_pack, &gen_cfg, |p| on_piece(p))
            .map_err(|e| format!("Synthetic generation self-test failed: {e}"))?
    };

    let summary = format_generation_summary(&report);
    let text = if report.text.is_empty() {
        format!("<empty output>\n\n{summary}")
    } else {
        format!("{}\n\n{summary}", report.text)
    };
    let json_pretty = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("Failed to serialize generation JSON: {e}"))?;
    let bundle = RunGenerateBundle {
        text,
        json_pretty,
        report,
    };
    serde_json::to_string(&bundle).map_err(|e| format!("Failed to serialize generate bundle: {e}"))
}

fn collect_hw_profile(app_files_dir: Option<&str>) -> HardwareProfile {
    match app_files_dir.filter(|s| !s.trim().is_empty()) {
        Some(dir) => HardwareProfile::collect_with_storage_paths(&[dir]),
        None => HardwareProfile::collect(),
    }
}

/// Core plan evaluator returning both text and structured report in a single pass.
#[allow(clippy::too_many_arguments)]
fn compute_plan_both(
    params_b_arg: f64,
    quant_arg: &str,
    ctx_arg: usize,
    kv_arg: &str,
    layers_arg: usize,
    kv_heads_arg: usize,
    head_dim_arg: usize,
    model_path: Option<&str>,
    gguf_fd: Option<i32>,
    app_files_dir: Option<&str>,
) -> Result<(String, AppPlanReport), String> {
    let mut model_arch = None;
    let mut params_b = if params_b_arg > 0.0 {
        params_b_arg
    } else {
        1.54
    };
    let mut quant = QuantType::parse(quant_arg)
        .ok_or_else(|| format!("Unsupported quantization format: '{quant_arg}'"))?;
    let mut layers = layers_arg.max(1);
    let mut kv_heads = kv_heads_arg.max(1);
    let mut head_dim = head_dim_arg.max(1);
    let mut exact_weights_bytes = None;

    let (source, gguf_meta) = if let Some(fd) = gguf_fd.filter(|&fd| fd >= 0) {
        #[cfg(unix)]
        {
            let meta = pocketnpu_core::gguf::read_gguf_meta_fd(fd)
                .map_err(|e| format!("Failed to read GGUF header from fd {fd}: {e}"))?;
            (format!("android_fd:{fd}"), Some(meta))
        }
        #[cfg(not(unix))]
        {
            let _ = fd;
            return Err("File descriptor GGUF reading is only supported on Unix/Android".into());
        }
    } else if let Some(path) = model_path.map(str::trim).filter(|s| !s.is_empty()) {
        let meta =
            read_gguf_meta(path).map_err(|e| format!("Failed to read GGUF '{path}': {e}"))?;
        (path.to_string(), Some(meta))
    } else {
        ("manual".to_string(), None)
    };

    if let Some(meta) = gguf_meta {
        meta.validate_llm_support()
            .map_err(|e| format!("Incompatible GGUF '{source}': {e}"))?;
        model_arch = Some(meta.arch);
        if meta.total_params > 0 {
            params_b = meta.total_params as f64 / 1_000_000_000.0;
        }
        quant = meta.quant_type;
        layers = meta.n_layers.max(1);
        kv_heads = meta.kv_heads.max(1);
        head_dim = meta.head_dim.max(1);
        exact_weights_bytes = meta.exact_weights_bytes;
    }

    let kv_dtype = KvCacheDtype::parse(kv_arg)
        .ok_or_else(|| format!("Unsupported KV cache format: '{kv_arg}'"))?;
    let context_len = ctx_arg.max(1);

    let hw = collect_hw_profile(app_files_dir);
    let cached_bench = last_bench_cell().lock().ok().and_then(|g| g.clone());

    let input = ModelBudgetInput {
        params_billions: params_b,
        weight_quant: quant,
        num_layers: layers,
        num_kv_heads: kv_heads,
        head_dim,
        context_len,
        kv_dtype,
        exact_weights_bytes,
    };
    let fit = ModelFitAssessment::estimate(&input, &hw.memory);
    let plan = ClusterExecutionPlan::from_hardware_calibrated(&hw, cached_bench.as_ref());
    let strategy = format!("{:?}", quant.v1_kernel_strategy(&hw.cpu.isa));

    let mut out = String::new();
    let _ = writeln!(out, "=== PocketNPU Execution & Memory Plan ===");
    let _ = writeln!(
        out,
        "Source: {} | Arch: {}",
        source,
        model_arch.as_deref().unwrap_or("preset/manual")
    );
    let _ = writeln!(
        out,
        "Model: {:.2}B {} | ctx={} | KV={} (layers={}, kv_heads={}, head_dim={})",
        params_b,
        quant.as_str(),
        context_len,
        kv_dtype.as_str(),
        layers,
        kv_heads,
        head_dim
    );
    if let Some(exact) = exact_weights_bytes {
        let _ = writeln!(
            out,
            "Weight geometry: exact per-tensor GGUF sum ({:.2} MiB)",
            exact as f64 / (1024.0 * 1024.0)
        );
    }
    let _ = writeln!(out, "Kernel strategy: {}", strategy);
    let _ = writeln!(out, "Weight layout: {:?}", plan.weight_layout);
    let _ = writeln!(
        out,
        "Decode-pinned cores (M=1): {:?} (max_decode_threads={})",
        plan.decode_cores, plan.max_decode_threads
    );
    if let Some(cal) = &plan.calibration_summary {
        let _ = writeln!(out, "Calibration: {cal}");
    }
    if let Some(rec) = &plan.thermal_throttle_recommendation {
        let _ = writeln!(out, "Thermal advisory: {rec}");
    }
    let _ = writeln!(out, "Prefill core weights:");
    for share in &plan.prefill_shares {
        let _ = writeln!(
            out,
            "  core {:>2} [{}]: {:.1}%",
            share.core_id,
            share.role.as_str(),
            share.weight_permille as f64 / 10.0
        );
    }
    let verdict = if !fit.weights_known {
        "UNKNOWN QUANT GEOMETRY (cannot verify safe fit)"
    } else if fit.fits_without_zram_thrash {
        "FITS (no zRAM thrash)"
    } else {
        "EXCEEDS SAFE RAM BUDGET"
    };
    let _ = writeln!(
        out,
        "Memory fit: weights={:.1} MiB + kv={:.1} MiB + scratch={:.1} MiB = {:.1} MiB / safe_budget={:.1} MiB\nVerdict: {}",
        fit.weights_kib as f64 / 1024.0,
        fit.kv_cache_kib as f64 / 1024.0,
        fit.scratch_arena_kib as f64 / 1024.0,
        fit.total_required_kib as f64 / 1024.0,
        fit.device_safe_budget_kib as f64 / 1024.0,
        verdict
    );

    let report = AppPlanReport {
        source,
        model_arch,
        params_billions: params_b,
        quant: quant.as_str().to_string(),
        context_len,
        kv_dtype: kv_dtype.as_str().to_string(),
        num_layers: layers,
        num_kv_heads: kv_heads,
        head_dim,
        exact_weights_bytes,
        kernel_strategy: strategy,
        fit,
        plan,
    };

    Ok((out, report))
}

/// Core plan formatter shared across JNI and host unit tests.
#[allow(clippy::too_many_arguments)]
pub fn compute_plan_report(
    params_b_arg: f64,
    quant_arg: &str,
    ctx_arg: usize,
    kv_arg: &str,
    layers_arg: usize,
    kv_heads_arg: usize,
    head_dim_arg: usize,
    model_path: Option<&str>,
    gguf_fd: Option<i32>,
    app_files_dir: Option<&str>,
    as_json: bool,
) -> Result<String, String> {
    let (text, report) = compute_plan_both(
        params_b_arg,
        quant_arg,
        ctx_arg,
        kv_arg,
        layers_arg,
        kv_heads_arg,
        head_dim_arg,
        model_path,
        gguf_fd,
        app_files_dir,
    )?;
    if as_json {
        serde_json::to_string_pretty(&report)
            .map_err(|e| format!("Failed to serialize plan JSON: {e}"))
    } else {
        Ok(text)
    }
}

/// Single-probe bundle returning text, pretty JSON, and structured plan report together.
#[allow(clippy::too_many_arguments)]
pub fn compute_plan_bundle(
    params_b_arg: f64,
    quant_arg: &str,
    ctx_arg: usize,
    kv_arg: &str,
    layers_arg: usize,
    kv_heads_arg: usize,
    head_dim_arg: usize,
    model_path: Option<&str>,
    gguf_fd: Option<i32>,
    app_files_dir: Option<&str>,
) -> Result<String, String> {
    let (text, report) = compute_plan_both(
        params_b_arg,
        quant_arg,
        ctx_arg,
        kv_arg,
        layers_arg,
        kv_heads_arg,
        head_dim_arg,
        model_path,
        gguf_fd,
        app_files_dir,
    )?;
    let json_pretty = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("Failed to serialize plan JSON: {e}"))?;
    let bundle = PlanBundle {
        text,
        json_pretty,
        report,
    };
    serde_json::to_string(&bundle).map_err(|e| format!("Failed to serialize plan bundle: {e}"))
}

pub(crate) fn parse_mtp_policy(s: Option<&str>) -> MtpPolicy {
    match s.unwrap_or("auto").trim().to_ascii_lowercase().as_str() {
        "enable" | "on" | "force" => MtpPolicy::ForceEnable,
        "disable" | "off" => MtpPolicy::ForceDisable,
        _ => MtpPolicy::Auto,
    }
}

#[derive(Deserialize)]
#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) struct JniFdEntry {
    pub name: String,
    pub fd: c_int,
}

#[derive(Deserialize)]
pub(crate) struct JniBundleSpec {
    #[serde(default)]
    pub fds: Vec<JniFdEntry>,
    #[serde(default)]
    pub paths: Vec<String>,
    #[serde(default)]
    pub mmproj_path: Option<String>,
    #[serde(default)]
    pub mtp_path: Option<String>,
    #[serde(default)]
    pub ple_path: Option<String>,
    #[serde(default)]
    pub exp_store_path: Option<String>,
    #[serde(default)]
    pub cache_dir: Option<String>,
    #[serde(default)]
    pub discover_siblings: bool,
    #[serde(default)]
    pub offline_only: bool,
    #[serde(default)]
    pub mtp_policy: Option<String>,
    #[serde(default)]
    pub context_len: Option<usize>,
    #[serde(default)]
    pub kv_dtype: Option<String>,
    #[serde(default)]
    pub allow_remote_streaming: Option<bool>,
}

/// Convert JSON multi-component bundle descriptor into a validated [`BundleSessionConfig`].
pub(crate) fn bundle_config_from_json(
    bundle_spec_json: &str,
    profile_str: Option<&str>,
    files_dir: Option<&str>,
) -> Result<BundleSessionConfig, String> {
    let parsed: JniBundleSpec = serde_json::from_str(bundle_spec_json)
        .map_err(|e| format!("Invalid bundle descriptor JSON: {e}"))?;
    if parsed.fds.is_empty()
        && parsed.paths.is_empty()
        && parsed.mmproj_path.is_none()
        && parsed.mtp_path.is_none()
        && parsed.ple_path.is_none()
    {
        return Err("Select at least one GGUF model file or component".into());
    }
    let profile = profile_str
        .and_then(OperatingProfile::parse)
        .unwrap_or(OperatingProfile::Balanced);
    let cache_dir = parsed
        .cache_dir
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or_else(|| files_dir.map(|d| PathBuf::from(d).join("pnpu_cache")));
    let kv_dtype_override = match parsed.kv_dtype.as_deref() {
        Some(raw) if !raw.trim().is_empty() => Some(
            KvCacheDtype::parse(raw)
                .ok_or_else(|| format!("Unsupported KV cache dtype '{raw}'"))?,
        ),
        _ => None,
    };
    #[cfg(not(unix))]
    if !parsed.fds.is_empty() {
        return Err("Unix file descriptors are only supported on Unix/Android targets".into());
    }
    let discover_siblings =
        parsed.discover_siblings || (!parsed.paths.is_empty() && parsed.fds.is_empty());
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut spec = BundleInputSpec {
        model_inputs: parsed.paths,
        mmproj_input: parsed.mmproj_path.filter(|s| !s.trim().is_empty()),
        mtp_input: parsed.mtp_path.filter(|s| !s.trim().is_empty()),
        ple_input: parsed.ple_path.filter(|s| !s.trim().is_empty()),
        cache_dir,
        discover_siblings,
        offline_only: parsed.offline_only || profile == OperatingProfile::OfflineOnly,
        ..Default::default()
    };
    #[cfg(unix)]
    {
        spec.unix_fds = parsed.fds.into_iter().map(|e| (e.name, e.fd)).collect();
    }
    Ok(BundleSessionConfig {
        spec,
        profile,
        mtp_policy: parse_mtp_policy(parsed.mtp_policy.as_deref()),
        exp_store_path: parsed
            .exp_store_path
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from),
        context_len_override: parsed.context_len.filter(|&c| c >= 16),
        kv_dtype_override,
        allow_remote_streaming: parsed.allow_remote_streaming,
        allow_mmproj_text_fallback: true,
        ..Default::default()
    })
}

/// Inspect, validate, and plan a multi-component GGUF bundle without loading weights into RAM.
pub fn inspect_bundle_report_json(
    bundle_spec_json: &str,
    profile_str: Option<&str>,
    files_dir: Option<&str>,
) -> Result<String, String> {
    let cfg = bundle_config_from_json(bundle_spec_json, profile_str, files_dir)?;
    let hw = collect_hw_profile(files_dir);
    let cached_bench = last_bench_cell().lock().ok().and_then(|g| g.clone());
    let report = BundleInferenceSession::inspect_report(cfg, &hw, cached_bench.as_ref())
        .map_err(|e| e.to_string())?;
    serde_json::to_string(&report)
        .map_err(|e| format!("Failed to serialize bundle inspect JSON: {e}"))
}

/// Inspect and plan a multi-component GGUF bundle via JNI (`com.pocketnpu.engine.PocketNpuNative`).
///
/// # Safety
/// `env` must be a valid JNI interface pointer and `bundle_spec_json` valid UTF-8 JSON.
#[no_mangle]
pub unsafe extern "system" fn Java_com_pocketnpu_engine_PocketNpuNative_inspectBundle(
    env: JniEnv,
    _class: JObject,
    bundle_spec_json: JString,
    profile: JString,
    files_dir: JString,
) -> JString {
    let res = catch_unwind(|| {
        let spec_json = jstring_to_rust(env, bundle_spec_json)
            .ok_or_else(|| "Missing bundle specification JSON".to_string())?;
        let profile_str = jstring_to_rust(env, profile);
        let dir_str = jstring_to_rust(env, files_dir);
        inspect_bundle_report_json(&spec_json, profile_str.as_deref(), dir_str.as_deref())
    });
    let out = match res {
        Ok(Ok(s)) => s,
        Ok(Err(err)) => serde_json::json!({ "error": err }).to_string(),
        Err(_) => "{\"error\":\"native panic in inspectBundle\"}".to_string(),
    };
    rust_to_jstring(env, &out)
}

/// Return PocketNPU version string via JNI.
///
/// # Safety
/// `env` must be a valid JNI interface pointer passed by the ART/Dalvik runtime.
#[no_mangle]
pub unsafe extern "system" fn Java_com_pocketnpu_engine_PocketNpuNative_version(
    env: JniEnv,
    _class: JObject,
) -> JString {
    let text = catch_unwind(|| format!("pocketnpu {}", env!("CARGO_PKG_VERSION")))
        .unwrap_or_else(|_| "pocketnpu (panic)".to_string());
    rust_to_jstring(env, &text)
}

/// Probe device hardware capabilities via JNI and format text or JSON.
///
/// # Safety
/// `env` must be a valid JNI interface pointer and `app_files_dir` a valid Java `String` or null.
#[no_mangle]
pub unsafe extern "system" fn Java_com_pocketnpu_engine_PocketNpuNative_hwReport(
    env: JniEnv,
    _class: JObject,
    app_files_dir: JString,
    as_json: JBoolean,
) -> JString {
    let dir = jstring_to_rust(env, app_files_dir);
    let json = as_json != 0;
    let out = catch_unwind(|| collect_hw_report(dir.as_deref(), json))
        .unwrap_or_else(|_| "{\"error\":\"native panic in hwReport\"}".to_string());
    rust_to_jstring(env, &out)
}

/// Probe hardware once and return combined text + JSON + structured profile bundle.
///
/// # Safety
/// `env` must be a valid JNI interface pointer and `app_files_dir` a valid Java `String` or null.
#[no_mangle]
pub unsafe extern "system" fn Java_com_pocketnpu_engine_PocketNpuNative_hwReportBundle(
    env: JniEnv,
    _class: JObject,
    app_files_dir: JString,
) -> JString {
    let dir = jstring_to_rust(env, app_files_dir);
    let out = match catch_unwind(|| collect_hw_bundle(dir.as_deref())) {
        Ok(Ok(s)) => s,
        Ok(Err(err)) => serde_json::json!({ "error": err }).to_string(),
        Err(_) => "{\"error\":\"native panic in hwReportBundle\"}".to_string(),
    };
    rust_to_jstring(env, &out)
}

/// Execute Phase 2 compute & bandwidth benchmarks via JNI, returning a combined bundle JSON.
///
/// # Safety
/// `env` must be a valid JNI interface pointer and `app_files_dir` a valid Java `String` or null.
#[no_mangle]
pub unsafe extern "system" fn Java_com_pocketnpu_engine_PocketNpuNative_benchBundle(
    env: JniEnv,
    _class: JObject,
    warmup_ms: c_int,
    measure_ms: c_int,
    app_files_dir: JString,
) -> JString {
    let dir = jstring_to_rust(env, app_files_dir);
    let w_ms = if warmup_ms > 0 { warmup_ms as u64 } else { 500 };
    let m_ms = if measure_ms > 0 {
        measure_ms as u64
    } else {
        300
    };
    let out = match catch_unwind(|| run_bench_bundle(w_ms, m_ms, dir.as_deref())) {
        Ok(Ok(s)) => s,
        Ok(Err(err)) => serde_json::json!({ "error": err }).to_string(),
        Err(_) => "{\"error\":\"native panic in benchBundle\"}".to_string(),
    };
    rust_to_jstring(env, &out)
}

/// Execute Phase 4 quantized kernel numerical parity & `.pnpu-pack` benchmark sweep via JNI.
///
/// # Safety
/// `env` must be a valid JNI interface pointer and `app_files_dir` a valid Java `String` or null.
#[no_mangle]
pub unsafe extern "system" fn Java_com_pocketnpu_engine_PocketNpuNative_quantBenchBundle(
    env: JniEnv,
    _class: JObject,
    warmup_ms: c_int,
    measure_ms: c_int,
    app_files_dir: JString,
) -> JString {
    let dir = jstring_to_rust(env, app_files_dir);
    let w_ms = if warmup_ms > 0 { warmup_ms as u64 } else { 150 };
    let m_ms = if measure_ms > 0 {
        measure_ms as u64
    } else {
        150
    };
    let out = match catch_unwind(|| run_quant_bench_bundle(w_ms, m_ms, dir.as_deref())) {
        Ok(Ok(s)) => s,
        Ok(Err(err)) => serde_json::json!({ "error": err }).to_string(),
        Err(_) => "{\"error\":\"native panic in quantBenchBundle\"}".to_string(),
    };
    rust_to_jstring(env, &out)
}

/// Compute memory-fit and big.LITTLE scheduler execution plan via JNI.
///
/// # Safety
/// `env` must be a valid JNI interface pointer, string arguments must be valid `jstring` or null,
/// and when `gguf_fd >= 0` it must refer to an open readable file descriptor owned by the caller.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "system" fn Java_com_pocketnpu_engine_PocketNpuNative_planModel(
    env: JniEnv,
    _class: JObject,
    params_b: c_double,
    quant: JString,
    ctx: c_int,
    kv_dtype: JString,
    layers: c_int,
    kv_heads: c_int,
    head_dim: c_int,
    model_path: JString,
    gguf_fd: c_int,
    app_files_dir: JString,
    as_json: JBoolean,
) -> JString {
    let quant_str = jstring_to_rust(env, quant).unwrap_or_else(|| "Q4_K".to_string());
    let kv_str = jstring_to_rust(env, kv_dtype).unwrap_or_else(|| "F16".to_string());
    let path_opt = jstring_to_rust(env, model_path);
    let dir_opt = jstring_to_rust(env, app_files_dir);
    let fd_opt = if gguf_fd >= 0 { Some(gguf_fd) } else { None };
    let json = as_json != 0;

    let res = catch_unwind(|| {
        compute_plan_report(
            params_b,
            &quant_str,
            ctx.max(1) as usize,
            &kv_str,
            layers.max(1) as usize,
            kv_heads.max(1) as usize,
            head_dim.max(1) as usize,
            path_opt.as_deref(),
            fd_opt,
            dir_opt.as_deref(),
            json,
        )
    });

    let out = match res {
        Ok(Ok(s)) => s,
        Ok(Err(err)) => {
            if json {
                serde_json::json!({ "error": err }).to_string()
            } else {
                format!("Error: {err}")
            }
        }
        Err(_) => {
            if json {
                "{\"error\":\"native panic in planModel\"}".to_string()
            } else {
                "Error: native panic in planModel".to_string()
            }
        }
    };
    rust_to_jstring(env, &out)
}

/// Compute fit/scheduler plan once and return combined text + JSON + structured bundle.
///
/// # Safety
/// `env` must be a valid JNI interface pointer, string arguments must be valid `jstring` or null,
/// and when `gguf_fd >= 0` it must refer to an open readable file descriptor owned by the caller.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "system" fn Java_com_pocketnpu_engine_PocketNpuNative_planModelBundle(
    env: JniEnv,
    _class: JObject,
    params_b: c_double,
    quant: JString,
    ctx: c_int,
    kv_dtype: JString,
    layers: c_int,
    kv_heads: c_int,
    head_dim: c_int,
    model_path: JString,
    gguf_fd: c_int,
    app_files_dir: JString,
) -> JString {
    let quant_str = jstring_to_rust(env, quant).unwrap_or_else(|| "Q4_K".to_string());
    let kv_str = jstring_to_rust(env, kv_dtype).unwrap_or_else(|| "F16".to_string());
    let path_opt = jstring_to_rust(env, model_path);
    let dir_opt = jstring_to_rust(env, app_files_dir);
    let fd_opt = if gguf_fd >= 0 { Some(gguf_fd) } else { None };

    let res = catch_unwind(|| {
        compute_plan_bundle(
            params_b,
            &quant_str,
            ctx.max(1) as usize,
            &kv_str,
            layers.max(1) as usize,
            kv_heads.max(1) as usize,
            head_dim.max(1) as usize,
            path_opt.as_deref(),
            fd_opt,
            dir_opt.as_deref(),
        )
    });

    let out = match res {
        Ok(Ok(s)) => s,
        Ok(Err(err)) => serde_json::json!({ "error": err }).to_string(),
        Err(_) => "{\"error\":\"native panic in planModelBundle\"}".to_string(),
    };
    rust_to_jstring(env, &out)
}

/// Run Phase 3 loader verification (zero-copy `mmap`, 5 sequential loads, checksum parity,
/// `madvise`/`mincore` residency, and fixed `TensorArena` alignment) and return a JSON bundle.
pub fn verify_loader_bundle(
    model_path: Option<&str>,
    gguf_fd: Option<i32>,
    app_files_dir: Option<&str>,
) -> Result<String, String> {
    let hw = collect_hw_profile(app_files_dir);
    let (source, report) = if let Some(fd) = gguf_fd.filter(|&fd| fd >= 0) {
        #[cfg(unix)]
        {
            let r = verify_loader_on_fd(fd, &hw.memory)
                .map_err(|e| format!("Loader fd {fd} verification failed: {e}"))?;
            (format!("android_fd:{fd}"), r)
        }
        #[cfg(not(unix))]
        {
            let _ = fd;
            return Err("File descriptor loader verification requires Unix/Android".into());
        }
    } else if let Some(path) = model_path.map(str::trim).filter(|s| !s.is_empty()) {
        let r = verify_loader_on_path(path, &hw.memory, None)
            .map_err(|e| format!("Loader verification failed for '{path}': {e}"))?;
        (path.to_string(), r)
    } else {
        let temp_dir = app_files_dir
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(Path::new);
        let r = verify_loader_synthetic(temp_dir, &hw.memory, 4 * 1024 * 1024)
            .map_err(|e| format!("Synthetic loader self-test failed: {e}"))?;
        ("synthetic_4mib_gguf_self_test".to_string(), r)
    };

    let text = format_loader_text(&source, &report);
    let json_pretty = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("Failed to serialize loader JSON: {e}"))?;
    let bundle = LoaderBundle {
        text,
        json_pretty,
        source,
        report,
    };
    serde_json::to_string(&bundle).map_err(|e| format!("Failed to serialize loader bundle: {e}"))
}

/// JNI entrypoint for Phase 3 loader, residency & `TensorArena` verification.
///
/// # Safety
/// `env` must be a valid JNI interface pointer, string arguments must be valid `jstring` or null,
/// and when `gguf_fd >= 0` it must refer to an open readable file descriptor owned by the caller.
#[no_mangle]
pub unsafe extern "system" fn Java_com_pocketnpu_engine_PocketNpuNative_verifyLoaderBundle(
    env: JniEnv,
    _class: JObject,
    model_path: JString,
    gguf_fd: c_int,
    app_files_dir: JString,
) -> JString {
    let path_opt = jstring_to_rust(env, model_path);
    let dir_opt = jstring_to_rust(env, app_files_dir);
    let fd_opt = if gguf_fd >= 0 { Some(gguf_fd) } else { None };

    let res =
        catch_unwind(|| verify_loader_bundle(path_opt.as_deref(), fd_opt, dir_opt.as_deref()));

    let out = match res {
        Ok(Ok(s)) => s,
        Ok(Err(err)) => serde_json::json!({ "error": err }).to_string(),
        Err(_) => "{\"error\":\"native panic in verifyLoaderBundle\"}".to_string(),
    };
    rust_to_jstring(env, &out)
}

/// JNI entrypoint for Phase 5 Llama + Qwen2/2.5 Transformer parity & optional real-GGUF `blk.0` probe.
///
/// # Safety
/// `env` must be a valid JNI interface pointer, string arguments must be valid `jstring` or null,
/// and when `gguf_fd >= 0` it must refer to an open readable file descriptor owned by the caller.
#[no_mangle]
pub unsafe extern "system" fn Java_com_pocketnpu_engine_PocketNpuNative_transformerVerifyBundle(
    env: JniEnv,
    _class: JObject,
    model_path: JString,
    gguf_fd: c_int,
    kv_dtype: JString,
    app_files_dir: JString,
) -> JString {
    let path_opt = jstring_to_rust(env, model_path);
    let kv_str = jstring_to_rust(env, kv_dtype).unwrap_or_else(|| "F16".to_string());
    let dir_opt = jstring_to_rust(env, app_files_dir);
    let fd_opt = if gguf_fd >= 0 { Some(gguf_fd) } else { None };

    let res = catch_unwind(|| {
        run_transformer_verify_bundle(path_opt.as_deref(), fd_opt, &kv_str, dir_opt.as_deref())
    });
    let out = match res {
        Ok(Ok(s)) => s,
        Ok(Err(err)) => serde_json::json!({ "error": err }).to_string(),
        Err(_) => "{\"error\":\"native panic in transformerVerifyBundle\"}".to_string(),
    };
    rust_to_jstring(env, &out)
}

/// JNI entrypoint for Phase 6 tokenizer + KV-cached streaming text generation.
///
/// # Safety
/// `env` must be a valid JNI interface pointer, string arguments must be valid `jstring` or null,
/// and when `gguf_fd >= 0` it must refer to an open readable file descriptor owned by the caller.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "system" fn Java_com_pocketnpu_engine_PocketNpuNative_runGenerateBundle(
    env: JniEnv,
    _class: JObject,
    model_path: JString,
    gguf_fd: c_int,
    prompt: JString,
    raw_prompt: JBoolean,
    max_tokens: c_int,
    ctx: c_int,
    kv_dtype: JString,
    temp: c_double,
    use_pack: JBoolean,
    app_files_dir: JString,
) -> JString {
    let path_opt = jstring_to_rust(env, model_path);
    let prompt_str = jstring_to_rust(env, prompt).unwrap_or_default();
    let kv_str = jstring_to_rust(env, kv_dtype).unwrap_or_else(|| "F16".to_string());
    let dir_opt = jstring_to_rust(env, app_files_dir);
    let fd_opt = if gguf_fd >= 0 { Some(gguf_fd) } else { None };
    let res = catch_unwind(|| {
        run_generate_bundle(
            path_opt.as_deref(),
            fd_opt,
            &prompt_str,
            raw_prompt != 0,
            max_tokens.max(1) as usize,
            ctx.max(8) as usize,
            &kv_str,
            temp as f32,
            use_pack != 0,
            dir_opt.as_deref(),
        )
    });
    let out = match res {
        Ok(Ok(s)) => s,
        Ok(Err(err)) => serde_json::json!({ "error": err }).to_string(),
        Err(_) => "{\"error\":\"native panic in runGenerateBundle\"}".to_string(),
    };
    rust_to_jstring(env, &out)
}

unsafe fn clear_pending_jni_exception(env: JniEnv) -> bool {
    if env.is_null() {
        return false;
    }
    let check: ExceptionCheckFn = std::mem::transmute(jni_fn(env, JNI_IDX_EXCEPTION_CHECK));
    if check(env) != 0 {
        let clear: ExceptionClearFn = std::mem::transmute(jni_fn(env, JNI_IDX_EXCEPTION_CLEAR));
        clear(env);
        return true;
    }
    false
}

/// JNI entrypoint for Phase 6 tokenizer + KV-cached streaming text generation with live `TokenCallback`.
///
/// # Safety
/// `env` must be a valid JNI interface pointer, `callback` may be null or implement `onToken(String)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "system" fn Java_com_pocketnpu_engine_PocketNpuNative_runGenerateStreamBundle(
    env: JniEnv,
    _class: JObject,
    model_path: JString,
    gguf_fd: c_int,
    prompt: JString,
    chat_messages_json: JString,
    raw_prompt: JBoolean,
    max_tokens: c_int,
    ctx: c_int,
    kv_dtype: JString,
    temp: c_double,
    use_pack: JBoolean,
    app_files_dir: JString,
    callback: JObject,
) -> JString {
    let path_opt = jstring_to_rust(env, model_path);
    let prompt_str = jstring_to_rust(env, prompt).unwrap_or_default();
    let chat_json = jstring_to_rust(env, chat_messages_json).unwrap_or_default();
    let chat_messages: Vec<pocketnpu_core::tokenizer::ChatMessage> = if !chat_json.trim().is_empty()
    {
        serde_json::from_str(&chat_json).unwrap_or_default()
    } else {
        Vec::new()
    };
    let kv_str = jstring_to_rust(env, kv_dtype).unwrap_or_else(|| "F16".to_string());
    let dir_opt = jstring_to_rust(env, app_files_dir);
    let fd_opt = if gguf_fd >= 0 { Some(gguf_fd) } else { None };

    let mut cb_mid = if !env.is_null() && !callback.is_null() {
        let get_cls: GetObjectClassFn = std::mem::transmute(jni_fn(env, JNI_IDX_GET_OBJECT_CLASS));
        let get_mid: GetMethodIdFn = std::mem::transmute(jni_fn(env, JNI_IDX_GET_METHOD_ID));
        let del_ref: DeleteLocalRefFn = std::mem::transmute(jni_fn(env, JNI_IDX_DELETE_LOCAL_REF));
        let cls = get_cls(env, callback);
        let mid = if !cls.is_null() {
            let m = get_mid(
                env,
                cls,
                c"onToken".as_ptr(),
                c"(Ljava/lang/String;)V".as_ptr(),
            );
            let threw = clear_pending_jni_exception(env);
            del_ref(env, cls);
            if threw {
                std::ptr::null_mut()
            } else {
                m
            }
        } else {
            clear_pending_jni_exception(env);
            std::ptr::null_mut()
        };
        if !mid.is_null() {
            Some(mid)
        } else {
            None
        }
    } else {
        None
    };

    let res = catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_generate_bundle_with_callback(
            path_opt.as_deref(),
            fd_opt,
            &prompt_str,
            chat_messages,
            raw_prompt != 0,
            max_tokens.max(1) as usize,
            ctx.max(8) as usize,
            &kv_str,
            temp as f32,
            use_pack != 0,
            dir_opt.as_deref(),
            |piece| {
                if let Some(mid) = cb_mid {
                    let jpiece = rust_to_jstring(env, piece);
                    if !jpiece.is_null() {
                        let call_void_a: CallVoidMethodAFn =
                            std::mem::transmute(jni_fn(env, JNI_IDX_CALL_VOID_METHOD_A));
                        let del_ref: DeleteLocalRefFn =
                            std::mem::transmute(jni_fn(env, JNI_IDX_DELETE_LOCAL_REF));
                        let arg = JValue { l: jpiece };
                        call_void_a(env, callback, mid, &arg);
                        del_ref(env, jpiece);
                        if clear_pending_jni_exception(env) {
                            cb_mid = None;
                        }
                    } else {
                        clear_pending_jni_exception(env);
                    }
                }
            },
        )
    }));
    let out = match res {
        Ok(Ok(s)) => s,
        Ok(Err(err)) => serde_json::json!({ "error": err }).to_string(),
        Err(_) => "{\"error\":\"native panic in runGenerateStreamBundle\"}".to_string(),
    };
    rust_to_jstring(env, &out)
}

/// JNI entrypoint for Phase 7 live Vulkan compute shader verification and calibration.
///
/// # Safety
/// `env` must be a valid JNI interface pointer.
#[no_mangle]
pub unsafe extern "system" fn Java_com_pocketnpu_engine_PocketNpuNative_vulkanBenchBundle(
    env: JniEnv,
    _class: JObject,
) -> JString {
    let res = catch_unwind(run_vulkan_bench_bundle);
    let out = match res {
        Ok(Ok(s)) => s,
        Ok(Err(err)) => serde_json::json!({ "error": err }).to_string(),
        Err(_) => "{\"error\":\"native panic in vulkanBenchBundle\"}".to_string(),
    };
    rust_to_jstring(env, &out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hw_bench_and_plan_bundles_emit_valid_calibrated_json() {
        let hw_bundle = collect_hw_bundle(None).expect("hw bundle should succeed");
        let hw_val: serde_json::Value = serde_json::from_str(&hw_bundle).expect("valid hw bundle");
        assert!(hw_val.get("text").and_then(|v| v.as_str()).is_some());
        assert!(hw_val.get("profile").and_then(|p| p.get("cpu")).is_some());

        let bench_bundle = run_bench_bundle(10, 15, None).expect("bench bundle should succeed");
        let bench_val: serde_json::Value =
            serde_json::from_str(&bench_bundle).expect("valid bench bundle");
        assert!(bench_val
            .get("report")
            .and_then(|r| r.get("memcpy"))
            .is_some());

        let plan_bundle =
            compute_plan_bundle(1.54, "Q4_K", 4096, "F16", 28, 2, 128, None, None, None)
                .expect("plan bundle should succeed");
        let plan_val: serde_json::Value =
            serde_json::from_str(&plan_bundle).expect("valid plan bundle");
        assert!(plan_val
            .get("report")
            .and_then(|r| r.get("plan"))
            .and_then(|p| p.get("calibration_applied"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false));
    }

    #[test]
    fn loader_bundle_verifies_synthetic_gguf_and_emits_valid_json() {
        let loader_bundle =
            verify_loader_bundle(None, None, None).expect("loader bundle should succeed");
        let val: serde_json::Value =
            serde_json::from_str(&loader_bundle).expect("valid loader bundle");
        assert!(val.get("text").and_then(|v| v.as_str()).is_some());
        assert!(val.get("json_pretty").and_then(|v| v.as_str()).is_some());
        let report = val.get("report").expect("loader report missing");
        assert!(report
            .get("checksums_match_across_5_loads")
            .and_then(|v| v.as_bool())
            .unwrap_or(false));
        assert!(report
            .get("arena_aligned_64")
            .and_then(|v| v.as_bool())
            .unwrap_or(false));
    }

    #[test]
    fn quant_bench_bundle_passes_parity_and_emits_valid_json() {
        let bundle = run_quant_bench_bundle(5, 10, None).expect("quant bundle should succeed");
        let val: serde_json::Value =
            serde_json::from_str(&bundle).expect("valid quant bundle JSON");
        assert!(val.get("text").and_then(|v| v.as_str()).is_some());
        let rep = val.get("report").expect("quant report missing");
        assert!(rep
            .get("all_parity_passed")
            .and_then(|v| v.as_bool())
            .unwrap_or(false));
        assert!(rep
            .get("decode_gemv")
            .and_then(|v| v.as_array())
            .map(|a| !a.is_empty())
            .unwrap_or(false));
    }

    #[test]
    fn transformer_verify_bundle_passes_parity_and_emits_valid_json() {
        let bundle = run_transformer_verify_bundle(None, None, "Q8_0", None)
            .expect("transformer verify bundle should succeed");
        let val: serde_json::Value =
            serde_json::from_str(&bundle).expect("valid transformer bundle JSON");
        assert!(val.get("text").and_then(|v| v.as_str()).is_some());
        let rep = val.get("report").expect("transformer report missing");
        assert!(rep
            .get("all_passed")
            .and_then(|v| v.as_bool())
            .unwrap_or(false));
        assert_eq!(
            rep.get("cases").and_then(|v| v.as_array()).map(|a| a.len()),
            Some(4)
        );
    }

    #[test]
    fn generate_bundle_runs_synthetic_selftest_and_emits_valid_json() {
        let bundle = run_generate_bundle(
            None,
            None,
            "hello pocket",
            true,
            4,
            32,
            "Q8_0",
            0.0,
            true,
            None,
        )
        .expect("run generate bundle should succeed");
        let val: serde_json::Value =
            serde_json::from_str(&bundle).expect("valid generate bundle JSON");
        assert!(val.get("text").and_then(|v| v.as_str()).is_some());
        let rep = val.get("report").expect("generation report missing");
        assert!(rep
            .get("used_pack")
            .and_then(|v| v.as_bool())
            .unwrap_or(false));
        assert!(
            rep.get("generated_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0)
                > 0
        );
    }

    #[test]
    fn inspect_bundle_json_validates_synthetic_gguf_and_plans_schedule() {
        let dir = std::env::temp_dir().join("pnpu_jni_inspect_test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("synth.gguf");
        let (bytes, _) = pocketnpu_core::gguf::build_synthetic_gguf(4096);
        std::fs::write(&path, bytes).expect("write synth gguf");

        let spec = serde_json::json!({
            "paths": [path.to_string_lossy()],
            "discover_siblings": false
        })
        .to_string();
        let raw = inspect_bundle_report_json(&spec, Some("low-ram"), None)
            .expect("inspect bundle report should succeed");
        let val: serde_json::Value = serde_json::from_str(&raw).expect("valid inspect json");
        assert_eq!(
            val.get("bundle")
                .and_then(|b| b.get("primary_arch"))
                .and_then(|v| v.as_str()),
            Some("qwen2")
        );
        assert_eq!(
            val.get("schedule")
                .and_then(|s| s.get("profile"))
                .and_then(|v| v.as_str()),
            Some("LowRam")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
