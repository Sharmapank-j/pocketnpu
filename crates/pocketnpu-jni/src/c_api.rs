//! Stable cross-platform C ABI exports matching `include/pocketnpu.h`.

use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_float, c_int, c_void};
use std::panic::catch_unwind;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use pocketnpu_core::backend::BackendRegistry;
use pocketnpu_core::bench::run_quant_benchmarks;
use pocketnpu_core::model_format::inspect_model_format_path;
use pocketnpu_core::runtime::BundleInferenceSession;
use pocketnpu_core::sampler::SamplingParams;
use pocketnpu_core::tokenizer::ChatMessage;
use pocketnpu_hw::HardwareProfile;
use serde::Deserialize;

use crate::{
    bundle_config_from_json, collect_hw_bundle, inspect_bundle_report_json, run_generate_bundle,
    run_vulkan_bench_bundle,
};

static POCKETNPU_VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

thread_local! {
    static LAST_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
}

fn set_last_error(msg: impl Into<String>) {
    let s = msg.into();
    LAST_ERROR.with(|cell| *cell.borrow_mut() = Some(s));
}

fn clear_last_error() {
    LAST_ERROR.with(|cell| *cell.borrow_mut() = None);
}

fn string_to_c_heap(s: String) -> *mut c_char {
    let clean = if s.contains('\0') {
        s.replace('\0', " ")
    } else {
        s
    };
    CString::new(clean)
        .unwrap_or_else(|_| CString::new("{\"error\":\"cstring_encoding\"}").unwrap())
        .into_raw()
}

fn c_str_opt<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(ptr) }.to_str().ok()
}

/// Callback signature matching `pocketnpu_token_cb` in `include/pocketnpu.h`.
pub type PocketNpuTokenCb = Option<unsafe extern "C" fn(*const c_char, *mut c_void) -> c_int>;

/// Opaque session handle exposed to C/C++ and Python callers.
pub struct PocketNpuSession {
    session: Mutex<BundleInferenceSession>,
    cancelled: Arc<AtomicBool>,
}

/// Return static NUL-terminated library version string (must NOT be freed).
#[no_mangle]
pub extern "C" fn pocketnpu_version() -> *const c_char {
    POCKETNPU_VERSION_CSTR.as_ptr() as *const c_char
}

/// Return a heap-allocated copy of the last error string (or NULL if clear).
#[no_mangle]
pub extern "C" fn pocketnpu_last_error_copy() -> *mut c_char {
    LAST_ERROR.with(|cell| match cell.borrow().as_ref() {
        Some(err) => string_to_c_heap(err.clone()),
        None => std::ptr::null_mut(),
    })
}

/// Probe hardware topology, thermal state, and accelerators; return heap JSON (`pocketnpu_free_string`).
#[no_mangle]
pub extern "C" fn pocketnpu_hw_report_json() -> *mut c_char {
    clear_last_error();
    let out = match catch_unwind(|| collect_hw_bundle(None)) {
        Ok(Ok(json)) => json,
        Ok(Err(err)) => {
            set_last_error(&err);
            serde_json::json!({ "error": err }).to_string()
        }
        Err(_) => {
            set_last_error("native panic in pocketnpu_hw_report_json");
            "{\"error\":\"native panic in pocketnpu_hw_report_json\"}".to_string()
        }
    };
    string_to_c_heap(out)
}

/// Discover verified vs probe-only/unsupported compute backends on this host.
#[no_mangle]
pub extern "C" fn pocketnpu_backends_json() -> *mut c_char {
    clear_last_error();
    let out = match catch_unwind(|| {
        let hw = HardwareProfile::collect();
        let reg = BackendRegistry::discover(&hw);
        serde_json::to_string_pretty(&reg).map_err(|e| e.to_string())
    }) {
        Ok(Ok(json)) => json,
        Ok(Err(err)) => {
            set_last_error(&err);
            serde_json::json!({ "error": err }).to_string()
        }
        Err(_) => {
            set_last_error("native panic in pocketnpu_backends_json");
            "{\"error\":\"native panic in pocketnpu_backends_json\"}".to_string()
        }
    };
    string_to_c_heap(out)
}

/// Inspect a model file path or JSON bundle descriptor (`GGUF`, `SafeTensors`, `ONNX`).
///
/// # Safety
/// `config_json_or_path_utf8` must be a valid NUL-terminated UTF-8 string.
#[no_mangle]
pub unsafe extern "C" fn pocketnpu_inspect_model_json(
    config_json_or_path_utf8: *const c_char,
) -> *mut c_char {
    clear_last_error();
    let Some(raw) = c_str_opt(config_json_or_path_utf8).map(str::trim) else {
        let msg = "config_json_or_path_utf8 is NULL or invalid UTF-8";
        set_last_error(msg);
        return string_to_c_heap(serde_json::json!({ "error": msg }).to_string());
    };
    let input = raw.to_string();
    let out = match catch_unwind(move || {
        if input.starts_with('{') {
            let v: serde_json::Value =
                serde_json::from_str(&input).map_err(|e| format!("Invalid JSON: {e}"))?;
            let profile = v.get("profile").and_then(|s| s.as_str());
            inspect_bundle_report_json(&input, profile, None)
        } else if let Ok(fmt) = inspect_model_format_path(&input) {
            if fmt.format == pocketnpu_core::model_format::ModelFormat::Gguf {
                let json = serde_json::json!({ "paths": [input] }).to_string();
                inspect_bundle_report_json(&json, None, None)
            } else {
                serde_json::to_string_pretty(&fmt).map_err(|e| e.to_string())
            }
        } else {
            let json = serde_json::json!({ "paths": [input] }).to_string();
            inspect_bundle_report_json(&json, None, None)
        }
    }) {
        Ok(Ok(json)) => json,
        Ok(Err(err)) => {
            set_last_error(&err);
            serde_json::json!({ "error": err }).to_string()
        }
        Err(_) => {
            set_last_error("native panic in pocketnpu_inspect_model_json");
            "{\"error\":\"native panic in pocketnpu_inspect_model_json\"}".to_string()
        }
    };
    string_to_c_heap(out)
}

/// Run CPU quantized kernel parity and throughput sweep (`quick != 0` uses 150ms passes).
#[no_mangle]
pub extern "C" fn pocketnpu_bench_quant_json(quick: u8) -> *mut c_char {
    clear_last_error();
    let out = match catch_unwind(|| {
        let hw = HardwareProfile::collect();
        let (warmup, measure) = if quick != 0 { (100, 150) } else { (400, 300) };
        let rep = run_quant_benchmarks(&hw, warmup, measure);
        serde_json::to_string_pretty(&rep).map_err(|e| e.to_string())
    }) {
        Ok(Ok(json)) => json,
        Ok(Err(err)) => {
            set_last_error(&err);
            serde_json::json!({ "error": err }).to_string()
        }
        Err(_) => {
            set_last_error("native panic in pocketnpu_bench_quant_json");
            "{\"error\":\"native panic in pocketnpu_bench_quant_json\"}".to_string()
        }
    };
    string_to_c_heap(out)
}

/// Run live Vulkan compute parity & crossover calibration; return heap JSON (`pocketnpu_free_string`).
#[no_mangle]
pub extern "C" fn pocketnpu_bench_vulkan_json() -> *mut c_char {
    clear_last_error();
    let out = match catch_unwind(run_vulkan_bench_bundle) {
        Ok(Ok(json)) => json,
        Ok(Err(err)) => {
            set_last_error(&err);
            serde_json::json!({ "error": err }).to_string()
        }
        Err(_) => "{\"error\":\"native panic in pocketnpu_bench_vulkan_json\"}".to_string(),
    };
    string_to_c_heap(out)
}

/// Run single-shot generation from a GGUF path (or synthetic self-test when NULL/empty); return heap JSON.
///
/// # Safety
/// `gguf_path_utf8` and `prompt_utf8` must be valid NUL-terminated UTF-8 strings or NULL.
#[no_mangle]
pub unsafe extern "C" fn pocketnpu_generate_json(
    gguf_path_utf8: *const c_char,
    prompt_utf8: *const c_char,
    max_tokens: u32,
    context_len: u32,
    temperature: c_float,
) -> *mut c_char {
    clear_last_error();
    let model_opt = c_str_opt(gguf_path_utf8).map(str::to_owned);
    let prompt_str = c_str_opt(prompt_utf8).unwrap_or("").to_string();
    let out = match catch_unwind(move || {
        run_generate_bundle(
            model_opt.as_deref(),
            None,
            &prompt_str,
            false,
            max_tokens.max(1) as usize,
            context_len.max(16) as usize,
            "Q8_0",
            temperature,
            true,
            None,
        )
    }) {
        Ok(Ok(json)) => json,
        Ok(Err(err)) => {
            set_last_error(&err);
            serde_json::json!({ "error": err }).to_string()
        }
        Err(_) => "{\"error\":\"native panic in pocketnpu_generate_json\"}".to_string(),
    };
    string_to_c_heap(out)
}

/// Open a reusable stateful `PocketNpuSession*` from bundle config JSON (`NULL` on error).
///
/// # Safety
/// `config_json_utf8` must be a valid NUL-terminated UTF-8 JSON object string.
#[no_mangle]
pub unsafe extern "C" fn pocketnpu_session_open(
    config_json_utf8: *const c_char,
) -> *mut PocketNpuSession {
    clear_last_error();
    let Some(cfg_str) = c_str_opt(config_json_utf8).map(str::to_owned) else {
        set_last_error("config_json_utf8 is NULL or invalid UTF-8");
        return std::ptr::null_mut();
    };
    let res = catch_unwind(move || -> Result<PocketNpuSession, String> {
        let v: serde_json::Value =
            serde_json::from_str(&cfg_str).map_err(|e| format!("Invalid config JSON: {e}"))?;
        let profile = v.get("profile").and_then(|s| s.as_str());
        let cfg = bundle_config_from_json(&cfg_str, profile, None)?;
        let hw = HardwareProfile::collect();
        let session = BundleInferenceSession::open(cfg, hw, None).map_err(|e| e.to_string())?;
        Ok(PocketNpuSession {
            session: Mutex::new(session),
            cancelled: Arc::new(AtomicBool::new(false)),
        })
    });
    match res {
        Ok(Ok(s)) => Box::into_raw(Box::new(s)),
        Ok(Err(err)) => {
            set_last_error(err);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_last_error("native panic in pocketnpu_session_open");
            std::ptr::null_mut()
        }
    }
}

#[derive(Deserialize, Default)]
struct CSessionGenRequest {
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    raw: Option<bool>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    show_special: Option<bool>,
}

fn run_c_session_turn(
    session: &PocketNpuSession,
    req_str: &str,
    callback: PocketNpuTokenCb,
    user_data: *mut c_void,
) -> Result<String, String> {
    let req: CSessionGenRequest =
        serde_json::from_str(req_str).map_err(|e| format!("Invalid request JSON: {e}"))?;
    let mut sampling = match req.temperature {
        Some(t) if t <= 0.0 => SamplingParams::greedy(),
        Some(t) => SamplingParams {
            temperature: t,
            ..SamplingParams::default()
        },
        None => SamplingParams::greedy(),
    };
    if let Some(k) = req.top_k {
        sampling.top_k = k;
    }
    if let Some(p) = req.top_p {
        sampling.top_p = p;
    }
    if let Some(s) = req.seed {
        sampling.seed = s;
    }
    let prompt_text = req.prompt.unwrap_or_default();
    let raw_mode = req.raw.unwrap_or(false);
    let mut msgs = Vec::new();
    if let Some(sys) = req.system.filter(|s| !s.trim().is_empty()) {
        msgs.push(ChatMessage {
            role: "system".into(),
            content: sys,
        });
    }
    if !raw_mode {
        msgs.push(ChatMessage {
            role: "user".into(),
            content: prompt_text.clone(),
        });
    }
    session.cancelled.store(false, Ordering::SeqCst);
    let cancel_flag = session.cancelled.clone();
    let mut guard = session
        .session
        .lock()
        .map_err(|_| "Session mutex poisoned".to_string())?;
    let rep = guard
        .generate_turn(
            &msgs,
            raw_mode.then_some(prompt_text.as_str()),
            &[],
            req.max_tokens.unwrap_or(64).clamp(1, 4096),
            &sampling,
            req.show_special.unwrap_or(false),
            None,
            |piece| {
                if let Some(cb) = callback {
                    if let Ok(c_piece) = CString::new(piece.replace('\0', " ")) {
                        let rc = unsafe { cb(c_piece.as_ptr(), user_data) };
                        if rc != 0 {
                            cancel_flag.store(true, Ordering::SeqCst);
                        }
                    }
                }
            },
            || session.cancelled.load(Ordering::Relaxed),
        )
        .map_err(|e| e.to_string())?;
    serde_json::to_string_pretty(&rep).map_err(|e| format!("Failed to serialize turn report: {e}"))
}

/// Run a stateful generation turn without streaming callback.
///
/// # Safety
/// `session` must be a valid pointer from `pocketnpu_session_open`; `request_json_utf8` valid UTF-8.
#[no_mangle]
pub unsafe extern "C" fn pocketnpu_session_generate_json(
    session: *mut PocketNpuSession,
    request_json_utf8: *const c_char,
) -> *mut c_char {
    pocketnpu_session_generate_stream(session, request_json_utf8, None, std::ptr::null_mut())
}

/// Run a streaming generation turn invoking `callback` per emitted token piece.
///
/// # Safety
/// `session` must be valid, `request_json_utf8` valid UTF-8, and `callback` / `user_data` thread-safe.
#[no_mangle]
pub unsafe extern "C" fn pocketnpu_session_generate_stream(
    session: *mut PocketNpuSession,
    request_json_utf8: *const c_char,
    callback: PocketNpuTokenCb,
    user_data: *mut c_void,
) -> *mut c_char {
    clear_last_error();
    if session.is_null() {
        set_last_error("session handle is NULL");
        return string_to_c_heap("{\"error\":\"session handle is NULL\"}".to_string());
    }
    let Some(req_str) = c_str_opt(request_json_utf8) else {
        set_last_error("request_json_utf8 is NULL or invalid UTF-8");
        return string_to_c_heap("{\"error\":\"invalid request JSON\"}".to_string());
    };
    let s_ref = &*session;
    let out = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_c_session_turn(s_ref, req_str, callback, user_data)
    })) {
        Ok(Ok(json)) => json,
        Ok(Err(err)) => {
            set_last_error(&err);
            serde_json::json!({ "error": err }).to_string()
        }
        Err(_) => {
            set_last_error("native panic in pocketnpu_session_generate_stream");
            "{\"error\":\"native panic in pocketnpu_session_generate_stream\"}".to_string()
        }
    };
    string_to_c_heap(out)
}

/// Signal lock-free cancellation for an in-flight generation call on `session`.
///
/// # Safety
/// `session` must be NULL or a live pointer returned by `pocketnpu_session_open`.
#[no_mangle]
pub unsafe extern "C" fn pocketnpu_session_cancel(session: *mut PocketNpuSession) {
    if !session.is_null() {
        (*session).cancelled.store(true, Ordering::SeqCst);
    }
}

/// Extract dense/hybrid normalized embedding JSON for `input_utf8`.
///
/// # Safety
/// `session` must be live and `input_utf8` valid NUL-terminated UTF-8.
#[no_mangle]
pub unsafe extern "C" fn pocketnpu_session_embed_json(
    session: *mut PocketNpuSession,
    input_utf8: *const c_char,
    normalize: u8,
) -> *mut c_char {
    clear_last_error();
    if session.is_null() {
        set_last_error("session handle is NULL");
        return string_to_c_heap("{\"error\":\"session handle is NULL\"}".to_string());
    }
    let Some(text) = c_str_opt(input_utf8) else {
        set_last_error("input_utf8 is NULL or invalid UTF-8");
        return string_to_c_heap("{\"error\":\"invalid input UTF-8\"}".to_string());
    };
    let s_ref = &*session;
    let norm = normalize != 0;
    let out = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || -> Result<String, String> {
            let mut guard = s_ref
                .session
                .lock()
                .map_err(|_| "Session mutex poisoned".to_string())?;
            let vec = guard
                .embed_text(text, norm, None)
                .map_err(|e| e.to_string())?;
            Ok(serde_json::json!({
                "dims": vec.len(),
                "normalized": norm,
                "embedding": vec,
            })
            .to_string())
        },
    )) {
        Ok(Ok(json)) => json,
        Ok(Err(err)) => {
            set_last_error(&err);
            serde_json::json!({ "error": err }).to_string()
        }
        Err(_) => "{\"error\":\"native panic in pocketnpu_session_embed_json\"}".to_string(),
    };
    string_to_c_heap(out)
}

/// Return live telemetry snapshot JSON for `session`.
///
/// # Safety
/// `session` must be NULL or a live pointer returned by `pocketnpu_session_open`.
#[no_mangle]
pub unsafe extern "C" fn pocketnpu_session_metrics_json(
    session: *mut PocketNpuSession,
) -> *mut c_char {
    clear_last_error();
    if session.is_null() {
        return string_to_c_heap("{\"error\":\"session handle is NULL\"}".to_string());
    }
    let s_ref = &*session;
    let json = s_ref
        .session
        .lock()
        .map(|g| {
            serde_json::to_string(&g.metrics_snapshot())
                .unwrap_or_else(|e| serde_json::json!({ "error": e.to_string() }).to_string())
        })
        .unwrap_or_else(|_| "{\"error\":\"session mutex poisoned\"}".to_string());
    string_to_c_heap(json)
}

/// Free an opaque session handle created by `pocketnpu_session_open` (no-op if NULL).
///
/// # Safety
/// `session` must be NULL or a pointer previously returned by `pocketnpu_session_open`.
#[no_mangle]
pub unsafe extern "C" fn pocketnpu_session_free(session: *mut PocketNpuSession) {
    if !session.is_null() {
        drop(unsafe { Box::from_raw(session) });
    }
}

/// Free a string previously returned by a PocketNPU C API function.
///
/// # Safety
/// `ptr` must be NULL or a pointer previously returned by `pocketnpu_*_json` that has not yet been freed.
#[no_mangle]
pub unsafe extern "C" fn pocketnpu_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        drop(unsafe { CString::from_raw(ptr) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pocketnpu_core::transformer::{
        build_synthetic_transformer_gguf, SynthPreset, TempFileGuard,
    };

    unsafe extern "C" fn collect_tokens_cb(piece: *const c_char, ctx: *mut c_void) -> c_int {
        if !piece.is_null() && !ctx.is_null() {
            let count = &mut *(ctx as *mut usize);
            *count += 1;
        }
        0
    }

    #[test]
    fn c_abi_roundtrips_version_hw_vulkan_and_generation_without_leaks() {
        let ver_ptr = pocketnpu_version();
        assert!(!ver_ptr.is_null());
        let ver = unsafe { CStr::from_ptr(ver_ptr) }.to_str().unwrap();
        assert_eq!(ver, env!("CARGO_PKG_VERSION"));

        let hw_ptr = pocketnpu_hw_report_json();
        assert!(!hw_ptr.is_null());
        let hw_json = unsafe { CStr::from_ptr(hw_ptr) }.to_str().unwrap();
        let hw_val: serde_json::Value = serde_json::from_str(hw_json).expect("valid hw json");
        assert!(hw_val.get("profile").is_some());
        unsafe { pocketnpu_free_string(hw_ptr) };

        let back_ptr = pocketnpu_backends_json();
        let back_json = unsafe { CStr::from_ptr(back_ptr) }.to_str().unwrap();
        let back_val: serde_json::Value = serde_json::from_str(back_json).expect("backends json");
        assert!(back_val.get("backends").is_some());
        unsafe { pocketnpu_free_string(back_ptr) };

        let vk_ptr = pocketnpu_bench_vulkan_json();
        assert!(!vk_ptr.is_null());
        let vk_json = unsafe { CStr::from_ptr(vk_ptr) }.to_str().unwrap();
        let vk_val: serde_json::Value = serde_json::from_str(vk_json).expect("valid vulkan json");
        assert!(vk_val.get("report").is_some());
        unsafe { pocketnpu_free_string(vk_ptr) };

        let prompt = CString::new("hello c abi").unwrap();
        let gen_ptr =
            unsafe { pocketnpu_generate_json(std::ptr::null(), prompt.as_ptr(), 4, 32, 0.0) };
        assert!(!gen_ptr.is_null());
        let gen_json = unsafe { CStr::from_ptr(gen_ptr) }.to_str().unwrap();
        let gen_val: serde_json::Value = serde_json::from_str(gen_json).expect("valid gen json");
        assert!(gen_val["report"]["generated_tokens"].as_u64().unwrap_or(0) > 0);
        unsafe { pocketnpu_free_string(gen_ptr) };
        unsafe { pocketnpu_free_string(std::ptr::null_mut()) };
    }

    #[test]
    fn c_abi_session_inspect_stream_embed_and_metrics_work_end_to_end() {
        let fix = build_synthetic_transformer_gguf("qwen2", true, SynthPreset::FastQ4KQ80, 99);
        let guard = TempFileGuard::write_temp(None, "synth_capi.gguf", &fix.gguf_bytes)
            .expect("write synthetic gguf");
        let gguf = &guard.path;

        let insp_arg = CString::new(gguf.to_string_lossy().as_ref()).unwrap();
        let insp_ptr = unsafe { pocketnpu_inspect_model_json(insp_arg.as_ptr()) };
        let insp_json = unsafe { CStr::from_ptr(insp_ptr) }.to_str().unwrap();
        let insp_val: serde_json::Value = serde_json::from_str(insp_json).expect("inspect json");
        assert!(insp_val.get("bundle").is_some());
        unsafe { pocketnpu_free_string(insp_ptr) };

        let open_cfg = CString::new(
            serde_json::json!({
                "paths": [gguf.to_string_lossy()],
                "profile": "automatic",
                "context_len": 64
            })
            .to_string(),
        )
        .unwrap();
        let sess = unsafe { pocketnpu_session_open(open_cfg.as_ptr()) };
        assert!(!sess.is_null());

        let mut token_events = 0usize;
        let req = CString::new(
            serde_json::json!({
                "prompt": "hello",
                "raw": true,
                "max_tokens": 4,
                "temperature": 0.0
            })
            .to_string(),
        )
        .unwrap();
        let stream_ptr = unsafe {
            pocketnpu_session_generate_stream(
                sess,
                req.as_ptr(),
                Some(collect_tokens_cb),
                (&mut token_events as *mut usize).cast(),
            )
        };
        let stream_json = unsafe { CStr::from_ptr(stream_ptr) }.to_str().unwrap();
        let stream_val: serde_json::Value = serde_json::from_str(stream_json).expect("stream json");
        assert!(
            stream_val["generation"]["generated_tokens"]
                .as_u64()
                .unwrap_or(0)
                > 0
        );
        assert!(token_events > 0);
        unsafe { pocketnpu_free_string(stream_ptr) };

        let emb_in = CString::new("hello").unwrap();
        let emb_ptr = unsafe { pocketnpu_session_embed_json(sess, emb_in.as_ptr(), 1) };
        let emb_json = unsafe { CStr::from_ptr(emb_ptr) }.to_str().unwrap();
        let emb_val: serde_json::Value = serde_json::from_str(emb_json).expect("embed json");
        assert!(emb_val["dims"].as_u64().unwrap_or(0) > 0);
        unsafe { pocketnpu_free_string(emb_ptr) };

        let met_ptr = unsafe { pocketnpu_session_metrics_json(sess) };
        let met_json = unsafe { CStr::from_ptr(met_ptr) }.to_str().unwrap();
        let met_val: serde_json::Value = serde_json::from_str(met_json).expect("metrics json");
        assert_eq!(met_val["profile"].as_str(), Some("automatic"));
        unsafe { pocketnpu_free_string(met_ptr) };

        unsafe { pocketnpu_session_cancel(sess) };
        unsafe { pocketnpu_session_free(sess) };
    }
}
