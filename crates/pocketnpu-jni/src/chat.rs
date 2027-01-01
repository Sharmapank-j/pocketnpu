//! Android JNI worker owning either a classic GGUF session or a multi-component out-of-core
//! [`BundleInferenceSession`] backed by Android SAF file descriptors.

use std::cell::Cell;
use std::os::raw::c_int;
use std::path::PathBuf;

use pocketnpu_core::bundle::BundleInputSpec;
use pocketnpu_core::mtp::MtpPolicy;
use pocketnpu_core::runner::RunnerError;
use pocketnpu_core::runtime::{BundleInferenceSession, BundleSessionConfig, RuntimeError};
use pocketnpu_core::sampler::SamplingParams;
use pocketnpu_core::scheduler::OperatingProfile;
use pocketnpu_core::tokenizer::ChatMessage;
use pocketnpu_core::vision_vlm::RgbImageInput;
use serde::Deserialize;

use super::{
    bundle_config_from_json, clear_pending_jni_exception, collect_hw_profile, jni_fn,
    jstring_to_rust, last_bench_cell, rust_to_jstring, CallVoidMethodAFn, DeleteLocalRefFn,
    GetMethodIdFn, GetObjectClassFn, JBoolean, JClass, JMethodID, JObject, JString, JValue, JniEnv,
    JNI_IDX_CALL_VOID_METHOD_A, JNI_IDX_DELETE_LOCAL_REF, JNI_IDX_GET_METHOD_ID,
    JNI_IDX_GET_OBJECT_CLASS,
};

// JNINativeInterface indices verified against Android NDK 27 `jni.h`.
const CALL_OBJECT_METHOD_A: usize = 36;
const CALL_BOOLEAN_METHOD_A: usize = 39;
const JNI_IDX_GET_ARRAY_LENGTH: usize = 171;
const JNI_IDX_GET_BYTE_ARRAY_REGION: usize = 200;

type CallObjectMethod = unsafe extern "C" fn(JniEnv, JObject, JMethodID, *const JValue) -> JObject;
type CallBooleanMethod =
    unsafe extern "C" fn(JniEnv, JObject, JMethodID, *const JValue) -> JBoolean;
type GetArrayLengthFn = unsafe extern "C" fn(JniEnv, JObject) -> i32;
type GetByteArrayRegionFn = unsafe extern "C" fn(JniEnv, JObject, i32, i32, *mut u8);

#[derive(Deserialize)]
struct Turn {
    messages: Vec<ChatMessage>,
    reset: bool,
    context_len: Option<usize>,
    max_tokens: Option<usize>,
    #[serde(default)]
    tool_plan: bool,
    #[serde(default)]
    trim_low_memory: bool,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    enable_gpu_prefill: Option<bool>,
}

struct Callbacks {
    env: JniEnv,
    object: JObject,
    next: JMethodID,
    next_image: Option<JMethodID>,
    ready: JMethodID,
    token: JMethodID,
    result: JMethodID,
    cancelled: JMethodID,
}

impl Callbacks {
    unsafe fn new(env: JniEnv, object: JObject) -> Result<Self, String> {
        if object.is_null() {
            return Err("Missing chat callbacks".into());
        }
        let get_class: GetObjectClassFn =
            std::mem::transmute(jni_fn(env, JNI_IDX_GET_OBJECT_CLASS));
        let get_method: GetMethodIdFn = std::mem::transmute(jni_fn(env, JNI_IDX_GET_METHOD_ID));
        let delete_ref: DeleteLocalRefFn =
            std::mem::transmute(jni_fn(env, JNI_IDX_DELETE_LOCAL_REF));
        let class = get_class(env, object);
        if clear_pending_jni_exception(env) || class.is_null() {
            return Err("Could not initialize chat callbacks".into());
        }
        let method = |name: &std::ffi::CStr, signature: &std::ffi::CStr| {
            let method = get_method(env, class, name.as_ptr(), signature.as_ptr());
            if clear_pending_jni_exception(env) || method.is_null() {
                Err("Missing Android chat callback".to_string())
            } else {
                Ok(method)
            }
        };
        let optional_method = |name: &std::ffi::CStr, signature: &std::ffi::CStr| {
            let m = get_method(env, class, name.as_ptr(), signature.as_ptr());
            if clear_pending_jni_exception(env) || m.is_null() {
                None
            } else {
                Some(m)
            }
        };
        let result = (|| {
            Ok(Self {
                env,
                object,
                next: method(c"nextRequest", c"()Ljava/lang/String;")?,
                next_image: optional_method(c"nextImagePacket", c"()[B"),
                ready: method(c"onReady", c"()V")?,
                token: method(c"onToken", c"(Ljava/lang/String;)V")?,
                result: method(c"onResult", c"(Ljava/lang/String;)V")?,
                cancelled: method(c"isCancelled", c"()Z")?,
            })
        })();
        delete_ref(env, class);
        result
    }

    unsafe fn next(&self) -> Result<Option<String>, String> {
        let call: CallObjectMethod = std::mem::transmute(jni_fn(self.env, CALL_OBJECT_METHOD_A));
        let value = call(self.env, self.object, self.next, std::ptr::null());
        if clear_pending_jni_exception(self.env) {
            return Err("Could not receive the next chat request".into());
        }
        if value.is_null() {
            return Ok(None);
        }
        let json = jstring_to_rust(self.env, value);
        let delete_ref: DeleteLocalRefFn =
            std::mem::transmute(jni_fn(self.env, JNI_IDX_DELETE_LOCAL_REF));
        delete_ref(self.env, value);
        if clear_pending_jni_exception(self.env) || json.is_none() {
            Err("Could not read the chat request".into())
        } else {
            Ok(json)
        }
    }

    unsafe fn next_image_rgb(&self) -> Result<Option<RgbImageInput>, String> {
        let Some(mid) = self.next_image else {
            return Ok(None);
        };
        let call: CallObjectMethod = std::mem::transmute(jni_fn(self.env, CALL_OBJECT_METHOD_A));
        let value = call(self.env, self.object, mid, std::ptr::null());
        if clear_pending_jni_exception(self.env) {
            return Err("Failed reading image attachment".into());
        }
        if value.is_null() {
            return Ok(None);
        }
        let get_len: GetArrayLengthFn =
            std::mem::transmute(jni_fn(self.env, JNI_IDX_GET_ARRAY_LENGTH));
        let get_region: GetByteArrayRegionFn =
            std::mem::transmute(jni_fn(self.env, JNI_IDX_GET_BYTE_ARRAY_REGION));
        let delete_ref: DeleteLocalRefFn =
            std::mem::transmute(jni_fn(self.env, JNI_IDX_DELETE_LOCAL_REF));
        let n = get_len(self.env, value);
        if clear_pending_jni_exception(self.env) || n < 8 || (n as usize) > 16 * 1024 * 1024 {
            delete_ref(self.env, value);
            return Err("Invalid multimodal image packet size".into());
        }
        let mut buf = vec![0u8; n as usize];
        get_region(self.env, value, 0, n, buf.as_mut_ptr());
        let had_err = clear_pending_jni_exception(self.env);
        delete_ref(self.env, value);
        if had_err {
            return Err("Failed copying image bytes".into());
        }
        let width = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
        let height = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
        RgbImageInput::new(width, height, buf[8..].to_vec())
            .map(Some)
            .map_err(|e| e.to_string())
    }

    unsafe fn send(&self, method: JMethodID, text: Option<&str>) -> bool {
        let call: CallVoidMethodAFn =
            std::mem::transmute(jni_fn(self.env, JNI_IDX_CALL_VOID_METHOD_A));
        if let Some(text) = text {
            let value = rust_to_jstring(self.env, text);
            if clear_pending_jni_exception(self.env) || value.is_null() {
                return false;
            }
            call(self.env, self.object, method, &JValue { l: value });
            let delete_ref: DeleteLocalRefFn =
                std::mem::transmute(jni_fn(self.env, JNI_IDX_DELETE_LOCAL_REF));
            delete_ref(self.env, value);
        } else {
            call(self.env, self.object, method, std::ptr::null());
        }
        !clear_pending_jni_exception(self.env)
    }

    unsafe fn cancelled(&self) -> bool {
        let call: CallBooleanMethod = std::mem::transmute(jni_fn(self.env, CALL_BOOLEAN_METHOD_A));
        let result = call(self.env, self.object, self.cancelled, std::ptr::null());
        clear_pending_jni_exception(self.env) || result != 0
    }
}

unsafe fn run_session_loop(
    mut session: BundleInferenceSession,
    callbacks: &Callbacks,
) -> Result<(), String> {
    if !callbacks.send(callbacks.ready, None) {
        return Err("Could not notify the app that the model is ready".into());
    }

    while let Some(request) = callbacks.next()? {
        let result = generate(&mut session, &request, callbacks);
        let json = result.unwrap_or_else(|error| serde_json::json!({ "error": error }).to_string());
        if !callbacks.send(callbacks.result, Some(&json)) {
            return Err("Could not deliver the chat reply".into());
        }
    }
    Ok(())
}

unsafe fn run(fd: c_int, files_dir: Option<&str>, callbacks: &Callbacks) -> Result<(), String> {
    let hw = collect_hw_profile(files_dir);
    let sess_cfg = BundleSessionConfig {
        spec: BundleInputSpec {
            unix_fds: vec![("model.gguf".to_string(), fd)],
            discover_siblings: false,
            cache_dir: files_dir.map(|d| PathBuf::from(d).join("pnpu_cache")),
            ..Default::default()
        },
        profile: OperatingProfile::Balanced,
        mtp_policy: MtpPolicy::Auto,
        allow_mmproj_text_fallback: true,
        ..Default::default()
    };
    let session = BundleInferenceSession::open(sess_cfg, hw, None).map_err(|e| e.to_string())?;
    run_session_loop(session, callbacks)
}

unsafe fn run_bundle(
    bundle_spec_json: &str,
    profile_str: Option<&str>,
    files_dir: Option<&str>,
    callbacks: &Callbacks,
) -> Result<(), String> {
    let hw = collect_hw_profile(files_dir);
    let sess_cfg = bundle_config_from_json(bundle_spec_json, profile_str, files_dir)?;
    let cached_bench = last_bench_cell().lock().ok().and_then(|g| g.clone());
    let session = BundleInferenceSession::open(sess_cfg, hw, cached_bench.as_ref())
        .map_err(|e| e.to_string())?;
    run_session_loop(session, callbacks)
}

unsafe fn generate(
    session: &mut BundleInferenceSession,
    request: &str,
    callbacks: &Callbacks,
) -> Result<String, String> {
    let turn: Turn =
        serde_json::from_str(request).map_err(|_| "Invalid chat request".to_string())?;
    if turn.trim_low_memory {
        let _ = session.trim_low_memory(32 * 1024 * 1024);
    }
    let images: Vec<RgbImageInput> = if session.bundle.mmproj().is_some() {
        callbacks.next_image_rgb()?.into_iter().collect()
    } else {
        Vec::new()
    };
    if turn.messages.last().is_none_or(|message| {
        message.role != "user" || (message.content.trim().is_empty() && images.is_empty())
    }) {
        return Err("Enter a message to start generation".into());
    }
    if turn.reset {
        session.reset_conversation();
    }
    if let Some(thinking) = turn.enable_thinking {
        session.cfg.enable_thinking = thinking;
    }
    if let Some(ref eff) = turn.reasoning_effort {
        match eff.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" => session.cfg.enable_thinking = false,
            "low" | "medium" | "high" | "xhigh" | "on" | "true" => {
                session.cfg.enable_thinking = true;
            }
            _ => {}
        }
    }

    let mut vk_offload = turn
        .enable_gpu_prefill
        .unwrap_or(false)
        .then(|| pocketnpu_vulkan::PrefillOffload::requested(true, &session.plan))
        .flatten();

    let sampling = if turn.tool_plan {
        SamplingParams::greedy()
    } else {
        SamplingParams::default()
    };
    let max_tokens = turn.max_tokens.unwrap_or(256).clamp(16, 1024);
    let _requested_ctx = turn.context_len.unwrap_or(2048).clamp(512, 8192);
    let failed = Cell::new(false);

    let backend_ref = vk_offload
        .as_mut()
        .map(|o| o as &mut dyn pocketnpu_core::transformer::PrefillGemmBackend);

    let bundle_rep = session
        .generate_turn(
            &turn.messages,
            None,
            &images,
            max_tokens,
            &sampling,
            false,
            backend_ref,
            |piece| {
                if !callbacks.send(callbacks.token, Some(piece)) {
                    failed.set(true);
                }
            },
            || failed.get() || callbacks.cancelled(),
        )
        .map_err(|error| match error {
            RuntimeError::Runner(RunnerError::ContextLimit {
                prompt_tokens,
                capacity,
            }) => format!(
                "Your prompt uses {prompt_tokens} tokens in a {capacity}-token context. Shorten it or increase the context in Settings."
            ),
            other => other.to_string(),
        })?;

    Ok(serde_json::json!({
        "omitted_turns": bundle_rep.generation.omitted_turns,
        "report": bundle_rep.generation,
        "bundle_telemetry": {
            "profile": bundle_rep.schedule.profile.as_str(),
            "memory_mode": bundle_rep.schedule.memory_mode,
            "tensor_store": bundle_rep.tensor_store,
            "thermal_regime": bundle_rep.generation.thermal_regime,
            "multimodal_tokens_used": bundle_rep.multimodal_tokens_used,
            "mmproj_fallback_note": bundle_rep.mmproj_fallback_note,
            "mtp_disabled_reason": bundle_rep.mtp_disabled_reason,
            "mtp_drafted": bundle_rep.mtp_drafted,
            "mtp_accepted": bundle_rep.mtp_accepted,
            "low_memory_reclaimed_bytes": bundle_rep.low_memory_reclaimed_bytes,
        }
    })
    .to_string())
}

/// Runs on the Java session worker until nextRequest returns null (single GGUF FD path).
///
/// # Safety
/// The descriptor and local JNI references must remain valid for the duration of this call.
#[no_mangle]
pub unsafe extern "system" fn Java_com_pocketnpu_engine_PocketNpuNative_runChatSession(
    env: JniEnv,
    _class: JClass,
    fd: c_int,
    files_dir: JString,
    callbacks: JObject,
) -> JString {
    let result = std::panic::catch_unwind(|| {
        let files_dir = jstring_to_rust(env, files_dir);
        let callbacks = Callbacks::new(env, callbacks)?;
        run(fd, files_dir.as_deref(), &callbacks)
    });
    match result {
        Ok(Ok(())) => std::ptr::null_mut(),
        Ok(Err(error)) => rust_to_jstring(env, &error),
        Err(_) => rust_to_jstring(env, "The chat engine stopped unexpectedly."),
    }
}

/// Multi-component GGUF SAF FD session supporting split shards, mmproj, external MTP, PLE, and
/// operating profiles on Android without root access.
///
/// # Safety
/// All descriptors inside `bundleSpecJson` must stay open and valid until this call returns.
#[no_mangle]
pub unsafe extern "system" fn Java_com_pocketnpu_engine_PocketNpuNative_runBundleChatSession(
    env: JniEnv,
    _class: JClass,
    bundle_spec_json: JString,
    profile: JString,
    files_dir: JString,
    callbacks: JObject,
) -> JString {
    let result = std::panic::catch_unwind(|| {
        let spec_json = jstring_to_rust(env, bundle_spec_json)
            .ok_or_else(|| "Missing bundle specification JSON".to_string())?;
        let profile_str = jstring_to_rust(env, profile);
        let files_dir = jstring_to_rust(env, files_dir);
        let callbacks = Callbacks::new(env, callbacks)?;
        run_bundle(
            &spec_json,
            profile_str.as_deref(),
            files_dir.as_deref(),
            &callbacks,
        )
    });
    match result {
        Ok(Ok(())) => std::ptr::null_mut(),
        Ok(Err(error)) => rust_to_jstring(env, &error),
        Err(_) => rust_to_jstring(env, "The bundle chat engine stopped unexpectedly."),
    }
}
