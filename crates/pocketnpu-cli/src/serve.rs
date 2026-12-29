//! Zero-dependency OpenAI-compatible HTTP inference server (`pocketnpu serve`).

const WEB_UI_HTML: &str = include_str!("web_ui.html");

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Mutex;
use std::time::Duration;

use crate::offload::PrefillOffload;
use pocketnpu_core::bundle::BundleInputSpec;
use pocketnpu_core::memory::KvCacheDtype;
use pocketnpu_core::mtp::MtpPolicy;
use pocketnpu_core::runner::{
    run_synthetic_generation_selftest_cancellable, GenerationConfig, GenerationResult, RunnerError,
};
use pocketnpu_core::runtime::{BundleInferenceSession, BundleSessionConfig, RuntimeError};
use pocketnpu_core::sampler::SamplingParams;
use pocketnpu_core::scheduler::{AdaptiveScheduleDecision, OperatingProfile};
use pocketnpu_core::tokenizer::ChatMessage;
use pocketnpu_core::transformer::PrefillGemmBackend;
use pocketnpu_core::vision_vlm::RgbImageInput;
use pocketnpu_hw::HardwareProfile;
use serde::{Deserialize, Serialize};

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    pub model_path: Option<String>,
    pub mmproj_path: Option<String>,
    pub mtp_path: Option<String>,
    pub ple_path: Option<String>,
    pub exp_store_path: Option<PathBuf>,
    pub cache_dir: Option<PathBuf>,
    pub bundle_mode: bool,
    pub profile: OperatingProfile,
    pub mtp_policy: MtpPolicy,
    pub enable_thinking: bool,
    pub auth_token: Option<String>,
    pub cors_origin: Option<String>,
    pub allow_insecure_remote: bool,
    pub default_max_tokens: usize,
    pub context_len: usize,
    pub kv_dtype: KvCacheDtype,
    pub use_pack: bool,
    pub vulkan_prefill: bool,
    pub self_test: bool,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
            model_path: None,
            mmproj_path: None,
            mtp_path: None,
            ple_path: None,
            exp_store_path: None,
            cache_dir: None,
            bundle_mode: false,
            profile: OperatingProfile::Balanced,
            mtp_policy: MtpPolicy::Auto,
            enable_thinking: true,
            auth_token: std::env::var("POCKETNPU_AUTH_TOKEN")
                .ok()
                .filter(|s| !s.trim().is_empty()),
            cors_origin: None,
            allow_insecure_remote: false,
            default_max_tokens: 64,
            context_len: 512,
            kv_dtype: KvCacheDtype::Q8_0,
            use_pack: true,
            vulkan_prefill: false,
            self_test: false,
        }
    }
}

/// KV-preserving reasoning effort level selectable via `/effort off|low|high|xhigh`
/// or the optional `"reasoning_effort"` field in `/v1/chat/completions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    Off,
    Low,
    High,
    XHigh,
}

impl ReasoningEffort {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Some(Self::Off),
            "low" => Some(Self::Low),
            "high" | "medium" => Some(Self::High),
            "xhigh" | "max" => Some(Self::XHigh),
            _ => None,
        }
    }

    pub fn enable_thinking(self) -> bool {
        self != Self::Off
    }

    pub fn default_max_tokens(self, fallback: usize) -> usize {
        match self {
            Self::Off => fallback.min(256),
            Self::Low => fallback.max(256),
            Self::High => fallback.max(512),
            Self::XHigh => fallback.max(1024),
        }
    }
}

pub struct ServerState {
    model_id: String,
    hw: HardwareProfile,
    session: Option<Mutex<BundleInferenceSession>>,
    effort: Mutex<ReasoningEffort>,
    cfg: ServeConfig,
}

#[derive(Deserialize, Default)]
struct RequestSampling {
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
    stream: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
}

#[derive(Deserialize)]
struct CompletionRequest {
    prompt: String,
    #[serde(flatten)]
    sampling: RequestSampling,
    #[serde(default)]
    raw_prompt: Option<bool>,
}

#[derive(Deserialize)]
struct ChatCompletionRequest {
    messages: Vec<super::image_input::ApiMessage>,
    #[serde(flatten)]
    sampling: RequestSampling,
}

#[derive(Deserialize)]
struct EmbeddingApiRequest {
    input: String,
    #[serde(default)]
    normalize: Option<bool>,
}

#[derive(Serialize)]
struct OpenAiUsage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
struct CompletionChoice {
    index: usize,
    text: String,
    finish_reason: String,
}

#[derive(Serialize)]
struct CompletionResponse<'a> {
    id: &'static str,
    object: &'static str,
    model: &'a str,
    choices: Vec<CompletionChoice>,
    usage: OpenAiUsage,
    pocketnpu: &'a GenerationResult,
}

#[derive(Serialize)]
struct ChatChoiceMessage {
    role: &'static str,
    content: String,
}

#[derive(Serialize)]
struct ChatChoice {
    index: usize,
    message: ChatChoiceMessage,
    finish_reason: String,
}

#[derive(Serialize)]
struct ChatCompletionResponse<'a> {
    id: &'static str,
    object: &'static str,
    model: &'a str,
    choices: Vec<ChatChoice>,
    usage: OpenAiUsage,
    pocketnpu: &'a GenerationResult,
}

struct ParsedEndpointRequest {
    is_chat: bool,
    want_stream: bool,
    chat_messages: Vec<ChatMessage>,
    raw_prompt: Option<String>,
    images: Vec<RgbImageInput>,
    gen_cfg: GenerationConfig,
}

struct ParsedHttpRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

impl ServerState {
    pub fn initialize(cfg: ServeConfig) -> Result<Self, String> {
        if !is_loopback_host(&cfg.host) && cfg.auth_token.is_none() && !cfg.allow_insecure_remote {
            return Err(format!(
                "Refusing unauthenticated bind to non-loopback host '{}': pass --auth-token <SECRET> (or set POCKETNPU_AUTH_TOKEN)",
                cfg.host
            ));
        }

        let hw = HardwareProfile::collect();

        if let Some(ref path) = cfg.model_path {
            let offline = cfg.profile == OperatingProfile::OfflineOnly;
            let sess_cfg = BundleSessionConfig {
                spec: BundleInputSpec {
                    model_inputs: vec![path.clone()],
                    mmproj_input: cfg.mmproj_path.clone(),
                    mtp_input: cfg.mtp_path.clone(),
                    ple_input: cfg.ple_path.clone(),
                    cache_dir: cfg.cache_dir.clone(),
                    discover_siblings: cfg.bundle_mode
                        || cfg.mmproj_path.is_some()
                        || cfg.mtp_path.is_some()
                        || cfg.ple_path.is_some()
                        || Path::new(path).is_dir(),
                    offline_only: offline,
                    ..Default::default()
                },
                profile: cfg.profile,
                mtp_policy: cfg.mtp_policy,
                exp_store_path: cfg.exp_store_path.clone(),
                pack_path: None,
                context_len_override: Some(cfg.context_len),
                kv_dtype_override: Some(cfg.kv_dtype),
                use_pack: cfg.use_pack,
                enable_thinking: cfg.enable_thinking,
                allow_mmproj_text_fallback: true,
                allow_remote_streaming: None,
            };
            let session = BundleInferenceSession::open(sess_cfg, hw.clone(), None)
                .map_err(|e| format!("Failed to initialize model session for '{path}': {e}"))?;
            let model_id = Path::new(path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("pocketnpu-model")
                .to_string();
            Ok(Self {
                model_id,
                hw,
                session: Some(Mutex::new(session)),
                effort: Mutex::new(if cfg.enable_thinking {
                    ReasoningEffort::High
                } else {
                    ReasoningEffort::Off
                }),
                cfg,
            })
        } else if cfg.self_test {
            Ok(Self {
                model_id: "pocketnpu-synthetic-qwen2".to_string(),
                hw,
                session: None,
                effort: Mutex::new(if cfg.enable_thinking {
                    ReasoningEffort::High
                } else {
                    ReasoningEffort::Off
                }),
                cfg,
            })
        } else {
            Err("Specify --model <path.gguf> or --self-test".to_string())
        }
    }

    fn run_generation_with_hooks<F>(
        &self,
        chat_messages: &[ChatMessage],
        raw_prompt: Option<&str>,
        images: &[RgbImageInput],
        gen_cfg: &GenerationConfig,
        vulkan: Option<&mut PrefillOffload>,
        mut on_piece: F,
    ) -> Result<(GenerationResult, Option<AdaptiveScheduleDecision>), RuntimeError>
    where
        F: FnMut(&str) -> bool,
    {
        // Drop the session lock promptly once a streaming client has gone away.
        let stopped = std::cell::Cell::new(false);
        let emit = |piece: &str| {
            if !stopped.get() && !on_piece(piece) {
                stopped.set(true);
            }
        };
        let cancelled = || stopped.get();
        match &self.session {
            Some(sess_lock) => {
                let mut sess = sess_lock.lock().unwrap();
                let rep = sess.generate_turn(
                    chat_messages,
                    raw_prompt,
                    images,
                    gen_cfg.max_tokens,
                    &gen_cfg.sampling,
                    gen_cfg.show_special,
                    vulkan.map(|b| b as &mut dyn PrefillGemmBackend),
                    emit,
                    cancelled,
                )?;
                Ok((rep.generation, Some(rep.schedule)))
            }
            None => {
                let res = run_synthetic_generation_selftest_cancellable(
                    None,
                    &self.hw,
                    self.cfg.use_pack,
                    gen_cfg,
                    emit,
                    cancelled,
                )?;
                Ok((res, None))
            }
        }
    }

    fn run_embedding_with_hooks(
        &self,
        input: &str,
        normalize: bool,
        vulkan: Option<&mut PrefillOffload>,
    ) -> Result<Vec<f32>, RuntimeError> {
        if input.trim().is_empty() {
            return Err(RuntimeError::InvalidRequest(
                "input must be non-empty".into(),
            ));
        }
        match &self.session {
            Some(sess_lock) => {
                let mut sess = sess_lock.lock().unwrap();
                sess.embed_text(
                    input,
                    normalize,
                    vulkan.map(|b| b as &mut dyn PrefillGemmBackend),
                )
            }
            None => {
                // Deterministic synthetic embedding in `--self-test` mode without disk model.
                let mut vec = vec![0.0f32; 64];
                for (i, b) in input.bytes().enumerate() {
                    vec[i % 64] += (b as f32) / 255.0;
                }
                if normalize {
                    let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
                    if norm > 1e-12 {
                        for v in &mut vec {
                            *v /= norm;
                        }
                    }
                }
                Ok(vec)
            }
        }
    }

    fn set_reasoning_effort(&self, effort: ReasoningEffort) {
        *self.effort.lock().unwrap() = effort;
        if let Some(ref sess_lock) = self.session {
            // Preserves valid KV prefixes: adjusts generation thinking mode without clearing cache.
            sess_lock.lock().unwrap().cfg.enable_thinking = effort.enable_thinking();
        }
    }

    fn make_gen_config(
        &self,
        prompt: String,
        system: Option<String>,
        chat_messages: Vec<ChatMessage>,
        raw_prompt: bool,
        req_sampling: &RequestSampling,
    ) -> GenerationConfig {
        let effort = if let Some(ref raw_effort) = req_sampling.reasoning_effort {
            if let Some(parsed) = ReasoningEffort::parse(raw_effort) {
                self.set_reasoning_effort(parsed);
                parsed
            } else {
                *self.effort.lock().unwrap()
            }
        } else {
            *self.effort.lock().unwrap()
        };
        let mut sampling = match req_sampling.temperature {
            Some(t) if t <= 0.0 => SamplingParams::greedy(),
            Some(t) => SamplingParams {
                temperature: t,
                ..SamplingParams::default()
            },
            None => SamplingParams::greedy(),
        };
        if let Some(k) = req_sampling.top_k {
            sampling.top_k = k;
        }
        if let Some(p) = req_sampling.top_p {
            sampling.top_p = p;
        }
        if let Some(s) = req_sampling.seed {
            sampling.seed = s;
        }

        GenerationConfig {
            prompt,
            system,
            chat_messages,
            raw_prompt: raw_prompt || self.session.is_none(),
            max_tokens: req_sampling
                .max_tokens
                .unwrap_or_else(|| effort.default_max_tokens(self.cfg.default_max_tokens))
                .clamp(1, 2048),
            context_len: self.cfg.context_len.clamp(16, 32768),
            kv_dtype: self.cfg.kv_dtype,
            sampling,
            show_special: false,
        }
    }

    fn parse_endpoint_request(
        &self,
        clean_path: &str,
        body: &[u8],
    ) -> Result<ParsedEndpointRequest, (u16, &'static str, String)> {
        if clean_path == "/v1/completions" {
            let req: CompletionRequest = serde_json::from_slice(body).map_err(|e| {
                (
                    400,
                    "Bad Request",
                    serde_json::json!({ "error": format!("Invalid JSON: {e}") }).to_string(),
                )
            })?;
            if req.prompt.trim().is_empty() {
                return Err((
                    400,
                    "Bad Request",
                    serde_json::json!({ "error": "prompt must be non-empty" }).to_string(),
                ));
            }
            let stream = req.sampling.stream.unwrap_or(false);
            let raw = req.raw_prompt.unwrap_or(true);
            let raw_opt = if raw { Some(req.prompt.clone()) } else { None };
            let msgs = vec![ChatMessage {
                role: "user".into(),
                content: req.prompt.clone(),
            }];
            let gen_cfg = self.make_gen_config(req.prompt, None, msgs.clone(), raw, &req.sampling);
            Ok(ParsedEndpointRequest {
                is_chat: false,
                want_stream: stream,
                chat_messages: msgs,
                raw_prompt: raw_opt,
                images: Vec::new(),
                gen_cfg,
            })
        } else {
            let req: ChatCompletionRequest = serde_json::from_slice(body).map_err(|e| {
                (
                    400,
                    "Bad Request",
                    serde_json::json!({ "error": format!("Invalid JSON: {e}") }).to_string(),
                )
            })?;
            let has_mmproj = self
                .session
                .as_ref()
                .map(|m| m.lock().unwrap().bundle.mmproj().is_some())
                .unwrap_or(false);
            let mut remaining = 4;
            let mut messages = Vec::with_capacity(req.messages.len());
            let mut images = Vec::new();
            for m in req.messages {
                let (cm, mut imgs) = m
                    .into_chat_with_images(&mut remaining, !has_mmproj)
                    .map_err(|error| {
                        (
                            400,
                            "Bad Request",
                            serde_json::json!({"error": error}).to_string(),
                        )
                    })?;
                messages.push(cm);
                images.append(&mut imgs);
            }
            let has_user_content = messages
                .iter()
                .any(|m| m.role == "user" && (!m.content.trim().is_empty() || !images.is_empty()));
            if !has_user_content {
                return Err((
                    400,
                    "Bad Request",
                    serde_json::json!({ "error": "messages must include user content" })
                        .to_string(),
                ));
            }
            // Support inline `/effort off|low|high|xhigh` on the latest user message without clearing KV.
            if let Some(last_user) = messages.iter_mut().rev().find(|m| m.role == "user") {
                if let Some(rest) = last_user.content.trim().strip_prefix("/effort ") {
                    let level_str = rest.split_whitespace().next().unwrap_or("");
                    if let Some(parsed) = ReasoningEffort::parse(level_str) {
                        self.set_reasoning_effort(parsed);
                        let remainder = rest[level_str.len()..].trim().to_string();
                        if !remainder.is_empty() {
                            last_user.content = remainder;
                        }
                    }
                }
            }
            let stream = req.sampling.stream.unwrap_or(false);
            let fallback_prompt = messages
                .iter()
                .filter(|m| !m.role.eq_ignore_ascii_case("system") && !m.content.trim().is_empty())
                .map(|m| m.content.trim())
                .collect::<Vec<_>>()
                .join("\n");
            let gen_cfg = self.make_gen_config(
                fallback_prompt,
                None,
                messages.clone(),
                false,
                &req.sampling,
            );
            Ok(ParsedEndpointRequest {
                is_chat: true,
                want_stream: stream,
                chat_messages: messages,
                raw_prompt: None,
                images,
                gen_cfg,
            })
        }
    }

    fn format_generation_json(&self, is_chat: bool, res: &GenerationResult) -> String {
        let finish_reason = if res.stop_reason == "eos" {
            "stop"
        } else {
            "length"
        }
        .to_string();
        let usage = OpenAiUsage {
            prompt_tokens: res.prompt_tokens,
            completion_tokens: res.generated_tokens,
            total_tokens: res.prompt_tokens + res.generated_tokens,
        };
        if is_chat {
            let resp = ChatCompletionResponse {
                id: "chatcmpl-pocketnpu",
                object: "chat.completion",
                model: &self.model_id,
                choices: vec![ChatChoice {
                    index: 0,
                    message: ChatChoiceMessage {
                        role: "assistant",
                        content: res.text.clone(),
                    },
                    finish_reason,
                }],
                usage,
                pocketnpu: res,
            };
            serde_json::to_string(&resp).unwrap_or_else(|_| "{}".to_string())
        } else {
            let resp = CompletionResponse {
                id: "cmpl-pocketnpu",
                object: "text_completion",
                model: &self.model_id,
                choices: vec![CompletionChoice {
                    index: 0,
                    text: res.text.clone(),
                    finish_reason,
                }],
                usage,
                pocketnpu: res,
            };
            serde_json::to_string(&resp).unwrap_or_else(|_| "{}".to_string())
        }
    }

    fn serve_http_request(
        &self,
        stream: &mut TcpStream,
        vulkan: Option<&mut PrefillOffload>,
        method: &str,
        path: &str,
        headers: &HashMap<String, String>,
        body: &[u8],
    ) -> io::Result<()> {
        let cors = resolve_cors_origin(
            headers.get("origin").map(String::as_str),
            self.cfg.cors_origin.as_deref(),
        );
        if headers.contains_key("origin") && cors.is_none() {
            let err = serde_json::json!({ "error": "CORS origin rejected" }).to_string();
            return write_http_response(stream, 403, "Forbidden", &err, None, false);
        }
        if method == "OPTIONS" {
            return write_http_response(stream, 204, "No Content", "", cors.as_deref(), false);
        }

        let clean_path = path.split('?').next().unwrap_or(path);
        if !matches!(clean_path, "/" | "/index.html" | "/favicon.ico" | "/health")
            && !authorize_bearer(headers, self.cfg.auth_token.as_deref())
        {
            let err = serde_json::json!({ "error": "Unauthorized: valid Bearer token required" })
                .to_string();
            return write_http_response(stream, 401, "Unauthorized", &err, cors.as_deref(), true);
        }

        match (method, clean_path) {
            ("GET", "/") | ("GET", "/index.html") => {
                write_html_response(stream, WEB_UI_HTML, cors.as_deref())
            }
            ("GET", "/favicon.ico") => {
                write_http_response(stream, 204, "No Content", "", cors.as_deref(), false)
            }
            ("GET", "/health") => {
                let sess_guard = self.session.as_ref().map(|m| m.lock().unwrap());
                let is_hybrid = sess_guard.as_ref().is_some_and(|s| s.is_hybrid());
                let schedule = sess_guard
                    .as_ref()
                    .and_then(|s| match &self.cfg.auth_token {
                        Some(_) => None,
                        None if s.is_hybrid() => Some(s.schedule.clone()),
                        None => None,
                    });
                let json = serde_json::json!({
                    "status": "ok",
                    "model": self.model_id,
                    "hybrid_moe": is_hybrid,
                    "vulkan_prefill": vulkan.is_some(),
                    "profile": self.cfg.profile.as_str(),
                    "thermal_regime": pocketnpu_core::scheduler::ThermalRegime::from_profile(&self.hw.thermal).as_str(),
                    "schedule": schedule,
                })
                .to_string();
                write_http_response(stream, 200, "OK", &json, cors.as_deref(), false)
            }
            ("GET", "/v1/models") => {
                let json = serde_json::json!({
                    "object": "list",
                    "data": [{
                        "id": self.model_id,
                        "object": "model",
                        "owned_by": "pocketnpu"
                    }]
                })
                .to_string();
                write_http_response(stream, 200, "OK", &json, cors.as_deref(), false)
            }
            ("POST", "/v1/embeddings") => {
                let req: EmbeddingApiRequest = match serde_json::from_slice(body) {
                    Ok(v) => v,
                    Err(e) => {
                        let err = serde_json::json!({ "error": format!("Invalid JSON: {e}") })
                            .to_string();
                        return write_http_response(
                            stream,
                            400,
                            "Bad Request",
                            &err,
                            cors.as_deref(),
                            false,
                        );
                    }
                };
                let norm = req.normalize.unwrap_or(true);
                match self.run_embedding_with_hooks(&req.input, norm, vulkan) {
                    Ok(vec) => {
                        let json = serde_json::json!({
                            "object": "list",
                            "model": self.model_id,
                            "data": [{
                                "object": "embedding",
                                "index": 0,
                                "embedding": vec,
                            }],
                            "usage": {
                                "prompt_tokens": req.input.split_whitespace().count().max(1),
                                "total_tokens": req.input.split_whitespace().count().max(1),
                            }
                        })
                        .to_string();
                        write_http_response(stream, 200, "OK", &json, cors.as_deref(), false)
                    }
                    Err(e) => {
                        let err = serde_json::json!({ "error": e.to_string() }).to_string();
                        write_http_response(
                            stream,
                            400,
                            "Bad Request",
                            &err,
                            cors.as_deref(),
                            false,
                        )
                    }
                }
            }
            ("POST", "/v1/completions") | ("POST", "/v1/chat/completions") => {
                let ParsedEndpointRequest {
                    is_chat,
                    want_stream,
                    chat_messages,
                    raw_prompt: raw_opt,
                    images,
                    gen_cfg,
                } = match self.parse_endpoint_request(clean_path, body) {
                    Ok(v) => v,
                    Err((code, reason, err_json)) => {
                        return write_http_response(
                            stream,
                            code,
                            reason,
                            &err_json,
                            cors.as_deref(),
                            false,
                        );
                    }
                };
                if !want_stream {
                    return match self.run_generation_with_hooks(
                        &chat_messages,
                        raw_opt.as_deref(),
                        &images,
                        &gen_cfg,
                        vulkan,
                        |_| true,
                    ) {
                        Ok((res, _)) => {
                            let json = self.format_generation_json(is_chat, &res);
                            write_http_response(stream, 200, "OK", &json, cors.as_deref(), false)
                        }
                        Err(e) => {
                            let err = serde_json::json!({ "error": e.to_string() }).to_string();
                            if matches!(
                                e,
                                RuntimeError::Runner(
                                    RunnerError::ContextLimit { .. } | RunnerError::EmptyPrompt
                                ) | RuntimeError::InvalidRequest(_)
                            ) {
                                write_http_response(
                                    stream,
                                    400,
                                    "Bad Request",
                                    &err,
                                    cors.as_deref(),
                                    false,
                                )
                            } else {
                                write_http_response(
                                    stream,
                                    500,
                                    "Internal Server Error",
                                    &err,
                                    cors.as_deref(),
                                    false,
                                )
                            }
                        }
                    };
                }

                write_sse_headers(stream, cors.as_deref())?;
                let model_id = &self.model_id;
                let mut write_failed = false;
                let res = self.run_generation_with_hooks(
                    &chat_messages,
                    raw_opt.as_deref(),
                    &images,
                    &gen_cfg,
                    vulkan,
                    |piece| {
                        if write_failed {
                            return false;
                        }
                        let chunk = if is_chat {
                            serde_json::json!({
                                "id": "chatcmpl-pocketnpu",
                                "object": "chat.completion.chunk",
                                "model": model_id,
                                "choices": [{
                                    "index": 0,
                                    "delta": { "content": piece },
                                    "finish_reason": serde_json::Value::Null
                                }]
                            })
                        } else {
                            serde_json::json!({
                                "id": "cmpl-pocketnpu",
                                "object": "text_completion",
                                "model": model_id,
                                "choices": [{
                                    "index": 0,
                                    "text": piece,
                                    "finish_reason": serde_json::Value::Null
                                }]
                            })
                        };
                        if write_sse_data(stream, &chunk.to_string()).is_err() {
                            write_failed = true;
                        }
                        !write_failed
                    },
                );
                if !write_failed {
                    match res {
                        Ok((r, _)) => {
                            let finish_reason = if r.stop_reason == "eos" {
                                "stop"
                            } else {
                                "length"
                            };
                            let final_chunk = if is_chat {
                                serde_json::json!({
                                    "id": "chatcmpl-pocketnpu",
                                    "object": "chat.completion.chunk",
                                    "model": model_id,
                                    "choices": [{
                                        "index": 0,
                                        "delta": {},
                                        "finish_reason": finish_reason
                                    }],
                                    "usage": {
                                        "prompt_tokens": r.prompt_tokens,
                                        "completion_tokens": r.generated_tokens,
                                        "total_tokens": r.prompt_tokens + r.generated_tokens
                                    }
                                })
                            } else {
                                serde_json::json!({
                                    "id": "cmpl-pocketnpu",
                                    "object": "text_completion",
                                    "model": model_id,
                                    "choices": [{
                                        "index": 0,
                                        "text": "",
                                        "finish_reason": finish_reason
                                    }],
                                    "usage": {
                                        "prompt_tokens": r.prompt_tokens,
                                        "completion_tokens": r.generated_tokens,
                                        "total_tokens": r.prompt_tokens + r.generated_tokens
                                    }
                                })
                            };
                            let _ = write_sse_data(stream, &final_chunk.to_string());
                        }
                        Err(e) => {
                            let err = serde_json::json!({ "error": e.to_string() }).to_string();
                            let _ = write_sse_data(stream, &err);
                        }
                    }
                    let _ = write_sse_data(stream, "[DONE]");
                }
                Ok(())
            }
            _ => {
                let err = serde_json::json!({
                    "error": format!("Unsupported route: {method} {clean_path}")
                })
                .to_string();
                write_http_response(stream, 404, "Not Found", &err, cors.as_deref(), false)
            }
        }
    }
}

fn read_http_request(stream: &mut TcpStream) -> io::Result<ParsedHttpRequest> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 2048];
    let header_end = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
        if buf.len() >= MAX_HEADER_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "HTTP headers exceed 64 KiB limit",
            ));
        }
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Empty HTTP request",
            ));
        }
        buf.extend_from_slice(&tmp[..n]);
    };

    let header_str = String::from_utf8_lossy(&buf[..header_end]);
    let mut lines = header_str.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .filter(|method| !method.is_empty())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing HTTP method"))?
        .to_uppercase();
    let path = parts
        .next()
        .filter(|path| path.starts_with('/'))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid HTTP request target"))?
        .to_string();

    let mut content_length = None;
    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if key == "content-length" {
                if content_length.is_some() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "multiple Content-Length headers are not supported",
                    ));
                }
                content_length = Some(val.parse::<usize>().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "invalid Content-Length header")
                })?);
            }
            if key == "transfer-encoding" {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Transfer-Encoding is not supported; send Content-Length instead",
                ));
            }
            headers.insert(key, val);
        }
    }
    let content_length = content_length.unwrap_or(0);
    if content_length > MAX_BODY_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "HTTP body exceeds 4 MiB limit",
        ));
    }

    while buf.len() < header_end + content_length {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "HTTP body ended before Content-Length bytes were received",
            ));
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let body_end = header_end + content_length;
    Ok(ParsedHttpRequest {
        method,
        path,
        headers,
        body: buf[header_end..body_end].to_vec(),
    })
}

fn is_loopback_host(host: &str) -> bool {
    let h = host.trim().to_ascii_lowercase();
    matches!(h.as_str(), "127.0.0.1" | "localhost" | "::1" | "[::1]")
}

fn resolve_cors_origin(request_origin: Option<&str>, configured: Option<&str>) -> Option<String> {
    let origin = request_origin?.trim();
    if let Some(allowed) = configured {
        if allowed.trim().eq_ignore_ascii_case(origin) {
            return Some(origin.to_string());
        }
        return None;
    }
    let lower = origin.to_ascii_lowercase();
    if lower.starts_with("http://localhost")
        || lower.starts_with("http://127.0.0.1")
        || lower.starts_with("http://[::1]")
    {
        Some(origin.to_string())
    } else {
        None
    }
}

fn authorize_bearer(headers: &HashMap<String, String>, expected_token: Option<&str>) -> bool {
    let Some(expected) = expected_token else {
        return true;
    };
    let Some(auth_val) = headers.get("authorization") else {
        return false;
    };
    let Some(supplied) = auth_val
        .strip_prefix("Bearer ")
        .or_else(|| auth_val.strip_prefix("bearer "))
    else {
        return false;
    };
    constant_time_eq(supplied.trim().as_bytes(), expected.as_bytes())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let min_len = a.len().min(b.len());
    for i in 0..min_len {
        diff |= usize::from(a[i] ^ b[i]);
    }
    diff == 0
}

fn write_html_response(
    stream: &mut TcpStream,
    body: &str,
    cors_origin: Option<&str>,
) -> io::Result<()> {
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let cors_hdr = match cors_origin {
        Some(o) => format!(
            "Access-Control-Allow-Origin: {o}\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nVary: Origin\r\n"
        ),
        None => String::new(),
    };
    let header = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/html; charset=utf-8\r\n\
         Content-Security-Policy: default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'\r\n\
         X-Content-Type-Options: nosniff\r\n\
         Cache-Control: no-store\r\n\
         {cors_hdr}\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    body: &str,
    cors_origin: Option<&str>,
    www_auth: bool,
) -> io::Result<()> {
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let cors_hdr = match cors_origin {
        Some(o) => format!(
            "Access-Control-Allow-Origin: {o}\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nVary: Origin\r\n"
        ),
        None => String::new(),
    };
    let auth_hdr = if www_auth {
        "WWW-Authenticate: Bearer\r\n"
    } else {
        ""
    };
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json\r\n\
         {cors_hdr}{auth_hdr}\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn write_sse_headers(stream: &mut TcpStream, cors_origin: Option<&str>) -> io::Result<()> {
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let cors_hdr = match cors_origin {
        Some(o) => format!(
            "Access-Control-Allow-Origin: {o}\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nVary: Origin\r\n"
        ),
        None => String::new(),
    };
    let head = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/event-stream; charset=utf-8\r\n\
         Cache-Control: no-cache\r\n\
         {cors_hdr}\
         Connection: close\r\n\r\n"
    );
    stream.write_all(head.as_bytes())?;
    stream.flush()
}

fn write_sse_data(stream: &mut TcpStream, data: &str) -> io::Result<()> {
    stream.write_all(format!("data: {data}\n\n").as_bytes())?;
    stream.flush()
}

pub fn serve_requests_on_listener(
    listener: &TcpListener,
    state: &ServerState,
    max_requests: Option<usize>,
) -> io::Result<()> {
    let mut vulkan_backend = state.session.as_ref().and_then(|session| {
        let session = session.lock().unwrap();
        PrefillOffload::requested(
            state.cfg.vulkan_prefill && !session.is_hybrid(),
            &session.plan,
        )
    });

    for (idx, conn) in listener.incoming().enumerate() {
        let mut stream = conn?;
        match read_http_request(&mut stream) {
            Ok(req) => {
                let _ = state.serve_http_request(
                    &mut stream,
                    vulkan_backend.as_mut(),
                    &req.method,
                    &req.path,
                    &req.headers,
                    &req.body,
                );
            }
            Err(e) => {
                let err_json = serde_json::json!({ "error": e.to_string() }).to_string();
                let _ =
                    write_http_response(&mut stream, 400, "Bad Request", &err_json, None, false);
            }
        }
        if max_requests.is_some_and(|limit| idx + 1 >= limit) {
            break;
        }
    }
    Ok(())
}

pub fn run_serve_cmd(args: &[String]) -> ExitCode {
    let mut cfg = ServeConfig::default();
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "-h" | "--help" => {
                print_serve_usage();
                return ExitCode::SUCCESS;
            }
            "--self-test" => {
                cfg.self_test = true;
                i += 1;
            }
            "--bundle" => {
                cfg.bundle_mode = true;
                i += 1;
            }
            "--no-pack" => {
                cfg.use_pack = false;
                i += 1;
            }
            "--no-thinking" => {
                cfg.enable_thinking = false;
                i += 1;
            }
            "--allow-insecure-remote" => {
                cfg.allow_insecure_remote = true;
                i += 1;
            }
            "--vulkan-prefill" => {
                cfg.vulkan_prefill = true;
                i += 1;
            }
            "--host" | "--model" | "--mmproj" | "--mtp" | "--ple" | "--exp-store"
            | "--cache-dir" | "--profile" | "--mtp-policy" | "--auth-token" | "--cors-origin"
            | "--port" | "--max-tokens" | "--ctx" | "--kv" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("Missing value for flag: {flag}");
                    return ExitCode::from(2);
                };
                match flag {
                    "--host" => cfg.host = val.clone(),
                    "--model" => cfg.model_path = Some(val.clone()),
                    "--mmproj" => {
                        cfg.mmproj_path = Some(val.clone());
                        cfg.bundle_mode = true;
                    }
                    "--mtp" => {
                        cfg.mtp_path = Some(val.clone());
                        cfg.bundle_mode = true;
                    }
                    "--ple" => {
                        cfg.ple_path = Some(val.clone());
                        cfg.bundle_mode = true;
                    }
                    "--exp-store" => {
                        cfg.exp_store_path = Some(PathBuf::from(val));
                        cfg.bundle_mode = true;
                    }
                    "--cache-dir" => cfg.cache_dir = Some(PathBuf::from(val)),
                    "--profile" => match OperatingProfile::parse(val) {
                        Some(p) => cfg.profile = p,
                        None => {
                            eprintln!("Unsupported --profile: {val}");
                            return ExitCode::from(2);
                        }
                    },
                    "--mtp-policy" => {
                        cfg.mtp_policy = match val.trim().to_ascii_lowercase().as_str() {
                            "auto" => MtpPolicy::Auto,
                            "enable" | "on" | "force" => MtpPolicy::ForceEnable,
                            "disable" | "off" => MtpPolicy::ForceDisable,
                            _ => {
                                eprintln!("Unsupported --mtp-policy: {val}");
                                return ExitCode::from(2);
                            }
                        };
                    }
                    "--auth-token" => cfg.auth_token = Some(val.clone()),
                    "--cors-origin" => cfg.cors_origin = Some(val.clone()),
                    "--port" => match val.parse::<u16>() {
                        Ok(p) => cfg.port = p,
                        Err(_) => {
                            eprintln!("Invalid --port: {val}");
                            return ExitCode::from(2);
                        }
                    },
                    "--max-tokens" => match val.parse::<usize>() {
                        Ok(n) if n > 0 => cfg.default_max_tokens = n,
                        _ => {
                            eprintln!("Invalid --max-tokens: {val}");
                            return ExitCode::from(2);
                        }
                    },
                    "--ctx" => match val.parse::<usize>() {
                        Ok(n) if n >= 16 => cfg.context_len = n,
                        _ => {
                            eprintln!("Invalid --ctx: {val}");
                            return ExitCode::from(2);
                        }
                    },
                    "--kv" => match KvCacheDtype::parse(val) {
                        Some(d) => cfg.kv_dtype = d,
                        None => {
                            eprintln!("Unsupported --kv dtype: {val}");
                            return ExitCode::from(2);
                        }
                    },
                    _ => unreachable!(),
                }
                i += 2;
            }
            other => {
                eprintln!("Unknown flag for serve: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let state = match ServerState::initialize(cfg.clone()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            print_serve_usage();
            return ExitCode::from(2);
        }
    };

    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = match TcpListener::bind(&bind_addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("Failed to bind {bind_addr}: {e}");
            return ExitCode::from(1);
        }
    };
    let local_addr: SocketAddr = listener
        .local_addr()
        .unwrap_or_else(|_| ([127, 0, 0, 1], cfg.port).into());
    println!(
        "PocketNPU OpenAI-compatible HTTP server listening on http://{local_addr} (model={}, profile={}, auth={})",
        state.model_id,
        state.cfg.profile.as_str(),
        if state.cfg.auth_token.is_some() {
            "bearer"
        } else {
            "none"
        }
    );
    println!(
        "Routes: GET / (Web UI) | GET /health | GET /v1/models | POST /v1/completions | POST /v1/chat/completions | POST /v1/embeddings"
    );

    if let Err(e) = serve_requests_on_listener(&listener, &state, None) {
        eprintln!("HTTP server error: {e}");
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}

fn print_serve_usage() {
    println!(
        "Usage: pocketnpu serve (--model <FILE_OR_BUNDLE> | --self-test) [OPTIONS]\n\
         \n\
         Options:\n\
           --host <ADDR>           Bind IP/host (default: 127.0.0.1)\n\
           --port <PORT>           Bind TCP port (default: 8080)\n\
           --bundle                Auto-discover split shards / mmproj / mtp / ple bundle\n\
           --mmproj <PATH>         Optional multimodal projector GGUF\n\
           --mtp <PATH>            Optional external MTP head GGUF\n\
           --ple <PATH>            Optional external PLE/Engram table GGUF\n\
           --exp-store <PATH>      Optional .pnpu-exp contiguous expert store\n\
           --cache-dir <DIR>       Persistent local block cache directory\n\
           --profile <NAME>        Operating profile (default: balanced)\n\
           --mtp-policy <MODE>     auto | enable | disable (default: auto)\n\
           --no-thinking           Disable Qwen4 <think> blocks\n\
           --auth-token <TOKEN>    Require Bearer auth on /v1/* routes (or env POCKETNPU_AUTH_TOKEN)\n\
           --cors-origin <ORIGIN>  Explicit CORS origin allowlist (default: localhost-only)\n\
           --allow-insecure-remote Allow non-loopback bind without --auth-token\n\
           --max-tokens <N>        Default completion max tokens (default: 64)\n\
           --ctx <N>               Context length / KV cache size (default: 512)\n\
           --kv <f16|q8_0>         KV cache dtype (default: q8_0)\n\
           --vulkan-prefill        Try Vulkan for Q8_0/F32 batches of 8+ rows, with device and Q8 timing checks\n\
           --no-pack               Ignore optional .pnpu-pack sidecar"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_stream_sink_stops_generation() {
        let state = ServerState::initialize(ServeConfig {
            self_test: true,
            context_len: 64,
            default_max_tokens: 16,
            ..Default::default()
        })
        .unwrap();
        let cfg = state.make_gen_config(
            "hello".into(),
            None,
            Vec::new(),
            true,
            &RequestSampling::default(),
        );
        let mut calls = 0;
        let (result, _) = state
            .run_generation_with_hooks(&[], Some("hello"), &[], &cfg, None, |_| {
                calls += 1;
                false
            })
            .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(result.stop_reason, "cancelled");
    }

    fn send_http(addr: SocketAddr, raw_req: &str) -> (u16, serde_json::Value) {
        let mut stream = TcpStream::connect(addr).expect("connect to localhost server");
        stream.write_all(raw_req.as_bytes()).expect("write request");
        stream.flush().expect("flush");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).expect("read response");
        let (head, body) = resp.split_once("\r\n\r\n").expect("valid HTTP response");
        let status_line = head.lines().next().unwrap_or("");
        let code = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);
        let json: serde_json::Value = serde_json::from_str(body).expect("valid JSON body");
        (code, json)
    }

    #[test]
    fn openai_http_server_serves_health_models_and_chat_completions() {
        let cfg = ServeConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            self_test: true,
            default_max_tokens: 6,
            context_len: 32,
            ..ServeConfig::default()
        };
        let state = ServerState::initialize(cfg).expect("init synthetic server state");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();

        let handle = std::thread::spawn(move || {
            serve_requests_on_listener(&listener, &state, Some(4)).expect("serve 4 requests");
        });

        let (code_h, body_h) = send_http(
            addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(code_h, 200);
        assert_eq!(body_h["status"].as_str(), Some("ok"));

        let (code_m, body_m) = send_http(
            addr,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(code_m, 200);
        assert_eq!(
            body_m["data"][0]["id"].as_str(),
            Some("pocketnpu-synthetic-qwen2")
        );

        let chat_payload = serde_json::json!({
            "model": "pocketnpu-synthetic-qwen2",
            "messages": [
                {"role": "user", "content": "hello pocket"}
            ],
            "max_tokens": 4,
            "temperature": 0.0
        })
        .to_string();
        let chat_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\n\
             Host: localhost\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n{}",
            chat_payload.len(),
            chat_payload
        );
        let (code_c, body_c) = send_http(addr, &chat_req);
        assert_eq!(code_c, 200, "chat response: {body_c}");
        assert!(body_c["choices"][0]["message"]["content"].is_string());
        assert!(body_c["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0);
        assert!(body_c["pocketnpu"]["thermal_regime"].is_string());

        let emb_payload = serde_json::json!({
            "input": "pocketnpu universal engine",
            "normalize": true
        })
        .to_string();
        let emb_req = format!(
            "POST /v1/embeddings HTTP/1.1\r\n\
             Host: localhost\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n{}",
            emb_payload.len(),
            emb_payload
        );
        let (code_e, body_e) = send_http(addr, &emb_req);
        assert_eq!(code_e, 200);
        assert_eq!(body_e["object"].as_str(), Some("list"));
        assert!(!body_e["data"][0]["embedding"]
            .as_array()
            .expect("embedding array")
            .is_empty());

        handle.join().expect("server thread finishes cleanly");
    }

    #[test]
    fn http_server_rejects_ambiguous_or_unsupported_framing() {
        let cfg = ServeConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            self_test: true,
            ..ServeConfig::default()
        };
        let state = ServerState::initialize(cfg).expect("init synthetic server state");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().expect("listener address");

        let handle = std::thread::spawn(move || {
            serve_requests_on_listener(&listener, &state, Some(2)).expect("serve 2 requests");
        });

        let (invalid_length, _) = send_http(
            addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nContent-Length: nope\r\n\r\n",
        );
        assert_eq!(invalid_length, 400);

        let (chunked, _) = send_http(
            addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n",
        );
        assert_eq!(chunked, 400);

        handle.join().expect("server thread finishes cleanly");
    }

    #[test]
    fn openai_http_server_streams_sse_chat_completions() {
        let cfg = ServeConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            self_test: true,
            default_max_tokens: 4,
            context_len: 32,
            ..ServeConfig::default()
        };
        let state = ServerState::initialize(cfg).expect("init synthetic server state");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().expect("listener address");

        let handle = std::thread::spawn(move || {
            serve_requests_on_listener(&listener, &state, Some(1)).expect("serve 1 SSE request");
        });

        let chat_payload = serde_json::json!({
            "model": "pocketnpu-synthetic-qwen2",
            "messages": [{"role": "user", "content": "hello pocket"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": true
        })
        .to_string();
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\n\
             Host: localhost\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n{}",
            chat_payload.len(),
            chat_payload
        );
        let mut stream = TcpStream::connect(addr).expect("connect SSE");
        stream.write_all(req.as_bytes()).expect("write request");
        stream.flush().expect("flush");
        let mut raw_resp = String::new();
        stream
            .read_to_string(&mut raw_resp)
            .expect("read SSE stream");
        let (head, body) = raw_resp
            .split_once("\r\n\r\n")
            .expect("valid HTTP SSE response");
        assert!(head.contains("200 OK"), "head={head}");
        assert!(head.contains("text/event-stream"), "head={head}");
        assert!(body.contains("\"chat.completion.chunk\""), "body={body}");
        assert!(!body.contains("\"error\":"), "body={body}");
        assert!(body.contains("\"completion_tokens\":"), "body={body}");
        assert!(body.contains("data: [DONE]"), "body={body}");

        handle.join().expect("server thread finishes cleanly");
    }

    #[test]
    fn http_server_enforces_bearer_auth_cors_and_fails_closed_on_remote_bind() {
        let remote_no_auth = ServeConfig {
            host: "0.0.0.0".to_string(),
            port: 0,
            self_test: true,
            auth_token: None,
            allow_insecure_remote: false,
            ..ServeConfig::default()
        };
        assert!(ServerState::initialize(remote_no_auth).is_err());

        let cfg = ServeConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            self_test: true,
            auth_token: Some("secret-token-42".to_string()),
            default_max_tokens: 4,
            context_len: 32,
            ..ServeConfig::default()
        };
        let state = ServerState::initialize(cfg).expect("init authenticated server");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().unwrap();

        let handle = std::thread::spawn(move || {
            serve_requests_on_listener(&listener, &state, Some(4)).expect("serve 4 requests");
        });

        let (code_h, _) = send_http(
            addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(code_h, 200);

        let (code_noauth, _) = send_http(
            addr,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(code_noauth, 401);

        let (code_cors_bad, _) = send_http(
            addr,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\nAuthorization: Bearer secret-token-42\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(code_cors_bad, 403);

        let (code_ok, _) = send_http(
            addr,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nOrigin: http://localhost:3000\r\nAuthorization: Bearer secret-token-42\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(code_ok, 200);

        handle.join().expect("server finishes cleanly");
    }

    #[test]
    fn http_server_serves_web_ui_on_root() {
        let cfg = ServeConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            self_test: true,
            auth_token: Some("secret-token-42".to_string()),
            ..ServeConfig::default()
        };
        let state = ServerState::initialize(cfg).expect("init server with web ui");
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().unwrap();

        let handle = std::thread::spawn(move || {
            serve_requests_on_listener(&listener, &state, Some(2)).expect("serve 2 requests");
        });

        let mut stream = TcpStream::connect(addr).expect("connect to localhost");
        stream
            .write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        let (head, body) = resp.split_once("\r\n\r\n").unwrap();
        assert!(head.contains("200 OK"), "head={head}");
        assert!(head.contains("text/html; charset=utf-8"), "head={head}");
        assert!(body.contains("<title>PocketNPU"), "body={body}");

        let (code_noauth, _) = send_http(
            addr,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(code_noauth, 401);

        handle.join().expect("server finishes cleanly");
    }

    #[test]
    fn reasoning_effort_parses_and_updates_without_resetting_state() {
        let cfg = ServeConfig {
            self_test: true,
            default_max_tokens: 64,
            ..ServeConfig::default()
        };
        let state = ServerState::initialize(cfg).unwrap();
        assert_eq!(ReasoningEffort::parse("off"), Some(ReasoningEffort::Off));
        assert_eq!(ReasoningEffort::parse("low"), Some(ReasoningEffort::Low));
        assert_eq!(ReasoningEffort::parse("high"), Some(ReasoningEffort::High));
        assert_eq!(
            ReasoningEffort::parse("xhigh"),
            Some(ReasoningEffort::XHigh)
        );
        assert_eq!(ReasoningEffort::parse("bogus"), None);

        let body = br#"{"messages":[{"role":"user","content":"/effort xhigh explain gravity"}]}"#;
        let parsed = state
            .parse_endpoint_request("/v1/chat/completions", body)
            .unwrap();
        assert_eq!(*state.effort.lock().unwrap(), ReasoningEffort::XHigh);
        assert!(parsed.gen_cfg.max_tokens >= 1024);
        assert_eq!(parsed.chat_messages[0].content, "explain gravity");

        let body_off = br#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"off"}"#;
        let parsed_off = state
            .parse_endpoint_request("/v1/chat/completions", body_off)
            .unwrap();
        assert_eq!(*state.effort.lock().unwrap(), ReasoningEffort::Off);
        assert_eq!(parsed_off.gen_cfg.max_tokens, 64);
    }
}
