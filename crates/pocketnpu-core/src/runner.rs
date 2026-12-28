//! Phase 6 end-to-end streaming inference runner binding GGUF weights, `.pnpu-pack` sidecar,
//! tokenizer, KV cache, asymmetric prefill / big-core-pinned decode `ClusterPool`s, and sampling.

mod lookup;

use std::path::Path;
use std::time::{Duration, Instant};

use serde::Serialize;

use crate::gguf::{GgufTokenizerData, TransformerConfig};
use crate::kv_cache::{KvCache, KvCacheError, PREFILL_TILE_Q};
use crate::loader::{LoaderError, MappedGgufFile, MemoryGatePolicy};
use crate::memory::KvCacheDtype;
use crate::pack::MappedPnpuPack;
use crate::pool::{ClusterPool, DecodeAffinity};
use crate::sampler::{sample_next_token, SamplingParams, SimpleRng};
use crate::scheduler::{non_big_decode_cores, ClusterExecutionPlan, ThermalThrottleController};
use crate::tokenizer::{ChatMessage, StreamingDecoder, Tokenizer, TokenizerError, TokenizerKind};
use crate::transformer::{
    build_synthetic_transformer_gguf, PrefillGemmBackend, SynthPreset, TempFileGuard,
    TransformerError, TransformerModel, TransformerScratch,
};
use pocketnpu_hw::HardwareProfile;

#[derive(Debug)]
pub enum RunnerError {
    Transformer(TransformerError),
    KvCache(KvCacheError),
    Tokenizer(TokenizerError),
    Loader(LoaderError),
    EmptyPrompt,
    ContextLimit {
        prompt_tokens: usize,
        capacity: usize,
    },
}

impl From<TransformerError> for RunnerError {
    fn from(e: TransformerError) -> Self {
        Self::Transformer(e)
    }
}

impl From<KvCacheError> for RunnerError {
    fn from(e: KvCacheError) -> Self {
        Self::KvCache(e)
    }
}

impl From<TokenizerError> for RunnerError {
    fn from(e: TokenizerError) -> Self {
        Self::Tokenizer(e)
    }
}

impl From<LoaderError> for RunnerError {
    fn from(e: LoaderError) -> Self {
        Self::Loader(e)
    }
}

impl std::fmt::Display for RunnerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Transformer(e) => write!(f, "transformer error: {e}"),
            Self::KvCache(e) => write!(f, "KV cache error: {e}"),
            Self::Tokenizer(e) => write!(f, "tokenizer error: {e}"),
            Self::Loader(e) => write!(f, "loader error: {e}"),
            Self::ContextLimit {
                prompt_tokens,
                capacity,
            } => write!(
                f,
                "prompt contains {prompt_tokens} tokens but context capacity is {capacity}"
            ),
            Self::EmptyPrompt => write!(f, "prompt produced zero tokens"),
        }
    }
}

impl std::error::Error for RunnerError {}

/// Runtime configuration for end-to-end streaming inference.
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    pub prompt: String,
    pub system: Option<String>,
    /// Optional structured conversation turns (`system`/`user`/`assistant`). When non-empty
    /// and `raw_prompt == false`, takes precedence over `(system, prompt)`.
    pub chat_messages: Vec<ChatMessage>,
    pub raw_prompt: bool,
    pub max_tokens: usize,
    pub context_len: usize,
    pub kv_dtype: KvCacheDtype,
    pub sampling: SamplingParams,
    pub show_special: bool,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            prompt: "hello world".to_string(),
            system: None,
            chat_messages: Vec::new(),
            raw_prompt: false,
            max_tokens: 64,
            context_len: 512,
            kv_dtype: KvCacheDtype::F16,
            sampling: SamplingParams::default(),
            show_special: false,
        }
    }
}

/// Complete telemetry and generated text returned after a streaming run completes.
#[derive(Debug, Clone, Serialize)]
pub struct GenerationResult {
    pub arch: String,
    pub tokenizer_kind: String,
    pub used_pack: bool,
    pub prompt_tokens: usize,
    pub reused_prompt_tokens: usize,
    pub context_capacity: usize,
    pub omitted_turns: usize,
    pub generated_tokens: usize,
    pub generated_token_ids: Vec<usize>,
    pub text: String,
    pub stop_reason: String,
    /// Time to first generated token in ms. Zero if no token was produced.
    pub ttft_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub prefill_tok_per_sec: f64,
    pub decode_tok_per_sec: f64,
    pub thermal_regime: String,
    pub thermal_throttle_events: usize,
    /// Additional target-model input rows evaluated by prompt lookup.
    pub lookup_drafted: usize,
    /// Decode forwards avoided after matching target-model selections.
    pub lookup_accepted: usize,
    /// Extra resident bytes used by the optional ARM64 decode layout.
    pub stripe_bytes: usize,
    /// One-time layout construction, included in TTFT.
    pub stripe_setup_ms: f64,
}

/// Persistent prompt + KV cache session reused across consecutive multi-turn requests.
pub struct PrefixKvState {
    model_key: Option<crate::loader::MappingKey>,
    arch: String,
    n_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    kv_dtype: KvCacheDtype,
    kv: KvCache,
    scratch: TransformerScratch,
    cached_token_ids: Vec<usize>,
    #[cfg(target_arch = "aarch64")]
    tiles: Option<crate::transformer::DecodeTiles>,
}

impl PrefixKvState {
    /// Tokens currently resident in the cached KV sequence (`0..kv.seq_len()`).
    pub fn cached_tokens(&self) -> &[usize] {
        &self.cached_token_ids
    }

    /// Clear committed sequence state without freeing KV or scratch buffers.
    pub fn reset(&mut self) {
        self.kv.reset();
        self.cached_token_ids.clear();
        #[cfg(target_arch = "aarch64")]
        {
            self.tiles = None;
        }
    }

    fn matches(
        &self,
        model_key: Option<&crate::loader::MappingKey>,
        cfg: &TransformerConfig,
        kv_dtype: KvCacheDtype,
        min_seq_cap: usize,
    ) -> bool {
        self.model_key.as_ref() == model_key
            && self.arch == cfg.arch
            && self.n_layers == cfg.n_layers
            && self.n_kv_heads == cfg.n_kv_heads
            && self.head_dim == cfg.head_dim
            && self.vocab_size == cfg.vocab_size
            && self.kv_dtype == kv_dtype
            && self.kv.max_seq_len() >= min_seq_cap
    }
}

fn common_prefix_len(a: &[usize], b: &[usize]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

// Validate the complete request before looking up text or allocating the
// contiguous image/text matrix. Some projectors include extra separator
// tokens, so use the reported embedding count for sizing.
fn multimodal_prompt_shape(
    images: &[crate::vision_vlm::EncodedImageTokens],
    text_tokens: usize,
    markers_per_image: usize,
    d: usize,
    capacity: usize,
) -> Result<(usize, usize), RunnerError> {
    let mut tokens = text_tokens;
    for enc in images {
        if enc.n_tokens == 0
            || d == 0
            || enc.embed_dim != d
            || enc.n_tokens.checked_mul(d) != Some(enc.embeddings.len())
        {
            return Err(RunnerError::Transformer(TransformerError::ShapeMismatch {
                tensor: "encoded_image.embeddings".to_string(),
                expected: format!("{} x {d}", enc.n_tokens),
                actual: format!("len={} (embed_dim={})", enc.embeddings.len(), enc.embed_dim),
            }));
        }
        tokens = tokens
            .saturating_add(markers_per_image)
            .saturating_add(enc.n_tokens);
    }
    if tokens > capacity {
        return Err(RunnerError::ContextLimit {
            prompt_tokens: tokens,
            capacity,
        });
    }
    let elements = tokens
        .checked_mul(d)
        .ok_or_else(|| TransformerError::ShapeMismatch {
            tensor: "multimodal.embeddings".into(),
            expected: "representable embedding count".into(),
            actual: format!("{tokens} x {d}"),
        })?;
    Ok((tokens, elements))
}

/// Run end-to-end prompt prefill + streaming token generation using `ClusterExecutionPlan`
/// (asymmetric big+LITTLE prefill and big-core-pinned decode) with OOM-gated KV allocation.
#[allow(clippy::too_many_arguments)]
pub fn generate_from_mapped<F>(
    mapped: &MappedGgufFile,
    pack: Option<&MappedPnpuPack>,
    tok_data: &GgufTokenizerData,
    plan: &ClusterExecutionPlan,
    hw: &HardwareProfile,
    config: &GenerationConfig,
    on_piece: F,
) -> Result<GenerationResult, RunnerError>
where
    F: FnMut(&str),
{
    generate_from_mapped_with_session(
        mapped, pack, tok_data, plan, hw, config, None, None, on_piece,
    )
}

/// Run end-to-end streaming inference with an optional hardware `PrefillGemmBackend` (e.g. Vulkan).
#[allow(clippy::too_many_arguments)]
pub fn generate_from_mapped_with_backend<F>(
    mapped: &MappedGgufFile,
    pack: Option<&MappedPnpuPack>,
    tok_data: &GgufTokenizerData,
    plan: &ClusterExecutionPlan,
    hw: &HardwareProfile,
    config: &GenerationConfig,
    prefill_backend: Option<&mut dyn PrefillGemmBackend>,
    on_piece: F,
) -> Result<GenerationResult, RunnerError>
where
    F: FnMut(&str),
{
    generate_from_mapped_with_session(
        mapped,
        pack,
        tok_data,
        plan,
        hw,
        config,
        None,
        prefill_backend,
        on_piece,
    )
}

/// Run end-to-end streaming inference reusing a persistent `PrefixKvState` across turns when valid.
#[allow(clippy::too_many_arguments)]
pub fn generate_from_mapped_with_session<F>(
    mapped: &MappedGgufFile,
    pack: Option<&MappedPnpuPack>,
    tok_data: &GgufTokenizerData,
    plan: &ClusterExecutionPlan,
    hw: &HardwareProfile,
    config: &GenerationConfig,
    session: Option<&mut Option<PrefixKvState>>,
    prefill_backend: Option<&mut dyn PrefillGemmBackend>,
    on_piece: F,
) -> Result<GenerationResult, RunnerError>
where
    F: FnMut(&str),
{
    generate_from_mapped_with_session_cancellable(
        mapped,
        pack,
        tok_data,
        plan,
        hw,
        config,
        session,
        prefill_backend,
        on_piece,
        || false,
    )
}

/// Run end-to-end streaming inference with persistent `PrefixKvState` and lock-free cancellation polling.
#[allow(clippy::too_many_arguments)]
pub fn generate_from_mapped_with_session_cancellable<F, C>(
    mapped: &MappedGgufFile,
    pack: Option<&MappedPnpuPack>,
    tok_data: &GgufTokenizerData,
    plan: &ClusterExecutionPlan,
    hw: &HardwareProfile,
    config: &GenerationConfig,
    session: Option<&mut Option<PrefixKvState>>,
    prefill_backend: Option<&mut dyn PrefillGemmBackend>,
    on_piece: F,
    cancelled: C,
) -> Result<GenerationResult, RunnerError>
where
    F: FnMut(&str),
    C: FnMut() -> bool,
{
    let mut runtime = InferenceRuntime::new(mapped, pack, tok_data, plan, hw)?;
    let model_key = session.as_ref().map(|_| mapped.session_key.clone());
    runtime.run_with_vision(
        config,
        &[],
        &[],
        &[],
        &[],
        &[],
        session,
        model_key,
        prefill_backend,
        on_piece,
        cancelled,
    )
}

/// Run multimodal streaming inference on a dense `TransformerModel` using pre-encoded visual
/// embeddings inserted around `(prefix_tokens, suffix_tokens)`.
#[allow(clippy::too_many_arguments)]
pub fn generate_multimodal_from_mapped_with_session_cancellable<F, C>(
    mapped: &MappedGgufFile,
    pack: Option<&MappedPnpuPack>,
    tok_data: &GgufTokenizerData,
    plan: &ClusterExecutionPlan,
    hw: &HardwareProfile,
    config: &GenerationConfig,
    prefix_tokens: &[usize],
    before_image_tokens: &[usize],
    encoded_images: &[crate::vision_vlm::EncodedImageTokens],
    after_image_tokens: &[usize],
    suffix_tokens: &[usize],
    session: Option<&mut Option<PrefixKvState>>,
    prefill_backend: Option<&mut dyn PrefillGemmBackend>,
    on_piece: F,
    cancelled: C,
) -> Result<GenerationResult, RunnerError>
where
    F: FnMut(&str),
    C: FnMut() -> bool,
{
    let mut runtime = InferenceRuntime::new(mapped, pack, tok_data, plan, hw)?;
    let model_key = session.as_ref().map(|_| mapped.session_key.clone());
    runtime.run_with_vision(
        config,
        prefix_tokens,
        before_image_tokens,
        encoded_images,
        after_image_tokens,
        suffix_tokens,
        session,
        model_key,
        prefill_backend,
        on_piece,
        cancelled,
    )
}

/// Prepared CPU inference runtime. The caller owns the mappings for its lifetime.
/// Repeated generate calls reuse workers, tokenizer, bound weights and a private KV session.
pub struct InferenceRuntime<'a> {
    model: TransformerModel<'a>,
    tokenizer: Tokenizer,
    hw: &'a HardwareProfile,
    plan: &'a ClusterExecutionPlan,
    prefill_weights: Vec<u32>,
    prefill_pool: Option<ClusterPool>,
    decode_pool: Option<ClusterPool>,
    session: Option<PrefixKvState>,
    trim_chat: bool,
    lookahead: usize,
    #[cfg(target_arch = "aarch64")]
    stripe_bytes: usize,
    #[cfg(target_arch = "aarch64")]
    mapped_bytes: usize,
}

impl<'a> InferenceRuntime<'a> {
    /// Prepare a mapped model and release its temporary vocabulary metadata before serving.
    pub fn from_mapped(
        mapped: &'a MappedGgufFile,
        pack: Option<&'a MappedPnpuPack>,
        plan: &'a ClusterExecutionPlan,
        hw: &'a HardwareProfile,
    ) -> Result<Self, RunnerError> {
        Self::new(mapped, pack, &mapped.tokenizer_data()?, plan, hw)
    }

    pub fn new(
        mapped: &'a MappedGgufFile,
        pack: Option<&'a MappedPnpuPack>,
        tok_data: &GgufTokenizerData,
        plan: &'a ClusterExecutionPlan,
        hw: &'a HardwareProfile,
    ) -> Result<Self, RunnerError> {
        let model = TransformerModel::bind(mapped, pack)?;
        let tokenizer = Tokenizer::from_gguf_data(tok_data)?;
        // Configure cluster pools directly from calibrated ClusterExecutionPlan.
        let mut prefill_cores: Vec<usize> = plan
            .prefill_shares
            .iter()
            .filter(|s| s.weight_permille > 0)
            .map(|s| s.core_id)
            .collect();
        if let Ok(raw) = std::env::var("POCKETNPU_PREFILL_THREADS") {
            if let Ok(limit) = raw.trim().parse::<usize>() {
                if limit > 0 && limit < prefill_cores.len() {
                    prefill_cores.truncate(limit);
                }
            }
        }
        let prefill_weights: Vec<u32> = plan
            .prefill_shares
            .iter()
            .filter(|s| s.weight_permille > 0)
            .map(|s| s.weight_permille)
            .collect();
        // On DOTPROD devices prompt batches can share each weight load
        // across four activation rows. Decode selects its own row grouping.
        let use_k_prefill_tiles =
            hw.cpu.isa.dotprod && plan.decode_cores.len() >= 2 && !hw.cpu.clusters.is_empty();
        let prefill_override = std::env::var_os("POCKETNPU_PREFILL_THREADS").is_some();
        // Use dynamic work sharing on the Snapdragon 695 only for K-quant models where
        // bit-unpacking benefits from all 8 cores; Q8_0 prefill is faster on 2xA78 alone.
        let wide_k = hw.system.soc_model.as_deref() == Some("SM6375")
            && hw.cpu.isa.dotprod
            && plan.decode_cores.len() == 2
            && prefill_cores.len() > 2
            && (model.uses_k_quant_weights() || prefill_override);
        let heterogeneous_big_cluster = cfg!(all(
            target_arch = "aarch64",
            any(target_os = "linux", target_os = "android")
        )) && hw.cpu.clusters.len() > 1
            && plan.decode_cores.len() >= 2;
        let prefill_pool = ((wide_k || !heterogeneous_big_cluster) && !prefill_cores.is_empty())
            .then(|| ClusterPool::for_inference(&prefill_cores, wide_k, use_k_prefill_tiles));
        let decode_pool = (!plan.decode_cores.is_empty()).then(|| {
            ClusterPool::for_decode(
                &plan.decode_cores,
                hw.system.soc_model.as_deref() == Some("SM6375") && hw.cpu.isa.dotprod,
                use_k_prefill_tiles,
            )
        });
        Ok(Self {
            model,
            tokenizer,
            hw,
            plan,
            prefill_weights,
            prefill_pool,
            decode_pool,
            session: None,
            trim_chat: false,
            #[cfg(target_arch = "aarch64")]
            stripe_bytes: Default::default(),
            #[cfg(target_arch = "aarch64")]
            mapped_bytes: mapped.file_len(),
            lookahead: std::env::var("POCKETNPU_LOOKAHEAD")
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or_default(),
        })
    }

    /// Reserve response space by dropping complete old turns in interactive chat sessions.
    pub fn with_chat_budget(mut self) -> Self {
        self.trim_chat = true;
        self
    }

    pub fn cached_tokens(&self) -> &[usize] {
        self.session
            .as_ref()
            .map_or(&[], PrefixKvState::cached_tokens)
    }

    pub fn reset(&mut self) {
        if let Some(state) = &mut self.session {
            state.reset();
        }
    }

    /// Opt into greedy prompt lookup with up to three draft tokens. Zero disables it.
    pub fn with_lookahead(mut self, tokens: usize) -> Self {
        self.lookahead = tokens;
        self
    }

    pub fn uses_pack(&self) -> bool {
        self.model.packed_tensors_bound() > 0
    }

    pub fn generate<F: FnMut(&str)>(
        &mut self,
        config: &GenerationConfig,
        backend: Option<&mut dyn PrefillGemmBackend>,
        on_piece: F,
    ) -> Result<GenerationResult, RunnerError> {
        self.generate_cancellable(config, backend, on_piece, || false)
    }

    /// Interrupt between prefill layers and decode steps, preserving fully evaluated KV entries.
    pub fn generate_cancellable<F: FnMut(&str), C: FnMut() -> bool>(
        &mut self,
        config: &GenerationConfig,
        backend: Option<&mut dyn PrefillGemmBackend>,
        on_piece: F,
        cancelled: C,
    ) -> Result<GenerationResult, RunnerError> {
        let mut session = self.session.take();
        let result = self.run_with_vision(
            config,
            &[],
            &[],
            &[],
            &[],
            &[],
            Some(&mut session),
            None,
            backend,
            on_piece,
            cancelled,
        );
        if result.is_ok()
            || matches!(
                &result,
                Err(RunnerError::ContextLimit { .. } | RunnerError::EmptyPrompt)
            )
        {
            self.session = session;
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn run_with_vision<F: FnMut(&str), C: FnMut() -> bool>(
        &mut self,
        config: &GenerationConfig,
        vision_prefix: &[usize],
        before_image_tokens: &[usize],
        encoded_images: &[crate::vision_vlm::EncodedImageTokens],
        after_image_tokens: &[usize],
        vision_suffix: &[usize],
        session: Option<&mut Option<PrefixKvState>>,
        model_key: Option<crate::loader::MappingKey>,
        mut prefill_backend: Option<&mut dyn PrefillGemmBackend>,
        mut on_piece: F,
        mut cancelled: C,
    ) -> Result<GenerationResult, RunnerError> {
        let request_started = Instant::now();
        let model = &self.model;
        let tokenizer = &self.tokenizer;
        let hw = self.hw;
        let plan = self.plan;
        let cfg = model.config();
        let seq_cap = config.context_len.min(cfg.max_seq_len);
        let turns = &config.chat_messages;
        let chat = !config.raw_prompt && !turns.is_empty();
        let encode = |prompt: &str| {
            let explicit_bos = !config.raw_prompt
                && tokenizer
                    .bos_token_id()
                    .and_then(|id| tokenizer.token_piece(id))
                    .is_some_and(|piece| !piece.is_empty() && prompt.starts_with(piece));
            tokenizer.encode(prompt, tokenizer.default_add_bos() && !explicit_bos)
        };
        let mut mm_embeddings: Option<Vec<f32>> = None;
        let mut prompt_ids = if !encoded_images.is_empty() {
            let d = cfg.embed_dim;
            let (total_toks, elements) = multimodal_prompt_shape(
                encoded_images,
                vision_prefix.len().saturating_add(vision_suffix.len()),
                before_image_tokens
                    .len()
                    .saturating_add(after_image_tokens.len()),
                d,
                seq_cap,
            )?;
            let mut ids = Vec::new();
            let mut embs = Vec::new();
            let reserve_error = |e| LoaderError::Io(std::io::Error::other(e));
            ids.try_reserve_exact(total_toks).map_err(reserve_error)?;
            embs.try_reserve_exact(elements).map_err(reserve_error)?;
            let push_tok = |ids: &mut Vec<usize>,
                            embs: &mut Vec<f32>,
                            tid: usize|
             -> Result<(), RunnerError> {
                let off = embs.len();
                embs.resize(off + d, 0.0);
                model.lookup_token(tid, &mut embs[off..off + d])?;
                ids.push(tid);
                Ok(())
            };
            for &tid in vision_prefix {
                push_tok(&mut ids, &mut embs, tid)?;
            }
            for (img_idx, enc) in encoded_images.iter().enumerate() {
                for &tid in before_image_tokens {
                    push_tok(&mut ids, &mut embs, tid)?;
                }
                embs.extend_from_slice(&enc.embeddings);
                let sentinel = cfg.vocab_size.saturating_add(img_idx + 1);
                ids.resize(ids.len() + enc.n_tokens, sentinel);
                for &tid in after_image_tokens {
                    push_tok(&mut ids, &mut embs, tid)?;
                }
            }
            for &tid in vision_suffix {
                push_tok(&mut ids, &mut embs, tid)?;
            }
            mm_embeddings = Some(embs);
            ids
        } else if config.raw_prompt {
            encode(&config.prompt)
        } else if chat {
            encode(&tokenizer.format_chat_messages(&cfg.arch, turns))
        } else {
            encode(&tokenizer.format_chat_prompt(
                &cfg.arch,
                config.system.as_deref(),
                &config.prompt,
            ))
        };
        let mut omitted_turns = 0;
        let budget = seq_cap.saturating_sub(config.max_tokens);
        if mm_embeddings.is_none() && self.trim_chat && chat && prompt_ids.len() > budget {
            let first = turns.iter().take_while(|m| m.role == "system").count();
            // Only complete user/assistant pairs before the newest turn may be removed.
            let pairs = turns[first..]
                .as_chunks::<2>()
                .0
                .iter()
                .take_while(|p| p[0].role == "user" && p[1].role == "assistant")
                .count()
                .min(turns.len().saturating_sub(first + 1) / 2);
            if pairs > 0 {
                let encode_suffix = |drop_count: usize| {
                    let keep: Vec<_> = turns[..first]
                        .iter()
                        .chain(&turns[first + 2 * drop_count..])
                        .cloned()
                        .collect();
                    encode(&tokenizer.format_chat_messages(&cfg.arch, &keep))
                };
                let mut lo = 1;
                let mut hi = pairs;
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    if encode_suffix(mid).len() <= budget {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                omitted_turns = lo;
                prompt_ids = encode_suffix(lo);
            }
        }
        if prompt_ids.len() > seq_cap
            || (self.trim_chat && chat && config.max_tokens > 0 && prompt_ids.len() == seq_cap)
        {
            return Err(RunnerError::ContextLimit {
                prompt_tokens: prompt_ids.len(),
                capacity: seq_cap,
            });
        }
        if prompt_ids.is_empty() {
            prompt_ids.push(tokenizer.bos_token_id().ok_or(RunnerError::EmptyPrompt)?);
            if seq_cap == 0 {
                return Err(RunnerError::ContextLimit {
                    prompt_tokens: 1,
                    capacity: 0,
                });
            }
        }
        let persistent_mode = session.is_some();
        let mut local_session: Option<PrefixKvState> = None;
        let slot = match session {
            Some(ext) => ext,
            None => &mut local_session,
        };
        if slot
            .as_ref()
            .is_none_or(|s| !s.matches(model_key.as_ref(), cfg, config.kv_dtype, seq_cap))
        {
            let kv = KvCache::new_checked(
                cfg.n_layers,
                seq_cap,
                cfg.n_kv_heads,
                cfg.head_dim,
                config.kv_dtype,
                &hw.memory,
                MemoryGatePolicy::Safe,
            )?;
            let max_prefill_batch = if hw.memory.available_kib >= 1_500_000 {
                512
            } else if hw.memory.available_kib >= 1_000_000 {
                256
            } else {
                PREFILL_TILE_Q.max(1)
            };
            let batch_cap = if persistent_mode {
                PREFILL_TILE_Q.max(1)
            } else {
                prompt_ids.len().clamp(1, max_prefill_batch)
            };
            *slot = Some(PrefixKvState {
                model_key,
                arch: cfg.arch.clone(),
                n_layers: cfg.n_layers,
                n_kv_heads: cfg.n_kv_heads,
                head_dim: cfg.head_dim,
                vocab_size: cfg.vocab_size,
                kv_dtype: config.kv_dtype,
                kv,
                scratch: TransformerScratch::new(cfg, batch_cap),
                cached_token_ids: Vec::new(),
                #[cfg(target_arch = "aarch64")]
                tiles: None,
            });
        }
        let state = slot.as_mut().expect("prefix session initialized");
        // Always evaluate at least the final prompt token so `logits` matches `prompt_ids.last()`.
        let (reuse_len, suffix_len) = if mm_embeddings.is_some() {
            state.cached_token_ids.clear();
            state.kv.set_seq_len(0)?;
            (0usize, prompt_ids.len())
        } else {
            let r = common_prefix_len(&state.cached_token_ids, &prompt_ids)
                .min(prompt_ids.len().saturating_sub(1));
            state.cached_token_ids.truncate(r);
            state.kv.set_seq_len(r)?;
            (r, prompt_ids.len() - r)
        };
        let suffix_ids = &prompt_ids[reuse_len..];
        let mut logits = vec![0.0f32; cfg.vocab_size];

        let prefill_pool = &self.prefill_pool;
        let prefill_weights = &self.prefill_weights;
        let decode_pool = &self.decode_pool;
        let mut thermal_ctrl =
            ThermalThrottleController::new(&hw.thermal, Duration::from_millis(500));
        let mut reader = crate::scheduler::ThermalReader::for_core(
            &thermal_ctrl,
            plan.decode_cores.first().copied(),
        );
        let mut cooldown_decode_pool: Option<ClusterPool> = None;

        // On desktop x86-64 CPUs, waking SMT siblings / extra guest vCPUs only pays off
        // when enough prompt tokens can share each matrix tile.
        let smt_prefill = cfg!(all(
            any(windows, target_os = "linux"),
            target_arch = "x86_64"
        )) && !plan.calibration_applied
            && hw
                .cpu
                .clusters
                .iter()
                .all(|c| c.role == pocketnpu_hw::cpu::ClusterRole::Uniform)
            && prefill_pool
                .as_ref()
                .is_some_and(|p| p.worker_count() > plan.decode_cores.len());
        let wide_prefill = suffix_len > 1
            && (!smt_prefill || suffix_len >= 32)
            && prefill_pool
                .as_ref()
                .is_some_and(|p| !p.narrow_k_quant_decode || suffix_len >= 32)
            && !thermal_ctrl.last_decision().use_evicted_decode_pool;
        let (pp_pool, pp_weights, primary_core) = if wide_prefill || decode_pool.is_none() {
            (
                prefill_pool.as_ref(),
                (!smt_prefill).then_some(prefill_weights.as_slice()),
                plan.prefill_shares
                    .iter()
                    .find(|s| s.weight_permille > 0)
                    .map(|s| &s.core_id),
            )
        } else {
            (decode_pool.as_ref(), None, plan.decode_cores.first())
        };
        let prefill_affinity = DecodeAffinity::bind(primary_core);
        #[cfg(target_arch = "aarch64")]
        let saved_tiles = state.tiles.take();
        #[cfg(target_arch = "aarch64")]
        let (stripe_bytes, stripe_setup_ms, setup_cancelled) = if self.stripe_bytes != 0 {
            (self.stripe_bytes, 0.0, false)
        } else if (saved_tiles.is_some()
            || config
                .max_tokens
                .min(seq_cap.saturating_sub(prompt_ids.len()))
                >= 128)
            && mm_embeddings.is_none()
            && decode_pool
                .as_ref()
                .is_some_and(|p| p.narrow_k_quant_decode)
            && hw.cpu.isa.dotprod
            && std::arch::is_aarch64_feature_detected!("dotprod")
            && thermal_ctrl.last_decision().pause_ms == 0
            && std::env::var("POCKETNPU_ARM_STRIPES").as_deref() != Ok("0")
        {
            let start = Instant::now();
            let available = pocketnpu_hw::memory::probe_memory().safe_model_budget_kib;
            // Preserve the hardware memory reserve, existing model, KV and
            // scratch allocations and another 128 MiB for application use.
            let bytes = (available as usize)
                .saturating_mul(1024)
                .saturating_sub(self.mapped_bytes)
                .saturating_sub(state.kv.allocated_bytes())
                .saturating_sub(state.scratch.allocated_bytes())
                .saturating_sub(128 * 1024 * 1024)
                .min(1024 * 1024 * 1024);
            let mut interrupted = false;
            let built = match saved_tiles {
                // The live free-memory estimate already accounts for
                // cached pages. Release them if the reserve is exhausted.
                Some(tiles) if bytes > 0 && model.packed_tensors_bound() == 0 => {
                    model.restore_tiles(tiles)
                }
                Some(_) => 0,
                None => model.prepare_stripes(
                    bytes,
                    decode_pool.as_ref().expect("checked decode pool"),
                    || {
                        interrupted |= cancelled();
                        interrupted
                    },
                ),
            };
            self.stripe_bytes = built;
            (built, start.elapsed().as_secs_f64() * 1000., interrupted)
        } else {
            (0, 0.0, false)
        };
        #[cfg(not(target_arch = "aarch64"))]
        let (stripe_bytes, stripe_setup_ms, setup_cancelled) = (0, 0.0, false);
        let t_start = Instant::now();
        let active_prefill_backend =
            if suffix_len > 1 && !thermal_ctrl.last_decision().disable_gpu_prefill {
                prefill_backend.take()
            } else {
                None
            };
        let fast_elem_pool = wide_prefill
            .then_some(decode_pool.as_ref())
            .flatten()
            .filter(|dp| pp_pool.is_some_and(|pp| pp.worker_count() > dp.worker_count()));
        let prefill_complete = if setup_cancelled {
            false
        } else if let Some(ref embs) = mm_embeddings {
            model.forward_embeddings_cancellable_with_fast_pool(
                embs,
                prompt_ids.len(),
                0,
                &mut state.kv,
                &mut state.scratch,
                &mut logits,
                pp_pool,
                pp_weights,
                fast_elem_pool,
                active_prefill_backend,
                &mut cancelled,
            )?
        } else {
            model.forward_tokens_cancellable_with_fast_pool(
                suffix_ids,
                reuse_len,
                &mut state.kv,
                &mut state.scratch,
                &mut logits,
                pp_pool,
                pp_weights,
                fast_elem_pool,
                active_prefill_backend,
                &mut cancelled,
            )?
        };
        let evaluated_prompt_tokens = state.kv.seq_len() - reuse_len;
        let prefill_elapsed = t_start.elapsed();
        drop(prefill_affinity);
        let prefill_ms = prefill_elapsed.as_secs_f64() * 1000.0;
        let mut ttft_ms = 0.0;
        let prefill_tok_per_sec = if prefill_elapsed.as_secs_f64() > 0.0 {
            evaluated_prompt_tokens as f64 / prefill_elapsed.as_secs_f64()
        } else {
            0.0
        };

        let mut rng = SimpleRng::new(config.sampling.seed);
        let mut all_tokens = prompt_ids.clone();
        let mut generated_ids =
            Vec::with_capacity(config.max_tokens.min(seq_cap - prompt_ids.len()));
        let mut decoder = StreamingDecoder::new();
        let mut full_text = String::new();
        let mut stop_reason = if prefill_complete {
            "max_tokens"
        } else {
            "cancelled"
        }
        .to_string();

        let mut affinity = DecodeAffinity::bind(plan.decode_cores.first());
        let mut evicted = false;
        crate::stage_profile::set_decode_phase(true);
        let t_decode_start = Instant::now();
        let mut decode_forward_steps = 0usize;
        let greedy = config.sampling.temperature <= 0.0 || config.sampling.top_k == 1;
        let width = if greedy && mm_embeddings.is_none() && hw.memory.available_kib >= 512_000 {
            self.lookahead
        } else {
            0
        };
        let mut lookup = lookup::Lookup::new(width, state.scratch.max_batch(), cfg.vocab_size);
        for step in 0..config.max_tokens {
            if !prefill_complete || cancelled() {
                stop_reason = "cancelled".to_string();
                break;
            }
            if all_tokens.len() >= seq_cap {
                stop_reason = "context_full".to_string();
                break;
            }
            let offset = lookup.row * cfg.vocab_size;
            let next_tok = sample_next_token(
                &mut logits[offset..offset + cfg.vocab_size],
                &all_tokens,
                &config.sampling,
                &mut rng,
            );
            if tokenizer.is_stop_token(next_tok) {
                stop_reason = "eos".to_string();
                break;
            }
            if generated_ids.is_empty() {
                ttft_ms = request_started.elapsed().as_secs_f64() * 1000.0;
            }
            generated_ids.push(next_tok);
            all_tokens.push(next_tok);

            let piece = decoder.push_token(tokenizer, next_tok, !config.show_special);
            if !piece.is_empty() {
                on_piece(&piece);
                full_text.push_str(&piece);
            }

            if step + 1 >= config.max_tokens {
                break;
            }
            if cancelled() {
                stop_reason = "cancelled".to_string();
                break;
            }
            let next_pos = state.kv.seq_len();
            if all_tokens.len() >= seq_cap {
                stop_reason = "context_full".to_string();
                break;
            }

            let thermal_decision = reader.poll(&mut thermal_ctrl);
            if thermal_decision.pause_ms > 0 {
                std::thread::sleep(Duration::from_millis(thermal_decision.pause_ms));
            }
            if evicted != thermal_decision.use_evicted_decode_pool {
                evicted = thermal_decision.use_evicted_decode_pool;
                if evicted {
                    drop(affinity.take());
                } else {
                    affinity = DecodeAffinity::bind(plan.decode_cores.first());
                }
            }
            let active_decode_pool = if evicted {
                if cooldown_decode_pool.is_none() {
                    let evicted_cores = non_big_decode_cores(hw);
                    if !evicted_cores.is_empty() && evicted_cores != plan.decode_cores {
                        cooldown_decode_pool = Some(ClusterPool::new(&evicted_cores));
                    }
                }
                cooldown_decode_pool.as_ref().or(decode_pool.as_ref())
            } else {
                decode_pool.as_ref()
            };

            let conserve = reader.conserve_idle_cycles();
            if let Some(pool) = active_decode_pool {
                pool.conserve_idle_cycles(conserve || thermal_decision.pause_ms > 0);
            }

            // Keep seq_len at the committed boundary even while later KV rows
            // exist. Cancellation, EOS and context limits can then exit normally.
            if lookup.accept(next_tok) {
                state.kv.set_seq_len(next_pos + 1)?;
                decode_forward_steps += 1;
                continue;
            }
            let remaining = (config.max_tokens - generated_ids.len())
                .min(seq_cap - all_tokens.len())
                .saturating_sub(1);
            let extra = if !evicted && thermal_decision.pause_ms == 0 {
                lookup.propose(&all_tokens, remaining, conserve, |id| {
                    tokenizer.is_stop_token(id)
                })
            } else {
                0
            };
            if extra > 0 {
                let count = (1 + extra) * cfg.vocab_size;
                if logits.len() < count {
                    logits.resize(count, 0.0);
                }
                let verified = model.forward_verify_logits(
                    &lookup.tokens[..=extra],
                    next_pos,
                    &mut state.kv,
                    &mut state.scratch,
                    &mut logits[..count],
                    active_decode_pool,
                    &mut cancelled,
                );
                // Uncommitted rows are overwritten in place on a mismatch.
                state.kv.set_seq_len(next_pos)?;
                if !verified? {
                    stop_reason = "cancelled".to_string();
                    break;
                }
                state.kv.set_seq_len(next_pos + 1)?;
            } else {
                model.forward_tokens_logits(
                    &[next_tok],
                    next_pos,
                    &mut state.kv,
                    &mut state.scratch,
                    &mut logits[..cfg.vocab_size],
                    active_decode_pool,
                    None,
                )?;
            }
            decode_forward_steps += 1;
        }

        let committed = state.kv.seq_len().min(all_tokens.len());
        state.cached_token_ids.clear();
        state
            .cached_token_ids
            .extend_from_slice(&all_tokens[..committed]);

        let tail = decoder.finish();
        if !tail.is_empty() {
            on_piece(&tail);
            full_text.push_str(&tail);
        }

        let decode_elapsed = t_decode_start.elapsed().as_secs_f64();
        let decode_ms = decode_elapsed * 1000.0;
        crate::stage_profile::finish_and_print_stderr(
            evaluated_prompt_tokens,
            decode_forward_steps,
            prefill_ms,
            decode_ms,
        );
        let decode_tok_per_sec = if decode_elapsed > 0.0 && decode_forward_steps > 0 {
            decode_forward_steps as f64 / decode_elapsed
        } else {
            0.0
        };

        let kind_str = match tokenizer.kind() {
            TokenizerKind::Gpt2ByteBpe => "gpt2_bpe",
            TokenizerKind::SentencePieceBpe => "sentencepiece",
        };

        let result = GenerationResult {
            arch: cfg.arch.clone(),
            tokenizer_kind: kind_str.to_string(),
            used_pack: model.packed_tensors_bound() > 0,
            prompt_tokens: prompt_ids.len(),
            reused_prompt_tokens: reuse_len,
            context_capacity: seq_cap,
            omitted_turns,
            generated_tokens: generated_ids.len(),
            generated_token_ids: generated_ids,
            text: full_text,
            stop_reason,
            ttft_ms,
            prefill_ms,
            decode_ms,
            prefill_tok_per_sec,
            decode_tok_per_sec,
            thermal_regime: thermal_ctrl.last_decision().regime.as_str().to_string(),
            thermal_throttle_events: thermal_ctrl.throttle_events(),
            lookup_drafted: lookup.drafted,
            lookup_accepted: lookup.accepted,
            stripe_bytes,
            stripe_setup_ms,
        };
        // Prepared runtimes retain their own model. The external session
        // API reconstructs it on every call, so move the tiles into its KV
        // state until the next turn, reset, model change or memory trim.
        #[cfg(target_arch = "aarch64")]
        if state.model_key.is_some() && stripe_bytes > 0 && model.packed_tensors_bound() == 0 {
            state.tiles = Some(self.model.take_tiles());
            self.stripe_bytes = 0;
        }
        Ok(result)
    }
}

/// Format generation telemetry summary for CLI and Android UI display.
pub fn format_generation_summary(r: &GenerationResult) -> String {
    format!(
        "=== PocketNPU Phase 6 Generation ===\n\
         Arch / Tok     : {} / {} (pack={})\n\
         Prompt / Gen   : {} -> {} tokens (stop={})\n\
         Latency        : TTFT={:.1} ms | prefill={:.1} ms ({:.2} tok/s) | decode={:.1} ms ({:.2} tok/s)\n\
         Thermal        : regime={} (throttle_events={})",
        r.arch,
        r.tokenizer_kind,
        r.used_pack,
        r.prompt_tokens,
        r.generated_tokens,
        r.stop_reason,
        r.ttft_ms,
        r.prefill_ms,
        r.prefill_tok_per_sec,
        r.decode_ms,
        r.decode_tok_per_sec,
        r.thermal_regime,
        r.thermal_throttle_events
    )
}

/// Execute an offline self-contained Phase 6 streaming generation pass on a synthetic Qwen2 GGUF
/// (including optional `.pnpu-pack` sidecar) to verify tokenizer + prefill + KV decode end-to-end.
pub fn run_synthetic_generation_selftest<F>(
    work_dir: Option<&Path>,
    hw: &HardwareProfile,
    use_pack: bool,
    config: &GenerationConfig,
    on_piece: F,
) -> Result<GenerationResult, RunnerError>
where
    F: FnMut(&str),
{
    run_synthetic_generation_selftest_cancellable(work_dir, hw, use_pack, config, on_piece, || {
        false
    })
}

/// Run the same generation path as a cancellable streaming client.
pub fn run_synthetic_generation_selftest_cancellable<F: FnMut(&str)>(
    work_dir: Option<&Path>,
    hw: &HardwareProfile,
    use_pack: bool,
    config: &GenerationConfig,
    on_piece: F,
    cancelled: impl FnMut() -> bool,
) -> Result<GenerationResult, RunnerError> {
    let synth = build_synthetic_transformer_gguf("qwen2", true, SynthPreset::FastQ4KQ80, 123);
    let guard = TempFileGuard::write_temp(work_dir, "phase6_selftest.gguf", &synth.gguf_bytes)
        .map_err(LoaderError::Io)?;
    let guard_str = guard.path.to_string_lossy();
    let mapped = MappedGgufFile::open(&guard_str, &hw.memory, MemoryGatePolicy::Safe)?;
    let tok_data = crate::gguf::read_gguf_tokenizer(&guard_str).map_err(TransformerError::Gguf)?;

    let pack_guard =
        use_pack.then(|| TempFileGuard::path_only(work_dir, "phase6_selftest.pnpu-pack"));
    let packed = if let Some(ref pg) = pack_guard {
        crate::pack::build_pnpu_pack_sidecar(
            &mapped,
            &pg.path,
            &hw.cpu.isa,
            &hw.memory,
            MemoryGatePolicy::Safe,
        )
        .map_err(TransformerError::Pack)?;
        let pg_str = pg.path.to_string_lossy();
        Some(
            MappedPnpuPack::open(&pg_str, &hw.memory, MemoryGatePolicy::Safe)
                .map_err(TransformerError::Pack)?,
        )
    } else {
        None
    };

    let plan = ClusterExecutionPlan::from_hardware(hw);
    generate_from_mapped_with_session_cancellable(
        &mapped,
        packed.as_ref(),
        &tok_data,
        &plan,
        hw,
        config,
        None,
        None,
        on_piece,
        cancelled,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multimodal_prompt_validates_all_images_and_counts_wrappers_before_allocating() {
        let mut images = vec![
            crate::vision_vlm::EncodedImageTokens {
                grid_w: 2,
                grid_h: 1,
                n_tokens: 2,
                embed_dim: 3,
                embeddings: vec![1.; 6],
            };
            2
        ];
        assert_eq!(
            multimodal_prompt_shape(&images, 3, 2, 3, 11).unwrap(),
            (11, 33)
        );
        assert!(matches!(
            multimodal_prompt_shape(&images, 3, 2, 3, 10),
            Err(RunnerError::ContextLimit {
                prompt_tokens: 11,
                capacity: 10
            })
        ));
        assert!(matches!(
            multimodal_prompt_shape(&images, 3, usize::MAX, 3, 10),
            Err(RunnerError::ContextLimit { .. })
        ));
        for (n, dim, len) in [(usize::MAX, 3, 0), (2, 4, 6), (2, 3, 5), (0, 3, 0)] {
            images[1].n_tokens = n;
            images[1].embed_dim = dim;
            images[1].embeddings.resize(len, 0.);
            assert!(matches!(
                multimodal_prompt_shape(&images, 3, 2, 3, 11),
                Err(RunnerError::Transformer(
                    TransformerError::ShapeMismatch { .. }
                ))
            ));
        }
    }

    #[test]
    fn synthetic_streaming_generation_is_deterministic_and_pack_consistent() {
        let hw = HardwareProfile::collect();
        let cfg = GenerationConfig {
            prompt: "hello pocket".to_string(),
            raw_prompt: true,
            max_tokens: 6,
            context_len: 32,
            kv_dtype: KvCacheDtype::Q8_0,
            sampling: SamplingParams::greedy(),
            ..GenerationConfig::default()
        };

        let mut streamed_raw = String::new();
        let r_raw = run_synthetic_generation_selftest(None, &hw, false, &cfg, |s| {
            streamed_raw.push_str(s);
        })
        .expect("raw synthetic generation");
        assert!(!r_raw.used_pack);
        assert_eq!(r_raw.text, streamed_raw);
        assert!(r_raw.prompt_tokens >= 2);
        assert!(r_raw.generated_tokens > 0 && r_raw.generated_tokens <= 6);
        assert!(!r_raw.thermal_regime.is_empty());

        let mut streamed_pack = String::new();
        let r_pack = run_synthetic_generation_selftest(None, &hw, true, &cfg, |s| {
            streamed_pack.push_str(s);
        })
        .expect("packed synthetic generation");
        assert!(r_pack.used_pack);
        assert_eq!(r_pack.text, streamed_pack);
        assert_eq!(r_pack.generated_token_ids, r_raw.generated_token_ids);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    #[ignore = "requires a local K-quant model on a two-big-core DOTPROD device"]
    fn arm_session_retries_cancelled_packing_and_reuses_tiles() {
        let hw = HardwareProfile::collect();
        let path = std::env::var("POCKETNPU_TEST_MODEL").unwrap();
        let mapped = MappedGgufFile::open(&path, &hw.memory, MemoryGatePolicy::Safe).unwrap();
        let tok = mapped.tokenizer_data().unwrap();
        let plan = ClusterExecutionPlan::from_hardware(&hw);
        let config = GenerationConfig {
            prompt: "The capital of France is".to_string(),
            raw_prompt: true,
            max_tokens: 128,
            context_len: 256,
            kv_dtype: KvCacheDtype::F16,
            sampling: SamplingParams::greedy(),
            ..GenerationConfig::default()
        };
        let mut session = None;
        let mut step = 0;
        let cancelled = generate_from_mapped_with_session_cancellable(
            &mapped,
            None,
            &tok,
            &plan,
            &hw,
            &config,
            Some(&mut session),
            None,
            |_| {},
            || {
                step += 1;
                step >= 3
            },
        )
        .unwrap();
        assert_eq!(cancelled.stop_reason, "cancelled");
        assert_eq!(cancelled.stripe_bytes, 0);
        assert!(session.as_ref().unwrap().tiles.is_none());
        let mut run = || {
            let emitted = std::cell::Cell::new(0);
            generate_from_mapped_with_session_cancellable(
                &mapped,
                None,
                &tok,
                &plan,
                &hw,
                &config,
                Some(&mut session),
                None,
                |_| emitted.set(emitted.get() + 1),
                || emitted.get() >= 6,
            )
            .unwrap()
        };
        let cold = run();
        let warm = run();
        assert!(cold.stripe_bytes > 0 && cold.generated_tokens > 0);
        assert_eq!(cold.stripe_bytes, warm.stripe_bytes);
        assert_eq!(cold.generated_token_ids, warm.generated_token_ids);
        assert!(warm.reused_prompt_tokens > 0);
        let state = session.as_mut().unwrap();
        assert!(state.tiles.is_some());
        eprintln!(
            "session tiles={} cold_setup_ms={:.3} warm_setup_ms={:.3} warm_reused_tokens={}",
            cold.stripe_bytes,
            cold.stripe_setup_ms,
            warm.stripe_setup_ms,
            warm.reused_prompt_tokens
        );
        state.reset();
        assert!(state.tiles.is_none());
    }

    #[test]
    fn prefix_kv_session_reuses_kv_and_matches_full_prefill() {
        let hw = HardwareProfile::collect();
        let synth = build_synthetic_transformer_gguf("qwen2", true, SynthPreset::FastQ4KQ80, 123);
        let guard = TempFileGuard::write_temp(None, "prefix_kv_test.gguf", &synth.gguf_bytes)
            .expect("write temp synthetic gguf");
        let path_str = guard.path.to_string_lossy();
        let mapped = MappedGgufFile::open(&path_str, &hw.memory, MemoryGatePolicy::Safe)
            .expect("mmap synthetic gguf");
        let tok_data =
            crate::gguf::read_gguf_tokenizer(&path_str).expect("read synthetic tokenizer");
        let plan = ClusterExecutionPlan::from_hardware(&hw);

        let turn1 = GenerationConfig {
            chat_messages: vec![ChatMessage {
                role: "user".to_string(),
                content: "hello pocket".to_string(),
            }],
            max_tokens: 4,
            context_len: 512,
            kv_dtype: KvCacheDtype::F16,
            sampling: SamplingParams::greedy(),
            ..GenerationConfig::default()
        };
        let mut session: Option<PrefixKvState> = None;
        let r1 = generate_from_mapped_with_session(
            &mapped,
            None,
            &tok_data,
            &plan,
            &hw,
            &turn1,
            Some(&mut session),
            None,
            |_| {},
        )
        .expect("turn 1 generation");
        let cached_after_t1 = session
            .as_ref()
            .expect("session populated")
            .cached_tokens()
            .len();
        assert!(cached_after_t1 >= r1.prompt_tokens);

        // Turn 2 appends assistant reply + new user turn, sharing Turn 1's formatted prefix.
        let turn2 = GenerationConfig {
            chat_messages: vec![
                ChatMessage {
                    role: "user".to_string(),
                    content: "hello pocket".to_string(),
                },
                ChatMessage {
                    role: "assistant".to_string(),
                    content: r1.text.clone(),
                },
                ChatMessage {
                    role: "user".to_string(),
                    content: "pocket".to_string(),
                },
            ],
            max_tokens: 4,
            context_len: 512,
            kv_dtype: KvCacheDtype::F16,
            sampling: SamplingParams::greedy(),
            ..GenerationConfig::default()
        };
        let r2_cached = generate_from_mapped_with_session(
            &mapped,
            None,
            &tok_data,
            &plan,
            &hw,
            &turn2,
            Some(&mut session),
            None,
            |_| {},
        )
        .expect("turn 2 cached generation");
        let r2_fresh = generate_from_mapped(&mapped, None, &tok_data, &plan, &hw, &turn2, |_| {})
            .expect("turn 2 fresh generation");

        assert_eq!(r2_cached.generated_token_ids, r2_fresh.generated_token_ids);
        assert_eq!(r2_cached.text, r2_fresh.text);
        assert!(r2_cached.reused_prompt_tokens > 0);
        let reopened = MappedGgufFile::open_dense(&path_str, &hw.memory, MemoryGatePolicy::Safe)
            .expect("valid dense file")
            .expect("dense mapping");
        let new_mapping = generate_from_mapped_with_session(
            &reopened,
            None,
            &tok_data,
            &plan,
            &hw,
            &turn2,
            Some(&mut session),
            None,
            |_| {},
        )
        .unwrap();
        assert_eq!(new_mapping.reused_prompt_tokens, 0);
        assert_eq!(
            new_mapping.generated_token_ids,
            r2_fresh.generated_token_ids
        );
        let mut runtime = InferenceRuntime::new(&mapped, None, &tok_data, &plan, &hw).unwrap();
        assert_eq!(
            runtime
                .generate(&turn1, None, |_| {})
                .unwrap()
                .generated_token_ids,
            r1.generated_token_ids
        );
        let cancelled = runtime
            .generate_cancellable(
                &turn2,
                None,
                |_| panic!("cancelled request streamed output"),
                || true,
            )
            .unwrap();
        assert_eq!(cancelled.stop_reason, "cancelled");
        assert!(cancelled.generated_token_ids.is_empty());
        assert_eq!(cancelled.ttft_ms, 0.0);

        // Stop one layer into the second tile. Replaying the suffix must match
        // cold generation even though some KV entries for that tile were written.
        runtime.reset();
        let layers = runtime.model.config().n_layers;
        runtime.session.as_mut().unwrap().scratch =
            TransformerScratch::new(runtime.model.config(), 2);
        let mut polls = 0;
        let partial = runtime
            .generate_cancellable(
                &turn2,
                None,
                |_| panic!("partial prefill emitted a token"),
                || {
                    polls += 1;
                    polls == layers + 2
                },
            )
            .unwrap();
        assert_eq!(partial.stop_reason, "cancelled");
        assert!(partial.generated_token_ids.is_empty());
        assert!(partial.prompt_tokens > 4);
        assert_eq!(runtime.cached_tokens().len(), 2);
        assert_eq!(runtime.session.as_ref().unwrap().kv.seq_len(), 2);
        let warm = runtime.generate(&turn2, None, |_| {}).unwrap();
        assert_eq!(warm.reused_prompt_tokens, 2);
        if warm.generated_tokens > 0 {
            assert!(warm.ttft_ms >= warm.prefill_ms);
        }
        assert_eq!(warm.generated_token_ids, r2_fresh.generated_token_ids);
        let mut limited = turn2.clone();
        limited.context_len = warm.prompt_tokens + 1;
        let bounded = runtime.generate(&limited, None, |_| {}).unwrap();
        assert!(bounded.generated_tokens <= 1);
        limited.context_len = warm.prompt_tokens - 1;
        assert!(matches!(
            runtime.generate(&limited, None, |_| {}),
            Err(RunnerError::ContextLimit { .. })
        ));
        let mut runtime = runtime.with_chat_budget();
        let mut compact = limited.clone();
        compact.chat_messages.insert(
            0,
            ChatMessage {
                role: "system".into(),
                content: "hello".into(),
            },
        );
        let mut newest = compact.clone();
        newest.chat_messages.drain(1..3);
        newest.context_len = 512;
        let expected = runtime.generate(&newest, None, |_| {}).unwrap();
        compact.context_len = expected.prompt_tokens + compact.max_tokens;
        let trimmed = runtime.generate(&compact, None, |_| {}).unwrap();
        assert_eq!(trimmed.omitted_turns, 1);
        assert_eq!(trimmed.prompt_tokens, expected.prompt_tokens);
        assert_eq!(trimmed.generated_token_ids, expected.generated_token_ids);
        compact.context_len = expected.prompt_tokens;
        assert!(matches!(
            runtime.generate(&compact, None, |_| {}),
            Err(RunnerError::ContextLimit { .. })
        ));
        runtime.reset();
        assert!(runtime.cached_tokens().is_empty());
        assert_eq!(
            runtime
                .generate(&turn1, None, |_| {})
                .unwrap()
                .generated_token_ids,
            r1.generated_token_ids
        );
    }

    #[test]
    fn verified_suffix_is_private_until_commit_and_cancel_safe() {
        let mut hw = HardwareProfile::collect();
        hw.memory.available_kib = hw.memory.available_kib.max(512_000);
        let mut synth =
            build_synthetic_transformer_gguf("qwen2", true, SynthPreset::FastQ4KQ80, 123);
        // Zero final norm makes all logits equal. First-id greedy selection
        // then gives us a deterministic repeat without a second model.
        let meta = crate::gguf::parse_gguf_reader(&mut synth.gguf_bytes.as_slice()).unwrap();
        let norm = meta.tensor("output_norm.weight").unwrap();
        let start = (meta.data_offset + norm.relative_offset) as usize;
        synth.gguf_bytes[start..start + norm.byte_size.unwrap() as usize].fill(0);
        let guard = TempFileGuard::write_temp(None, "lookup.gguf", &synth.gguf_bytes).unwrap();
        let mapped = MappedGgufFile::open(
            &guard.path.to_string_lossy(),
            &hw.memory,
            MemoryGatePolicy::Safe,
        )
        .unwrap();
        let plan = ClusterExecutionPlan::from_hardware(&hw);
        let mut runtime = InferenceRuntime::from_mapped(&mapped, None, &plan, &hw)
            .unwrap()
            .with_lookahead(3);
        let config = GenerationConfig {
            prompt: "hello pocket".to_string(),
            raw_prompt: true,
            show_special: true,
            max_tokens: 19,
            context_len: 64,
            kv_dtype: KvCacheDtype::F16,
            sampling: SamplingParams::greedy(),
            ..GenerationConfig::default()
        };
        // Cancel inside a tile under both the 4-token and the reduced-clock
        // 12-token match thresholds. Both begin a new tile at token 13.
        let count = std::cell::Cell::new(0);
        let partial = runtime
            .generate_cancellable(
                &config,
                None,
                |_| count.set(count.get() + 1),
                || count.get() >= 14,
            )
            .unwrap();
        assert_eq!(partial.stop_reason, "cancelled");
        assert!(partial.lookup_drafted > partial.lookup_accepted);
        assert_eq!(
            runtime.cached_tokens().len(),
            partial.prompt_tokens + partial.generated_tokens - 1
        );
        assert_eq!(
            runtime.session.as_ref().unwrap().kv.seq_len(),
            runtime.cached_tokens().len()
        );
        let mut output = String::new();
        let warm = runtime
            .generate(&config, None, |s| output.push_str(s))
            .unwrap();
        assert_eq!(warm.generated_tokens, config.max_tokens);
        assert!(warm.lookup_accepted > 0);
        assert_eq!(warm.lookup_accepted, warm.lookup_drafted);
        assert_eq!(output, warm.text);
        assert_eq!(
            runtime.cached_tokens().len(),
            warm.prompt_tokens + config.max_tokens - 1
        );
        runtime.reset();
        let mut standard = runtime.with_lookahead(0);
        let cold = standard.generate(&config, None, |_| {}).unwrap();
        assert_eq!(warm.generated_token_ids, cold.generated_token_ids);
        assert_eq!(warm.text, cold.text);
        assert_eq!(cold.lookup_drafted, 0);
    }
}
