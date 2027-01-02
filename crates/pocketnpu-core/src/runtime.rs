//! Unified multi-component out-of-core + classic runtime session manager.
//!
//! Coordinates [`ModelBundle`], [`AdaptiveResourceScheduler`], [`HybridMoeModel`], phased
//! [`vision_vlm`] encoding/unloading, adaptive [`mtp`] speculative decoding, live
//! [`ThermalThrottleController`], and `lmkd` low-memory slab trimming alongside backward-compatible
//! classic single-file [`MappedGgufFile`] / [`InferenceRuntime`] models.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use pocketnpu_hw::memory::probe_memory;
use pocketnpu_hw::HardwareProfile;
use serde::Serialize;

use crate::bench::BenchmarkReport;
use crate::bundle::{BundleError, BundleInputSpec, BundleReport, ModelBundle};
use crate::bundle_weights::{lookup_row_from_bundle, OutOfCoreError};
use crate::expert_store::{ExpertStoreError, ExpertStoreReader};
use crate::hybrid_moe::{HybridMoeModel, HybridMoeState};
use crate::loader::{LoaderError, MappedGgufFile, MemoryGatePolicy};
use crate::memory::KvCacheDtype;
use crate::mtp::{
    evaluate_mtp_policy, generate_speculative_greedy_until, MtpController, MtpDraftModel,
    MtpPolicy, MtpState,
};
use crate::pack::MappedPnpuPack;
use crate::pool::ClusterPool;
use crate::runner::{
    generate_from_mapped_with_session_cancellable,
    generate_multimodal_from_mapped_with_session_cancellable, GenerationConfig, GenerationResult,
    PrefixKvState, RunnerError,
};
use crate::sampler::{sample_next_token, SamplingParams, SimpleRng};
use crate::scheduler::{
    AdaptiveResourceScheduler, AdaptiveScheduleDecision, AdaptiveScheduleInput,
    ClusterExecutionPlan, OperatingProfile, ThermalThrottleController,
};
use crate::tensor_store::{ExpertCacheConfig, TensorStoreMetrics};
use crate::tokenizer::{ChatMessage, StreamingDecoder, Tokenizer, TokenizerError, TokenizerKind};
use crate::transformer::PrefillGemmBackend;
use crate::vision_vlm::{
    encode_images_and_unload, prepare_multimodal_prompt, MultimodalPromptSegment, RgbImageInput,
    VisionEncodeOptions,
};

#[derive(Debug)]
pub enum RuntimeError {
    Bundle(BundleError),
    OutOfCore(OutOfCoreError),
    Runner(RunnerError),
    Tokenizer(TokenizerError),
    Loader(LoaderError),
    ExpertStore(ExpertStoreError),
    InvalidRequest(String),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bundle(e) => write!(f, "bundle error: {e}"),
            Self::OutOfCore(e) => write!(f, "out-of-core error: {e}"),
            Self::Runner(e) => write!(f, "runner error: {e}"),
            Self::Tokenizer(e) => write!(f, "tokenizer error: {e}"),
            Self::Loader(e) => write!(f, "loader error: {e}"),
            Self::ExpertStore(e) => write!(f, "expert store error: {e}"),
            Self::InvalidRequest(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for RuntimeError {}

impl From<BundleError> for RuntimeError {
    fn from(e: BundleError) -> Self {
        Self::Bundle(e)
    }
}

impl From<OutOfCoreError> for RuntimeError {
    fn from(e: OutOfCoreError) -> Self {
        Self::OutOfCore(e)
    }
}

impl From<RunnerError> for RuntimeError {
    fn from(e: RunnerError) -> Self {
        Self::Runner(e)
    }
}

impl From<TokenizerError> for RuntimeError {
    fn from(e: TokenizerError) -> Self {
        Self::Tokenizer(e)
    }
}

impl From<LoaderError> for RuntimeError {
    fn from(e: LoaderError) -> Self {
        Self::Loader(e)
    }
}

impl From<ExpertStoreError> for RuntimeError {
    fn from(e: ExpertStoreError) -> Self {
        Self::ExpertStore(e)
    }
}

/// Configuration for initializing a [`BundleInferenceSession`].
#[derive(Clone)]
pub struct BundleSessionConfig {
    pub spec: BundleInputSpec,
    pub profile: OperatingProfile,
    pub mtp_policy: MtpPolicy,
    pub exp_store_path: Option<PathBuf>,
    pub pack_path: Option<PathBuf>,
    pub context_len_override: Option<usize>,
    pub kv_dtype_override: Option<KvCacheDtype>,
    pub use_pack: bool,
    pub enable_thinking: bool,
    pub allow_mmproj_text_fallback: bool,
    pub allow_remote_streaming: Option<bool>,
}

impl Default for BundleSessionConfig {
    fn default() -> Self {
        Self {
            spec: BundleInputSpec::default(),
            profile: OperatingProfile::Balanced,
            mtp_policy: MtpPolicy::Auto,
            exp_store_path: None,
            pack_path: None,
            context_len_override: None,
            kv_dtype_override: None,
            use_pack: true,
            enable_thinking: true,
            allow_mmproj_text_fallback: true,
            allow_remote_streaming: None,
        }
    }
}

/// Combined inference result and telemetry from [`BundleInferenceSession::generate_turn`].
#[derive(Debug, Clone, Serialize)]
pub struct BundleTurnReport {
    pub generation: GenerationResult,
    pub schedule: AdaptiveScheduleDecision,
    pub bundle: BundleReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensor_store: Option<TensorStoreMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtp_drafted: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtp_accepted: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtp_acceptance_rate: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtp_disabled_reason: Option<String>,
    pub multimodal_tokens_used: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmproj_fallback_note: Option<String>,
    pub low_memory_trims: usize,
    pub low_memory_reclaimed_bytes: usize,
}

enum SessionEngine {
    Hybrid(Box<HybridEngineState>),
    Classic(Box<ClassicEngineState>),
}

struct ClassicEngineState {
    mapped: MappedGgufFile,
    pack: Option<MappedPnpuPack>,
    tokenizer_data: crate::gguf::GgufTokenizerData,
    prefix_state: Option<PrefixKvState>,
}

struct HybridEngineState {
    model: Arc<HybridMoeModel>,
    state: HybridMoeState,
    cached_tokens: Vec<usize>,
    next_mrope_pos: usize,
    tokenizer: Tokenizer,
    mtp: Option<(MtpDraftModel, MtpState)>,
    mtp_controller: MtpController,
    decode_pool: ClusterPool,
    prefill_pool: ClusterPool,
    core_weights: Vec<u32>,
}

/// Non-loading bundle discovery, validation, and resource plan summary returned before weights enter RAM.
#[derive(Debug, Clone, Serialize)]
pub struct BundleInspectReport {
    pub bundle: BundleReport,
    pub schedule: AdaptiveScheduleDecision,
    pub plan: ClusterExecutionPlan,
}

/// Discover, validate, and plan a [`ModelBundle`] cleanly without loading tensor slabs into memory.
pub fn inspect_and_plan_bundle(
    cfg: &mut BundleSessionConfig,
    hw: &HardwareProfile,
    bench: Option<&BenchmarkReport>,
) -> Result<
    (
        Arc<ModelBundle>,
        AdaptiveScheduleDecision,
        ClusterExecutionPlan,
    ),
    RuntimeError,
> {
    if cfg.profile.requires_offline() || cfg.allow_remote_streaming == Some(false) {
        cfg.spec.offline_only = true;
    }
    let bundle = Arc::new(ModelBundle::discover_and_validate(&cfg.spec)?);
    let primary_meta = &bundle.primary().meta;
    primary_meta
        .validate_bundle_llm_support()
        .map_err(OutOfCoreError::from)?;

    let trunk_non_expert_bytes = estimate_trunk_non_expert_bytes(&bundle);
    let total_model_bytes: u64 = bundle.components.iter().map(|c| c.provider.len()).sum();
    let primary_storage_caps = bundle.primary().provider.capabilities();
    let mut schedule = AdaptiveResourceScheduler::plan(&AdaptiveScheduleInput {
        hardware: hw,
        memory: &hw.memory,
        storage: primary_storage_caps,
        benchmark: bench,
        profile: cfg.profile,
        trunk_non_expert_bytes,
        total_model_bytes,
        requested_context_len: cfg.context_len_override,
        requested_mtp_policy: cfg.mtp_policy,
    });
    if let Some(kv_ov) = cfg.kv_dtype_override {
        schedule.kv_dtype = kv_ov;
    }
    if let Some(remote_ov) = cfg.allow_remote_streaming {
        schedule.allow_remote_streaming = remote_ov;
    }
    if cfg.spec.offline_only {
        schedule.offline_only = true;
        schedule.allow_remote_streaming = false;
    }
    let mut plan = ClusterExecutionPlan::from_hardware_calibrated(hw, bench);
    plan.limit_threads(schedule.decode_threads, schedule.prefill_threads);
    Ok((bundle, schedule, plan))
}

/// Stateful inference session seamlessly handling both multi-shard hybrid MoE out-of-core models
/// (`qwen4exp`, `qwen35`, `qwen4`, ...) and classic single-file dense GGUF models.
pub struct BundleInferenceSession {
    pub bundle: Arc<ModelBundle>,
    pub schedule: AdaptiveScheduleDecision,
    pub plan: ClusterExecutionPlan,
    pub hw: HardwareProfile,
    pub cfg: BundleSessionConfig,
    engine: SessionEngine,
}

impl BundleInferenceSession {
    /// Inspect, validate compatibility, and schedule execution for `cfg` without loading weights.
    pub fn inspect_report(
        mut cfg: BundleSessionConfig,
        hw: &HardwareProfile,
        bench: Option<&BenchmarkReport>,
    ) -> Result<BundleInspectReport, RuntimeError> {
        let (bundle, schedule, plan) = inspect_and_plan_bundle(&mut cfg, hw, bench)?;
        Ok(BundleInspectReport {
            bundle: bundle.summary_report(),
            schedule,
            plan,
        })
    }

    /// Discover, validate, schedule, and open a unified session for `cfg`.
    pub fn open(
        mut cfg: BundleSessionConfig,
        hw: HardwareProfile,
        bench: Option<&BenchmarkReport>,
    ) -> Result<Self, RuntimeError> {
        let (bundle, mut schedule, plan) = inspect_and_plan_bundle(&mut cfg, &hw, bench)?;
        let primary_meta = &bundle.primary().meta;

        if primary_meta.is_hybrid_moe_arch() {
            let primary_tier = bundle.primary().provider.capabilities().kind;
            let removable_comp = bundle
                .shard_indices
                .iter()
                .copied()
                .chain(bundle.ple_idx)
                .map(|idx| &bundle.components[idx])
                .find(|c| {
                    c.provider.capabilities().kind
                        == crate::storage_provider::StorageTier::ExternalRemovable
                });
            if let Some(bad) = removable_comp {
                let err = crate::distributed::plan_hybrid_moe_tiers(
                    crate::distributed::HybridMoeTierRequest {
                        vram_total_mib: 0,
                        vram_free_mib: 0,
                        host_ram_free_mib: (hw.memory.available_kib / 1024) as usize,
                        dense_trunk_mib: 0,
                        attention_and_router_mib: 0,
                        kv_cache_mib: 0,
                        shared_experts_mib: 0,
                        routed_experts_mib: 0,
                        ple_table_mib: 0,
                        cold_backing_tier: crate::storage_provider::StorageTier::ExternalRemovable,
                    },
                )
                .unwrap_err();
                return Err(RuntimeError::InvalidRequest(format!(
                    "{err} (offending component: '{}')",
                    bad.source_id
                )));
            }
            let mut expert_budget_bytes = schedule.expert_cache_budget_bytes;
            if primary_tier == crate::storage_provider::StorageTier::InternalFlash {
                let total_bytes: u64 = bundle.components.iter().map(|c| c.provider.len()).sum();
                let trunk_mib = estimate_trunk_non_expert_bytes(&bundle) / (1024 * 1024);
                let ple_mib = bundle
                    .ple()
                    .map(|p| (p.provider.len() / (1024 * 1024)) as usize)
                    .unwrap_or(0);
                let routed_mib = ((total_bytes / (1024 * 1024)) as usize)
                    .saturating_sub(trunk_mib)
                    .saturating_sub(ple_mib);
                let (vram_total_mib, vram_free_mib) = hw
                    .accel
                    .vulkan_device
                    .as_ref()
                    .filter(|v| v.prefill_eligible && v.device_local_bytes > 0)
                    .map(|v| {
                        let total = (v.device_local_bytes / (1024 * 1024)) as usize;
                        let free = if total > 1024 { total - 512 } else { total / 2 };
                        (total, free)
                    })
                    .unwrap_or((0usize, 0usize));
                if let Ok(tier_plan) = crate::distributed::plan_hybrid_moe_tiers(
                    crate::distributed::HybridMoeTierRequest {
                        vram_total_mib,
                        vram_free_mib,
                        host_ram_free_mib: (hw.memory.available_kib / 1024) as usize,
                        dense_trunk_mib: trunk_mib,
                        attention_and_router_mib: 0,
                        kv_cache_mib: 0,
                        shared_experts_mib: 0,
                        routed_experts_mib: routed_mib,
                        ple_table_mib: ple_mib,
                        cold_backing_tier: primary_tier,
                    },
                ) {
                    let cap_bytes = tier_plan
                        .host_ram_cache_budget_mib
                        .saturating_mul(1024 * 1024);
                    if cap_bytes > 0 {
                        expert_budget_bytes = expert_budget_bytes.min(cap_bytes);
                    }
                    schedule.notes.push(tier_plan.notes);
                }
            }
            let cache_cfg = ExpertCacheConfig {
                budget_bytes: expert_budget_bytes,
                io_threads: schedule.io_threads,
                verify_sidecar_checksums: false,
                enable_prefetch: schedule.enable_prefetch,
                decay_interval: 64,
            };
            let sidecar = resolve_exp_store_sidecar(&bundle, cfg.exp_store_path.as_deref())?;
            let model = Arc::new(HybridMoeModel::load_from_bundle(
                Arc::clone(&bundle),
                cache_cfg.clone(),
                sidecar,
                schedule.memory_mode,
            )?);
            let ctx_cap = schedule.max_context_len.clamp(32, model.config.max_seq_len);
            let state = model.new_state(ctx_cap, schedule.kv_dtype)?;
            let tok_data = bundle.tokenizer_data()?;
            let tokenizer = Tokenizer::from_gguf_data(&tok_data)?;

            let avail_mb = (hw.memory.available_kib / 1024) as usize;
            let mtp_dec = evaluate_mtp_policy(
                &bundle,
                schedule.memory_mode,
                avail_mb,
                if schedule.mtp_recommended {
                    cfg.mtp_policy
                } else {
                    MtpPolicy::ForceDisable
                },
            );
            let mtp = if mtp_dec.enabled {
                match MtpDraftModel::open_from_trunk(&model, cache_cfg, false) {
                    Ok(m) => {
                        let st = m.new_state(ctx_cap, schedule.kv_dtype)?;
                        Some((m, st))
                    }
                    Err(err) => {
                        schedule.notes.push(format!("MTP load skipped: {err}"));
                        None
                    }
                }
            } else {
                None
            };
            let mtp_controller = MtpController::new(cfg.mtp_policy, mtp_dec, 3);

            let decode_cores: Vec<usize> = if plan.decode_cores.is_empty() {
                vec![0]
            } else {
                plan.decode_cores
                    .iter()
                    .copied()
                    .take(schedule.decode_threads.max(1))
                    .collect()
            };
            // On heterogeneous ARM64 big.LITTLE SoCs, waking slow A55 cores stalls prefill barriers
            // (~15 GOPS vs ~51 GOPS on big_cluster), so pin CPU prefill to big cores when >= 2 exist.
            let heterogeneous_big = hw.cpu.clusters.len() > 1 && decode_cores.len() >= 2;
            let (prefill_cores, core_weights) =
                if plan.prefill_shares.is_empty() || heterogeneous_big {
                    (
                        decode_cores.clone(),
                        vec![1000 / decode_cores.len() as u32; decode_cores.len()],
                    )
                } else {
                    let ids: Vec<usize> = plan
                        .prefill_shares
                        .iter()
                        .take(schedule.prefill_threads.max(1))
                        .map(|s| s.core_id)
                        .collect();
                    let wts: Vec<u32> = plan
                        .prefill_shares
                        .iter()
                        .take(schedule.prefill_threads.max(1))
                        .map(|s| s.weight_permille)
                        .collect();
                    (ids, wts)
                };
            let use_q5_tiles = hw.cpu.isa.dotprod && decode_cores.len() >= 2;
            let decode_pool = ClusterPool::for_inference(&decode_cores, false, use_q5_tiles);
            let prefill_pool = ClusterPool::for_inference(&prefill_cores, false, use_q5_tiles);

            Ok(Self {
                bundle,
                schedule,
                plan,
                hw,
                cfg,
                engine: SessionEngine::Hybrid(Box::new(HybridEngineState {
                    model,
                    state,
                    cached_tokens: Vec::new(),
                    next_mrope_pos: 0,
                    tokenizer,
                    mtp,
                    mtp_controller,
                    decode_pool,
                    prefill_pool,
                    core_weights,
                })),
            })
        } else {
            let mapped = open_classic_mapped(&bundle, &cfg, &hw)?;
            let pack = if cfg.use_pack {
                if let Some(ref explicit_pack) = cfg.pack_path {
                    MappedPnpuPack::open(
                        explicit_pack.to_string_lossy().as_ref(),
                        &hw.memory,
                        MemoryGatePolicy::Safe,
                    )
                    .ok()
                } else {
                    let src = &bundle.primary().source_id;
                    let auto_p = format!("{src}.pnpu-pack");
                    if Path::new(&auto_p).is_file() {
                        MappedPnpuPack::open(&auto_p, &hw.memory, MemoryGatePolicy::Safe).ok()
                    } else {
                        None
                    }
                }
            } else {
                None
            };
            let tokenizer_data = bundle.tokenizer_data()?;
            Ok(Self {
                bundle,
                schedule,
                plan,
                hw,
                cfg,
                engine: SessionEngine::Classic(Box::new(ClassicEngineState {
                    mapped,
                    pack,
                    tokenizer_data,
                    prefix_state: None,
                })),
            })
        }
    }

    pub fn is_hybrid(&self) -> bool {
        matches!(self.engine, SessionEngine::Hybrid { .. })
    }

    pub fn reset_conversation(&mut self) {
        match &mut self.engine {
            SessionEngine::Hybrid(h) => {
                h.state.reset();
                h.cached_tokens.clear();
                h.next_mrope_pos = 0;
                if let Some((_, mst)) = h.mtp.as_mut() {
                    mst.reset();
                }
            }
            SessionEngine::Classic(c) => {
                c.prefix_state = None;
            }
        }
    }

    /// Reclaim cached expert slab and Engram PLE caches under Android low-memory callbacks.
    pub fn trim_low_memory(&mut self, target_expert_bytes: usize) -> usize {
        match &mut self.engine {
            SessionEngine::Hybrid(h) => {
                h.model
                    .trim_to_low_memory(&mut h.state, target_expert_bytes, 1024)
            }
            SessionEngine::Classic(c) => {
                let evicted = c.mapped.evict_all_pages();
                let had = c.prefix_state.is_some();
                if had {
                    c.prefix_state = None;
                }
                usize::from(had || evicted)
            }
        }
    }

    /// Execute one chat/completion turn (with optional local RGB images routed through phased
    /// `vision_vlm` when `mmproj` is present, or graceful text-only fallback), streaming UTF-8
    /// text pieces to `on_piece`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_turn<F, C>(
        &mut self,
        chat_messages: &[ChatMessage],
        raw_prompt: Option<&str>,
        images: &[RgbImageInput],
        max_tokens: usize,
        sampling: &SamplingParams,
        show_special: bool,
        prefill_backend: Option<&mut dyn PrefillGemmBackend>,
        mut on_piece: F,
        mut cancelled: C,
    ) -> Result<BundleTurnReport, RuntimeError>
    where
        F: FnMut(&str),
        C: FnMut() -> bool,
    {
        let bundle_report = self.bundle.summary_report();
        let schedule_snap = self.schedule.clone();

        match &mut self.engine {
            SessionEngine::Classic(c) => {
                let ClassicEngineState {
                    mapped,
                    pack,
                    tokenizer_data,
                    prefix_state,
                } = &mut **c;
                let mut gen_cfg = GenerationConfig {
                    prompt: raw_prompt.unwrap_or_default().to_string(),
                    system: None,
                    chat_messages: if raw_prompt.is_some() {
                        Vec::new()
                    } else {
                        chat_messages.to_vec()
                    },
                    raw_prompt: raw_prompt.is_some(),
                    max_tokens,
                    context_len: schedule_snap.max_context_len.clamp(32, 32768),
                    kv_dtype: schedule_snap.kv_dtype,
                    sampling: sampling.clone(),
                    show_special,
                };
                let mut mmproj_fallback_note = None;
                let mut multimodal_tokens_used = 0usize;
                let encoded_images = if !images.is_empty() {
                    let t_cfg = mapped
                        .meta()
                        .transformer_config()
                        .map_err(|e| RuntimeError::Loader(LoaderError::Gguf(e)))?;
                    let vit_cores: Vec<usize> = self
                        .plan
                        .prefill_shares
                        .iter()
                        .filter(|s| s.weight_permille > 0)
                        .map(|s| s.core_id)
                        .collect();
                    let vit_pool = (!vit_cores.is_empty())
                        .then(|| ClusterPool::for_inference(&vit_cores, false, false))
                        .or_else(|| {
                            (!self.plan.decode_cores.is_empty()).then(|| {
                                ClusterPool::for_inference(&self.plan.decode_cores, false, false)
                            })
                        });
                    let vision_opts = VisionEncodeOptions {
                        staging_arena_bytes: schedule_snap
                            .staging_arena_bytes
                            .max(16 * 1024 * 1024),
                        ..VisionEncodeOptions::default()
                    };
                    let list = encode_images_and_unload(
                        &self.bundle,
                        t_cfg.embed_dim,
                        images,
                        vision_opts,
                        self.cfg.allow_mmproj_text_fallback,
                        vit_pool.as_ref(),
                        None,
                    )?;
                    drop(vit_pool);
                    if list.is_empty() {
                        mmproj_fallback_note = Some(
                            "Image omitted cleanly (bundle lacks mmproj projector; falling back to text-only)"
                                .into(),
                        );
                        if gen_cfg.raw_prompt && gen_cfg.prompt.is_empty() {
                            gen_cfg.prompt = "Describe the context.".into();
                        }
                    }
                    list
                } else {
                    Vec::new()
                };

                let generation = if !encoded_images.is_empty() {
                    let tokenizer = Tokenizer::from_gguf_data(tokenizer_data)?;
                    let t_cfg = mapped
                        .meta()
                        .transformer_config()
                        .map_err(|e| RuntimeError::Loader(LoaderError::Gguf(e)))?;
                    let (prefix_toks, suffix_toks) = resolve_multimodal_text_parts(
                        &tokenizer,
                        &t_cfg.arch,
                        None,
                        raw_prompt,
                        chat_messages,
                    )?;
                    let (_img_id, before_img, after_img) = resolve_vision_markers(&tokenizer, None);
                    for enc in &encoded_images {
                        multimodal_tokens_used += enc.n_tokens;
                    }
                    generate_multimodal_from_mapped_with_session_cancellable(
                        mapped,
                        pack.as_ref(),
                        tokenizer_data,
                        &self.plan,
                        &self.hw,
                        &gen_cfg,
                        &prefix_toks,
                        &before_img,
                        &encoded_images,
                        &after_img,
                        &suffix_toks,
                        Some(prefix_state),
                        prefill_backend,
                        on_piece,
                        cancelled,
                    )?
                } else {
                    generate_from_mapped_with_session_cancellable(
                        mapped,
                        pack.as_ref(),
                        tokenizer_data,
                        &self.plan,
                        &self.hw,
                        &gen_cfg,
                        Some(prefix_state),
                        prefill_backend,
                        on_piece,
                        cancelled,
                    )?
                };
                Ok(BundleTurnReport {
                    generation,
                    schedule: schedule_snap,
                    bundle: bundle_report,
                    tensor_store: None,
                    mtp_drafted: None,
                    mtp_accepted: None,
                    mtp_acceptance_rate: None,
                    mtp_disabled_reason: None,
                    multimodal_tokens_used,
                    mmproj_fallback_note,
                    low_memory_trims: 0,
                    low_memory_reclaimed_bytes: 0,
                })
            }
            SessionEngine::Hybrid(h) => {
                let HybridEngineState {
                    model,
                    state,
                    cached_tokens,
                    next_mrope_pos,
                    tokenizer,
                    mtp,
                    mtp_controller,
                    decode_pool,
                    prefill_pool,
                    core_weights,
                } = &mut **h;
                let mut low_memory_trims = 0usize;
                let mut low_memory_reclaimed_bytes = 0usize;
                let live_mem = probe_memory();
                let avail_mb = (live_mem.available_kib / 1024) as usize;
                let total_mb = (live_mem.total_kib / 1024) as usize;
                if avail_mb < 650 || (total_mb > 0 && (avail_mb * 100 / total_mb) < 12) {
                    low_memory_trims += 1;
                    low_memory_reclaimed_bytes +=
                        model.trim_to_low_memory(state, 32 * 1024 * 1024, 1024);
                }

                // 1. Phased Vision Encode & immediate unload BEFORE LLM trunk streaming.
                let mut mmproj_fallback_note = None;
                let vision_opts = VisionEncodeOptions {
                    staging_arena_bytes: schedule_snap.staging_arena_bytes.max(16 * 1024 * 1024),
                    ..VisionEncodeOptions::default()
                };
                let encoded_images = if !images.is_empty() {
                    let list = encode_images_and_unload(
                        &self.bundle,
                        model.config.n_embd,
                        images,
                        vision_opts,
                        self.cfg.allow_mmproj_text_fallback,
                        Some(prefill_pool),
                        Some(core_weights),
                    )?;
                    if list.is_empty() && !images.is_empty() {
                        mmproj_fallback_note = Some(
                            "Image omitted cleanly (bundle lacks mmproj projector; falling back to text-only)".into(),
                        );
                    }
                    list
                } else {
                    Vec::new()
                };

                let mut t_start = Instant::now();
                let chunk_sz = schedule_snap.chunk_size.clamp(16, 512);
                let mut thermal =
                    ThermalThrottleController::new(&self.hw.thermal, Duration::from_millis(500));
                let mut reader = crate::scheduler::ThermalReader::start(&thermal);
                let mut reused_prompt_tokens = 0usize;
                let mut multimodal_tokens_used = 0usize;
                let prompt_token_count;
                let mut tail_hc = vec![0.0f32; model.config.hc * model.config.n_embd];
                let mut logits = vec![0.0f32; model.config.vocab_size];

                if !encoded_images.is_empty() {
                    // Multimodal prompts reset state cleanly so 4D M-RoPE spans match `[t, y, x, 0]`.
                    state.reset();
                    cached_tokens.clear();
                    *next_mrope_pos = 0;
                    if let Some((_, mst)) = mtp.as_mut() {
                        mst.reset();
                    }

                    let (img_tok_id, before_img, after_img) = resolve_vision_markers(
                        tokenizer,
                        model
                            .config
                            .engram_cfg
                            .as_ref()
                            .map(|e| e.image_token_id as usize),
                    );
                    let (mm_prefix, mm_suffix) = resolve_multimodal_text_parts(
                        tokenizer,
                        &model.bundle.primary().meta.arch,
                        Some(self.cfg.enable_thinking),
                        raw_prompt,
                        chat_messages,
                    )?;
                    t_start = Instant::now();

                    let mut segments: Vec<MultimodalPromptSegment<'_>> = Vec::new();
                    if !mm_prefix.is_empty() {
                        segments.push(MultimodalPromptSegment::Text(&mm_prefix));
                    }
                    for enc in &encoded_images {
                        if !before_img.is_empty() {
                            segments.push(MultimodalPromptSegment::Text(&before_img));
                        }
                        segments.push(MultimodalPromptSegment::Image {
                            image_token_id: img_tok_id,
                            encoded: enc,
                        });
                        if !after_img.is_empty() {
                            segments.push(MultimodalPromptSegment::Text(&after_img));
                        }
                        multimodal_tokens_used += enc.n_tokens;
                    }
                    if !mm_suffix.is_empty() {
                        segments.push(MultimodalPromptSegment::Text(&mm_suffix));
                    }

                    let d = model.config.n_embd;
                    let mut row_scratch = Vec::new();
                    let prepared = prepare_multimodal_prompt(&segments, 0, d, |tid, dst| {
                        lookup_row_from_bundle(
                            &self.bundle,
                            "token_embd.weight",
                            model.config.vocab_size,
                            d,
                            tid,
                            dst,
                            &mut row_scratch,
                        )
                    })?;
                    let total_p = prepared.token_ids.len();
                    prompt_token_count = total_p;
                    if total_p + max_tokens > state.kv.max_seq_len() {
                        return Err(RuntimeError::Runner(RunnerError::ContextLimit {
                            prompt_tokens: total_p,
                            capacity: state.kv.max_seq_len(),
                        }));
                    }
                    let mut pos = 0usize;
                    while pos < total_p {
                        let end = (pos + chunk_sz).min(total_p);
                        let is_last = end == total_p;
                        if !model.forward_tokens_with_hc_tail(
                            &prepared.token_ids[pos..end],
                            Some(&prepared.input_embeddings[pos * d..end * d]),
                            Some(&prepared.pos_ids_4d[pos..end]),
                            state,
                            &mut logits,
                            if is_last { Some(&mut tail_hc) } else { None },
                            Some(prefill_pool),
                            Some(core_weights),
                            &mut cancelled,
                        )? {
                            let pre_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                            return Ok(finish_hybrid_report(
                                model,
                                tokenizer,
                                mtp.as_ref().map(|_| mtp_controller.clone()),
                                schedule_snap,
                                bundle_report,
                                total_p,
                                0,
                                Vec::new(),
                                String::new(),
                                "cancelled",
                                pre_ms,
                                0.0,
                                pre_ms,
                                &thermal,
                                multimodal_tokens_used,
                                mmproj_fallback_note,
                                low_memory_trims,
                                low_memory_reclaimed_bytes,
                            ));
                        }
                        pos = end;
                    }
                    *next_mrope_pos = prepared.next_pos_cursor;
                    *cached_tokens = prepared.token_ids;
                } else {
                    let prompt_tokens = if let Some(raw) = raw_prompt {
                        let ids = tokenizer.encode_data(raw);
                        if ids.is_empty() {
                            return Err(RuntimeError::InvalidRequest("Prompt is empty".into()));
                        }
                        ids
                    } else {
                        if chat_messages.is_empty() {
                            return Err(RuntimeError::InvalidRequest(
                                "No chat messages provided".into(),
                            ));
                        }
                        tokenizer.encode_chatml_thinking_messages(
                            chat_messages,
                            Some(self.cfg.enable_thinking),
                        )
                    };
                    prompt_token_count = prompt_tokens.len();
                    // Check longest common token prefix with cached conversation state.
                    let lcp = cached_tokens
                        .iter()
                        .zip(prompt_tokens.iter())
                        .take_while(|(a, b)| a == b)
                        .count();
                    let delta = if lcp == cached_tokens.len()
                        && cached_tokens.len() == state.seq_len
                        && lcp < prompt_tokens.len()
                    {
                        reused_prompt_tokens = lcp;
                        &prompt_tokens[lcp..]
                    } else {
                        state.reset();
                        cached_tokens.clear();
                        *next_mrope_pos = 0;
                        if let Some((_, mst)) = mtp.as_mut() {
                            mst.reset();
                        }
                        &prompt_tokens[..]
                    };

                    if state.seq_len + delta.len() + 1 > state.kv.max_seq_len() {
                        return Err(RuntimeError::Runner(RunnerError::ContextLimit {
                            prompt_tokens: prompt_tokens.len(),
                            capacity: state.kv.max_seq_len(),
                        }));
                    }

                    let mut pos = 0usize;
                    while pos < delta.len() {
                        let end = (pos + chunk_sz).min(delta.len());
                        let is_last = end == delta.len();
                        let m_slice = &delta[pos..end];
                        let pos_vec: Vec<[usize; 4]> = (0..m_slice.len())
                            .map(|k| {
                                let p = *next_mrope_pos + k;
                                [p, p, p, p]
                            })
                            .collect();
                        if !model.forward_tokens_with_hc_tail(
                            m_slice,
                            None,
                            Some(&pos_vec),
                            state,
                            &mut logits,
                            if is_last { Some(&mut tail_hc) } else { None },
                            Some(prefill_pool),
                            Some(core_weights),
                            &mut cancelled,
                        )? {
                            let pre_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                            return Ok(finish_hybrid_report(
                                model,
                                tokenizer,
                                mtp.as_ref().map(|_| mtp_controller.clone()),
                                schedule_snap,
                                bundle_report,
                                prompt_token_count,
                                reused_prompt_tokens,
                                Vec::new(),
                                String::new(),
                                "cancelled",
                                pre_ms,
                                0.0,
                                pre_ms,
                                &thermal,
                                0,
                                mmproj_fallback_note,
                                low_memory_trims,
                                low_memory_reclaimed_bytes,
                            ));
                        }
                        *next_mrope_pos += m_slice.len();
                        cached_tokens.extend_from_slice(m_slice);
                        pos = end;
                    }
                }

                let prefill_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                let t_dec_start = Instant::now();
                let mut decoder = StreamingDecoder::new();
                let mut generated_ids: Vec<usize> = Vec::new();
                let mut generated_text = String::new();
                let mut stop_reason = "length";
                let mut first_token_ms: Option<f64> = None;
                let mut rng = SimpleRng::new(sampling.seed);

                // Greedy speculative verification path when MTP is active and no multimodal offset shift exists.
                let use_mtp_spec = max_tokens > 0
                    && sampling.temperature <= 0.0
                    // Draft verification uses the raw argmax. Repetition penalties
                    // depend on prior output, so use the ordinary sampler for them.
                    && (sampling.repeat_penalty <= 1.0 || sampling.repeat_last_n == 0)
                    && encoded_images.is_empty()
                    && mtp.is_some()
                    && mtp_controller.active_draft_k() > 0;

                if use_mtp_spec && cancelled() {
                    stop_reason = "cancelled";
                } else if use_mtp_spec {
                    let first_tok = argmax_slice(&logits);
                    if first_token_ms.is_none() {
                        first_token_ms = Some(t_start.elapsed().as_secs_f64() * 1000.0);
                    }
                    if is_generation_stop(tokenizer, first_tok) {
                        stop_reason = "eos";
                    } else {
                        emit_decoded_piece(
                            tokenizer,
                            &mut decoder,
                            first_tok,
                            show_special,
                            &mut generated_ids,
                            &mut generated_text,
                            &mut on_piece,
                        );
                        if cancelled() {
                            stop_reason = "cancelled";
                        } else if max_tokens <= 1 {
                            stop_reason = "length";
                        } else if state.seq_len >= state.kv.max_seq_len() {
                            stop_reason = "context_limit";
                        } else if let Some((mtp_m, mtp_s)) = mtp.as_mut() {
                            let before = state.seq_len;
                            let result = generate_speculative_greedy_until(
                                model,
                                state,
                                &[first_tok],
                                *next_mrope_pos,
                                max_tokens - 1,
                                |id| is_generation_stop(tokenizer, id),
                                Some((mtp_m, mtp_s)),
                                mtp_controller,
                                thermal.last_decision().regime,
                                Some(decode_pool),
                                None,
                                |tid| {
                                    emit_decoded_piece(
                                        tokenizer,
                                        &mut decoder,
                                        tid,
                                        show_special,
                                        &mut generated_ids,
                                        &mut generated_text,
                                        &mut on_piece,
                                    )
                                },
                                &mut cancelled,
                            );
                            // An interrupted forward may have changed recurrent
                            // state without committing the corresponding KV row.
                            if !result.as_ref().is_ok_and(|s| !s.cancelled) {
                                state.reset();
                                mtp_s.reset();
                                cached_tokens.clear();
                                *next_mrope_pos = 0;
                            }
                            let spec = result?;
                            if spec.cancelled {
                                stop_reason = "cancelled";
                            } else if spec
                                .generated_tokens
                                .last()
                                .is_some_and(|&id| is_generation_stop(tokenizer, id))
                            {
                                stop_reason = "eos";
                            }
                            if !spec.cancelled {
                                // The first token is committed by the prompt
                                // forward. At capacity the final emitted token
                                // has no KV row, so it must not enter the cache.
                                let committed = state.seq_len - before;
                                cached_tokens.extend_from_slice(&generated_ids[..committed]);
                                *next_mrope_pos += committed;
                                if generated_ids.len() < max_tokens && stop_reason == "length" {
                                    stop_reason = "context_limit";
                                }
                            }
                        }
                    }
                } else {
                    while generated_ids.len() < max_tokens {
                        if cancelled() {
                            stop_reason = "cancelled";
                            break;
                        }
                        let pacing = reader.poll(&mut thermal);
                        if pacing.pause_ms > 0 {
                            std::thread::sleep(Duration::from_millis(pacing.pause_ms));
                        }
                        let mut sample_logits = logits.clone();
                        let next_tok = sample_next_token(
                            &mut sample_logits,
                            &generated_ids,
                            sampling,
                            &mut rng,
                        );
                        if first_token_ms.is_none() {
                            first_token_ms = Some(t_start.elapsed().as_secs_f64() * 1000.0);
                        }
                        if is_generation_stop(tokenizer, next_tok) {
                            stop_reason = "eos";
                            break;
                        }
                        emit_decoded_piece(
                            tokenizer,
                            &mut decoder,
                            next_tok,
                            show_special,
                            &mut generated_ids,
                            &mut generated_text,
                            &mut on_piece,
                        );
                        if cancelled() {
                            stop_reason = "cancelled";
                            break;
                        }
                        if generated_ids.len() >= max_tokens {
                            break;
                        }
                        if state.seq_len + 1 > state.kv.max_seq_len() {
                            stop_reason = "context_limit";
                            break;
                        }
                        let p = *next_mrope_pos;
                        if !model.forward_tokens_with_hc_tail(
                            &[next_tok],
                            None,
                            Some(&[[p, p, p, p]]),
                            state,
                            &mut logits,
                            None,
                            Some(decode_pool),
                            None,
                            &mut cancelled,
                        )? {
                            stop_reason = "cancelled";
                            break;
                        }
                        *next_mrope_pos += 1;
                        cached_tokens.push(next_tok);
                    }
                }

                let flush = decoder.finish();
                if !flush.is_empty() {
                    generated_text.push_str(&flush);
                    on_piece(&flush);
                }
                let decode_ms = t_dec_start.elapsed().as_secs_f64() * 1000.0;
                let ttft_ms = first_token_ms.unwrap_or_default();

                Ok(finish_hybrid_report(
                    model,
                    tokenizer,
                    mtp.as_ref().map(|_| mtp_controller.clone()),
                    schedule_snap,
                    bundle_report,
                    prompt_token_count,
                    reused_prompt_tokens,
                    generated_ids,
                    generated_text,
                    stop_reason,
                    ttft_ms,
                    decode_ms,
                    prefill_ms,
                    &thermal,
                    multimodal_tokens_used,
                    mmproj_fallback_note,
                    low_memory_trims,
                    low_memory_reclaimed_bytes,
                ))
            }
        }
    }

    /// Extract dense/hybrid final-layer normalized embedding vector for `text` without mutating
    /// conversational prefix state.
    pub fn embed_text(
        &mut self,
        text: &str,
        normalize: bool,
        backend: Option<&mut dyn PrefillGemmBackend>,
    ) -> Result<Vec<f32>, RuntimeError> {
        if text.trim().is_empty() {
            return Err(RuntimeError::InvalidRequest(
                "Embedding input is empty".into(),
            ));
        }
        match &mut self.engine {
            SessionEngine::Classic(c) => {
                let model = crate::transformer::TransformerModel::bind(&c.mapped, c.pack.as_ref())
                    .map_err(RunnerError::Transformer)?;
                let tokenizer = Tokenizer::from_gguf_data(&c.tokenizer_data)?;
                let ids = tokenizer.encode_data(text);
                if ids.is_empty() {
                    return Err(RuntimeError::Runner(RunnerError::EmptyPrompt));
                }
                let seq_cap = ids.len().clamp(32, self.schedule.max_context_len.max(32));
                let mut kv = crate::kv_cache::KvCache::new_checked(
                    model.config().n_layers,
                    seq_cap,
                    model.config().n_kv_heads,
                    model.config().head_dim,
                    self.schedule.kv_dtype,
                    &self.hw.memory,
                    crate::loader::MemoryGatePolicy::Safe,
                )
                .map_err(RunnerError::KvCache)?;
                let mut scratch = crate::transformer::TransformerScratch::new(
                    model.config(),
                    ids.len().clamp(1, 64),
                );
                let prefill_cores: Vec<usize> = self
                    .plan
                    .prefill_shares
                    .iter()
                    .filter(|s| s.weight_permille > 0)
                    .map(|s| s.core_id)
                    .collect();
                let prefill_weights: Vec<u32> = self
                    .plan
                    .prefill_shares
                    .iter()
                    .filter(|s| s.weight_permille > 0)
                    .map(|s| s.weight_permille)
                    .collect();
                let pool = (!prefill_cores.is_empty()).then(|| {
                    ClusterPool::for_inference(&prefill_cores, false, self.hw.cpu.isa.dotprod)
                });
                let mut out = vec![0.0f32; model.config().embed_dim];
                model
                    .forward_tokens_embedding_with_backend(
                        &ids,
                        0,
                        &mut kv,
                        &mut scratch,
                        &mut out,
                        normalize,
                        pool.as_ref(),
                        (!prefill_weights.is_empty()).then_some(prefill_weights.as_slice()),
                        backend,
                    )
                    .map_err(RunnerError::Transformer)?;
                Ok(out)
            }
            SessionEngine::Hybrid(h) => {
                let ids = h.tokenizer.encode_data(text);
                if ids.is_empty() {
                    return Err(RuntimeError::Runner(RunnerError::EmptyPrompt));
                }
                h.state.reset();
                let mut out = vec![0.0f32; h.model.config.n_embd];
                h.model.forward_tokens_embedding(
                    &ids,
                    &mut h.state,
                    &mut out,
                    normalize,
                    Some(&h.prefill_pool),
                    Some(&h.core_weights),
                )?;
                h.state.reset();
                h.cached_tokens.clear();
                h.next_mrope_pos = 0;
                Ok(out)
            }
        }
    }

    /// Snapshot live session telemetry (`arch`, `profile`, `tensor_store`, `memory_mb`).
    pub fn metrics_snapshot(&self) -> SessionMetricsSnapshot {
        let mem = probe_memory();
        let store = match &self.engine {
            SessionEngine::Hybrid(h) => Some(h.model.cache_metrics()),
            SessionEngine::Classic(_) => None,
        };
        SessionMetricsSnapshot {
            hybrid_moe: self.is_hybrid(),
            profile: self.schedule.profile.as_str().to_string(),
            memory_mode: format!("{:?}", self.schedule.memory_mode),
            thermal_regime: self.schedule.thermal_regime.as_str().to_string(),
            allow_gpu: self.schedule.allow_gpu,
            allow_npu: self.schedule.allow_npu,
            max_context_len: self.schedule.max_context_len,
            host_available_mib: mem.available_kib / 1024,
            tensor_store: store,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SessionMetricsSnapshot {
    pub hybrid_moe: bool,
    pub profile: String,
    pub memory_mode: String,
    pub thermal_regime: String,
    pub allow_gpu: bool,
    pub allow_npu: bool,
    pub max_context_len: usize,
    pub host_available_mib: u64,
    pub tensor_store: Option<TensorStoreMetrics>,
}

fn resolve_vision_markers(
    tokenizer: &Tokenizer,
    img_tok_fallback: Option<usize>,
) -> (usize, Vec<usize>, Vec<usize>) {
    if let (Some(img), Some(end)) = (tokenizer.token_id("[IMG]"), tokenizer.token_id("[IMG_END]")) {
        return (img, Vec::new(), vec![end]);
    }
    if let (Some(vs), Some(ve)) = (
        tokenizer.token_id("<|vision_start|>"),
        tokenizer.token_id("<|vision_end|>"),
    ) {
        let img = tokenizer
            .token_id("<|image_pad|>")
            .or(img_tok_fallback)
            .unwrap_or(0);
        return (img, vec![vs], vec![ve]);
    }
    let img = tokenizer
        .token_id("<|image|>")
        .or_else(|| tokenizer.token_id("<image>"))
        .or(img_tok_fallback)
        .unwrap_or(0);
    let before = tokenizer
        .token_id("<|image_start|>")
        .or_else(|| tokenizer.token_id("<img>"))
        .into_iter()
        .collect();
    let after = tokenizer
        .token_id("<|image_end|>")
        .or_else(|| tokenizer.token_id("</img>"))
        .into_iter()
        .collect();
    (img, before, after)
}

fn resolve_multimodal_text_parts(
    tokenizer: &Tokenizer,
    arch: &str,
    enable_thinking: Option<bool>,
    raw_prompt: Option<&str>,
    chat_messages: &[ChatMessage],
) -> Result<(Vec<usize>, Vec<usize>), RuntimeError> {
    if let Some(raw) = raw_prompt {
        let mut prefix = Vec::new();
        if tokenizer.default_add_bos() {
            if let Some(bos) = tokenizer.bos_token_id() {
                prefix.push(bos);
            }
        }
        let suffix = tokenizer.encode(raw, false);
        Ok((prefix, suffix))
    } else {
        if chat_messages.is_empty() {
            return Err(RuntimeError::InvalidRequest(
                "No chat messages provided".into(),
            ));
        }
        Ok(tokenizer.encode_chat_around_image_slot(arch, chat_messages, enable_thinking))
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_hybrid_report(
    model: &HybridMoeModel,
    tokenizer: &Tokenizer,
    mtp_ctl: Option<MtpController>,
    schedule: AdaptiveScheduleDecision,
    bundle: BundleReport,
    prompt_tokens: usize,
    reused_prompt_tokens: usize,
    generated_ids: Vec<usize>,
    text: String,
    stop_reason: &str,
    ttft_ms: f64,
    decode_ms: f64,
    prefill_ms: f64,
    thermal: &ThermalThrottleController,
    multimodal_tokens_used: usize,
    mmproj_fallback_note: Option<String>,
    low_memory_trims: usize,
    low_memory_reclaimed_bytes: usize,
) -> BundleTurnReport {
    let n_gen = generated_ids.len();
    let new_prompt = prompt_tokens.saturating_sub(reused_prompt_tokens);
    let prefill_tok_per_sec = if prefill_ms > 0.0 {
        (new_prompt as f64) * 1000.0 / prefill_ms
    } else {
        0.0
    };
    let decode_tok_per_sec = if decode_ms > 0.0 && n_gen > 0 {
        (n_gen as f64) * 1000.0 / decode_ms
    } else {
        0.0
    };
    let tok_kind = match tokenizer.kind() {
        TokenizerKind::Gpt2ByteBpe => "gpt2_bpe",
        TokenizerKind::SentencePieceBpe => "sentencepiece_bpe",
    };
    let generation = GenerationResult {
        arch: model.bundle.primary().meta.arch.clone(),
        tokenizer_kind: tok_kind.to_string(),
        used_pack: false,
        prompt_tokens,
        reused_prompt_tokens,
        context_capacity: schedule.max_context_len,
        omitted_turns: 0,
        generated_tokens: n_gen,
        generated_token_ids: generated_ids,
        text,
        stop_reason: stop_reason.to_string(),
        ttft_ms,
        prefill_ms,
        decode_ms,
        prefill_tok_per_sec,
        decode_tok_per_sec,
        thermal_regime: thermal.last_decision().regime.as_str().to_string(),
        thermal_throttle_events: thermal.throttle_events(),
        lookup_drafted: 0,
        lookup_accepted: 0,
        stripe_bytes: 0,
        stripe_setup_ms: 0.0,
    };
    let ts_metrics = model.cache_metrics();
    let (mtp_drafted, mtp_accepted, mtp_acceptance_rate, mtp_disabled_reason) = match mtp_ctl {
        Some(c) => (
            Some(c.total_drafted),
            Some(c.total_accepted),
            Some(c.cumulative_acceptance_rate()),
            c.disable_reason,
        ),
        None => (None, None, None, None),
    };
    BundleTurnReport {
        generation,
        schedule,
        bundle,
        tensor_store: Some(ts_metrics),
        mtp_drafted,
        mtp_accepted,
        mtp_acceptance_rate,
        mtp_disabled_reason,
        multimodal_tokens_used,
        mmproj_fallback_note,
        low_memory_trims,
        low_memory_reclaimed_bytes,
    }
}

fn open_classic_mapped(
    bundle: &ModelBundle,
    cfg: &BundleSessionConfig,
    hw: &HardwareProfile,
) -> Result<MappedGgufFile, RuntimeError> {
    if bundle.shard_indices.len() > 1 {
        return Err(RuntimeError::InvalidRequest(
            "split shards for dense non-MoE models require out-of-core shard support".into(),
        ));
    }
    let evict_pages = matches!(
        cfg.profile,
        OperatingProfile::UltraLowRam | OperatingProfile::StorageStreaming
    ) || (cfg.profile == OperatingProfile::LowRam
        && bundle.primary().provider.len() > hw.memory.available_kib.saturating_mul(1024) / 2);
    #[cfg(unix)]
    if let Some((_, fd)) = cfg.spec.unix_fds.first() {
        if cfg.spec.model_inputs.is_empty() {
            let mut mapped = MappedGgufFile::from_fd(*fd, &hw.memory, MemoryGatePolicy::Safe)?;
            if evict_pages {
                mapped.set_evict_pages(true);
            }
            return Ok(mapped);
        }
    }
    let src = &bundle.primary().source_id;
    Ok(MappedGgufFile::open_streaming(
        src,
        &hw.memory,
        MemoryGatePolicy::Safe,
        evict_pages,
    )?)
}

fn resolve_exp_store_sidecar(
    bundle: &ModelBundle,
    explicit: Option<&Path>,
) -> Result<Option<Arc<ExpertStoreReader>>, RuntimeError> {
    if let Some(p) = explicit {
        return Ok(Some(Arc::new(ExpertStoreReader::open_path(p)?)));
    }
    let src = Path::new(&bundle.primary().source_id);
    if src.is_file() {
        let candidate = PathBuf::from(format!("{}.pnpu-exp", src.display()));
        if candidate.is_file() {
            return Ok(Some(Arc::new(ExpertStoreReader::open_path(candidate)?)));
        }
    }
    Ok(None)
}

fn estimate_trunk_non_expert_bytes(bundle: &ModelBundle) -> usize {
    let mut bytes = 0usize;
    for name in bundle.tensor_names() {
        if name.contains("ffn_gate_exps")
            || name.contains("ffn_up_exps")
            || name.contains("ffn_down_exps")
            || name == "token_embd.weight"
            || name == "per_layer_token_embd.weight"
        {
            continue;
        }
        if let Some(loc) = bundle.tensor(name) {
            bytes = bytes.saturating_add(loc.byte_size as usize);
        }
    }
    bytes
}

fn emit_decoded_piece(
    tokenizer: &Tokenizer,
    decoder: &mut StreamingDecoder,
    tid: usize,
    show_special: bool,
    generated_ids: &mut Vec<usize>,
    generated_text: &mut String,
    on_piece: &mut impl FnMut(&str),
) {
    generated_ids.push(tid);
    let piece = decoder.push_token(tokenizer, tid, !show_special);
    if !piece.is_empty() {
        generated_text.push_str(&piece);
        on_piece(&piece);
    }
}

fn is_generation_stop(tokenizer: &Tokenizer, tid: usize) -> bool {
    tokenizer.is_stop_token(tid) || tokenizer.eos_token_id() == Some(tid)
}

fn argmax_slice(vals: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GGUF_MAGIC;
    use crate::quant::QuantType;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    struct RawT {
        name: String,
        dims: Vec<u64>,
        bytes: Vec<u8>,
    }

    fn write_gguf(
        path: &Path,
        kv: &[(&str, u32, Vec<u8>)],
        tensors: &[RawT],
    ) -> std::io::Result<()> {
        let align = 32usize;
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kv.len() as u64).to_le_bytes());
        for (k, vt, vb) in kv {
            push_str(&mut out, k);
            out.extend_from_slice(&vt.to_le_bytes());
            out.extend_from_slice(vb);
        }
        let mut off = 0u64;
        for t in tensors {
            push_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&QuantType::F32.to_gguf_id_raw().to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
            off += (t.bytes.len().div_ceil(align) * align) as u64;
        }
        while !out.len().is_multiple_of(align) {
            out.push(0);
        }
        for t in tensors {
            out.extend_from_slice(&t.bytes);
            while !out.len().is_multiple_of(align) {
                out.push(0);
            }
        }
        std::fs::write(path, out)
    }

    trait F32RawExt {
        fn to_gguf_id_raw(self) -> u32;
    }
    impl F32RawExt for QuantType {
        fn to_gguf_id_raw(self) -> u32 {
            0
        }
    }

    fn encode_str_arr(items: &[&str]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&8u32.to_le_bytes());
        v.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for &s in items {
            push_str(&mut v, s);
        }
        v
    }

    fn encode_i32_arr(items: &[i32]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&5u32.to_le_bytes());
        v.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for &x in items {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v
    }

    fn encode_bool_arr(items: &[bool]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&7u32.to_le_bytes());
        v.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for &x in items {
            v.push(u8::from(x));
        }
        v
    }

    fn f32_bytes(len: usize, seed: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 4);
        for i in 0..len {
            let x = ((((i * 23 + seed * 13) % 73) as f32) - 36.0) * (0.2 / 36.0);
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn write_tiny_qwen4_test_gguf(path: &Path, with_embedded_mtp: bool, eos_token_id: u32) {
        write_qwen4_fixture(path, with_embedded_mtp, eos_token_id, false);
    }

    fn write_qwen4_fixture(
        path: &Path,
        with_embedded_mtp: bool,
        eos_token_id: u32,
        tied_logits: bool,
    ) {
        let n_embd = 16usize;
        let hc = 2usize;
        let hc_dim = hc * n_embd;
        let low_rank = 8usize;
        let n_heads = 2usize;
        let n_kv_heads = 1usize;
        let head_dim = 8usize;
        let exp_ffn = 16usize;
        let n_experts = 2usize;
        let tokens = [
            "h",
            "e",
            "l",
            "o",
            " ",
            "<|im_start|>",
            "user",
            "\n",
            "assistant",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
        ];
        let vocab = tokens.len();
        let ones = |n: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 4);
            for _ in 0..n {
                out.extend_from_slice(&1.0f32.to_le_bytes());
            }
            out
        };
        let mut tensors = vec![
            RawT {
                name: "token_embd.weight".into(),
                dims: vec![n_embd as u64, vocab as u64],
                bytes: f32_bytes(vocab * n_embd, 1),
            },
            RawT {
                name: "output_hc_norm.weight".into(),
                dims: vec![hc_dim as u64],
                bytes: ones(hc_dim),
            },
            RawT {
                name: "output_hc_down.weight".into(),
                dims: vec![hc_dim as u64, low_rank as u64],
                bytes: f32_bytes(hc_dim * low_rank, 2),
            },
            RawT {
                name: "output_hc_up.weight".into(),
                dims: vec![low_rank as u64, hc_dim as u64],
                bytes: f32_bytes(low_rank * hc_dim, 3),
            },
            RawT {
                name: "output.weight".into(),
                dims: vec![n_embd as u64, vocab as u64],
                bytes: if tied_logits {
                    vec![0; vocab * n_embd * 4]
                } else {
                    f32_bytes(vocab * n_embd, 4)
                },
            },
        ];
        let push_layer = |dst: &mut Vec<RawT>, il: usize, seed_off: usize| {
            dst.extend([
                RawT {
                    name: format!("blk.{il}.hc_attn_norm.weight"),
                    dims: vec![hc_dim as u64],
                    bytes: ones(hc_dim),
                },
                RawT {
                    name: format!("blk.{il}.hc_attn_down_inject.weight"),
                    dims: vec![hc_dim as u64, (low_rank + hc) as u64],
                    bytes: f32_bytes(hc_dim * (low_rank + hc), 5 + seed_off),
                },
                RawT {
                    name: format!("blk.{il}.hc_attn_up.weight"),
                    dims: vec![low_rank as u64, hc_dim as u64],
                    bytes: f32_bytes(low_rank * hc_dim, 6 + seed_off),
                },
                RawT {
                    name: format!("blk.{il}.attn_q.weight"),
                    dims: vec![n_embd as u64, (n_heads * head_dim * 2) as u64],
                    bytes: f32_bytes(n_heads * head_dim * 2 * n_embd, 7 + seed_off),
                },
                RawT {
                    name: format!("blk.{il}.attn_k.weight"),
                    dims: vec![n_embd as u64, (n_kv_heads * head_dim) as u64],
                    bytes: f32_bytes(n_kv_heads * head_dim * n_embd, 8 + seed_off),
                },
                RawT {
                    name: format!("blk.{il}.attn_v.weight"),
                    dims: vec![n_embd as u64, (n_kv_heads * head_dim) as u64],
                    bytes: f32_bytes(n_kv_heads * head_dim * n_embd, 9 + seed_off),
                },
                RawT {
                    name: format!("blk.{il}.attn_output.weight"),
                    dims: vec![(n_heads * head_dim) as u64, n_embd as u64],
                    bytes: f32_bytes(n_embd * n_heads * head_dim, 10 + seed_off),
                },
                RawT {
                    name: format!("blk.{il}.attn_q_norm.weight"),
                    dims: vec![head_dim as u64],
                    bytes: ones(head_dim),
                },
                RawT {
                    name: format!("blk.{il}.attn_k_norm.weight"),
                    dims: vec![head_dim as u64],
                    bytes: ones(head_dim),
                },
                RawT {
                    name: format!("blk.{il}.hc_ffn_norm.weight"),
                    dims: vec![hc_dim as u64],
                    bytes: ones(hc_dim),
                },
                RawT {
                    name: format!("blk.{il}.hc_ffn_down_inject.weight"),
                    dims: vec![hc_dim as u64, (low_rank + hc) as u64],
                    bytes: f32_bytes(hc_dim * (low_rank + hc), 11 + seed_off),
                },
                RawT {
                    name: format!("blk.{il}.hc_ffn_up.weight"),
                    dims: vec![low_rank as u64, hc_dim as u64],
                    bytes: f32_bytes(low_rank * hc_dim, 12 + seed_off),
                },
                RawT {
                    name: format!("blk.{il}.ffn_gate_inp.weight"),
                    dims: vec![n_embd as u64, n_experts as u64],
                    bytes: f32_bytes(n_experts * n_embd, 13 + seed_off),
                },
                RawT {
                    name: format!("blk.{il}.ffn_gate_exps.weight"),
                    dims: vec![n_embd as u64, exp_ffn as u64, n_experts as u64],
                    bytes: f32_bytes(n_experts * exp_ffn * n_embd, 14 + seed_off),
                },
                RawT {
                    name: format!("blk.{il}.ffn_up_exps.weight"),
                    dims: vec![n_embd as u64, exp_ffn as u64, n_experts as u64],
                    bytes: f32_bytes(n_experts * exp_ffn * n_embd, 15 + seed_off),
                },
                RawT {
                    name: format!("blk.{il}.ffn_down_exps.weight"),
                    dims: vec![exp_ffn as u64, n_embd as u64, n_experts as u64],
                    bytes: f32_bytes(n_experts * n_embd * exp_ffn, 16 + seed_off),
                },
            ]);
        };
        push_layer(&mut tensors, 0, 0);
        if with_embedded_mtp {
            push_layer(&mut tensors, 1, 20);
            tensors.extend([
                RawT {
                    name: "blk.1.nextn.enorm.weight".into(),
                    dims: vec![n_embd as u64],
                    bytes: ones(n_embd),
                },
                RawT {
                    name: "blk.1.nextn.hnorm.weight".into(),
                    dims: vec![hc_dim as u64],
                    bytes: ones(hc_dim),
                },
                RawT {
                    name: "blk.1.nextn.eh_proj.weight".into(),
                    dims: vec![(2 * n_embd) as u64, n_embd as u64],
                    bytes: f32_bytes(n_embd * 2 * n_embd, 37),
                },
                RawT {
                    name: "blk.1.nextn.hc_head_norm.weight".into(),
                    dims: vec![hc_dim as u64],
                    bytes: ones(hc_dim),
                },
                RawT {
                    name: "blk.1.nextn.hc_head_down.weight".into(),
                    dims: vec![hc_dim as u64, low_rank as u64],
                    bytes: f32_bytes(hc_dim * low_rank, 38),
                },
                RawT {
                    name: "blk.1.nextn.hc_head_up.weight".into(),
                    dims: vec![low_rank as u64, hc_dim as u64],
                    bytes: f32_bytes(low_rank * hc_dim, 39),
                },
            ]);
        }
        let kv_str = |s: &str| {
            let mut v = Vec::new();
            push_str(&mut v, s);
            v
        };
        let t_types = vec![1i32; vocab];
        let mut kv = vec![
            ("general.architecture", 8, kv_str("qwen4exp")),
            ("qwen4exp.block_count", 4, 1u32.to_le_bytes().to_vec()),
            (
                "qwen4exp.embedding_length",
                4,
                (n_embd as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.head_count",
                4,
                (n_heads as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.head_count_kv",
                4,
                (n_kv_heads as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.key_length",
                4,
                (head_dim as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.layer_norm_rms_epsilon",
                6,
                1e-6f32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.rope.dimension_count",
                4,
                8u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.rope.freq_base",
                6,
                10000.0f32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.rope.dimension_sections",
                9,
                encode_i32_arr(&[2, 1, 1, 0]),
            ),
            (
                "qwen4exp.attention.recurrent_layers",
                9,
                encode_bool_arr(&[false]),
            ),
            (
                "qwen4exp.expert_count",
                4,
                (n_experts as u32).to_le_bytes().to_vec(),
            ),
            ("qwen4exp.expert_used_count", 4, 1u32.to_le_bytes().to_vec()),
            (
                "qwen4exp.expert_feed_forward_length",
                4,
                (exp_ffn as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.hyper_connection.count",
                4,
                (hc as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.hyper_connection.low_rank",
                4,
                (low_rank as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.vocab_size",
                4,
                (vocab as u32).to_le_bytes().to_vec(),
            ),
            ("qwen4exp.context_length", 4, 64u32.to_le_bytes().to_vec()),
            ("tokenizer.ggml.model", 8, kv_str("gpt2")),
            ("tokenizer.ggml.pre", 8, kv_str("qwen4exp")),
            ("tokenizer.ggml.tokens", 9, encode_str_arr(&tokens)),
            ("tokenizer.ggml.token_type", 9, encode_i32_arr(&t_types)),
            (
                "tokenizer.ggml.eos_token_id",
                4,
                eos_token_id.to_le_bytes().to_vec(),
            ),
        ];
        if with_embedded_mtp {
            kv.push((
                "qwen4exp.nextn_predict_layers",
                4,
                1u32.to_le_bytes().to_vec(),
            ));
        }
        write_gguf(path, &kv, &tensors).unwrap();
    }

    #[test]
    fn bundle_session_runs_qwen4_hybrid_text_and_handles_missing_mmproj_fallback() {
        let dir = std::env::temp_dir().join("pnpu_runtime_bridge_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_qwen4.gguf");
        write_tiny_qwen4_test_gguf(&path, false, 9);

        let hw = HardwareProfile::collect();
        let cfg = BundleSessionConfig {
            spec: BundleInputSpec {
                model_inputs: vec![path.to_string_lossy().into_owned()],
                discover_siblings: false,
                ..Default::default()
            },
            profile: OperatingProfile::UltraLowRam,
            mtp_policy: MtpPolicy::Auto,
            context_len_override: Some(64),
            ..Default::default()
        };
        let mut session = BundleInferenceSession::open(cfg, hw, None).unwrap();
        assert!(session.is_hybrid());
        assert_eq!(session.schedule.profile, OperatingProfile::UltraLowRam);

        let dummy_img = RgbImageInput::new(4, 4, vec![128u8; 4 * 4 * 3]).unwrap();
        let mut streamed = String::new();
        let rep = session
            .generate_turn(
                &[ChatMessage {
                    role: "user".into(),
                    content: "hello".into(),
                }],
                None,
                &[dummy_img],
                4,
                &SamplingParams::greedy(),
                false,
                None,
                |piece| streamed.push_str(piece),
                || false,
            )
            .unwrap();
        assert_eq!(rep.generation.arch, "qwen4exp");
        assert!(rep.mmproj_fallback_note.is_some());
        assert!(rep.tensor_store.is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mtp_cache_only_tracks_committed_tokens_at_capacity_and_cancellation() {
        let tmp = crate::transformer::TempFileGuard::path_only(None, "qwen4_mtp_cache.gguf");
        // All-zero output weights ensure the winner is always token 0 ("h"),
        // never a stop or a platform-specific near tie.
        write_qwen4_fixture(&tmp.path, true, 10, true);
        let cfg = BundleSessionConfig {
            spec: BundleInputSpec {
                model_inputs: vec![tmp.path.to_string_lossy().into_owned()],
                discover_siblings: false,
                ..Default::default()
            },
            profile: OperatingProfile::Balanced,
            mtp_policy: MtpPolicy::ForceEnable,
            context_len_override: Some(64),
            ..Default::default()
        };
        let mut session =
            BundleInferenceSession::open(cfg, HardwareProfile::collect(), None).unwrap();
        let run = |session: &mut BundleInferenceSession, prompt: &str, n, interrupt| {
            let seen = std::cell::Cell::new(false);
            let report = session
                .generate_turn(
                    &[],
                    Some(prompt),
                    &[],
                    n,
                    &SamplingParams::greedy(),
                    false,
                    None,
                    |_| seen.set(true),
                    || interrupt && seen.get(),
                )
                .unwrap();
            assert!(report.mtp_disabled_reason.is_none());
            assert_eq!(report.generation.prompt_tokens, prompt.len());
            assert_eq!(seen.get(), n > 0);
            let SessionEngine::Hybrid(h) = &session.engine else {
                panic!("expected hybrid engine")
            };
            assert_eq!(h.cached_tokens.len(), h.state.seq_len);
            assert_eq!(h.next_mrope_pos, h.state.seq_len);
            assert_eq!(h.state.kv.seq_len(), h.state.seq_len);
            (report.generation, h.state.seq_len, h.state.kv.max_seq_len())
        };
        let (zero, committed, capacity) = run(&mut session, "h", 0, false);
        assert_eq!(zero.generated_tokens, 0);
        assert_eq!(committed, 1);
        let (cancelled, committed, _) = run(&mut session, "hh", 4, true);
        assert_eq!(cancelled.stop_reason, "cancelled");
        assert_eq!(committed, 2);
        let (full, committed, _) = run(&mut session, &"h".repeat(capacity - 1), 4, false);
        assert_eq!(full.stop_reason, "context_limit");
        assert_eq!(full.generated_token_ids, [0, 0]);
        assert_eq!(committed, capacity);
    }

    #[test]
    fn bundle_session_mtp_spec_stops_cleanly_when_first_token_is_eos() {
        let dir = std::env::temp_dir().join("pnpu_runtime_mtp_first_eos_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let probe_path = dir.join("tiny_qwen4_mtp_probe.gguf");
        write_tiny_qwen4_test_gguf(&probe_path, true, 10);

        let hw = HardwareProfile::collect();
        let probe_cfg = BundleSessionConfig {
            spec: BundleInputSpec {
                model_inputs: vec![probe_path.to_string_lossy().into_owned()],
                discover_siblings: false,
                ..Default::default()
            },
            profile: OperatingProfile::Balanced,
            mtp_policy: MtpPolicy::ForceEnable,
            context_len_override: Some(64),
            ..Default::default()
        };
        let mut probe_session = BundleInferenceSession::open(probe_cfg, hw.clone(), None).unwrap();
        let probe_rep = probe_session
            .generate_turn(
                &[ChatMessage {
                    role: "user".into(),
                    content: "hello".into(),
                }],
                None,
                &[],
                4,
                &SamplingParams::greedy(),
                false,
                None,
                |_| {},
                || false,
            )
            .unwrap();
        assert!(
            probe_rep.mtp_disabled_reason.is_none(),
            "expected ForceEnable embedded MTP to be active: {:?}",
            probe_rep.mtp_disabled_reason
        );

        let (eos_path, expected_eos_id) = match probe_rep.generation.generated_token_ids.first() {
            Some(&tok) => {
                let p = dir.join("tiny_qwen4_mtp_eos.gguf");
                write_tiny_qwen4_test_gguf(&p, true, tok as u32);
                (p, tok as u32)
            }
            None => (probe_path.clone(), 10u32),
        };
        let _ = expected_eos_id;

        let eos_cfg = BundleSessionConfig {
            spec: BundleInputSpec {
                model_inputs: vec![eos_path.to_string_lossy().into_owned()],
                discover_siblings: false,
                ..Default::default()
            },
            profile: OperatingProfile::Balanced,
            mtp_policy: MtpPolicy::ForceEnable,
            context_len_override: Some(64),
            ..Default::default()
        };
        let mut eos_session = BundleInferenceSession::open(eos_cfg, hw, None).unwrap();
        let mut streamed = String::new();
        let eos_rep = eos_session
            .generate_turn(
                &[ChatMessage {
                    role: "user".into(),
                    content: "hello".into(),
                }],
                None,
                &[],
                4,
                &SamplingParams::greedy(),
                false,
                None,
                |piece| streamed.push_str(piece),
                || false,
            )
            .unwrap();
        assert!(eos_rep.mtp_disabled_reason.is_none());
        assert_eq!(eos_rep.generation.stop_reason, "eos");
        assert_eq!(eos_rep.generation.generated_tokens, 0);
        assert!(eos_rep.generation.generated_token_ids.is_empty());
        assert!(streamed.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multimodal_user_turn_placement_works_for_chatml_and_mistral_tekken() {
        use crate::gguf::GgufTokenizerData;

        let chatml_tokens = vec![
            "<|im_start|>".to_string(),
            "<|im_end|>".to_string(),
            "<|vision_start|>".to_string(),
            "<|image_pad|>".to_string(),
            "<|vision_end|>".to_string(),
            "system".to_string(),
            "user".to_string(),
            "assistant".to_string(),
            "\u{010A}".to_string(),
            "Hi".to_string(),
            "Look".to_string(),
        ];
        let chatml_tok = Tokenizer::from_gguf_data(&GgufTokenizerData {
            model: "gpt2".into(),
            pre_tokenizer: Some("qwen2".into()),
            tokens: chatml_tokens.clone(),
            scores: vec![],
            merges: vec![],
            token_types: vec![3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1],
            bos_token_id: None,
            eos_token_id: Some(1),
            unk_token_id: None,
            add_bos_token: Some(false),
            add_eos_token: None,
            chat_template: None,
        })
        .unwrap();
        let (pre, suf) = chatml_tok.encode_chat_around_image_slot(
            "qwen2",
            &[
                ChatMessage {
                    role: "system".into(),
                    content: "Hi".into(),
                },
                ChatMessage {
                    role: "user".into(),
                    content: "Look".into(),
                },
            ],
            None,
        );
        let pre_str = chatml_tok.decode(&pre, false);
        let suf_str = chatml_tok.decode(&suf, false);
        assert!(
            pre_str.contains("<|im_start|>system") && pre_str.ends_with("<|im_start|>user\n"),
            "ChatML prefix must end inside user turn, got: {pre_str:?}"
        );
        assert!(
            suf_str.starts_with("Look") && suf_str.contains("<|im_start|>assistant\n"),
            "ChatML suffix must start with user query and open assistant turn, got: {suf_str:?}"
        );

        let tekken_tokens = vec![
            "<unk>".into(),
            "<s>".into(),
            "</s>".into(),
            "[INST]".into(),
            "[/INST]".into(),
            "[IMG]".into(),
            "[IMG_END]".into(),
            "[SYSTEM_PROMPT]".into(),
            "[/SYSTEM_PROMPT]".into(),
            "Sys".into(),
            "See".into(),
        ];
        let tekken_tok = Tokenizer::from_gguf_data(&GgufTokenizerData {
            model: "gpt2".into(),
            pre_tokenizer: Some("tekken".into()),
            tokens: tekken_tokens,
            scores: vec![],
            merges: vec![],
            token_types: vec![3, 3, 3, 3, 3, 3, 3, 3, 3, 1, 1],
            bos_token_id: Some(1),
            eos_token_id: Some(2),
            unk_token_id: Some(0),
            add_bos_token: Some(true),
            add_eos_token: None,
            chat_template: None,
        })
        .unwrap();
        let (t_pre, t_suf) = tekken_tok.encode_chat_around_image_slot(
            "mistral3",
            &[
                ChatMessage {
                    role: "system".into(),
                    content: "Sys".into(),
                },
                ChatMessage {
                    role: "user".into(),
                    content: "See".into(),
                },
            ],
            None,
        );
        assert_eq!(t_pre.first().copied(), Some(1));
        assert_eq!(t_pre.last().copied(), Some(3)); // [INST]
        assert_eq!(t_suf.first().copied(), Some(10)); // "See"
        assert_eq!(t_suf.last().copied(), Some(4)); // [/INST]
    }

    #[test]
    fn classic_dense_model_with_pixtral_mmproj_runs_multimodal_generation() {
        let dir = std::env::temp_dir().join("pnpu_classic_pixtral_mm_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let llm_path = dir.join("tiny_mistral3.gguf");
        let mm_path = dir.join("mmproj-tiny-pixtral.gguf");

        let embd = 16usize;
        let n_heads = 2usize;
        let n_kv_heads = 1usize;
        let head_dim = 8usize;
        let ffn = 32usize;
        let v_embd = 8usize;
        let v_heads = 2usize;
        let v_ffn = 16usize;
        let p = 2usize;
        let merge = 2usize;
        let merge_dim = v_embd * merge * merge;

        let tokens = [
            "<unk>",
            "<s>",
            "</s>",
            "[INST]",
            "[/INST]",
            "[IMG]",
            "[IMG_END]",
            "[SYSTEM_PROMPT]",
            "[/SYSTEM_PROMPT]",
            "hi",
            "cat",
        ];
        let vocab = tokens.len();
        let ones = |n: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 4);
            for _ in 0..n {
                out.extend_from_slice(&1.0f32.to_le_bytes());
            }
            out
        };
        let llm_tensors = vec![
            RawT {
                name: "token_embd.weight".into(),
                dims: vec![embd as u64, vocab as u64],
                bytes: f32_bytes(vocab * embd, 1),
            },
            RawT {
                name: "output_norm.weight".into(),
                dims: vec![embd as u64],
                bytes: ones(embd),
            },
            RawT {
                name: "blk.0.attn_norm.weight".into(),
                dims: vec![embd as u64],
                bytes: ones(embd),
            },
            RawT {
                name: "blk.0.attn_q.weight".into(),
                dims: vec![embd as u64, (n_heads * head_dim) as u64],
                bytes: f32_bytes(n_heads * head_dim * embd, 2),
            },
            RawT {
                name: "blk.0.attn_k.weight".into(),
                dims: vec![embd as u64, (n_kv_heads * head_dim) as u64],
                bytes: f32_bytes(n_kv_heads * head_dim * embd, 3),
            },
            RawT {
                name: "blk.0.attn_v.weight".into(),
                dims: vec![embd as u64, (n_kv_heads * head_dim) as u64],
                bytes: f32_bytes(n_kv_heads * head_dim * embd, 4),
            },
            RawT {
                name: "blk.0.attn_output.weight".into(),
                dims: vec![(n_heads * head_dim) as u64, embd as u64],
                bytes: f32_bytes(embd * n_heads * head_dim, 5),
            },
            RawT {
                name: "blk.0.ffn_norm.weight".into(),
                dims: vec![embd as u64],
                bytes: ones(embd),
            },
            RawT {
                name: "blk.0.ffn_gate.weight".into(),
                dims: vec![embd as u64, ffn as u64],
                bytes: f32_bytes(ffn * embd, 6),
            },
            RawT {
                name: "blk.0.ffn_up.weight".into(),
                dims: vec![embd as u64, ffn as u64],
                bytes: f32_bytes(ffn * embd, 7),
            },
            RawT {
                name: "blk.0.ffn_down.weight".into(),
                dims: vec![ffn as u64, embd as u64],
                bytes: f32_bytes(embd * ffn, 8),
            },
        ];
        let kv_str = |s: &str| {
            let mut v = Vec::new();
            push_str(&mut v, s);
            v
        };
        let t_types = vec![3, 3, 3, 3, 3, 3, 3, 3, 3, 1, 1];
        let llm_kv = vec![
            ("general.architecture", 8, kv_str("mistral3")),
            ("general.name", 8, kv_str("tiny-mistral3")),
            ("mistral3.block_count", 4, 1u32.to_le_bytes().to_vec()),
            (
                "mistral3.embedding_length",
                4,
                (embd as u32).to_le_bytes().to_vec(),
            ),
            (
                "mistral3.feed_forward_length",
                4,
                (ffn as u32).to_le_bytes().to_vec(),
            ),
            (
                "mistral3.attention.head_count",
                4,
                (n_heads as u32).to_le_bytes().to_vec(),
            ),
            (
                "mistral3.attention.head_count_kv",
                4,
                (n_kv_heads as u32).to_le_bytes().to_vec(),
            ),
            (
                "mistral3.attention.key_length",
                4,
                (head_dim as u32).to_le_bytes().to_vec(),
            ),
            (
                "mistral3.attention.layer_norm_rms_epsilon",
                6,
                1e-5f32.to_le_bytes().to_vec(),
            ),
            (
                "mistral3.rope.freq_base",
                6,
                1_000_000.0f32.to_le_bytes().to_vec(),
            ),
            (
                "mistral3.rope.dimension_count",
                4,
                (head_dim as u32).to_le_bytes().to_vec(),
            ),
            ("mistral3.rope.scaling.type", 8, kv_str("yarn")),
            (
                "mistral3.rope.scaling.factor",
                6,
                4.0f32.to_le_bytes().to_vec(),
            ),
            (
                "mistral3.rope.scaling.original_context_length",
                4,
                32u32.to_le_bytes().to_vec(),
            ),
            (
                "mistral3.attention.temperature_scale",
                6,
                0.1f32.to_le_bytes().to_vec(),
            ),
            (
                "mistral3.vocab_size",
                4,
                (vocab as u32).to_le_bytes().to_vec(),
            ),
            ("mistral3.context_length", 4, 128u32.to_le_bytes().to_vec()),
            ("tokenizer.ggml.model", 8, kv_str("gpt2")),
            ("tokenizer.ggml.pre", 8, kv_str("tekken")),
            ("tokenizer.ggml.tokens", 9, encode_str_arr(&tokens)),
            ("tokenizer.ggml.token_type", 9, encode_i32_arr(&t_types)),
            (
                "tokenizer.ggml.bos_token_id",
                4,
                1u32.to_le_bytes().to_vec(),
            ),
            (
                "tokenizer.ggml.eos_token_id",
                4,
                2u32.to_le_bytes().to_vec(),
            ),
            ("tokenizer.ggml.add_bos_token", 7, vec![1]),
        ];
        write_gguf(&llm_path, &llm_kv, &llm_tensors).unwrap();

        let mm_tensors = vec![
            RawT {
                name: "v.patch_embd.weight".into(),
                dims: vec![p as u64, p as u64, 3, v_embd as u64],
                bytes: f32_bytes(v_embd * 3 * p * p, 20),
            },
            RawT {
                name: "v.pre_ln.weight".into(),
                dims: vec![v_embd as u64],
                bytes: ones(v_embd),
            },
            RawT {
                name: "v.blk.0.ln1.weight".into(),
                dims: vec![v_embd as u64],
                bytes: ones(v_embd),
            },
            RawT {
                name: "v.blk.0.attn_q.weight".into(),
                dims: vec![v_embd as u64, v_embd as u64],
                bytes: f32_bytes(v_embd * v_embd, 21),
            },
            RawT {
                name: "v.blk.0.attn_k.weight".into(),
                dims: vec![v_embd as u64, v_embd as u64],
                bytes: f32_bytes(v_embd * v_embd, 22),
            },
            RawT {
                name: "v.blk.0.attn_v.weight".into(),
                dims: vec![v_embd as u64, v_embd as u64],
                bytes: f32_bytes(v_embd * v_embd, 23),
            },
            RawT {
                name: "v.blk.0.attn_out.weight".into(),
                dims: vec![v_embd as u64, v_embd as u64],
                bytes: f32_bytes(v_embd * v_embd, 24),
            },
            RawT {
                name: "v.blk.0.ln2.weight".into(),
                dims: vec![v_embd as u64],
                bytes: ones(v_embd),
            },
            RawT {
                name: "v.blk.0.ffn_gate.weight".into(),
                dims: vec![v_embd as u64, v_ffn as u64],
                bytes: f32_bytes(v_ffn * v_embd, 25),
            },
            RawT {
                name: "v.blk.0.ffn_up.weight".into(),
                dims: vec![v_embd as u64, v_ffn as u64],
                bytes: f32_bytes(v_ffn * v_embd, 26),
            },
            RawT {
                name: "v.blk.0.ffn_down.weight".into(),
                dims: vec![v_ffn as u64, v_embd as u64],
                bytes: f32_bytes(v_embd * v_ffn, 27),
            },
            RawT {
                name: "mm.input_norm.weight".into(),
                dims: vec![v_embd as u64],
                bytes: ones(v_embd),
            },
            RawT {
                name: "mm.patch_merger.weight".into(),
                dims: vec![merge_dim as u64, v_embd as u64],
                bytes: f32_bytes(v_embd * merge_dim, 28),
            },
            RawT {
                name: "mm.1.weight".into(),
                dims: vec![v_embd as u64, embd as u64],
                bytes: f32_bytes(embd * v_embd, 29),
            },
            RawT {
                name: "mm.2.weight".into(),
                dims: vec![embd as u64, embd as u64],
                bytes: f32_bytes(embd * embd, 30),
            },
            RawT {
                name: "v.token_embd.img_break".into(),
                dims: vec![embd as u64],
                bytes: f32_bytes(embd, 31),
            },
        ];
        let mm_kv = vec![
            ("general.architecture", 8, kv_str("clip")),
            ("general.type", 8, kv_str("mmproj")),
            ("clip.has_vision_encoder", 7, vec![1]),
            ("clip.projector_type", 8, kv_str("pixtral")),
            ("clip.use_silu", 7, vec![1]),
            (
                "clip.vision.projection_dim",
                4,
                (embd as u32).to_le_bytes().to_vec(),
            ),
            (
                "clip.vision.embedding_length",
                4,
                (v_embd as u32).to_le_bytes().to_vec(),
            ),
            (
                "clip.vision.attention.head_count",
                4,
                (v_heads as u32).to_le_bytes().to_vec(),
            ),
            (
                "clip.vision.feed_forward_length",
                4,
                (v_ffn as u32).to_le_bytes().to_vec(),
            ),
            ("clip.vision.block_count", 4, 1u32.to_le_bytes().to_vec()),
            (
                "clip.vision.patch_size",
                4,
                (p as u32).to_le_bytes().to_vec(),
            ),
            (
                "clip.vision.spatial_merge_size",
                4,
                (merge as u32).to_le_bytes().to_vec(),
            ),
            ("clip.vision.image_size", 4, 16u32.to_le_bytes().to_vec()),
        ];
        write_gguf(&mm_path, &mm_kv, &mm_tensors).unwrap();

        let hw = HardwareProfile::collect();
        let cfg = BundleSessionConfig {
            spec: BundleInputSpec {
                model_inputs: vec![llm_path.to_string_lossy().into_owned()],
                discover_siblings: true, // Auto-discovers mmproj-tiny-pixtral.gguf without --mmproj
                ..Default::default()
            },
            profile: OperatingProfile::Balanced,
            mtp_policy: MtpPolicy::ForceDisable,
            context_len_override: Some(128),
            allow_mmproj_text_fallback: false,
            ..Default::default()
        };
        let mut session = BundleInferenceSession::open(cfg, hw, None).unwrap();
        assert!(!session.is_hybrid());
        assert!(session.bundle.mmproj().is_some());

        let img = RgbImageInput::new(8, 8, vec![96u8; 8 * 8 * 3]).unwrap();
        let rep = session
            .generate_turn(
                &[ChatMessage {
                    role: "user".into(),
                    content: "cat".into(),
                }],
                None,
                &[img],
                4,
                &SamplingParams::greedy(),
                false,
                None,
                |_| {},
                || false,
            )
            .unwrap();
        assert_eq!(rep.generation.arch, "mistral3");
        assert!(rep.mmproj_fallback_note.is_none());
        assert!(rep.multimodal_tokens_used > 0);
        assert!(rep.generation.generated_tokens > 0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
