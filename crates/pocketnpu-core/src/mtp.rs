//! Multi-Token Prediction (MTP / NextN) speculative drafting and exact rollback verification.
//!
//! Supports both:
//! - **Embedded MTP**: `blk.{n_trunk}.nextn.*` tensors stored inside the main GGUF shards (suppressing
//!   redundant external MTP files to avoid double memory usage).
//! - **External MTP**: standalone `mtp-*.gguf` bundle component (such as `mtp-Qwen4-35B-A3B-Q8_0.gguf`
//!   containing `blk.40.nextn.*`, QSA `BF16` indexer weights, `hc_*`, and 256-expert MoE).
//!
//! On memory- and storage-constrained devices (e.g. `<= 8 GiB` RAM / POCO X4 Pro SM6375 or
//! `OutOfCoreMemoryMode::FullOutOfCore`), `MtpPolicy::Auto` keeps MTP disabled by default so the
//! 1.91 GiB / 256-expert draft head never competes with trunk experts for RAM or flash IOPS.

use std::sync::{Arc, Mutex};

use crate::bundle::{BundleError, ModelBundle};
use crate::bundle_weights::{
    lookup_row_from_bundle, read_f32_tensor_from_bundle, BundleWeight, OutOfCoreError,
};
use crate::hybrid_moe::{
    forward_full_qsa_attention_batch, FullAttentionWeights, HybridMoeConfig, HybridMoeModel,
    HybridMoeState, OutOfCoreMemoryMode, QsaLayerIndexerState,
};
use crate::hyper_conn::{hc_combine_batch_inplace, hc_mix_batch, HcMixWeights};
use crate::kernels::ActivationScratch;
use crate::kv_cache::KvCache;
use crate::memory::KvCacheDtype;
use crate::moe::{forward_moe_batch, MoeLayerWeights};
use crate::ops::{grouped_rmsnorm_into, rmsnorm_into};
use crate::pool::ClusterPool;
use crate::scheduler::ThermalRegime;
use crate::tensor_store::{
    ExpertCacheConfig, ExpertCachePool, ExpertTransitionPredictor, LayerStagingArena,
};

const SM6375_MAX_AUTO_MTP_DISABLED_RAM_MB: usize = 8704;
const DEFAULT_MTP_STAGING_ARENA_BYTES: usize = 8 * 1024 * 1024;

/// Caller policy for Multi-Token Prediction speculative decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpPolicy {
    Auto,
    ForceEnable,
    ForceDisable,
}

/// Explanation returned by [`evaluate_mtp_policy`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpActivationDecision {
    pub enabled: bool,
    pub reason: String,
}

/// Determine whether MTP should be loaded/activated under the device RAM budget & memory mode.
pub fn evaluate_mtp_policy(
    bundle: &ModelBundle,
    memory_mode: OutOfCoreMemoryMode,
    usable_ram_mb: usize,
    policy: MtpPolicy,
) -> MtpActivationDecision {
    match policy {
        MtpPolicy::ForceDisable => MtpActivationDecision {
            enabled: false,
            reason: "MTP explicitly disabled by configuration".into(),
        },
        MtpPolicy::ForceEnable => {
            if !bundle.has_embedded_mtp && bundle.mtp().is_none() {
                MtpActivationDecision {
                    enabled: false,
                    reason: "MTP forced enabled but bundle has no embedded or external MTP weights"
                        .into(),
                }
            } else {
                MtpActivationDecision {
                    enabled: true,
                    reason: "MTP forced enabled by caller".into(),
                }
            }
        }
        MtpPolicy::Auto => {
            if !bundle.has_embedded_mtp && bundle.mtp().is_none() {
                return MtpActivationDecision {
                    enabled: false,
                    reason: "bundle contains no embedded or external MTP weights".into(),
                };
            }
            if memory_mode == OutOfCoreMemoryMode::FullOutOfCore {
                return MtpActivationDecision {
                    enabled: false,
                    reason: "MTP auto-disabled under FullOutOfCore streaming to avoid extra flash expert thrashing".into(),
                };
            }
            if usable_ram_mb <= SM6375_MAX_AUTO_MTP_DISABLED_RAM_MB {
                return MtpActivationDecision {
                    enabled: false,
                    reason: format!(
                        "MTP auto-disabled on {usable_ram_mb} MiB device (<= {SM6375_MAX_AUTO_MTP_DISABLED_RAM_MB} MiB threshold)"
                    ),
                };
            }
            MtpActivationDecision {
                enabled: true,
                reason: "MTP enabled automatically (sufficient RAM and resident trunk)".into(),
            }
        }
    }
}

/// Loaded `NextN` / `Qwen4-MTP` draft layer (`blk.{layer_idx}.*`).
pub struct MtpDraftModel {
    pub trunk_cfg: HybridMoeConfig,
    pub layer_idx: usize,
    pub is_embedded: bool,
    pub skipped_redundant_external: bool,
    pub mtp_bundle: Arc<ModelBundle>,
    pub tok_embd_bundle: Arc<ModelBundle>,
    pub expert_cache: Arc<ExpertCachePool>,
    pub staging_arena: LayerStagingArena,
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub eh_proj: BundleWeight,
    pub hc_attn: HcMixWeights,
    pub full_attn: FullAttentionWeights,
    pub hc_ffn: HcMixWeights,
    pub moe: MoeLayerWeights,
    pub hc_head: HcMixWeights,
    pub output_weight: Option<BundleWeight>,
}

/// Mutable state for MTP single-layer causal self-attention & QSA sparse indexer.
pub struct MtpState {
    pub kv: KvCache,
    pub qsa_state: QsaLayerIndexerState,
    pub seq_len: usize,
    pub scratch: ActivationScratch,
    pub predictor: Mutex<ExpertTransitionPredictor>,
}

/// Lightweight checkpoint for rolling back rejected MTP speculative draft steps.
#[derive(Clone)]
pub struct MtpStateSnapshot {
    pub seq_len: usize,
    pub qsa_k_raw_len: usize,
    pub qsa_pooled_len: usize,
    pub qsa_pos_len: usize,
}

impl MtpState {
    pub fn reset(&mut self) {
        self.kv.reset();
        self.qsa_state.reset();
        self.seq_len = 0;
    }

    pub fn snapshot(&self) -> MtpStateSnapshot {
        MtpStateSnapshot {
            seq_len: self.seq_len,
            qsa_k_raw_len: self.qsa_state.k_raw_hist.len(),
            qsa_pooled_len: self.qsa_state.pooled_keys.len(),
            qsa_pos_len: self.qsa_state.pos_hist.len(),
        }
    }

    pub fn restore(&mut self, snap: &MtpStateSnapshot) -> Result<(), OutOfCoreError> {
        self.seq_len = snap.seq_len;
        self.kv.set_seq_len(snap.seq_len)?;
        self.qsa_state.k_raw_hist.truncate(snap.qsa_k_raw_len);
        self.qsa_state.pooled_keys.truncate(snap.qsa_pooled_len);
        self.qsa_state.pos_hist.truncate(snap.qsa_pos_len);
        Ok(())
    }
}

impl MtpDraftModel {
    /// Load either embedded MTP (`blk.{n_trunk}.nextn.*` inside `trunk_model.bundle`, ignoring
    /// any redundant external MTP file) or standalone external `bundle.mtp()`.
    pub fn open_from_trunk(
        trunk_model: &HybridMoeModel,
        mtp_cache_cfg: ExpertCacheConfig,
        resident: bool,
    ) -> Result<Self, OutOfCoreError> {
        let bundle = &trunk_model.bundle;
        let trunk_cfg = trunk_model.config.clone();

        let (mtp_bundle, is_embedded, expert_cache) = if bundle.has_embedded_mtp {
            (
                Arc::clone(bundle),
                true,
                Arc::clone(&trunk_model.expert_cache),
            )
        } else if let Some(mtp_idx) = bundle.mtp_idx {
            let view = bundle.component_bundle_view(mtp_idx)?;
            let cache = ExpertCachePool::open_from_bundle(Arc::clone(&view), mtp_cache_cfg)?;
            (view, false, cache)
        } else {
            return Err(OutOfCoreError::Bundle(BundleError::IncompatibleComponent {
                component: bundle.primary().source_id.clone(),
                reason: "bundle contains neither embedded nextn tensors nor an external MTP GGUF"
                    .into(),
            }));
        };

        let layer_idx = discover_mtp_layer_index(&mtp_bundle)
            .ok_or_else(|| OutOfCoreError::MissingTensor("blk.<il>.nextn.eh_proj.weight".into()))?;

        let d = trunk_cfg.n_embd;
        let hc_dim = trunk_cfg.hc * d;
        let enorm = read_f32_tensor_from_bundle(
            &mtp_bundle,
            &format!("blk.{layer_idx}.nextn.enorm.weight"),
            d,
        )?;
        let hnorm = read_f32_tensor_from_bundle(
            &mtp_bundle,
            &format!("blk.{layer_idx}.nextn.hnorm.weight"),
            hc_dim,
        )?;
        let eh_proj = BundleWeight::load(
            &mtp_bundle,
            &format!("blk.{layer_idx}.nextn.eh_proj.weight"),
            d,
            2 * d,
            resident,
        )?;

        let hc_attn = HcMixWeights::load(
            &mtp_bundle,
            &format!("blk.{layer_idx}.hc_attn"),
            trunk_cfg.hc,
            d,
            trunk_cfg.hc_low_rank,
            true,
            resident,
        )?;
        let full_attn =
            FullAttentionWeights::load(&mtp_bundle, layer_idx, 0, &trunk_cfg, resident)?;
        let hc_ffn = HcMixWeights::load(
            &mtp_bundle,
            &format!("blk.{layer_idx}.hc_ffn"),
            trunk_cfg.hc,
            d,
            trunk_cfg.hc_low_rank,
            true,
            resident,
        )?;
        let moe = MoeLayerWeights::load(
            &mtp_bundle,
            layer_idx,
            d,
            trunk_cfg.expert_ffn_dim,
            trunk_cfg.shexp_ffn_dim,
            trunk_cfg.n_experts,
            trunk_cfg.n_expert_used,
            trunk_cfg.expert_weights_scale,
            resident,
        )?;
        let hc_head = HcMixWeights::load(
            &mtp_bundle,
            &format!("blk.{layer_idx}.nextn.hc_head"),
            trunk_cfg.hc,
            d,
            trunk_cfg.hc_low_rank,
            false,
            resident,
        )?;

        let output_weight = if !is_embedded && mtp_bundle.tensor("output.weight").is_some() {
            Some(BundleWeight::load(
                &mtp_bundle,
                "output.weight",
                trunk_cfg.vocab_size,
                d,
                resident,
            )?)
        } else {
            None
        };
        let tok_embd_bundle = if !is_embedded && mtp_bundle.tensor("token_embd.weight").is_some() {
            Arc::clone(&mtp_bundle)
        } else {
            Arc::clone(bundle)
        };

        Ok(Self {
            trunk_cfg,
            layer_idx,
            is_embedded,
            skipped_redundant_external: is_embedded && bundle.redundant_external_mtp,
            mtp_bundle,
            tok_embd_bundle,
            expert_cache,
            staging_arena: LayerStagingArena::new(DEFAULT_MTP_STAGING_ARENA_BYTES),
            enorm,
            hnorm,
            eh_proj,
            hc_attn,
            full_attn,
            hc_ffn,
            moe,
            hc_head,
            output_weight,
        })
    }

    pub fn new_state(
        &self,
        context_len: usize,
        kv_dtype: KvCacheDtype,
    ) -> Result<MtpState, OutOfCoreError> {
        let cap = context_len.min(self.trunk_cfg.max_seq_len).max(1);
        let kv = KvCache::new(
            1,
            cap,
            self.trunk_cfg.n_kv_heads,
            self.trunk_cfg.head_dim,
            kv_dtype,
        )?;
        Ok(MtpState {
            kv,
            qsa_state: QsaLayerIndexerState::new(),
            seq_len: 0,
            scratch: ActivationScratch::default(),
            predictor: Mutex::new(ExpertTransitionPredictor::new(
                self.layer_idx + 1,
                self.trunk_cfg.n_experts,
                4,
            )),
        })
    }

    /// Execute one speculative NextN step from `(input_token_id, h_prev[hc * n_embd])` using M-RoPE
    /// position `rope_pos`, returning `(draft_token, next_h_draft[hc * n_embd])`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_step(
        &self,
        trunk_model: &HybridMoeModel,
        state: &mut MtpState,
        input_token_id: usize,
        h_prev: &[f32],
        rope_pos: usize,
        logits_out: &mut [f32],
        next_h_out: &mut [f32],
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
    ) -> Result<usize, OutOfCoreError> {
        let cfg = &self.trunk_cfg;
        let d = cfg.n_embd;
        let hc = cfg.hc;
        let hc_dim = hc * d;
        if h_prev.len() < hc_dim || next_h_out.len() < hc_dim || logits_out.len() < cfg.vocab_size {
            return Err(OutOfCoreError::InvalidShape(
                "MTP draft_step buffer too small".into(),
            ));
        }

        // 1. Lookup & RMSNorm token embedding + grouped RMSNorm over previous trunk streams.
        let mut e_raw = vec![0.0f32; d];
        let mut row_scratch = Vec::new();
        lookup_row_from_bundle(
            &self.tok_embd_bundle,
            "token_embd.weight",
            cfg.vocab_size,
            d,
            input_token_id,
            &mut e_raw,
            &mut row_scratch,
        )?;
        let mut e_norm = vec![0.0f32; d];
        rmsnorm_into(&e_raw, &self.enorm, cfg.rms_norm_eps, &mut e_norm)
            .map_err(|e| OutOfCoreError::InvalidShape(format!("mtp.enorm: {e}")))?;

        let mut h_norm = vec![0.0f32; hc_dim];
        grouped_rmsnorm_into(
            &h_prev[..hc_dim],
            &self.hnorm,
            d,
            hc,
            cfg.rms_norm_eps,
            &mut h_norm,
        )
        .map_err(|e| OutOfCoreError::InvalidShape(format!("mtp.hnorm: {e}")))?;

        // 2. Per-stream `[e_norm | h_norm_c] * eh_proj -> res_hc [hc, n_embd]`.
        let mut concat_hc = vec![0.0f32; hc * 2 * d];
        for c in 0..hc {
            let dst = &mut concat_hc[c * 2 * d..(c + 1) * 2 * d];
            dst[..d].copy_from_slice(&e_norm);
            dst[d..2 * d].copy_from_slice(&h_norm[c * d..(c + 1) * d]);
        }
        let arena_opt = Some(&self.staging_arena);
        let mut res_hc = vec![0.0f32; hc_dim];
        self.eh_proj.forward_batch(
            &concat_hc,
            hc,
            &mut res_hc,
            arena_opt,
            &mut state.scratch,
            pool,
            core_weights,
        )?;

        // 3. Single NextN transformer block: HC-attn + Full/QSA Attn + HC-ffn + MoE.
        let mut cur = vec![0.0f32; d];
        let mut inject = vec![0.0f32; hc];
        let mut attn_out = vec![0.0f32; d];
        let mut ffn_out = vec![0.0f32; d];

        hc_mix_batch(
            &self.hc_attn,
            &res_hc,
            1,
            cfg.rms_norm_eps,
            &mut cur,
            Some(&mut inject),
            arena_opt,
            &mut state.scratch,
            pool,
            core_weights,
        )?;
        let start_kv_pos = state.seq_len;
        forward_full_qsa_attention_batch(
            cfg,
            &self.full_attn,
            &mut state.kv,
            Some(&mut state.qsa_state),
            &cur,
            1,
            start_kv_pos,
            &[[rope_pos; 4]],
            &mut attn_out,
            arena_opt,
            &mut state.scratch,
            pool,
            core_weights,
        )?;
        state.seq_len = start_kv_pos + 1;
        state.kv.set_seq_len(state.seq_len)?;
        hc_combine_batch_inplace(&mut res_hc, &attn_out, &inject, 1, hc, d)?;

        hc_mix_batch(
            &self.hc_ffn,
            &res_hc,
            1,
            cfg.rms_norm_eps,
            &mut cur,
            Some(&mut inject),
            arena_opt,
            &mut state.scratch,
            pool,
            core_weights,
        )?;
        {
            let mut pred = state.predictor.lock().unwrap();
            let _ = forward_moe_batch(
                &self.moe,
                &self.expert_cache,
                Some(&mut *pred),
                None,
                &cur,
                1,
                &mut ffn_out,
                arena_opt,
                &mut state.scratch,
                pool,
                core_weights,
            )?;
        }
        hc_combine_batch_inplace(&mut res_hc, &ffn_out, &inject, 1, hc, d)?;
        next_h_out[..hc_dim].copy_from_slice(&res_hc);

        // 4. `nextn.hc_head_*` mix + output projection into vocabulary logits.
        let mut head_cur = vec![0.0f32; d];
        hc_mix_batch(
            &self.hc_head,
            &res_hc,
            1,
            cfg.rms_norm_eps,
            &mut head_cur,
            None,
            arena_opt,
            &mut state.scratch,
            pool,
            core_weights,
        )?;
        let out_w = self
            .output_weight
            .as_ref()
            .unwrap_or(&trunk_model.output_weight);
        out_w.forward_batch(
            &head_cur,
            1,
            &mut logits_out[..cfg.vocab_size],
            arena_opt,
            &mut state.scratch,
            pool,
            core_weights,
        )?;
        Ok(argmax(&logits_out[..cfg.vocab_size]))
    }
}

/// Adaptive speculative execution controller adjusting draft width or pausing MTP dynamically
/// based on token acceptance rate, memory mode, and thermal throttling.
#[derive(Debug, Clone)]
pub struct MtpController {
    pub policy: MtpPolicy,
    pub enabled: bool,
    pub disable_reason: Option<String>,
    pub max_draft_tokens: usize,
    pub current_draft_k: usize,
    pub acceptance_ema: f32,
    pub total_drafted: u64,
    pub total_accepted: u64,
    pub verification_rounds: u64,
}

impl MtpController {
    pub fn new(
        policy: MtpPolicy,
        decision: MtpActivationDecision,
        max_draft_tokens: usize,
    ) -> Self {
        let cap = max_draft_tokens.clamp(1, 8);
        Self {
            policy,
            enabled: decision.enabled,
            disable_reason: if decision.enabled {
                None
            } else {
                Some(decision.reason)
            },
            max_draft_tokens: cap,
            current_draft_k: if decision.enabled { cap.min(3) } else { 0 },
            acceptance_ema: 1.0,
            total_drafted: 0,
            total_accepted: 0,
            verification_rounds: 0,
        }
    }

    pub fn active_draft_k(&self) -> usize {
        if self.enabled {
            self.current_draft_k
        } else {
            0
        }
    }

    pub fn record_round(&mut self, drafted: usize, accepted: usize, thermal: ThermalRegime) {
        if drafted == 0 {
            return;
        }
        self.total_drafted += drafted as u64;
        self.total_accepted += accepted as u64;
        self.verification_rounds += 1;

        let rate = (accepted as f32) / (drafted as f32);
        self.acceptance_ema = if self.verification_rounds == 1 {
            rate
        } else {
            0.25 * rate + 0.75 * self.acceptance_ema
        };

        if matches!(
            thermal,
            ThermalRegime::BigCoreEvicted | ThermalRegime::Critical
        ) && self.policy == MtpPolicy::Auto
        {
            self.enabled = false;
            self.current_draft_k = 0;
            self.disable_reason = Some(format!(
                "MTP paused dynamically under {} thermal regime",
                thermal.as_str()
            ));
            return;
        }

        if self.policy == MtpPolicy::Auto
            && self.verification_rounds >= 8
            && self.acceptance_ema < 0.15
        {
            self.enabled = false;
            self.current_draft_k = 0;
            self.disable_reason = Some(format!(
                "MTP disabled dynamically after low acceptance EMA ({:.2})",
                self.acceptance_ema
            ));
            return;
        }

        if accepted == drafted && self.acceptance_ema > 0.75 {
            self.current_draft_k = (self.current_draft_k + 1).min(self.max_draft_tokens);
        } else if self.acceptance_ema < 0.30 {
            let min_k = usize::from(self.policy == MtpPolicy::ForceEnable);
            self.current_draft_k = self.current_draft_k.saturating_sub(1).max(min_k);
        }
    }

    pub fn cumulative_acceptance_rate(&self) -> f32 {
        if self.total_drafted == 0 {
            0.0
        } else {
            (self.total_accepted as f32) / (self.total_drafted as f32)
        }
    }
}

/// Output of end-to-end speculative greedy decoding (always numerically identical to baseline greedy).
#[derive(Debug, Clone)]
pub struct SpeculativeGenerationResult {
    pub generated_tokens: Vec<usize>,
    pub cancelled: bool,
    pub controller: MtpController,
}

/// Run prompt prefill + greedy decoding with optional MTP speculative verification & rollback.
///
/// Guarantees bit-identical token sequences to non-speculative greedy decoding whenever
/// `drafts` match or mismatch (`HybridMoeState::snapshot` / `restore` + exact accepted replay).
#[allow(clippy::too_many_arguments)]
pub fn generate_speculative_greedy(
    trunk_model: &HybridMoeModel,
    trunk_state: &mut HybridMoeState,
    prompt_tokens: &[usize],
    max_new_tokens: usize,
    eos_token_id: Option<usize>,
    mtp: Option<(&MtpDraftModel, &mut MtpState)>,
    controller: &mut MtpController,
    thermal: ThermalRegime,
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
    cancelled: impl FnMut() -> bool,
) -> Result<SpeculativeGenerationResult, OutOfCoreError> {
    let initial_rope_pos = trunk_state.seq_len;
    generate_speculative_greedy_at_pos(
        trunk_model,
        trunk_state,
        prompt_tokens,
        initial_rope_pos,
        max_new_tokens,
        eos_token_id,
        mtp,
        controller,
        thermal,
        pool,
        core_weights,
        cancelled,
    )
}

/// Variant of [`generate_speculative_greedy`] that starts 4D IMRoPE coordinates at an explicit
/// `initial_rope_pos` cursor (needed after multimodal image turns where `next_mrope_pos != seq_len`),
/// and clamps verification batch lengths to both trunk and draft KV cache capacities.
#[allow(clippy::too_many_arguments)]
pub fn generate_speculative_greedy_at_pos(
    trunk_model: &HybridMoeModel,
    trunk_state: &mut HybridMoeState,
    prompt_tokens: &[usize],
    initial_rope_pos: usize,
    max_new_tokens: usize,
    eos_token_id: Option<usize>,
    mtp: Option<(&MtpDraftModel, &mut MtpState)>,
    controller: &mut MtpController,
    thermal: ThermalRegime,
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
    cancelled: impl FnMut() -> bool,
) -> Result<SpeculativeGenerationResult, OutOfCoreError> {
    generate_speculative_greedy_until(
        trunk_model,
        trunk_state,
        prompt_tokens,
        initial_rope_pos,
        max_new_tokens,
        |token| eos_token_id == Some(token),
        mtp,
        controller,
        thermal,
        pool,
        core_weights,
        |_| {},
        cancelled,
    )
}

// Bundle tokenizers can supply multiple stop tokens. Recognize them before
// committing draft rows so the trunk and conversation cache share a boundary.
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_speculative_greedy_until(
    trunk_model: &HybridMoeModel,
    trunk_state: &mut HybridMoeState,
    prompt_tokens: &[usize],
    initial_rope_pos: usize,
    max_new_tokens: usize,
    is_stop: impl Fn(usize) -> bool,
    mut mtp: Option<(&MtpDraftModel, &mut MtpState)>,
    controller: &mut MtpController,
    thermal: ThermalRegime,
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
    mut on_verified: impl FnMut(usize),
    mut cancelled: impl FnMut() -> bool,
) -> Result<SpeculativeGenerationResult, OutOfCoreError> {
    if max_new_tokens == 0 {
        return Ok(SpeculativeGenerationResult {
            generated_tokens: Vec::new(),
            cancelled: false,
            controller: controller.clone(),
        });
    }
    let v = trunk_model.config.vocab_size;
    let hc_dim = trunk_model.config.hc * trunk_model.config.n_embd;

    let mut rope_cursor = initial_rope_pos;
    let prompt_pos: Vec<[usize; 4]> = (rope_cursor..rope_cursor + prompt_tokens.len())
        .map(|p| [p; 4])
        .collect();
    let mut prompt_logits = vec![0.0f32; v];
    let mut current_h = vec![0.0f32; hc_dim];
    if !trunk_model.forward_tokens_with_hc_tail(
        prompt_tokens,
        None,
        Some(&prompt_pos),
        trunk_state,
        &mut prompt_logits,
        Some(&mut current_h),
        pool,
        core_weights,
        &mut cancelled,
    )? {
        return Ok(SpeculativeGenerationResult {
            generated_tokens: Vec::new(),
            cancelled: true,
            controller: controller.clone(),
        });
    }
    rope_cursor += prompt_tokens.len();

    // At most one uncommitted output can follow a full trunk.
    let room = trunk_state
        .kv
        .max_seq_len()
        .saturating_sub(trunk_state.seq_len);
    let mut generated = Vec::with_capacity(max_new_tokens.min(room.saturating_add(1)));
    let mut pending_tok = argmax(&prompt_logits);
    if is_stop(pending_tok) {
        generated.push(pending_tok);
        return Ok(SpeculativeGenerationResult {
            generated_tokens: generated,
            cancelled: false,
            controller: controller.clone(),
        });
    }

    let mut mtp_logits = vec![0.0f32; v];
    let mut mtp_h = vec![0.0f32; hc_dim];
    let mut mtp_h_next = vec![0.0f32; hc_dim];

    while generated.len() < max_new_tokens {
        if cancelled() {
            return Ok(SpeculativeGenerationResult {
                generated_tokens: generated,
                cancelled: true,
                controller: controller.clone(),
            });
        }
        let trunk_room = trunk_state
            .kv
            .max_seq_len()
            .saturating_sub(trunk_state.seq_len);
        if trunk_room == 0 {
            generated.push(pending_tok);
            on_verified(pending_tok);
            break;
        }
        let remaining = max_new_tokens - generated.len();
        let max_draft_trunk = trunk_room.saturating_sub(1);
        let max_draft_mtp = match &mtp {
            Some((_, st)) => st.kv.max_seq_len().saturating_sub(st.seq_len),
            None => 0,
        };
        let draft_k = if mtp.is_some() {
            controller
                .active_draft_k()
                .min(remaining.saturating_sub(1))
                .min(max_draft_trunk)
                .min(max_draft_mtp)
        } else {
            0
        };

        let mut verify_tokens = Vec::with_capacity(1 + draft_k);
        verify_tokens.push(pending_tok);

        let mtp_pre_snap =
            if let (Some((mtp_model, ref mut mtp_st)), true) = (&mut mtp, draft_k > 0) {
                let snap = mtp_st.snapshot();
                let mut cur_tok = pending_tok;
                mtp_h.copy_from_slice(&current_h);
                for d_step in 0..draft_k {
                    let d_tok = mtp_model.draft_step(
                        trunk_model,
                        mtp_st,
                        cur_tok,
                        &mtp_h,
                        rope_cursor + d_step,
                        &mut mtp_logits,
                        &mut mtp_h_next,
                        pool,
                        core_weights,
                    )?;
                    verify_tokens.push(d_tok);
                    cur_tok = d_tok;
                    mtp_h.copy_from_slice(&mtp_h_next);
                }
                Some(snap)
            } else {
                None
            };

        let n_verify = verify_tokens.len();
        let verify_pos: Vec<[usize; 4]> = (rope_cursor..rope_cursor + n_verify)
            .map(|p| [p; 4])
            .collect();
        let target_snap = if draft_k > 0 {
            Some(trunk_state.snapshot())
        } else {
            None
        };
        let mut batch_logits = vec![0.0f32; n_verify * v];
        let mut batch_hc = vec![0.0f32; n_verify * hc_dim];
        if !trunk_model.forward_tokens_batch_outputs(
            &verify_tokens,
            None,
            Some(&verify_pos),
            trunk_state,
            &mut batch_logits,
            Some(&mut batch_hc),
            pool,
            core_weights,
            &mut cancelled,
        )? {
            if let Some(snap) = target_snap {
                let _ = trunk_state.restore(&snap);
            }
            if let (Some((_, ref mut mtp_st)), Some(msnap)) = (&mut mtp, mtp_pre_snap) {
                let _ = mtp_st.restore(&msnap);
            }
            return Ok(SpeculativeGenerationResult {
                generated_tokens: generated,
                cancelled: true,
                controller: controller.clone(),
            });
        }

        // Accept longest contiguous draft prefix matching greedy target predictions.
        let mut accepted_drafts = 0usize;
        let mut next_tok_after_accepted = argmax(&batch_logits[..v]);
        // Never accept a stop row. Rejection replay then commits only
        // the visible prefix, and the pending-stop branch terminates below.
        while accepted_drafts < draft_k && !is_stop(next_tok_after_accepted) {
            if verify_tokens[accepted_drafts + 1] == next_tok_after_accepted {
                accepted_drafts += 1;
                next_tok_after_accepted =
                    argmax(&batch_logits[accepted_drafts * v..(accepted_drafts + 1) * v]);
            } else {
                break;
            }
        }

        if let (Some(snap), true) = (target_snap, accepted_drafts < draft_k) {
            trunk_state.restore(&snap)?;
            let commit_slice = &verify_tokens[..=accepted_drafts];
            let mut commit_logits = vec![0.0f32; commit_slice.len() * v];
            let mut commit_hc = vec![0.0f32; commit_slice.len() * hc_dim];
            let _ = trunk_model.forward_tokens_batch_outputs(
                commit_slice,
                None,
                Some(&verify_pos[..commit_slice.len()]),
                trunk_state,
                &mut commit_logits,
                Some(&mut commit_hc),
                pool,
                core_weights,
                || false,
            )?;
            if let (Some((_, ref mut mtp_st)), Some(msnap)) = (&mut mtp, mtp_pre_snap) {
                mtp_st.restore(&msnap)?;
            }
        }
        rope_cursor += accepted_drafts + 1;

        if draft_k > 0 {
            controller.record_round(draft_k, accepted_drafts, thermal);
        }

        // Emit verified prefix `[pending_tok, d_1..d_{accepted_drafts}]` + stop cleanly on EOS/limit.
        let mut hit_eos = false;
        for &tok in &verify_tokens[..=accepted_drafts] {
            generated.push(tok);
            // Stops and rejected drafts never enter the accepted prefix.
            on_verified(tok);
            if cancelled() {
                return Ok(SpeculativeGenerationResult {
                    generated_tokens: generated,
                    cancelled: true,
                    controller: controller.clone(),
                });
            }
            if generated.len() >= max_new_tokens {
                hit_eos = true;
                break;
            }
        }
        if hit_eos {
            break;
        }

        pending_tok = next_tok_after_accepted;
        current_h
            .copy_from_slice(&batch_hc[accepted_drafts * hc_dim..(accepted_drafts + 1) * hc_dim]);
        if is_stop(pending_tok) {
            generated.push(pending_tok);
            break;
        }
    }

    Ok(SpeculativeGenerationResult {
        generated_tokens: generated,
        cancelled: false,
        controller: controller.clone(),
    })
}

fn discover_mtp_layer_index(bundle: &ModelBundle) -> Option<usize> {
    bundle
        .tensor_names()
        .filter_map(|name| {
            let rest = name.strip_prefix("blk.")?;
            let idx = rest.strip_suffix(".nextn.eh_proj.weight")?;
            idx.parse::<usize>().ok()
        })
        .min()
}

fn argmax(logits: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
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
    use crate::bundle::{BundleComponent, BundleComponentRole, BundleInputSpec};
    use crate::gguf::GGUF_MAGIC;
    use crate::quant::QuantType;
    use std::path::Path;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    struct RawTensor {
        name: String,
        dims: Vec<u64>,
        qtype: u32,
        bytes: Vec<u8>,
    }

    fn write_test_gguf(
        path: &Path,
        kv: &[(&str, u32, Vec<u8>)],
        tensors: &[RawTensor],
    ) -> std::io::Result<()> {
        let align = 32usize;
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kv.len() as u64).to_le_bytes());
        for (k, vtype, vbytes) in kv {
            push_str(&mut out, k);
            out.extend_from_slice(&vtype.to_le_bytes());
            out.extend_from_slice(vbytes);
        }
        let mut rel_off = 0u64;
        for t in tensors {
            push_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.qtype.to_le_bytes());
            out.extend_from_slice(&rel_off.to_le_bytes());
            let padded = t.bytes.len().div_ceil(align) * align;
            rel_off += padded as u64;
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

    fn mk_vec(len: usize, scale: f32, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i.wrapping_mul(31) + seed.wrapping_mul(19)) % 89) as f32 - 44.0;
                x * (scale / 44.0)
            })
            .collect()
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let bits = (v.to_bits() >> 16) as u16;
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    fn encode_i32_arr(vals: &[i32]) -> Vec<u8> {
        let mut v = Vec::with_capacity(12 + vals.len() * 4);
        v.extend_from_slice(&5u32.to_le_bytes());
        v.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &x in vals {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v
    }

    fn encode_bool_arr(vals: &[bool]) -> Vec<u8> {
        let mut v = Vec::with_capacity(12 + vals.len());
        v.extend_from_slice(&7u32.to_le_bytes());
        v.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &x in vals {
            v.push(u8::from(x));
        }
        v
    }

    #[allow(clippy::too_many_arguments)]
    fn push_full_moe_layer_tensors(
        tensors: &mut Vec<RawTensor>,
        il: usize,
        n_embd: usize,
        hc: usize,
        low_rank: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        exp_ffn: usize,
        n_experts: usize,
        with_bf16_indexer: bool,
        seed: usize,
    ) {
        let hc_dim = hc * n_embd;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        tensors.extend([
            RawTensor {
                name: format!("blk.{il}.hc_attn_norm.weight"),
                dims: vec![hc_dim as u64],
                qtype: 0,
                bytes: f32_bytes(&vec![1.0f32; hc_dim]),
            },
            RawTensor {
                name: format!("blk.{il}.hc_attn_down_inject.weight"),
                dims: vec![hc_dim as u64, (low_rank + hc) as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(hc_dim * (low_rank + hc), 0.2, seed)),
            },
            RawTensor {
                name: format!("blk.{il}.hc_attn_up.weight"),
                dims: vec![low_rank as u64, hc_dim as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(low_rank * hc_dim, 0.2, seed + 1)),
            },
            RawTensor {
                name: format!("blk.{il}.attn_q.weight"),
                dims: vec![n_embd as u64, (q_dim * 2) as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(q_dim * 2 * n_embd, 0.25, seed + 2)),
            },
            RawTensor {
                name: format!("blk.{il}.attn_k.weight"),
                dims: vec![n_embd as u64, kv_dim as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(kv_dim * n_embd, 0.25, seed + 3)),
            },
            RawTensor {
                name: format!("blk.{il}.attn_v.weight"),
                dims: vec![n_embd as u64, kv_dim as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(kv_dim * n_embd, 0.25, seed + 4)),
            },
            RawTensor {
                name: format!("blk.{il}.attn_output.weight"),
                dims: vec![q_dim as u64, n_embd as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(n_embd * q_dim, 0.25, seed + 5)),
            },
            RawTensor {
                name: format!("blk.{il}.attn_q_norm.weight"),
                dims: vec![head_dim as u64],
                qtype: 0,
                bytes: f32_bytes(&vec![1.0f32; head_dim]),
            },
            RawTensor {
                name: format!("blk.{il}.attn_k_norm.weight"),
                dims: vec![head_dim as u64],
                qtype: 0,
                bytes: f32_bytes(&vec![1.0f32; head_dim]),
            },
            RawTensor {
                name: format!("blk.{il}.hc_ffn_norm.weight"),
                dims: vec![hc_dim as u64],
                qtype: 0,
                bytes: f32_bytes(&vec![1.0f32; hc_dim]),
            },
            RawTensor {
                name: format!("blk.{il}.hc_ffn_down_inject.weight"),
                dims: vec![hc_dim as u64, (low_rank + hc) as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(hc_dim * (low_rank + hc), 0.2, seed + 6)),
            },
            RawTensor {
                name: format!("blk.{il}.hc_ffn_up.weight"),
                dims: vec![low_rank as u64, hc_dim as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(low_rank * hc_dim, 0.2, seed + 7)),
            },
            RawTensor {
                name: format!("blk.{il}.ffn_gate_inp.weight"),
                dims: vec![n_embd as u64, n_experts as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(n_experts * n_embd, 0.2, seed + 8)),
            },
            RawTensor {
                name: format!("blk.{il}.ffn_gate_exps.weight"),
                dims: vec![n_embd as u64, exp_ffn as u64, n_experts as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(n_experts * exp_ffn * n_embd, 0.2, seed + 9)),
            },
            RawTensor {
                name: format!("blk.{il}.ffn_up_exps.weight"),
                dims: vec![n_embd as u64, exp_ffn as u64, n_experts as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(n_experts * exp_ffn * n_embd, 0.2, seed + 10)),
            },
            RawTensor {
                name: format!("blk.{il}.ffn_down_exps.weight"),
                dims: vec![exp_ffn as u64, n_embd as u64, n_experts as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(n_experts * n_embd * exp_ffn, 0.2, seed + 11)),
            },
        ]);

        if with_bf16_indexer {
            let idx_d = 8usize;
            let idx_h = 2usize;
            tensors.extend([
                RawTensor {
                    name: format!("blk.{il}.indexer.k_proj.weight"),
                    dims: vec![n_embd as u64, idx_d as u64],
                    qtype: 30, // BF16
                    bytes: bf16_bytes(&mk_vec(idx_d * n_embd, 0.2, seed + 12)),
                },
                RawTensor {
                    name: format!("blk.{il}.indexer.k_norm.weight"),
                    dims: vec![idx_d as u64],
                    qtype: 0,
                    bytes: f32_bytes(&vec![1.0f32; idx_d]),
                },
                RawTensor {
                    name: format!("blk.{il}.indexer.q_proj.weight"),
                    dims: vec![n_embd as u64, (idx_h * idx_d) as u64],
                    qtype: 30, // BF16
                    bytes: bf16_bytes(&mk_vec(idx_h * idx_d * n_embd, 0.2, seed + 13)),
                },
                RawTensor {
                    name: format!("blk.{il}.indexer.q_norm.weight"),
                    dims: vec![idx_d as u64],
                    qtype: 0,
                    bytes: f32_bytes(&vec![1.0f32; idx_d]),
                },
            ]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_nextn_tensors(
        tensors: &mut Vec<RawTensor>,
        il: usize,
        n_embd: usize,
        hc: usize,
        low_rank: usize,
        vocab: usize,
        forced_output_bias: Option<usize>,
        seed: usize,
    ) {
        let hc_dim = hc * n_embd;
        let mut out_mat = mk_vec(vocab * n_embd, 0.25, seed + 20);
        if let Some(tok) = forced_output_bias {
            // Boost one row so MTP drafts deliberately conflict or agree for rollback coverage.
            for j in 0..n_embd {
                out_mat[tok * n_embd + j] += 2.5;
            }
        }
        tensors.extend([
            RawTensor {
                name: format!("blk.{il}.nextn.enorm.weight"),
                dims: vec![n_embd as u64],
                qtype: 0,
                bytes: f32_bytes(&vec![1.0f32; n_embd]),
            },
            RawTensor {
                name: format!("blk.{il}.nextn.hnorm.weight"),
                dims: vec![hc_dim as u64],
                qtype: 0,
                bytes: f32_bytes(&vec![1.0f32; hc_dim]),
            },
            RawTensor {
                name: format!("blk.{il}.nextn.eh_proj.weight"),
                dims: vec![(2 * n_embd) as u64, n_embd as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(n_embd * 2 * n_embd, 0.2, seed + 21)),
            },
            RawTensor {
                name: format!("blk.{il}.nextn.hc_head_norm.weight"),
                dims: vec![hc_dim as u64],
                qtype: 0,
                bytes: f32_bytes(&vec![1.0f32; hc_dim]),
            },
            RawTensor {
                name: format!("blk.{il}.nextn.hc_head_down.weight"),
                dims: vec![hc_dim as u64, low_rank as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(hc_dim * low_rank, 0.2, seed + 22)),
            },
            RawTensor {
                name: format!("blk.{il}.nextn.hc_head_up.weight"),
                dims: vec![low_rank as u64, hc_dim as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(low_rank * hc_dim, 0.2, seed + 23)),
            },
        ]);
        if forced_output_bias.is_some() {
            tensors.push(RawTensor {
                name: "output.weight".into(),
                dims: vec![n_embd as u64, vocab as u64],
                qtype: 0,
                bytes: f32_bytes(&out_mat),
            });
        }
    }

    fn build_trunk_and_mtp_files(
        dir: &Path,
        embedded_mtp: bool,
        with_external_mtp: bool,
    ) -> (std::path::PathBuf, Option<std::path::PathBuf>) {
        let n_embd = 16usize;
        let hc = 2usize;
        let hc_dim = hc * n_embd;
        let low_rank = 8usize;
        let n_heads = 2usize;
        let n_kv_heads = 1usize;
        let head_dim = 8usize;
        let exp_ffn = 16usize;
        let n_experts = 2usize;
        let vocab = 32usize;
        let n_trunk = 1usize;

        let mut trunk_tensors = vec![
            RawTensor {
                name: "token_embd.weight".into(),
                dims: vec![n_embd as u64, vocab as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(vocab * n_embd, 0.3, 1)),
            },
            RawTensor {
                name: "output_hc_norm.weight".into(),
                dims: vec![hc_dim as u64],
                qtype: 0,
                bytes: f32_bytes(&vec![1.0f32; hc_dim]),
            },
            RawTensor {
                name: "output_hc_down.weight".into(),
                dims: vec![hc_dim as u64, low_rank as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(hc_dim * low_rank, 0.2, 2)),
            },
            RawTensor {
                name: "output_hc_up.weight".into(),
                dims: vec![low_rank as u64, hc_dim as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(low_rank * hc_dim, 0.2, 3)),
            },
            RawTensor {
                name: "output.weight".into(),
                dims: vec![n_embd as u64, vocab as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(vocab * n_embd, 0.3, 4)),
            },
        ];
        push_full_moe_layer_tensors(
            &mut trunk_tensors,
            0,
            n_embd,
            hc,
            low_rank,
            n_heads,
            n_kv_heads,
            head_dim,
            exp_ffn,
            n_experts,
            true,
            10,
        );
        if embedded_mtp {
            push_full_moe_layer_tensors(
                &mut trunk_tensors,
                1,
                n_embd,
                hc,
                low_rank,
                n_heads,
                n_kv_heads,
                head_dim,
                exp_ffn,
                n_experts,
                true,
                40,
            );
            push_nextn_tensors(&mut trunk_tensors, 1, n_embd, hc, low_rank, vocab, None, 60);
        }

        let kv_str = |s: &str| {
            let mut v = Vec::new();
            push_str(&mut v, s);
            v
        };
        let mut trunk_kv = vec![
            ("general.architecture", 8, kv_str("qwen4exp")),
            (
                "qwen4exp.block_count",
                4,
                (n_trunk as u32).to_le_bytes().to_vec(),
            ),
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
                "qwen4exp.attention.indexer.head_count",
                4,
                2u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.indexer.key_length",
                4,
                8u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.indexer.top_k",
                4,
                4u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.indexer.block_size",
                4,
                2u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.compress_ratios",
                9,
                encode_i32_arr(&[2]),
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
        ];
        if embedded_mtp {
            trunk_kv.push((
                "qwen4exp.nextn_predict_layers",
                4,
                1u32.to_le_bytes().to_vec(),
            ));
        }

        let trunk_path = dir.join("model.gguf");
        write_test_gguf(&trunk_path, &trunk_kv, &trunk_tensors).unwrap();

        let ext_path = if with_external_mtp {
            let mut ext_tensors = vec![RawTensor {
                name: "token_embd.weight".into(),
                dims: vec![n_embd as u64, vocab as u64],
                qtype: 0,
                bytes: f32_bytes(&mk_vec(vocab * n_embd, 0.3, 1)),
            }];
            push_full_moe_layer_tensors(
                &mut ext_tensors,
                1,
                n_embd,
                hc,
                low_rank,
                n_heads,
                n_kv_heads,
                head_dim,
                exp_ffn,
                n_experts,
                true,
                80,
            );
            // deliberately push biased output.weight on external MTP so drafts hit rejections & rollbacks!
            push_nextn_tensors(
                &mut ext_tensors,
                1,
                n_embd,
                hc,
                low_rank,
                vocab,
                Some(15),
                90,
            );
            let ext_kv = vec![
                ("general.architecture", 8, kv_str("qwen4exp")),
                ("general.type", 8, kv_str("model")),
                ("qwen4exp.block_count", 4, 1u32.to_le_bytes().to_vec()),
                (
                    "qwen4exp.nextn_predict_layers",
                    4,
                    1u32.to_le_bytes().to_vec(),
                ),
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
                    "qwen4exp.attention.indexer.head_count",
                    4,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.attention.indexer.key_length",
                    4,
                    8u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.attention.indexer.top_k",
                    4,
                    4u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.attention.indexer.block_size",
                    4,
                    2u32.to_le_bytes().to_vec(),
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
            ];
            let p = dir.join("mtp-qwen4-test.gguf");
            write_test_gguf(&p, &ext_kv, &ext_tensors).unwrap();
            Some(p)
        } else {
            None
        };
        (trunk_path, ext_path)
    }

    #[test]
    fn mtp_embedded_and_external_match_baseline_greedy_even_under_rejections() {
        let dir = std::env::temp_dir().join("pnpu_mtp_speculative_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Case 1: External MTP (`blk.1.*`) paired with non-embedded trunk (`blk.0.*`).
        let d1 = dir.join("external");
        std::fs::create_dir_all(&d1).unwrap();
        let (trunk_p1, mtp_p1) = build_trunk_and_mtp_files(&d1, false, true);
        let b1 = Arc::new(
            ModelBundle::discover_and_validate(&BundleInputSpec {
                model_inputs: vec![trunk_p1.to_string_lossy().into_owned()],
                mtp_input: mtp_p1.map(|p| p.to_string_lossy().into_owned()),
                discover_siblings: false,
                ..Default::default()
            })
            .unwrap(),
        );
        assert!(!b1.has_embedded_mtp);
        assert!(b1.mtp().is_some());

        // SM6375 6 GiB class must auto-disable MTP; high-RAM resident mode enables it; FullOutOfCore disables.
        let dec_sm = evaluate_mtp_policy(
            &b1,
            OutOfCoreMemoryMode::HybridResidentTrunk,
            5437,
            MtpPolicy::Auto,
        );
        assert!(
            !dec_sm.enabled,
            "SM6375 auto should stay off: {}",
            dec_sm.reason
        );
        let dec_ooc = evaluate_mtp_policy(
            &b1,
            OutOfCoreMemoryMode::FullOutOfCore,
            16384,
            MtpPolicy::Auto,
        );
        assert!(!dec_ooc.enabled);
        let dec_srv = evaluate_mtp_policy(
            &b1,
            OutOfCoreMemoryMode::HybridResidentTrunk,
            16384,
            MtpPolicy::Auto,
        );
        assert!(dec_srv.enabled);

        let trunk1 = HybridMoeModel::load_from_bundle(
            Arc::clone(&b1),
            ExpertCacheConfig::default(),
            None,
            OutOfCoreMemoryMode::HybridResidentTrunk,
        )
        .unwrap();
        let mtp1 =
            MtpDraftModel::open_from_trunk(&trunk1, ExpertCacheConfig::default(), false).unwrap();
        assert!(!mtp1.is_embedded);
        assert!(!mtp1.skipped_redundant_external);

        let prompt = [2usize, 9, 14, 5, 21];
        let mut st_base = trunk1.new_state(64, KvCacheDtype::F16).unwrap();
        let mut ctl_off = MtpController::new(
            MtpPolicy::ForceDisable,
            evaluate_mtp_policy(
                &b1,
                OutOfCoreMemoryMode::HybridResidentTrunk,
                5437,
                MtpPolicy::ForceDisable,
            ),
            3,
        );
        let base_res = generate_speculative_greedy(
            &trunk1,
            &mut st_base,
            &prompt,
            8,
            None,
            None,
            &mut ctl_off,
            ThermalRegime::Normal,
            None,
            None,
            || false,
        )
        .unwrap();
        assert_eq!(base_res.generated_tokens.len(), 8);

        let mut st_spec = trunk1.new_state(64, KvCacheDtype::F16).unwrap();
        let mut mtp_st1 = mtp1.new_state(64, KvCacheDtype::F16).unwrap();
        let mut ctl_on = MtpController::new(
            MtpPolicy::ForceEnable,
            evaluate_mtp_policy(
                &b1,
                OutOfCoreMemoryMode::HybridResidentTrunk,
                5437,
                MtpPolicy::ForceEnable,
            ),
            3,
        );
        let mut streamed = Vec::new();
        let spec_res = generate_speculative_greedy_until(
            &trunk1,
            &mut st_spec,
            &prompt,
            0,
            8,
            |_| false,
            Some((&mtp1, &mut mtp_st1)),
            &mut ctl_on,
            ThermalRegime::Normal,
            None,
            None,
            |id| streamed.push(id),
            || false,
        )
        .unwrap();
        assert_eq!(streamed, spec_res.generated_tokens);
        let mut interrupted = trunk1.new_state(64, KvCacheDtype::F16).unwrap();
        let mut draft = mtp1.new_state(64, KvCacheDtype::F16).unwrap();
        let stop = std::cell::Cell::new(false);
        let partial = generate_speculative_greedy_until(
            &trunk1,
            &mut interrupted,
            &prompt,
            0,
            8,
            |_| false,
            Some((&mtp1, &mut draft)),
            &mut ctl_on,
            ThermalRegime::Normal,
            None,
            None,
            |_| stop.set(true),
            || stop.get(),
        )
        .unwrap();
        assert!(partial.cancelled);
        assert_eq!(partial.generated_tokens, &streamed[..1]);
        assert_eq!(
            spec_res.generated_tokens, base_res.generated_tokens,
            "speculative external MTP diverged from baseline greedy!"
        );
        assert!(spec_res.controller.total_drafted > 0);

        // Case 2: Embedded MTP must suppress redundant external MTP AND preserve greedy parity.
        let d2 = dir.join("embedded");
        std::fs::create_dir_all(&d2).unwrap();
        let (trunk_p2, mtp_p2) = build_trunk_and_mtp_files(&d2, true, true);
        let b2 = Arc::new(
            ModelBundle::discover_and_validate(&BundleInputSpec {
                model_inputs: vec![trunk_p2.to_string_lossy().into_owned()],
                mtp_input: mtp_p2.map(|p| p.to_string_lossy().into_owned()),
                discover_siblings: false,
                ..Default::default()
            })
            .unwrap(),
        );
        assert!(b2.has_embedded_mtp);
        assert!(b2.redundant_external_mtp);
        let trunk2 = HybridMoeModel::load_from_bundle(
            Arc::clone(&b2),
            ExpertCacheConfig::default(),
            None,
            OutOfCoreMemoryMode::HybridResidentTrunk,
        )
        .unwrap();
        let mtp2 =
            MtpDraftModel::open_from_trunk(&trunk2, ExpertCacheConfig::default(), true).unwrap();
        assert!(mtp2.is_embedded);
        assert!(mtp2.skipped_redundant_external);

        let mut st_base2 = trunk2.new_state(64, KvCacheDtype::F16).unwrap();
        let mut ctl2_off = MtpController::new(
            MtpPolicy::ForceDisable,
            evaluate_mtp_policy(
                &b2,
                OutOfCoreMemoryMode::HybridResidentTrunk,
                16384,
                MtpPolicy::ForceDisable,
            ),
            3,
        );
        let base2 = generate_speculative_greedy(
            &trunk2,
            &mut st_base2,
            &prompt,
            6,
            None,
            None,
            &mut ctl2_off,
            ThermalRegime::Normal,
            None,
            None,
            || false,
        )
        .unwrap();

        let mut st_spec2 = trunk2.new_state(64, KvCacheDtype::F16).unwrap();
        let mut mtp_st2 = mtp2.new_state(64, KvCacheDtype::F16).unwrap();
        let mut ctl2_on = MtpController::new(
            MtpPolicy::Auto,
            evaluate_mtp_policy(
                &b2,
                OutOfCoreMemoryMode::HybridResidentTrunk,
                16384,
                MtpPolicy::Auto,
            ),
            3,
        );
        let spec2 = generate_speculative_greedy(
            &trunk2,
            &mut st_spec2,
            &prompt,
            6,
            None,
            Some((&mtp2, &mut mtp_st2)),
            &mut ctl2_on,
            ThermalRegime::Normal,
            None,
            None,
            || false,
        )
        .unwrap();
        assert_eq!(spec2.generated_tokens, base2.generated_tokens);

        // Verify thermal eviction pauses Auto controller.
        ctl2_on.record_round(2, 0, ThermalRegime::BigCoreEvicted);
        assert!(!ctl2_on.enabled);
        assert_eq!(ctl2_on.active_draft_k(), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn real_qwen4_mtp_header_discovers_blk40_and_bf16_indexer() {
        let Some(path) = std::env::var_os("POCKETNPU_TEST_MTP") else {
            return;
        };
        let p = Path::new(&path);
        let provider: Arc<dyn crate::storage_provider::StorageProvider> =
            Arc::new(crate::storage_provider::LocalFileStorageProvider::open(p).unwrap());
        let meta = crate::gguf::read_gguf_meta(p.to_str().unwrap()).unwrap();
        let comp = BundleComponent {
            role: BundleComponentRole::ExternalMtpHead,
            source_id: p.to_string_lossy().into_owned(),
            provider,
            meta,
            is_lazy_optional: true,
            discovery_note: "real_mtp_test".into(),
        };
        let mtp_view = ModelBundle::from_single_component(comp).unwrap();
        assert_eq!(discover_mtp_layer_index(&mtp_view), Some(40));
        assert_eq!(
            mtp_view
                .tensor("blk.40.indexer.k_proj.weight")
                .unwrap()
                .quant_type,
            QuantType::BF16
        );
        let geom = crate::expert_store::discover_bundle_expert_geometry(&mtp_view).unwrap();
        assert_eq!(geom.len(), 1);
        assert_eq!(geom[0].layer, 40);
        assert_eq!(geom[0].n_experts, 256);
    }

    #[test]
    fn speculative_greedy_respects_kv_capacity_and_explicit_rope_offset() {
        let dir = std::env::temp_dir().join("pnpu_mtp_cap_offset_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (trunk_p, mtp_p) = build_trunk_and_mtp_files(&dir, false, true);
        let bundle = Arc::new(
            ModelBundle::discover_and_validate(&BundleInputSpec {
                model_inputs: vec![trunk_p.to_string_lossy().into_owned()],
                mtp_input: mtp_p.map(|p| p.to_string_lossy().into_owned()),
                discover_siblings: false,
                ..Default::default()
            })
            .unwrap(),
        );
        let trunk = HybridMoeModel::load_from_bundle(
            Arc::clone(&bundle),
            ExpertCacheConfig::default(),
            None,
            OutOfCoreMemoryMode::HybridResidentTrunk,
        )
        .unwrap();
        let mtp =
            MtpDraftModel::open_from_trunk(&trunk, ExpertCacheConfig::default(), false).unwrap();

        // Trunk KV capacity = 8, prompt = 5 tokens => room left is only 3 tokens.
        // Without KV-room clamping, active_draft_k=3 would build a 4-token verify batch and overflow.
        let prompt = [2usize, 5, 9, 14, 21];
        let mut st_off = trunk.new_state(8, KvCacheDtype::F16).unwrap();
        let mut ctl_off = MtpController::new(
            MtpPolicy::ForceDisable,
            evaluate_mtp_policy(
                &bundle,
                OutOfCoreMemoryMode::HybridResidentTrunk,
                16384,
                MtpPolicy::ForceDisable,
            ),
            3,
        );
        let base = generate_speculative_greedy_at_pos(
            &trunk,
            &mut st_off,
            &prompt,
            20, // shifted IMRoPE offset
            6,
            None,
            None,
            &mut ctl_off,
            ThermalRegime::Normal,
            None,
            None,
            || false,
        )
        .unwrap();
        assert!(!base.generated_tokens.is_empty());
        assert!(base.generated_tokens.len() <= 4);

        let mut st_spec = trunk.new_state(8, KvCacheDtype::F16).unwrap();
        let mut mtp_st = mtp.new_state(8, KvCacheDtype::F16).unwrap();
        let mut ctl_on = MtpController::new(
            MtpPolicy::ForceEnable,
            evaluate_mtp_policy(
                &bundle,
                OutOfCoreMemoryMode::HybridResidentTrunk,
                16384,
                MtpPolicy::ForceEnable,
            ),
            3,
        );
        let spec = generate_speculative_greedy_at_pos(
            &trunk,
            &mut st_spec,
            &prompt,
            20,
            6,
            None,
            Some((&mtp, &mut mtp_st)),
            &mut ctl_on,
            ThermalRegime::Normal,
            None,
            None,
            || false,
        )
        .unwrap();
        assert_eq!(spec.generated_tokens, base.generated_tokens);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn speculative_batch_m2_to_m4_matches_sequential_with_partial_accept_and_q8_0_kv() {
        let dir = std::env::temp_dir().join("pnpu_mtp_m2_m4_q8_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (trunk_p, mtp_p) = build_trunk_and_mtp_files(&dir, false, true);
        let bundle = Arc::new(
            ModelBundle::discover_and_validate(&BundleInputSpec {
                model_inputs: vec![trunk_p.to_string_lossy().into_owned()],
                mtp_input: mtp_p.map(|p| p.to_string_lossy().into_owned()),
                discover_siblings: false,
                ..Default::default()
            })
            .unwrap(),
        );
        let trunk = HybridMoeModel::load_from_bundle(
            Arc::clone(&bundle),
            ExpertCacheConfig::default(),
            None,
            OutOfCoreMemoryMode::HybridResidentTrunk,
        )
        .unwrap();
        let mtp =
            MtpDraftModel::open_from_trunk(&trunk, ExpertCacheConfig::default(), false).unwrap();
        let prompt = [2usize, 5, 9, 14, 21];

        for kv_dtype in [KvCacheDtype::F16, KvCacheDtype::Q8_0] {
            let mut st_base = trunk.new_state(32, kv_dtype).unwrap();
            let mut ctl_off = MtpController::new(
                MtpPolicy::ForceDisable,
                evaluate_mtp_policy(
                    &bundle,
                    OutOfCoreMemoryMode::HybridResidentTrunk,
                    16384,
                    MtpPolicy::ForceDisable,
                ),
                0,
            );
            let base = generate_speculative_greedy(
                &trunk,
                &mut st_base,
                &prompt,
                10,
                None,
                None,
                &mut ctl_off,
                ThermalRegime::Normal,
                None,
                None,
                || false,
            )
            .unwrap();
            assert_eq!(base.generated_tokens.len(), 10);

            // draft_k = 1, 2, 3 exercises verify batch sizes M = 2, 3, 4 and rollback commits.
            for draft_k in [1usize, 2, 3] {
                let mut st_spec = trunk.new_state(32, kv_dtype).unwrap();
                let mut mtp_st = mtp.new_state(32, kv_dtype).unwrap();
                let mut ctl_on = MtpController::new(
                    MtpPolicy::ForceEnable,
                    evaluate_mtp_policy(
                        &bundle,
                        OutOfCoreMemoryMode::HybridResidentTrunk,
                        16384,
                        MtpPolicy::ForceEnable,
                    ),
                    draft_k,
                );
                let spec = generate_speculative_greedy(
                    &trunk,
                    &mut st_spec,
                    &prompt,
                    10,
                    None,
                    Some((&mtp, &mut mtp_st)),
                    &mut ctl_on,
                    ThermalRegime::Normal,
                    None,
                    None,
                    || false,
                )
                .unwrap();
                assert_eq!(
                    spec.generated_tokens, base.generated_tokens,
                    "MTP parity mismatch for kv={kv_dtype:?} draft_k={draft_k}"
                );
                assert!(
                    ctl_on.verification_rounds > 0,
                    "expected speculative rounds for draft_k={draft_k}"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
