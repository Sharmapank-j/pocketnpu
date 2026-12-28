//! Hybrid out-of-core inference engine for sparse-MoE + Gated DeltaNet + Hyper-Connections +
//! Per-Layer Embedding (PLE / Engram) + QSA sparse-indexer Transformer architectures.
//!
//! Preserves exact transformer semantics without loading the full model or full PLE/expert tables
//! into RAM simultaneously:
//! - `token_embd.weight` & `per_layer_token_embd.weight` always lookup rows out-of-core via `read_tensor_slice`
//! - MoE experts (`[gate|up|down]`) stream through `ExpertCachePool` (either aligned `.pnpu-exp` sidecar
//!   or direct 3-`pread` fallback over multi-shard `ModelBundle`) with router-aware prefetch
//! - Supports `HybridResidentTrunk` (non-expert trunk in RAM on 6 GiB devices for max throughput) and
//!   `FullOutOfCore` (double-buffered `LayerStagingArena` streaming non-expert layers & chunked `output.weight`).

use std::sync::{Arc, Mutex};

use serde::Serialize;

use crate::bench::f32_dot_row;
use crate::bundle::ModelBundle;
use crate::bundle_weights::{
    lookup_row_from_bundle, read_f32_tensor_from_bundle, BundleWeight, OutOfCoreError,
};
use crate::engram::{
    forward_engram_batch, EngramConfig, EngramLayerWeights, EngramState, PleEmbeddingTable,
};
use crate::expert_store::ExpertStoreReader;
use crate::hyper_conn::{hc_combine_batch_inplace, hc_init_streams, hc_mix_batch, HcMixWeights};
use crate::kernels::ActivationScratch;
use crate::kv_cache::{tiled_gqa_attention, KvCache};
use crate::linear_attn::{
    forward_linear_attn_batch, GatedDeltaNetConfig, GatedDeltaNetLayerState,
    GatedDeltaNetLayerWeights,
};
use crate::memory::KvCacheDtype;
use crate::moe::{forward_moe_batch, MoeLayerWeights};
use crate::ops::{
    add_assign, grouped_rmsnorm_into, rmsnorm_into, rope_imrope_apply_batch, sigmoid_f32,
};
use crate::pool::ClusterPool;
use crate::tensor_store::{
    ExpertCacheConfig, ExpertCachePool, ExpertTransitionPredictor, LayerStagingArena,
    TensorStoreMetrics,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum OutOfCoreMemoryMode {
    /// Keep non-expert trunk matrices resident while streaming `token_embd`, `per_layer_token_embd`,
    /// and all MoE experts out-of-core. Best decode speed on 6–8 GiB Android devices.
    HybridResidentTrunk,
    /// Stream every layer tensor and `output.weight` in bounded staging slabs so peak RAM equals
    /// `ExpertCachePool` + `KvCache` + FP32 recurrent state + `~16 MiB` arena.
    FullOutOfCore,
}

#[derive(Debug, Clone)]
pub struct HybridMoeConfig {
    pub arch: String,
    pub n_trunk_layers: usize,
    pub n_embd: usize,
    pub vocab_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rope_sections: [i32; 4],
    pub attention_scale: Option<f32>,
    pub rms_norm_eps: f32,
    pub hc: usize,
    pub hc_low_rank: usize,
    pub max_seq_len: usize,
    pub n_experts: usize,
    pub n_expert_used: usize,
    pub expert_ffn_dim: usize,
    pub shexp_ffn_dim: usize,
    pub expert_weights_scale: f32,
    pub ssm_cfg: GatedDeltaNetConfig,
    pub recurrent_layers: Vec<bool>,
    pub qsa_compress_ratios: Vec<usize>,
    pub idx_n_head: usize,
    pub idx_head_dim: usize,
    pub idx_top_k: usize,
    pub engram_cfg: Option<EngramConfig>,
}

impl HybridMoeConfig {
    pub fn from_bundle(bundle: &ModelBundle) -> Result<Self, OutOfCoreError> {
        let meta = &bundle.primary().meta;
        meta.validate_bundle_llm_support()?;
        if !meta.is_hybrid_moe_arch() {
            return Err(OutOfCoreError::InvalidShape(format!(
                "architecture '{}' does not expose hybrid MoE / SSM / HC capabilities",
                meta.arch
            )));
        }

        let n_embd = meta
            .embed_dim
            .ok_or_else(|| OutOfCoreError::InvalidShape("missing embedding_length".into()))?;
        let n_heads = meta
            .n_heads
            .ok_or_else(|| OutOfCoreError::InvalidShape("missing attention.head_count".into()))?;
        let n_kv_heads = meta.kv_heads.max(1);
        let head_dim = meta.head_dim.max(1);
        let nextn = meta.nextn_predict_layers.unwrap_or(0);
        let last_is_nextn = nextn > 0
            && meta.n_layers > nextn
            && (bundle
                .tensor(&format!("blk.{}.nextn.eh_proj.weight", meta.n_layers - 1))
                .is_some()
                || bundle
                    .tensor(&format!("blk.{}.nextn.enorm.weight", meta.n_layers - 1))
                    .is_some()
                || bundle
                    .tensor(&format!("blk.{}.ffn_gate_inp.weight", meta.n_layers - 1))
                    .is_none());
        let n_trunk_layers = if last_is_nextn {
            meta.n_layers - nextn
        } else {
            meta.n_layers
        };

        let tok_loc = bundle
            .tensor("token_embd.weight")
            .ok_or_else(|| OutOfCoreError::MissingTensor("token_embd.weight".into()))?;
        let vocab_size = meta
            .vocab_size
            .unwrap_or_else(|| tok_loc.dims.get(1).copied().unwrap_or(0) as usize);
        if vocab_size == 0 {
            return Err(OutOfCoreError::InvalidShape("vocab_size == 0".into()));
        }

        let rope_dim = meta.rope_dim.unwrap_or(head_dim);
        let mut rope_sections = [rope_dim as i32 / 2, 0, 0, 0];
        if meta.rope_dimension_sections.len() >= 3 {
            rope_sections[0] = meta.rope_dimension_sections[0];
            rope_sections[1] = meta.rope_dimension_sections[1];
            rope_sections[2] = meta.rope_dimension_sections[2];
            rope_sections[3] = meta.rope_dimension_sections.get(3).copied().unwrap_or(0);
        }

        let rms_norm_eps = meta.rms_norm_eps.unwrap_or(1e-6);
        let ssm_norm_eps = meta.ssm_norm_eps.unwrap_or(rms_norm_eps);
        let interval = meta.full_attention_interval.unwrap_or(4).max(1);
        let mut recurrent_layers = Vec::with_capacity(n_trunk_layers);
        for il in 0..n_trunk_layers {
            let is_recr = if il < meta.recurrent_layers.len() {
                meta.recurrent_layers[il]
            } else {
                (il + 1) % interval != 0
            };
            recurrent_layers.push(is_recr);
        }

        let qsa_compress_ratios: Vec<usize> = (0..n_trunk_layers)
            .map(|il| {
                meta.attention_compress_ratios
                    .get(il)
                    .copied()
                    .unwrap_or(0)
                    .max(0) as usize
            })
            .collect();

        let num_k_heads = meta.ssm_group_count.unwrap_or(16).max(1);
        let head_k_dim = meta.ssm_state_size.unwrap_or(128).max(1);
        let num_v_heads = meta.ssm_time_step_rank.unwrap_or(32).max(1);
        let ssm_inner = meta.ssm_inner_size.unwrap_or(num_v_heads * head_k_dim);
        let head_v_dim = (ssm_inner / num_v_heads).max(1);
        let ssm_cfg = GatedDeltaNetConfig {
            conv_kernel: meta.ssm_conv_kernel.unwrap_or(4).max(1),
            head_k_dim,
            num_k_heads,
            head_v_dim,
            num_v_heads,
            rms_norm_eps: ssm_norm_eps,
        };

        let hc = meta.hyper_connection_count.unwrap_or(4).max(1);
        let hc_low_rank = meta.hyper_connection_low_rank.unwrap_or(256).max(1);
        let n_experts = meta.expert_count.unwrap_or(256).max(1);
        let n_expert_used = meta.expert_used_count.unwrap_or(8).max(1);
        let expert_ffn_dim = meta.expert_ffn_dim.or(meta.ffn_dim).ok_or_else(|| {
            OutOfCoreError::InvalidShape("missing expert_feed_forward_length".into())
        })?;
        let shexp_ffn_dim = meta.shared_expert_ffn_dim.unwrap_or(expert_ffn_dim);

        let engram_cfg = if !meta.ple_layers.is_empty() {
            let layers = meta
                .ple_layers
                .iter()
                .filter(|&&l| l >= 0 && (l as usize) < n_trunk_layers)
                .map(|&l| l as usize)
                .collect();
            Some(EngramConfig {
                layers,
                embed_dim: meta.ple_embed_dim.unwrap_or(128),
                ngram_size: meta.ple_ngram_size.unwrap_or(3),
                heads_per_ngram: meta.ple_heads_per_ngram.unwrap_or(8),
                conv_kernel: meta.ple_conv_kernel.unwrap_or(4),
                eos_token_id: meta.ple_eos_token_id.unwrap_or(248044),
                image_token_id: meta.ple_image_token_id.unwrap_or(0),
                layer_multipliers: meta.ple_layer_multipliers.clone(),
                head_offsets: meta.ple_head_offsets.clone(),
                head_vocab_sizes: meta.ple_head_vocab_sizes.clone(),
                hc,
                n_embd,
                rms_norm_eps,
            })
        } else {
            None
        };

        Ok(Self {
            arch: meta.arch.clone(),
            n_trunk_layers,
            n_embd,
            vocab_size,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_freq_base: meta.rope_freq_base.unwrap_or(10_000_000.0),
            rope_sections,
            attention_scale: meta.attention_scale,
            rms_norm_eps,
            hc,
            hc_low_rank,
            max_seq_len: meta.context_length.unwrap_or(4096).max(64),
            n_experts,
            n_expert_used,
            expert_ffn_dim,
            shexp_ffn_dim,
            expert_weights_scale: meta.expert_weights_scale.unwrap_or(1.0),
            ssm_cfg,
            recurrent_layers,
            qsa_compress_ratios,
            idx_n_head: meta.indexer_head_count.unwrap_or(4),
            idx_head_dim: meta.indexer_key_length.unwrap_or(128),
            idx_top_k: meta.indexer_top_k.unwrap_or(2048),
            engram_cfg,
        })
    }

    pub fn full_attention_layers(&self) -> usize {
        self.recurrent_layers.iter().filter(|&&r| !r).count()
    }
}

pub struct QsaIndexerWeights {
    pub compress_ratio: usize,
    pub idx_n_head: usize,
    pub idx_head_dim: usize,
    pub k_proj: BundleWeight,
    pub q_proj: BundleWeight,
    pub k_norm: Vec<f32>,
    pub q_norm: Vec<f32>,
}

impl QsaIndexerWeights {
    pub fn load(
        bundle: &Arc<ModelBundle>,
        layer_idx: usize,
        cfg: &HybridMoeConfig,
        compress_ratio: usize,
        resident: bool,
    ) -> Result<Option<Self>, OutOfCoreError> {
        let kp_name = format!("blk.{layer_idx}.indexer.k_proj.weight");
        if compress_ratio == 0 || bundle.tensor(&kp_name).is_none() {
            return Ok(None);
        }
        let d_idx = cfg.idx_head_dim;
        let h_idx = cfg.idx_n_head;
        let k_proj = BundleWeight::load(bundle, &kp_name, d_idx, cfg.n_embd, resident)?;
        let q_proj = BundleWeight::load(
            bundle,
            &format!("blk.{layer_idx}.indexer.q_proj.weight"),
            h_idx * d_idx,
            cfg.n_embd,
            resident,
        )?;
        let k_norm = read_f32_tensor_from_bundle(
            bundle,
            &format!("blk.{layer_idx}.indexer.k_norm.weight"),
            d_idx,
        )?;
        let q_norm = read_f32_tensor_from_bundle(
            bundle,
            &format!("blk.{layer_idx}.indexer.q_norm.weight"),
            d_idx,
        )?;
        Ok(Some(Self {
            compress_ratio,
            idx_n_head: h_idx,
            idx_head_dim: d_idx,
            k_proj,
            q_proj,
            k_norm,
            q_norm,
        }))
    }

    pub fn resident_bytes(&self) -> usize {
        self.k_proj.resident_bytes()
            + self.q_proj.resident_bytes()
            + (self.k_norm.len() + self.q_norm.len()) * 4
    }
}

pub struct FullAttentionWeights {
    pub full_idx: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub wq_gated: BundleWeight,
    pub wk: BundleWeight,
    pub wv: BundleWeight,
    pub wo: BundleWeight,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub indexer: Option<QsaIndexerWeights>,
}

impl FullAttentionWeights {
    pub fn load(
        bundle: &Arc<ModelBundle>,
        layer_idx: usize,
        full_idx: usize,
        cfg: &HybridMoeConfig,
        resident: bool,
    ) -> Result<Self, OutOfCoreError> {
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let wq_gated = BundleWeight::load(
            bundle,
            &format!("blk.{layer_idx}.attn_q.weight"),
            q_dim * 2,
            cfg.n_embd,
            resident,
        )?;
        let wk = BundleWeight::load(
            bundle,
            &format!("blk.{layer_idx}.attn_k.weight"),
            kv_dim,
            cfg.n_embd,
            resident,
        )?;
        let wv = BundleWeight::load(
            bundle,
            &format!("blk.{layer_idx}.attn_v.weight"),
            kv_dim,
            cfg.n_embd,
            resident,
        )?;
        let wo = BundleWeight::load(
            bundle,
            &format!("blk.{layer_idx}.attn_output.weight"),
            cfg.n_embd,
            q_dim,
            resident,
        )?;
        let q_norm = read_f32_tensor_from_bundle(
            bundle,
            &format!("blk.{layer_idx}.attn_q_norm.weight"),
            cfg.head_dim,
        )?;
        let k_norm = read_f32_tensor_from_bundle(
            bundle,
            &format!("blk.{layer_idx}.attn_k_norm.weight"),
            cfg.head_dim,
        )?;
        let compress_ratio = cfg.qsa_compress_ratios.get(layer_idx).copied().unwrap_or(0);
        let indexer = QsaIndexerWeights::load(bundle, layer_idx, cfg, compress_ratio, resident)?;
        Ok(Self {
            full_idx,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            wq_gated,
            wk,
            wv,
            wo,
            q_norm,
            k_norm,
            indexer,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        self.wq_gated.resident_bytes()
            + self.wk.resident_bytes()
            + self.wv.resident_bytes()
            + self.wo.resident_bytes()
            + (self.q_norm.len() + self.k_norm.len()) * 4
            + self
                .indexer
                .as_ref()
                .map_or(0, QsaIndexerWeights::resident_bytes)
    }
}

pub enum AttentionVariant {
    Linear(Box<GatedDeltaNetLayerWeights>),
    Full(Box<FullAttentionWeights>),
}

pub struct HybridLayerWeights {
    pub layer_idx: usize,
    pub engram: Option<EngramLayerWeights>,
    pub hc_attn: HcMixWeights,
    pub attn: AttentionVariant,
    pub hc_ffn: HcMixWeights,
    pub moe: MoeLayerWeights,
}

impl HybridLayerWeights {
    pub fn resident_bytes(&self) -> usize {
        let eng = self
            .engram
            .as_ref()
            .map_or(0, EngramLayerWeights::resident_bytes);
        let att = match &self.attn {
            AttentionVariant::Linear(w) => w.resident_bytes(),
            AttentionVariant::Full(w) => w.resident_bytes(),
        };
        eng + self.hc_attn.resident_bytes()
            + att
            + self.hc_ffn.resident_bytes()
            + self.moe.resident_bytes()
    }
}

/// QSA indexer cache storing unpooled raw keys and completed pooled block keys for sparse block selection.
#[derive(Debug, Clone)]
pub struct QsaLayerIndexerState {
    pub k_raw_hist: Vec<f32>,
    pub pooled_keys: Vec<f32>,
    pub pos_hist: Vec<[usize; 4]>,
}

impl QsaLayerIndexerState {
    pub fn new() -> Self {
        Self {
            k_raw_hist: Vec::new(),
            pooled_keys: Vec::new(),
            pos_hist: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.k_raw_hist.clear();
        self.pooled_keys.clear();
        self.pos_hist.clear();
    }
}

impl Default for QsaLayerIndexerState {
    fn default() -> Self {
        Self::new()
    }
}

/// Complete mutable runtime state for `HybridMoeModel` inference across turns/generations.
pub struct HybridMoeState {
    pub kv: KvCache,
    pub linear_states: Vec<Option<GatedDeltaNetLayerState>>,
    pub engram_states: Vec<Option<EngramState>>,
    pub qsa_states: Vec<Option<QsaLayerIndexerState>>,
    pub token_history: Vec<Option<u64>>,
    pub seq_len: usize,
    pub scratch: ActivationScratch,
    pub predictor: Mutex<ExpertTransitionPredictor>,
}

impl HybridMoeState {
    pub fn reset(&mut self) {
        self.kv.reset();
        for ls in self.linear_states.iter_mut().flatten() {
            ls.reset();
        }
        for es in self.engram_states.iter_mut().flatten() {
            es.reset();
        }
        for qs in self.qsa_states.iter_mut().flatten() {
            qs.reset();
        }
        self.token_history.clear();
        self.seq_len = 0;
    }

    pub fn allocated_state_bytes(&self) -> usize {
        let kv_b = self.kv.allocated_bytes();
        let lin_b: usize = self
            .linear_states
            .iter()
            .flatten()
            .map(GatedDeltaNetLayerState::memory_bytes)
            .sum();
        kv_b + lin_b
    }

    /// Capture a lightweight rollback checkpoint (sequence indices, linear states, Engram conv
    /// histories, and QSA indexer lengths) without duplicating the KV cache or `PleRowCache`.
    pub fn snapshot(&self) -> HybridMoeStateSnapshot {
        HybridMoeStateSnapshot {
            seq_len: self.seq_len,
            token_history_len: self.token_history.len(),
            linear_states: self.linear_states.clone(),
            engram_conv_hists: self
                .engram_states
                .iter()
                .map(|es| es.as_ref().map(EngramState::clone_conv_hist))
                .collect(),
            qsa_lens: self
                .qsa_states
                .iter()
                .map(|qs| {
                    qs.as_ref()
                        .map(|q| (q.k_raw_hist.len(), q.pooled_keys.len(), q.pos_hist.len()))
                })
                .collect(),
        }
    }

    /// Rewind mutable inference state back to a previously captured [`HybridMoeStateSnapshot`].
    pub fn restore(&mut self, snap: &HybridMoeStateSnapshot) -> Result<(), OutOfCoreError> {
        if self.linear_states.len() != snap.linear_states.len()
            || self.engram_states.len() != snap.engram_conv_hists.len()
            || self.qsa_states.len() != snap.qsa_lens.len()
        {
            return Err(OutOfCoreError::InvalidShape(
                "HybridMoeStateSnapshot layer count mismatch".into(),
            ));
        }
        self.seq_len = snap.seq_len;
        self.kv.set_seq_len(snap.seq_len)?;
        self.token_history.truncate(snap.token_history_len);
        self.linear_states.clone_from(&snap.linear_states);
        for (es_opt, saved_opt) in self
            .engram_states
            .iter_mut()
            .zip(snap.engram_conv_hists.iter())
        {
            if let (Some(es), Some(saved)) = (es_opt.as_mut(), saved_opt.as_ref()) {
                es.restore_conv_hist(saved);
            }
        }
        for (qs_opt, lens_opt) in self.qsa_states.iter_mut().zip(snap.qsa_lens.iter()) {
            if let (Some(qs), Some(&(k_len, p_len, pos_len))) = (qs_opt.as_mut(), lens_opt.as_ref())
            {
                qs.k_raw_hist.truncate(k_len);
                qs.pooled_keys.truncate(p_len);
                qs.pos_hist.truncate(pos_len);
            }
        }
        Ok(())
    }
}

/// Lightweight rollback checkpoint for [`HybridMoeState`], used by MTP speculative verification.
#[derive(Clone)]
pub struct HybridMoeStateSnapshot {
    pub seq_len: usize,
    pub token_history_len: usize,
    pub linear_states: Vec<Option<GatedDeltaNetLayerState>>,
    pub engram_conv_hists: Vec<Option<Vec<f32>>>,
    pub qsa_lens: Vec<Option<(usize, usize, usize)>>,
}

pub struct HybridMoeModel {
    pub config: HybridMoeConfig,
    pub memory_mode: OutOfCoreMemoryMode,
    pub bundle: Arc<ModelBundle>,
    pub expert_cache: Arc<ExpertCachePool>,
    pub staging_arena: LayerStagingArena,
    pub ple_table: Option<PleEmbeddingTable>,
    pub layers: Vec<HybridLayerWeights>,
    pub head_mix: HcMixWeights,
    pub output_weight: BundleWeight,
    pub output_tensor_name: String,
    tok_embd_quant_rows: usize,
}

impl HybridMoeModel {
    /// Load a hybrid out-of-core MoE model from a validated `ModelBundle`, attaching an optional
    /// pre-packed `.pnpu-exp` sidecar for 4 KiB-aligned single-`pread` expert fetching.
    pub fn load_from_bundle(
        bundle: Arc<ModelBundle>,
        expert_cache_config: ExpertCacheConfig,
        sidecar: Option<Arc<ExpertStoreReader>>,
        memory_mode: OutOfCoreMemoryMode,
    ) -> Result<Self, OutOfCoreError> {
        let config = HybridMoeConfig::from_bundle(&bundle)?;
        let expert_cache = match sidecar {
            Some(sc) => ExpertCachePool::open_with_sidecar(sc, expert_cache_config),
            None => ExpertCachePool::open_from_bundle(Arc::clone(&bundle), expert_cache_config)?,
        };

        if expert_cache.metrics().cache_slots_total == 0 {
            return Err(OutOfCoreError::InvalidShape(
                "live expert budget cannot fit one complete expert".into(),
            ));
        }
        let resident_trunk = memory_mode == OutOfCoreMemoryMode::HybridResidentTrunk;
        let ple_table = if let Some(ref ecfg) = config.engram_cfg {
            if ecfg.layers.is_empty() {
                None
            } else {
                Some(PleEmbeddingTable::open(&bundle, ecfg.embed_dim)?)
            }
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.n_trunk_layers);
        let mut full_idx = 0usize;
        for il in 0..config.n_trunk_layers {
            let engram = match &config.engram_cfg {
                Some(ecfg) if ecfg.layers.contains(&il) => {
                    Some(EngramLayerWeights::load(&bundle, il, ecfg, resident_trunk)?)
                }
                _ => None,
            };
            let hc_attn = HcMixWeights::load(
                &bundle,
                &format!("blk.{il}.hc_attn"),
                config.hc,
                config.n_embd,
                config.hc_low_rank,
                true,
                resident_trunk,
            )?;
            let attn = if config.recurrent_layers[il] {
                AttentionVariant::Linear(Box::new(GatedDeltaNetLayerWeights::load(
                    &bundle,
                    il,
                    config.n_embd,
                    config.ssm_cfg,
                    resident_trunk,
                )?))
            } else {
                let fa =
                    FullAttentionWeights::load(&bundle, il, full_idx, &config, resident_trunk)?;
                full_idx += 1;
                AttentionVariant::Full(Box::new(fa))
            };
            let hc_ffn = HcMixWeights::load(
                &bundle,
                &format!("blk.{il}.hc_ffn"),
                config.hc,
                config.n_embd,
                config.hc_low_rank,
                true,
                resident_trunk,
            )?;
            let moe = MoeLayerWeights::load(
                &bundle,
                il,
                config.n_embd,
                config.expert_ffn_dim,
                config.shexp_ffn_dim,
                config.n_experts,
                config.n_expert_used,
                config.expert_weights_scale,
                resident_trunk,
            )?;
            layers.push(HybridLayerWeights {
                layer_idx: il,
                engram,
                hc_attn,
                attn,
                hc_ffn,
                moe,
            });
        }

        let head_mix = HcMixWeights::load(
            &bundle,
            "output_hc",
            config.hc,
            config.n_embd,
            config.hc_low_rank,
            false,
            resident_trunk,
        )?;
        let output_tensor_name = if bundle.tensor("output.weight").is_some() {
            "output.weight".to_string()
        } else {
            "token_embd.weight".to_string()
        };
        let output_weight = BundleWeight::load(
            &bundle,
            &output_tensor_name,
            config.vocab_size,
            config.n_embd,
            resident_trunk,
        )?;

        Ok(Self {
            tok_embd_quant_rows: config.vocab_size,
            config,
            memory_mode,
            bundle,
            expert_cache,
            staging_arena: LayerStagingArena::new(16 * 1024 * 1024),
            ple_table,
            layers,
            head_mix,
            output_weight,
            output_tensor_name,
        })
    }

    pub fn new_state(
        &self,
        context_len: usize,
        kv_dtype: KvCacheDtype,
    ) -> Result<HybridMoeState, OutOfCoreError> {
        let cap = context_len.min(self.config.max_seq_len).max(1);
        let n_full = self.config.full_attention_layers().max(1);
        let kv = KvCache::new(
            n_full,
            cap,
            self.config.n_kv_heads,
            self.config.head_dim,
            kv_dtype,
        )?;
        let mut linear_states = Vec::with_capacity(self.config.n_trunk_layers);
        let mut engram_states = Vec::with_capacity(self.config.n_trunk_layers);
        let mut qsa_states = Vec::with_capacity(self.config.n_trunk_layers);
        for (il, l) in self.layers.iter().enumerate() {
            if self.config.recurrent_layers[il] {
                linear_states.push(Some(GatedDeltaNetLayerState::new(self.config.ssm_cfg)));
                qsa_states.push(None);
            } else {
                linear_states.push(None);
                qsa_states.push(Some(QsaLayerIndexerState::new()));
            }
            if l.engram.is_some() {
                engram_states.push(self.config.engram_cfg.as_ref().map(EngramState::new));
            } else {
                engram_states.push(None);
            }
        }
        Ok(HybridMoeState {
            kv,
            linear_states,
            engram_states,
            qsa_states,
            token_history: Vec::with_capacity(cap),
            seq_len: 0,
            scratch: ActivationScratch::default(),
            predictor: Mutex::new(ExpertTransitionPredictor::new(
                self.config.n_trunk_layers,
                self.config.n_experts,
                4,
            )),
        })
    }

    pub fn resident_non_expert_bytes(&self) -> usize {
        let layer_b: usize = self
            .layers
            .iter()
            .map(HybridLayerWeights::resident_bytes)
            .sum();
        layer_b + self.head_mix.resident_bytes() + self.output_weight.resident_bytes()
    }

    pub fn cache_metrics(&self) -> TensorStoreMetrics {
        self.expert_cache.metrics()
    }

    /// Reclaim cached expert slab and Engram PLE row caches under Android low-memory pressure.
    pub fn trim_to_low_memory(
        &self,
        state: &mut HybridMoeState,
        target_expert_bytes: usize,
        max_ple_rows: usize,
    ) -> usize {
        for es in state.engram_states.iter_mut().flatten() {
            let _ = es.row_cache.shrink_to(max_ple_rows);
        }
        self.expert_cache.shrink_to_bytes(target_expert_bytes)
    }

    /// Execute trunk + head mix for a chunk of `token_ids` and write final token's `[vocab_size]`
    /// logits into `logits_out`, returning whether execution finished without cancellation.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_logits(
        &self,
        token_ids: &[usize],
        state: &mut HybridMoeState,
        logits_out: &mut [f32],
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<bool, OutOfCoreError> {
        self.forward_tokens_with_hc_tail(
            token_ids,
            None,
            None,
            state,
            logits_out,
            None,
            pool,
            core_weights,
            cancelled,
        )
    }

    /// Execute trunk (accepting optional multimodal image embeddings `input_embeddings` alongside
    /// optional 4D IMRoPE coordinates `pos_ids_4d`) and optionally return the last token's wide
    /// hyper-connection residual `[hc * n_embd]` (`h_nextn`) for MTP speculative drafting.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_with_hc_tail(
        &self,
        token_ids: &[usize],
        input_embeddings: Option<&[f32]>,
        pos_ids_4d: Option<&[[usize; 4]]>,
        state: &mut HybridMoeState,
        logits_out: &mut [f32],
        mut h_nextn_out: Option<&mut [f32]>,
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<bool, OutOfCoreError> {
        let m_rows = token_ids.len();
        if m_rows == 0 {
            return Err(OutOfCoreError::InvalidShape("token_ids is empty".into()));
        }
        if logits_out.len() < self.config.vocab_size {
            return Err(OutOfCoreError::InvalidShape(format!(
                "logits_out len={} < vocab_size={}",
                logits_out.len(),
                self.config.vocab_size
            )));
        }
        let Some(res_hc) = self.run_trunk_batch(
            token_ids,
            input_embeddings,
            pos_ids_4d,
            state,
            pool,
            core_weights,
            cancelled,
        )?
        else {
            return Ok(false);
        };

        let hc_dim = self.config.hc * self.config.n_embd;
        let last_rh = &res_hc[(m_rows - 1) * hc_dim..m_rows * hc_dim];
        if let Some(ref mut hn) = h_nextn_out {
            if hn.len() >= hc_dim {
                hn[..hc_dim].copy_from_slice(last_rh);
            }
        }
        self.project_hc_logits(last_rh, logits_out, &mut state.scratch, pool, core_weights)?;
        Ok(true)
    }

    /// Execute trunk + head projection for `token_ids` and write **every** token's `[vocab_size]`
    /// logits row into `logits_out` (`[m_rows * vocab_size]`) and optionally every token's wide
    /// hyper-connection residual `[m_rows * hc * n_embd]` into `h_nextn_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_batch_outputs(
        &self,
        token_ids: &[usize],
        input_embeddings: Option<&[f32]>,
        pos_ids_4d: Option<&[[usize; 4]]>,
        state: &mut HybridMoeState,
        logits_out: &mut [f32],
        mut h_nextn_out: Option<&mut [f32]>,
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<bool, OutOfCoreError> {
        let m_rows = token_ids.len();
        if m_rows == 0 {
            return Err(OutOfCoreError::InvalidShape("token_ids is empty".into()));
        }
        let d = self.config.n_embd;
        let v = self.config.vocab_size;
        let hc_dim = self.config.hc * d;
        if logits_out.len() < m_rows * v {
            return Err(OutOfCoreError::InvalidShape(format!(
                "logits_out len={} < m_rows * vocab_size={}",
                logits_out.len(),
                m_rows * v
            )));
        }
        if let Some(ref hn) = h_nextn_out {
            if hn.len() < m_rows * hc_dim {
                return Err(OutOfCoreError::InvalidShape(format!(
                    "h_nextn_out len={} < m_rows * hc_dim={}",
                    hn.len(),
                    m_rows * hc_dim
                )));
            }
        }

        let Some(res_hc) = self.run_trunk_batch(
            token_ids,
            input_embeddings,
            pos_ids_4d,
            state,
            pool,
            core_weights,
            cancelled,
        )?
        else {
            return Ok(false);
        };

        if let Some(ref mut hn) = h_nextn_out {
            hn[..m_rows * hc_dim].copy_from_slice(&res_hc);
        }

        let mut head_cur_m = vec![0.0f32; m_rows * d];
        hc_mix_batch(
            &self.head_mix,
            &res_hc,
            m_rows,
            self.config.rms_norm_eps,
            &mut head_cur_m,
            None,
            Some(&self.staging_arena),
            &mut state.scratch,
            pool,
            core_weights,
        )?;
        self.output_weight.forward_batch(
            &head_cur_m,
            m_rows,
            &mut logits_out[..m_rows * v],
            Some(&self.staging_arena),
            &mut state.scratch,
            pool,
            core_weights,
        )?;
        Ok(true)
    }

    /// Extract normalized `[n_embd]` final hidden embedding from the last token of `token_ids`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_embedding(
        &self,
        token_ids: &[usize],
        state: &mut HybridMoeState,
        emb_out: &mut [f32],
        normalize: bool,
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
    ) -> Result<(), OutOfCoreError> {
        let m_rows = token_ids.len();
        let d = self.config.n_embd;
        let hc_dim = self.config.hc * d;
        if m_rows == 0 {
            return Err(OutOfCoreError::InvalidShape("token_ids is empty".into()));
        }
        if emb_out.len() < d {
            return Err(OutOfCoreError::InvalidShape(format!(
                "emb_out len={} < n_embd={d}",
                emb_out.len()
            )));
        }
        let Some(res_hc) =
            self.run_trunk_batch(token_ids, None, None, state, pool, core_weights, || false)?
        else {
            return Err(OutOfCoreError::InvalidShape(
                "cancelled during embedding trunk pass".into(),
            ));
        };
        let last_rh = &res_hc[(m_rows - 1) * hc_dim..m_rows * hc_dim];
        hc_mix_batch(
            &self.head_mix,
            last_rh,
            1,
            self.config.rms_norm_eps,
            &mut emb_out[..d],
            None,
            Some(&self.staging_arena),
            &mut state.scratch,
            pool,
            core_weights,
        )?;
        if normalize {
            let mut norm2 = 0.0f64;
            for &v in &emb_out[..d] {
                norm2 += (v as f64) * (v as f64);
            }
            let inv = if norm2 > 1e-12 {
                (1.0 / norm2.sqrt()) as f32
            } else {
                0.0
            };
            for v in &mut emb_out[..d] {
                *v *= inv;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_trunk_batch(
        &self,
        token_ids: &[usize],
        input_embeddings: Option<&[f32]>,
        pos_ids_4d: Option<&[[usize; 4]]>,
        state: &mut HybridMoeState,
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Option<Vec<f32>>, OutOfCoreError> {
        let m_rows = token_ids.len();
        let d = self.config.n_embd;
        let hc = self.config.hc;
        let hc_dim = hc * d;

        let start_pos = state.seq_len;
        let positions: Vec<[usize; 4]> = match pos_ids_4d {
            Some(p) => {
                if p.len() != m_rows {
                    return Err(OutOfCoreError::InvalidShape(
                        "pos_ids_4d len mismatch".into(),
                    ));
                }
                p.to_vec()
            }
            None => (0..m_rows)
                .map(|t| {
                    let p = start_pos + t;
                    [p, p, p, p]
                })
                .collect(),
        };

        // Record token IDs in history (`None` when row is a visual embedding frame).
        let is_embd_only = input_embeddings.is_some() && pos_ids_4d.is_some();
        for &tid in token_ids {
            if is_embd_only
                && self
                    .config
                    .engram_cfg
                    .as_ref()
                    .is_some_and(|e| tid as u64 == e.image_token_id)
            {
                state.token_history.push(None);
            } else {
                state.token_history.push(Some(tid as u64));
            }
        }

        let mut embd_m = vec![0.0f32; m_rows * d];
        if let Some(ext) = input_embeddings {
            if ext.len() != m_rows * d {
                return Err(OutOfCoreError::InvalidShape(format!(
                    "input_embeddings len={}, expected {}",
                    ext.len(),
                    m_rows * d
                )));
            }
            embd_m.copy_from_slice(ext);
        } else {
            let mut row_scratch = Vec::new();
            for (t, &tid) in token_ids.iter().enumerate() {
                lookup_row_from_bundle(
                    &self.bundle,
                    "token_embd.weight",
                    self.tok_embd_quant_rows,
                    d,
                    tid,
                    &mut embd_m[t * d..(t + 1) * d],
                    &mut row_scratch,
                )?;
            }
        }

        let mut res_hc = vec![0.0f32; m_rows * hc_dim];
        hc_init_streams(&embd_m, m_rows, hc, d, &mut res_hc)?;

        let mut cur_m = vec![0.0f32; m_rows * d];
        let mut inject_m = vec![0.0f32; m_rows * hc];
        let mut attn_out_m = vec![0.0f32; m_rows * d];
        let mut ffn_out_m = vec![0.0f32; m_rows * d];
        let mut prev_primary_expert: Option<usize> = None;
        let arena_opt = Some(&self.staging_arena);

        for (il, layer) in self.layers.iter().enumerate() {
            if cancelled() {
                state.token_history.truncate(start_pos);
                state.kv.set_seq_len(start_pos)?;
                return Ok(None);
            }

            if let (Some(ew), Some(ecfg), Some(ptable), Some(es)) = (
                layer.engram.as_ref(),
                self.config.engram_cfg.as_ref(),
                self.ple_table.as_ref(),
                state.engram_states[il].as_mut(),
            ) {
                forward_engram_batch(
                    ecfg,
                    ptable,
                    ew,
                    es,
                    &state.token_history,
                    start_pos,
                    m_rows,
                    &mut res_hc,
                    arena_opt,
                    &mut state.scratch,
                    pool,
                    core_weights,
                )?;
            }

            hc_mix_batch(
                &layer.hc_attn,
                &res_hc,
                m_rows,
                self.config.rms_norm_eps,
                &mut cur_m,
                Some(&mut inject_m),
                arena_opt,
                &mut state.scratch,
                pool,
                core_weights,
            )?;

            match &layer.attn {
                AttentionVariant::Linear(lin) => {
                    let lin_state = state.linear_states[il].as_mut().ok_or_else(|| {
                        OutOfCoreError::InvalidShape("missing DeltaNet state".into())
                    })?;
                    forward_linear_attn_batch(
                        lin,
                        lin_state,
                        &cur_m,
                        m_rows,
                        &mut attn_out_m,
                        arena_opt,
                        &mut state.scratch,
                        pool,
                        core_weights,
                    )?;
                }
                AttentionVariant::Full(full) => {
                    let qsa_state = state.qsa_states[il].as_mut();
                    forward_full_qsa_attention_batch(
                        &self.config,
                        full,
                        &mut state.kv,
                        qsa_state,
                        &cur_m,
                        m_rows,
                        start_pos,
                        &positions,
                        &mut attn_out_m,
                        arena_opt,
                        &mut state.scratch,
                        pool,
                        core_weights,
                    )?;
                }
            }

            hc_combine_batch_inplace(&mut res_hc, &attn_out_m, &inject_m, m_rows, hc, d)?;

            hc_mix_batch(
                &layer.hc_ffn,
                &res_hc,
                m_rows,
                self.config.rms_norm_eps,
                &mut cur_m,
                Some(&mut inject_m),
                arena_opt,
                &mut state.scratch,
                pool,
                core_weights,
            )?;

            {
                let mut pred_guard = state.predictor.lock().unwrap();
                prev_primary_expert = forward_moe_batch(
                    &layer.moe,
                    &self.expert_cache,
                    Some(&mut *pred_guard),
                    prev_primary_expert,
                    &cur_m,
                    m_rows,
                    &mut ffn_out_m,
                    arena_opt,
                    &mut state.scratch,
                    pool,
                    core_weights,
                )?;
            }

            hc_combine_batch_inplace(&mut res_hc, &ffn_out_m, &inject_m, m_rows, hc, d)?;
        }

        state.seq_len = start_pos + m_rows;
        state.kv.set_seq_len(state.seq_len)?;
        if cancelled() {
            return Ok(None);
        }
        Ok(Some(res_hc))
    }

    /// Project an externally supplied wide `res_hc` vector `[hc * n_embd]` through `output_hc` +
    /// `output.weight` into `[vocab_size]` logits (used by MTP speculative decoding verification).
    pub fn project_hc_logits(
        &self,
        res_hc_row: &[f32],
        logits_out: &mut [f32],
        scratch: &mut ActivationScratch,
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
    ) -> Result<(), OutOfCoreError> {
        let d = self.config.n_embd;
        let hc_dim = self.config.hc * d;
        if res_hc_row.len() < hc_dim || logits_out.len() < self.config.vocab_size {
            return Err(OutOfCoreError::InvalidShape(
                "project_hc_logits buffer mismatch".into(),
            ));
        }
        let mut head_cur = vec![0.0f32; d];
        hc_mix_batch(
            &self.head_mix,
            &res_hc_row[..hc_dim],
            1,
            self.config.rms_norm_eps,
            &mut head_cur,
            None,
            Some(&self.staging_arena),
            scratch,
            pool,
            core_weights,
        )?;
        self.output_weight.forward_batch(
            &head_cur,
            1,
            &mut logits_out[..self.config.vocab_size],
            Some(&self.staging_arena),
            scratch,
            pool,
            core_weights,
        )?;
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn forward_full_qsa_attention_batch(
    cfg: &HybridMoeConfig,
    full: &FullAttentionWeights,
    kv: &mut KvCache,
    qsa_state: Option<&mut QsaLayerIndexerState>,
    cur_m: &[f32],
    m_rows: usize,
    start_pos: usize,
    positions: &[[usize; 4]],
    out_m: &mut [f32],
    arena: Option<&LayerStagingArena>,
    act_scratch: &mut ActivationScratch,
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
) -> Result<(), OutOfCoreError> {
    let hd = full.head_dim;
    let q_dim = full.n_heads * hd;
    let kv_dim = full.n_kv_heads * hd;

    let mut q_full = vec![0.0f32; m_rows * q_dim * 2];
    full.wq_gated.forward_batch(
        cur_m,
        m_rows,
        &mut q_full,
        arena,
        act_scratch,
        pool,
        core_weights,
    )?;

    let mut q = vec![0.0f32; m_rows * q_dim];
    let mut gate = vec![0.0f32; m_rows * q_dim];
    for t in 0..m_rows {
        let src = &q_full[t * q_dim * 2..(t + 1) * q_dim * 2];
        for h in 0..full.n_heads {
            let h_off = h * hd * 2;
            let dst_off = t * q_dim + h * hd;
            q[dst_off..dst_off + hd].copy_from_slice(&src[h_off..h_off + hd]);
            gate[dst_off..dst_off + hd].copy_from_slice(&src[h_off + hd..h_off + hd * 2]);
        }
    }

    let mut k = vec![0.0f32; m_rows * kv_dim];
    let mut v = vec![0.0f32; m_rows * kv_dim];
    full.wk.forward_batch(
        cur_m,
        m_rows,
        &mut k,
        arena,
        act_scratch,
        pool,
        core_weights,
    )?;
    full.wv.forward_batch(
        cur_m,
        m_rows,
        &mut v,
        arena,
        act_scratch,
        pool,
        core_weights,
    )?;

    let mut norm_tmp = vec![0.0f32; hd];
    for head in q.chunks_exact_mut(hd) {
        norm_tmp.copy_from_slice(head);
        rmsnorm_into(&norm_tmp, &full.q_norm, cfg.rms_norm_eps, head)?;
    }
    for head in k.chunks_exact_mut(hd) {
        norm_tmp.copy_from_slice(head);
        rmsnorm_into(&norm_tmp, &full.k_norm, cfg.rms_norm_eps, head)?;
    }

    rope_imrope_apply_batch(
        &mut q,
        m_rows,
        full.n_heads,
        hd,
        cfg.rope_dim,
        positions,
        cfg.rope_sections,
        cfg.rope_freq_base,
    )?;
    rope_imrope_apply_batch(
        &mut k,
        m_rows,
        full.n_kv_heads,
        hd,
        cfg.rope_dim,
        positions,
        cfg.rope_sections,
        cfg.rope_freq_base,
    )?;

    // Rescale Q if explicit non-default `attention.scale` was provided in GGUF.
    let default_scale = 1.0f32 / (hd as f32).sqrt();
    let kq_scale = cfg.attention_scale.unwrap_or(default_scale);
    if (kq_scale - default_scale).abs() > 1e-6 {
        let factor = kq_scale / default_scale;
        for val in q.iter_mut() {
            *val *= factor;
        }
    }

    kv.append_kv(full.full_idx, start_pos, m_rows, &k, &v)?;

    // Update QSA key pool & run sparse block-top-k GQA only when KV history exceeds `idx_top_k`.
    let total_kv = start_pos + m_rows;
    let mut mha_out = vec![0.0f32; m_rows * q_dim];
    if let (Some(idx_w), Some(qsa)) = (full.indexer.as_ref(), qsa_state) {
        let d_idx = idx_w.idx_head_dim;
        let kpool = idx_w.compress_ratio.max(1);
        let mut k_raw = vec![0.0f32; m_rows * d_idx];
        idx_w.k_proj.forward_batch(
            cur_m,
            m_rows,
            &mut k_raw,
            arena,
            act_scratch,
            pool,
            core_weights,
        )?;

        let old_pooled = qsa.pos_hist.len() / kpool;
        qsa.k_raw_hist.extend_from_slice(&k_raw);
        qsa.pos_hist.extend_from_slice(positions);
        let new_total_pooled = qsa.pos_hist.len() / kpool;
        if new_total_pooled > old_pooled {
            let mut mean_k = vec![0.0f32; d_idx];
            let mut normed_k = vec![0.0f32; d_idx];
            for b in old_pooled..new_total_pooled {
                mean_k.fill(0.0);
                for o in 0..kpool {
                    let row = &qsa.k_raw_hist[(b * kpool + o) * d_idx..(b * kpool + o + 1) * d_idx];
                    for i in 0..d_idx {
                        mean_k[i] += row[i];
                    }
                }
                let inv_k = 1.0f32 / (kpool as f32);
                for v_k in mean_k.iter_mut() {
                    *v_k *= inv_k;
                }
                rmsnorm_into(&mean_k, &idx_w.k_norm, cfg.rms_norm_eps, &mut normed_k)?;
                rope_imrope_apply_batch(
                    &mut normed_k,
                    1,
                    1,
                    d_idx,
                    cfg.rope_dim.min(d_idx),
                    &[qsa.pos_hist[b * kpool]],
                    cfg.rope_sections,
                    cfg.rope_freq_base,
                )?;
                qsa.pooled_keys.extend_from_slice(&normed_k);
            }
        }

        if total_kv > cfg.idx_top_k && new_total_pooled > 0 {
            let h_idx = idx_w.idx_n_head;
            let mut q_idx = vec![0.0f32; m_rows * h_idx * d_idx];
            idx_w.q_proj.forward_batch(
                cur_m,
                m_rows,
                &mut q_idx,
                arena,
                act_scratch,
                pool,
                core_weights,
            )?;
            let mut normed_q = vec![0.0f32; m_rows * h_idx * d_idx];
            for t in 0..m_rows {
                grouped_rmsnorm_into(
                    &q_idx[t * h_idx * d_idx..(t + 1) * h_idx * d_idx],
                    &idx_w.q_norm,
                    d_idx,
                    h_idx,
                    cfg.rms_norm_eps,
                    &mut normed_q[t * h_idx * d_idx..(t + 1) * h_idx * d_idx],
                )?;
            }
            rope_imrope_apply_batch(
                &mut normed_q,
                m_rows,
                h_idx,
                d_idx,
                cfg.rope_dim.min(d_idx),
                positions,
                cfg.rope_sections,
                cfg.rope_freq_base,
            )?;

            let idx_scale = 1.0f32 / (d_idx as f32).sqrt();
            let top_blocks_max = (cfg.idx_top_k / kpool).max(1);
            let group_size = full.n_heads / full.n_kv_heads;
            let mut block_scores: Vec<(usize, f32)> = Vec::new();
            let mut selected_cells: Vec<usize> = Vec::new();

            for t in 0..m_rows {
                let p_t = start_pos + t;
                let causal_complete_blocks = (p_t + 1) / kpool;
                let q_tok = &normed_q[t * h_idx * d_idx..(t + 1) * h_idx * d_idx];
                selected_cells.clear();
                if causal_complete_blocks <= top_blocks_max {
                    for c in 0..=p_t {
                        selected_cells.push(c);
                    }
                } else {
                    block_scores.clear();
                    for b in 0..causal_complete_blocks {
                        let k_pool = &qsa.pooled_keys[b * d_idx..(b + 1) * d_idx];
                        let mut score = 0.0f32;
                        for h in 0..h_idx {
                            let d = f32_dot_row(&q_tok[h * d_idx..(h + 1) * d_idx], k_pool);
                            if d > 0.0 {
                                score += d * idx_scale;
                            }
                        }
                        block_scores.push((b, score));
                    }
                    block_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    block_scores.truncate(top_blocks_max);
                    for &(b, _) in &block_scores {
                        for o in 0..kpool {
                            selected_cells.push(b * kpool + o);
                        }
                    }
                    for tail in (causal_complete_blocks * kpool)..=p_t {
                        selected_cells.push(tail);
                    }
                    selected_cells.sort_unstable();
                }

                for h in 0..full.n_heads {
                    let kvh = h / group_size;
                    let q_h = &q[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
                    let out_h = &mut mha_out[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
                    let mut m_max = f32::NEG_INFINITY;
                    let mut d_sum = 0.0f32;
                    out_h.fill(0.0);
                    for &cell in &selected_cells {
                        let score = kv.dot_k(full.full_idx, kvh, cell, q_h) * default_scale;
                        if score > m_max {
                            let alpha = if m_max.is_finite() {
                                (m_max - score).exp()
                            } else {
                                0.0
                            };
                            d_sum *= alpha;
                            for ov in out_h.iter_mut() {
                                *ov *= alpha;
                            }
                            m_max = score;
                        }
                        let w = (score - m_max).exp();
                        d_sum += w;
                        kv.accum_v(full.full_idx, kvh, cell, w, out_h);
                    }
                    if d_sum > 0.0 {
                        let inv_d = 1.0 / d_sum;
                        for ov in out_h.iter_mut() {
                            *ov *= inv_d;
                        }
                    }
                }
            }
        } else {
            tiled_gqa_attention(
                kv,
                full.full_idx,
                &q,
                start_pos,
                m_rows,
                full.n_heads,
                &mut mha_out,
                pool,
            )?;
        }
    } else {
        tiled_gqa_attention(
            kv,
            full.full_idx,
            &q,
            start_pos,
            m_rows,
            full.n_heads,
            &mut mha_out,
            pool,
        )?;
    }

    for i in 0..m_rows * q_dim {
        mha_out[i] *= sigmoid_f32(gate[i]);
    }
    full.wo.forward_batch(
        &mha_out,
        m_rows,
        out_m,
        arena,
        act_scratch,
        pool,
        core_weights,
    )?;
    add_assign(&mut out_m[..0], &[])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::BundleInputSpec;
    use crate::gguf::GGUF_MAGIC;
    use crate::hyper_conn::f32_bytes_mat;
    use crate::kernels::{
        compute_parity_stats, quantize_row_to_gguf_q4_k, quantize_row_to_gguf_q8_0,
    };
    use crate::kernels_iq::quantize_row_iq4_nl;
    use std::path::Path;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_test_gguf(
        path: &Path,
        kvs: &[(&str, u32, Vec<u8>)],
        tensors: &[(&str, Vec<u64>, u32, Vec<u8>)],
    ) {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, vt, bytes) in kvs {
            push_str(&mut hdr, k);
            hdr.extend_from_slice(&vt.to_le_bytes());
            hdr.extend_from_slice(bytes);
        }
        let mut off = 0u64;
        for (name, dims, gt, data) in tensors {
            push_str(&mut hdr, name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&gt.to_le_bytes());
            hdr.extend_from_slice(&off.to_le_bytes());
            off += data.len() as u64;
        }
        while hdr.len() % 32 != 0 {
            hdr.push(0);
        }
        for (_, _, _, data) in tensors {
            hdr.extend_from_slice(data);
        }
        std::fs::write(path, hdr).unwrap();
    }

    fn encode_array_u64(vals: &[u64]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&10u32.to_le_bytes());
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn encode_array_i32(vals: &[i32]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&5u32.to_le_bytes());
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn encode_array_bool(vals: &[bool]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&7u32.to_le_bytes());
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            out.push(if v { 1 } else { 0 });
        }
        out
    }

    fn build_synthetic_hybrid_moe_bundle(
        dir: &Path,
        use_f32_exact: bool,
        use_q4k: bool,
    ) -> Arc<ModelBundle> {
        // Dimensions satisfy 256-col K-quant block alignment (`n_embd = 256`, `hc_dim = 1024`, etc.)
        // on 2 trunk layers (layer 0 = linear DeltaNet, layer 1 = Engram + QSA full attn) + layer 2 MTP stub.
        let n_embd = 256usize;
        let vocab = 64usize;
        let hc = 4usize;
        let hc_dim = hc * n_embd; // 1024
        let low_rank = 32usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 32usize; // q_dim = 128, kv_dim = 64
        let rope_dim = 32usize;
        let n_experts = 4usize;
        let expert_used = 2usize;
        let exp_ffn = 64usize;
        let shexp_ffn = 64usize;
        // DeltaNet dimensions
        let num_k_heads = 2usize;
        let head_k_dim = 16usize;
        let num_v_heads = 4usize;
        let head_v_dim = 16usize;
        let ssm_inner = num_v_heads * head_v_dim; // 64
        let conv_ch = 2 * num_k_heads * head_k_dim + ssm_inner; // 128
        let conv_k = 4usize;
        // PLE dimensions
        let ple_embed_dim = 32usize;
        let ple_ngram = 3usize;
        let ple_heads_per = 2usize;
        let ple_in_dim = (ple_ngram - 1) * ple_heads_per * ple_embed_dim; // 128
        let ple_rows = 32usize;
        // QSA indexer dimensions
        let idx_h = 2usize;
        let idx_d = 32usize;

        let mk = |n: usize, s: f32, off: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((((i * 19 + off * 7) % 41) as f32) - 20.0) * s)
                .collect()
        };
        let encode_mat = |vals: &[f32], rows: usize, cols: usize| -> (u32, Vec<u8>) {
            if use_f32_exact {
                (0, f32_bytes_mat(vals)) // GGML_TYPE_F32
            } else if use_q4k && cols >= 256 && cols.is_multiple_of(256) {
                let mut q = Vec::new();
                for r in 0..rows {
                    q.extend_from_slice(&quantize_row_to_gguf_q4_k(
                        &vals[r * cols..(r + 1) * cols],
                    ));
                }
                (12, q) // GGML_TYPE_Q4_K
            } else {
                let mut q = Vec::new();
                for r in 0..rows {
                    q.extend_from_slice(&quantize_row_to_gguf_q8_0(
                        &vals[r * cols..(r + 1) * cols],
                    ));
                }
                (8, q) // GGML_TYPE_Q8_0
            }
        };

        let mut owned_names: Vec<String> = Vec::new();
        let mut t_defs: Vec<(usize, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let mut add_t = |name: String, dims: Vec<u64>, gt: u32, data: Vec<u8>| {
            let idx = owned_names.len();
            owned_names.push(name);
            t_defs.push((idx, dims, gt, data));
        };

        let (gt_tok, d_tok) = encode_mat(&mk(vocab * n_embd, 0.03, 1), vocab, n_embd);
        add_t(
            "token_embd.weight".into(),
            vec![n_embd as u64, vocab as u64],
            gt_tok,
            d_tok,
        );
        let (gt_out, d_out) = encode_mat(&mk(vocab * n_embd, 0.03, 2), vocab, n_embd);
        add_t(
            "output.weight".into(),
            vec![n_embd as u64, vocab as u64],
            gt_out,
            d_out,
        );

        add_t(
            "output_hc_norm.weight".into(),
            vec![n_embd as u64, hc as u64],
            0,
            f32_bytes_mat(&vec![1.0; hc_dim]),
        );
        let (gt_hd, d_hd) = encode_mat(&mk(low_rank * hc_dim, 0.02, 3), low_rank, hc_dim);
        add_t(
            "output_hc_down.weight".into(),
            vec![hc_dim as u64, low_rank as u64],
            gt_hd,
            d_hd,
        );
        add_t(
            "output_hc_up.weight".into(),
            vec![low_rank as u64, hc_dim as u64],
            0,
            f32_bytes_mat(&mk(hc_dim * low_rank, 0.02, 4)),
        );

        for il in 0..2usize {
            add_t(
                format!("blk.{il}.hc_attn_norm.weight"),
                vec![n_embd as u64, hc as u64],
                0,
                f32_bytes_mat(&vec![1.0; hc_dim]),
            );
            let (g_ad, d_ad) = encode_mat(
                &mk((low_rank + hc) * hc_dim, 0.015, 10 + il),
                low_rank + hc,
                hc_dim,
            );
            add_t(
                format!("blk.{il}.hc_attn_down_inject.weight"),
                vec![hc_dim as u64, (low_rank + hc) as u64],
                g_ad,
                d_ad,
            );
            add_t(
                format!("blk.{il}.hc_attn_up.weight"),
                vec![low_rank as u64, hc_dim as u64],
                0,
                f32_bytes_mat(&mk(hc_dim * low_rank, 0.02, 20 + il)),
            );

            add_t(
                format!("blk.{il}.hc_ffn_norm.weight"),
                vec![n_embd as u64, hc as u64],
                0,
                f32_bytes_mat(&vec![1.0; hc_dim]),
            );
            let (g_fd, d_fd) = encode_mat(
                &mk((low_rank + hc) * hc_dim, 0.015, 30 + il),
                low_rank + hc,
                hc_dim,
            );
            add_t(
                format!("blk.{il}.hc_ffn_down_inject.weight"),
                vec![hc_dim as u64, (low_rank + hc) as u64],
                g_fd,
                d_fd,
            );
            add_t(
                format!("blk.{il}.hc_ffn_up.weight"),
                vec![low_rank as u64, hc_dim as u64],
                0,
                f32_bytes_mat(&mk(hc_dim * low_rank, 0.02, 40 + il)),
            );

            if il == 0 {
                // Linear Gated DeltaNet
                let (g_qg, d_qg) = encode_mat(
                    &mk((conv_ch + ssm_inner) * n_embd, 0.02, 50),
                    conv_ch + ssm_inner,
                    n_embd,
                );
                add_t(
                    format!("blk.{il}.attn_qkv_gate.weight"),
                    vec![n_embd as u64, (conv_ch + ssm_inner) as u64],
                    g_qg,
                    d_qg,
                );
                let (g_ba, d_ba) = encode_mat(
                    &mk(2 * num_v_heads * n_embd, 0.03, 51),
                    2 * num_v_heads,
                    n_embd,
                );
                add_t(
                    format!("blk.{il}.ssm_beta_alpha.weight"),
                    vec![n_embd as u64, (2 * num_v_heads) as u64],
                    g_ba,
                    d_ba,
                );
                add_t(
                    format!("blk.{il}.ssm_dt.bias"),
                    vec![num_v_heads as u64],
                    0,
                    f32_bytes_mat(&mk(num_v_heads, 0.05, 52)),
                );
                add_t(
                    format!("blk.{il}.ssm_a"),
                    vec![num_v_heads as u64],
                    0,
                    f32_bytes_mat(&vec![-0.35; num_v_heads]),
                );
                add_t(
                    format!("blk.{il}.ssm_conv1d.weight"),
                    vec![conv_k as u64, conv_ch as u64],
                    0,
                    f32_bytes_mat(&mk(conv_ch * conv_k, 0.04, 53)),
                );
                add_t(
                    format!("blk.{il}.ssm_norm.weight"),
                    vec![head_v_dim as u64],
                    0,
                    f32_bytes_mat(&vec![1.0; head_v_dim]),
                );
                add_t(
                    format!("blk.{il}.ssm_out.weight"),
                    vec![ssm_inner as u64, n_embd as u64],
                    0,
                    f32_bytes_mat(&mk(n_embd * ssm_inner, 0.02, 54)),
                );
            } else {
                // Layer 1 PLE Engram + Full QSA Attention
                add_t(
                    format!("blk.{il}.ple_key.weight"),
                    vec![ple_in_dim as u64, hc_dim as u64],
                    0,
                    f32_bytes_mat(&mk(hc_dim * ple_in_dim, 0.02, 60)),
                );
                add_t(
                    format!("blk.{il}.ple_value.weight"),
                    vec![ple_in_dim as u64, n_embd as u64],
                    0,
                    f32_bytes_mat(&mk(n_embd * ple_in_dim, 0.02, 61)),
                );
                add_t(
                    format!("blk.{il}.ple_norm_key.weight"),
                    vec![n_embd as u64, hc as u64],
                    0,
                    f32_bytes_mat(&vec![1.0; hc_dim]),
                );
                add_t(
                    format!("blk.{il}.ple_norm_query.weight"),
                    vec![n_embd as u64, hc as u64],
                    0,
                    f32_bytes_mat(&vec![1.0; hc_dim]),
                );
                add_t(
                    format!("blk.{il}.ple_norm_conv.weight"),
                    vec![n_embd as u64, hc as u64],
                    0,
                    f32_bytes_mat(&vec![1.0; hc_dim]),
                );
                add_t(
                    format!("blk.{il}.ple_conv1d.weight"),
                    vec![4, hc_dim as u64],
                    0,
                    f32_bytes_mat(&mk(hc_dim * 4, 0.03, 62)),
                );

                let q_dim = n_heads * head_dim;
                let kv_dim = n_kv_heads * head_dim;
                let (gq, dq) = encode_mat(&mk(2 * q_dim * n_embd, 0.02, 70), 2 * q_dim, n_embd);
                add_t(
                    format!("blk.{il}.attn_q.weight"),
                    vec![n_embd as u64, (2 * q_dim) as u64],
                    gq,
                    dq,
                );
                let (gk, dk) = encode_mat(&mk(kv_dim * n_embd, 0.02, 71), kv_dim, n_embd);
                add_t(
                    format!("blk.{il}.attn_k.weight"),
                    vec![n_embd as u64, kv_dim as u64],
                    gk,
                    dk,
                );
                let (gv, dv) = encode_mat(&mk(kv_dim * n_embd, 0.02, 72), kv_dim, n_embd);
                add_t(
                    format!("blk.{il}.attn_v.weight"),
                    vec![n_embd as u64, kv_dim as u64],
                    gv,
                    dv,
                );
                add_t(
                    format!("blk.{il}.attn_q_norm.weight"),
                    vec![head_dim as u64],
                    0,
                    f32_bytes_mat(&vec![1.0; head_dim]),
                );
                add_t(
                    format!("blk.{il}.attn_k_norm.weight"),
                    vec![head_dim as u64],
                    0,
                    f32_bytes_mat(&vec![1.0; head_dim]),
                );
                add_t(
                    format!("blk.{il}.attn_output.weight"),
                    vec![q_dim as u64, n_embd as u64],
                    0,
                    f32_bytes_mat(&mk(n_embd * q_dim, 0.02, 73)),
                );
                // QSA indexer weights (kpool = 2 so tiny test exercises QSA pooling cleanly!)
                add_t(
                    format!("blk.{il}.indexer.k_proj.weight"),
                    vec![n_embd as u64, idx_d as u64],
                    0,
                    f32_bytes_mat(&mk(idx_d * n_embd, 0.02, 74)),
                );
                add_t(
                    format!("blk.{il}.indexer.q_proj.weight"),
                    vec![n_embd as u64, (idx_h * idx_d) as u64],
                    0,
                    f32_bytes_mat(&mk(idx_h * idx_d * n_embd, 0.02, 75)),
                );
                add_t(
                    format!("blk.{il}.indexer.k_norm.weight"),
                    vec![idx_d as u64],
                    0,
                    f32_bytes_mat(&vec![1.0; idx_d]),
                );
                add_t(
                    format!("blk.{il}.indexer.q_norm.weight"),
                    vec![idx_d as u64],
                    0,
                    f32_bytes_mat(&vec![1.0; idx_d]),
                );
            }

            // MoE + Shared expert
            let (gri, dri) = encode_mat(&mk(n_experts * n_embd, 0.03, 80 + il), n_experts, n_embd);
            add_t(
                format!("blk.{il}.ffn_gate_inp.weight"),
                vec![n_embd as u64, n_experts as u64],
                gri,
                dri,
            );
            let mut ge = Vec::new();
            let mut ue = Vec::new();
            let mut de = Vec::new();
            for e in 0..n_experts {
                let (_, dg) = encode_mat(
                    &mk(exp_ffn * n_embd, 0.02, 90 + il * 10 + e),
                    exp_ffn,
                    n_embd,
                );
                let (_, du) = encode_mat(
                    &mk(exp_ffn * n_embd, 0.02, 130 + il * 10 + e),
                    exp_ffn,
                    n_embd,
                );
                ge.extend_from_slice(&dg);
                ue.extend_from_slice(&du);
                // down_exps cols = exp_ffn = 64
                let dep = mk(n_embd * exp_ffn, 0.02, 170 + il * 10 + e);
                let (_, dd) = encode_mat(&dep, n_embd, exp_ffn);
                de.extend_from_slice(&dd);
            }
            let gt_gu = if use_f32_exact {
                0
            } else if use_q4k {
                12
            } else {
                8
            };
            let gt_down = if use_f32_exact { 0 } else { 8 };
            add_t(
                format!("blk.{il}.ffn_gate_exps.weight"),
                vec![n_embd as u64, exp_ffn as u64, n_experts as u64],
                gt_gu,
                ge,
            );
            add_t(
                format!("blk.{il}.ffn_up_exps.weight"),
                vec![n_embd as u64, exp_ffn as u64, n_experts as u64],
                gt_gu,
                ue,
            );
            add_t(
                format!("blk.{il}.ffn_down_exps.weight"),
                vec![exp_ffn as u64, n_embd as u64, n_experts as u64],
                gt_down,
                de,
            );

            let (gsg, dsg) = encode_mat(&mk(shexp_ffn * n_embd, 0.02, 210 + il), shexp_ffn, n_embd);
            let (gsu, dsu) = encode_mat(&mk(shexp_ffn * n_embd, 0.02, 220 + il), shexp_ffn, n_embd);
            add_t(
                format!("blk.{il}.ffn_gate_shexp.weight"),
                vec![n_embd as u64, shexp_ffn as u64],
                gsg,
                dsg,
            );
            add_t(
                format!("blk.{il}.ffn_up_shexp.weight"),
                vec![n_embd as u64, shexp_ffn as u64],
                gsu,
                dsu,
            );
            add_t(
                format!("blk.{il}.ffn_down_shexp.weight"),
                vec![shexp_ffn as u64, n_embd as u64],
                0,
                f32_bytes_mat(&mk(n_embd * shexp_ffn, 0.02, 230 + il)),
            );
            add_t(
                format!("blk.{il}.ffn_gate_inp_shexp.weight"),
                vec![n_embd as u64],
                0,
                f32_bytes_mat(&mk(n_embd, 0.03, 240 + il)),
            );
        }
        // Layer 2 embedded MTP marker so `n_trunk_layers` trims to 2 cleanly
        add_t(
            "blk.2.nextn.eh_proj.weight".into(),
            vec![hc_dim as u64, n_embd as u64],
            0,
            vec![0; hc_dim * n_embd * 4],
        );

        let tensor_refs: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = t_defs
            .into_iter()
            .map(|(idx, dims, gt, data)| (owned_names[idx].as_str(), dims, gt, data))
            .collect();

        let mut str_arch = Vec::new();
        push_str(&mut str_arch, "qwen4exp");
        let kvs = vec![
            ("general.architecture", 8u32, str_arch.clone()),
            ("split.no", 4u32, 0u32.to_le_bytes().to_vec()),
            ("split.count", 4u32, 2u32.to_le_bytes().to_vec()),
            ("qwen4exp.block_count", 4u32, 3u32.to_le_bytes().to_vec()),
            (
                "qwen4exp.nextn_predict_layers",
                4u32,
                1u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.embedding_length",
                4u32,
                (n_embd as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.vocab_size",
                4u32,
                (vocab as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.context_length",
                4u32,
                128u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.head_count",
                4u32,
                (n_heads as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.head_count_kv",
                4u32,
                (n_kv_heads as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.key_length",
                4u32,
                (head_dim as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.rope.dimension_count",
                4u32,
                (rope_dim as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.rope.dimension_sections",
                9u32,
                encode_array_i32(&[6, 5, 5, 0]),
            ),
            (
                "qwen4exp.hyper_connection.count",
                4u32,
                (hc as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.hyper_connection.low_rank",
                4u32,
                (low_rank as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.expert_count",
                4u32,
                (n_experts as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.expert_used_count",
                4u32,
                (expert_used as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.expert_feed_forward_length",
                4u32,
                (exp_ffn as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.expert_shared_feed_forward_length",
                4u32,
                (shexp_ffn as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ssm.conv_kernel",
                4u32,
                (conv_k as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ssm.inner_size",
                4u32,
                (ssm_inner as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ssm.state_size",
                4u32,
                (head_k_dim as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ssm.time_step_rank",
                4u32,
                (num_v_heads as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ssm.group_count",
                4u32,
                (num_k_heads as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.recurrent_layers",
                9u32,
                encode_array_bool(&[true, false]),
            ),
            (
                "qwen4exp.attention.compress_ratios",
                9u32,
                encode_array_i32(&[0, 2]),
            ),
            (
                "qwen4exp.attention.indexer.head_count",
                4u32,
                (idx_h as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.indexer.key_length",
                4u32,
                (idx_d as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.indexer.top_k",
                4u32,
                4u32.to_le_bytes().to_vec(),
            ),
            ("qwen4exp.ple.layers", 9u32, encode_array_i32(&[1])),
            (
                "qwen4exp.embedding_length_per_layer_input",
                4u32,
                (ple_embed_dim as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ple.ngram_size",
                4u32,
                (ple_ngram as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ple.heads_per_ngram",
                4u32,
                (ple_heads_per as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ple.conv_kernel",
                4u32,
                4u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ple.eos_token_id",
                4u32,
                63u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.ple.layer_multipliers",
                9u32,
                encode_array_u64(&[131, 257, 509]),
            ),
            (
                "qwen4exp.ple.head_offsets",
                9u32,
                encode_array_u64(&[0, 8, 16, 24]),
            ),
            (
                "qwen4exp.ple.head_vocab_sizes",
                9u32,
                encode_array_u64(&[8, 8, 8, 8]),
            ),
        ];

        let p1 = dir.join("hybrid-00001-of-00002.gguf");
        write_test_gguf(&p1, &kvs, &tensor_refs);

        let mut ple_iq = Vec::new();
        for r in 0..ple_rows {
            ple_iq.extend_from_slice(&quantize_row_iq4_nl(&mk(ple_embed_dim, 0.03, 500 + r)));
        }
        let p2 = dir.join("hybrid-00002-of-00002.gguf");
        let kvs2 = vec![
            ("general.architecture", 8u32, str_arch),
            ("split.no", 4u32, 1u32.to_le_bytes().to_vec()),
            ("split.count", 4u32, 2u32.to_le_bytes().to_vec()),
        ];
        write_test_gguf(
            &p2,
            &kvs2,
            &[(
                "per_layer_token_embd.weight",
                vec![ple_embed_dim as u64, ple_rows as u64],
                20,
                ple_iq,
            )],
        );

        Arc::new(
            ModelBundle::discover_and_validate(&BundleInputSpec {
                model_inputs: vec![
                    p1.to_string_lossy().into_owned(),
                    p2.to_string_lossy().into_owned(),
                ],
                discover_siblings: false,
                ..BundleInputSpec::default()
            })
            .unwrap(),
        )
    }

    #[test]
    fn hybrid_moe_out_of_core_matches_prefill_vs_decode_and_qsa_sparse_paths() {
        let dir = std::env::temp_dir().join("pnpu_hybrid_moe_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let dir_q4 = dir.join("q4k");
        std::fs::create_dir_all(&dir_q4).unwrap();
        let bundle = build_synthetic_hybrid_moe_bundle(&dir_q4, false, true);
        let cache_cfg = ExpertCacheConfig {
            budget_bytes: 96 * 1024, // Tiny budget forcing active eviction & streaming
            io_threads: 1,
            verify_sidecar_checksums: false,
            enable_prefetch: true,
            decay_interval: 16,
        };
        let model_hybrid = HybridMoeModel::load_from_bundle(
            Arc::clone(&bundle),
            cache_cfg.clone(),
            None,
            OutOfCoreMemoryMode::HybridResidentTrunk,
        )
        .unwrap();
        let model_ooc = HybridMoeModel::load_from_bundle(
            Arc::clone(&bundle),
            cache_cfg,
            None,
            OutOfCoreMemoryMode::FullOutOfCore,
        )
        .unwrap();

        assert!(
            model_ooc.resident_non_expert_bytes() < 64 * 1024,
            "FullOutOfCore held {} non-expert bytes",
            model_ooc.resident_non_expert_bytes()
        );
        assert!(
            model_ooc.resident_non_expert_bytes() < model_hybrid.resident_non_expert_bytes() / 10
        );
        assert!(model_hybrid.resident_non_expert_bytes() > 0);

        // Prompt length 6 exceeds `idx_top_k = 4`, exercising BOTH dense AND QSA sparse selection!
        let prompt = [3usize, 11, 25, 63, 7, 19];

        let mut st_full = model_hybrid.new_state(64, KvCacheDtype::F16).unwrap();
        let mut logits_full = vec![0.0f32; model_hybrid.config.vocab_size];
        assert!(model_hybrid
            .forward_tokens_logits(&prompt, &mut st_full, &mut logits_full, None, None, || {
                false
            })
            .unwrap());

        let mut st_seq = model_hybrid.new_state(64, KvCacheDtype::F16).unwrap();
        let mut logits_seq = vec![0.0f32; model_hybrid.config.vocab_size];
        for &tok in &prompt {
            assert!(model_hybrid
                .forward_tokens_logits(&[tok], &mut st_seq, &mut logits_seq, None, None, || false)
                .unwrap());
        }

        let mut st_ooc = model_ooc.new_state(64, KvCacheDtype::F16).unwrap();
        let mut logits_ooc = vec![0.0f32; model_ooc.config.vocab_size];
        assert!(model_ooc
            .forward_tokens_logits(&prompt, &mut st_ooc, &mut logits_ooc, None, None, || false)
            .unwrap());

        let stats_seq = compute_parity_stats(&logits_full, &logits_seq);
        assert!(
            stats_seq.cosine_similarity > 0.9999 && stats_seq.max_abs_err < 1e-4,
            "full prefill vs sequential decode mismatch cos={} err={}",
            stats_seq.cosine_similarity,
            stats_seq.max_abs_err
        );

        let stats_ooc = compute_parity_stats(&logits_full, &logits_ooc);
        assert!(
            stats_ooc.cosine_similarity > 0.99999 && stats_ooc.max_abs_err < 1e-5,
            "HybridResidentTrunk vs FullOutOfCore mismatch cos={} err={}",
            stats_ooc.cosine_similarity,
            stats_ooc.max_abs_err
        );

        let metrics = model_ooc.cache_metrics();
        assert!(
            metrics.expert_requests >= 4
                && metrics.expert_requests <= (prompt.len() * 2 * 2) as u64,
            "unexpected batched expert request count {}",
            metrics.expert_requests
        );
        assert!(
            metrics.expert_evictions > 0,
            "expected active expert cache evictions"
        );

        // Also build and execute against an aligned `.pnpu-exp` contiguous expert store sidecar.
        let sidecar_path = dir.join("hybrid_test.pnpu-exp");
        crate::expert_store::build_expert_store_sidecar(&bundle, &sidecar_path).unwrap();
        let reader = Arc::new(ExpertStoreReader::open_path(&sidecar_path).unwrap());
        let model_sidecar = HybridMoeModel::load_from_bundle(
            Arc::clone(&bundle),
            ExpertCacheConfig {
                budget_bytes: 96 * 1024,
                io_threads: 1,
                verify_sidecar_checksums: true,
                enable_prefetch: true,
                decay_interval: 16,
            },
            Some(reader),
            OutOfCoreMemoryMode::HybridResidentTrunk,
        )
        .unwrap();
        let mut st_sidecar = model_sidecar.new_state(64, KvCacheDtype::F16).unwrap();
        let mut logits_sidecar = vec![0.0f32; model_sidecar.config.vocab_size];
        assert!(model_sidecar
            .forward_tokens_logits(
                &prompt,
                &mut st_sidecar,
                &mut logits_sidecar,
                None,
                None,
                || false
            )
            .unwrap());
        let stats_sidecar = compute_parity_stats(&logits_full, &logits_sidecar);
        assert!(
            stats_sidecar.max_abs_err < 1e-5,
            "sidecar vs raw bundle mismatch err={}",
            stats_sidecar.max_abs_err
        );

        // Verify independent scalar FP32 reference forward against quantized Q4_K / IQ4_NL / Q8_0 bundle.
        let ref_logits = scalar_reference_hybrid_forward(&model_hybrid, &prompt).unwrap();
        let stats_ref = compute_parity_stats(&ref_logits, &logits_full);
        assert!(
            stats_ref.cosine_similarity > 0.999 && stats_ref.max_abs_err < 0.5,
            "quantized Q4_K vs FP32 reference mismatch cos={} err={}",
            stats_ref.cosine_similarity,
            stats_ref.max_abs_err
        );

        // Verify strict FP32 exact numerical parity against scalar FP32 reference (no activation quantization noise).
        let dir_f32 = dir.join("f32");
        std::fs::create_dir_all(&dir_f32).unwrap();
        let bundle_f32 = build_synthetic_hybrid_moe_bundle(&dir_f32, true, false);
        let model_f32 = HybridMoeModel::load_from_bundle(
            Arc::clone(&bundle_f32),
            ExpertCacheConfig {
                budget_bytes: 256 * 1024,
                io_threads: 1,
                verify_sidecar_checksums: false,
                enable_prefetch: true,
                decay_interval: 16,
            },
            None,
            OutOfCoreMemoryMode::HybridResidentTrunk,
        )
        .unwrap();
        let mut st_f32 = model_f32.new_state(64, KvCacheDtype::F16).unwrap();
        let mut logits_f32 = vec![0.0f32; model_f32.config.vocab_size];
        assert!(model_f32
            .forward_tokens_logits(&prompt, &mut st_f32, &mut logits_f32, None, None, || false)
            .unwrap());
        let ref_f32 = scalar_reference_hybrid_forward(&model_f32, &prompt).unwrap();
        let stats_exact = compute_parity_stats(&ref_f32, &logits_f32);
        assert!(
            stats_exact.cosine_similarity > 0.99999 && stats_exact.max_abs_err < 1e-2,
            "exact F32 reference vs HybridMoeModel mismatch cos={} err={}",
            stats_exact.cosine_similarity,
            stats_exact.max_abs_err
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hybrid_moe_batch_outputs_and_snapshot_restore_match_sequential() {
        let dir = std::env::temp_dir().join("pnpu_hybrid_moe_snap_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let bundle = build_synthetic_hybrid_moe_bundle(&dir, true, false);
        let model = HybridMoeModel::load_from_bundle(
            Arc::clone(&bundle),
            ExpertCacheConfig {
                budget_bytes: 256 * 1024,
                io_threads: 1,
                verify_sidecar_checksums: false,
                enable_prefetch: false,
                decay_interval: 16,
            },
            None,
            OutOfCoreMemoryMode::HybridResidentTrunk,
        )
        .unwrap();

        let prompt = [3usize, 11, 25, 63, 7, 19];
        let v = model.config.vocab_size;
        let hc_dim = model.config.hc * model.config.n_embd;

        // Batch output must match per-step sequential decoding for every token position.
        let mut st_batch = model.new_state(64, KvCacheDtype::F16).unwrap();
        let mut batch_logits = vec![0.0f32; prompt.len() * v];
        let mut batch_hc = vec![0.0f32; prompt.len() * hc_dim];
        assert!(model
            .forward_tokens_batch_outputs(
                &prompt,
                None,
                None,
                &mut st_batch,
                &mut batch_logits,
                Some(&mut batch_hc),
                None,
                None,
                || false,
            )
            .unwrap());

        let mut st_seq = model.new_state(64, KvCacheDtype::F16).unwrap();
        let mut step_logits = vec![0.0f32; v];
        let mut step_hc = vec![0.0f32; hc_dim];
        for (idx, &tok) in prompt.iter().enumerate() {
            assert!(model
                .forward_tokens_with_hc_tail(
                    &[tok],
                    None,
                    None,
                    &mut st_seq,
                    &mut step_logits,
                    Some(&mut step_hc),
                    None,
                    None,
                    || false,
                )
                .unwrap());
            let sl = &batch_logits[idx * v..(idx + 1) * v];
            let stats = compute_parity_stats(&step_logits, sl);
            assert!(
                stats.cosine_similarity > 0.9999 && stats.max_abs_err < 1e-4,
                "batch token {idx} logits mismatch cos={} err={}",
                stats.cosine_similarity,
                stats.max_abs_err
            );
            let sh = &batch_hc[idx * hc_dim..(idx + 1) * hc_dim];
            let hc_stats = compute_parity_stats(&step_hc, sh);
            assert!(
                hc_stats.cosine_similarity > 0.9999 && hc_stats.max_abs_err < 1e-4,
                "batch token {idx} hc mismatch cos={} err={}",
                hc_stats.cosine_similarity,
                hc_stats.max_abs_err
            );
        }

        // Snapshot -> diverge on wrong speculative path -> restore -> verify exact continuation.
        let snap = st_seq.snapshot();
        let mut throwaway_logits = vec![0.0f32; 2 * v];
        assert!(model
            .forward_tokens_batch_outputs(
                &[42, 17],
                None,
                None,
                &mut st_seq,
                &mut throwaway_logits,
                None,
                None,
                None,
                || false,
            )
            .unwrap());
        assert_eq!(st_seq.seq_len, prompt.len() + 2);

        st_seq.restore(&snap).unwrap();
        assert_eq!(st_seq.seq_len, prompt.len());

        let mut after_restore = vec![0.0f32; v];
        let mut from_clean = vec![0.0f32; v];
        assert!(model
            .forward_tokens_logits(&[5], &mut st_seq, &mut after_restore, None, None, || false)
            .unwrap());
        assert!(model
            .forward_tokens_logits(&[5], &mut st_batch, &mut from_clean, None, None, || false)
            .unwrap());
        let r_stats = compute_parity_stats(&from_clean, &after_restore);
        assert!(
            r_stats.cosine_similarity > 0.99999 && r_stats.max_abs_err < 1e-5,
            "snapshot/restore drifted cos={} err={}",
            r_stats.cosine_similarity,
            r_stats.max_abs_err
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Completely independent pure-FP32 scalar reference evaluator over dequantized bundle tensors
    /// verifying HC, Layer-1 Engram IQ4_NL conv, Gated DeltaNet, QSA sparse attention, and MoE.
    fn scalar_reference_hybrid_forward(
        model: &HybridMoeModel,
        prompt: &[usize],
    ) -> Result<Vec<f32>, OutOfCoreError> {
        use crate::engram::compute_ple_row_indices;
        use crate::kernels::dequantize_row_to_f32;
        use crate::ops::{rmsnorm_scalar, silu_f32, softmax_inplace, softplus_f32};

        let cfg = &model.config;
        let d = cfg.n_embd;
        let hc = cfg.hc;
        let hc_dim = hc * d;
        let eps = cfg.rms_norm_eps;

        let matmul_ref = |w: &BundleWeight, x: &[f32]| -> Result<Vec<f32>, OutOfCoreError> {
            let wf = w.to_f32_ref()?;
            let rows = w.rows();
            let cols = w.cols();
            let mut y = vec![0.0f32; rows];
            for r in 0..rows {
                y[r] = f32_dot_row(&wf[r * cols..(r + 1) * cols], x);
            }
            Ok(y)
        };

        let hc_mix_ref =
            |mix: &HcMixWeights, rh: &[f32]| -> Result<(Vec<f32>, Vec<f32>), OutOfCoreError> {
                let mut xn = vec![0.0f32; hc_dim];
                for c in 0..hc {
                    rmsnorm_scalar(
                        &rh[c * d..(c + 1) * d],
                        &mix.norm[c * d..(c + 1) * d],
                        eps,
                        &mut xn[c * d..(c + 1) * d],
                    );
                }
                let down = matmul_ref(&mix.down_inject, &xn)?;
                let inv_hc = 1.0f32 / (hc as f32);
                let lo: Vec<f32> = down[..mix.low_rank]
                    .iter()
                    .map(|v| silu_f32(*v * inv_hc))
                    .collect();
                let inj: Vec<f32> = if mix.has_inject {
                    down[mix.low_rank..].iter().map(|v| *v * inv_hc).collect()
                } else {
                    Vec::new()
                };
                let g = matmul_ref(&mix.up, &lo)?;
                let mut cur = vec![0.0f32; d];
                for c in 0..hc {
                    for i in 0..d {
                        cur[i] += xn[c * d + i] * sigmoid_f32(g[c * d + i]) * inv_hc;
                    }
                }
                Ok((cur, inj))
            };

        let tok_loc = model.bundle.tensor("token_embd.weight").unwrap();
        let tok_raw = model.bundle.read_tensor_alloc("token_embd.weight")?;
        let tok_rb = tok_loc.quant_type.tensor_nbytes(d as u64).unwrap() as usize;

        let mut res_seqs = Vec::with_capacity(prompt.len());
        for &tid in prompt {
            let mut row = vec![0.0f32; d];
            dequantize_row_to_f32(
                tok_loc.quant_type,
                &tok_raw[tid * tok_rb..(tid + 1) * tok_rb],
                d,
                &mut row,
            )?;
            let mut rh = vec![0.0f32; hc_dim];
            for c in 0..hc {
                rh[c * d..(c + 1) * d].copy_from_slice(&row);
            }
            res_seqs.push(rh);
        }

        let hist_opt: Vec<Option<u64>> = prompt.iter().map(|&t| Some(t as u64)).collect();
        let ple_loc = model.bundle.tensor("per_layer_token_embd.weight");
        let ple_raw = if ple_loc.is_some() {
            Some(
                model
                    .bundle
                    .read_tensor_alloc("per_layer_token_embd.weight")?,
            )
        } else {
            None
        };

        for (il, layer) in model.layers.iter().enumerate() {
            if let (Some(ew), Some(ecfg), Some(p_loc), Some(ref p_raw)) = (
                layer.engram.as_ref(),
                cfg.engram_cfg.as_ref(),
                ple_loc,
                &ple_raw,
            ) {
                let pe_d = ecfg.embed_dim;
                let pe_rb = p_loc.quant_type.tensor_nbytes(pe_d as u64).unwrap() as usize;
                let kern = ecfg.conv_kernel;
                let dil = ecfg.ngram_size;
                let mut norm_seq: Vec<Vec<f32>> = Vec::with_capacity(prompt.len());
                let mut gated_seq: Vec<Vec<f32>> = Vec::with_capacity(prompt.len());
                for (t, res_row) in res_seqs.iter().enumerate().take(prompt.len()) {
                    let idxs = compute_ple_row_indices(ecfg, &hist_opt, t)?;
                    let mut emb = vec![0.0f32; idxs.len() * pe_d];
                    for (hi, &ri) in idxs.iter().enumerate() {
                        dequantize_row_to_f32(
                            p_loc.quant_type,
                            &p_raw[ri * pe_rb..(ri + 1) * pe_rb],
                            pe_d,
                            &mut emb[hi * pe_d..(hi + 1) * pe_d],
                        )?;
                    }
                    let key = matmul_ref(&ew.ple_key, &emb)?;
                    let val = matmul_ref(&ew.ple_value, &emb)?;
                    let mut gated = vec![0.0f32; hc_dim];
                    let mut norm_c = vec![0.0f32; hc_dim];
                    for c in 0..hc {
                        let mut kn = vec![0.0f32; d];
                        let mut qn = vec![0.0f32; d];
                        rmsnorm_scalar(
                            &key[c * d..(c + 1) * d],
                            &ew.ple_norm_key[c * d..(c + 1) * d],
                            eps,
                            &mut kn,
                        );
                        rmsnorm_scalar(
                            &res_row[c * d..(c + 1) * d],
                            &ew.ple_norm_query[c * d..(c + 1) * d],
                            eps,
                            &mut qn,
                        );
                        let s = f32_dot_row(&kn, &qn) / (d as f32).sqrt();
                        let g = sigmoid_f32(s.signum() * s.abs().max(1e-6).sqrt());
                        for i in 0..d {
                            gated[c * d + i] = val[i] * g;
                        }
                        rmsnorm_scalar(
                            &gated[c * d..(c + 1) * d],
                            &ew.ple_norm_conv[c * d..(c + 1) * d],
                            eps,
                            &mut norm_c[c * d..(c + 1) * d],
                        );
                    }
                    norm_seq.push(norm_c);
                    gated_seq.push(gated);
                }
                for t in 0..prompt.len() {
                    for ch in 0..hc_dim {
                        let mut acc = 0.0f32;
                        for k in 0..kern {
                            let back = (kern - 1 - k) * dil;
                            let x = if t >= back {
                                norm_seq[t - back][ch]
                            } else {
                                0.0
                            };
                            acc += ew.ple_conv1d[ch * kern + k] * x;
                        }
                        res_seqs[t][ch] += gated_seq[t][ch] + silu_f32(acc);
                    }
                }
            }

            // Attention
            let mut inj_attn = Vec::with_capacity(prompt.len());
            let mut cur_seq = Vec::with_capacity(prompt.len());
            for res_row in res_seqs.iter().take(prompt.len()) {
                let (c, inj) = hc_mix_ref(&layer.hc_attn, res_row)?;
                cur_seq.push(c);
                inj_attn.push(inj);
            }
            let attn_out_seq: Vec<Vec<f32>> = match &layer.attn {
                AttentionVariant::Linear(lin) => {
                    let ssm = lin.cfg;
                    let conv_ch = ssm.conv_channels();
                    let val_dim = ssm.value_dim();
                    let mut raw_qkv = Vec::new();
                    let mut states =
                        vec![0.0f32; ssm.num_v_heads * ssm.head_v_dim * ssm.head_k_dim];
                    let mut outs = Vec::with_capacity(prompt.len());
                    for t in 0..prompt.len() {
                        let (qkv, z) = match &lin.qkv_gate {
                            crate::linear_attn::QkvGateProj::Combined(w) => {
                                let full = matmul_ref(w, &cur_seq[t])?;
                                (full[..conv_ch].to_vec(), full[conv_ch..].to_vec())
                            }
                            _ => unreachable!(),
                        };
                        let (beta_v, alpha_v) = match &lin.ba {
                            crate::linear_attn::BetaAlphaProj::Combined(w) => {
                                let ba = matmul_ref(w, &cur_seq[t])?;
                                (
                                    ba[..ssm.num_v_heads].to_vec(),
                                    ba[ssm.num_v_heads..].to_vec(),
                                )
                            }
                            _ => unreachable!(),
                        };
                        raw_qkv.push(qkv);
                        let mut conv = vec![0.0f32; conv_ch];
                        for ch in 0..conv_ch {
                            let mut a = 0.0f32;
                            for k in 0..ssm.conv_kernel {
                                let back = ssm.conv_kernel - 1 - k;
                                let x = if t >= back {
                                    raw_qkv[t - back][ch]
                                } else {
                                    0.0
                                };
                                a += lin.ssm_conv1d[ch * ssm.conv_kernel + k] * x;
                            }
                            conv[ch] = silu_f32(a);
                        }
                        let mut q = conv[..ssm.key_dim()].to_vec();
                        let mut k = conv[ssm.key_dim()..2 * ssm.key_dim()].to_vec();
                        let v = &conv[2 * ssm.key_dim()..];
                        for h in 0..ssm.num_k_heads {
                            let qh = &mut q[h * ssm.head_k_dim..(h + 1) * ssm.head_k_dim];
                            let invq = 1.0
                                / (qh.iter().map(|x| x * x).sum::<f32>() + ssm.rms_norm_eps).sqrt();
                            qh.iter_mut().for_each(|x| *x *= invq);
                            let kh = &mut k[h * ssm.head_k_dim..(h + 1) * ssm.head_k_dim];
                            let invk = 1.0
                                / (kh.iter().map(|x| x * x).sum::<f32>() + ssm.rms_norm_eps).sqrt();
                            kh.iter_mut().for_each(|x| *x *= invk);
                        }
                        let mut raw_o = vec![0.0f32; val_dim];
                        let q_scale = 1.0 / (ssm.head_k_dim as f32).sqrt();
                        let hs = ssm.head_v_dim * ssm.head_k_dim;
                        for hv in 0..ssm.num_v_heads {
                            let hqk = hv % ssm.num_k_heads;
                            let dec = (softplus_f32(alpha_v[hv] + lin.ssm_dt_bias[hv])
                                * lin.ssm_a[hv])
                                .exp();
                            let b = sigmoid_f32(beta_v[hv]);
                            let sh = &mut states[hv * hs..(hv + 1) * hs];
                            for j in 0..ssm.head_v_dim {
                                let col = &mut sh[j * ssm.head_k_dim..(j + 1) * ssm.head_k_dim];
                                col.iter_mut().for_each(|x| *x *= dec);
                                let kv = f32_dot_row(
                                    col,
                                    &k[hqk * ssm.head_k_dim..(hqk + 1) * ssm.head_k_dim],
                                );
                                let del = (v[hv * ssm.head_v_dim + j] - kv) * b;
                                for i in 0..ssm.head_k_dim {
                                    col[i] += k[hqk * ssm.head_k_dim + i] * del;
                                }
                                raw_o[hv * ssm.head_v_dim + j] = f32_dot_row(
                                    col,
                                    &q[hqk * ssm.head_k_dim..(hqk + 1) * ssm.head_k_dim],
                                ) * q_scale;
                            }
                        }
                        let mut gated_o = vec![0.0f32; val_dim];
                        for hv in 0..ssm.num_v_heads {
                            let s0 = hv * ssm.head_v_dim;
                            rmsnorm_scalar(
                                &raw_o[s0..s0 + ssm.head_v_dim],
                                &lin.ssm_norm,
                                ssm.rms_norm_eps,
                                &mut gated_o[s0..s0 + ssm.head_v_dim],
                            );
                            for i in 0..ssm.head_v_dim {
                                gated_o[s0 + i] *= sigmoid_f32(z[s0 + i]);
                            }
                        }
                        outs.push(matmul_ref(&lin.ssm_out, &gated_o)?);
                    }
                    outs
                }
                AttentionVariant::Full(full) => {
                    let hd = full.head_dim;
                    let mut ks = Vec::new();
                    let mut vs = Vec::new();
                    let mut qs = Vec::new();
                    let mut gs = Vec::new();
                    let mut idx_ks = Vec::new();
                    let mut idx_qs = Vec::new();
                    for (t, cur_t) in cur_seq.iter().enumerate().take(prompt.len()) {
                        let qf = matmul_ref(&full.wq_gated, cur_t)?;
                        let mut qt = vec![0.0f32; full.n_heads * hd];
                        let mut gt = vec![0.0f32; full.n_heads * hd];
                        for h in 0..full.n_heads {
                            let mut tmp = vec![0.0f32; hd];
                            rmsnorm_scalar(
                                &qf[h * 2 * hd..h * 2 * hd + hd],
                                &full.q_norm,
                                eps,
                                &mut tmp,
                            );
                            qt[h * hd..(h + 1) * hd].copy_from_slice(&tmp);
                            gt[h * hd..(h + 1) * hd]
                                .copy_from_slice(&qf[h * 2 * hd + hd..(h + 1) * 2 * hd]);
                        }
                        rope_imrope_apply_batch(
                            &mut qt,
                            1,
                            full.n_heads,
                            hd,
                            cfg.rope_dim,
                            &[[t; 4]],
                            cfg.rope_sections,
                            cfg.rope_freq_base,
                        )?;
                        let mut kt = matmul_ref(&full.wk, cur_t)?;
                        for kvh in 0..full.n_kv_heads {
                            let s0 = kvh * hd;
                            let copy = kt[s0..s0 + hd].to_vec();
                            rmsnorm_scalar(&copy, &full.k_norm, eps, &mut kt[s0..s0 + hd]);
                        }
                        rope_imrope_apply_batch(
                            &mut kt,
                            1,
                            full.n_kv_heads,
                            hd,
                            cfg.rope_dim,
                            &[[t; 4]],
                            cfg.rope_sections,
                            cfg.rope_freq_base,
                        )?;
                        ks.push(kt);
                        vs.push(matmul_ref(&full.wv, cur_t)?);
                        qs.push(qt);
                        gs.push(gt);
                        if let Some(ref ix) = full.indexer {
                            idx_ks.push(matmul_ref(&ix.k_proj, cur_t)?);
                            let mut iq = matmul_ref(&ix.q_proj, cur_t)?;
                            for h in 0..ix.idx_n_head {
                                let s0 = h * ix.idx_head_dim;
                                let copy = iq[s0..s0 + ix.idx_head_dim].to_vec();
                                rmsnorm_scalar(
                                    &copy,
                                    &ix.q_norm,
                                    eps,
                                    &mut iq[s0..s0 + ix.idx_head_dim],
                                );
                            }
                            rope_imrope_apply_batch(
                                &mut iq,
                                1,
                                ix.idx_n_head,
                                ix.idx_head_dim,
                                cfg.rope_dim.min(ix.idx_head_dim),
                                &[[t; 4]],
                                cfg.rope_sections,
                                cfg.rope_freq_base,
                            )?;
                            idx_qs.push(iq);
                        }
                    }
                    let mut outs = Vec::with_capacity(prompt.len());
                    let scale = 1.0f32 / (hd as f32).sqrt();
                    let grp = full.n_heads / full.n_kv_heads;
                    for t in 0..prompt.len() {
                        let cells: Vec<usize> = if let Some(ref ix) = full.indexer {
                            let kp = ix.compress_ratio;
                            let n_blk = (t + 1) / kp;
                            let top_b = (cfg.idx_top_k / kp).max(1);
                            if n_blk <= top_b {
                                (0..=t).collect()
                            } else {
                                let isc = 1.0f32 / (ix.idx_head_dim as f32).sqrt();
                                let mut bs = Vec::new();
                                for b in 0..n_blk {
                                    let mut mean_k = vec![0.0f32; ix.idx_head_dim];
                                    for o in 0..kp {
                                        for i in 0..ix.idx_head_dim {
                                            mean_k[i] += idx_ks[b * kp + o][i] / (kp as f32);
                                        }
                                    }
                                    let mut pk = vec![0.0f32; ix.idx_head_dim];
                                    rmsnorm_scalar(&mean_k, &ix.k_norm, eps, &mut pk);
                                    rope_imrope_apply_batch(
                                        &mut pk,
                                        1,
                                        1,
                                        ix.idx_head_dim,
                                        cfg.rope_dim.min(ix.idx_head_dim),
                                        &[[b * kp; 4]],
                                        cfg.rope_sections,
                                        cfg.rope_freq_base,
                                    )?;
                                    let mut sc = 0.0f32;
                                    for h in 0..ix.idx_n_head {
                                        let dp = f32_dot_row(
                                            &idx_qs[t]
                                                [h * ix.idx_head_dim..(h + 1) * ix.idx_head_dim],
                                            &pk,
                                        );
                                        if dp > 0.0 {
                                            sc += dp * isc;
                                        }
                                    }
                                    bs.push((b, sc));
                                }
                                bs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                                bs.truncate(top_b);
                                let mut sel = Vec::new();
                                for (b, _) in bs {
                                    for o in 0..kp {
                                        sel.push(b * kp + o);
                                    }
                                }
                                for tail in n_blk * kp..=t {
                                    sel.push(tail);
                                }
                                sel.sort_unstable();
                                sel
                            }
                        } else {
                            (0..=t).collect()
                        };
                        let mut mha = vec![0.0f32; full.n_heads * hd];
                        for h in 0..full.n_heads {
                            let kvh = h / grp;
                            let qh = &qs[t][h * hd..(h + 1) * hd];
                            let mut scores: Vec<f32> = cells
                                .iter()
                                .map(|&c| f32_dot_row(qh, &ks[c][kvh * hd..(kvh + 1) * hd]) * scale)
                                .collect();
                            softmax_inplace(&mut scores);
                            for (&c, &w) in cells.iter().zip(scores.iter()) {
                                for i in 0..hd {
                                    mha[h * hd + i] += w * vs[c][kvh * hd + i];
                                }
                            }
                        }
                        for i in 0..mha.len() {
                            mha[i] *= sigmoid_f32(gs[t][i]);
                        }
                        outs.push(matmul_ref(&full.wo, &mha)?);
                    }
                    outs
                }
            };
            for t in 0..prompt.len() {
                for c in 0..hc {
                    let w = 2.0 * sigmoid_f32(inj_attn[t][c]);
                    for i in 0..d {
                        res_seqs[t][c * d + i] += w * attn_out_seq[t][i];
                    }
                }
            }

            // MoE FFN
            let ge_loc = model
                .bundle
                .tensor(&format!("blk.{il}.ffn_gate_exps.weight"))
                .unwrap();
            let ue_loc = model
                .bundle
                .tensor(&format!("blk.{il}.ffn_up_exps.weight"))
                .unwrap();
            let de_loc = model
                .bundle
                .tensor(&format!("blk.{il}.ffn_down_exps.weight"))
                .unwrap();
            let ge_raw = model
                .bundle
                .read_tensor_alloc(&format!("blk.{il}.ffn_gate_exps.weight"))?;
            let ue_raw = model
                .bundle
                .read_tensor_alloc(&format!("blk.{il}.ffn_up_exps.weight"))?;
            let de_raw = model
                .bundle
                .read_tensor_alloc(&format!("blk.{il}.ffn_down_exps.weight"))?;
            let g_rb = ge_loc.quant_type.tensor_nbytes(d as u64).unwrap() as usize;
            let u_rb = ue_loc.quant_type.tensor_nbytes(d as u64).unwrap() as usize;
            let d_rb = de_loc
                .quant_type
                .tensor_nbytes(layer.moe.expert_ffn_dim as u64)
                .unwrap() as usize;

            for res_row in res_seqs.iter_mut().take(prompt.len()) {
                let (cur_f, inj_f) = hc_mix_ref(&layer.hc_ffn, res_row)?;
                let mut rl = matmul_ref(&layer.moe.router_gate_inp, &cur_f)?;
                softmax_inplace(&mut rl);
                let mut rk: Vec<(usize, f32)> = rl.into_iter().enumerate().collect();
                rk.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                rk.truncate(layer.moe.n_expert_used);
                let sw: f32 = rk.iter().map(|x| x.1).sum::<f32>().max(6.103_515_6e-5);
                let mut ffn_out = vec![0.0f32; d];
                let fd = layer.moe.expert_ffn_dim;
                for (eid, w) in rk {
                    let wn = w / sw;
                    let mut h = vec![0.0f32; fd];
                    let mut gr = vec![0.0f32; d];
                    let mut ur = vec![0.0f32; d];
                    for (r, h_r) in h.iter_mut().enumerate().take(fd) {
                        let goff = (eid * fd + r) * g_rb;
                        let uoff = (eid * fd + r) * u_rb;
                        dequantize_row_to_f32(
                            ge_loc.quant_type,
                            &ge_raw[goff..goff + g_rb],
                            d,
                            &mut gr,
                        )?;
                        dequantize_row_to_f32(
                            ue_loc.quant_type,
                            &ue_raw[uoff..uoff + u_rb],
                            d,
                            &mut ur,
                        )?;
                        *h_r = silu_f32(f32_dot_row(&gr, &cur_f)) * f32_dot_row(&ur, &cur_f);
                    }
                    let mut dr = vec![0.0f32; fd];
                    for (j, out_j) in ffn_out.iter_mut().enumerate().take(d) {
                        let doff = (eid * d + j) * d_rb;
                        dequantize_row_to_f32(
                            de_loc.quant_type,
                            &de_raw[doff..doff + d_rb],
                            fd,
                            &mut dr,
                        )?;
                        *out_j += wn * f32_dot_row(&dr, &h);
                    }
                }
                if let Some(ref sh) = layer.moe.shared_expert {
                    let sg = matmul_ref(&sh.gate, &cur_f)?;
                    let su = matmul_ref(&sh.up, &cur_f)?;
                    let sh_h: Vec<f32> = sg
                        .iter()
                        .zip(su.iter())
                        .map(|(&a, &b)| silu_f32(a) * b)
                        .collect();
                    let sd = matmul_ref(&sh.down, &sh_h)?;
                    let sw_g = sigmoid_f32(f32_dot_row(&sh.gate_inp, &cur_f));
                    for j in 0..d {
                        ffn_out[j] += sw_g * sd[j];
                    }
                }
                for c in 0..hc {
                    let w = 2.0 * sigmoid_f32(inj_f[c]);
                    for i in 0..d {
                        res_row[c * d + i] += w * ffn_out[i];
                    }
                }
            }
        }

        let (head_cur, _) = hc_mix_ref(&model.head_mix, res_seqs.last().unwrap())?;
        matmul_ref(&model.output_weight, &head_cur)
    }
}
