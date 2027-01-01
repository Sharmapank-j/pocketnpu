//! Unified Llama and Qwen2/2.5 Transformer forward pass (`M=1` decode & `M>=1` prefill).
//!
//! Zero-copy weight views bind directly to `MappedGgufFile` (and optional `.pnpu-pack`
//! SIMD-repacked weights) while fixed `TransformerScratch` buffers eliminate per-token heap churn.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;

use crate::gguf::{GgufError, RopeStyle, TransformerConfig};
use crate::kernels::{
    compute_parity_stats, dequantize_row_to_f32, quantize_row_to_gguf_q4_k,
    quantize_row_to_gguf_q5_k, quantize_row_to_gguf_q6_k, quantize_row_to_gguf_q8_0,
    quantized_gemm_batch_decode_fused, quantized_gemm_batch_shared, ActivationScratch,
    DecodeActivation, FusedProjection, KernelError,
};
use crate::kv_cache::{KvCache, KvCacheError};
use crate::loader::{LoaderError, MappedGgufFile, MemoryGatePolicy};
use crate::memory::KvCacheDtype;
use crate::ops::{
    add_assign, add_assign_pool, decode_vec_to_f32, embed_lookup_row, rmsnorm_into, rmsnorm_scalar,
    rope_apply_ext_batch, silu_mul_inplace, silu_mul_inplace_pool, softmax_inplace,
};
use crate::pack::{
    build_pnpu_pack_sidecar, runtime_host_isa_flags, MappedPnpuPack, PackError, PackLayoutKind,
};
use crate::pool::ClusterPool;
use crate::quant::QuantType;
use pocketnpu_hw::cpu::ArmIsaFeatures;
use pocketnpu_hw::memory::MemoryProfile;

mod precise;

const DEFAULT_GGUF_ALIGNMENT: usize = 32;

/// Descriptor for one projection sharing an activation matrix inside a batched GEMM group.
#[derive(Clone, Copy)]
pub struct GemmProjection<'a> {
    pub quant: QuantType,
    pub weights_raw: &'a [u8],
    pub rows: usize,
    pub cols: usize,
}

/// Optional hardware-accelerated GEMM backend (e.g. Vulkan compute) for `M > 1` prefill.
pub trait PrefillGemmBackend {
    /// Attempt to compute `out_m[M, N] = act_f32_m[M, K] * W^T[N, K]`.
    /// Returning `None` falls back cleanly to CPU `ClusterPool` execution.
    #[allow(clippy::too_many_arguments)]
    fn try_gemm(
        &mut self,
        quant: QuantType,
        weights_raw: &[u8],
        rows: usize,
        cols: usize,
        act_f32_m: &[f32],
        m_rows: usize,
        out_m: &mut [f32],
    ) -> Option<()>;

    /// Attempt to compute 1..=3 projections sharing `act_f32_m[M, K]` in a single backend launch.
    /// Defaults to calling `try_gemm` sequentially for backward compatibility.
    fn try_gemm_group(
        &mut self,
        projections: &[GemmProjection<'_>],
        act_f32_m: &[f32],
        m_rows: usize,
        outs: &mut [&mut [f32]],
    ) -> Option<()> {
        if projections.len() != outs.len() {
            return None;
        }
        for (p, out) in projections.iter().zip(outs.iter_mut()) {
            self.try_gemm(
                p.quant,
                p.weights_raw,
                p.rows,
                p.cols,
                act_f32_m,
                m_rows,
                out,
            )?;
        }
        Some(())
    }
}

/// Errors raised while binding GGUF tensors or running Transformer forward passes.
#[derive(Debug)]
pub enum TransformerError {
    Gguf(GgufError),
    Loader(LoaderError),
    Kernel(KernelError),
    KvCache(KvCacheError),
    Pack(PackError),
    MissingTensor(String),
    ShapeMismatch {
        tensor: String,
        expected: String,
        actual: String,
    },
}

impl From<GgufError> for TransformerError {
    fn from(e: GgufError) -> Self {
        Self::Gguf(e)
    }
}

impl From<LoaderError> for TransformerError {
    fn from(e: LoaderError) -> Self {
        Self::Loader(e)
    }
}

impl From<KernelError> for TransformerError {
    fn from(e: KernelError) -> Self {
        Self::Kernel(e)
    }
}

impl From<KvCacheError> for TransformerError {
    fn from(e: KvCacheError) -> Self {
        Self::KvCache(e)
    }
}

impl From<PackError> for TransformerError {
    fn from(e: PackError) -> Self {
        Self::Pack(e)
    }
}

impl std::fmt::Display for TransformerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gguf(e) => write!(f, "GGUF metadata error: {e}"),
            Self::Loader(e) => write!(f, "loader error: {e}"),
            Self::Kernel(e) => write!(f, "kernel error: {e}"),
            Self::KvCache(e) => write!(f, "KV cache error: {e}"),
            Self::Pack(e) => write!(f, "pack error: {e}"),
            Self::MissingTensor(name) => write!(f, "missing required GGUF tensor '{name}'"),
            Self::ShapeMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "tensor '{tensor}' shape mismatch: expected {expected}, got {actual}"
            ),
        }
    }
}

impl std::error::Error for TransformerError {}

struct PackedWeightView<'a> {
    row_stride: usize,
    payload: &'a [u8],
}

// Owned tiles are movable across turns of the same mapped model. Never
// retain a pointer into the mapping or clone a matrix-sized allocation.
#[cfg(target_arch = "aarch64")]
pub(crate) struct DecodeTiles(Vec<Option<crate::kernels::stripes::Stripes>>);

struct LinearWeight<'a> {
    precise_q8: bool,
    #[cfg(target_arch = "aarch64")]
    stripes: std::sync::OnceLock<crate::kernels::stripes::Stripes>,
    #[cfg(target_arch = "aarch64")]
    mapped_stripes: Option<crate::kernels::stripes::StripesRef<'a>>,
    quant: QuantType,
    raw_bytes: &'a [u8],
    rows: usize,
    cols: usize,
    packed: Option<PackedWeightView<'a>>,
}

impl<'a> LinearWeight<'a> {
    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn active_stripes(&self) -> Option<crate::kernels::stripes::StripesRef<'_>> {
        self.mapped_stripes
            .or_else(|| self.stripes.get().map(|s| s.as_ref()))
    }

    #[inline]
    fn is_pack_bound(&self) -> bool {
        #[cfg(target_arch = "aarch64")]
        if self.mapped_stripes.is_some() {
            return true;
        }
        self.packed.is_some()
    }

    fn bind(
        gguf: &'a MappedGgufFile,
        pack: Option<&'a MappedPnpuPack>,
        name: &str,
        expected_rows: usize,
        expected_cols: usize,
    ) -> Result<Self, TransformerError> {
        let desc = gguf
            .meta()
            .tensor(name)
            .ok_or_else(|| TransformerError::MissingTensor(name.to_string()))?;
        let view = gguf.weight_view(name)?;
        if desc.dims.len() != 2
            || desc.dims[0] as usize != expected_cols
            || desc.dims[1] as usize != expected_rows
        {
            return Err(TransformerError::ShapeMismatch {
                tensor: name.to_string(),
                expected: format!("[cols={expected_cols}, rows={expected_rows}]"),
                actual: format!("{:?}", desc.dims),
            });
        }
        let mut packed = None;
        #[cfg(target_arch = "aarch64")]
        let mut mapped_stripes = None;
        if let Some(p) = pack {
            if let Ok((pdesc, payload)) = p.tensor_bytes(name) {
                if pdesc.rows == expected_rows
                    && pdesc.cols == expected_cols
                    && pdesc.quant_type == view.quant_type
                {
                    match (pdesc.layout, pdesc.quant_type) {
                        (PackLayoutKind::Contiguous, _) => {
                            packed = Some(PackedWeightView {
                                row_stride: pdesc.row_stride,
                                payload,
                            });
                        }
                        #[cfg(target_arch = "aarch64")]
                        (PackLayoutKind::Arm64StripeQ5, QuantType::Q5_K) => {
                            mapped_stripes = crate::kernels::stripes::StripesRef::from_q5_bytes(
                                payload,
                                expected_rows,
                                expected_cols,
                            );
                        }
                        #[cfg(target_arch = "aarch64")]
                        (PackLayoutKind::Arm64StripeQ6, QuantType::Q6_K) => {
                            mapped_stripes = crate::kernels::stripes::StripesRef::from_q6_bytes(
                                payload,
                                expected_rows,
                                expected_cols,
                            );
                        }
                        _ => {}
                    }
                }
            }
        }
        Ok(Self {
            #[cfg(target_arch = "aarch64")]
            stripes: Default::default(),
            #[cfg(target_arch = "aarch64")]
            mapped_stripes,
            precise_q8: false,
            quant: view.quant_type,
            raw_bytes: view.bytes,
            rows: expected_rows,
            cols: expected_cols,
            packed,
        })
    }

    fn forward_q8_f32(
        &self,
        x: &[f32],
        tokens: usize,
        out: &mut [f32],
        pool: Option<&ClusterPool>,
    ) -> Result<(), TransformerError> {
        precise::project(&[self], &mut [out], x, tokens, pool)
    }

    fn as_fused<'s>(&'s self, out_m: &'s mut [f32]) -> FusedProjection<'s> {
        FusedProjection {
            quant: self.quant,
            weights_raw: self.raw_bytes,
            packed_payload: self.packed.as_ref().map(|p| p.payload),
            packed_stride: self.packed.as_ref().map_or(0, |p| p.row_stride),
            rows: self.rows,
            out_m,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward<B: PrefillGemmBackend + ?Sized>(
        &self,
        act_m: &[f32],
        m_rows: usize,
        out_m: &mut [f32],
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
        backend: Option<&mut B>,
    ) -> Result<(), TransformerError> {
        let mut scratch = ActivationScratch::default();
        self.forward_with_scratch(
            act_m,
            m_rows,
            out_m,
            &mut scratch,
            pool,
            core_weights,
            backend,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_scratch<B: PrefillGemmBackend + ?Sized>(
        &self,
        act_m: &[f32],
        m_rows: usize,
        out_m: &mut [f32],
        act_scratch: &mut ActivationScratch,
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
        backend: Option<&mut B>,
    ) -> Result<(), TransformerError> {
        let stage = if self.rows > self.cols.saturating_mul(4) {
            crate::stage_profile::Stage::LmHead
        } else if self.cols > self.rows {
            crate::stage_profile::Stage::FfnDown
        } else {
            crate::stage_profile::Stage::OProj
        };
        let _prof = crate::stage_profile::guard(stage);
        if m_rows > 1 {
            if let Some(gpu) = backend {
                if gpu
                    .try_gemm(
                        self.quant,
                        self.raw_bytes,
                        self.rows,
                        self.cols,
                        act_m,
                        m_rows,
                        out_m,
                    )
                    .is_some()
                {
                    return Ok(());
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        if m_rows == 1 {
            if let Some(matrix) = self.active_stripes() {
                if crate::kernels::stripes::project(
                    [matrix],
                    act_m,
                    &mut [out_m],
                    act_scratch,
                    pool,
                ) {
                    return Ok(());
                }
            }
        }
        if self.precise_q8 {
            return self.forward_q8_f32(act_m, m_rows, out_m, pool);
        }
        let mut fused = [self.as_fused(out_m)];
        quantized_gemm_batch_shared(
            act_m,
            self.cols,
            m_rows,
            &mut fused,
            act_scratch,
            pool,
            core_weights,
        )?;
        Ok(())
    }
}

enum ForwardInputs<'a> {
    Tokens(&'a [usize]),
    Verify(&'a [usize]),
    Embeddings { data: &'a [f32], n_tokens: usize },
}

impl ForwardInputs<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Tokens(ids) | Self::Verify(ids) => ids.len(),
            Self::Embeddings { n_tokens, .. } => *n_tokens,
        }
    }
}

fn apply_attention_temp_scale(
    q: &mut [f32],
    m_rows: usize,
    q_stride: usize,
    start_pos: usize,
    temp_scale: f32,
    floor_scale: usize,
) {
    if temp_scale == 0.0 || floor_scale == 0 {
        return;
    }
    let floor_f = floor_scale as f32;
    for m in 0..m_rows {
        let pos = (start_pos + m) as f32;
        let factor = ((pos / floor_f).floor() + 1.0).ln() * temp_scale + 1.0;
        if factor != 1.0 {
            for x in &mut q[m * q_stride..(m + 1) * q_stride] {
                *x *= factor;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_pair_or_triple<B: PrefillGemmBackend + ?Sized>(
    weights: &[&LinearWeight<'_>],
    outs: &mut [&mut [f32]],
    act_m: &[f32],
    cols: usize,
    m_rows: usize,
    act_scratch: &mut ActivationScratch,
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
    backend: Option<&mut B>,
) -> Result<(), TransformerError> {
    let _prof = if weights.len() == 3 {
        crate::stage_profile::guard(crate::stage_profile::Stage::QkvProj)
    } else if weights.len() == 2 {
        crate::stage_profile::guard(crate::stage_profile::Stage::FfnGateUp)
    } else {
        None
    };
    // Treat a fused group as one dispatch. If any member declines, overwrite
    // the whole group via its regular CPU path, including precise Q8 math.
    if m_rows > 1 && (1..=3).contains(&weights.len()) && weights.len() == outs.len() {
        if let Some(gpu) = backend {
            let mut projs = [GemmProjection {
                quant: QuantType::F32,
                weights_raw: &[],
                rows: 0,
                cols: 0,
            }; 3];
            for (i, w) in weights.iter().enumerate() {
                projs[i] = GemmProjection {
                    quant: w.quant,
                    weights_raw: w.raw_bytes,
                    rows: w.rows,
                    cols: w.cols,
                };
            }
            if gpu
                .try_gemm_group(&projs[..weights.len()], act_m, m_rows, outs)
                .is_some()
            {
                return Ok(());
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    if m_rows == 1 {
        match weights {
            [gate, up] => {
                if let (Some(g), Some(u)) = (gate.active_stripes(), up.active_stripes()) {
                    if crate::kernels::stripes::project([g, u], act_m, outs, act_scratch, pool) {
                        return Ok(());
                    }
                }
            }
            [w0, w1, w2] => {
                if let (Some(m0), Some(m1), Some(m2)) = (
                    w0.active_stripes(),
                    w1.active_stripes(),
                    w2.active_stripes(),
                ) {
                    if crate::kernels::stripes::project(
                        [m0, m1, m2],
                        act_m,
                        outs,
                        act_scratch,
                        pool,
                    ) {
                        return Ok(());
                    }
                }
            }
            _ => {}
        }
    }
    if !weights.is_empty() && weights.len() == outs.len() && weights.iter().all(|w| w.precise_q8) {
        return precise::project(weights, outs, act_m, m_rows, pool);
    }
    match (weights, outs) {
        ([w0], [o0]) => {
            let mut fused = [w0.as_fused(o0)];
            quantized_gemm_batch_shared(
                act_m,
                cols,
                m_rows,
                &mut fused,
                act_scratch,
                pool,
                core_weights,
            )?;
        }
        ([w0, w1], [o0, o1]) => {
            let mut fused = [w0.as_fused(o0), w1.as_fused(o1)];
            quantized_gemm_batch_shared(
                act_m,
                cols,
                m_rows,
                &mut fused,
                act_scratch,
                pool,
                core_weights,
            )?;
        }
        ([w0, w1, w2], [o0, o1, o2]) => {
            let mut fused = [w0.as_fused(o0), w1.as_fused(o1), w2.as_fused(o2)];
            quantized_gemm_batch_shared(
                act_m,
                cols,
                m_rows,
                &mut fused,
                act_scratch,
                pool,
                core_weights,
            )?;
        }
        (w, o) => {
            return Err(TransformerError::ShapeMismatch {
                tensor: "fused_projection".to_string(),
                expected: "1, 2, or 3 projections".to_string(),
                actual: format!("{} weights / {} outs", w.len(), o.len()),
            });
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn forward_fused_decode(
    weights: &[&LinearWeight<'_>],
    outs: &mut [&mut [f32]],
    src: DecodeActivation<'_>,
    cols: usize,
    act_scratch: &mut ActivationScratch,
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
) -> Result<(), TransformerError> {
    let _prof = match weights.len() {
        3 => crate::stage_profile::guard(crate::stage_profile::Stage::QkvProj),
        2 => crate::stage_profile::guard(crate::stage_profile::Stage::FfnGateUp),
        1 if weights[0].rows > weights[0].cols.saturating_mul(4) => {
            crate::stage_profile::guard(crate::stage_profile::Stage::LmHead)
        }
        1 => crate::stage_profile::guard(crate::stage_profile::Stage::FfnDown),
        _ => None,
    };
    #[cfg(target_arch = "aarch64")]
    match weights {
        [w0] => {
            if let Some(m0) = w0.active_stripes() {
                if crate::kernels::stripes::project_fused([m0], src, outs, act_scratch, pool) {
                    return Ok(());
                }
            }
        }
        [w0, w1] => {
            if let (Some(m0), Some(m1)) = (w0.active_stripes(), w1.active_stripes()) {
                if crate::kernels::stripes::project_fused([m0, m1], src, outs, act_scratch, pool) {
                    return Ok(());
                }
            }
        }
        [w0, w1, w2] => {
            if let (Some(m0), Some(m1), Some(m2)) = (
                w0.active_stripes(),
                w1.active_stripes(),
                w2.active_stripes(),
            ) {
                if crate::kernels::stripes::project_fused(
                    [m0, m1, m2],
                    src,
                    outs,
                    act_scratch,
                    pool,
                ) {
                    return Ok(());
                }
            }
        }
        _ => {}
    }
    match (weights, outs) {
        ([w0], [o0]) => {
            let mut fused = [w0.as_fused(o0)];
            quantized_gemm_batch_decode_fused(
                src,
                cols,
                &mut fused,
                act_scratch,
                pool,
                core_weights,
            )?;
        }
        ([w0, w1], [o0, o1]) => {
            let mut fused = [w0.as_fused(o0), w1.as_fused(o1)];
            quantized_gemm_batch_decode_fused(
                src,
                cols,
                &mut fused,
                act_scratch,
                pool,
                core_weights,
            )?;
        }
        ([w0, w1, w2], [o0, o1, o2]) => {
            let mut fused = [w0.as_fused(o0), w1.as_fused(o1), w2.as_fused(o2)];
            quantized_gemm_batch_decode_fused(
                src,
                cols,
                &mut fused,
                act_scratch,
                pool,
                core_weights,
            )?;
        }
        (w, o) => {
            return Err(TransformerError::ShapeMismatch {
                tensor: "fused_decode_projection".to_string(),
                expected: "1, 2, or 3 projections".to_string(),
                actual: format!("{} weights / {} outs", w.len(), o.len()),
            });
        }
    }
    Ok(())
}

fn load_1d_vec(
    gguf: &MappedGgufFile,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, TransformerError> {
    let desc = gguf
        .meta()
        .tensor(name)
        .ok_or_else(|| TransformerError::MissingTensor(name.to_string()))?;
    if desc.numel as usize != expected_len {
        return Err(TransformerError::ShapeMismatch {
            tensor: name.to_string(),
            expected: format!("[{expected_len}]"),
            actual: format!("numel={} dims={:?}", desc.numel, desc.dims),
        });
    }
    let view = gguf.weight_view(name)?;
    let mut out = vec![0.0f32; expected_len];
    decode_vec_to_f32(view.quant_type, view.bytes, expected_len, &mut out)?;
    Ok(out)
}

fn load_optional_1d_vec(
    gguf: &MappedGgufFile,
    name: &str,
    expected_len: usize,
) -> Result<Option<Vec<f32>>, TransformerError> {
    if gguf.meta().tensor(name).is_none() {
        return Ok(None);
    }
    Ok(Some(load_1d_vec(gguf, name, expected_len)?))
}

struct LayerWeights<'a> {
    qk_norm: Option<(Vec<f32>, Vec<f32>)>,
    attn_norm: Vec<f32>,
    wq: LinearWeight<'a>,
    wk: LinearWeight<'a>,
    wv: LinearWeight<'a>,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    wo: LinearWeight<'a>,
    ffn_norm: Vec<f32>,
    w_gate: LinearWeight<'a>,
    w_up: LinearWeight<'a>,
    w_down: LinearWeight<'a>,
}

/// Reusable fixed-capacity activation scratch workspace shared across Transformer layers.
pub struct TransformerScratch {
    max_batch: usize,
    q_dim: usize,
    kv_dim: usize,
    ffn_dim: usize,
    x: Vec<f32>,
    x_norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    act_scratch: ActivationScratch,
}

impl TransformerScratch {
    /// Allocate activation scratch capable of processing up to `max_batch` tokens per chunk.
    pub fn new(cfg: &TransformerConfig, max_batch: usize) -> Self {
        let b = max_batch.max(1);
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let max_act_cols = cfg.embed_dim.max(q_dim).max(cfg.ffn_dim);
        Self {
            max_batch: b,
            q_dim,
            kv_dim,
            ffn_dim: cfg.ffn_dim,
            x: vec![0.0f32; b * cfg.embed_dim],
            x_norm: vec![0.0f32; b * cfg.embed_dim],
            q: vec![0.0f32; b * q_dim],
            k: vec![0.0f32; b * kv_dim],
            v: vec![0.0f32; b * kv_dim],
            attn_out: vec![0.0f32; b * q_dim],
            proj: vec![0.0f32; b * cfg.embed_dim],
            gate: vec![0.0f32; b * cfg.ffn_dim],
            up: vec![0.0f32; b * cfg.ffn_dim],
            act_scratch: ActivationScratch::new(b, max_act_cols),
        }
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub fn allocated_bytes(&self) -> usize {
        (self.x.len()
            + self.x_norm.len()
            + self.q.len()
            + self.k.len()
            + self.v.len()
            + self.attn_out.len()
            + self.proj.len()
            + self.gate.len()
            + self.up.len())
            * std::mem::size_of::<f32>()
    }
}

/// Zero-copy Transformer execution model over a `MappedGgufFile` and optional `.pnpu-pack`.
pub struct TransformerModel<'a> {
    config: TransformerConfig,
    token_embd_quant: QuantType,
    token_embd_bytes: &'a [u8],
    layers: Vec<LayerWeights<'a>>,
    output_norm: Vec<f32>,
    lm_head: LinearWeight<'a>,
    packed_tensors_bound: usize,
    evict_source: Option<&'a MappedGgufFile>,
}

impl<'a> TransformerModel<'a> {
    /// Validate hyperparameters, resolve all layer weights zero-copy, and bind optional `.pnpu-pack`.
    pub fn bind(
        gguf: &'a MappedGgufFile,
        pack: Option<&'a MappedPnpuPack>,
    ) -> Result<Self, TransformerError> {
        let config = gguf.meta().transformer_config()?;
        let active_pack = pack.filter(|p| {
            p.verify_binding(gguf, runtime_host_isa_flags(), true)
                .is_ok()
        });

        let token_desc = gguf
            .meta()
            .tensor("token_embd.weight")
            .ok_or_else(|| TransformerError::MissingTensor("token_embd.weight".to_string()))?;
        if token_desc.dims.len() != 2
            || token_desc.dims[0] as usize != config.embed_dim
            || token_desc.dims[1] as usize != config.vocab_size
        {
            return Err(TransformerError::ShapeMismatch {
                tensor: "token_embd.weight".to_string(),
                expected: format!("[cols={}, rows={}]", config.embed_dim, config.vocab_size),
                actual: format!("{:?}", token_desc.dims),
            });
        }
        let token_view = gguf.weight_view("token_embd.weight")?;

        let q_dim = config.n_heads * config.head_dim;
        let kv_dim = config.n_kv_heads * config.head_dim;
        let mut layers = Vec::with_capacity(config.n_layers);
        let mut packed_count = 0usize;

        for l in 0..config.n_layers {
            let attn_norm =
                load_1d_vec(gguf, &format!("blk.{l}.attn_norm.weight"), config.embed_dim)?;
            let wq = LinearWeight::bind(
                gguf,
                active_pack,
                &format!("blk.{l}.attn_q.weight"),
                q_dim,
                config.embed_dim,
            )?;
            let wk = LinearWeight::bind(
                gguf,
                active_pack,
                &format!("blk.{l}.attn_k.weight"),
                kv_dim,
                config.embed_dim,
            )?;
            let wv = LinearWeight::bind(
                gguf,
                active_pack,
                &format!("blk.{l}.attn_v.weight"),
                kv_dim,
                config.embed_dim,
            )?;
            let wo = LinearWeight::bind(
                gguf,
                active_pack,
                &format!("blk.{l}.attn_output.weight"),
                config.embed_dim,
                q_dim,
            )?;
            let bq = load_optional_1d_vec(gguf, &format!("blk.{l}.attn_q.bias"), q_dim)?;
            let bk = load_optional_1d_vec(gguf, &format!("blk.{l}.attn_k.bias"), kv_dim)?;
            let bv = load_optional_1d_vec(gguf, &format!("blk.{l}.attn_v.bias"), kv_dim)?;
            let ffn_norm =
                load_1d_vec(gguf, &format!("blk.{l}.ffn_norm.weight"), config.embed_dim)?;
            let w_gate = LinearWeight::bind(
                gguf,
                active_pack,
                &format!("blk.{l}.ffn_gate.weight"),
                config.ffn_dim,
                config.embed_dim,
            )?;
            let w_up = LinearWeight::bind(
                gguf,
                active_pack,
                &format!("blk.{l}.ffn_up.weight"),
                config.ffn_dim,
                config.embed_dim,
            )?;
            let w_down = LinearWeight::bind(
                gguf,
                active_pack,
                &format!("blk.{l}.ffn_down.weight"),
                config.embed_dim,
                config.ffn_dim,
            )?;

            for w in [&wq, &wk, &wv, &wo, &w_gate, &w_up, &w_down] {
                if w.is_pack_bound() {
                    packed_count += 1;
                }
            }

            let qk_norm = if config.arch == "qwen3" {
                Some((
                    load_1d_vec(
                        gguf,
                        &format!("blk.{l}.attn_q_norm.weight"),
                        config.head_dim,
                    )?,
                    load_1d_vec(
                        gguf,
                        &format!("blk.{l}.attn_k_norm.weight"),
                        config.head_dim,
                    )?,
                ))
            } else {
                None
            };
            layers.push(LayerWeights {
                qk_norm,
                attn_norm,
                wq,
                wk,
                wv,
                bq,
                bk,
                bv,
                wo,
                ffn_norm,
                w_gate,
                w_up,
                w_down,
            });
        }

        let output_norm = load_1d_vec(gguf, "output_norm.weight", config.embed_dim)?;
        let lm_name = if gguf.meta().tensor("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let mut lm_head = LinearWeight::bind(
            gguf,
            active_pack,
            lm_name,
            config.vocab_size,
            config.embed_dim,
        )?;
        // A dense Q8_0 model already quantizes weights across every projection;
        // avoid quantizing activations a second time regardless of architecture name.
        if lm_head.quant == QuantType::Q8_0
            && layers.iter().all(|l| {
                [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down]
                    .iter()
                    .all(|w| w.quant == QuantType::Q8_0)
            })
        {
            for l in &mut layers {
                for w in [
                    &mut l.wq,
                    &mut l.wk,
                    &mut l.wv,
                    &mut l.wo,
                    &mut l.w_gate,
                    &mut l.w_up,
                    &mut l.w_down,
                ] {
                    w.precise_q8 = true;
                }
            }
            lm_head.precise_q8 = true;
        }
        if lm_head.is_pack_bound() {
            packed_count += 1;
        }

        Ok(Self {
            config,
            token_embd_quant: token_view.quant_type,
            token_embd_bytes: token_view.bytes,
            layers,
            output_norm,
            lm_head,
            packed_tensors_bound: packed_count,
            evict_source: gguf.evict_pages_enabled().then_some(gguf),
        })
    }

    #[cfg(target_arch = "aarch64")]
    pub(crate) fn take_tiles(&mut self) -> DecodeTiles {
        let mut tiles = Vec::with_capacity(self.layers.len() * 3 + 1);
        for l in &mut self.layers {
            tiles.push(l.w_gate.stripes.take());
            tiles.push(l.w_up.stripes.take());
            tiles.push(l.w_down.stripes.take());
        }
        tiles.push(self.lm_head.stripes.take());
        DecodeTiles(tiles)
    }

    #[cfg(target_arch = "aarch64")]
    pub(crate) fn restore_tiles(&self, tiles: DecodeTiles) -> usize {
        let weights = self
            .layers
            .iter()
            .flat_map(|l| [&l.w_gate, &l.w_up, &l.w_down])
            .chain([&self.lm_head]);
        assert_eq!(tiles.0.len(), self.layers.len() * 3 + 1);
        let mut bytes = 0;
        for (w, tile) in weights.zip(tiles.0) {
            if let Some(tile) = tile {
                bytes += tile.bytes();
                assert!(w.stripes.set(tile).is_ok());
            }
        }
        bytes
    }

    /// Build optional read-only decode tiles once, leaving the GGUF mapping
    /// intact for prompt prefill. Install a gate/up pair only if both fit.
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn prepare_stripes(
        &self,
        budget: usize,
        pool: &ClusterPool,
        mut cancel: impl FnMut() -> bool,
    ) -> usize {
        use crate::kernels::stripes::Stripes;
        let build = |w: &LinearWeight<'_>, limit, workers: Option<&ClusterPool>| {
            if w.is_pack_bound() {
                return None;
            }
            Stripes::prepare(w.quant, w.raw_bytes, w.rows, w.cols, limit, workers)
        };
        // Install only after all work finishes. A cancelled setup can be
        // retried without stranding partially initialized OnceLocks.
        let mut pending = Vec::new();
        let mut remaining = budget;
        if budget == 0 || pool.worker_count() != 2 {
            return 0;
        }
        for layer in &self.layers {
            if cancel() {
                return 0;
            }
            if remaining == 0 {
                break;
            }
            let gate = &layer.w_gate;
            let up = &layer.w_up;
            if gate.quant != up.quant {
                continue;
            }
            // Both tensors have identical geometry. Split the available
            // budget before dispatch so a failed allocation leaves no half pair.
            let pair = [std::sync::OnceLock::new(), std::sync::OnceLock::new()];
            pool.execute(|id, _| {
                let weight = if id == 0 { gate } else { up };
                let _ = pair[id].set(build(weight, remaining / 2, None));
            });
            let [gate_data, up_data] = pair;
            let (Some(Some(g)), Some(Some(u))) = (gate_data.into_inner(), up_data.into_inner())
            else {
                continue;
            };
            remaining -= g.bytes() + u.bytes();
            pending.push((gate, g));
            pending.push((up, u));
        }
        for w in self.layers.iter().map(|l| &l.w_down).chain([&self.lm_head]) {
            if cancel() {
                return 0;
            }
            if remaining == 0 {
                break;
            }
            // Gate and up already use the two workers as a pair. Split each
            // standalone down or vocabulary matrix across the same pool.
            if let Some(m) = build(w, remaining, Some(pool)) {
                remaining -= m.bytes();
                pending.push((w, m));
            }
        }
        if cancel() {
            return 0;
        }
        for (w, tile) in pending {
            assert!(w.stripes.set(tile).is_ok());
        }
        budget - remaining
    }

    /// Return `true` when any layer projection uses packed K-quant formats (`Q2_K..Q6_K`)
    /// whose bit-unpack ALU benefits from wide heterogeneous core pools during prefill.
    pub fn uses_k_quant_weights(&self) -> bool {
        self.layers.iter().any(|l| {
            [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down]
                .into_iter()
                .any(|w| {
                    matches!(
                        w.quant,
                        QuantType::Q2_K
                            | QuantType::Q3_K
                            | QuantType::Q4_K
                            | QuantType::Q5_K
                            | QuantType::Q6_K
                    )
                })
        })
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    pub fn packed_tensors_bound(&self) -> usize {
        self.packed_tensors_bound
    }

    pub fn has_qkv_biases(&self) -> bool {
        self.layers
            .first()
            .is_some_and(|l| l.bq.is_some() || l.bk.is_some() || l.bv.is_some())
    }

    /// Look up one token's embedding into `out[0..embed_dim]`.
    pub fn lookup_token(&self, token_id: usize, out: &mut [f32]) -> Result<(), TransformerError> {
        embed_lookup_row(
            self.token_embd_quant,
            self.token_embd_bytes,
            self.config.vocab_size,
            self.config.embed_dim,
            token_id,
            out,
        )?;
        Ok(())
    }

    /// Execute one Transformer decoder block (`layer_idx`) in place on `hidden` `[m_rows, embed_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer(
        &self,
        layer_idx: usize,
        hidden: &mut [f32],
        m_rows: usize,
        start_pos: usize,
        kv: &mut KvCache,
        scratch: &mut TransformerScratch,
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
    ) -> Result<(), TransformerError> {
        self.forward_layer_with_backend::<dyn PrefillGemmBackend>(
            layer_idx,
            hidden,
            m_rows,
            start_pos,
            kv,
            scratch,
            pool,
            core_weights,
            None,
        )
    }

    /// Execute one Transformer decoder block with an optional `PrefillGemmBackend` offload.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_with_backend<B: PrefillGemmBackend + ?Sized>(
        &self,
        layer_idx: usize,
        hidden: &mut [f32],
        m_rows: usize,
        start_pos: usize,
        kv: &mut KvCache,
        scratch: &mut TransformerScratch,
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
        backend: Option<&mut B>,
    ) -> Result<(), TransformerError> {
        self.forward_layer_with_pools(
            layer_idx,
            hidden,
            m_rows,
            start_pos,
            kv,
            scratch,
            pool,
            core_weights,
            None,
            backend,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layer_with_pools<B: PrefillGemmBackend + ?Sized>(
        &self,
        layer_idx: usize,
        hidden: &mut [f32],
        m_rows: usize,
        start_pos: usize,
        kv: &mut KvCache,
        scratch: &mut TransformerScratch,
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
        fast_pool: Option<&ClusterPool>,
        mut backend: Option<&mut B>,
    ) -> Result<(), TransformerError> {
        let elem_pool = fast_pool.or(pool);
        let elem_weights = if fast_pool.is_some() {
            None
        } else {
            core_weights
        };
        let layer = &self.layers[layer_idx];
        let d = self.config.embed_dim;
        if m_rows == 0 || m_rows > scratch.max_batch {
            return Err(TransformerError::ShapeMismatch {
                tensor: "hidden".to_string(),
                expected: format!("1 <= m_rows <= {}", scratch.max_batch),
                actual: format!("m_rows={m_rows}"),
            });
        }
        if hidden.len() != m_rows * d {
            return Err(TransformerError::ShapeMismatch {
                tensor: "hidden".to_string(),
                expected: format!("len={}", m_rows * d),
                actual: format!("len={}", hidden.len()),
            });
        }

        let q_len = m_rows * scratch.q_dim;
        let kv_len = m_rows * scratch.kv_dim;
        let q = &mut scratch.q[..q_len];
        let k = &mut scratch.k[..kv_len];
        let v = &mut scratch.v[..kv_len];

        let fuse_qkv = m_rows == 1
            && d.is_multiple_of(256)
            && !layer.wq.precise_q8
            && !layer.wk.precise_q8
            && !layer.wv.precise_q8;
        if fuse_qkv {
            forward_fused_decode(
                &[&layer.wq, &layer.wk, &layer.wv],
                &mut [q, k, v],
                DecodeActivation::RmsNorm {
                    x: &hidden[..d],
                    weight: &layer.attn_norm,
                    eps: self.config.rms_norm_eps,
                },
                d,
                &mut scratch.act_scratch,
                pool,
                core_weights,
            )?;
        } else {
            let x_norm = &mut scratch.x_norm[..m_rows * d];
            for m in 0..m_rows {
                rmsnorm_into(
                    &hidden[m * d..(m + 1) * d],
                    &layer.attn_norm,
                    self.config.rms_norm_eps,
                    &mut x_norm[m * d..(m + 1) * d],
                )?;
            }
            forward_pair_or_triple(
                &[&layer.wq, &layer.wk, &layer.wv],
                &mut [q, k, v],
                x_norm,
                d,
                m_rows,
                &mut scratch.act_scratch,
                pool,
                core_weights,
                backend.as_deref_mut(),
            )?;
        }

        if let Some(bq) = &layer.bq {
            for m in 0..m_rows {
                add_assign(&mut q[m * scratch.q_dim..(m + 1) * scratch.q_dim], bq)?;
            }
        }
        if let Some(bk) = &layer.bk {
            for m in 0..m_rows {
                add_assign(&mut k[m * scratch.kv_dim..(m + 1) * scratch.kv_dim], bk)?;
            }
        }
        if let Some(bv) = &layer.bv {
            for m in 0..m_rows {
                add_assign(&mut v[m * scratch.kv_dim..(m + 1) * scratch.kv_dim], bv)?;
            }
        }

        if let Some((qw, kw)) = &layer.qk_norm {
            for head in q.chunks_exact_mut(self.config.head_dim) {
                crate::ops::rmsnorm_inplace(head, qw, self.config.rms_norm_eps)?;
            }
            for head in k.chunks_exact_mut(self.config.head_dim) {
                crate::ops::rmsnorm_inplace(head, kw, self.config.rms_norm_eps)?;
            }
        }
        rope_apply_ext_batch(
            q,
            m_rows,
            self.config.n_heads,
            self.config.head_dim,
            self.config.rope_dim,
            start_pos,
            self.config.rope_freq_base,
            self.config.rope_style,
            self.config.rope_yarn.as_ref(),
        )?;
        apply_attention_temp_scale(
            q,
            m_rows,
            scratch.q_dim,
            start_pos,
            self.config.attention_temp_scale,
            self.config.attention_temp_floor_scale,
        );
        rope_apply_ext_batch(
            k,
            m_rows,
            self.config.n_kv_heads,
            self.config.head_dim,
            self.config.rope_dim,
            start_pos,
            self.config.rope_freq_base,
            self.config.rope_style,
            self.config.rope_yarn.as_ref(),
        )?;

        kv.append_kv(layer_idx, start_pos, m_rows, k, v)?;
        let attn_out = &mut scratch.attn_out[..q_len];
        crate::kv_cache::attention_with_fresh_kv(
            kv,
            layer_idx,
            q,
            start_pos,
            m_rows,
            self.config.n_heads,
            attn_out,
            elem_pool,
            elem_weights,
            (layer.wq.precise_q8 && kv.dtype() == KvCacheDtype::Q8_0).then_some((k, v)),
        )?;

        let proj = &mut scratch.proj[..m_rows * d];
        layer.wo.forward_with_scratch(
            attn_out,
            m_rows,
            proj,
            &mut scratch.act_scratch,
            pool,
            core_weights,
            backend.as_deref_mut(),
        )?;
        add_assign_pool(hidden, proj, elem_pool)?;

        let ffn_len = m_rows * scratch.ffn_dim;
        let fuse_ffn_in = m_rows == 1
            && d.is_multiple_of(256)
            && !layer.w_gate.precise_q8
            && !layer.w_up.precise_q8;
        if fuse_ffn_in {
            let gate = &mut scratch.gate[..ffn_len];
            let up = &mut scratch.up[..ffn_len];
            forward_fused_decode(
                &[&layer.w_gate, &layer.w_up],
                &mut [gate, up],
                DecodeActivation::RmsNorm {
                    x: &hidden[..d],
                    weight: &layer.ffn_norm,
                    eps: self.config.rms_norm_eps,
                },
                d,
                &mut scratch.act_scratch,
                pool,
                core_weights,
            )?;
        } else {
            let x_norm = &mut scratch.x_norm[..m_rows * d];
            for m in 0..m_rows {
                rmsnorm_into(
                    &hidden[m * d..(m + 1) * d],
                    &layer.ffn_norm,
                    self.config.rms_norm_eps,
                    &mut x_norm[m * d..(m + 1) * d],
                )?;
            }
            let gate = &mut scratch.gate[..ffn_len];
            let up = &mut scratch.up[..ffn_len];
            forward_pair_or_triple(
                &[&layer.w_gate, &layer.w_up],
                &mut [gate, up],
                x_norm,
                d,
                m_rows,
                &mut scratch.act_scratch,
                pool,
                core_weights,
                backend.as_deref_mut(),
            )?;
        }

        let fuse_ffn_down =
            m_rows == 1 && scratch.ffn_dim.is_multiple_of(256) && !layer.w_down.precise_q8;
        if fuse_ffn_down {
            let gate_ro = &scratch.gate[..ffn_len];
            let up_ro = &scratch.up[..ffn_len];
            let proj = &mut scratch.proj[..m_rows * d];
            forward_fused_decode(
                &[&layer.w_down],
                &mut [proj],
                DecodeActivation::SiluMul {
                    gate: gate_ro,
                    up: up_ro,
                },
                scratch.ffn_dim,
                &mut scratch.act_scratch,
                pool,
                core_weights,
            )?;
        } else {
            let gate = &mut scratch.gate[..ffn_len];
            let up = &mut scratch.up[..ffn_len];
            silu_mul_inplace_pool(gate, up, elem_pool, elem_weights)?;
            let proj = &mut scratch.proj[..m_rows * d];
            layer.w_down.forward_with_scratch(
                gate,
                m_rows,
                proj,
                &mut scratch.act_scratch,
                pool,
                core_weights,
                backend,
            )?;
        }
        add_assign_pool(hidden, &scratch.proj[..m_rows * d], elem_pool)?;
        if let Some(src) = self.evict_source {
            for w in [
                &layer.wq,
                &layer.wk,
                &layer.wv,
                &layer.wo,
                &layer.w_gate,
                &layer.w_up,
                &layer.w_down,
            ] {
                src.evict_slice(w.raw_bytes);
            }
        }
        Ok(())
    }

    /// Run prefill or decode for `token_ids` starting at `start_pos` and project the final token's
    /// hidden state into `logits_out[0..vocab_size]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_logits(
        &self,
        token_ids: &[usize],
        start_pos: usize,
        kv: &mut KvCache,
        scratch: &mut TransformerScratch,
        logits_out: &mut [f32],
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
    ) -> Result<(), TransformerError> {
        self.forward_tokens_logits_with_backend::<dyn PrefillGemmBackend>(
            token_ids,
            start_pos,
            kv,
            scratch,
            logits_out,
            pool,
            core_weights,
            None,
        )
    }

    /// Run prefill or decode with an optional hardware `PrefillGemmBackend` offload.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_logits_with_backend<B: PrefillGemmBackend + ?Sized>(
        &self,
        token_ids: &[usize],
        start_pos: usize,
        kv: &mut KvCache,
        scratch: &mut TransformerScratch,
        logits_out: &mut [f32],
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
        backend: Option<&mut B>,
    ) -> Result<(), TransformerError> {
        self.forward_tokens_cancellable(
            token_ids,
            start_pos,
            kv,
            scratch,
            logits_out,
            pool,
            core_weights,
            backend,
            || false,
        )
        .map(|_| ())
    }

    /// Returns true when final-token logits are ready. On cancellation, seq_len
    /// includes only chunks that completed every layer. Partial writes beyond
    /// that boundary will be overwritten by the next prefill.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_tokens_cancellable<B: PrefillGemmBackend + ?Sized>(
        &self,
        token_ids: &[usize],
        start_pos: usize,
        kv: &mut KvCache,
        scratch: &mut TransformerScratch,
        logits_out: &mut [f32],
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
        backend: Option<&mut B>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<bool, TransformerError> {
        self.forward_tokens_cancellable_with_fast_pool(
            token_ids,
            start_pos,
            kv,
            scratch,
            logits_out,
            pool,
            core_weights,
            None,
            backend,
            cancelled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_tokens_cancellable_with_fast_pool<B: PrefillGemmBackend + ?Sized>(
        &self,
        token_ids: &[usize],
        start_pos: usize,
        kv: &mut KvCache,
        scratch: &mut TransformerScratch,
        logits_out: &mut [f32],
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
        fast_pool: Option<&ClusterPool>,
        backend: Option<&mut B>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<bool, TransformerError> {
        if token_ids.is_empty() {
            return Err(TransformerError::ShapeMismatch {
                tensor: "token_ids".to_string(),
                expected: ">= 1 token".to_string(),
                actual: "0 tokens".to_string(),
            });
        }
        self.forward_inputs_cancellable(
            ForwardInputs::Tokens(token_ids),
            start_pos,
            kv,
            scratch,
            logits_out,
            pool,
            core_weights,
            fast_pool,
            backend,
            cancelled,
        )
    }

    /// Verify one causal tile and return the complete [tokens, vocab] logits.
    /// The caller owns the commit boundary for any speculative KV rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_verify_logits(
        &self,
        ids: &[usize],
        start_pos: usize,
        kv: &mut KvCache,
        scratch: &mut TransformerScratch,
        logits_out: &mut [f32],
        pool: Option<&ClusterPool>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<bool, TransformerError> {
        if ids.is_empty()
            || ids.len() > scratch.max_batch()
            || ids.len().checked_mul(self.config.vocab_size) != Some(logits_out.len())
        {
            return Err(TransformerError::ShapeMismatch {
                tensor: "verification".into(),
                expected: format!(
                    "1..={} rows of {} logits",
                    scratch.max_batch(),
                    self.config.vocab_size
                ),
                actual: format!("{} tokens, {} logits", ids.len(), logits_out.len()),
            });
        }
        #[cfg(target_arch = "aarch64")]
        {
            scratch.act_scratch.verify_decode = true;
        }
        let result = self.forward_inputs_cancellable::<dyn PrefillGemmBackend>(
            ForwardInputs::Verify(ids),
            start_pos,
            kv,
            scratch,
            logits_out,
            pool,
            None,
            None,
            None,
            cancelled,
        );
        #[cfg(target_arch = "aarch64")]
        {
            scratch.act_scratch.verify_decode = false;
        }
        result
    }

    /// Prefill an explicit `[n_tokens * embed_dim]` embedding matrix (for multimodal inputs)
    /// and project the final position's hidden state into `logits_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_embeddings_cancellable<B: PrefillGemmBackend + ?Sized>(
        &self,
        embeddings: &[f32],
        n_tokens: usize,
        start_pos: usize,
        kv: &mut KvCache,
        scratch: &mut TransformerScratch,
        logits_out: &mut [f32],
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
        backend: Option<&mut B>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<bool, TransformerError> {
        self.forward_embeddings_cancellable_with_fast_pool(
            embeddings,
            n_tokens,
            start_pos,
            kv,
            scratch,
            logits_out,
            pool,
            core_weights,
            None,
            backend,
            cancelled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_embeddings_cancellable_with_fast_pool<B: PrefillGemmBackend + ?Sized>(
        &self,
        embeddings: &[f32],
        n_tokens: usize,
        start_pos: usize,
        kv: &mut KvCache,
        scratch: &mut TransformerScratch,
        logits_out: &mut [f32],
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
        fast_pool: Option<&ClusterPool>,
        backend: Option<&mut B>,
        cancelled: impl FnMut() -> bool,
    ) -> Result<bool, TransformerError> {
        let d = self.config.embed_dim;
        if n_tokens == 0 || embeddings.len() != n_tokens.saturating_mul(d) {
            return Err(TransformerError::ShapeMismatch {
                tensor: "embeddings".to_string(),
                expected: format!("{n_tokens} x {d} elements (>= 1 token)"),
                actual: format!("len={}", embeddings.len()),
            });
        }
        self.forward_inputs_cancellable(
            ForwardInputs::Embeddings {
                data: embeddings,
                n_tokens,
            },
            start_pos,
            kv,
            scratch,
            logits_out,
            pool,
            core_weights,
            fast_pool,
            backend,
            cancelled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_inputs_cancellable<B: PrefillGemmBackend + ?Sized>(
        &self,
        inputs: ForwardInputs<'_>,
        start_pos: usize,
        kv: &mut KvCache,
        scratch: &mut TransformerScratch,
        logits_out: &mut [f32],
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
        fast_pool: Option<&ClusterPool>,
        mut backend: Option<&mut B>,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<bool, TransformerError> {
        let total_tokens = inputs.len();
        if logits_out.len() < self.config.vocab_size {
            return Err(TransformerError::ShapeMismatch {
                tensor: "logits_out".to_string(),
                expected: format!("len >= {}", self.config.vocab_size),
                actual: format!("len={}", logits_out.len()),
            });
        }

        let d = self.config.embed_dim;
        let chunk_cap = scratch.max_batch.max(1);
        let mut processed = 0usize;
        let mut last_chunk_m = 0usize;

        while processed < total_tokens {
            let end = (processed + chunk_cap).min(total_tokens);
            let m_rows = end - processed;
            let chunk_start = start_pos + processed;

            match inputs {
                ForwardInputs::Tokens(ids) | ForwardInputs::Verify(ids) => {
                    for (m, &tok) in ids[processed..end].iter().enumerate() {
                        self.lookup_token(tok, &mut scratch.x[m * d..(m + 1) * d])?;
                    }
                }
                ForwardInputs::Embeddings { data, .. } => {
                    scratch.x[..m_rows * d].copy_from_slice(&data[processed * d..end * d]);
                }
            }

            let mut x_chunk = std::mem::take(&mut scratch.x);
            let mut run_res = Ok(true);
            for l in 0..self.layers.len() {
                if cancelled() {
                    run_res = Ok(false);
                    break;
                }
                if let Err(e) = self.forward_layer_with_pools(
                    l,
                    &mut x_chunk[..m_rows * d],
                    m_rows,
                    chunk_start,
                    kv,
                    scratch,
                    pool,
                    core_weights,
                    fast_pool,
                    backend.as_deref_mut(),
                ) {
                    run_res = Err(e);
                    break;
                }
            }
            scratch.x = x_chunk;
            if !run_res? {
                kv.set_seq_len(chunk_start)?;
                return Ok(false);
            }

            processed += m_rows;
            last_chunk_m = m_rows;
        }

        kv.set_seq_len(start_pos + total_tokens)?;
        if cancelled() {
            return Ok(false);
        }

        let rows = if matches!(inputs, ForwardInputs::Verify(_)) {
            total_tokens
        } else {
            1
        };
        let offset = (last_chunk_m - rows) * d;
        let (lm_pool, lm_weights) = if fast_pool.is_some() && rows == 1 {
            (fast_pool, None)
        } else {
            (pool, core_weights)
        };
        if rows == 1 && d.is_multiple_of(256) && !self.lm_head.precise_q8 {
            forward_fused_decode(
                &[&self.lm_head],
                &mut [&mut logits_out[..self.config.vocab_size]],
                DecodeActivation::RmsNorm {
                    x: &scratch.x[offset..last_chunk_m * d],
                    weight: &self.output_norm,
                    eps: self.config.rms_norm_eps,
                },
                d,
                &mut scratch.act_scratch,
                lm_pool,
                lm_weights,
            )?;
        } else {
            for (x, norm) in scratch.x[offset..last_chunk_m * d]
                .chunks_exact(d)
                .zip(scratch.x_norm[..rows * d].chunks_exact_mut(d))
            {
                rmsnorm_into(x, &self.output_norm, self.config.rms_norm_eps, norm)?;
            }
            self.lm_head
                .forward_with_scratch::<dyn PrefillGemmBackend>(
                    &scratch.x_norm[..rows * d],
                    rows,
                    &mut logits_out[..rows * self.config.vocab_size],
                    &mut scratch.act_scratch,
                    lm_pool,
                    lm_weights,
                    None,
                )?;
        }
        if let Some(src) = self.evict_source {
            src.evict_slice(self.lm_head.raw_bytes);
        }
        Ok(true)
    }

    /// Run trunk layers on `token_ids` and extract the final normalized `[embed_dim]` hidden state
    /// without computing the full vocab projection (optionally L2-normalizing the vector).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens_embedding_with_backend<B: PrefillGemmBackend + ?Sized>(
        &self,
        token_ids: &[usize],
        start_pos: usize,
        kv: &mut KvCache,
        scratch: &mut TransformerScratch,
        emb_out: &mut [f32],
        normalize: bool,
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
        mut backend: Option<&mut B>,
    ) -> Result<(), TransformerError> {
        let d = self.config.embed_dim;
        if token_ids.is_empty() {
            return Err(TransformerError::ShapeMismatch {
                tensor: "token_ids".to_string(),
                expected: ">= 1 token".to_string(),
                actual: "0 tokens".to_string(),
            });
        }
        if emb_out.len() < d {
            return Err(TransformerError::ShapeMismatch {
                tensor: "emb_out".to_string(),
                expected: format!("len >= {d}"),
                actual: format!("len={}", emb_out.len()),
            });
        }

        let chunk_cap = scratch.max_batch.max(1);
        let mut processed = 0usize;
        let mut last_chunk_m = 0usize;

        while processed < token_ids.len() {
            let chunk = &token_ids[processed..(processed + chunk_cap).min(token_ids.len())];
            let m_rows = chunk.len();
            let chunk_start = start_pos + processed;
            for (m, &tok) in chunk.iter().enumerate() {
                self.lookup_token(tok, &mut scratch.x[m * d..(m + 1) * d])?;
            }
            let mut x_chunk = std::mem::take(&mut scratch.x);
            let mut run_res = Ok(());
            for l in 0..self.layers.len() {
                if let Err(e) = self.forward_layer_with_pools(
                    l,
                    &mut x_chunk[..m_rows * d],
                    m_rows,
                    chunk_start,
                    kv,
                    scratch,
                    pool,
                    core_weights,
                    None,
                    backend.as_deref_mut(),
                ) {
                    run_res = Err(e);
                    break;
                }
            }
            scratch.x = x_chunk;
            run_res?;
            processed += m_rows;
            last_chunk_m = m_rows;
        }
        kv.set_seq_len(start_pos + token_ids.len())?;

        let last_off = (last_chunk_m - 1) * d;
        rmsnorm_into(
            &scratch.x[last_off..last_off + d],
            &self.output_norm,
            self.config.rms_norm_eps,
            &mut emb_out[..d],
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

    /// Reference pure-FP32 forward pass of layer `layer_idx` computed from dequantized GGUF
    /// weights with scalar RMSNorm, scalar RoPE, plain `Vec<f32>` KV, and non-tiled causal softmax.
    pub fn reference_layer_fp32(
        &self,
        layer_idx: usize,
        hidden: &mut [f32],
        m_rows: usize,
        start_pos: usize,
        kv_ref: &mut Fp32RefKv,
    ) -> Result<(), TransformerError> {
        let layer = &self.layers[layer_idx];
        let d = self.config.embed_dim;
        let mut x_norm = vec![0.0f32; m_rows * d];
        for m in 0..m_rows {
            rmsnorm_scalar(
                &hidden[m * d..(m + 1) * d],
                &layer.attn_norm,
                self.config.rms_norm_eps,
                &mut x_norm[m * d..(m + 1) * d],
            );
        }

        let mut q = dequant_linear_ref(&layer.wq, &x_norm, m_rows)?;
        let mut k = dequant_linear_ref(&layer.wk, &x_norm, m_rows)?;
        let mut v = dequant_linear_ref(&layer.wv, &x_norm, m_rows)?;

        let q_dim = self.config.n_heads * self.config.head_dim;
        let kv_dim = self.config.n_kv_heads * self.config.head_dim;
        if let Some(bq) = &layer.bq {
            for m in 0..m_rows {
                add_assign(&mut q[m * q_dim..(m + 1) * q_dim], bq)?;
            }
        }
        if let Some(bk) = &layer.bk {
            for m in 0..m_rows {
                add_assign(&mut k[m * kv_dim..(m + 1) * kv_dim], bk)?;
            }
        }
        if let Some(bv) = &layer.bv {
            for m in 0..m_rows {
                add_assign(&mut v[m * kv_dim..(m + 1) * kv_dim], bv)?;
            }
        }

        if let Some((qw, kw)) = &layer.qk_norm {
            for head in q.chunks_exact_mut(self.config.head_dim) {
                crate::ops::rmsnorm_inplace(head, qw, self.config.rms_norm_eps)?;
            }
            for head in k.chunks_exact_mut(self.config.head_dim) {
                crate::ops::rmsnorm_inplace(head, kw, self.config.rms_norm_eps)?;
            }
        }
        rope_apply_ext_batch(
            &mut q,
            m_rows,
            self.config.n_heads,
            self.config.head_dim,
            self.config.rope_dim,
            start_pos,
            self.config.rope_freq_base,
            self.config.rope_style,
            self.config.rope_yarn.as_ref(),
        )?;
        apply_attention_temp_scale(
            &mut q,
            m_rows,
            q_dim,
            start_pos,
            self.config.attention_temp_scale,
            self.config.attention_temp_floor_scale,
        );
        rope_apply_ext_batch(
            &mut k,
            m_rows,
            self.config.n_kv_heads,
            self.config.head_dim,
            self.config.rope_dim,
            start_pos,
            self.config.rope_freq_base,
            self.config.rope_style,
            self.config.rope_yarn.as_ref(),
        )?;

        kv_ref.append(layer_idx, start_pos, m_rows, &k, &v);
        let attn_out = kv_ref.naive_causal_gqa(
            layer_idx,
            &q,
            start_pos,
            m_rows,
            self.config.n_heads,
            self.config.n_kv_heads,
            self.config.head_dim,
        );

        let proj = dequant_linear_ref(&layer.wo, &attn_out, m_rows)?;
        add_assign(hidden, &proj)?;

        for m in 0..m_rows {
            rmsnorm_scalar(
                &hidden[m * d..(m + 1) * d],
                &layer.ffn_norm,
                self.config.rms_norm_eps,
                &mut x_norm[m * d..(m + 1) * d],
            );
        }
        let mut gate = dequant_linear_ref(&layer.w_gate, &x_norm, m_rows)?;
        let up = dequant_linear_ref(&layer.w_up, &x_norm, m_rows)?;
        silu_mul_inplace(&mut gate, &up)?;
        let ffn_proj = dequant_linear_ref(&layer.w_down, &gate, m_rows)?;
        add_assign(hidden, &ffn_proj)?;
        Ok(())
    }

    /// Project a hidden vector (`[embed_dim]`) via scalar RMSNorm + dequantized LM head.
    pub fn reference_project_logits_fp32(
        &self,
        last_hidden: &[f32],
    ) -> Result<Vec<f32>, TransformerError> {
        let d = self.config.embed_dim;
        let mut norm = vec![0.0f32; d];
        rmsnorm_scalar(
            last_hidden,
            &self.output_norm,
            self.config.rms_norm_eps,
            &mut norm,
        );
        dequant_linear_ref(&self.lm_head, &norm, 1)
    }

    /// Reference end-to-end pure-FP32 forward pass from quantized GGUF weights.
    pub fn reference_tokens_logits_fp32(
        &self,
        token_ids: &[usize],
        start_pos: usize,
        kv_ref: &mut Fp32RefKv,
    ) -> Result<Vec<f32>, TransformerError> {
        let m_rows = token_ids.len();
        let d = self.config.embed_dim;
        let mut hidden = vec![0.0f32; m_rows * d];
        for (m, &tok) in token_ids.iter().enumerate() {
            self.lookup_token(tok, &mut hidden[m * d..(m + 1) * d])?;
        }
        for l in 0..self.layers.len() {
            self.reference_layer_fp32(l, &mut hidden, m_rows, start_pos, kv_ref)?;
        }
        let last_off = (m_rows - 1) * d;
        self.reference_project_logits_fp32(&hidden[last_off..])
    }
}

/// Independent pure-FP32 non-tiled KV buffer used strictly for verification parity checks.
pub struct Fp32RefKv {
    k_layers: Vec<Vec<f32>>,
    v_layers: Vec<Vec<f32>>,
    kv_stride: usize,
}

impl Fp32RefKv {
    pub fn new(n_layers: usize, max_seq: usize, n_kv_heads: usize, head_dim: usize) -> Self {
        let kv_stride = n_kv_heads * head_dim;
        let cap = max_seq * kv_stride;
        Self {
            k_layers: vec![vec![0.0f32; cap]; n_layers],
            v_layers: vec![vec![0.0f32; cap]; n_layers],
            kv_stride,
        }
    }

    fn append(&mut self, layer: usize, start_pos: usize, m_rows: usize, k: &[f32], v: &[f32]) {
        let off = start_pos * self.kv_stride;
        let len = m_rows * self.kv_stride;
        self.k_layers[layer][off..off + len].copy_from_slice(k);
        self.v_layers[layer][off..off + len].copy_from_slice(v);
    }

    #[allow(clippy::too_many_arguments)]
    fn naive_causal_gqa(
        &self,
        layer: usize,
        q: &[f32],
        start_pos: usize,
        m_rows: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Vec<f32> {
        let group = n_heads / n_kv_heads;
        let q_stride = n_heads * head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut out = vec![0.0f32; m_rows * q_stride];
        for m in 0..m_rows {
            let causal = start_pos + m + 1;
            for qh in 0..n_heads {
                let kvh = qh / group;
                let qv = &q[m * q_stride + qh * head_dim..m * q_stride + (qh + 1) * head_dim];
                let mut scores = vec![0.0f32; causal];
                for (t, sc) in scores.iter_mut().enumerate() {
                    let kv = &self.k_layers[layer][t * self.kv_stride + kvh * head_dim
                        ..t * self.kv_stride + (kvh + 1) * head_dim];
                    *sc = scalar_dot(qv, kv) * scale;
                }
                softmax_inplace(&mut scores);
                let dst =
                    &mut out[m * q_stride + qh * head_dim..m * q_stride + (qh + 1) * head_dim];
                for (t, &w) in scores.iter().enumerate() {
                    let vv = &self.v_layers[layer][t * self.kv_stride + kvh * head_dim
                        ..t * self.kv_stride + (kvh + 1) * head_dim];
                    for d in 0..head_dim {
                        dst[d] += w * vv[d];
                    }
                }
            }
        }
        out
    }
}

#[inline]
fn scalar_dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += (x as f64) * (y as f64);
    }
    sum as f32
}

fn dequant_linear_ref(
    w: &LinearWeight<'_>,
    act_m: &[f32],
    m_rows: usize,
) -> Result<Vec<f32>, TransformerError> {
    let row_bytes = w
        .quant
        .tensor_nbytes(w.cols as u64)
        .ok_or(KernelError::UnsupportedQuant(w.quant))? as usize;
    let mut row_f32 = vec![0.0f32; w.cols];
    let mut out = vec![0.0f32; m_rows * w.rows];
    for r in 0..w.rows {
        let slice = &w.raw_bytes[r * row_bytes..(r + 1) * row_bytes];
        dequantize_row_to_f32(w.quant, slice, w.cols, &mut row_f32)?;
        for m in 0..m_rows {
            let act_row = &act_m[m * w.cols..(m + 1) * w.cols];
            out[m * w.rows + r] = scalar_dot(&row_f32, act_row);
        }
    }
    Ok(out)
}

/// Phase 5 parity check result comparing PocketNPU Transformer output against FP32 reference.
#[derive(Debug, Clone, Serialize)]
pub struct TransformerParityCase {
    pub name: String,
    pub arch: String,
    pub rope_style: String,
    pub kv_dtype: String,
    pub used_pack: bool,
    pub layer0_cosine: f64,
    pub layer1_cosine: f64,
    pub logits_cosine: f64,
    pub decode_logits_cosine: f64,
    pub max_abs_err: f32,
    pub passed: bool,
    pub elapsed_ms: f64,
}

/// Combined Phase 5 Transformer verification report for CLI, JNI, and Android UI.
#[derive(Debug, Clone, Serialize)]
pub struct TransformerVerificationReport {
    pub cases: Vec<TransformerParityCase>,
    pub all_passed: bool,
}

/// Real mapped-GGUF Transformer readiness and layer-0 live execution report.
#[derive(Debug, Clone, Serialize)]
pub struct MappedTransformerProbe {
    pub arch: String,
    pub rope_style: String,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub embed_dim: usize,
    pub ffn_dim: usize,
    pub vocab_size: usize,
    pub tie_word_embeddings: bool,
    pub has_qkv_biases: bool,
    pub packed_tensors_bound: usize,
    pub scratch_kib: usize,
    pub kv_cache_kib: usize,
    pub layer0_cosine_vs_fp32_dequant: f64,
    pub layer0_max_abs_err: f32,
    pub layer0_ms: f64,
    pub layer0_passed: bool,
}

/// Probe a real mapped GGUF (and optional `.pnpu-pack`), bind all layers, and run `blk.0` decode
/// against an exact dequantized FP32 reference of `blk.0`.
pub fn probe_mapped_gguf_transformer(
    gguf: &MappedGgufFile,
    pack: Option<&MappedPnpuPack>,
    kv_dtype: KvCacheDtype,
    probe_seq_len: usize,
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
) -> Result<MappedTransformerProbe, TransformerError> {
    let model = TransformerModel::bind(gguf, pack)?;
    let cfg = model.config().clone();
    let seq_cap = probe_seq_len.clamp(8, cfg.max_seq_len.max(8));

    let mut kv_act = KvCache::new(
        cfg.n_layers,
        seq_cap,
        cfg.n_kv_heads,
        cfg.head_dim,
        kv_dtype,
    )?;
    let mut kv_ref = Fp32RefKv::new(1, seq_cap, cfg.n_kv_heads, cfg.head_dim);
    let mut scratch = TransformerScratch::new(&cfg, 1);

    let mut x_act = vec![0.0f32; cfg.embed_dim];
    model.lookup_token(1.min(cfg.vocab_size - 1), &mut x_act)?;
    let mut x_ref = x_act.clone();

    let t0 = Instant::now();
    model.forward_layer(
        0,
        &mut x_act,
        1,
        0,
        &mut kv_act,
        &mut scratch,
        pool,
        core_weights,
    )?;
    let layer0_ms = t0.elapsed().as_secs_f64() * 1000.0;

    model.reference_layer_fp32(0, &mut x_ref, 1, 0, &mut kv_ref)?;
    let stats = compute_parity_stats(&x_ref, &x_act);
    let finite_ok = x_act.iter().all(|v| v.is_finite());

    Ok(MappedTransformerProbe {
        arch: cfg.arch.clone(),
        rope_style: format!("{:?}", cfg.rope_style),
        n_layers: cfg.n_layers,
        n_heads: cfg.n_heads,
        n_kv_heads: cfg.n_kv_heads,
        head_dim: cfg.head_dim,
        embed_dim: cfg.embed_dim,
        ffn_dim: cfg.ffn_dim,
        vocab_size: cfg.vocab_size,
        tie_word_embeddings: cfg.tie_word_embeddings,
        has_qkv_biases: model.has_qkv_biases(),
        packed_tensors_bound: model.packed_tensors_bound(),
        scratch_kib: scratch.allocated_bytes().div_ceil(1024),
        kv_cache_kib: kv_act.allocated_bytes().div_ceil(1024),
        layer0_cosine_vs_fp32_dequant: stats.cosine_similarity,
        layer0_max_abs_err: stats.max_abs_err,
        layer0_ms,
        layer0_passed: finite_ok && stats.cosine_similarity > 0.999,
    })
}

/// Run end-to-end Phase 5 parity checks for both Llama (interleaved RoPE) and Qwen2 (NeoX RoPE +
/// QKV biases + mixed `Q5_K`/`Q6_K`/`Q4_K`/`Q8_0` + `.pnpu-pack`) against a pure FP32 reference.
pub fn run_transformer_parity_suite(
    work_dir: Option<&Path>,
    isa: &ArmIsaFeatures,
    mem: &MemoryProfile,
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
) -> Result<TransformerVerificationReport, TransformerError> {
    struct CaseSpec {
        name: &'static str,
        arch: &'static str,
        with_biases: bool,
        preset: SynthPreset,
        kv_dtype: KvCacheDtype,
        use_pack: bool,
        compare_analytic_ref: bool,
    }

    let specs = [
        CaseSpec {
            name: "Llama-2L Exact (F32 GGUF vs Analytic Ref)",
            arch: "llama",
            with_biases: false,
            preset: SynthPreset::F32Exact,
            kv_dtype: KvCacheDtype::F16,
            use_pack: false,
            compare_analytic_ref: true,
        },
        CaseSpec {
            name: "Llama-2L (Q4_K/Q8_0 + F16 KV vs FP32 Ref)",
            arch: "llama",
            with_biases: false,
            preset: SynthPreset::FastQ4KQ80,
            kv_dtype: KvCacheDtype::F16,
            use_pack: false,
            compare_analytic_ref: false,
        },
        CaseSpec {
            name: "Qwen2-2L (NeoX + Bias + Q5_K/Q6_K + Q8_0 KV)",
            arch: "qwen2",
            with_biases: true,
            preset: SynthPreset::HighQ5KQ6K,
            kv_dtype: KvCacheDtype::Q8_0,
            use_pack: false,
            compare_analytic_ref: false,
        },
        CaseSpec {
            name: "Qwen2-2L + .pnpu-pack (Q4_K/Q8_0 + Q8_0 KV)",
            arch: "qwen2",
            with_biases: true,
            preset: SynthPreset::FastQ4KQ80,
            kv_dtype: KvCacheDtype::Q8_0,
            use_pack: true,
            compare_analytic_ref: false,
        },
    ];

    let mut cases = Vec::with_capacity(specs.len());
    let mut all_passed = true;

    for (idx, spec) in specs.iter().enumerate() {
        let t0 = Instant::now();
        let synth = build_synthetic_transformer_gguf(
            spec.arch,
            spec.with_biases,
            spec.preset,
            (idx as u64) + 1,
        );
        let guard = TempFileGuard::write_temp(
            work_dir,
            &format!("phase5_test_{idx}.gguf"),
            &synth.gguf_bytes,
        )
        .map_err(LoaderError::Io)?;
        let pack_guard = if spec.use_pack {
            Some(TempFileGuard::path_only(
                work_dir,
                &format!("phase5_test_{idx}.pnpu-pack"),
            ))
        } else {
            None
        };

        let guard_str = guard.path.to_string_lossy();
        let mapped = MappedGgufFile::open(&guard_str, mem, MemoryGatePolicy::Safe)?;
        let packed = if let Some(pg) = &pack_guard {
            let _ = build_pnpu_pack_sidecar(&mapped, &pg.path, isa, mem, MemoryGatePolicy::Safe)?;
            let pg_str = pg.path.to_string_lossy();
            Some(MappedPnpuPack::open(&pg_str, mem, MemoryGatePolicy::Safe)?)
        } else {
            None
        };

        let model = TransformerModel::bind(&mapped, packed.as_ref())?;
        let cfg = model.config().clone();
        let mut kv_act = KvCache::new(
            cfg.n_layers,
            16,
            cfg.n_kv_heads,
            cfg.head_dim,
            spec.kv_dtype,
        )?;
        let mut scratch = TransformerScratch::new(&cfg, 4);

        let prompt = [1usize, 5, 19];
        let mut layer_cos = [0.0f64; 2];

        let mut hidden_act = vec![0.0f32; prompt.len() * cfg.embed_dim];
        let mut hidden_ref = vec![0.0f32; prompt.len() * cfg.embed_dim];
        for (m, &tok) in prompt.iter().enumerate() {
            let row_slice = &mut hidden_act[m * cfg.embed_dim..(m + 1) * cfg.embed_dim];
            model.lookup_token(tok, row_slice)?;
            if spec.compare_analytic_ref {
                hidden_ref[m * cfg.embed_dim..(m + 1) * cfg.embed_dim].copy_from_slice(
                    &synth.ref_model.token_embd[tok * cfg.embed_dim..(tok + 1) * cfg.embed_dim],
                );
            } else {
                hidden_ref[m * cfg.embed_dim..(m + 1) * cfg.embed_dim].copy_from_slice(row_slice);
            }
        }
        let mut kv_ref = Fp32RefKv::new(cfg.n_layers, 16, cfg.n_kv_heads, cfg.head_dim);
        let mut kv_ref_legacy = KvCache::new(
            cfg.n_layers,
            16,
            cfg.n_kv_heads,
            cfg.head_dim,
            KvCacheDtype::F16,
        )?;

        for (l, cos_slot) in layer_cos.iter_mut().enumerate().take(cfg.n_layers) {
            model.forward_layer(
                l,
                &mut hidden_act,
                prompt.len(),
                0,
                &mut kv_act,
                &mut scratch,
                pool,
                core_weights,
            )?;
            if spec.compare_analytic_ref {
                synth.ref_model.forward_layer_fp32(
                    l,
                    &mut hidden_ref,
                    prompt.len(),
                    0,
                    &mut kv_ref_legacy,
                )?;
            } else {
                model.reference_layer_fp32(l, &mut hidden_ref, prompt.len(), 0, &mut kv_ref)?;
            }
            let st = compute_parity_stats(&hidden_ref, &hidden_act);
            *cos_slot = st.cosine_similarity;
        }
        kv_act.set_seq_len(prompt.len())?;
        kv_ref_legacy.set_seq_len(prompt.len())?;

        // Project prefill last-token logits
        let last_off = (prompt.len() - 1) * cfg.embed_dim;
        let mut prefill_norm_act = vec![0.0f32; cfg.embed_dim];
        rmsnorm_into(
            &hidden_act[last_off..],
            &model.output_norm,
            cfg.rms_norm_eps,
            &mut prefill_norm_act,
        )?;
        let mut prefill_logits_act = vec![0.0f32; cfg.vocab_size];
        model.lm_head.forward::<dyn PrefillGemmBackend>(
            &prefill_norm_act,
            1,
            &mut prefill_logits_act,
            pool,
            core_weights,
            None,
        )?;

        let prefill_logits_ref = if spec.compare_analytic_ref {
            synth.ref_model.project_logits(&hidden_ref[last_off..])?
        } else {
            model.reference_project_logits_fp32(&hidden_ref[last_off..])?
        };
        let prefill_stats = compute_parity_stats(&prefill_logits_ref, &prefill_logits_act);

        // Single-token decode step at position 3
        let next_tok = 7usize;
        let mut decode_logits_act = vec![0.0f32; cfg.vocab_size];
        model.forward_tokens_logits(
            &[next_tok],
            prompt.len(),
            &mut kv_act,
            &mut scratch,
            &mut decode_logits_act,
            pool,
            core_weights,
        )?;
        let decode_logits_ref = if spec.compare_analytic_ref {
            synth
                .ref_model
                .forward_token_decode(next_tok, prompt.len(), &mut kv_ref_legacy)?
        } else {
            model.reference_tokens_logits_fp32(&[next_tok], prompt.len(), &mut kv_ref)?
        };
        let decode_stats = compute_parity_stats(&decode_logits_ref, &decode_logits_act);

        let passed = layer_cos[0] > 0.999
            && layer_cos[1] > 0.999
            && prefill_stats.cosine_similarity > 0.999
            && decode_stats.cosine_similarity > 0.999;
        if !passed {
            all_passed = false;
        }

        cases.push(TransformerParityCase {
            name: spec.name.to_string(),
            arch: cfg.arch.clone(),
            rope_style: format!("{:?}", cfg.rope_style),
            kv_dtype: spec.kv_dtype.as_str().to_string(),
            used_pack: model.packed_tensors_bound() > 0,
            layer0_cosine: layer_cos[0],
            layer1_cosine: layer_cos[1],
            logits_cosine: prefill_stats.cosine_similarity,
            decode_logits_cosine: decode_stats.cosine_similarity,
            max_abs_err: decode_stats.max_abs_err.max(prefill_stats.max_abs_err),
            passed,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    Ok(TransformerVerificationReport { cases, all_passed })
}

/// Format a concise human-readable report for CLI and Android display.
pub fn format_transformer_report(report: &TransformerVerificationReport) -> String {
    let mut out = String::new();
    out.push_str("=== PocketNPU Phase 5 Transformer Parity ===\n");
    for c in &report.cases {
        out.push_str(&format!(
            "{} | arch={} rope={} kv={} pack={}\n",
            c.name, c.arch, c.rope_style, c.kv_dtype, c.used_pack
        ));
        out.push_str(&format!(
            "  L0={:.6} L1={:.6} PrefillLogits={:.6} DecodeLogits={:.6} max_err={:.4} ({:.1} ms) -> {}\n",
            c.layer0_cosine,
            c.layer1_cosine,
            c.logits_cosine,
            c.decode_logits_cosine,
            c.max_abs_err,
            c.elapsed_ms,
            if c.passed { "PASS" } else { "FAIL" }
        ));
    }
    out.push_str(&format!(
        "Verdict        : {}\n",
        if report.all_passed {
            "ALL PASS (> 0.999 cosine parity)"
        } else {
            "FAILED PARITY"
        }
    ));
    out
}

/// Format a concise real-GGUF Transformer layer-0 verification report.
pub fn format_mapped_probe_text(p: &MappedTransformerProbe) -> String {
    let mut out = String::new();
    out.push_str("=== PocketNPU Phase 5 Mapped Model Probe ===\n");
    out.push_str(&format!(
        "Model          : {} ({}) layers={} q_heads={} kv_heads={} head_dim={}\n",
        p.arch, p.rope_style, p.n_layers, p.n_heads, p.n_kv_heads, p.head_dim
    ));
    out.push_str(&format!(
        "Dimensions     : embed={} ffn={} vocab={} tied={} qkv_bias={} packed_tensors={}\n",
        p.embed_dim,
        p.ffn_dim,
        p.vocab_size,
        p.tie_word_embeddings,
        p.has_qkv_biases,
        p.packed_tensors_bound
    ));
    out.push_str(&format!(
        "Workspaces     : scratch={} KiB, probe_kv={} KiB\n",
        p.scratch_kib, p.kv_cache_kib
    ));
    out.push_str(&format!(
        "Layer 0 Parity : cos={:.6}, max_err={:.5}, elapsed={:.2} ms -> {}\n",
        p.layer0_cosine_vs_fp32_dequant,
        p.layer0_max_abs_err,
        p.layer0_ms,
        if p.layer0_passed { "PASS" } else { "FAIL" }
    ));
    out
}

// ---------------------------------------------------------------------------
// Clean deterministic FP32 reference model + synthetic multi-quant GGUF writer
// ---------------------------------------------------------------------------

struct RefLayerFp32 {
    attn_norm: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    wo: Vec<f32>,
    ffn_norm: Vec<f32>,
    w_gate: Vec<f32>,
    w_up: Vec<f32>,
    w_down: Vec<f32>,
}

struct RefTransformerFp32 {
    cfg: TransformerConfig,
    token_embd: Vec<f32>,
    layers: Vec<RefLayerFp32>,
    output_norm: Vec<f32>,
}

impl RefTransformerFp32 {
    fn forward_layer_fp32(
        &self,
        layer_idx: usize,
        hidden: &mut [f32],
        m_rows: usize,
        start_pos: usize,
        kv: &mut KvCache,
    ) -> Result<(), TransformerError> {
        let l = &self.layers[layer_idx];
        let d = self.cfg.embed_dim;
        let q_dim = self.cfg.n_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;

        let mut x_norm = vec![0.0f32; m_rows * d];
        for m in 0..m_rows {
            rmsnorm_into(
                &hidden[m * d..(m + 1) * d],
                &l.attn_norm,
                self.cfg.rms_norm_eps,
                &mut x_norm[m * d..(m + 1) * d],
            )?;
        }

        let mut q = fp32_matmul(&l.wq, q_dim, d, &x_norm, m_rows);
        let mut k = fp32_matmul(&l.wk, kv_dim, d, &x_norm, m_rows);
        let mut v = fp32_matmul(&l.wv, kv_dim, d, &x_norm, m_rows);

        if let Some(bq) = &l.bq {
            for m in 0..m_rows {
                add_assign(&mut q[m * q_dim..(m + 1) * q_dim], bq)?;
            }
        }
        if let Some(bk) = &l.bk {
            for m in 0..m_rows {
                add_assign(&mut k[m * kv_dim..(m + 1) * kv_dim], bk)?;
            }
        }
        if let Some(bv) = &l.bv {
            for m in 0..m_rows {
                add_assign(&mut v[m * kv_dim..(m + 1) * kv_dim], bv)?;
            }
        }

        rope_apply_ext_batch(
            &mut q,
            m_rows,
            self.cfg.n_heads,
            self.cfg.head_dim,
            self.cfg.rope_dim,
            start_pos,
            self.cfg.rope_freq_base,
            self.cfg.rope_style,
            self.cfg.rope_yarn.as_ref(),
        )?;
        apply_attention_temp_scale(
            &mut q,
            m_rows,
            q_dim,
            start_pos,
            self.cfg.attention_temp_scale,
            self.cfg.attention_temp_floor_scale,
        );
        rope_apply_ext_batch(
            &mut k,
            m_rows,
            self.cfg.n_kv_heads,
            self.cfg.head_dim,
            self.cfg.rope_dim,
            start_pos,
            self.cfg.rope_freq_base,
            self.cfg.rope_style,
            self.cfg.rope_yarn.as_ref(),
        )?;

        kv.append_kv(layer_idx, start_pos, m_rows, &k, &v)?;
        let mut attn_out = vec![0.0f32; m_rows * q_dim];
        crate::kv_cache::tiled_gqa_attention(
            kv,
            layer_idx,
            &q,
            start_pos,
            m_rows,
            self.cfg.n_heads,
            &mut attn_out,
            None,
        )?;
        let proj = fp32_matmul(&l.wo, d, q_dim, &attn_out, m_rows);
        add_assign(hidden, &proj)?;

        for m in 0..m_rows {
            rmsnorm_into(
                &hidden[m * d..(m + 1) * d],
                &l.ffn_norm,
                self.cfg.rms_norm_eps,
                &mut x_norm[m * d..(m + 1) * d],
            )?;
        }
        let mut gate = fp32_matmul(&l.w_gate, self.cfg.ffn_dim, d, &x_norm, m_rows);
        let up = fp32_matmul(&l.w_up, self.cfg.ffn_dim, d, &x_norm, m_rows);
        silu_mul_inplace(&mut gate, &up)?;
        let ffn_proj = fp32_matmul(&l.w_down, d, self.cfg.ffn_dim, &gate, m_rows);
        add_assign(hidden, &ffn_proj)?;
        Ok(())
    }

    fn project_logits(&self, last_hidden: &[f32]) -> Result<Vec<f32>, TransformerError> {
        let d = self.cfg.embed_dim;
        let mut norm = vec![0.0f32; d];
        rmsnorm_into(
            last_hidden,
            &self.output_norm,
            self.cfg.rms_norm_eps,
            &mut norm,
        )?;
        Ok(fp32_matmul(
            &self.token_embd,
            self.cfg.vocab_size,
            d,
            &norm,
            1,
        ))
    }

    fn forward_token_decode(
        &self,
        token_id: usize,
        pos: usize,
        kv: &mut KvCache,
    ) -> Result<Vec<f32>, TransformerError> {
        let d = self.cfg.embed_dim;
        let mut h = self.token_embd[token_id * d..(token_id + 1) * d].to_vec();
        for l in 0..self.layers.len() {
            self.forward_layer_fp32(l, &mut h, 1, pos, kv)?;
        }
        kv.set_seq_len(pos + 1)?;
        self.project_logits(&h)
    }
}

fn fp32_matmul(w: &[f32], rows: usize, cols: usize, act_m: &[f32], m_rows: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; m_rows * rows];
    for r in 0..rows {
        let w_row = &w[r * cols..(r + 1) * cols];
        for m in 0..m_rows {
            out[m * rows + r] = scalar_dot(w_row, &act_m[m * cols..(m + 1) * cols]);
        }
    }
    out
}

#[derive(Clone, Copy)]
pub enum SynthPreset {
    F32Exact,
    FastQ4KQ80,
    HighQ5KQ6K,
}

pub struct SyntheticTransformerFixture {
    pub gguf_bytes: Vec<u8>,
    ref_model: RefTransformerFp32,
}

pub fn build_synthetic_transformer_gguf(
    arch: &str,
    with_biases: bool,
    preset: SynthPreset,
    seed_salt: u64,
) -> SyntheticTransformerFixture {
    let n_layers = 2usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;
    let embed_dim = 256usize;
    let ffn_dim = 512usize;
    let vocab_size = 64usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;

    fn rng_vec(rng: &mut u64, len: usize, scale: f32) -> Vec<f32> {
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            *rng ^= *rng << 13;
            *rng ^= *rng >> 7;
            *rng ^= *rng << 17;
            let u = ((*rng & 0xFFFF) as f32 / 32767.5) - 1.0;
            v.push(u * scale);
        }
        v
    }
    fn rng_norm(rng: &mut u64, len: usize) -> Vec<f32> {
        rng_vec(rng, len, 0.25)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect()
    }

    let mut rng_state = 0x9E37_79B9_7F4A_7C15u64 ^ seed_salt.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let token_embd = rng_vec(&mut rng_state, vocab_size * embed_dim, 0.2);
    let output_norm = rng_norm(&mut rng_state, embed_dim);
    let mut ref_layers = Vec::with_capacity(n_layers);

    struct TensorEntry {
        name: String,
        dims: Vec<u64>,
        ggml_type: u32,
        bytes: Vec<u8>,
    }

    let quantize_matrix =
        |data: &[f32], rows: usize, cols: usize, quant: QuantType| -> (u32, Vec<u8>) {
            let mut bytes = Vec::new();
            for r in 0..rows {
                let row = &data[r * cols..(r + 1) * cols];
                match quant {
                    QuantType::Q4_K => bytes.extend_from_slice(&quantize_row_to_gguf_q4_k(row)),
                    QuantType::Q5_K => bytes.extend_from_slice(&quantize_row_to_gguf_q5_k(row)),
                    QuantType::Q6_K => bytes.extend_from_slice(&quantize_row_to_gguf_q6_k(row)),
                    QuantType::Q8_0 => bytes.extend_from_slice(&quantize_row_to_gguf_q8_0(row)),
                    _ => {
                        for &v in row {
                            bytes.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                }
            }
            let ggml_id = match quant {
                QuantType::Q8_0 => 8,
                QuantType::Q4_K => 12,
                QuantType::Q5_K => 13,
                QuantType::Q6_K => 14,
                _ => 0,
            };
            (ggml_id, bytes)
        };
    let f32_bytes = |data: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(data.len() * 4);
        for &v in data {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };

    let mut entries = Vec::new();
    let embd_q = match preset {
        SynthPreset::F32Exact => QuantType::F32,
        SynthPreset::FastQ4KQ80 => QuantType::Q8_0,
        SynthPreset::HighQ5KQ6K => QuantType::Q6_K,
    };
    let (embd_tid, embd_raw) = quantize_matrix(&token_embd, vocab_size, embed_dim, embd_q);
    entries.push(TensorEntry {
        name: "token_embd.weight".to_string(),
        dims: vec![embed_dim as u64, vocab_size as u64],
        ggml_type: embd_tid,
        bytes: embd_raw,
    });

    for l in 0..n_layers {
        let attn_norm = rng_norm(&mut rng_state, embed_dim);
        let wq = rng_vec(&mut rng_state, q_dim * embed_dim, 0.12);
        let wk = rng_vec(&mut rng_state, kv_dim * embed_dim, 0.12);
        let wv = rng_vec(&mut rng_state, kv_dim * embed_dim, 0.12);
        let wo = rng_vec(&mut rng_state, embed_dim * q_dim, 0.12);
        let ffn_norm = rng_norm(&mut rng_state, embed_dim);
        let w_gate = rng_vec(&mut rng_state, ffn_dim * embed_dim, 0.10);
        let w_up = rng_vec(&mut rng_state, ffn_dim * embed_dim, 0.10);
        let w_down = rng_vec(&mut rng_state, embed_dim * ffn_dim, 0.10);

        let bq = with_biases.then(|| rng_vec(&mut rng_state, q_dim, 0.04));
        let bk = with_biases.then(|| rng_vec(&mut rng_state, kv_dim, 0.04));
        let bv = with_biases.then(|| rng_vec(&mut rng_state, kv_dim, 0.04));

        let (q_fast, q_hi) = match preset {
            SynthPreset::F32Exact => (QuantType::F32, QuantType::F32),
            SynthPreset::FastQ4KQ80 => (QuantType::Q4_K, QuantType::Q8_0),
            SynthPreset::HighQ5KQ6K => (QuantType::Q5_K, QuantType::Q6_K),
        };

        entries.push(TensorEntry {
            name: format!("blk.{l}.attn_norm.weight"),
            dims: vec![embed_dim as u64],
            ggml_type: 0,
            bytes: f32_bytes(&attn_norm),
        });
        for (suffix, mat, rows, cols, qtype) in [
            ("attn_q.weight", &wq, q_dim, embed_dim, q_fast),
            ("attn_k.weight", &wk, kv_dim, embed_dim, q_hi),
            ("attn_v.weight", &wv, kv_dim, embed_dim, q_hi),
            ("attn_output.weight", &wo, embed_dim, q_dim, q_fast),
            ("ffn_gate.weight", &w_gate, ffn_dim, embed_dim, q_fast),
            ("ffn_up.weight", &w_up, ffn_dim, embed_dim, q_fast),
            ("ffn_down.weight", &w_down, embed_dim, ffn_dim, q_hi),
        ] {
            let (gid, raw) = quantize_matrix(mat, rows, cols, qtype);
            entries.push(TensorEntry {
                name: format!("blk.{l}.{suffix}"),
                dims: vec![cols as u64, rows as u64],
                ggml_type: gid,
                bytes: raw,
            });
        }
        if let Some(b) = &bq {
            entries.push(TensorEntry {
                name: format!("blk.{l}.attn_q.bias"),
                dims: vec![q_dim as u64],
                ggml_type: 0,
                bytes: f32_bytes(b),
            });
        }
        if let Some(b) = &bk {
            entries.push(TensorEntry {
                name: format!("blk.{l}.attn_k.bias"),
                dims: vec![kv_dim as u64],
                ggml_type: 0,
                bytes: f32_bytes(b),
            });
        }
        if let Some(b) = &bv {
            entries.push(TensorEntry {
                name: format!("blk.{l}.attn_v.bias"),
                dims: vec![kv_dim as u64],
                ggml_type: 0,
                bytes: f32_bytes(b),
            });
        }
        entries.push(TensorEntry {
            name: format!("blk.{l}.ffn_norm.weight"),
            dims: vec![embed_dim as u64],
            ggml_type: 0,
            bytes: f32_bytes(&ffn_norm),
        });

        ref_layers.push(RefLayerFp32 {
            attn_norm,
            wq,
            wk,
            wv,
            bq,
            bk,
            bv,
            wo,
            ffn_norm,
            w_gate,
            w_up,
            w_down,
        });
    }

    entries.push(TensorEntry {
        name: "output_norm.weight".to_string(),
        dims: vec![embed_dim as u64],
        ggml_type: 0,
        bytes: f32_bytes(&output_norm),
    });

    // Serialize GGUF v3 header + KV + tensor descriptors + aligned payloads.
    let rope_base = if arch == "qwen2" {
        1_000_000.0f32
    } else {
        10_000.0f32
    };
    let eps = if arch == "qwen2" { 1e-6f32 } else { 1e-5f32 };

    let mut hdr = Vec::new();
    let push_s = |out: &mut Vec<u8>, s: &str| {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    };
    let push_kv_u32 = |out: &mut Vec<u8>, k: &str, v: u32| {
        push_s(out, k);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    };
    let push_kv_f32 = |out: &mut Vec<u8>, k: &str, v: f32| {
        push_s(out, k);
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    };

    hdr.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // "GGUF"
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&15u64.to_le_bytes());

    push_s(&mut hdr, "general.architecture");
    hdr.extend_from_slice(&8u32.to_le_bytes());
    push_s(&mut hdr, arch);
    push_kv_u32(&mut hdr, &format!("{arch}.block_count"), n_layers as u32);
    push_kv_u32(
        &mut hdr,
        &format!("{arch}.attention.head_count"),
        n_heads as u32,
    );
    push_kv_u32(
        &mut hdr,
        &format!("{arch}.attention.head_count_kv"),
        n_kv_heads as u32,
    );
    push_kv_u32(
        &mut hdr,
        &format!("{arch}.attention.key_length"),
        head_dim as u32,
    );
    push_kv_u32(
        &mut hdr,
        &format!("{arch}.embedding_length"),
        embed_dim as u32,
    );
    push_kv_u32(
        &mut hdr,
        &format!("{arch}.feed_forward_length"),
        ffn_dim as u32,
    );
    push_kv_u32(&mut hdr, &format!("{arch}.vocab_size"), vocab_size as u32);
    push_kv_f32(
        &mut hdr,
        &format!("{arch}.attention.layer_norm_rms_epsilon"),
        eps,
    );
    push_kv_f32(&mut hdr, &format!("{arch}.rope.freq_base"), rope_base);

    push_s(&mut hdr, "tokenizer.ggml.model");
    hdr.extend_from_slice(&8u32.to_le_bytes());
    push_s(&mut hdr, "llama");

    let mut vocab_tokens: Vec<String> = vec![
        "<s>".into(),
        "</s>".into(),
        "\u{2581}".into(),
        "\u{2581}hello".into(),
        "\u{2581}world".into(),
        "\u{2581}pocket".into(),
        "\u{2581}npu".into(),
        "\u{2581}test".into(),
        ".".into(),
        ",".into(),
        "!".into(),
        "?".into(),
        "\n".into(),
        "<0x20>".into(),
    ];
    for ch in 'a'..='z' {
        vocab_tokens.push(ch.to_string());
    }
    for ch in '0'..='9' {
        vocab_tokens.push(ch.to_string());
    }
    for word in [
        "\u{2581}a",
        "\u{2581}the",
        "\u{2581}is",
        "\u{2581}ok",
        "ing",
        "ed",
        "er",
        "s",
    ] {
        vocab_tokens.push(word.into());
    }
    while vocab_tokens.len() < vocab_size {
        vocab_tokens.push(format!("tok{}", vocab_tokens.len()));
    }
    vocab_tokens.truncate(vocab_size);

    push_s(&mut hdr, "tokenizer.ggml.tokens");
    hdr.extend_from_slice(&9u32.to_le_bytes());
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&(vocab_size as u64).to_le_bytes());
    for t in &vocab_tokens {
        push_s(&mut hdr, t);
    }

    push_s(&mut hdr, "tokenizer.ggml.scores");
    hdr.extend_from_slice(&9u32.to_le_bytes());
    hdr.extend_from_slice(&6u32.to_le_bytes());
    hdr.extend_from_slice(&(vocab_size as u64).to_le_bytes());
    for i in 0..vocab_size {
        let sc = if (3..=7).contains(&i) { 4.0f32 } else { 0.0f32 };
        hdr.extend_from_slice(&sc.to_le_bytes());
    }

    push_kv_u32(&mut hdr, "tokenizer.ggml.bos_token_id", 0);
    push_kv_u32(&mut hdr, "tokenizer.ggml.eos_token_id", 1);

    let mut rel_offset = 0usize;
    for entry in &entries {
        push_s(&mut hdr, &entry.name);
        hdr.extend_from_slice(&(entry.dims.len() as u32).to_le_bytes());
        for &d in &entry.dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&entry.ggml_type.to_le_bytes());
        hdr.extend_from_slice(&(rel_offset as u64).to_le_bytes());
        let rem = entry.bytes.len() % DEFAULT_GGUF_ALIGNMENT;
        let aligned_len = if rem == 0 {
            entry.bytes.len()
        } else {
            entry.bytes.len() + (DEFAULT_GGUF_ALIGNMENT - rem)
        };
        rel_offset += aligned_len;
    }

    let hdr_rem = hdr.len() % DEFAULT_GGUF_ALIGNMENT;
    if hdr_rem != 0 {
        hdr.resize(hdr.len() + (DEFAULT_GGUF_ALIGNMENT - hdr_rem), 0);
    }

    for entry in &entries {
        hdr.extend_from_slice(&entry.bytes);
        let rem = entry.bytes.len() % DEFAULT_GGUF_ALIGNMENT;
        if rem != 0 {
            hdr.resize(hdr.len() + (DEFAULT_GGUF_ALIGNMENT - rem), 0);
        }
    }

    let cfg = TransformerConfig {
        arch: arch.to_string(),
        rope_style: RopeStyle::from_arch(arch),
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        embed_dim,
        ffn_dim,
        vocab_size,
        max_seq_len: 16,
        rms_norm_eps: eps,
        rope_freq_base: rope_base,
        rope_dim: head_dim,
        tie_word_embeddings: true,
        rope_yarn: None,
        attention_temp_scale: 0.0,
        attention_temp_floor_scale: 16384,
    };

    SyntheticTransformerFixture {
        gguf_bytes: hdr,
        ref_model: RefTransformerFp32 {
            cfg,
            token_embd,
            layers: ref_layers,
            output_norm,
        },
    }
}

pub struct TempFileGuard {
    pub path: PathBuf,
}

impl TempFileGuard {
    pub fn unique_path(dir: Option<&Path>, suffix: &str) -> PathBuf {
        let base = dir.map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        Self::path_at(&base, suffix, nanos)
    }

    // Clock resolution can be coarser than the interval between concurrent
    // requests. This sequence also separates sidecar staging file names.
    fn path_at(base: &Path, suffix: &str, nanos: u128) -> PathBuf {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        base.join(format!(
            "pocketnpu_{}_{nanos}_{seq}_{suffix}",
            std::process::id()
        ))
    }

    pub fn write_temp(dir: Option<&Path>, suffix: &str, bytes: &[u8]) -> std::io::Result<Self> {
        use std::io::{ErrorKind, Write};
        for _ in 0..16 {
            let path = Self::unique_path(dir, suffix);
            let mut file = match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(file) => file,
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            };
            // Only own paths we created. Close the handle before cleanup
            // on both success and failure, including Windows.
            let guard = Self { path };
            let result = file.write_all(bytes);
            drop(file);
            result?;
            return Ok(guard);
        }
        Err(ErrorKind::AlreadyExists.into())
    }

    pub fn path_only(dir: Option<&Path>, suffix: &str) -> Self {
        Self {
            path: Self::unique_path(dir, suffix),
        }
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pocketnpu_hw::HardwareProfile;

    #[test]
    fn concurrent_self_tests_do_not_share_a_clock_tick_path() {
        let mut names = std::collections::HashSet::new();
        for _ in 0..64 {
            let path = TempFileGuard::path_at(Path::new("."), "phase6_selftest.pnpu-pack", 42);
            assert!(names.insert(path.with_extension("pnpu-pack.tmp")));
            assert!(names.insert(path));
        }
        let guards: Vec<_> = std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..8u8)
                .map(|i| {
                    scope.spawn(move || {
                        TempFileGuard::write_temp(None, "phase6_selftest.gguf", &[i; 32]).unwrap()
                    })
                })
                .collect();
            jobs.into_iter().map(|j| j.join().unwrap()).collect()
        });
        for (i, guard) in guards.iter().enumerate() {
            assert_eq!(fs::read(&guard.path).unwrap(), [i as u8; 32]);
        }
    }

    #[test]
    fn transformer_parity_passes_for_llama_qwen2_and_pnpu_pack() {
        let hw = HardwareProfile::collect();
        let report = run_transformer_parity_suite(None, &hw.cpu.isa, &hw.memory, None, None)
            .expect("phase 5 parity suite");
        assert!(report.all_passed, "{}", format_transformer_report(&report));
        assert_eq!(report.cases.len(), 4);
        assert!(report.cases[3].used_pack);

        // Also test single-layer real-probe wrapper directly on the Qwen2 synthetic GGUF.
        let synth = build_synthetic_transformer_gguf("qwen2", true, SynthPreset::HighQ5KQ6K, 99);
        let guard = TempFileGuard::write_temp(None, "probe.gguf", &synth.gguf_bytes).unwrap();
        let guard_str = guard.path.to_string_lossy();
        let mapped = MappedGgufFile::open(&guard_str, &hw.memory, MemoryGatePolicy::Safe).unwrap();
        let probe =
            probe_mapped_gguf_transformer(&mapped, None, KvCacheDtype::Q8_0, 16, None, None)
                .unwrap();
        assert!(probe.layer0_passed);
        assert!(probe.has_qkv_biases);
        assert!(probe.tie_word_embeddings);
        assert!(probe.layer0_cosine_vs_fp32_dequant > 0.9999);
    }

    #[test]
    fn pack_from_same_layout_different_weights_falls_back_to_raw() {
        let hw = HardwareProfile::collect();
        let fixture = |seed| {
            let model =
                build_synthetic_transformer_gguf("qwen2", true, SynthPreset::FastQ4KQ80, seed);
            TempFileGuard::write_temp(None, "identity.gguf", &model.gguf_bytes).unwrap()
        };
        let a = fixture(11);
        let b = fixture(22);
        let open = |f: &TempFileGuard| {
            MappedGgufFile::open(
                &f.path.to_string_lossy(),
                &hw.memory,
                MemoryGatePolicy::Safe,
            )
            .unwrap()
        };
        let source = open(&a);
        let other = open(&b);
        assert_eq!(source.file_len(), other.file_len());
        let file = TempFileGuard::write_temp(None, "identity.pnpu-pack", &[]).unwrap();
        build_pnpu_pack_sidecar(
            &source,
            &file.path,
            &hw.cpu.isa,
            &hw.memory,
            MemoryGatePolicy::Safe,
        )
        .unwrap();
        let pack = MappedPnpuPack::open(
            &file.path.to_string_lossy(),
            &hw.memory,
            MemoryGatePolicy::Safe,
        )
        .unwrap();
        assert!(
            TransformerModel::bind(&source, Some(&pack))
                .unwrap()
                .packed_tensors_bound()
                > 0
        );
        assert_eq!(
            TransformerModel::bind(&other, Some(&pack))
                .unwrap()
                .packed_tensors_bound(),
            0
        );
    }

    #[test]
    fn chunked_prefill_matches_full_prefill_and_sequential_decode() {
        let hw = HardwareProfile::collect();
        let synth = build_synthetic_transformer_gguf("qwen2", true, SynthPreset::FastQ4KQ80, 77);
        let guard =
            TempFileGuard::write_temp(None, "chunked_prefill.gguf", &synth.gguf_bytes).unwrap();
        let guard_str = guard.path.to_string_lossy();
        let mapped = MappedGgufFile::open(&guard_str, &hw.memory, MemoryGatePolicy::Safe).unwrap();
        let model = TransformerModel::bind(&mapped, None).unwrap();
        let cfg = model.config().clone();
        let tokens = [2usize, 11, 23, 37, 41];

        let mut kv_full = KvCache::new(
            cfg.n_layers,
            16,
            cfg.n_kv_heads,
            cfg.head_dim,
            KvCacheDtype::Q8_0,
        )
        .unwrap();
        let mut scratch_full = TransformerScratch::new(&cfg, 8);
        let mut logits_full = vec![0.0f32; cfg.vocab_size];
        model
            .forward_tokens_logits(
                &tokens,
                0,
                &mut kv_full,
                &mut scratch_full,
                &mut logits_full,
                None,
                None,
            )
            .unwrap();

        let mut kv_chunk = KvCache::new(
            cfg.n_layers,
            16,
            cfg.n_kv_heads,
            cfg.head_dim,
            KvCacheDtype::Q8_0,
        )
        .unwrap();
        let mut scratch_chunk = TransformerScratch::new(&cfg, 2); // Forces 2 + 2 + 1 chunked prefill
        let mut logits_chunk = vec![0.0f32; cfg.vocab_size];
        model
            .forward_tokens_logits(
                &tokens,
                0,
                &mut kv_chunk,
                &mut scratch_chunk,
                &mut logits_chunk,
                None,
                None,
            )
            .unwrap();

        let chunk_stats = compute_parity_stats(&logits_full, &logits_chunk);
        assert!(
            chunk_stats.cosine_similarity > 0.99999 && chunk_stats.max_abs_err < 1e-3,
            "chunked vs full prefill mismatch: {:?}",
            chunk_stats
        );
        assert_eq!(kv_chunk.seq_len(), tokens.len());

        let mut kv_seq = KvCache::new(
            cfg.n_layers,
            16,
            cfg.n_kv_heads,
            cfg.head_dim,
            KvCacheDtype::Q8_0,
        )
        .unwrap();
        let mut scratch_seq = TransformerScratch::new(&cfg, 1);
        let mut logits_seq = vec![0.0f32; cfg.vocab_size];
        let mut verified = vec![0.0; tokens.len() * cfg.vocab_size];
        assert!(model
            .forward_verify_logits(
                &tokens,
                0,
                &mut kv_seq,
                &mut scratch_seq,
                &mut verified,
                None,
                || false
            )
            .is_err());
        assert!(model
            .forward_verify_logits(
                &tokens,
                0,
                &mut kv_seq,
                &mut scratch_full,
                &mut logits_seq,
                None,
                || false
            )
            .is_err());
        assert_eq!(kv_seq.seq_len(), 0);
        assert!(model
            .forward_verify_logits(
                &tokens,
                0,
                &mut kv_full,
                &mut scratch_full,
                &mut verified,
                None,
                || false
            )
            .unwrap());
        for (pos, &tok) in tokens.iter().enumerate() {
            model
                .forward_tokens_logits(
                    &[tok],
                    pos,
                    &mut kv_seq,
                    &mut scratch_seq,
                    &mut logits_seq,
                    None,
                    None,
                )
                .unwrap();
            let row = &verified[pos * cfg.vocab_size..(pos + 1) * cfg.vocab_size];
            let parity = compute_parity_stats(row, &logits_seq);
            assert!(
                parity.max_abs_err < 2e-3,
                "verification row {pos}: {parity:?}"
            );
        }
        let seq_stats = compute_parity_stats(&logits_full, &logits_seq);
        assert!(
            seq_stats.cosine_similarity > 0.9999 && seq_stats.max_abs_err < 2e-3,
            "sequential decode vs prefill mismatch: {:?}",
            seq_stats
        );
    }

    #[test]
    fn dense_q8_projection_keeps_fractional_activations_and_checks_geometry() {
        let weights = (0..7 * 64)
            .map(|i| ((i * 127 % 83) as f32 - 41.) / 64.)
            .collect::<Vec<_>>();
        let bytes = quantize_row_to_gguf_q8_0(&weights);
        let mut w = LinearWeight {
            #[cfg(target_arch = "aarch64")]
            stripes: Default::default(),
            #[cfg(target_arch = "aarch64")]
            mapped_stripes: None,
            precise_q8: true,
            quant: QuantType::Q8_0,
            raw_bytes: &bytes,
            rows: 7,
            cols: 64,
            packed: None,
        };
        let x = (0..64 * 3)
            .map(|i| ((i * 17 % 93) as f32 - 46.) / 47.)
            .collect::<Vec<_>>();
        let pool = ClusterPool::new(&[0, 1]);
        for n in [1, 3] {
            let expected = dequant_linear_ref(&w, &x, n).unwrap();
            let mut out = vec![f32::NAN; 7 * n];
            w.forward_q8_f32(&x, n, &mut out, Some(&pool)).unwrap();
            for (a, b) in out.iter().zip(expected) {
                assert!((a - b).abs() < 1e-5);
            }
        }
        // Force a queue chunk to straddle two matrices. Each destination
        // has its own leading dimension, including a short K/V projection.
        let mut short = LinearWeight {
            #[cfg(target_arch = "aarch64")]
            stripes: Default::default(),
            #[cfg(target_arch = "aarch64")]
            mapped_stripes: None,
            precise_q8: true,
            quant: QuantType::Q8_0,
            raw_bytes: &bytes[68..],
            rows: 3,
            cols: 64,
            packed: None,
        };
        for n in [1, 3] {
            let mut q = vec![f32::NAN; 7 * n];
            let mut k = vec![f32::NAN; 3 * n];
            let mut v = vec![f32::NAN; 7 * n];
            precise::project(
                &[&w, &short, &w],
                &mut [&mut q, &mut k, &mut v],
                &x,
                n,
                Some(&pool),
            )
            .unwrap();
            assert_eq!(q, v);
            for (a, b) in q.as_chunks::<7>().0.iter().zip(k.as_chunks::<3>().0) {
                assert_eq!(&a[1..4], b);
            }
        }
        struct Partial(usize);
        impl PrefillGemmBackend for Partial {
            fn try_gemm(
                &mut self,
                _: QuantType,
                _: &[u8],
                _: usize,
                _: usize,
                _: &[f32],
                _: usize,
                out: &mut [f32],
            ) -> Option<()> {
                self.0 += 1;
                out.fill(f32::NAN);
                (self.0 == 1).then_some(())
            }
        }
        let mut backend = Partial(0);
        let mut q = [0.; 21];
        let mut k = [0.; 9];
        let mut ref_q = [0.; 21];
        let mut ref_k = [0.; 9];
        precise::project(
            &[&w, &short],
            &mut [&mut ref_q, &mut ref_k],
            &x,
            3,
            Some(&pool),
        )
        .unwrap();
        forward_pair_or_triple(
            &[&w, &short],
            &mut [&mut q, &mut k],
            &x,
            64,
            3,
            &mut ActivationScratch::new(3, 64),
            Some(&pool),
            None,
            Some(&mut backend),
        )
        .unwrap();
        assert_eq!(backend.0, 2);
        assert_eq!(q, ref_q);
        assert_eq!(k, ref_k);
        short.cols = 32;
        let mut a = [42.; 7];
        assert!(precise::project(&[&w, &short], &mut [&mut a, &mut [0.; 3]], &x, 1, None).is_err());
        assert_eq!(a, [42.; 7]);
        assert!(w.forward_q8_f32(&x, 3, &mut [0.; 20], None).is_err());
        w.raw_bytes = &bytes[..bytes.len() - 1];
        assert!(w.forward_q8_f32(&x, 1, &mut [0.; 7], None).is_err());
    }

    #[test]
    #[ignore = "requires POCKETNPU_TEST_QWEN25_Q8 pointing to Qwen2.5-0.5B Q8_0 GGUF"]
    fn diag_qwen25_q8_0_reference_parity() {
        let path =
            std::env::var("POCKETNPU_TEST_QWEN25_Q8").expect("provide a Qwen2.5-0.5B Q8_0 GGUF");
        let model_path = path.as_str();
        let hw = HardwareProfile::collect();
        let mapped = MappedGgufFile::open(model_path, &hw.memory, MemoryGatePolicy::Safe).unwrap();
        let model = TransformerModel::bind(&mapped, None).unwrap();
        let cfg = model.config().clone();
        let mut reader = std::io::BufReader::new(fs::File::open(model_path).unwrap());
        let tok_data = crate::gguf::parse_gguf_tokenizer_reader(&mut reader).unwrap();
        let tok = crate::tokenizer::Tokenizer::from_gguf_data(&tok_data).unwrap();
        assert!(
            model.lm_head.precise_q8,
            "expected a dense Qwen2 Q8_0 checkpoint"
        );
        let prompt_str = "Read the following fictional hospital operations note. At 08:00 each morning, the North Clinic counts supplies in three rooms. Room One has 24 unopened boxes, Room Two has 18, and Room Three has 31. The team moves 7 boxes from Room Three to Room One, then logs every transfer in a shared inventory spreadsheet. No patient records are involved. Summarize the changes in three short points, then give the final total.";
        let prompt = tok.encode(prompt_str, false);
        eprintln!(
            "prompt_tokens={} first5={:?}",
            prompt.len(),
            &prompt[..5.min(prompt.len())]
        );

        let max_ctx = prompt.len() + 16;
        let mut kv_ref = Fp32RefKv::new(cfg.n_layers, max_ctx, cfg.n_kv_heads, cfg.head_dim);
        let mut hidden_ref = vec![0.0f32; prompt.len() * cfg.embed_dim];
        for (m, &t) in prompt.iter().enumerate() {
            model
                .lookup_token(
                    t,
                    &mut hidden_ref[m * cfg.embed_dim..(m + 1) * cfg.embed_dim],
                )
                .unwrap();
        }

        let pool4 = crate::pool::ClusterPool::for_inference(&[0, 1, 2, 3], false, false);
        let mut kv_st_f16 = KvCache::new(
            cfg.n_layers,
            max_ctx,
            cfg.n_kv_heads,
            cfg.head_dim,
            KvCacheDtype::F16,
        )
        .unwrap();
        let mut kv_4t_f16 = KvCache::new(
            cfg.n_layers,
            max_ctx,
            cfg.n_kv_heads,
            cfg.head_dim,
            KvCacheDtype::F16,
        )
        .unwrap();
        let mut kv_4t_q80 = KvCache::new(
            cfg.n_layers,
            max_ctx,
            cfg.n_kv_heads,
            cfg.head_dim,
            KvCacheDtype::Q8_0,
        )
        .unwrap();
        let mut sc_st = TransformerScratch::new(&cfg, prompt.len());
        let mut sc_4t_f16 = TransformerScratch::new(&cfg, prompt.len());
        let mut sc_4t_q80 = TransformerScratch::new(&cfg, prompt.len());
        let mut h_st = hidden_ref.clone();
        let mut h_4t_f16 = hidden_ref.clone();
        let mut h_4t_q80 = hidden_ref.clone();

        for l in 0..cfg.n_layers {
            model
                .reference_layer_fp32(l, &mut hidden_ref, prompt.len(), 0, &mut kv_ref)
                .unwrap();
            model
                .forward_layer(
                    l,
                    &mut h_st,
                    prompt.len(),
                    0,
                    &mut kv_st_f16,
                    &mut sc_st,
                    None,
                    None,
                )
                .unwrap();
            model
                .forward_layer(
                    l,
                    &mut h_4t_f16,
                    prompt.len(),
                    0,
                    &mut kv_4t_f16,
                    &mut sc_4t_f16,
                    Some(&pool4),
                    None,
                )
                .unwrap();
            model
                .forward_layer(
                    l,
                    &mut h_4t_q80,
                    prompt.len(),
                    0,
                    &mut kv_4t_q80,
                    &mut sc_4t_q80,
                    Some(&pool4),
                    None,
                )
                .unwrap();
            let s_st = compute_parity_stats(&hidden_ref, &h_st);
            let s_4f = compute_parity_stats(&hidden_ref, &h_4t_f16);
            let s_4q = compute_parity_stats(&hidden_ref, &h_4t_q80);
            let s_last_4f = compute_parity_stats(
                &hidden_ref[(prompt.len() - 1) * cfg.embed_dim..],
                &h_4t_f16[(prompt.len() - 1) * cfg.embed_dim..],
            );
            eprintln!(
                "L{:02}: 1T_F16 cos={:.6} max={:.4} | 4T_F16 cos={:.6} max={:.4} last_max={:.4} | 4T_Q80 cos={:.6} max={:.4}",
                l, s_st.cosine_similarity, s_st.max_abs_err,
                s_4f.cosine_similarity, s_4f.max_abs_err, s_last_4f.max_abs_err,
                s_4q.cosine_similarity, s_4q.max_abs_err
            );
        }

        let topk = |logits: &[f32]| -> Vec<(usize, f32)> {
            let mut v: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
            v.sort_by(|a, b| b.1.total_cmp(&a.1));
            v.truncate(5);
            v
        };

        let last_off = (prompt.len() - 1) * cfg.embed_dim;
        let l_ref0 = model
            .reference_project_logits_fp32(&hidden_ref[last_off..])
            .unwrap();
        let mut l_st0 = vec![0.0f32; cfg.vocab_size];
        let mut l_4f0 = vec![0.0f32; cfg.vocab_size];
        let mut l_4q0 = vec![0.0f32; cfg.vocab_size];
        let mut norm = vec![0.0f32; cfg.embed_dim];
        for (h, lout, p) in [
            (&h_st[last_off..], &mut l_st0, None),
            (&h_4t_f16[last_off..], &mut l_4f0, Some(&pool4)),
            (&h_4t_q80[last_off..], &mut l_4q0, Some(&pool4)),
        ] {
            rmsnorm_into(h, &model.output_norm, cfg.rms_norm_eps, &mut norm).unwrap();
            model
                .lm_head
                .forward::<dyn PrefillGemmBackend>(&norm, 1, lout, p, None, None)
                .unwrap();
        }
        eprintln!("step 0 ref top5  : {:?}", topk(&l_ref0));
        eprintln!(
            "step 0 1T_F16    : {:?} cos={:.6}",
            topk(&l_st0),
            compute_parity_stats(&l_ref0, &l_st0).cosine_similarity
        );
        eprintln!(
            "step 0 4T_F16    : {:?} cos={:.6}",
            topk(&l_4f0),
            compute_parity_stats(&l_ref0, &l_4f0).cosine_similarity
        );
        eprintln!(
            "step 0 4T_Q80    : {:?} cos={:.6}",
            topk(&l_4q0),
            compute_parity_stats(&l_ref0, &l_4q0).cosine_similarity
        );

        // Phase 1 fixed-prefix per-layer parity check at decode positions +1..+3 (token pos 97..99)
        {
            let fixed_prefix = [715usize, 16, 13];
            let mut h_r = vec![0.0f32; cfg.embed_dim];
            let mut h_f = vec![0.0f32; cfg.embed_dim];
            let mut h_q = vec![0.0f32; cfg.embed_dim];
            for (step_idx, &tok_id) in fixed_prefix.iter().enumerate() {
                let pos = prompt.len() + step_idx;
                model.lookup_token(tok_id, &mut h_r).unwrap();
                h_f.copy_from_slice(&h_r);
                h_q.copy_from_slice(&h_r);
                for l in 0..cfg.n_layers {
                    model
                        .reference_layer_fp32(l, &mut h_r, 1, pos, &mut kv_ref)
                        .unwrap();
                    model
                        .forward_layer(
                            l,
                            &mut h_f,
                            1,
                            pos,
                            &mut kv_4t_f16,
                            &mut sc_4t_f16,
                            Some(&pool4),
                            None,
                        )
                        .unwrap();
                    model
                        .forward_layer(
                            l,
                            &mut h_q,
                            1,
                            pos,
                            &mut kv_4t_q80,
                            &mut sc_4t_q80,
                            Some(&pool4),
                            None,
                        )
                        .unwrap();
                    if step_idx == 2 && (l == 0 || l == cfg.n_layers - 1) {
                        let sf = compute_parity_stats(&h_r, &h_f);
                        let sq = compute_parity_stats(&h_r, &h_q);
                        eprintln!(
                            "fixed step3 L{l:02}: F16 cos={:.6} max={:.4} | Q80 cos={:.6} max={:.4}",
                            sf.cosine_similarity, sf.max_abs_err, sq.cosine_similarity, sq.max_abs_err
                        );
                        assert!(
                            sf.cosine_similarity > 0.99999,
                            "F16 L{l:02} cos={}",
                            sf.cosine_similarity
                        );
                        assert!(
                            sq.cosine_similarity > 0.9999,
                            "Q80 L{l:02} cos={}",
                            sq.cosine_similarity
                        );
                    }
                }
                kv_4t_f16.set_seq_len(pos + 1).unwrap();
                kv_4t_q80.set_seq_len(pos + 1).unwrap();
                let l_ref_s = model.reference_project_logits_fp32(&h_r).unwrap();
                let mut l_f_s = vec![0.0f32; cfg.vocab_size];
                let mut l_q_s = vec![0.0f32; cfg.vocab_size];
                let mut norm_s = vec![0.0f32; cfg.embed_dim];
                for (h, lout) in [(&h_f, &mut l_f_s), (&h_q, &mut l_q_s)] {
                    rmsnorm_into(h, &model.output_norm, cfg.rms_norm_eps, &mut norm_s).unwrap();
                    model
                        .lm_head
                        .forward::<dyn PrefillGemmBackend>(
                            &norm_s,
                            1,
                            lout,
                            Some(&pool4),
                            None,
                            None,
                        )
                        .unwrap();
                }
                let q_cos = compute_parity_stats(&l_ref_s, &l_q_s).cosine_similarity;
                eprintln!(
                    "fixed step {} (pos={pos}): ref={:?} | F16={:?} | Q80={:?} (q_cos={q_cos:.6})",
                    step_idx + 1,
                    &topk(&l_ref_s)[..3],
                    &topk(&l_f_s)[..3],
                    &topk(&l_q_s)[..3],
                );
                assert!(q_cos > 0.9999, "step {} logit q_cos={q_cos}", step_idx + 1);
            }
        }

        // Step through greedy tokens for FP32 ref vs 4T_F16 vs 1T_F16 vs 4T_Q80 (using fresh KV for clean greedy rollout)
        let rollout = |label: &str, mode: usize| {
            let mut kvr = Fp32RefKv::new(cfg.n_layers, max_ctx, cfg.n_kv_heads, cfg.head_dim);
            let mut kva = KvCache::new(
                cfg.n_layers,
                max_ctx,
                cfg.n_kv_heads,
                cfg.head_dim,
                if mode == 3 {
                    KvCacheDtype::Q8_0
                } else {
                    KvCacheDtype::F16
                },
            )
            .unwrap();
            let mut sc = TransformerScratch::new(&cfg, prompt.len());
            let mut logits = vec![0.0f32; cfg.vocab_size];
            let p = if mode >= 2 { Some(&pool4) } else { None };
            let mut gen = Vec::new();
            let mut logits0 = if mode == 0 {
                model
                    .reference_tokens_logits_fp32(&prompt, 0, &mut kvr)
                    .unwrap()
            } else {
                model
                    .forward_tokens_logits(&prompt, 0, &mut kva, &mut sc, &mut logits, p, None)
                    .unwrap();
                logits.clone()
            };
            for step in 0..8 {
                let top = topk(&logits0);
                let next_tok = top[0].0;
                gen.push(next_tok);
                if step < 6 {
                    eprintln!("{label} step {step} top3: {:?}", &top[..3]);
                }
                if mode == 0 {
                    logits0 = model
                        .reference_tokens_logits_fp32(&[next_tok], prompt.len() + step, &mut kvr)
                        .unwrap();
                } else {
                    model
                        .forward_tokens_logits(
                            &[next_tok],
                            prompt.len() + step,
                            &mut kva,
                            &mut sc,
                            &mut logits,
                            p,
                            None,
                        )
                        .unwrap();
                    logits0.copy_from_slice(&logits);
                }
            }
            eprintln!("{label} gen={gen:?} text={:?}", tok.decode(&gen, false));
            gen
        };
        let expected = rollout("REF_FP32", 0);
        let single = rollout("1T_F16  ", 1);
        let multi = rollout("4T_F16  ", 2);
        let quantized = rollout("4T_Q80  ", 3);
        assert_eq!(single, expected, "single-thread F16 divergence");
        assert_eq!(multi, expected, "four-thread F16 divergence");
        assert_eq!(quantized, expected, "four-thread Q8 divergence");
    }
}
