//! Shared out-of-core / resident weight abstractions and staging helpers for bundled
//! Transformer and MoE architectures.
//!
//! Uniformly supports keeping shared/trunk matrices resident in RAM OR streaming them on demand
//! (whole tensor or row-chunked) through a bounded `LayerStagingArena`, plus zero-resident-RAM
//! single-row lookups (`token_embd`, `per_layer_token_embd`).

use std::sync::Arc;

use crate::bundle::{BundleError, ModelBundle, TensorLocation};
use crate::expert_store::ExpertStoreError;
use crate::gguf::GgufError;
use crate::kernels::{
    dequantize_row_to_f32, quantized_gemm_batch_shared, ActivationScratch, FusedProjection,
    KernelError,
};
use crate::kv_cache::KvCacheError;
use crate::pool::ClusterPool;
use crate::quant::QuantType;
use crate::tensor_store::LayerStagingArena;

/// Default maximum chunk byte budget when streaming huge 2D matrices (`output.weight`) via `LayerStagingArena`.
pub const DEFAULT_STREAM_CHUNK_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug)]
pub enum OutOfCoreError {
    Bundle(BundleError),
    ExpertStore(ExpertStoreError),
    Kernel(KernelError),
    KvCache(KvCacheError),
    Gguf(GgufError),
    MissingTensor(String),
    InvalidShape(String),
}

impl From<BundleError> for OutOfCoreError {
    fn from(e: BundleError) -> Self {
        Self::Bundle(e)
    }
}

impl From<ExpertStoreError> for OutOfCoreError {
    fn from(e: ExpertStoreError) -> Self {
        Self::ExpertStore(e)
    }
}

impl From<KernelError> for OutOfCoreError {
    fn from(e: KernelError) -> Self {
        Self::Kernel(e)
    }
}

impl From<KvCacheError> for OutOfCoreError {
    fn from(e: KvCacheError) -> Self {
        Self::KvCache(e)
    }
}

impl From<GgufError> for OutOfCoreError {
    fn from(e: GgufError) -> Self {
        Self::Gguf(e)
    }
}

impl std::fmt::Display for OutOfCoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bundle(e) => write!(f, "bundle error: {e}"),
            Self::ExpertStore(e) => write!(f, "expert store error: {e}"),
            Self::Kernel(e) => write!(f, "kernel error: {e}"),
            Self::KvCache(e) => write!(f, "kv cache error: {e}"),
            Self::Gguf(e) => write!(f, "gguf error: {e}"),
            Self::MissingTensor(name) => write!(f, "missing required tensor '{name}'"),
            Self::InvalidShape(msg) => write!(f, "invalid tensor shape: {msg}"),
        }
    }
}

impl std::error::Error for OutOfCoreError {}

/// Linear matrix `[rows, cols]` (`ne = [cols, rows]`) either resident in memory or streamed from a `ModelBundle`.
#[derive(Clone)]
pub enum BundleWeight {
    Resident {
        quant: QuantType,
        bytes: Vec<u8>,
        rows: usize,
        cols: usize,
    },
    Streamed {
        bundle: Arc<ModelBundle>,
        name: String,
        quant: QuantType,
        rows: usize,
        cols: usize,
        row_bytes: usize,
    },
}

impl BundleWeight {
    /// Bind a matrix tensor from `bundle`, verifying exact row/col geometry against `expected_rows`/`expected_cols`.
    pub fn load(
        bundle: &Arc<ModelBundle>,
        name: &str,
        expected_rows: usize,
        expected_cols: usize,
        resident: bool,
    ) -> Result<Self, OutOfCoreError> {
        let loc = bundle
            .tensor(name)
            .ok_or_else(|| OutOfCoreError::MissingTensor(name.to_string()))?;
        let (rows, cols, row_bytes) =
            validate_mat_location(name, loc, expected_rows, expected_cols)?;
        if resident {
            let bytes = bundle.read_tensor_alloc(name)?;
            Ok(Self::Resident {
                quant: loc.quant_type,
                bytes,
                rows,
                cols,
            })
        } else {
            Ok(Self::Streamed {
                bundle: Arc::clone(bundle),
                name: name.to_string(),
                quant: loc.quant_type,
                rows,
                cols,
                row_bytes,
            })
        }
    }

    pub fn try_load(
        bundle: &Arc<ModelBundle>,
        name: &str,
        expected_rows: usize,
        expected_cols: usize,
        resident: bool,
    ) -> Result<Option<Self>, OutOfCoreError> {
        if bundle.tensor(name).is_none() {
            return Ok(None);
        }
        Ok(Some(Self::load(
            bundle,
            name,
            expected_rows,
            expected_cols,
            resident,
        )?))
    }

    pub fn rows(&self) -> usize {
        match self {
            Self::Resident { rows, .. } | Self::Streamed { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Resident { cols, .. } | Self::Streamed { cols, .. } => *cols,
        }
    }

    pub fn resident_bytes(&self) -> usize {
        match self {
            Self::Resident { bytes, .. } => bytes.len(),
            Self::Streamed { .. } => 0,
        }
    }

    /// Execute `out_m[t * rows .. (t + 1) * rows] = W * act_m[t * cols .. (t + 1) * cols]` across `m_rows` tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch(
        &self,
        act_m: &[f32],
        m_rows: usize,
        out_m: &mut [f32],
        arena: Option<&LayerStagingArena>,
        act_scratch: &mut ActivationScratch,
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
    ) -> Result<(), OutOfCoreError> {
        if m_rows == 0 {
            return Ok(());
        }
        let rows = self.rows();
        let cols = self.cols();
        if act_m.len() < m_rows * cols || out_m.len() < m_rows * rows {
            return Err(OutOfCoreError::InvalidShape(format!(
                "forward_batch mismatch: expected act={} out={}, got act={} out={}",
                m_rows * cols,
                m_rows * rows,
                act_m.len(),
                out_m.len()
            )));
        }

        match self {
            Self::Resident { quant, bytes, .. } => {
                let mut fused = [FusedProjection {
                    quant: *quant,
                    weights_raw: bytes,
                    packed_payload: None,
                    packed_stride: 0,
                    rows,
                    out_m: &mut out_m[..m_rows * rows],
                }];
                quantized_gemm_batch_shared(
                    act_m,
                    cols,
                    m_rows,
                    &mut fused,
                    act_scratch,
                    pool,
                    core_weights,
                )?;
                Ok(())
            }
            Self::Streamed {
                bundle,
                name,
                quant,
                row_bytes,
                ..
            } => {
                let total_bytes = rows * *row_bytes;
                if total_bytes <= DEFAULT_STREAM_CHUNK_BYTES {
                    if let Some(a) = arena {
                        let idx = a.stage_tensor(bundle, name)?;
                        let mut err: Option<KernelError> = None;
                        a.with_staged(idx, total_bytes, |raw| {
                            let mut fused = [FusedProjection {
                                quant: *quant,
                                weights_raw: raw,
                                packed_payload: None,
                                packed_stride: 0,
                                rows,
                                out_m: &mut out_m[..m_rows * rows],
                            }];
                            if let Err(e) = quantized_gemm_batch_shared(
                                act_m,
                                cols,
                                m_rows,
                                &mut fused,
                                act_scratch,
                                pool,
                                core_weights,
                            ) {
                                err = Some(e);
                            }
                        });
                        if let Some(e) = err {
                            return Err(e.into());
                        }
                        return Ok(());
                    }
                }

                // Chunked out-of-core GEMM keeping peak staging RAM bounded for huge matrices.
                let chunk_rows = (DEFAULT_STREAM_CHUNK_BYTES / (*row_bytes).max(1)).clamp(1, rows);
                let mut local_arena_opt = None;
                let a = match arena {
                    Some(a) => a,
                    None => local_arena_opt
                        .get_or_insert_with(|| LayerStagingArena::new(chunk_rows * *row_bytes)),
                };
                let mut chunk_out = if m_rows > 1 {
                    vec![0.0f32; m_rows * chunk_rows]
                } else {
                    Vec::new()
                };
                let mut r0 = 0usize;
                while r0 < rows {
                    let rc = (rows - r0).min(chunk_rows);
                    let byte_off = (r0 as u64) * (*row_bytes as u64);
                    let byte_len = rc * *row_bytes;
                    let idx = a.stage_slice(bundle, name, byte_off, byte_len)?;
                    let mut err: Option<KernelError> = None;
                    if m_rows == 1 {
                        a.with_staged(idx, byte_len, |raw| {
                            let mut fused = [FusedProjection {
                                quant: *quant,
                                weights_raw: raw,
                                packed_payload: None,
                                packed_stride: 0,
                                rows: rc,
                                out_m: &mut out_m[r0..r0 + rc],
                            }];
                            if let Err(e) = quantized_gemm_batch_shared(
                                act_m,
                                cols,
                                1,
                                &mut fused,
                                act_scratch,
                                pool,
                                core_weights,
                            ) {
                                err = Some(e);
                            }
                        });
                    } else {
                        a.with_staged(idx, byte_len, |raw| {
                            let mut fused = [FusedProjection {
                                quant: *quant,
                                weights_raw: raw,
                                packed_payload: None,
                                packed_stride: 0,
                                rows: rc,
                                out_m: &mut chunk_out[..m_rows * rc],
                            }];
                            if let Err(e) = quantized_gemm_batch_shared(
                                act_m,
                                cols,
                                m_rows,
                                &mut fused,
                                act_scratch,
                                pool,
                                core_weights,
                            ) {
                                err = Some(e);
                            }
                        });
                        for t in 0..m_rows {
                            out_m[t * rows + r0..t * rows + r0 + rc]
                                .copy_from_slice(&chunk_out[t * rc..(t + 1) * rc]);
                        }
                    }
                    if let Some(e) = err {
                        return Err(e.into());
                    }
                    r0 += rc;
                }
                Ok(())
            }
        }
    }

    /// Dequantize the entire matrix into row-major FP32 (`[rows, cols]`) for test reference parity checks.
    pub fn to_f32_ref(&self) -> Result<Vec<f32>, OutOfCoreError> {
        let rows = self.rows();
        let cols = self.cols();
        let mut out = vec![0.0f32; rows * cols];
        match self {
            Self::Resident { quant, bytes, .. } => {
                let rb = quant
                    .tensor_nbytes(cols as u64)
                    .ok_or(KernelError::UnsupportedQuant(*quant))?
                    as usize;
                for r in 0..rows {
                    dequantize_row_to_f32(
                        *quant,
                        &bytes[r * rb..(r + 1) * rb],
                        cols,
                        &mut out[r * cols..(r + 1) * cols],
                    )?;
                }
            }
            Self::Streamed {
                bundle,
                name,
                quant,
                row_bytes,
                ..
            } => {
                let raw = bundle.read_tensor_alloc(name)?;
                for r in 0..rows {
                    dequantize_row_to_f32(
                        *quant,
                        &raw[r * *row_bytes..(r + 1) * *row_bytes],
                        cols,
                        &mut out[r * cols..(r + 1) * cols],
                    )?;
                }
            }
        }
        Ok(out)
    }
}

pub(crate) fn validate_mat_location(
    name: &str,
    loc: &TensorLocation,
    expected_rows: usize,
    expected_cols: usize,
) -> Result<(usize, usize, usize), OutOfCoreError> {
    let cols = loc.dims.first().copied().unwrap_or(0);
    let rows = loc.dims.get(1).copied().unwrap_or(1);
    if rows != expected_rows as u64 || cols != expected_cols as u64 {
        return Err(OutOfCoreError::InvalidShape(format!(
            "tensor '{name}' dims {:?}, expected [cols={}, rows={}]",
            loc.dims, expected_cols, expected_rows
        )));
    }
    let row_bytes = loc
        .quant_type
        .tensor_nbytes(cols)
        .ok_or(KernelError::UnsupportedQuant(loc.quant_type))?;
    let expected_bytes = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| OutOfCoreError::InvalidShape(format!("byte overflow for '{name}'")))?;
    let row_bytes = usize::try_from(row_bytes)
        .map_err(|_| OutOfCoreError::InvalidShape(format!("row overflow for '{name}'")))?;
    if loc.byte_size < expected_bytes {
        return Err(OutOfCoreError::InvalidShape(format!(
            "tensor '{name}' truncated: byte_size={} < expected={}",
            loc.byte_size, expected_bytes
        )));
    }
    Ok((expected_rows, expected_cols, row_bytes))
}

/// Read and dequantize any small tensor (1D norm/bias or 2D conv kernel) into contiguous FP32.
pub fn read_f32_tensor_from_bundle(
    bundle: &ModelBundle,
    name: &str,
    expected_numel: usize,
) -> Result<Vec<f32>, OutOfCoreError> {
    let loc = bundle
        .tensor(name)
        .ok_or_else(|| OutOfCoreError::MissingTensor(name.to_string()))?;
    if (loc.numel as usize) != expected_numel {
        return Err(OutOfCoreError::InvalidShape(format!(
            "tensor '{name}' numel={}, expected {expected_numel}",
            loc.numel
        )));
    }
    let cols = loc.dims.first().copied().unwrap_or(0) as usize;
    let rows = loc.numel as usize / cols.max(1);
    let raw = bundle.read_tensor_alloc(name)?;
    let row_bytes = loc
        .quant_type
        .tensor_nbytes(cols as u64)
        .ok_or(KernelError::UnsupportedQuant(loc.quant_type))? as usize;
    let mut out = vec![0.0f32; expected_numel];
    for r in 0..rows {
        dequantize_row_to_f32(
            loc.quant_type,
            &raw[r * row_bytes..(r + 1) * row_bytes],
            cols,
            &mut out[r * cols..(r + 1) * cols],
        )?;
    }
    Ok(out)
}

/// Out-of-core single-row lookup `[row_idx, :]` via `ModelBundle::read_tensor_slice` without loading
/// large embedding tables (`token_embd`, `per_layer_token_embd`) into RAM.
pub fn lookup_row_from_bundle(
    bundle: &ModelBundle,
    name: &str,
    rows: usize,
    cols: usize,
    row_idx: usize,
    out_f32: &mut [f32],
    row_scratch: &mut Vec<u8>,
) -> Result<(), OutOfCoreError> {
    let loc = bundle
        .tensor(name)
        .ok_or_else(|| OutOfCoreError::MissingTensor(name.to_string()))?;
    if row_idx >= rows || out_f32.len() < cols {
        return Err(OutOfCoreError::InvalidShape(format!(
            "row lookup '{name}' row={row_idx}/{rows} out_len={}/{}",
            out_f32.len(),
            cols
        )));
    }
    let row_bytes = loc
        .quant_type
        .tensor_nbytes(cols as u64)
        .ok_or(KernelError::UnsupportedQuant(loc.quant_type))? as usize;
    if row_scratch.len() < row_bytes {
        row_scratch.resize(row_bytes, 0);
    }
    let rel_off = (row_idx as u64) * (row_bytes as u64);
    bundle.read_tensor_slice(name, rel_off, &mut row_scratch[..row_bytes])?;
    dequantize_row_to_f32(
        loc.quant_type,
        &row_scratch[..row_bytes],
        cols,
        &mut out_f32[..cols],
    )?;
    Ok(())
}
