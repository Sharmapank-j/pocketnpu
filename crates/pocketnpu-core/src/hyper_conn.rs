//! Hyper-Connections (`hc = 4`) multi-stream residual mixing, injection, and head aggregation.

use std::sync::Arc;

use crate::bundle::{ModelBundle, TensorLocation};
use crate::bundle_weights::{
    read_f32_tensor_from_bundle, validate_mat_location, BundleWeight, OutOfCoreError,
};
use crate::kernels::{dequantize_row_to_f32, ActivationScratch};
use crate::ops::{grouped_rmsnorm_into, sigmoid_f32, silu_f32};
use crate::pool::ClusterPool;
use crate::quant::QuantType;
use crate::tensor_store::LayerStagingArena;

/// Loaded Hyper-Connections mixer weights for attention, FFN, or output head.
pub struct HcMixWeights {
    pub hc: usize,
    pub n_embd: usize,
    pub low_rank: usize,
    pub has_inject: bool,
    pub norm: Vec<f32>,
    pub down_inject: BundleWeight,
    pub up: BundleWeight,
}

// A split tensor must occupy exactly its rows. Trailing bytes in the down
// matrix would move the first injection row when concatenating equal formats.
fn split_row_bytes(
    name: &str,
    loc: &TensorLocation,
    rows: usize,
    cols: usize,
) -> Result<usize, OutOfCoreError> {
    let (_, _, stride) = validate_mat_location(name, loc, rows, cols)?;
    if stride == 0
        || loc.dims.iter().skip(2).any(|&d| d != 1)
        || rows.checked_mul(cols).map(|n| n as u64) != Some(loc.numel)
        || rows.checked_mul(stride).map(|n| n as u64) != Some(loc.byte_size)
        || loc.byte_size > isize::MAX as u64
    {
        return Err(OutOfCoreError::InvalidShape(format!(
            "invalid split tensor layout for '{name}'"
        )));
    }
    Ok(stride)
}

impl HcMixWeights {
    /// Load `blk.{il}.hc_{kind}_{norm,down_inject,up}` or `output_hc_{norm,down,up}`.
    pub fn load(
        bundle: &Arc<ModelBundle>,
        prefix: &str,
        hc: usize,
        n_embd: usize,
        low_rank: usize,
        has_inject: bool,
        resident: bool,
    ) -> Result<Self, OutOfCoreError> {
        let invalid =
            || OutOfCoreError::InvalidShape(format!("invalid mixer dimensions for '{prefix}'"));
        let hc_dim = hc
            .checked_mul(n_embd)
            .filter(|&d| d != 0)
            .ok_or_else(invalid)?;
        let down_rows = low_rank
            .checked_add(if has_inject { hc } else { 0 })
            .ok_or_else(invalid)?;
        let norm_name = format!("{prefix}_norm.weight");
        let up_name = format!("{prefix}_up.weight");
        let norm = read_f32_tensor_from_bundle(bundle, &norm_name, hc_dim)?;
        let up = BundleWeight::load(bundle, &up_name, hc_dim, low_rank, resident)?;

        let di_name = format!("{prefix}_down_inject.weight");
        let down_inject = if has_inject && bundle.tensor(&di_name).is_none() {
            // Legacy fallback when checkpoint stores separate `down` + `inject` tensors.
            let down_only = format!("{prefix}_down.weight");
            let inj_only = format!("{prefix}_inject.weight");
            let d_loc = bundle
                .tensor(&down_only)
                .ok_or_else(|| OutOfCoreError::MissingTensor(down_only.clone()))?;
            let i_loc = bundle
                .tensor(&inj_only)
                .ok_or_else(|| OutOfCoreError::MissingTensor(inj_only.clone()))?;
            let d_rb = split_row_bytes(&down_only, d_loc, low_rank, hc_dim)?;
            let i_rb = split_row_bytes(&inj_only, i_loc, hc, hc_dim)?;
            if d_loc.quant_type == i_loc.quant_type {
                let len = down_rows.checked_mul(d_rb).ok_or_else(invalid)?;
                let mut combined = Vec::new();
                combined.try_reserve_exact(len).map_err(|_| invalid())?;
                combined.resize(len, 0);
                let (down, inject) = combined.split_at_mut(low_rank * d_rb);
                bundle.read_tensor_slice(&down_only, 0, down)?;
                bundle.read_tensor_slice(&inj_only, 0, inject)?;
                BundleWeight::Resident {
                    quant: d_loc.quant_type,
                    bytes: combined,
                    rows: down_rows,
                    cols: hc_dim,
                }
            } else {
                // Decode one row at a time to avoid keeping two full F32 matrices.
                let len = down_rows
                    .checked_mul(hc_dim)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(invalid)?;
                let mut raw_f32 = Vec::new();
                raw_f32.try_reserve_exact(len).map_err(|_| invalid())?;
                let mut row = vec![0.0f32; hc_dim];
                for (name, quant, stride) in [
                    (&down_only, d_loc.quant_type, d_rb),
                    (&inj_only, i_loc.quant_type, i_rb),
                ] {
                    let bytes = bundle.read_tensor_alloc(name)?;
                    for src in bytes.chunks_exact(stride) {
                        dequantize_row_to_f32(quant, src, hc_dim, &mut row)?;
                        for v in &row {
                            raw_f32.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                }
                BundleWeight::Resident {
                    quant: QuantType::F32,
                    bytes: raw_f32,
                    rows: down_rows,
                    cols: hc_dim,
                }
            }
        } else {
            let down_name = if has_inject {
                di_name
            } else {
                format!("{prefix}_down.weight")
            };
            BundleWeight::load(bundle, &down_name, down_rows, hc_dim, resident)?
        };

        Ok(Self {
            hc,
            n_embd,
            low_rank,
            has_inject,
            norm,
            down_inject,
            up,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        self.norm.len() * 4 + self.down_inject.resident_bytes() + self.up.resident_bytes()
    }
}

/// Initialize hyper-connection streams `res_hc[m_rows, hc, n_embd]` by repeating each token's
/// `[n_embd]` embedding across all `hc` streams.
pub fn hc_init_streams(
    tok_embd: &[f32],
    m_rows: usize,
    hc: usize,
    n_embd: usize,
    res_hc_out: &mut [f32],
) -> Result<(), OutOfCoreError> {
    let hc_dim = hc * n_embd;
    if tok_embd.len() < m_rows * n_embd || res_hc_out.len() < m_rows * hc_dim {
        return Err(OutOfCoreError::InvalidShape(format!(
            "hc_init_streams mismatch: m={m_rows} hc={hc} d={n_embd}"
        )));
    }
    for t in 0..m_rows {
        let src = &tok_embd[t * n_embd..(t + 1) * n_embd];
        for c in 0..hc {
            let dst = &mut res_hc_out[t * hc_dim + c * n_embd..t * hc_dim + (c + 1) * n_embd];
            dst.copy_from_slice(src);
        }
    }
    Ok(())
}

/// Execute `build_hc_mix` across `m_rows` tokens:
/// 1. Per-branch RMSNorm on each `[n_embd]` stream of `res_hc` -> `xn[hc * n_embd]`.
/// 2. `lo_inj = (W_down_inject * xn) / hc`; `lo = silu(lo_inj[0..low_rank])`; `inject = lo_inj[low_rank..]`.
/// 3. `gate = sigmoid(W_up * lo)`.
/// 4. `cur_out[i] = mean_{c=0..hc} (xn[c, i] * gate[c, i])`.
#[allow(clippy::too_many_arguments)]
pub fn hc_mix_batch(
    weights: &HcMixWeights,
    res_hc: &[f32],
    m_rows: usize,
    rms_eps: f32,
    cur_out: &mut [f32],
    mut inject_out: Option<&mut [f32]>,
    arena: Option<&LayerStagingArena>,
    act_scratch: &mut ActivationScratch,
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
) -> Result<(), OutOfCoreError> {
    if m_rows == 0 {
        return Ok(());
    }
    let hc = weights.hc;
    let d = weights.n_embd;
    let hc_dim = hc * d;
    let low_rank = weights.low_rank;
    let down_rows = weights.down_inject.rows();
    if res_hc.len() < m_rows * hc_dim || cur_out.len() < m_rows * d {
        return Err(OutOfCoreError::InvalidShape(
            "hc_mix_batch buffer too small".into(),
        ));
    }
    if weights.has_inject {
        if let Some(ref inj) = inject_out {
            if inj.len() < m_rows * hc {
                return Err(OutOfCoreError::InvalidShape(
                    "hc_mix_batch inject_out too small".into(),
                ));
            }
        }
    }

    let mut xn = vec![0.0f32; m_rows * hc_dim];
    for t in 0..m_rows {
        let base = t * hc_dim;
        grouped_rmsnorm_into(
            &res_hc[base..base + hc_dim],
            &weights.norm,
            d,
            hc,
            rms_eps,
            &mut xn[base..base + hc_dim],
        )?;
    }

    let mut lo_inj = vec![0.0f32; m_rows * down_rows];
    weights.down_inject.forward_batch(
        &xn,
        m_rows,
        &mut lo_inj,
        arena,
        act_scratch,
        pool,
        core_weights,
    )?;

    let inv_hc = 1.0f32 / (hc as f32);
    let mut lo = vec![0.0f32; m_rows * low_rank];
    for t in 0..m_rows {
        let src = &lo_inj[t * down_rows..(t + 1) * down_rows];
        for i in 0..low_rank {
            lo[t * low_rank + i] = silu_f32(src[i] * inv_hc);
        }
        if weights.has_inject {
            if let Some(ref mut inj) = inject_out {
                for c in 0..hc {
                    inj[t * hc + c] = src[low_rank + c] * inv_hc;
                }
            }
        }
    }

    let mut gates = vec![0.0f32; m_rows * hc_dim];
    weights.up.forward_batch(
        &lo,
        m_rows,
        &mut gates,
        arena,
        act_scratch,
        pool,
        core_weights,
    )?;

    for t in 0..m_rows {
        let x_tok = &xn[t * hc_dim..(t + 1) * hc_dim];
        let g_tok = &gates[t * hc_dim..(t + 1) * hc_dim];
        let out_tok = &mut cur_out[t * d..(t + 1) * d];
        out_tok.fill(0.0);
        for c in 0..hc {
            let xc = &x_tok[c * d..(c + 1) * d];
            let gc = &g_tok[c * d..(c + 1) * d];
            for i in 0..d {
                out_tok[i] += xc[i] * sigmoid_f32(gc[i]);
            }
        }
        for v in out_tok.iter_mut() {
            *v *= inv_hc;
        }
    }
    Ok(())
}

/// Apply `res_hc[:, c] += 2.0 * sigmoid(inject[c]) * block_out` across `m_rows` tokens.
pub fn hc_combine_batch_inplace(
    res_hc: &mut [f32],
    block_out: &[f32],
    inject: &[f32],
    m_rows: usize,
    hc: usize,
    n_embd: usize,
) -> Result<(), OutOfCoreError> {
    let hc_dim = hc * n_embd;
    if res_hc.len() < m_rows * hc_dim
        || block_out.len() < m_rows * n_embd
        || inject.len() < m_rows * hc
    {
        return Err(OutOfCoreError::InvalidShape(
            "hc_combine_batch_inplace mismatch".into(),
        ));
    }
    for t in 0..m_rows {
        let src = &block_out[t * n_embd..(t + 1) * n_embd];
        for c in 0..hc {
            let w = 2.0f32 * sigmoid_f32(inject[t * hc + c]);
            let dst = &mut res_hc[t * hc_dim + c * n_embd..t * hc_dim + (c + 1) * n_embd];
            for i in 0..n_embd {
                dst[i] += w * src[i];
            }
        }
    }
    Ok(())
}

/// Helper converting an FP32 slice into packed little-endian `F32` bytes for tests.
#[cfg(test)]
pub(crate) fn f32_bytes_mat(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{compute_parity_stats, quantize_row_to_gguf_q8_0};
    use crate::ops::rmsnorm_scalar;

    #[test]
    fn split_weights_validate_geometry_and_exact_row_lengths() {
        let mut loc = TensorLocation {
            component_idx: 0,
            provider: Arc::new(crate::storage_provider::InMemoryStorageProvider::new(
                "mix",
                vec![],
            )),
            abs_offset: 0,
            byte_size: 68,
            quant_type: QuantType::Q8_0,
            dims: vec![32, 2],
            numel: 64,
        };
        assert_eq!(split_row_bytes("down", &loc, 2, 32).unwrap(), 34);
        assert!(split_row_bytes("down", &loc, 1, 32).is_err());
        assert!(split_row_bytes("inject", &loc, 2, 31).is_err());
        for bad_size in [67, 69, u64::MAX] {
            loc.byte_size = bad_size;
            assert!(split_row_bytes("inject", &loc, 2, 32).is_err());
        }
        loc.quant_type = QuantType::F16;
        loc.byte_size = 128;
        assert_eq!(split_row_bytes("inject", &loc, 2, 32).unwrap(), 64);
        loc.dims.push(2);
        assert!(split_row_bytes("inject", &loc, 2, 32).is_err());
        loc.dims.pop();
        loc.quant_type = QuantType::Unknown(31337);
        assert!(split_row_bytes("down", &loc, 2, 32).is_err());
        loc.quant_type = QuantType::F32;
        loc.dims = vec![32, usize::MAX as u64];
        loc.byte_size = u64::MAX;
        assert!(split_row_bytes("down", &loc, usize::MAX, 32).is_err());
    }

    #[test]
    fn hc_mix_and_combine_match_fp32_reference() {
        let hc = 4usize;
        let d = 32usize;
        let hc_dim = hc * d;
        let low_rank = 16usize;
        let m_rows = 2usize;
        let rms_eps = 1e-6;

        let tok_embd: Vec<f32> = (0..m_rows * d)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) * 0.08)
            .collect();
        let mut res_hc = vec![0.0f32; m_rows * hc_dim];
        hc_init_streams(&tok_embd, m_rows, hc, d, &mut res_hc).unwrap();
        for (i, v) in res_hc.iter_mut().enumerate() {
            *v += ((i % 9) as f32 - 4.0) * 0.03;
        }

        let norm_w: Vec<f32> = (0..hc_dim).map(|i| 0.8 + (i % 5) as f32 * 0.1).collect();
        let down_f32: Vec<f32> = (0..(low_rank + hc) * hc_dim)
            .map(|i| (((i * 13 % 29) as f32) - 14.0) * 0.02)
            .collect();
        let up_f32: Vec<f32> = (0..hc_dim * low_rank)
            .map(|i| (((i * 11 % 31) as f32) - 15.0) * 0.03)
            .collect();

        let mut down_q = Vec::new();
        for r in 0..(low_rank + hc) {
            down_q.extend_from_slice(&quantize_row_to_gguf_q8_0(
                &down_f32[r * hc_dim..(r + 1) * hc_dim],
            ));
        }

        let weights = HcMixWeights {
            hc,
            n_embd: d,
            low_rank,
            has_inject: true,
            norm: norm_w.clone(),
            down_inject: BundleWeight::Resident {
                quant: QuantType::Q8_0,
                bytes: down_q,
                rows: low_rank + hc,
                cols: hc_dim,
            },
            up: BundleWeight::Resident {
                quant: QuantType::F32,
                bytes: f32_bytes_mat(&up_f32),
                rows: hc_dim,
                cols: low_rank,
            },
        };

        let mut cur = vec![0.0f32; m_rows * d];
        let mut inject = vec![0.0f32; m_rows * hc];
        let mut scratch = ActivationScratch::default();
        hc_mix_batch(
            &weights,
            &res_hc,
            m_rows,
            rms_eps,
            &mut cur,
            Some(&mut inject),
            None,
            &mut scratch,
            None,
            None,
        )
        .unwrap();

        // Scalar reference pass
        let mut ref_cur = vec![0.0f32; m_rows * d];
        let mut ref_inj = vec![0.0f32; m_rows * hc];
        for t in 0..m_rows {
            let mut xn = vec![0.0f32; hc_dim];
            for c in 0..hc {
                rmsnorm_scalar(
                    &res_hc[t * hc_dim + c * d..t * hc_dim + (c + 1) * d],
                    &norm_w[c * d..(c + 1) * d],
                    rms_eps,
                    &mut xn[c * d..(c + 1) * d],
                );
            }
            let mut lo_inj = vec![0.0f32; low_rank + hc];
            for r in 0..(low_rank + hc) {
                lo_inj[r] = crate::bench::f32_dot_row(&down_f32[r * hc_dim..(r + 1) * hc_dim], &xn)
                    / (hc as f32);
            }
            let lo: Vec<f32> = lo_inj[..low_rank].iter().copied().map(silu_f32).collect();
            ref_inj[t * hc..(t + 1) * hc].copy_from_slice(&lo_inj[low_rank..]);
            for c in 0..hc {
                for i in 0..d {
                    let g = crate::bench::f32_dot_row(
                        &up_f32[(c * d + i) * low_rank..(c * d + i + 1) * low_rank],
                        &lo,
                    );
                    ref_cur[t * d + i] += xn[c * d + i] * sigmoid_f32(g) / (hc as f32);
                }
            }
        }

        let stats = compute_parity_stats(&ref_cur, &cur);
        assert!(
            stats.cosine_similarity > 0.9999,
            "cos={}",
            stats.cosine_similarity
        );
        let inj_stats = compute_parity_stats(&ref_inj, &inject);
        assert!(inj_stats.cosine_similarity > 0.9999);

        let block_out: Vec<f32> = cur.iter().map(|v| v * 0.5).collect();
        let mut res_ref = res_hc.clone();
        hc_combine_batch_inplace(&mut res_hc, &block_out, &inject, m_rows, hc, d).unwrap();
        hc_combine_batch_inplace(&mut res_ref, &block_out, &ref_inj, m_rows, hc, d).unwrap();
        assert!(compute_parity_stats(&res_ref, &res_hc).max_abs_err < 1e-3);
    }
}
