//! Core Transformer tensor operators with ARM64 NEON fast paths and scalar FP32 references.
//!
//! All operators preserve strict numerical parity against scalar FP32 (`cos > 0.99999`)
//! and work uniformly across Llama-style interleaved RoPE and Qwen2/2.5 split-half NeoX RoPE.

use crate::gguf::RopeStyle;
use crate::kernels::{dequantize_row_to_f32, KernelError};
use crate::quant::QuantType;

const MAX_STACK_ROPE_HALF: usize = 256;

/// Apply RMSNorm: `out[i] = (x[i] / sqrt(mean(x^2) + eps)) * weight[i]`.
pub fn rmsnorm_into(
    x: &[f32],
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
) -> Result<(), KernelError> {
    let _prof = crate::stage_profile::guard(crate::stage_profile::Stage::RmsNorm);
    if weight.len() != x.len() {
        return Err(KernelError::LengthMismatch {
            expected: x.len(),
            actual: weight.len(),
        });
    }
    if out.len() != x.len() {
        return Err(KernelError::LengthMismatch {
            expected: x.len(),
            actual: out.len(),
        });
    }
    rmsnorm_into_inner(x, weight, eps, out);
    Ok(())
}

fn rmsnorm_into_inner(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    if x.is_empty() {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            unsafe { rmsnorm_neon(x, weight, eps, out) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::kernels_x86::has_avx2_fma() {
            unsafe { crate::kernels_x86::rmsnorm_avx2_fma(x, weight, eps, out) };
            return;
        }
    }

    rmsnorm_scalar(x, weight, eps, out);
}

/// Apply RMSNorm in place on `x`.
pub fn rmsnorm_inplace(x: &mut [f32], weight: &[f32], eps: f32) -> Result<(), KernelError> {
    let n = x.len();
    if weight.len() != n {
        return Err(KernelError::LengthMismatch {
            expected: n,
            actual: weight.len(),
        });
    }
    if n == 0 {
        return Ok(());
    }

    let inv_rms = 1.0f32 / (sum_squares(x) / (n as f32) + eps).sqrt();
    scale_mul_inplace(x, weight, inv_rms);
    Ok(())
}

/// Scalar FP32 reference RMSNorm (used on non-ARM64 targets and parity verification).
pub fn rmsnorm_scalar(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let mut ss = 0.0f64;
    for &v in x {
        let vf = v as f64;
        ss += vf * vf;
    }
    let inv_rms = (1.0f64 / ((ss / n as f64) + eps as f64).sqrt()) as f32;
    for i in 0..n {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

/// Stream RMSNorm in 256-float L1 tiles directly into a quantizer callback (`on_tile`),
/// matching `rmsnorm_into` while skipping intermediate RAM writes when `n % 256 == 0`.
pub(crate) fn rmsnorm_into_tiles<F>(
    x: &[f32],
    weight: &[f32],
    eps: f32,
    mut on_tile: F,
) -> Result<(), KernelError>
where
    F: FnMut(usize, &[f32; 256]),
{
    let _prof = crate::stage_profile::guard(crate::stage_profile::Stage::RmsNorm);
    let n = x.len();
    if weight.len() != n {
        return Err(KernelError::LengthMismatch {
            expected: n,
            actual: weight.len(),
        });
    }
    if n == 0 || !n.is_multiple_of(256) {
        return Err(KernelError::InvalidRowGeometry {
            quant: QuantType::F32,
            cols: n,
            expected_min_bytes: 256,
            actual_bytes: n,
        });
    }
    let mut tile = [0.0f32; 256];
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        let inv_rms = unsafe { rmsnorm_inv_rms_neon(x, eps) };
        for (b, (xc, wc)) in x
            .as_chunks::<256>()
            .0
            .iter()
            .zip(weight.as_chunks::<256>().0.iter())
            .enumerate()
        {
            unsafe { rmsnorm_scale_neon(xc, wc, inv_rms, &mut tile) };
            on_tile(b, &tile);
        }
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    if crate::kernels_x86::has_avx2_fma() {
        let inv_rms = unsafe { crate::kernels_x86::rmsnorm_inv_rms_avx2_fma(x, eps) };
        for (b, (xc, wc)) in x
            .as_chunks::<256>()
            .0
            .iter()
            .zip(weight.as_chunks::<256>().0.iter())
            .enumerate()
        {
            unsafe { crate::kernels_x86::rmsnorm_scale_avx2_fma(xc, wc, inv_rms, &mut tile) };
            on_tile(b, &tile);
        }
        return Ok(());
    }
    let mut ss = 0.0f64;
    for &v in x {
        let vf = v as f64;
        ss += vf * vf;
    }
    let inv_rms = (1.0f64 / ((ss / n as f64) + eps as f64).sqrt()) as f32;
    for (b, (xc, wc)) in x
        .as_chunks::<256>()
        .0
        .iter()
        .zip(weight.as_chunks::<256>().0.iter())
        .enumerate()
    {
        for i in 0..256 {
            tile[i] = xc[i] * inv_rms * wc[i];
        }
        on_tile(b, &tile);
    }
    Ok(())
}

/// Stream `silu(gate) * up` in 256-float L1 tiles directly into a quantizer callback (`on_tile`),
/// skipping intermediate FFN buffer write+read roundtrips.
pub(crate) fn silu_mul_into_tiles<F>(
    gate: &[f32],
    up: &[f32],
    mut on_tile: F,
) -> Result<(), KernelError>
where
    F: FnMut(usize, &[f32; 256]),
{
    let _prof = crate::stage_profile::guard(crate::stage_profile::Stage::SiluMul);
    let n = gate.len();
    if up.len() != n {
        return Err(KernelError::LengthMismatch {
            expected: n,
            actual: up.len(),
        });
    }
    if n == 0 || !n.is_multiple_of(256) {
        return Err(KernelError::InvalidRowGeometry {
            quant: QuantType::F32,
            cols: n,
            expected_min_bytes: 256,
            actual_bytes: n,
        });
    }
    let mut tile = [0.0f32; 256];
    for (b, (gc, uc)) in gate
        .as_chunks::<256>()
        .0
        .iter()
        .zip(up.as_chunks::<256>().0.iter())
        .enumerate()
    {
        silu_mul_ptr(gc.as_ptr(), uc.as_ptr(), tile.as_mut_ptr(), 256);
        on_tile(b, &tile);
    }
    Ok(())
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn rmsnorm_inv_rms_neon(x: &[f32], eps: f32) -> f32 {
    use std::arch::aarch64::*;
    let n = x.len();
    let mut lo = vdupq_n_f64(0.0);
    let mut hi = lo;
    let mut i = 0usize;
    while i + 4 <= n {
        let vx = vld1q_f32(x.as_ptr().add(i));
        let sq = vmulq_f32(vx, vx);
        lo = vaddq_f64(lo, vcvt_f64_f32(vget_low_f32(sq)));
        hi = vaddq_f64(hi, vcvt_high_f64_f32(sq));
        i += 4;
    }
    let mut ss = vaddvq_f64(vaddq_f64(lo, hi));
    for &v in &x[i..] {
        ss += (v * v) as f64;
    }
    1.0f32 / ((ss / n as f64) as f32 + eps).sqrt()
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn rmsnorm_scale_neon(x: &[f32], weight: &[f32], inv_rms: f32, out: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = x.len();
    let vinv = vdupq_n_f32(inv_rms);
    let mut i = 0usize;
    while i + 4 <= n {
        let vx = vld1q_f32(x.as_ptr().add(i));
        let vw = vld1q_f32(weight.as_ptr().add(i));
        let scaled = vmulq_f32(vmulq_f32(vx, vinv), vw);
        vst1q_f32(out.as_mut_ptr().add(i), scaled);
        i += 4;
    }
    while i < n {
        *out.get_unchecked_mut(i) = *x.get_unchecked(i) * inv_rms * *weight.get_unchecked(i);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn rmsnorm_neon(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let inv_rms = rmsnorm_inv_rms_neon(x, eps);
    rmsnorm_scale_neon(x, weight, inv_rms, out);
}

#[inline]
fn sum_squares(x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { sum_squares_neon(x) };
        }
    }
    let mut ss = 0.0f64;
    for &v in x {
        let vf = v as f64;
        ss += vf * vf;
    }
    ss as f32
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sum_squares_neon(x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = x.len();
    let mut acc = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 4 <= n {
        let vx = vld1q_f32(x.as_ptr().add(i));
        acc = vfmaq_f32(acc, vx, vx);
        i += 4;
    }
    let mut ss = vaddvq_f32(acc);
    while i < n {
        let v = *x.get_unchecked(i);
        ss += v * v;
        i += 1;
    }
    ss
}

#[inline]
fn scale_mul_inplace(x: &mut [f32], weight: &[f32], inv_rms: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            unsafe {
                use std::arch::aarch64::*;
                let n = x.len();
                let vinv = vdupq_n_f32(inv_rms);
                let mut i = 0usize;
                while i + 4 <= n {
                    let vx = vld1q_f32(x.as_ptr().add(i));
                    let vw = vld1q_f32(weight.as_ptr().add(i));
                    let scaled = vmulq_f32(vmulq_f32(vx, vinv), vw);
                    vst1q_f32(x.as_mut_ptr().add(i), scaled);
                    i += 4;
                }
                while i < n {
                    *x.get_unchecked_mut(i) *= inv_rms * *weight.get_unchecked(i);
                    i += 1;
                }
            }
            return;
        }
    }
    for (xv, &wv) in x.iter_mut().zip(weight.iter()) {
        *xv = *xv * inv_rms * wv;
    }
}

/// Numerically clamped sigmoid `1 / (1 + exp(-x))`.
#[inline]
pub fn sigmoid_f32(x: f32) -> f32 {
    if x >= 80.0 {
        1.0
    } else if x <= -80.0 {
        0.0
    } else {
        1.0 / (1.0 + (-x).exp())
    }
}

/// SiLU activation `x * sigmoid(x)`.
#[inline]
pub fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

/// Numerically stable softplus `ln(1 + exp(x))`.
#[inline]
pub fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

/// Apply grouped RMSNorm over `[n_groups, group_dim]` where `weight` may be either
/// per-element across all `[n_groups * group_dim]` or broadcast `[group_dim]`.
pub fn grouped_rmsnorm_into(
    x: &[f32],
    weight: &[f32],
    group_dim: usize,
    n_groups: usize,
    eps: f32,
    out: &mut [f32],
) -> Result<(), KernelError> {
    let total = group_dim.saturating_mul(n_groups);
    if x.len() != total || out.len() != total {
        return Err(KernelError::LengthMismatch {
            expected: total,
            actual: if x.len() != total { x.len() } else { out.len() },
        });
    }
    if weight.len() != group_dim && weight.len() != total {
        return Err(KernelError::LengthMismatch {
            expected: total,
            actual: weight.len(),
        });
    }
    let shared_w = weight.len() == group_dim;
    for g in 0..n_groups {
        let start = g * group_dim;
        let w_slice = if shared_w {
            weight
        } else {
            &weight[start..start + group_dim]
        };
        rmsnorm_into(
            &x[start..start + group_dim],
            w_slice,
            eps,
            &mut out[start..start + group_dim],
        )?;
    }
    Ok(())
}

/// L2-normalize `[n_heads, head_dim]` vectors in place: `x_h / sqrt(sum(x_h^2) + eps)`.
///
/// Matches GGML's `build_gdn_l2_norm` (`rms_norm(x, eps / d) / sqrt(d)`).
pub fn l2_norm_heads_inplace(
    heads: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    eps: f32,
) -> Result<(), KernelError> {
    let expected = n_heads.saturating_mul(head_dim);
    if heads.len() != expected {
        return Err(KernelError::LengthMismatch {
            expected,
            actual: heads.len(),
        });
    }
    for h in 0..n_heads {
        let head = &mut heads[h * head_dim..(h + 1) * head_dim];
        let ss = sum_squares(head);
        let inv = 1.0f32 / (ss + eps).sqrt();
        for v in head.iter_mut() {
            *v *= inv;
        }
    }
    Ok(())
}

/// Apply interleaved 4D M-RoPE (`GGML_ROPE_TYPE_IMROPE`) across `[seq_len, n_heads, head_dim]`.
///
/// Each token supplies `[p_t, p_h, p_w, p_e]` position coordinates (for text tokens all four equal `pos`).
/// Pairs use NeoX half-split `(p, p + rope_dim / 2)` over dimensions `0..rope_dim`.
#[allow(clippy::too_many_arguments)]
pub fn rope_imrope_apply_batch(
    batch: &mut [f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    positions: &[[usize; 4]],
    sections: [i32; 4],
    freq_base: f32,
) -> Result<(), KernelError> {
    let stride = n_heads.saturating_mul(head_dim);
    let expected = seq_len.saturating_mul(stride);
    if batch.len() != expected || positions.len() != seq_len {
        return Err(KernelError::LengthMismatch {
            expected,
            actual: batch.len(),
        });
    }
    let active_dim = rope_dim.min(head_dim);
    if active_dim < 2 || !active_dim.is_multiple_of(2) {
        return Err(KernelError::InvalidRowGeometry {
            quant: QuantType::F32,
            cols: active_dim,
            expected_min_bytes: 2,
            actual_bytes: active_dim,
        });
    }
    let half = active_dim / 2;
    let sect_dims: i32 = sections.iter().sum();
    if sect_dims <= 0 {
        return Err(KernelError::InvalidRowGeometry {
            quant: QuantType::F32,
            cols: 0,
            expected_min_bytes: 1,
            actual_bytes: 0,
        });
    }

    let mut inv_freqs = vec![0.0f32; half];
    let dim_f = active_dim as f32;
    for (p, slot) in inv_freqs.iter_mut().enumerate() {
        *slot = freq_base.powf(-((2 * p) as f32) / dim_f);
    }
    let mut cos_buf = vec![0.0f32; half];
    let mut sin_buf = vec![0.0f32; half];

    for (t, pos4) in positions.iter().enumerate() {
        for p in 0..half {
            let sector = (p as i32) % sect_dims;
            let coord = if sector % 3 == 1 && sector < 3 * sections[1] {
                pos4[1]
            } else if sector % 3 == 2 && sector < 3 * sections[2] {
                pos4[2]
            } else if sector % 3 == 0 && sector < 3 * sections[0] {
                pos4[0]
            } else {
                pos4[3]
            };
            let theta = (coord as f32) * inv_freqs[p];
            cos_buf[p] = theta.cos();
            sin_buf[p] = theta.sin();
        }
        let tok_heads = &mut batch[t * stride..(t + 1) * stride];
        for h in 0..n_heads {
            let head = &mut tok_heads[h * head_dim..(h + 1) * head_dim];
            for p in 0..half {
                let x0 = head[p];
                let x1 = head[p + half];
                let c = cos_buf[p];
                let s = sin_buf[p];
                head[p] = x0 * c - x1 * s;
                head[p + half] = x0 * s + x1 * c;
            }
        }
    }
    Ok(())
}

/// Standard LayerNorm: `out[i] = ((x[i] - mean) / sqrt(var + eps)) * weight[i] + bias[i]`.
pub fn layernorm_into(
    x: &[f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) -> Result<(), KernelError> {
    let n = x.len();
    if out.len() != n || weight.is_some_and(|w| w.len() != n) || bias.is_some_and(|b| b.len() != n)
    {
        return Err(KernelError::LengthMismatch {
            expected: n,
            actual: out.len(),
        });
    }
    if n == 0 {
        return Ok(());
    }
    let mean = (x.iter().map(|&v| v as f64).sum::<f64>() / (n as f64)) as f32;
    let mut var_acc = 0.0f64;
    for &v in x {
        let d = (v - mean) as f64;
        var_acc += d * d;
    }
    let inv_std = (1.0f64 / ((var_acc / (n as f64)) + eps as f64).sqrt()) as f32;
    for i in 0..n {
        let mut val = (x[i] - mean) * inv_std;
        if let Some(w) = weight {
            val *= w[i];
        }
        if let Some(b) = bias {
            val += b[i];
        }
        out[i] = val;
    }
    Ok(())
}

/// Exact ERF-style GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`).
#[inline]
pub fn gelu_erf_f32(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 rational erf approximation (max err < 1.5e-7).
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let az = z.abs();
    let t = 1.0f32 / (1.0f32 + 0.327_591_1 * az);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_72 + t * (1.421_413_8 + t * (-1.453_152 + t * 1.061_405_4))));
    let erf_abs = 1.0f32 - poly * (-az * az).exp();
    let erf_z = if z >= 0.0 { erf_abs } else { -erf_abs };
    0.5f32 * x * (1.0f32 + erf_z)
}

/// Quick GELU (`x * sigmoid(1.702 * x)`).
#[inline]
pub fn gelu_quick_f32(x: f32) -> f32 {
    x * sigmoid_f32(1.702f32 * x)
}

/// Apply GELU in place (`use_erf = true` selects ERF GELU, `false` selects Quick GELU).
pub fn gelu_inplace(x: &mut [f32], use_erf: bool) {
    if use_erf {
        for v in x.iter_mut() {
            *v = gelu_erf_f32(*v);
        }
    } else {
        for v in x.iter_mut() {
            *v = gelu_quick_f32(*v);
        }
    }
}

/// Apply 2D vision RoPE (`GGML_ROPE_TYPE_VISION`, NeoX half-split across `[n_tokens, n_heads, head_dim]`).
///
/// Mirrors `mtmd_graph_qwen3vl` + `ggml_compute_forward_rope` where each token supplies `[y, x, y, x]`,
/// rotating dims `(p, p + head_dim / 2)` for `p in 0 .. head_dim / 2`, using independent section theta reset.
#[allow(clippy::too_many_arguments)]
pub fn rope_vision_2d_apply_batch(
    batch: &mut [f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    positions_4d: &[[usize; 4]],
    freq_base: f32,
) -> Result<(), KernelError> {
    let stride = n_heads.saturating_mul(head_dim);
    if batch.len() != seq_len.saturating_mul(stride) || positions_4d.len() != seq_len {
        return Err(KernelError::LengthMismatch {
            expected: seq_len * stride,
            actual: batch.len(),
        });
    }
    if head_dim < 4 || !head_dim.is_multiple_of(4) {
        return Err(KernelError::InvalidRowGeometry {
            quant: QuantType::F32,
            cols: head_dim,
            expected_min_bytes: 4,
            actual_bytes: head_dim,
        });
    }
    // In `qwen3vl.cpp`: `mrope_sections = {d_head/4, d_head/4, d_head/4, d_head/4}`,
    // `n_dims = d_head/2`, `GGML_ROPE_TYPE_VISION` sets `indep_sects = true` and `rotate_pairs(ne0, n_dims)`!
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let theta_scale = freq_base.powf(-2.0f32 / (half as f32));
    let mut cos_buf = vec![0.0f32; half];
    let mut sin_buf = vec![0.0f32; half];

    for (t, pos4) in positions_4d.iter().enumerate() {
        let mut scale = 1.0f32;
        for q in 0..quarter {
            let ty = (pos4[0] as f32) * scale;
            cos_buf[q] = ty.cos();
            sin_buf[q] = ty.sin();
            scale *= theta_scale;
        }
        scale = 1.0f32;
        for q in 0..quarter {
            let tx = (pos4[1] as f32) * scale;
            cos_buf[quarter + q] = tx.cos();
            sin_buf[quarter + q] = tx.sin();
            scale *= theta_scale;
        }
        let tok_heads = &mut batch[t * stride..(t + 1) * stride];
        for h in 0..n_heads {
            let head = &mut tok_heads[h * head_dim..(h + 1) * head_dim];
            for p in 0..half {
                let x0 = head[p];
                let x1 = head[p + half];
                let c = cos_buf[p];
                let s = sin_buf[p];
                head[p] = x0 * c - x1 * s;
                head[p + half] = x0 * s + x1 * c;
            }
        }
    }
    Ok(())
}

/// Apply rotary positional embedding in place to `[n_heads, head_dim]` vectors at sequence `pos`.
pub fn rope_apply_inplace(
    heads: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f32,
    style: RopeStyle,
) -> Result<(), KernelError> {
    let _prof = crate::stage_profile::guard(crate::stage_profile::Stage::Rope);
    rope_apply_inplace_inner(heads, n_heads, head_dim, rope_dim, pos, freq_base, style)
}

fn rope_fill_trig(
    active_dim: usize,
    pos: usize,
    freq_base: f32,
    cos_buf: &mut [f32],
    sin_buf: &mut [f32],
) {
    let half = active_dim / 2;
    const MAX_CACHED_POS: usize = 512;
    if pos < MAX_CACHED_POS {
        struct RopeTrigCache {
            freq_bits: u32,
            active_dim: usize,
            cos: Vec<f32>,
            sin: Vec<f32>,
            valid: Vec<bool>,
        }
        thread_local! {
            static ROPE_CACHE: std::cell::RefCell<Option<RopeTrigCache>> =
                const { std::cell::RefCell::new(None) };
        }
        let freq_bits = freq_base.to_bits();
        let hit = ROPE_CACHE.with(|cell| {
            let mut slot = cell.borrow_mut();
            let rebuild = slot
                .as_ref()
                .is_none_or(|c| c.freq_bits != freq_bits || c.active_dim != active_dim);
            if rebuild {
                let total = MAX_CACHED_POS * half;
                *slot = Some(RopeTrigCache {
                    freq_bits,
                    active_dim,
                    cos: vec![0.0f32; total],
                    sin: vec![0.0f32; total],
                    valid: vec![false; MAX_CACHED_POS],
                });
            }
            if let Some(ref mut c) = *slot {
                let base = pos * half;
                if !c.valid[pos] {
                    let theta_scale = freq_base.powf(-2.0 / active_dim as f32);
                    let mut theta = pos as f32;
                    for p in 0..half {
                        #[cfg(all(windows, target_arch = "x86_64"))]
                        let pair = windows_math::sin_cos(theta);
                        #[cfg(not(all(windows, target_arch = "x86_64")))]
                        let pair = theta.sin_cos();
                        (c.sin[base + p], c.cos[base + p]) = pair;
                        theta *= theta_scale;
                    }
                    c.valid[pos] = true;
                }
                cos_buf[..half].copy_from_slice(&c.cos[base..base + half]);
                sin_buf[..half].copy_from_slice(&c.sin[base..base + half]);
                true
            } else {
                false
            }
        });
        if hit {
            return;
        }
    }
    let theta_scale = freq_base.powf(-2.0 / active_dim as f32);
    let mut theta = pos as f32;
    for p in 0..half {
        #[cfg(all(windows, target_arch = "x86_64"))]
        let pair = windows_math::sin_cos(theta);
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        let pair = theta.sin_cos();
        (sin_buf[p], cos_buf[p]) = pair;
        theta *= theta_scale;
    }
}

fn rope_apply_inplace_inner(
    heads: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f32,
    style: RopeStyle,
) -> Result<(), KernelError> {
    let expected = n_heads.saturating_mul(head_dim);
    if heads.len() != expected {
        return Err(KernelError::LengthMismatch {
            expected,
            actual: heads.len(),
        });
    }
    let active_dim = rope_dim.min(head_dim);
    if active_dim < 2 || !active_dim.is_multiple_of(2) {
        return Err(KernelError::InvalidRowGeometry {
            quant: QuantType::F32,
            cols: active_dim,
            expected_min_bytes: 2,
            actual_bytes: active_dim,
        });
    }

    let half = active_dim / 2;
    let mut cos_stack = [0.0f32; MAX_STACK_ROPE_HALF];
    let mut sin_stack = [0.0f32; MAX_STACK_ROPE_HALF];
    let mut cos_heap = Vec::new();
    let mut sin_heap = Vec::new();
    let (cos_buf, sin_buf): (&mut [f32], &mut [f32]) = if half <= MAX_STACK_ROPE_HALF {
        (&mut cos_stack[..half], &mut sin_stack[..half])
    } else {
        cos_heap.resize(half, 0.0);
        sin_heap.resize(half, 0.0);
        (&mut cos_heap[..], &mut sin_heap[..])
    };

    rope_fill_trig(active_dim, pos, freq_base, cos_buf, sin_buf);

    for h in 0..n_heads {
        let head = &mut heads[h * head_dim..(h + 1) * head_dim];
        match style {
            RopeStyle::LlamaInterleaved => {
                for p in 0..half {
                    let x0 = head[2 * p];
                    let x1 = head[2 * p + 1];
                    let c = cos_buf[p];
                    let s = sin_buf[p];
                    head[2 * p] = x0 * c - x1 * s;
                    head[2 * p + 1] = x0 * s + x1 * c;
                }
            }
            RopeStyle::QwenNeoXHalf => {
                #[cfg(target_arch = "aarch64")]
                {
                    if std::arch::is_aarch64_feature_detected!("neon") {
                        unsafe {
                            use std::arch::aarch64::*;
                            let mut p = 0usize;
                            while p + 4 <= half {
                                let vx0 = vld1q_f32(head.as_ptr().add(p));
                                let vx1 = vld1q_f32(head.as_ptr().add(half + p));
                                let vc = vld1q_f32(cos_buf.as_ptr().add(p));
                                let vs = vld1q_f32(sin_buf.as_ptr().add(p));
                                let y0 = vfmaq_f32(vnegq_f32(vmulq_f32(vx1, vs)), vx0, vc);
                                let y1 = vfmaq_f32(vmulq_f32(vx1, vc), vx0, vs);
                                vst1q_f32(head.as_mut_ptr().add(p), y0);
                                vst1q_f32(head.as_mut_ptr().add(half + p), y1);
                                p += 4;
                            }
                            while p < half {
                                let x0 = *head.get_unchecked(p);
                                let x1 = *head.get_unchecked(half + p);
                                let c = *cos_buf.get_unchecked(p);
                                let s = *sin_buf.get_unchecked(p);
                                *head.get_unchecked_mut(p) = x0 * c - x1 * s;
                                *head.get_unchecked_mut(half + p) = x0 * s + x1 * c;
                                p += 1;
                            }
                        }
                        continue;
                    }
                }
                #[cfg(target_arch = "x86_64")]
                if crate::kernels_x86::has_avx2_fma() && half.is_multiple_of(8) {
                    // Split halves contain the same number of complete vectors.
                    unsafe { rotate_pairs(&mut head[..2 * half], cos_buf, sin_buf) };
                    continue;
                }
                for p in 0..half {
                    let x0 = head[p];
                    let x1 = head[p + half];
                    let c = cos_buf[p];
                    let s = sin_buf[p];
                    head[p] = x0 * c - x1 * s;
                    head[p + half] = x0 * s + x1 * c;
                }
            }
        }
    }
    Ok(())
}

/// Apply RoPE across a contiguous batch `[seq_len, n_heads * head_dim]` starting at `start_pos`.
#[allow(clippy::too_many_arguments)]
pub fn rope_apply_batch(
    batch: &mut [f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    start_pos: usize,
    freq_base: f32,
    style: RopeStyle,
) -> Result<(), KernelError> {
    let stride = n_heads.saturating_mul(head_dim);
    let expected = seq_len.saturating_mul(stride);
    if batch.len() != expected {
        return Err(KernelError::LengthMismatch {
            expected,
            actual: batch.len(),
        });
    }
    for t in 0..seq_len {
        rope_apply_inplace(
            &mut batch[t * stride..(t + 1) * stride],
            n_heads,
            head_dim,
            rope_dim,
            start_pos + t,
            freq_base,
            style,
        )?;
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rotate_pairs(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    use std::arch::x86_64::*;
    let (lo, hi) = head.split_at_mut(head.len() / 2);
    for i in (0..lo.len()).step_by(8) {
        let a = lo.as_mut_ptr().add(i);
        let b = hi.as_mut_ptr().add(i);
        let x = _mm256_loadu_ps(a);
        let y = _mm256_loadu_ps(b);
        let c = _mm256_loadu_ps(cos.as_ptr().add(i));
        let s = _mm256_loadu_ps(sin.as_ptr().add(i));
        _mm256_storeu_ps(a, _mm256_fmsub_ps(x, c, _mm256_mul_ps(y, s)));
        _mm256_storeu_ps(b, _mm256_fmadd_ps(x, s, _mm256_mul_ps(y, c)));
    }
}

/// Apply YaRN/linear-scaled or standard RoPE across a contiguous batch `[seq_len, n_heads * head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn rope_apply_ext_batch(
    batch: &mut [f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    start_pos: usize,
    freq_base: f32,
    style: RopeStyle,
    yarn: Option<&crate::gguf::RopeYarnParams>,
) -> Result<(), KernelError> {
    let Some(y) = yarn else {
        return rope_apply_batch(
            batch, seq_len, n_heads, head_dim, rope_dim, start_pos, freq_base, style,
        );
    };
    let _prof = crate::stage_profile::guard(crate::stage_profile::Stage::Rope);
    let stride = n_heads.saturating_mul(head_dim);
    let expected = seq_len.saturating_mul(stride);
    if batch.len() != expected {
        return Err(KernelError::LengthMismatch {
            expected,
            actual: batch.len(),
        });
    }
    if rope_dim == 0 || !rope_dim.is_multiple_of(2) || rope_dim > head_dim {
        return Err(KernelError::InvalidRowGeometry {
            quant: QuantType::F32,
            cols: head_dim,
            expected_min_bytes: 2,
            actual_bytes: rope_dim,
        });
    }
    let half = rope_dim / 2;
    let corr_dim = |n_rot: f32| -> f32 {
        (rope_dim as f32) * ((y.orig_ctx_len as f32) / (n_rot * 2.0 * std::f32::consts::PI)).ln()
            / (2.0 * freq_base.ln())
    };
    let low = corr_dim(y.beta_fast).floor().max(0.0);
    let high = corr_dim(y.beta_slow).ceil().min((rope_dim - 1) as f32);
    let span = (high - low).max(0.001);
    let mscale_ext = if y.ext_factor != 0.0 {
        y.attn_factor * (1.0 + 0.1 * (1.0 / y.freq_scale).ln())
    } else {
        y.attn_factor
    };
    let mut cos_buf = vec![0.0f32; half];
    let mut sin_buf = vec![0.0f32; half];

    for t in 0..seq_len {
        let pos = (start_pos + t) as f32;
        for p in 0..half {
            let theta_extrap = pos * freq_base.powf(-((2 * p) as f32) / (rope_dim as f32));
            let theta_interp = y.freq_scale * theta_extrap;
            let theta = if y.ext_factor != 0.0 {
                let ramp = (1.0 - (((p as f32) - low) / span).clamp(0.0, 1.0)) * y.ext_factor;
                theta_interp * (1.0 - ramp) + theta_extrap * ramp
            } else {
                theta_interp
            };
            cos_buf[p] = theta.cos() * mscale_ext;
            sin_buf[p] = theta.sin() * mscale_ext;
        }
        let tok = &mut batch[t * stride..(t + 1) * stride];
        for h in 0..n_heads {
            let head = &mut tok[h * head_dim..(h + 1) * head_dim];
            match style {
                RopeStyle::LlamaInterleaved => {
                    for p in 0..half {
                        let i0 = 2 * p;
                        let x0 = head[i0];
                        let x1 = head[i0 + 1];
                        let c = cos_buf[p];
                        let s = sin_buf[p];
                        head[i0] = x0 * c - x1 * s;
                        head[i0 + 1] = x0 * s + x1 * c;
                    }
                }
                RopeStyle::QwenNeoXHalf => {
                    for p in 0..half {
                        let x0 = head[p];
                        let x1 = head[p + half];
                        let c = cos_buf[p];
                        let s = sin_buf[p];
                        head[p] = x0 * c - x1 * s;
                        head[p + half] = x0 * s + x1 * c;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Apply Pixtral/Kimi/Llama4-style 2D RoPE on adjacent pairs (`mtmd_graph::build_rope_2d`).
///
/// First half `[0..head_dim/2)` rotates adjacent pairs `(2k, 2k+1)` by `pos_h[t]` using even
/// frequencies `freq_base^(-4k/head_dim)`; second half `[head_dim/2..head_dim)` rotates adjacent
/// pairs by `pos_w[t]` using odd (`interleave_freq = true`, Pixtral) or even inv_freq.
#[allow(clippy::too_many_arguments)]
pub fn rope_pixtral_2d_apply_batch(
    batch: &mut [f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    pos_h: &[usize],
    pos_w: &[usize],
    freq_base: f32,
    interleave_freq: bool,
) -> Result<(), KernelError> {
    let stride = n_heads.saturating_mul(head_dim);
    if batch.len() != seq_len.saturating_mul(stride)
        || pos_h.len() != seq_len
        || pos_w.len() != seq_len
    {
        return Err(KernelError::LengthMismatch {
            expected: seq_len * stride,
            actual: batch.len(),
        });
    }
    if head_dim < 4 || !head_dim.is_multiple_of(4) {
        return Err(KernelError::InvalidRowGeometry {
            quant: QuantType::F32,
            cols: head_dim,
            expected_min_bytes: 4,
            actual_bytes: head_dim,
        });
    }
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let inv_freq_h: Vec<f32> = (0..quarter)
        .map(|k| freq_base.powf(-((4 * k) as f32) / (head_dim as f32)))
        .collect();
    let inv_freq_w: Vec<f32> = (0..quarter)
        .map(|k| {
            let exp_idx = if interleave_freq { 4 * k + 2 } else { 4 * k };
            freq_base.powf(-(exp_idx as f32) / (head_dim as f32))
        })
        .collect();
    let mut cos_h = vec![0.0f32; quarter];
    let mut sin_h = vec![0.0f32; quarter];
    let mut cos_w = vec![0.0f32; quarter];
    let mut sin_w = vec![0.0f32; quarter];

    for t in 0..seq_len {
        let ph = pos_h[t] as f32;
        let pw = pos_w[t] as f32;
        for k in 0..quarter {
            let ah = ph * inv_freq_h[k];
            let aw = pw * inv_freq_w[k];
            cos_h[k] = ah.cos();
            sin_h[k] = ah.sin();
            cos_w[k] = aw.cos();
            sin_w[k] = aw.sin();
        }
        let tok = &mut batch[t * stride..(t + 1) * stride];
        for h in 0..n_heads {
            let head = &mut tok[h * head_dim..(h + 1) * head_dim];
            for k in 0..quarter {
                let i0 = 2 * k;
                let x0 = head[i0];
                let x1 = head[i0 + 1];
                head[i0] = x0 * cos_h[k] - x1 * sin_h[k];
                head[i0 + 1] = x0 * sin_h[k] + x1 * cos_h[k];

                let j0 = half + 2 * k;
                let y0 = head[j0];
                let y1 = head[j0 + 1];
                head[j0] = y0 * cos_w[k] - y1 * sin_w[k];
                head[j0 + 1] = y0 * sin_w[k] + y1 * cos_w[k];
            }
        }
    }
    Ok(())
}

/// Compute SwiGLU pointwise nonlinearity: `out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]`.
pub fn silu_mul_into(gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), KernelError> {
    let _prof = crate::stage_profile::guard(crate::stage_profile::Stage::SiluMul);
    let n = gate.len();
    if up.len() != n {
        return Err(KernelError::LengthMismatch {
            expected: n,
            actual: up.len(),
        });
    }
    if out.len() != n {
        return Err(KernelError::LengthMismatch {
            expected: n,
            actual: out.len(),
        });
    }
    silu_mul_ptr(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n);
    Ok(())
}

/// Compute SwiGLU pointwise nonlinearity in place into `gate`: `gate[i] = silu(gate[i]) * up[i]`.
pub fn silu_mul_inplace(gate: &mut [f32], up: &[f32]) -> Result<(), KernelError> {
    let _prof = crate::stage_profile::guard(crate::stage_profile::Stage::SiluMul);
    let n = gate.len();
    if up.len() != n {
        return Err(KernelError::LengthMismatch {
            expected: n,
            actual: up.len(),
        });
    }
    silu_mul_ptr(gate.as_ptr(), up.as_ptr(), gate.as_mut_ptr(), n);
    Ok(())
}

#[inline]
pub(crate) fn silu_mul_ptr(gate: *const f32, up: *const f32, out: *mut f32, n: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            unsafe { silu_mul_neon(gate, up, out, n) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if crate::kernels_x86::has_avx2_fma() {
        unsafe { silu_avx(gate, up, out, n) };
        return;
    }
    for i in 0..n {
        let gv = unsafe { *gate.add(i) };
        let uv = unsafe { *up.add(i) };
        let sig = if gv >= -80.0 {
            1.0f32 / (1.0f32 + (-gv).exp())
        } else {
            0.0f32
        };
        unsafe { *out.add(i) = gv * sig * uv };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_avx(gate: *const f32, up: *const f32, out: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let f = |x| _mm256_set1_ps(x);
    let mut i = 0;
    while i + 8 <= n {
        let g = _mm256_loadu_ps(gate.add(i));
        let x = _mm256_min_ps(f(80.0), _mm256_max_ps(f(-80.0), _mm256_sub_ps(f(0.0), g)));
        // Round x / ln(2) to the nearest integer in the fused operation.
        let bias = f(12_582_912.0);
        let k = _mm256_sub_ps(_mm256_fmadd_ps(x, f(std::f32::consts::LOG2_E), bias), bias);
        let r = _mm256_fnmadd_ps(
            k,
            f(1.428_606_8e-6),
            _mm256_fnmadd_ps(k, f(0.693_145_75), x),
        );
        let u = _mm256_mul_ps(r, r);
        let a = _mm256_fmadd_ps(f(0.16668396), r, f(0.49999127));
        let b = _mm256_fmadd_ps(f(0.008_247_39), r, f(0.041899767));
        let p = _mm256_fmadd_ps(_mm256_fmadd_ps(b, u, a), u, _mm256_mul_ps(f(0.9999994), r));
        let power = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
            _mm256_cvtps_epi32(k),
            _mm256_set1_epi32(127),
        )));
        let act = _mm256_div_ps(g, _mm256_add_ps(f(1.0), _mm256_fmadd_ps(power, p, power)));
        let masked = _mm256_and_ps(act, _mm256_cmp_ps::<_CMP_GE_OQ>(g, f(-80.0)));
        _mm256_storeu_ps(
            out.add(i),
            _mm256_mul_ps(masked, _mm256_loadu_ps(up.add(i))),
        );
        i += 8;
    }
    while i < n {
        let g = *gate.add(i);
        *out.add(i) = silu_f32(g) * *up.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn silu_mul_neon(gate: *const f32, up: *const f32, out: *mut f32, n: usize) {
    use core::arch::aarch64::*;
    let vone = vdupq_n_f32(1.0);
    let vmin_x = vdupq_n_f32(-80.0);
    let vmax_x = vdupq_n_f32(80.0);
    let vlog2e = vdupq_n_f32(core::f32::consts::LOG2_E);
    let vln2_hi = vdupq_n_f32(0.693_145_75);
    let vln2_lo = vdupq_n_f32(1.428_606_8e-6);
    // Reduced exponential on [-ln(2)/2, ln(2)/2], evaluated in two
    // independent chains. Divide once to avoid rounding a reciprocal.
    let vc1 = vdupq_n_f32(0.9999994);
    let vc2 = vdupq_n_f32(0.49999127);
    let vc3 = vdupq_n_f32(0.16668396);
    let vc4 = vdupq_n_f32(0.041899767);
    let vc5 = vdupq_n_f32(0.008_247_39);
    let vbias = vdupq_n_s32(127);

    let mut i = 0usize;
    while i + 8 <= n {
        let vg0 = vld1q_f32(gate.add(i));
        let vg1 = vld1q_f32(gate.add(i + 4));
        let vu0 = vld1q_f32(up.add(i));
        let vu1 = vld1q_f32(up.add(i + 4));
        let x0 = vminq_f32(vmaxq_f32(vnegq_f32(vg0), vmin_x), vmax_x);
        let x1 = vminq_f32(vmaxq_f32(vnegq_f32(vg1), vmin_x), vmax_x);
        let big = vdupq_n_f32(12_582_912.0);
        let kf0 = vsubq_f32(vfmaq_f32(big, x0, vlog2e), big);
        let kf1 = vsubq_f32(vfmaq_f32(big, x1, vlog2e), big);
        let ki0 = vcvtq_s32_f32(kf0);
        let ki1 = vcvtq_s32_f32(kf1);
        let r0 = vfmsq_f32(vfmsq_f32(x0, kf0, vln2_hi), kf0, vln2_lo);
        let r1 = vfmsq_f32(vfmsq_f32(x1, kf1, vln2_hi), kf1, vln2_lo);
        let u0 = vmulq_f32(r0, r0);
        let u1 = vmulq_f32(r1, r1);
        let poly0 = vfmaq_f32(
            vmulq_f32(vc1, r0),
            vfmaq_f32(vfmaq_f32(vc2, vc3, r0), vfmaq_f32(vc4, vc5, r0), u0),
            u0,
        );
        let poly1 = vfmaq_f32(
            vmulq_f32(vc1, r1),
            vfmaq_f32(vfmaq_f32(vc2, vc3, r1), vfmaq_f32(vc4, vc5, r1), u1),
            u1,
        );
        let pow2k0 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ki0, vbias)));
        let pow2k1 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ki1, vbias)));
        let exp0 = vfmaq_f32(pow2k0, poly0, pow2k0);
        let exp1 = vfmaq_f32(pow2k1, poly1, pow2k1);
        let act0 = vdivq_f32(vg0, vaddq_f32(vone, exp0));
        let act1 = vdivq_f32(vg1, vaddq_f32(vone, exp1));
        let m0 = vcgeq_f32(vg0, vmin_x);
        let m1 = vcgeq_f32(vg1, vmin_x);
        let res0 =
            vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(vmulq_f32(act0, vu0)), m0));
        let res1 =
            vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(vmulq_f32(act1, vu1)), m1));
        vst1q_f32(out.add(i), res0);
        vst1q_f32(out.add(i + 4), res1);
        i += 8;
    }
    while i + 4 <= n {
        let vg = vld1q_f32(gate.add(i));
        let vu = vld1q_f32(up.add(i));
        let x = vminq_f32(vmaxq_f32(vnegq_f32(vg), vmin_x), vmax_x);
        let big = vdupq_n_f32(12_582_912.0);
        let kf = vsubq_f32(vfmaq_f32(big, x, vlog2e), big);
        let ki = vcvtq_s32_f32(kf);
        let r = vfmsq_f32(vfmsq_f32(x, kf, vln2_hi), kf, vln2_lo);
        let u = vmulq_f32(r, r);
        let poly = vfmaq_f32(
            vmulq_f32(vc1, r),
            vfmaq_f32(vfmaq_f32(vc2, vc3, r), vfmaq_f32(vc4, vc5, r), u),
            u,
        );
        let pow2k = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ki, vbias)));
        let exp_neg_g = vfmaq_f32(pow2k, poly, pow2k);
        let activated = vdivq_f32(vg, vaddq_f32(vone, exp_neg_g));
        let active = vcgeq_f32(vg, vmin_x);
        let res = vreinterpretq_f32_u32(vandq_u32(
            vreinterpretq_u32_f32(vmulq_f32(activated, vu)),
            active,
        ));
        vst1q_f32(out.add(i), res);
        i += 4;
    }
    while i < n {
        let gv = *gate.add(i);
        let uv = *up.add(i);
        let sig = if gv >= -80.0 {
            1.0f32 / (1.0f32 + (-gv).exp())
        } else {
            0.0f32
        };
        *out.add(i) = gv * sig * uv;
        i += 1;
    }
}

/// Elementwise vector addition in place (`dst[i] += src[i]`), used for residuals and biases.
pub fn add_assign(dst: &mut [f32], src: &[f32]) -> Result<(), KernelError> {
    let _prof = crate::stage_profile::guard(crate::stage_profile::Stage::AddAssign);
    let n = dst.len();
    if src.len() != n {
        return Err(KernelError::LengthMismatch {
            expected: n,
            actual: src.len(),
        });
    }
    add_assign_inner(dst, src);
    Ok(())
}

fn add_assign_inner(dst: &mut [f32], src: &[f32]) {
    let n = dst.len();
    #[cfg(target_arch = "x86_64")]
    if crate::kernels_x86::has_avx2_fma() {
        unsafe { add_assign_avx2(dst.as_mut_ptr(), src.as_ptr(), n) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            unsafe {
                use std::arch::aarch64::*;
                let mut i = 0usize;
                while i + 4 <= n {
                    let vd = vld1q_f32(dst.as_ptr().add(i));
                    let vs = vld1q_f32(src.as_ptr().add(i));
                    vst1q_f32(dst.as_mut_ptr().add(i), vaddq_f32(vd, vs));
                    i += 4;
                }
                while i < n {
                    *dst.get_unchecked_mut(i) += *src.get_unchecked(i);
                    i += 1;
                }
            }
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_assign_avx2(dst: *mut f32, src: *const f32, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 16 <= n {
        let d0 = _mm256_add_ps(_mm256_loadu_ps(dst.add(i)), _mm256_loadu_ps(src.add(i)));
        let d1 = _mm256_add_ps(
            _mm256_loadu_ps(dst.add(i + 8)),
            _mm256_loadu_ps(src.add(i + 8)),
        );
        _mm256_storeu_ps(dst.add(i), d0);
        _mm256_storeu_ps(dst.add(i + 8), d1);
        i += 16;
    }
    while i + 8 <= n {
        _mm256_storeu_ps(
            dst.add(i),
            _mm256_add_ps(_mm256_loadu_ps(dst.add(i)), _mm256_loadu_ps(src.add(i))),
        );
        i += 8;
    }
    while i < n {
        *dst.add(i) += *src.add(i);
        i += 1;
    }
}

pub(crate) fn silu_mul_inplace_pool(
    gate: &mut [f32],
    up: &[f32],
    pool: Option<&crate::pool::ClusterPool>,
    core_weights: Option<&[u32]>,
) -> Result<(), KernelError> {
    let n = gate.len();
    if up.len() != n {
        return Err(KernelError::LengthMismatch {
            expected: n,
            actual: up.len(),
        });
    }
    let silu_par_min = if cfg!(target_arch = "aarch64") {
        65_536
    } else {
        524_288
    };
    if n >= silu_par_min {
        if let Some(p) = pool.filter(|p| p.worker_count() > 1) {
            let _prof = crate::stage_profile::guard(crate::stage_profile::Stage::SiluMul);
            let g_addr = gate.as_mut_ptr() as usize;
            let u_addr = up.as_ptr() as usize;
            let uniform = [100u32; 64];
            let w = core_weights.unwrap_or(&uniform[..p.worker_count().clamp(1, 64)]);
            p.execute_weighted(n, w, |_, range| {
                let len = range.end - range.start;
                unsafe {
                    silu_mul_ptr(
                        (g_addr as *const f32).add(range.start),
                        (u_addr as *const f32).add(range.start),
                        (g_addr as *mut f32).add(range.start),
                        len,
                    );
                }
            });
            return Ok(());
        }
    }
    silu_mul_inplace(gate, up)
}

pub(crate) fn add_assign_pool(
    dst: &mut [f32],
    src: &[f32],
    pool: Option<&crate::pool::ClusterPool>,
) -> Result<(), KernelError> {
    let n = dst.len();
    if src.len() != n {
        return Err(KernelError::LengthMismatch {
            expected: n,
            actual: src.len(),
        });
    }
    let add_par_min = if cfg!(target_arch = "aarch64") {
        usize::MAX
    } else {
        1_048_576
    };
    if n >= add_par_min {
        if let Some(p) = pool.filter(|p| p.worker_count() > 1) {
            let _prof = crate::stage_profile::guard(crate::stage_profile::Stage::AddAssign);
            let d_addr = dst.as_mut_ptr() as usize;
            let s_addr = src.as_ptr() as usize;
            p.execute_dynamic_aligned(n, 256, |_, range| {
                let len = range.end - range.start;
                unsafe {
                    let dp =
                        std::slice::from_raw_parts_mut((d_addr as *mut f32).add(range.start), len);
                    let sp =
                        std::slice::from_raw_parts((s_addr as *const f32).add(range.start), len);
                    add_assign_inner(dp, sp);
                }
            });
            return Ok(());
        }
    }
    add_assign(dst, src)
}

/// Numerically stable softmax in place over `logits`.
pub fn softmax_inplace(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for v in logits.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e;
    }
    if sum > 0.0 {
        let inv = 1.0f32 / sum;
        for v in logits.iter_mut() {
            *v *= inv;
        }
    }
}

/// Decode one token embedding vector `token_id` directly from quantized `token_embd.weight`
/// `[rows = vocab_size, cols = embed_dim]`.
pub fn embed_lookup_row(
    quant: QuantType,
    weights_raw: &[u8],
    vocab_size: usize,
    embed_dim: usize,
    token_id: usize,
    out: &mut [f32],
) -> Result<(), KernelError> {
    if token_id >= vocab_size {
        return Err(KernelError::LengthMismatch {
            expected: vocab_size,
            actual: token_id + 1,
        });
    }
    if out.len() < embed_dim {
        return Err(KernelError::LengthMismatch {
            expected: embed_dim,
            actual: out.len(),
        });
    }
    let row_bytes = quant
        .tensor_nbytes(embed_dim as u64)
        .ok_or(KernelError::UnsupportedQuant(quant))? as usize;
    let total_needed = row_bytes.saturating_mul(vocab_size);
    if weights_raw.len() < total_needed {
        return Err(KernelError::InvalidRowGeometry {
            quant,
            cols: embed_dim,
            expected_min_bytes: total_needed,
            actual_bytes: weights_raw.len(),
        });
    }
    let row = &weights_raw[token_id * row_bytes..(token_id + 1) * row_bytes];
    dequantize_row_to_f32(quant, row, embed_dim, &mut out[..embed_dim])
}

/// Decode a 1D parameter vector (e.g., RMSNorm weight or attention bias) into FP32.
pub fn decode_vec_to_f32(
    quant: QuantType,
    raw: &[u8],
    len: usize,
    out: &mut [f32],
) -> Result<(), KernelError> {
    if out.len() < len {
        return Err(KernelError::LengthMismatch {
            expected: len,
            actual: out.len(),
        });
    }
    dequantize_row_to_f32(quant, raw, len, &mut out[..len])
}

// MinGW's scalar math can differ by one ULP from the Windows reference.
// Use single-precision UCRT functions in RoPE and online softmax. Resolution
// is process-wide and optional, including for self-contained GNU builds.
#[cfg(all(windows, target_arch = "x86_64"))]
pub(crate) mod windows_math {
    use std::ffi::{c_char, c_void, CStr};
    use std::sync::OnceLock;

    type Unary = unsafe extern "C" fn(f32) -> f32;
    struct Functions {
        exp: Unary,
        sin: Unary,
        cos: Unary,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    fn functions() -> Option<&'static Functions> {
        static MATH: OnceLock<Option<Functions>> = OnceLock::new();
        MATH.get_or_init(|| {
            const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x800;
            let name: Vec<u16> = "ucrtbase.dll\0".encode_utf16().collect();
            // SAFETY: the wide string is NUL terminated. Only load the system
            // copy, retaining its handle for the lifetime of the cached functions.
            unsafe {
                let module = LoadLibraryExW(
                    name.as_ptr(),
                    std::ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_SYSTEM32,
                );
                if module.is_null() {
                    return None;
                }
                // All three named CRT exports have the unary float ABI.
                let resolve = |name: &CStr| {
                    let p = GetProcAddress(module, name.as_ptr());
                    if p.is_null() {
                        return None;
                    }
                    Some(std::mem::transmute::<*mut c_void, Unary>(p))
                };
                Some(Functions {
                    exp: resolve(c"expf")?,
                    sin: resolve(c"sinf")?,
                    cos: resolve(c"cosf")?,
                })
            }
        })
        .as_ref()
    }

    #[inline]
    pub(crate) fn exp(x: f32) -> f32 {
        // SAFETY: the cached CRT functions accept any f32.
        match functions() {
            Some(f) => unsafe { (f.exp)(x) },
            None => x.exp(),
        }
    }

    #[inline]
    pub(super) fn sin_cos(x: f32) -> (f32, f32) {
        // SAFETY: the cached CRT functions accept any f32.
        match functions() {
            Some(f) => unsafe { ((f.sin)(x), (f.cos)(x)) },
            None => x.sin_cos(),
        }
    }

    #[test]
    fn softmax_rescale_uses_single_precision_crt() {
        if functions().is_some() {
            // MediMind, position 8, layer 26, attention head 7.
            let delta = 1.379_115_1_f32 - 2.410_928_2_f32;
            assert_eq!(exp(delta), 0.356_360_23);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{compute_parity_stats, quantize_row_to_gguf_q6_k};

    #[test]
    fn rmsnorm_and_swiglu_match_scalar_reference() {
        let x: Vec<f32> = (0..131)
            .map(|i| ((i * 19 % 41) as f32 - 20.0) * 0.125)
            .collect();
        let w: Vec<f32> = (0..131).map(|i| 0.5 + (i % 7) as f32 * 0.25).collect();
        let mut ref_out = vec![0.0f32; 131];
        let mut act_out = vec![0.0f32; 131];

        rmsnorm_scalar(&x, &w, 1e-6, &mut ref_out);
        rmsnorm_into(&x, &w, 1e-6, &mut act_out).expect("rmsnorm_into");
        let stats = compute_parity_stats(&ref_out, &act_out);
        assert!(stats.cosine_similarity > 0.999999);
        assert!(stats.max_abs_err < 1e-5);

        let mut inplace = x.clone();
        rmsnorm_inplace(&mut inplace, &w, 1e-6).expect("rmsnorm_inplace");
        assert!(compute_parity_stats(&ref_out, &inplace).max_abs_err < 1e-5);

        let up: Vec<f32> = (0..131).map(|i| ((i % 13) as f32 - 6.0) * 0.2).collect();
        let mut swi = vec![0.0f32; 131];
        silu_mul_into(&act_out, &up, &mut swi).expect("silu_mul_into");
        let mut swi_in = act_out.clone();
        silu_mul_inplace(&mut swi_in, &up).expect("silu_mul_inplace");
        assert!(compute_parity_stats(&swi, &swi_in).max_abs_err < 1e-7);
    }

    #[test]
    fn rope_preserves_norm_for_llama_and_qwen_styles() {
        let mut v_llama = vec![1.0, -0.5, 0.25, 2.0, -1.25, 0.75, 0.5, -0.1];
        let norm_before: f32 = v_llama.iter().map(|v| v * v).sum::<f32>().sqrt();
        let mut v_qwen = v_llama.clone();

        rope_apply_inplace(
            &mut v_llama,
            1,
            8,
            8,
            7,
            10_000.0,
            RopeStyle::LlamaInterleaved,
        )
        .expect("llama rope");
        rope_apply_inplace(
            &mut v_qwen,
            1,
            8,
            8,
            7,
            1_000_000.0,
            RopeStyle::QwenNeoXHalf,
        )
        .expect("qwen rope");

        let norm_llama: f32 = v_llama.iter().map(|v| v * v).sum::<f32>().sqrt();
        let norm_qwen: f32 = v_qwen.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm_llama - norm_before).abs() < 1e-5);
        assert!((norm_qwen - norm_before).abs() < 1e-5);
        // Different pairing + theta base produce distinct vectors.
        assert!((v_llama[0] - v_qwen[0]).abs() > 1e-3);
    }

    #[test]
    fn q6_k_embedding_lookup_matches_original_row() {
        let vocab = 3;
        let dim = 256;
        let mut raw = Vec::new();
        let mut target_row = Vec::new();
        for tok in 0..vocab {
            let row: Vec<f32> = (0..dim)
                .map(|j| (((tok * 17 + j * 5) % 43) as f32 - 21.0) * 0.05)
                .collect();
            if tok == 1 {
                target_row = row.clone();
            }
            raw.extend_from_slice(&quantize_row_to_gguf_q6_k(&row));
        }
        let mut out = vec![0.0f32; dim];
        embed_lookup_row(QuantType::Q6_K, &raw, vocab, dim, 1, &mut out).expect("lookup");
        let stats = compute_parity_stats(&target_row, &out);
        assert!(
            stats.cosine_similarity > 0.999,
            "Q6_K embedding lookup cosine={}",
            stats.cosine_similarity
        );
    }

    #[test]
    fn imrope_matches_neox_for_text_and_separates_4d_axes() {
        let mut a = vec![1.0f32; 64];
        for (i, v) in a.iter_mut().enumerate() {
            *v = ((i * 11 % 19) as f32 - 9.0) * 0.25;
        }
        let mut b = a.clone();
        rope_apply_inplace(&mut a, 1, 64, 64, 13, 10_000_000.0, RopeStyle::QwenNeoXHalf)
            .expect("neox rope");
        rope_imrope_apply_batch(
            &mut b,
            1,
            1,
            64,
            64,
            &[[13, 13, 13, 13]],
            [11, 11, 10, 0],
            10_000_000.0,
        )
        .expect("imrope text");
        let stats = compute_parity_stats(&a, &b);
        assert!(
            stats.max_abs_err < 1e-5,
            "IMRoPE text parity max_err={}",
            stats.max_abs_err
        );

        let mut c = vec![0.0f32; 64];
        for (i, v) in c.iter_mut().enumerate() {
            *v = ((i * 7 % 17) as f32 - 8.0) * 0.25;
        }
        let c_orig = c.clone();
        rope_imrope_apply_batch(
            &mut c,
            1,
            1,
            64,
            64,
            &[[2, 5, 9, 0]],
            [11, 11, 10, 0],
            10_000_000.0,
        )
        .expect("imrope spatial");
        let norm0: f32 = c_orig.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm1: f32 = c.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm0 - norm1).abs() < 1e-4);
    }

    #[test]
    fn layernorm_gelu_and_vision_rope_behave_cleanly() {
        let x = vec![-2.0, -0.5, 0.5, 2.0, -1.0, 0.0, 1.0, 1.5];
        let mut ln_out = vec![0.0; 8];
        layernorm_into(&x, None, None, 1e-6, &mut ln_out).unwrap();
        let mean = ln_out.iter().sum::<f32>() / 8.0;
        let var = ln_out.iter().map(|v| v * v).sum::<f32>() / 8.0;
        assert!(mean.abs() < 1e-5);
        assert!((var - 1.0).abs() < 1e-4);

        let mut g = x.clone();
        gelu_inplace(&mut g, true);
        assert!(g[5].abs() < 1e-6);
        assert!(g[3] > 1.9);

        let mut vr = x.clone();
        let norm0: f32 = vr.iter().map(|v| v * v).sum::<f32>().sqrt();
        rope_vision_2d_apply_batch(&mut vr, 1, 1, 8, &[[3, 5, 3, 5]], 10_000.0).unwrap();
        let norm1: f32 = vr.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm0 - norm1).abs() < 1e-5);
    }

    #[test]
    fn tiled_rmsnorm_and_silu_match_vector_outputs_bit_for_bit() {
        let n = 512;
        let x: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.13).sin()) * 1.7).collect();
        let w: Vec<f32> = (0..n)
            .map(|i| 0.5 + ((i as f32 * 0.07).cos()) * 0.4)
            .collect();
        let mut expected_norm = vec![0.0f32; n];
        rmsnorm_into(&x, &w, 1e-6, &mut expected_norm).unwrap();
        let mut tiled_norm = vec![0.0f32; n];
        rmsnorm_into_tiles(&x, &w, 1e-6, |b, tile| {
            tiled_norm[b * 256..(b + 1) * 256].copy_from_slice(tile);
        })
        .unwrap();
        for i in 0..n {
            assert_eq!(
                tiled_norm[i].to_bits(),
                expected_norm[i].to_bits(),
                "norm idx={i}"
            );
        }

        let up: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.19).cos()) * 2.3).collect();
        let mut expected_silu = x.clone();
        silu_mul_inplace(&mut expected_silu, &up).unwrap();
        let mut tiled_silu = vec![0.0f32; n];
        silu_mul_into_tiles(&x, &up, |b, tile| {
            tiled_silu[b * 256..(b + 1) * 256].copy_from_slice(tile);
        })
        .unwrap();
        for i in 0..n {
            assert_eq!(
                tiled_silu[i].to_bits(),
                expected_silu[i].to_bits(),
                "silu idx={i}"
            );
        }
    }
}
