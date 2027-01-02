//! Phase 4 Quantized ARM64 SIMD Kernels & Universal Dequantization.
//!
//! Implements pure-Rust (stable toolchain) bit-exact GGUF dequantization for real-world mixed-quant
//! models (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`,
//! `F16`, `BF16`, `F32`) plus dedicated ARM64 NEON & `dotprod` (`vdotq_s32`) GEMV/GEMM kernels for
//! `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, and `Q6_K` with reusable scratch activations.

use std::fmt;

use pocketnpu_hw::cpu::ArmIsaFeatures;
use serde::Serialize;

use crate::bench::f32_dot_row;
use crate::pool::ClusterPool;
use crate::quant::{KernelStrategy, QuantType};

#[derive(Debug)]
pub enum KernelError {
    UnsupportedQuant(QuantType),
    InvalidRowGeometry {
        quant: QuantType,
        cols: usize,
        expected_min_bytes: usize,
        actual_bytes: usize,
    },
    LengthMismatch {
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedQuant(q) => {
                write!(f, "quant format {} is not yet supported", q.as_str())
            }
            Self::InvalidRowGeometry {
                quant,
                cols,
                expected_min_bytes,
                actual_bytes,
            } => write!(
                f,
                "invalid {} tensor payload for cols={}: expected >= {} bytes, got {}",
                quant.as_str(),
                cols,
                expected_min_bytes,
                actual_bytes
            ),
            Self::LengthMismatch { expected, actual } => {
                write!(f, "length mismatch: expected {expected}, got {actual}")
            }
        }
    }
}

impl std::error::Error for KernelError {}

/// Numerical error bounds comparing a quantized or packed kernel output against an FP32 reference.
#[derive(Debug, Clone, Serialize)]
pub struct ParityStats {
    pub len: usize,
    pub max_abs_err: f32,
    pub rms_err: f32,
    pub rel_l2_err: f64,
    pub cosine_similarity: f64,
}

/// Compute `max_abs_err`, `rms_err`, `rel_l2_err`, and `cosine_similarity` between two vectors.
pub fn compute_parity_stats(reference: &[f32], actual: &[f32]) -> ParityStats {
    let n = reference.len().min(actual.len());
    if n == 0 {
        return ParityStats {
            len: 0,
            max_abs_err: 0.0,
            rms_err: 0.0,
            rel_l2_err: 0.0,
            cosine_similarity: 1.0,
        };
    }
    let mut max_abs = 0.0f32;
    let mut sq_err = 0.0f64;
    let mut sq_ref = 0.0f64;
    let mut sq_act = 0.0f64;
    let mut dot = 0.0f64;

    for i in 0..n {
        let r = reference[i];
        let a = actual[i];
        let diff = (r - a).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        let rf = r as f64;
        let af = a as f64;
        sq_err += (rf - af) * (rf - af);
        sq_ref += rf * rf;
        sq_act += af * af;
        dot += rf * af;
    }

    let rms_err = (sq_err / n as f64).sqrt() as f32;
    let rel_l2_err = if sq_ref > 1e-18 {
        (sq_err / sq_ref).sqrt()
    } else {
        sq_err.sqrt()
    };
    let denom = (sq_ref * sq_act).sqrt();
    let cosine_similarity = if denom > 1e-18 {
        (dot / denom).clamp(-1.0, 1.0)
    } else if sq_err < 1e-12 {
        1.0
    } else {
        0.0
    };

    ParityStats {
        len: n,
        max_abs_err: max_abs,
        rms_err,
        rel_l2_err,
        cosine_similarity,
    }
}

/// Convert IEEE-754 binary16 (`f16`) bits to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16 -> normalize into f32.
        let mut e = 127 - 14i32;
        let mut m = mant;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | ((e as u32) << 23) | (m << 13));
    }

    if exp == 31 {
        let f_mant = if mant == 0 {
            0
        } else {
            mant << 13 | 0x0040_0000
        };
        return f32::from_bits(sign | 0x7F80_0000 | f_mant);
    }

    let f_exp = (exp as u32 + (127 - 15)) << 23;
    let f_mant = mant << 13;
    f32::from_bits(sign | f_exp | f_mant)
}

/// Convert `f32` to IEEE-754 binary16 (`f16`) with round-to-nearest-even.
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((mant >> 13) as u16);
    }

    let unbias = exp - 127;
    if unbias > 15 {
        return sign | 0x7C00;
    }
    if unbias < -25 {
        return sign;
    }
    if unbias < -14 {
        let shift = (-14 - unbias) as u32;
        let m = 0x0080_0000 | mant;
        let bits = 13 + shift;
        let rounded = (m + ((1 << (bits - 1)) - 1) + ((m >> bits) & 1)) >> bits;
        return sign | (rounded as u16);
    }

    let h_exp = ((unbias + 15) as u16) << 10;
    let round_bit = 0x0000_1000;
    let mut h_mant = (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    if rem > round_bit || (rem == round_bit && (h_mant & 1) != 0) {
        h_mant += 1;
    }
    sign | h_exp.wrapping_add(h_mant)
}

/// Convert `bfloat16` bits to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub(crate) fn read_u16(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

#[inline]
fn read_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn read_f32(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Exact `ggml` 6-bit scale/min unpacker shared by `Q4_K` and `Q5_K`.
#[inline]
pub(crate) fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Pre-quantized 32-element activation block for `Q4_0`/`Q5_0`/`Q5_1`/`Q8_0` dot products.
/// `bsum` and `d_sum = d * (bsum as f32)` fit inside the trailing `align(16)` padding with zero size growth.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
pub struct Q8_0ActivationBlock {
    pub d: f32,
    pub bsum: i32,
    pub d_sum: f32,
    pub qs: [i8; 32],
}

impl Default for Q8_0ActivationBlock {
    fn default() -> Self {
        Self {
            d: 0.0,
            bsum: 0,
            d_sum: 0.0,
            qs: [0i8; 32],
        }
    }
}

/// Pre-quantized 256-element activation superblock for `Q4_K × Q8_K` dot products.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
pub struct Q8_KActivationBlock {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i32; 16],
}

impl Default for Q8_KActivationBlock {
    fn default() -> Self {
        Self {
            d: 0.0,
            qs: [0i8; 256],
            bsums: [0i32; 16],
        }
    }
}

/// Quantize an activation vector (`f32`) into `Q8_0ActivationBlock` blocks without heap allocation.
pub fn quantize_row_q8_0_into(src: &[f32], dst: &mut [Q8_0ActivationBlock]) {
    let n_blocks = src.len().div_ceil(32);
    debug_assert!(dst.len() >= n_blocks);
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            unsafe { quantize_row_q8_0_into_neon(src, dst, n_blocks) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && dst.len() >= n_blocks {
        let (blocks, tail) = src.as_chunks::<32>();
        unsafe {
            crate::kernels_x86::quantize_q8_0_blocks(blocks, dst);
        }
        if !tail.is_empty() {
            quantize_q8_0_scalar(tail, &mut dst[blocks.len()..]);
        }
        return;
    }
    quantize_q8_0_scalar(src, dst);
}

fn quantize_q8_0_scalar(src: &[f32], dst: &mut [Q8_0ActivationBlock]) {
    let n_blocks = src.len().div_ceil(32);
    for (b, blk) in dst.iter_mut().enumerate().take(n_blocks) {
        let start = b * 32;
        let end = (start + 32).min(src.len());
        let mut amax = 0.0f32;
        for &v in &src[start..end] {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0;
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        blk.d = d;
        blk.qs = [0i8; 32];
        let mut bsum = 0i32;
        for (j, &v) in src[start..end].iter().enumerate() {
            let q = (v * id).round_ties_even().clamp(-127.0, 127.0) as i8;
            blk.qs[j] = q;
            bsum += q as i32;
        }
        blk.bsum = bsum;
        blk.d_sum = d * (bsum as f32);
    }
}

/// Quantize an activation vector (`f32`) into `Q8_KActivationBlock` superblocks (`256` elements).
/// Use symmetric magnitude and round midpoints to even.
/// This keeps the scale and integer codes consistent across scalar and ARM paths.
pub fn quantize_row_q8_k_into(src: &[f32], dst: &mut [Q8_KActivationBlock]) {
    let n_blocks = src.len().div_ceil(256);
    debug_assert!(dst.len() >= n_blocks);
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            unsafe { quantize_row_q8_k_into_neon(src, dst, n_blocks) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && dst.len() >= n_blocks {
        let (blocks, tail) = src.as_chunks::<256>();
        unsafe {
            crate::kernels_x86::quantize_blocks(blocks, dst);
        }
        quantize_k_scalar(tail, &mut dst[blocks.len()..]);
        return;
    }
    quantize_k_scalar(src, dst);
}

fn quantize_k_scalar(src: &[f32], dst: &mut [Q8_KActivationBlock]) {
    let n_blocks = src.len().div_ceil(256);
    for (b, blk) in dst.iter_mut().enumerate().take(n_blocks) {
        let start = b * 256;
        let end = (start + 256).min(src.len());
        let mut amax = 0.0f32;
        for &v in &src[start..end] {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }

        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        blk.d = if id > 0.0 { id.recip() } else { 0.0 };
        blk.qs = [0i8; 256];
        blk.bsums = [0i32; 16];
        for (j, &v) in src[start..end].iter().enumerate() {
            let q = (v * id).round_ties_even().clamp(-127.0, 127.0) as i8;
            blk.qs[j] = q;
            blk.bsums[j / 16] += q as i32;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quantize_row_q8_0_into_neon(
    src: &[f32],
    dst: &mut [Q8_0ActivationBlock],
    n_blocks: usize,
) {
    use core::arch::aarch64::*;
    let vmin = vdupq_n_f32(-127.0);
    let vmax = vdupq_n_f32(127.0);
    for (b, blk) in dst.iter_mut().enumerate().take(n_blocks) {
        let start = b * 32;
        if start + 32 > src.len() {
            let end = src.len();
            let mut amax = 0.0f32;
            for &v in &src[start..end] {
                amax = amax.max(v.abs());
            }
            let d = amax / 127.0;
            let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            blk.d = d;
            blk.qs = [0i8; 32];
            let mut bsum = 0i32;
            for (j, &v) in src[start..end].iter().enumerate() {
                let q = (v * id).round_ties_even().clamp(-127.0, 127.0) as i8;
                blk.qs[j] = q;
                bsum += q as i32;
            }
            blk.bsum = bsum;
            blk.d_sum = d * (bsum as f32);
            continue;
        }
        let sp = src.as_ptr().add(start);
        let mut mx0 = vabsq_f32(vld1q_f32(sp));
        let mut mx1 = vabsq_f32(vld1q_f32(sp.add(4)));
        mx0 = vmaxq_f32(mx0, vabsq_f32(vld1q_f32(sp.add(8))));
        mx1 = vmaxq_f32(mx1, vabsq_f32(vld1q_f32(sp.add(12))));
        mx0 = vmaxq_f32(mx0, vabsq_f32(vld1q_f32(sp.add(16))));
        mx1 = vmaxq_f32(mx1, vabsq_f32(vld1q_f32(sp.add(20))));
        mx0 = vmaxq_f32(mx0, vabsq_f32(vld1q_f32(sp.add(24))));
        mx1 = vmaxq_f32(mx1, vabsq_f32(vld1q_f32(sp.add(28))));
        let amax = vmaxvq_f32(vmaxq_f32(mx0, mx1));
        let d = amax / 127.0;
        blk.d = d;
        let vid = vdupq_n_f32(if amax > 0.0 { 127.0 / amax } else { 0.0 });
        let mut s_acc = vdupq_n_s32(0);
        for half in 0..2 {
            let hp = sp.add(half * 16);
            let s0 = vcvtnq_s32_f32(vminq_f32(
                vmaxq_f32(vmulq_f32(vld1q_f32(hp), vid), vmin),
                vmax,
            ));
            let s1 = vcvtnq_s32_f32(vminq_f32(
                vmaxq_f32(vmulq_f32(vld1q_f32(hp.add(4)), vid), vmin),
                vmax,
            ));
            let s2 = vcvtnq_s32_f32(vminq_f32(
                vmaxq_f32(vmulq_f32(vld1q_f32(hp.add(8)), vid), vmin),
                vmax,
            ));
            let s3 = vcvtnq_s32_f32(vminq_f32(
                vmaxq_f32(vmulq_f32(vld1q_f32(hp.add(12)), vid), vmin),
                vmax,
            ));
            s_acc = vaddq_s32(s_acc, vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3)));
            let lo16 = vcombine_s16(vmovn_s32(s0), vmovn_s32(s1));
            let hi16 = vcombine_s16(vmovn_s32(s2), vmovn_s32(s3));
            let q16 = vcombine_s8(vmovn_s16(lo16), vmovn_s16(hi16));
            vst1q_s8(blk.qs.as_mut_ptr().add(half * 16), q16);
        }
        let bsum = vaddvq_s32(s_acc);
        blk.bsum = bsum;
        blk.d_sum = d * (bsum as f32);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quantize_row_q8_k_into_neon(
    src: &[f32],
    dst: &mut [Q8_KActivationBlock],
    n_blocks: usize,
) {
    let (full, tail) = src.as_chunks::<256>();
    for (input, blk) in full.iter().zip(dst.iter_mut().take(n_blocks)) {
        blk.d = quantize_neon_block(input, &mut blk.qs, |i, v| blk.bsums[i] = i32::from(v));
    }
    if let Some(rest) = dst.get_mut(full.len()..) {
        quantize_k_scalar(tail, rest);
    }
}

/// Quantize directly into either the general input or the compact decode layout.
/// The callback consumes exact signed sums of each 16-byte vector.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn quantize_neon_block(
    input: &[f32; 256],
    qs: &mut [i8; 256],
    mut sum: impl FnMut(usize, i16),
) -> f32 {
    use core::arch::aarch64::*;
    let sp = input.as_ptr();
    let mut m0 = vdupq_n_f32(0.0);
    let mut m1 = vdupq_n_f32(0.0);
    let mut m2 = vdupq_n_f32(0.0);
    let mut m3 = vdupq_n_f32(0.0);
    for k in (0..256).step_by(16) {
        let p = sp.add(k);
        m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(p)));
        m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(p.add(4))));
        m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(p.add(8))));
        m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(p.add(12))));
    }
    let amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    if !id.is_finite() {
        // A subnormal peak can overflow the reciprocal.
        for (g, chunk) in qs.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            for (j, q) in chunk.iter_mut().enumerate() {
                *q = (input[16 * g + j] * id)
                    .round_ties_even()
                    .clamp(-127.0, 127.0) as i8;
            }
            sum(g, chunk.iter().map(|&q| i16::from(q)).sum());
        }
        return 0.0;
    }
    // The finite multiplier normalizes the largest magnitude to 127.
    let factor = vdupq_n_f32(id);
    for (g, chunk) in qs.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let ptr = sp.add(g * 16);
        let load = |i| vcvtnq_s32_f32(vmulq_f32(vld1q_f32(ptr.add(i)), factor));
        let lo = vcombine_s16(vmovn_s32(load(0)), vmovn_s32(load(4)));
        let hi = vcombine_s16(vmovn_s32(load(8)), vmovn_s32(load(12)));
        let q = vcombine_s8(vmovn_s16(lo), vmovn_s16(hi));
        vst1q_s8(chunk.as_mut_ptr(), q);
        sum(g, vaddlvq_s8(q));
    }
    if id > 0.0 {
        id.recip()
    } else {
        0.0
    }
}

/// Dequantize a packed GGUF tensor row (`numel` elements) into `out[..numel]`.
pub fn dequantize_row_to_f32(
    quant: QuantType,
    raw: &[u8],
    numel: usize,
    out: &mut [f32],
) -> Result<(), KernelError> {
    if out.len() < numel {
        return Err(KernelError::LengthMismatch {
            expected: numel,
            actual: out.len(),
        });
    }
    let expected_bytes = quant
        .tensor_nbytes(numel as u64)
        .ok_or(KernelError::UnsupportedQuant(quant))? as usize;
    if raw.len() < expected_bytes {
        return Err(KernelError::InvalidRowGeometry {
            quant,
            cols: numel,
            expected_min_bytes: expected_bytes,
            actual_bytes: raw.len(),
        });
    }

    match quant {
        QuantType::F32 => {
            for (i, dst) in out[..numel].iter_mut().enumerate() {
                *dst = read_f32(&raw[i * 4..i * 4 + 4]);
            }
        }
        QuantType::F16 => {
            for (i, dst) in out[..numel].iter_mut().enumerate() {
                *dst = f16_to_f32(read_u16(&raw[i * 2..i * 2 + 2]));
            }
        }
        QuantType::BF16 => {
            for (i, dst) in out[..numel].iter_mut().enumerate() {
                *dst = bf16_to_f32(read_u16(&raw[i * 2..i * 2 + 2]));
            }
        }
        QuantType::Q4_0 => dequant_q4_0(raw, numel, out),
        QuantType::Q4_1 => dequant_q4_1(raw, numel, out),
        QuantType::Q5_0 => dequant_q5_0(raw, numel, out),
        QuantType::Q5_1 => dequant_q5_1(raw, numel, out),
        QuantType::Q8_0 => dequant_q8_0(raw, numel, out),
        QuantType::Q2_K => dequant_q2_k(raw, numel, out),
        QuantType::Q3_K => dequant_q3_k(raw, numel, out),
        QuantType::Q4_K => dequant_q4_k(raw, numel, out),
        QuantType::Q5_K => dequant_q5_k(raw, numel, out),
        QuantType::Q6_K => dequant_q6_k(raw, numel, out),
        QuantType::Q8_K => dequant_q8_k(raw, numel, out),
        QuantType::IQ4_NL => crate::kernels_iq::dequant_iq4_nl(raw, numel, out),
        QuantType::IQ4_XS => crate::kernels_iq::dequant_iq4_xs(raw, numel, out),
        QuantType::IQ2_XS => crate::kernels_iq23::dequant_iq2_xs(raw, numel, out),
        QuantType::IQ2_S => crate::kernels_iq23::dequant_iq2_s(raw, numel, out),
        QuantType::IQ3_XXS => crate::kernels_iq23::dequant_iq3_xxs(raw, numel, out),
        other => return Err(KernelError::UnsupportedQuant(other)),
    }
    Ok(())
}

fn dequant_q4_0(raw: &[u8], numel: usize, out: &mut [f32]) {
    let nb = numel.div_ceil(32);
    for i in 0..nb {
        let blk = &raw[i * 18..(i + 1) * 18];
        let d = f16_to_f32(read_u16(&blk[0..2]));
        let base = i * 32;
        for j in 0..16 {
            let b = blk[2 + j];
            let x0 = ((b & 0x0F) as i32 - 8) as f32;
            let x1 = ((b >> 4) as i32 - 8) as f32;
            if base + j < numel {
                out[base + j] = x0 * d;
            }
            if base + j + 16 < numel {
                out[base + j + 16] = x1 * d;
            }
        }
    }
}

fn dequant_q4_1(raw: &[u8], numel: usize, out: &mut [f32]) {
    let nb = numel.div_ceil(32);
    for i in 0..nb {
        let blk = &raw[i * 20..(i + 1) * 20];
        let d = f16_to_f32(read_u16(&blk[0..2]));
        let m = f16_to_f32(read_u16(&blk[2..4]));
        let base = i * 32;
        for j in 0..16 {
            let b = blk[4 + j];
            let x0 = (b & 0x0F) as f32;
            let x1 = (b >> 4) as f32;
            if base + j < numel {
                out[base + j] = x0 * d + m;
            }
            if base + j + 16 < numel {
                out[base + j + 16] = x1 * d + m;
            }
        }
    }
}

fn dequant_q5_0(raw: &[u8], numel: usize, out: &mut [f32]) {
    let nb = numel.div_ceil(32);
    for i in 0..nb {
        let blk = &raw[i * 22..(i + 1) * 22];
        let d = f16_to_f32(read_u16(&blk[0..2]));
        let qh = read_u32(&blk[2..6]);
        let base = i * 32;
        for j in 0..16 {
            let b = blk[6 + j];
            let xh0 = (((qh >> j) << 4) & 0x10) as i32;
            let xh1 = ((qh >> (j + 12)) & 0x10) as i32;
            let x0 = (((b & 0x0F) as i32 | xh0) - 16) as f32;
            let x1 = (((b >> 4) as i32 | xh1) - 16) as f32;
            if base + j < numel {
                out[base + j] = x0 * d;
            }
            if base + j + 16 < numel {
                out[base + j + 16] = x1 * d;
            }
        }
    }
}

fn dequant_q5_1(raw: &[u8], numel: usize, out: &mut [f32]) {
    let nb = numel.div_ceil(32);
    for i in 0..nb {
        let blk = &raw[i * 24..(i + 1) * 24];
        let d = f16_to_f32(read_u16(&blk[0..2]));
        let m = f16_to_f32(read_u16(&blk[2..4]));
        let qh = read_u32(&blk[4..8]);
        let base = i * 32;
        for j in 0..16 {
            let b = blk[8 + j];
            let xh0 = (((qh >> j) << 4) & 0x10) as i32;
            let xh1 = ((qh >> (j + 12)) & 0x10) as i32;
            let x0 = ((b & 0x0F) as i32 | xh0) as f32;
            let x1 = ((b >> 4) as i32 | xh1) as f32;
            if base + j < numel {
                out[base + j] = x0 * d + m;
            }
            if base + j + 16 < numel {
                out[base + j + 16] = x1 * d + m;
            }
        }
    }
}

fn dequant_q8_0(raw: &[u8], numel: usize, out: &mut [f32]) {
    let nb = numel.div_ceil(32);
    for i in 0..nb {
        let blk = &raw[i * 34..(i + 1) * 34];
        let d = f16_to_f32(read_u16(&blk[0..2]));
        let base = i * 32;
        for j in 0..32 {
            if base + j < numel {
                out[base + j] = (blk[2 + j] as i8 as f32) * d;
            }
        }
    }
}

fn dequant_q2_k(raw: &[u8], numel: usize, out: &mut [f32]) {
    let nb = numel.div_ceil(256);
    for i in 0..nb {
        let blk = &raw[i * 84..(i + 1) * 84];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(read_u16(&blk[80..82]));
        let dmin = f16_to_f32(read_u16(&blk[82..84]));
        let mut y_idx = i * 256;
        let mut is = 0usize;
        for n in 0..2 {
            let q = &qs[n * 32..(n + 1) * 32];
            for shift in [0u8, 2, 4, 6] {
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0x0F) as f32;
                let ml = dmin * (sc >> 4) as f32;
                for &qb in &q[0..16] {
                    if y_idx < numel {
                        out[y_idx] = dl * ((qb >> shift) & 3) as f32 - ml;
                    }
                    y_idx += 1;
                }
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0x0F) as f32;
                let ml = dmin * (sc >> 4) as f32;
                for &qb in &q[16..32] {
                    if y_idx < numel {
                        out[y_idx] = dl * ((qb >> shift) & 3) as f32 - ml;
                    }
                    y_idx += 1;
                }
            }
        }
    }
}

fn dequant_q3_k(raw: &[u8], numel: usize, out: &mut [f32]) {
    let nb = numel.div_ceil(256);
    for i in 0..nb {
        let blk = &raw[i * 110..(i + 1) * 110];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let raw_sc = &blk[96..108];
        let d_all = f16_to_f32(read_u16(&blk[108..110]));

        const KMASK1: u32 = 0x0303_0303;
        const KMASK2: u32 = 0x0f0f_0f0f;
        let a0 = read_u32(&raw_sc[0..4]);
        let a1 = read_u32(&raw_sc[4..8]);
        let a2 = read_u32(&raw_sc[8..12]);
        let words = [
            (a0 & KMASK2) | ((a2 & KMASK1) << 4),
            (a1 & KMASK2) | (((a2 >> 2) & KMASK1) << 4),
            ((a0 >> 4) & KMASK2) | (((a2 >> 4) & KMASK1) << 4),
            ((a1 >> 4) & KMASK2) | (((a2 >> 6) & KMASK1) << 4),
        ];
        let mut scales = [0i8; 16];
        for (wi, &w) in words.iter().enumerate() {
            let b = w.to_le_bytes();
            for k in 0..4 {
                scales[wi * 4 + k] = (b[k] as i32 - 32) as i8;
            }
        }

        let mut y_idx = i * 256;
        let mut is = 0usize;
        for n in 0..2 {
            let q = &qs[n * 32..(n + 1) * 32];
            let m_base = 1u8 << (4 * n);
            for j in 0..4 {
                let shift = j * 2;
                let m = m_base << j;
                for half16 in 0..2 {
                    let dl = d_all * (scales[is] as f32);
                    is += 1;
                    let off = half16 * 16;
                    for l in 0..16 {
                        let q2 = ((q[off + l] >> shift) & 3) as i32;
                        let hsub = if (hmask[off + l] & m) == 0 { 4 } else { 0 };
                        if y_idx < numel {
                            out[y_idx] = dl * ((q2 - hsub) as f32);
                        }
                        y_idx += 1;
                    }
                }
            }
        }
    }
}

fn dequant_q4_k(raw: &[u8], numel: usize, out: &mut [f32]) {
    let nb = numel.div_ceil(256);
    for i in 0..nb {
        let blk = &raw[i * 144..(i + 1) * 144];
        let d = f16_to_f32(read_u16(&blk[0..2]));
        let dmin = f16_to_f32(read_u16(&blk[2..4]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let mut y_idx = i * 256;
        let mut is = 0usize;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            is += 2;
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            for l in 0..32 {
                if y_idx + l < numel {
                    out[y_idx + l] = d1 * ((q[l] & 0x0F) as f32) - min1;
                }
                if y_idx + 32 + l < numel {
                    out[y_idx + 32 + l] = d2 * ((q[l] >> 4) as f32) - min2;
                }
            }
            y_idx += 64;
        }
    }
}

fn dequant_q5_k(raw: &[u8], numel: usize, out: &mut [f32]) {
    let nb = numel.div_ceil(256);
    for i in 0..nb {
        let blk = &raw[i * 176..(i + 1) * 176];
        let d = f16_to_f32(read_u16(&blk[0..2]));
        let dmin = f16_to_f32(read_u16(&blk[2..4]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let mut y_idx = i * 256;
        let mut is = 0usize;
        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            is += 2;
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let u1 = 1u8 << (2 * chunk);
            let u2 = 2u8 << (2 * chunk);
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            for l in 0..32 {
                let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                if y_idx + l < numel {
                    out[y_idx + l] = d1 * (((q[l] & 0x0F) + h1) as f32) - min1;
                }
                if y_idx + 32 + l < numel {
                    out[y_idx + 32 + l] = d2 * (((q[l] >> 4) + h2) as f32) - min2;
                }
            }
            y_idx += 64;
        }
    }
}

fn dequant_q6_k(raw: &[u8], numel: usize, out: &mut [f32]) {
    let nb = numel.div_ceil(256);
    for i in 0..nb {
        let blk = &raw[i * 210..(i + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_to_f32(read_u16(&blk[208..210]));

        for half in 0..2 {
            let y_base = i * 256 + half * 128;
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &scales[half * 8..(half + 1) * 8];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql_h[l] & 0x0F) | ((qh_h[l] & 0x03) << 4)) as i32) - 32;
                let q2 = (((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 0x03) << 4)) as i32) - 32;
                let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i32) - 32;
                let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i32) - 32;

                if y_base + l < numel {
                    out[y_base + l] = d * (sc_h[is] as i8 as f32) * (q1 as f32);
                }
                if y_base + l + 32 < numel {
                    out[y_base + l + 32] = d * (sc_h[is + 2] as i8 as f32) * (q2 as f32);
                }
                if y_base + l + 64 < numel {
                    out[y_base + l + 64] = d * (sc_h[is + 4] as i8 as f32) * (q3 as f32);
                }
                if y_base + l + 96 < numel {
                    out[y_base + l + 96] = d * (sc_h[is + 6] as i8 as f32) * (q4 as f32);
                }
            }
        }
    }
}

fn dequant_q8_k(raw: &[u8], numel: usize, out: &mut [f32]) {
    let nb = numel.div_ceil(256);
    for i in 0..nb {
        let blk = &raw[i * 292..(i + 1) * 292];
        let d = read_f32(&blk[0..4]);
        let base = i * 256;
        for j in 0..256 {
            if base + j < numel {
                out[base + j] = (blk[4 + j] as i8 as f32) * d;
            }
        }
    }
}

/// Encode `src` (`cols` divisible by 32) into raw GGUF `Q4_0` bytes (`18` B / `32` weights).
pub fn quantize_row_to_gguf_q4_0(src: &[f32]) -> Vec<u8> {
    let nb = src.len().div_ceil(32);
    let mut out = vec![0u8; nb * 18];
    for i in 0..nb {
        let base = i * 32;
        let end = (base + 32).min(src.len());
        let mut amax = 0.0f32;
        let mut signed_amax = 0.0f32;
        for &v in &src[base..end] {
            if v.abs() > amax {
                amax = v.abs();
                signed_amax = v;
            }
        }
        let d = signed_amax / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let blk = &mut out[i * 18..(i + 1) * 18];
        blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for j in 0..16 {
            let v0 = if base + j < end { src[base + j] } else { 0.0 };
            let v1 = if base + j + 16 < end {
                src[base + j + 16]
            } else {
                0.0
            };
            let xi0 = ((v0 * id + 8.5) as i32).clamp(0, 15) as u8;
            let xi1 = ((v1 * id + 8.5) as i32).clamp(0, 15) as u8;
            blk[2 + j] = xi0 | (xi1 << 4);
        }
    }
    out
}

/// Encode `src` into raw GGUF `Q8_0` bytes (`34` B / `32` weights).
pub fn quantize_row_to_gguf_q8_0(src: &[f32]) -> Vec<u8> {
    let nb = src.len().div_ceil(32);
    let mut out = vec![0u8; nb * 34];
    for i in 0..nb {
        let base = i * 32;
        let end = (base + 32).min(src.len());
        let mut amax = 0.0f32;
        for &v in &src[base..end] {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let blk = &mut out[i * 34..(i + 1) * 34];
        blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for j in 0..32 {
            let v = if base + j < end { src[base + j] } else { 0.0 };
            blk[2 + j] = ((v * id).round().clamp(-127.0, 127.0) as i8) as u8;
        }
    }
    out
}

/// Encode `src` into raw GGUF `Q4_K` bytes (`144` B / `256` weights).
pub fn quantize_row_to_gguf_q4_k(src: &[f32]) -> Vec<u8> {
    let nb = src.len().div_ceil(256);
    let mut out = vec![0u8; nb * 144];
    for i in 0..nb {
        let mut block_vals = [0.0f32; 256];
        let base = i * 256;
        let copy_len = src.len().saturating_sub(base).min(256);
        block_vals[..copy_len].copy_from_slice(&src[base..base + copy_len]);

        let mut sub_scales = [0.0f32; 8];
        let mut sub_mins = [0.0f32; 8];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;
        for j in 0..8 {
            let sub = &block_vals[j * 32..(j + 1) * 32];
            let mut vmin = 0.0f32;
            let mut vmax = sub[0];
            for &v in sub {
                if v < vmin {
                    vmin = v;
                }
                if v > vmax {
                    vmax = v;
                }
            }
            let min_pos = (-vmin).max(0.0);
            let scale = ((vmax - vmin) / 15.0).max(0.0);
            sub_scales[j] = scale;
            sub_mins[j] = min_pos;
            max_scale = max_scale.max(scale);
            max_min = max_min.max(min_pos);
        }

        let d = if max_scale > 0.0 {
            max_scale / 63.0
        } else {
            0.0
        };
        let dmin = if max_min > 0.0 { max_min / 63.0 } else { 0.0 };
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let inv_dmin = if dmin > 0.0 { 1.0 / dmin } else { 0.0 };

        let mut ls = [0u8; 8];
        let mut lm = [0u8; 8];
        for j in 0..8 {
            ls[j] = (sub_scales[j] * inv_d).round().clamp(0.0, 63.0) as u8;
            lm[j] = (sub_mins[j] * inv_dmin).round().clamp(0.0, 63.0) as u8;
        }

        let blk = &mut out[i * 144..(i + 1) * 144];
        blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        blk[2..4].copy_from_slice(&f32_to_f16(dmin).to_le_bytes());
        // Pack 6-bit ls & lm into 12-byte GGUF scales layout.
        for j in 0..4 {
            blk[4 + j] = (ls[j] & 63) | ((ls[j + 4] >> 4) << 6);
            blk[8 + j] = (lm[j] & 63) | ((lm[j + 4] >> 4) << 6);
            blk[12 + j] = (ls[j + 4] & 0x0F) | ((lm[j + 4] & 0x0F) << 4);
        }

        let d_eff = f16_to_f32(read_u16(&blk[0..2]));
        let dmin_eff = f16_to_f32(read_u16(&blk[2..4]));
        for chunk in 0..4 {
            let s0 = d_eff * (ls[2 * chunk] as f32);
            let m0 = dmin_eff * (lm[2 * chunk] as f32);
            let inv_s0 = if s0 > 0.0 { 1.0 / s0 } else { 0.0 };

            let s1 = d_eff * (ls[2 * chunk + 1] as f32);
            let m1 = dmin_eff * (lm[2 * chunk + 1] as f32);
            let inv_s1 = if s1 > 0.0 { 1.0 / s1 } else { 0.0 };

            for l in 0..32 {
                let x0 = block_vals[chunk * 64 + l];
                let x1 = block_vals[chunk * 64 + 32 + l];
                let q0 = ((x0 + m0) * inv_s0).round().clamp(0.0, 15.0) as u8;
                let q1 = ((x1 + m1) * inv_s1).round().clamp(0.0, 15.0) as u8;
                blk[16 + chunk * 32 + l] = q0 | (q1 << 4);
            }
        }
    }
    out
}

/// Encode `src` into raw GGUF `Q5_K` bytes (`176` B / `256` weights) for parity testing.
pub fn quantize_row_to_gguf_q5_k(src: &[f32]) -> Vec<u8> {
    let nb = src.len().div_ceil(256);
    let mut out = vec![0u8; nb * 176];
    for i in 0..nb {
        let mut block_vals = [0.0f32; 256];
        let base = i * 256;
        let copy_len = src.len().saturating_sub(base).min(256);
        block_vals[..copy_len].copy_from_slice(&src[base..base + copy_len]);

        let mut sub_scales = [0.0f32; 8];
        let mut sub_mins = [0.0f32; 8];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;
        for j in 0..8 {
            let sub = &block_vals[j * 32..(j + 1) * 32];
            let mut vmin = 0.0f32;
            let mut vmax = sub[0];
            for &v in sub {
                if v < vmin {
                    vmin = v;
                }
                if v > vmax {
                    vmax = v;
                }
            }
            let min_pos = (-vmin).max(0.0);
            let scale = ((vmax - vmin) / 31.0).max(0.0);
            sub_scales[j] = scale;
            sub_mins[j] = min_pos;
            max_scale = max_scale.max(scale);
            max_min = max_min.max(min_pos);
        }

        let d = if max_scale > 0.0 {
            max_scale / 63.0
        } else {
            0.0
        };
        let dmin = if max_min > 0.0 { max_min / 63.0 } else { 0.0 };
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        let inv_dmin = if dmin > 0.0 { 1.0 / dmin } else { 0.0 };
        let mut ls = [0u8; 8];
        let mut lm = [0u8; 8];
        for j in 0..8 {
            ls[j] = (sub_scales[j] * inv_d).round().clamp(0.0, 63.0) as u8;
            lm[j] = (sub_mins[j] * inv_dmin).round().clamp(0.0, 63.0) as u8;
        }

        let blk = &mut out[i * 176..(i + 1) * 176];
        blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        blk[2..4].copy_from_slice(&f32_to_f16(dmin).to_le_bytes());
        for j in 0..4 {
            blk[4 + j] = (ls[j] & 63) | ((ls[j + 4] >> 4) << 6);
            blk[8 + j] = (lm[j] & 63) | ((lm[j + 4] >> 4) << 6);
            blk[12 + j] = (ls[j + 4] & 0x0F) | ((lm[j + 4] & 0x0F) << 4);
        }

        let d_eff = f16_to_f32(read_u16(&blk[0..2]));
        let dmin_eff = f16_to_f32(read_u16(&blk[2..4]));
        for chunk in 0..4 {
            let s0 = d_eff * (ls[2 * chunk] as f32);
            let m0 = dmin_eff * (lm[2 * chunk] as f32);
            let inv_s0 = if s0 > 0.0 { 1.0 / s0 } else { 0.0 };

            let s1 = d_eff * (ls[2 * chunk + 1] as f32);
            let m1 = dmin_eff * (lm[2 * chunk + 1] as f32);
            let inv_s1 = if s1 > 0.0 { 1.0 / s1 } else { 0.0 };

            let u1 = 1u8 << (2 * chunk);
            let u2 = 2u8 << (2 * chunk);
            for l in 0..32 {
                let x0 = block_vals[chunk * 64 + l];
                let x1 = block_vals[chunk * 64 + 32 + l];
                let q0 = ((x0 + m0) * inv_s0).round().clamp(0.0, 31.0) as u8;
                let q1 = ((x1 + m1) * inv_s1).round().clamp(0.0, 31.0) as u8;
                blk[48 + chunk * 32 + l] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                if (q0 & 16) != 0 {
                    blk[16 + l] |= u1;
                }
                if (q1 & 16) != 0 {
                    blk[16 + l] |= u2;
                }
            }
        }
    }
    out
}

/// Encode `src` into raw GGUF `Q6_K` bytes (`210` B / `256` weights) for parity testing.
pub fn quantize_row_to_gguf_q6_k(src: &[f32]) -> Vec<u8> {
    let nb = src.len().div_ceil(256);
    let mut out = vec![0u8; nb * 210];
    for i in 0..nb {
        let mut block_vals = [0.0f32; 256];
        let base = i * 256;
        let copy_len = src.len().saturating_sub(base).min(256);
        block_vals[..copy_len].copy_from_slice(&src[base..base + copy_len]);

        let mut scales_f = [0.0f32; 16];
        let mut max_scale = 0.0f32;
        for (g, sf) in scales_f.iter_mut().enumerate() {
            let mut amax = 0.0f32;
            for &v in &block_vals[g * 16..(g + 1) * 16] {
                amax = amax.max(v.abs());
            }
            *sf = amax / 31.0;
            max_scale = max_scale.max(*sf);
        }

        let d = if max_scale > 0.0 {
            max_scale / 127.0
        } else {
            0.0
        };
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };

        let blk = &mut out[i * 210..(i + 1) * 210];
        blk[208..210].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        let d_eff = f16_to_f32(read_u16(&blk[208..210]));

        let mut qs = [0u8; 256];
        for g in 0..16 {
            let sc = (scales_f[g] * inv_d).round().clamp(-127.0, 127.0) as i8;
            blk[192 + g] = sc as u8;
            let eff = d_eff * (sc as f32);
            let inv_eff = if eff != 0.0 { 1.0 / eff } else { 0.0 };
            for l in 0..16 {
                let q = (block_vals[g * 16 + l] * inv_eff + 32.0)
                    .round()
                    .clamp(0.0, 63.0) as u8;
                qs[g * 16 + l] = q;
            }
        }

        for half in 0..2 {
            let qh_off = half * 128;
            let ql_dst = half * 64;
            let qh_dst = 128 + half * 32;
            for l in 0..32 {
                let q1 = qs[qh_off + l];
                let q2 = qs[qh_off + l + 32];
                let q3 = qs[qh_off + l + 64];
                let q4 = qs[qh_off + l + 96];
                blk[ql_dst + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
                blk[ql_dst + l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
                blk[qh_dst + l] = ((q1 >> 4) & 3)
                    | (((q2 >> 4) & 3) << 2)
                    | (((q3 >> 4) & 3) << 4)
                    | (((q4 >> 4) & 3) << 6);
            }
        }
    }
    out
}

/// Active SIMD backend label for Phase 4 quantized row kernels (ARM64 compatibility signature).
pub fn quant_kernel_label(quant: QuantType, isa: &ArmIsaFeatures) -> &'static str {
    let arch_fallback = if cfg!(target_arch = "aarch64") {
        "dequant_f32_neon"
    } else {
        "dequant_f32_scalar"
    };
    match quant.v1_kernel_strategy(isa) {
        KernelStrategy::FastSimdDotProd => match quant {
            QuantType::Q4_0 => "q4_0_q8_0_dotprod",
            QuantType::Q5_0 => "q5_0_q8_0_dotprod",
            QuantType::Q5_1 => "q5_1_q8_0_dotprod",
            QuantType::Q8_0 => "q8_0_q8_0_dotprod",
            QuantType::Q4_K => "q4_k_q8_k_dotprod",
            QuantType::Q5_K => "q5_k_q8_k_dotprod",
            QuantType::Q6_K => "q6_k_q8_k_dotprod",
            _ => "f32_neon_fallback",
        },
        KernelStrategy::FastSimdAvx2 => match quant {
            QuantType::Q4_0 => "q4_0_q8_0_avx2",
            QuantType::Q5_0 => "q5_0_q8_0_avx2",
            QuantType::Q5_1 => "q5_1_q8_0_avx2",
            QuantType::Q8_0 => "q8_0_q8_0_avx2",
            QuantType::Q4_K => "q4_k_q8_k_avx2",
            QuantType::Q5_K => "q5_k_q8_k_avx2",
            QuantType::Q6_K => "q6_k_q8_k_avx2",
            QuantType::F32 => "f32_avx2_fma",
            _ => "dequant_f32_scalar",
        },
        KernelStrategy::FastSimdNeon => match quant {
            QuantType::Q4_0 => "q4_0_q8_0_neon",
            QuantType::Q5_0 => "q5_0_q8_0_neon",
            QuantType::Q5_1 => "q5_1_q8_0_neon",
            QuantType::Q8_0 => "q8_0_q8_0_neon",
            QuantType::Q4_K => "q4_k_q8_k_neon",
            QuantType::Q5_K => "q5_k_q8_k_neon",
            QuantType::Q6_K => "q6_k_q8_k_neon",
            QuantType::F32 => "f32_neon_4x",
            _ => "f32_scalar_fallback",
        },
        KernelStrategy::F32DequantFallback => arch_fallback,
    }
}

/// Architecture-aware active kernel label across ARM64, x86-64 AVX2, RISC-V, and scalar targets.
pub fn quant_kernel_label_for_cpu(
    quant: QuantType,
    cpu: &pocketnpu_hw::cpu::CpuProfile,
) -> &'static str {
    match quant.v1_kernel_strategy_for_cpu(cpu) {
        KernelStrategy::FastSimdAvx2 => match quant {
            QuantType::Q4_0 => "q4_0_q8_0_avx2",
            QuantType::Q5_0 => "q5_0_q8_0_avx2",
            QuantType::Q5_1 => "q5_1_q8_0_avx2",
            QuantType::Q8_0 => "q8_0_q8_0_avx2",
            QuantType::Q4_K => "q4_k_q8_k_avx2",
            QuantType::Q5_K => "q5_k_q8_k_avx2",
            QuantType::Q6_K => "q6_k_q8_k_avx2",
            QuantType::F32 => "f32_avx2_fma",
            _ => "dequant_f32_scalar",
        },
        _ => quant_kernel_label(quant, &cpu.isa),
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn f16_pair_to_f32_hw(ptr: *const u8) -> (f32, f32) {
    use core::arch::aarch64::*;
    let raw = core::ptr::read_unaligned(ptr as *const u32);
    let converted: float32x4_t;
    core::arch::asm!(
        "fcvtl {dst:v}.4s, {src:v}.4h",
        dst = out(vreg) converted,
        src = in(vreg) f32::from_bits(raw),
        options(pure, nomem, nostack)
    );
    (
        vgetq_lane_f32::<0>(converted),
        vgetq_lane_f32::<1>(converted),
    )
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn f16_one_to_f32_hw(ptr: *const u8) -> f32 {
    use core::arch::aarch64::*;
    let raw = core::ptr::read_unaligned(ptr as *const u16) as u32;
    let converted: float32x4_t;
    core::arch::asm!(
        "fcvtl {dst:v}.4s, {src:v}.4h",
        dst = out(vreg) converted,
        src = in(vreg) f32::from_bits(raw),
        options(pure, nomem, nostack)
    );
    vgetq_lane_f32::<0>(converted)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn f16_two_to_f32_hw(p0: *const u8, p1: *const u8) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::*;
    let h0 = core::ptr::read_unaligned(p0 as *const u16) as u32;
    let h1 = core::ptr::read_unaligned(p1 as *const u16) as u32;
    let raw = h0 | (h1 << 16);
    let converted: float32x4_t;
    core::arch::asm!(
        "fcvtl {dst:v}.4s, {src:v}.4h",
        dst = out(vreg) converted,
        src = in(vreg) f32::from_bits(raw),
        options(pure, nomem, nostack)
    );
    converted
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn f16_four_to_f32_hw(
    p0: *const u8,
    p1: *const u8,
    p2: *const u8,
    p3: *const u8,
) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::*;
    let h0 = core::ptr::read_unaligned(p0 as *const u16) as u64;
    let h1 = core::ptr::read_unaligned(p1 as *const u16) as u64;
    let h2 = core::ptr::read_unaligned(p2 as *const u16) as u64;
    let h3 = core::ptr::read_unaligned(p3 as *const u16) as u64;
    let packed = h0 | (h1 << 16) | (h2 << 32) | (h3 << 48);
    let converted: float32x4_t;
    core::arch::asm!(
        "fcvtl {dst:v}.4s, {src:v}.4h",
        dst = out(vreg) converted,
        src = in(vreg) f64::from_bits(packed),
        options(pure, nomem, nostack)
    );
    converted
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn f16_four_pairs_to_f32_hw(
    p0: *const u8,
    p1: *const u8,
    p2: *const u8,
    p3: *const u8,
) -> (
    core::arch::aarch64::float32x4_t,
    core::arch::aarch64::float32x4_t,
) {
    use core::arch::aarch64::*;
    let u0 = core::ptr::read_unaligned(p0 as *const u32) as u64;
    let u1 = core::ptr::read_unaligned(p1 as *const u32) as u64;
    let u2 = core::ptr::read_unaligned(p2 as *const u32) as u64;
    let u3 = core::ptr::read_unaligned(p3 as *const u32) as u64;
    let p01 = u0 | (u1 << 32);
    let p23 = u2 | (u3 << 32);
    let f01: float32x4_t;
    let f23: float32x4_t;
    core::arch::asm!(
        "fcvtl {d0:v}.4s, {s0:v}.4h\n\
         fcvtl {d1:v}.4s, {s1:v}.4h",
        d0 = out(vreg) f01,
        d1 = out(vreg) f23,
        s0 = in(vreg) f64::from_bits(p01),
        s1 = in(vreg) f64::from_bits(p23),
        options(pure, nomem, nostack)
    );
    (vuzp1q_f32(f01, f23), vuzp2q_f32(f01, f23))
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn prefetch_l1(ptr: *const u8) {
    core::arch::asm!(
        "prfm pldl1keep, [{p}]",
        p = in(reg) ptr,
        options(nostack, readonly, preserves_flags)
    );
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn decode_q5_k_scales_mins(
    blk_ptr: *const u8,
) -> (
    core::arch::aarch64::int16x8_t,
    core::arch::aarch64::int16x8_t,
) {
    use core::arch::aarch64::*;
    const KMASK1: u32 = 0x3f3f_3f3f;
    const KMASK2: u32 = 0x0f0f_0f0f;
    const KMASK3: u32 = 0x0303_0303;
    let u0 = core::ptr::read_unaligned(blk_ptr.add(4) as *const u32);
    let u1 = core::ptr::read_unaligned(blk_ptr.add(8) as *const u32);
    let u2 = core::ptr::read_unaligned(blk_ptr.add(12) as *const u32);
    let sc_lo = u0 & KMASK1;
    let mn_lo = u1 & KMASK1;
    let sc_hi = (u2 & KMASK2) | (((u0 >> 6) & KMASK3) << 4);
    let mn_hi = ((u2 >> 4) & KMASK2) | (((u1 >> 6) & KMASK3) << 4);
    let sc_u8 = vcreate_u8((sc_lo as u64) | ((sc_hi as u64) << 32));
    let mn_u8 = vcreate_u8((mn_lo as u64) | ((mn_hi as u64) << 32));
    (
        vreinterpretq_s16_u16(vmovl_u8(sc_u8)),
        vreinterpretq_s16_u16(vmovl_u8(mn_u8)),
    )
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn unpack_q5_k_group<const G: usize>(
    q: *const u8,
    hi0: core::arch::aarch64::uint8x16_t,
    hi1: core::arch::aarch64::uint8x16_t,
    mask0f: core::arch::aarch64::uint8x16_t,
    v16: core::arch::aarch64::uint8x16_t,
) -> [core::arch::aarch64::int8x16_t; 4] {
    use core::arch::aarch64::*;
    let q0 = vld1q_u8(q);
    let q1 = vld1q_u8(q.add(16));
    // Each group uses two high-plane bits. SRI inserts the upper nibble
    // directly under bit 4, then the mask discards unrelated planes.
    let planes = |h| match G {
        0 => (vshlq_n_u8::<4>(h), vshlq_n_u8::<3>(h)),
        1 => (vshlq_n_u8::<2>(h), vshlq_n_u8::<1>(h)),
        2 => (h, vshrq_n_u8::<1>(h)),
        _ => (vshrq_n_u8::<2>(h), vshrq_n_u8::<3>(h)),
    };
    let (l0, u0) = planes(hi0);
    let (l1, u1) = planes(hi1);
    let mask = vorrq_u8(mask0f, v16);
    [
        vreinterpretq_s8_u8(vandq_u8(vbslq_u8(v16, l0, q0), mask)),
        vreinterpretq_s8_u8(vandq_u8(vbslq_u8(v16, l1, q1), mask)),
        vreinterpretq_s8_u8(vandq_u8(vsriq_n_u8::<4>(u0, q0), mask)),
        vreinterpretq_s8_u8(vandq_u8(vsriq_n_u8::<4>(u1, q1), mask)),
    ]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn unpack_q6_k_sub_unsigned(
    ql_h: *const u8,
    qh_h: *const u8,
    off: usize,
    mask0f: core::arch::aarch64::uint8x16_t,
    mask30: core::arch::aarch64::uint8x16_t,
) -> [core::arch::aarch64::int8x16_t; 4] {
    use core::arch::aarch64::*;
    let ql0 = vld1q_u8(ql_h.add(off));
    let ql1 = vld1q_u8(ql_h.add(off + 32));
    let qhv = vld1q_u8(qh_h.add(off));
    let mask = vorrq_u8(mask0f, mask30);
    [
        vreinterpretq_s8_u8(vandq_u8(vbslq_u8(mask30, vshlq_n_u8::<4>(qhv), ql0), mask)),
        vreinterpretq_s8_u8(vandq_u8(vbslq_u8(mask30, vshlq_n_u8::<2>(qhv), ql1), mask)),
        vreinterpretq_s8_u8(vandq_u8(vsriq_n_u8::<4>(qhv, ql0), mask)),
        vreinterpretq_s8_u8(vandq_u8(vsriq_n_u8::<4>(vshrq_n_u8::<2>(qhv), ql1), mask)),
    ]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn q6_k_bsum_dot_vec(
    sc_ptr: *const u8,
    bsums_ptr: *const i32,
) -> core::arch::aarch64::int32x4_t {
    use core::arch::aarch64::*;
    let sc16 = vld1q_s8(sc_ptr.cast());
    let sc_lo = vmovl_s8(vget_low_s8(sc16));
    let sc_hi = vmovl_high_s8(sc16);
    let b0 = vmulq_s32(vmovl_s16(vget_low_s16(sc_lo)), vld1q_s32(bsums_ptr));
    let b1 = vmlaq_s32(b0, vmovl_high_s16(sc_lo), vld1q_s32(bsums_ptr.add(4)));
    let b2 = vmlaq_s32(
        b1,
        vmovl_s16(vget_low_s16(sc_hi)),
        vld1q_s32(bsums_ptr.add(8)),
    );
    let b3 = vmlaq_s32(b2, vmovl_high_s16(sc_hi), vld1q_s32(bsums_ptr.add(12)));
    vshlq_n_s32::<5>(b3)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn q6_k_bsum_dot(sc_ptr: *const u8, bsums_ptr: *const i32) -> i32 {
    use core::arch::aarch64::*;
    vaddvq_s32(q6_k_bsum_dot_vec(sc_ptr, bsums_ptr))
}

/// Quantized `Q8_0 × Q8_0` dot product (`vdotq_s32` -> NEON -> AVX2 -> scalar fallback).
pub fn vec_dot_q8_0_q8_0(w_raw: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q8_0_q8_0_dotprod(w_raw, act, cols) };
        }
        unsafe { vec_dot_q8_0_q8_0_neon(w_raw, act, cols) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { crate::kernels_x86::vec_dot_q8_0_q8_0_avx2(w_raw, act, cols) };
        }
        vec_dot_q8_0_q8_0_scalar(w_raw, act, cols)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    vec_dot_q8_0_q8_0_scalar(w_raw, act, cols)
}

/// Paired 2-row `Q8_0 × Q8_0` dot product sharing activation loads across adjacent output rows.
pub fn vec_dot2_q8_0_q8_0(
    w0: &[u8],
    w1: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 2] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot2_q8_0_q8_0_dotprod(w0, w1, act, cols) };
        }
    }
    [
        vec_dot_q8_0_q8_0(w0, act, cols),
        vec_dot_q8_0_q8_0(w1, act, cols),
    ]
}

/// 2-token batched `Q8_0 × Q8_0` dot product amortizing weight loads across speculative tokens.
pub fn vec_dot_q8_0_q8_0_m2(
    w_raw: &[u8],
    a0: &[Q8_0ActivationBlock],
    a1: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 2] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q8_0_q8_0_mn_dotprod(w_raw, [a0, a1], cols) };
        }
    }
    [
        vec_dot_q8_0_q8_0(w_raw, a0, cols),
        vec_dot_q8_0_q8_0(w_raw, a1, cols),
    ]
}

/// 4-token batched `Q8_0 × Q8_0` dot product amortizing weight loads across prefill tokens.
pub fn vec_dot_q8_0_q8_0_m4(
    w_raw: &[u8],
    a0: &[Q8_0ActivationBlock],
    a1: &[Q8_0ActivationBlock],
    a2: &[Q8_0ActivationBlock],
    a3: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q8_0_q8_0_mn_dotprod(w_raw, [a0, a1, a2, a3], cols) };
        }
    }
    [
        vec_dot_q8_0_q8_0(w_raw, a0, cols),
        vec_dot_q8_0_q8_0(w_raw, a1, cols),
        vec_dot_q8_0_q8_0(w_raw, a2, cols),
        vec_dot_q8_0_q8_0(w_raw, a3, cols),
    ]
}

/// Paired 4-row `Q8_0 × Q8_0` dot product sharing activation loads across 4 output rows.
pub fn vec_dot4_q8_0_q8_0(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot4_q8_0_q8_0_dotprod(w0, w1, w2, w3, act, cols) };
        }
    }
    let a = vec_dot2_q8_0_q8_0(w0, w1, act, cols);
    let b = vec_dot2_q8_0_q8_0(w2, w3, act, cols);
    [a[0], a[1], b[0], b[1]]
}

/// 8-token batched `Q8_0 × Q8_0` dot product amortizing weight loads across prefill tokens.
pub fn vec_dot_q8_0_q8_0_m8(
    w_raw: &[u8],
    acts: [&[Q8_0ActivationBlock]; 8],
    cols: usize,
) -> [f32; 8] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q8_0_q8_0_m8_dotprod(w_raw, acts, cols) };
        }
    }
    let lo = vec_dot_q8_0_q8_0_m4(w_raw, acts[0], acts[1], acts[2], acts[3], cols);
    let hi = vec_dot_q8_0_q8_0_m4(w_raw, acts[4], acts[5], acts[6], acts[7], cols);
    [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot4_q8_0_q8_0_dotprod(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let mut sum_v = vdupq_n_f32(0.0);
    let wp0 = w0.as_ptr();
    let wp1 = w1.as_ptr();
    let wp2 = w2.as_ptr();
    let wp3 = w3.as_ptr();
    let z = vdupq_n_s32(0);
    for (b, a) in act.iter().enumerate().take(nb) {
        let off = b * 34;
        let p0 = wp0.add(off);
        let p1 = wp1.add(off);
        let p2 = wp2.add(off);
        let p3 = wp3.add(off);
        if b + 4 < nb {
            prefetch_l1(p0.add(136));
            prefetch_l1(p1.add(136));
            prefetch_l1(p2.add(136));
            prefetch_l1(p3.add(136));
        }
        let ap = a.qs.as_ptr();
        let va0 = vld1q_s8(ap);
        let va1 = vld1q_s8(ap.add(16));
        let acc0 = vdotq_s32(
            vdotq_s32(z, vld1q_s8(p0.add(2).cast()), va0),
            vld1q_s8(p0.add(18).cast()),
            va1,
        );
        let acc1 = vdotq_s32(
            vdotq_s32(z, vld1q_s8(p1.add(2).cast()), va0),
            vld1q_s8(p1.add(18).cast()),
            va1,
        );
        let acc2 = vdotq_s32(
            vdotq_s32(z, vld1q_s8(p2.add(2).cast()), va0),
            vld1q_s8(p2.add(18).cast()),
            va1,
        );
        let acc3 = vdotq_s32(
            vdotq_s32(z, vld1q_s8(p3.add(2).cast()), va0),
            vld1q_s8(p3.add(18).cast()),
            va1,
        );
        let dots4 = vpaddq_s32(vpaddq_s32(acc0, acc1), vpaddq_s32(acc2, acc3));
        let d_vec = f16_four_to_f32_hw(p0, p1, p2, p3);
        let scale = vmulq_f32(d_vec, vdupq_n_f32(a.d));
        let term = vmulq_f32(scale, vcvtq_f32_s32(dots4));
        sum_v = vaddq_f32(sum_v, term);
    }
    let mut out = [0.0f32; 4];
    vst1q_f32(out.as_mut_ptr(), sum_v);
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q8_0_q8_0_m8_dotprod(
    w_raw: &[u8],
    acts: [&[Q8_0ActivationBlock]; 8],
    cols: usize,
) -> [f32; 8] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let mut s = [0.0f32; 8];
    for (b, block) in w_raw.as_chunks::<34>().0.iter().take(nb).enumerate() {
        let blk_ptr = block.as_ptr();
        if b + 2 < nb {
            prefetch_l1(blk_ptr.add(68));
        }
        let d_w = f16_one_to_f32_hw(blk_ptr);
        let qp = blk_ptr.add(2).cast::<i8>();
        let vw0 = vld1q_s8(qp);
        let vw1 = vld1q_s8(qp.add(16));
        for t in 0..8 {
            let a = &acts[t][b];
            let ap = a.qs.as_ptr();
            let acc = vdotq_s32(
                vdotq_s32(vdupq_n_s32(0), vw0, vld1q_s8(ap)),
                vw1,
                vld1q_s8(ap.add(16)),
            );
            s[t] += d_w * a.d * (vaddvq_s32(acc) as f32);
        }
    }
    s
}

/// 4×4 register-tiled ARM64 DotProd `Q8_0 × Q8_0` prefill over block-major activations `(b, t)`.
///
/// # Safety
/// Caller ensures `dotprod`, `weights.len() % (cols.div_ceil(32) * 34) == 0`,
/// `input_bm.len() >= cols.div_ceil(32) * tokens`, and `out` has `tokens * pitch` elements.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn prefill_q8_0_dotprod(
    weights: &[u8],
    input_bm: &[Q8_0ActivationBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
) {
    use core::arch::aarch64::*;
    const BK: usize = 32;
    let nb = cols.div_ceil(32);
    let row_bytes = nb * 34;
    if row_bytes == 0 || tokens == 0 {
        return;
    }
    let n_rows = weights.len() / row_bytes;
    let z = vdupq_n_s32(0);

    let mut r = 0usize;
    while r + 4 <= n_rows {
        let wp0 = weights.as_ptr().add(r * row_bytes);
        let wp1 = wp0.add(row_bytes);
        let wp2 = wp1.add(row_bytes);
        let wp3 = wp2.add(row_bytes);
        let mut b0 = 0usize;
        while b0 < nb {
            let b_end = (b0 + BK).min(nb);
            let add_existing = b0 > 0;
            let mut t = 0usize;
            while t + 4 <= tokens {
                let mut acc0 = vdupq_n_f32(0.0);
                let mut acc1 = vdupq_n_f32(0.0);
                let mut acc2 = vdupq_n_f32(0.0);
                let mut acc3 = vdupq_n_f32(0.0);
                for b in b0..b_end {
                    let boff = b * 34;
                    if b + 2 < b_end {
                        let po = (b + 2) * 34;
                        prefetch_l1(wp0.add(po));
                        prefetch_l1(wp1.add(po));
                        prefetch_l1(wp2.add(po));
                        prefetch_l1(wp3.add(po));
                        prefetch_l1(input_bm.as_ptr().add((b + 2) * tokens + t).cast());
                    }
                    let ap = input_bm.as_ptr().add(b * tokens + t);
                    let a0 = &*ap;
                    let a1 = &*ap.add(1);
                    let a2 = &*ap.add(2);
                    let a3 = &*ap.add(3);
                    let a0_lo = vld1q_s8(a0.qs.as_ptr());
                    let a0_hi = vld1q_s8(a0.qs.as_ptr().add(16));
                    let a1_lo = vld1q_s8(a1.qs.as_ptr());
                    let a1_hi = vld1q_s8(a1.qs.as_ptr().add(16));
                    let a2_lo = vld1q_s8(a2.qs.as_ptr());
                    let a2_hi = vld1q_s8(a2.qs.as_ptr().add(16));
                    let a3_lo = vld1q_s8(a3.qs.as_ptr());
                    let a3_hi = vld1q_s8(a3.qs.as_ptr().add(16));
                    let da_arr = [a0.d, a1.d, a2.d, a3.d];
                    let da_v = vld1q_f32(da_arr.as_ptr());

                    let dw_bits = [
                        core::ptr::read_unaligned(wp0.add(boff) as *const u16),
                        core::ptr::read_unaligned(wp1.add(boff) as *const u16),
                        core::ptr::read_unaligned(wp2.add(boff) as *const u16),
                        core::ptr::read_unaligned(wp3.add(boff) as *const u16),
                    ];
                    let dw_v = vcvt_f32_f16(core::mem::transmute::<uint16x4_t, float16x4_t>(
                        vld1_u16(dw_bits.as_ptr()),
                    ));

                    macro_rules! row4_dot {
                        ($wp:expr, $lane:literal, $acc:expr) => {{
                            let qp = $wp.add(boff + 2).cast::<i8>();
                            let w_lo = vld1q_s8(qp);
                            let w_hi = vld1q_s8(qp.add(16));
                            let d0 = vdotq_s32(vdotq_s32(z, w_lo, a0_lo), w_hi, a0_hi);
                            let d1 = vdotq_s32(vdotq_s32(z, w_lo, a1_lo), w_hi, a1_hi);
                            let d2 = vdotq_s32(vdotq_s32(z, w_lo, a2_lo), w_hi, a2_hi);
                            let d3 = vdotq_s32(vdotq_s32(z, w_lo, a3_lo), w_hi, a3_hi);
                            let sum4 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                            $acc = vaddq_f32(
                                $acc,
                                vmulq_f32(
                                    vmulq_laneq_f32::<$lane>(da_v, dw_v),
                                    vcvtq_f32_s32(sum4),
                                ),
                            );
                        }};
                    }
                    row4_dot!(wp0, 0, acc0);
                    row4_dot!(wp1, 1, acc1);
                    row4_dot!(wp2, 2, acc2);
                    row4_dot!(wp3, 3, acc3);
                }

                // Transpose 4x4 float32x4_t (weight rows -> token columns) for aligned 16B stores.
                let t01_lo = vtrn1q_f32(acc0, acc1);
                let t01_hi = vtrn2q_f32(acc0, acc1);
                let t23_lo = vtrn1q_f32(acc2, acc3);
                let t23_hi = vtrn2q_f32(acc2, acc3);
                let out_t0 = vreinterpretq_f32_f64(vzip1q_f64(
                    vreinterpretq_f64_f32(t01_lo),
                    vreinterpretq_f64_f32(t23_lo),
                ));
                let out_t1 = vreinterpretq_f32_f64(vzip1q_f64(
                    vreinterpretq_f64_f32(t01_hi),
                    vreinterpretq_f64_f32(t23_hi),
                ));
                let out_t2 = vreinterpretq_f32_f64(vzip2q_f64(
                    vreinterpretq_f64_f32(t01_lo),
                    vreinterpretq_f64_f32(t23_lo),
                ));
                let out_t3 = vreinterpretq_f32_f64(vzip2q_f64(
                    vreinterpretq_f64_f32(t01_hi),
                    vreinterpretq_f64_f32(t23_hi),
                ));
                let p0 = out.add(t * pitch + r);
                let p1 = out.add((t + 1) * pitch + r);
                let p2 = out.add((t + 2) * pitch + r);
                let p3 = out.add((t + 3) * pitch + r);
                if add_existing {
                    vst1q_f32(p0, vaddq_f32(vld1q_f32(p0), out_t0));
                    vst1q_f32(p1, vaddq_f32(vld1q_f32(p1), out_t1));
                    vst1q_f32(p2, vaddq_f32(vld1q_f32(p2), out_t2));
                    vst1q_f32(p3, vaddq_f32(vld1q_f32(p3), out_t3));
                } else {
                    vst1q_f32(p0, out_t0);
                    vst1q_f32(p1, out_t1);
                    vst1q_f32(p2, out_t2);
                    vst1q_f32(p3, out_t3);
                }
                t += 4;
            }
            while t < tokens {
                let mut acc_r = vdupq_n_f32(0.0);
                for b in b0..b_end {
                    let boff = b * 34;
                    let a = &*input_bm.as_ptr().add(b * tokens + t);
                    let a_lo = vld1q_s8(a.qs.as_ptr());
                    let a_hi = vld1q_s8(a.qs.as_ptr().add(16));
                    let dot1 = |wp: *const u8| {
                        let qp = wp.add(boff + 2).cast::<i8>();
                        vdotq_s32(vdotq_s32(z, vld1q_s8(qp), a_lo), vld1q_s8(qp.add(16)), a_hi)
                    };
                    let sum4 = vpaddq_s32(
                        vpaddq_s32(dot1(wp0), dot1(wp1)),
                        vpaddq_s32(dot1(wp2), dot1(wp3)),
                    );
                    let dw_bits = [
                        core::ptr::read_unaligned(wp0.add(boff) as *const u16),
                        core::ptr::read_unaligned(wp1.add(boff) as *const u16),
                        core::ptr::read_unaligned(wp2.add(boff) as *const u16),
                        core::ptr::read_unaligned(wp3.add(boff) as *const u16),
                    ];
                    let dw_v = vcvt_f32_f16(core::mem::transmute::<uint16x4_t, float16x4_t>(
                        vld1_u16(dw_bits.as_ptr()),
                    ));
                    acc_r = vaddq_f32(
                        acc_r,
                        vmulq_f32(vmulq_n_f32(dw_v, a.d), vcvtq_f32_s32(sum4)),
                    );
                }
                let dst = out.add(t * pitch + r);
                let out_v = if add_existing {
                    vaddq_f32(vld1q_f32(dst), acc_r)
                } else {
                    acc_r
                };
                vst1q_f32(dst, out_v);
                t += 1;
            }
            b0 += BK;
        }
        r += 4;
    }

    while r < n_rows {
        let wp = weights.as_ptr().add(r * row_bytes);
        let mut t = 0usize;
        while t + 4 <= tokens {
            let mut acc = vdupq_n_f32(0.0);
            for b in 0..nb {
                let bw = wp.add(b * 34);
                let dw = f16_one_to_f32_hw(bw);
                let qp = bw.add(2).cast::<i8>();
                let w_lo = vld1q_s8(qp);
                let w_hi = vld1q_s8(qp.add(16));
                let ap = input_bm.as_ptr().add(b * tokens + t);
                let a0 = &*ap;
                let a1 = &*ap.add(1);
                let a2 = &*ap.add(2);
                let a3 = &*ap.add(3);
                let d0 = vdotq_s32(
                    vdotq_s32(z, w_lo, vld1q_s8(a0.qs.as_ptr())),
                    w_hi,
                    vld1q_s8(a0.qs.as_ptr().add(16)),
                );
                let d1 = vdotq_s32(
                    vdotq_s32(z, w_lo, vld1q_s8(a1.qs.as_ptr())),
                    w_hi,
                    vld1q_s8(a1.qs.as_ptr().add(16)),
                );
                let d2 = vdotq_s32(
                    vdotq_s32(z, w_lo, vld1q_s8(a2.qs.as_ptr())),
                    w_hi,
                    vld1q_s8(a2.qs.as_ptr().add(16)),
                );
                let d3 = vdotq_s32(
                    vdotq_s32(z, w_lo, vld1q_s8(a3.qs.as_ptr())),
                    w_hi,
                    vld1q_s8(a3.qs.as_ptr().add(16)),
                );
                let sum4 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                let da_arr = [a0.d, a1.d, a2.d, a3.d];
                acc = vaddq_f32(
                    acc,
                    vmulq_f32(
                        vmulq_n_f32(vld1q_f32(da_arr.as_ptr()), dw),
                        vcvtq_f32_s32(sum4),
                    ),
                );
            }
            let mut vals = [0.0f32; 4];
            vst1q_f32(vals.as_mut_ptr(), acc);
            for (k, &v) in vals.iter().enumerate() {
                *out.add((t + k) * pitch + r) = v;
            }
            t += 4;
        }
        while t < tokens {
            let mut sum = 0.0f32;
            for b in 0..nb {
                let bw = wp.add(b * 34);
                let dw = f16_one_to_f32_hw(bw);
                let qp = bw.add(2).cast::<i8>();
                let a = &*input_bm.as_ptr().add(b * tokens + t);
                let dot = vdotq_s32(
                    vdotq_s32(z, vld1q_s8(qp), vld1q_s8(a.qs.as_ptr())),
                    vld1q_s8(qp.add(16)),
                    vld1q_s8(a.qs.as_ptr().add(16)),
                );
                sum += dw * a.d * (vaddvq_s32(dot) as f32);
            }
            *out.add(t * pitch + r) = sum;
            t += 1;
        }
        r += 1;
    }
}

pub fn vec_dot_q8_0_q8_0_scalar(w_raw: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    let nb = cols.div_ceil(32);
    let mut sumf = 0.0f32;
    for b in 0..nb {
        let blk = &w_raw[b * 34..(b + 1) * 34];
        let d_w = f16_to_f32(read_u16(&blk[0..2]));
        let a = &act[b];
        let mut sumi = 0i32;
        for j in 0..32 {
            sumi += (blk[2 + j] as i8 as i32) * (a.qs[j] as i32);
        }
        sumf += d_w * a.d * (sumi as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q8_0_q8_0_dotprod(w_raw: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let mut sumf = 0.0f32;
    let wp = w_raw.as_ptr();
    for (b, a) in act.iter().enumerate().take(nb) {
        let blk_ptr = wp.add(b * 34);
        if b + 2 < nb {
            prefetch_l1(blk_ptr.add(68));
        }
        let d_w = f16_one_to_f32_hw(blk_ptr);
        let qp = blk_ptr.add(2).cast::<i8>();
        let ap = a.qs.as_ptr();
        let vw0 = vld1q_s8(qp);
        let vw1 = vld1q_s8(qp.add(16));
        let va0 = vld1q_s8(ap);
        let va1 = vld1q_s8(ap.add(16));
        let acc = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vw0, va0), vw1, va1);
        sumf += d_w * a.d * (vaddvq_s32(acc) as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot2_q8_0_q8_0_dotprod(
    w0: &[u8],
    w1: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 2] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let wp0 = w0.as_ptr();
    let wp1 = w1.as_ptr();
    for (b, a) in act.iter().enumerate().take(nb) {
        let off = b * 34;
        let b0 = wp0.add(off);
        let b1 = wp1.add(off);
        if b + 2 < nb {
            prefetch_l1(b0.add(68));
            prefetch_l1(b1.add(68));
        }
        let d0 = f16_one_to_f32_hw(b0);
        let d1 = f16_one_to_f32_hw(b1);
        let ap = a.qs.as_ptr();
        let va0 = vld1q_s8(ap);
        let va1 = vld1q_s8(ap.add(16));
        let acc0 = vdotq_s32(
            vdotq_s32(vdupq_n_s32(0), vld1q_s8(b0.add(2).cast()), va0),
            vld1q_s8(b0.add(18).cast()),
            va1,
        );
        let acc1 = vdotq_s32(
            vdotq_s32(vdupq_n_s32(0), vld1q_s8(b1.add(2).cast()), va0),
            vld1q_s8(b1.add(18).cast()),
            va1,
        );
        sum0 += d0 * a.d * (vaddvq_s32(acc0) as f32);
        sum1 += d1 * a.d * (vaddvq_s32(acc1) as f32);
    }
    [sum0, sum1]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::needless_range_loop)]
unsafe fn vec_dot_q8_0_q8_0_mn_dotprod<const M: usize>(
    w_raw: &[u8],
    acts: [&[Q8_0ActivationBlock]; M],
    cols: usize,
) -> [f32; M] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let mut s = [0.0f32; M];
    let wp = w_raw.as_ptr();
    for b in 0..nb {
        let blk_ptr = wp.add(b * 34);
        if b + 2 < nb {
            prefetch_l1(blk_ptr.add(68));
        }
        let d_w = f16_one_to_f32_hw(blk_ptr);
        let qp = blk_ptr.add(2).cast::<i8>();
        let vw0 = vld1q_s8(qp);
        let vw1 = vld1q_s8(qp.add(16));
        for t in 0..M {
            let a = &acts[t][b];
            let ap = a.qs.as_ptr();
            let acc = vdotq_s32(
                vdotq_s32(vdupq_n_s32(0), vw0, vld1q_s8(ap)),
                vw1,
                vld1q_s8(ap.add(16)),
            );
            s[t] += d_w * a.d * (vaddvq_s32(acc) as f32);
        }
    }
    s
}

#[cfg(target_arch = "aarch64")]
#[cfg_attr(not(test), allow(dead_code))]
unsafe fn vec_dot_q8_0_q8_0_neon(w_raw: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let mut sumf = 0.0f32;
    let wp = w_raw.as_ptr();
    for (b, a) in act.iter().enumerate().take(nb) {
        let blk_ptr = wp.add(b * 34);
        let d_w = f16_to_f32(read_u16(std::slice::from_raw_parts(blk_ptr, 2)));
        let qp = blk_ptr.add(2).cast::<i8>();
        let ap = a.qs.as_ptr();
        let vw0 = vld1q_s8(qp);
        let vw1 = vld1q_s8(qp.add(16));
        let va0 = vld1q_s8(ap);
        let va1 = vld1q_s8(ap.add(16));
        let mut acc = vdupq_n_s32(0);
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(vw0), vget_low_s8(va0)));
        acc = vpadalq_s16(acc, vmull_high_s8(vw0, va0));
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(vw1), vget_low_s8(va1)));
        acc = vpadalq_s16(acc, vmull_high_s8(vw1, va1));
        sumf += d_w * a.d * (vaddvq_s32(acc) as f32);
    }
    sumf
}

/// Quantized `Q4_0 × Q8_0` dot product (`vdotq_s32` -> NEON -> AVX2 -> scalar fallback).
pub fn vec_dot_q4_0_q8_0(w_raw: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q4_0_q8_0_dotprod(w_raw, act, cols) };
        }
        unsafe { vec_dot_q4_0_q8_0_neon(w_raw, act, cols) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { crate::kernels_x86::vec_dot_q4_0_q8_0_avx2(w_raw, act, cols) };
        }
        vec_dot_q4_0_q8_0_scalar(w_raw, act, cols)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    vec_dot_q4_0_q8_0_scalar(w_raw, act, cols)
}

/// Paired 2-row `Q4_0 × Q8_0` dot product sharing activation loads across adjacent output rows.
pub fn vec_dot2_q4_0_q8_0(
    w0: &[u8],
    w1: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 2] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot2_q4_0_q8_0_dotprod(w0, w1, act, cols) };
        }
    }
    [
        vec_dot_q4_0_q8_0(w0, act, cols),
        vec_dot_q4_0_q8_0(w1, act, cols),
    ]
}

/// 2-token batched `Q4_0 × Q8_0` dot product amortizing nibble unpacking across speculative tokens.
pub fn vec_dot_q4_0_q8_0_m2(
    w_raw: &[u8],
    a0: &[Q8_0ActivationBlock],
    a1: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 2] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q4_0_q8_0_mn_dotprod(w_raw, [a0, a1], cols) };
        }
    }
    [
        vec_dot_q4_0_q8_0(w_raw, a0, cols),
        vec_dot_q4_0_q8_0(w_raw, a1, cols),
    ]
}

/// 4-token batched `Q4_0 × Q8_0` dot product amortizing nibble unpacking across prefill tokens.
pub fn vec_dot_q4_0_q8_0_m4(
    w_raw: &[u8],
    a0: &[Q8_0ActivationBlock],
    a1: &[Q8_0ActivationBlock],
    a2: &[Q8_0ActivationBlock],
    a3: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q4_0_q8_0_mn_dotprod(w_raw, [a0, a1, a2, a3], cols) };
        }
    }
    [
        vec_dot_q4_0_q8_0(w_raw, a0, cols),
        vec_dot_q4_0_q8_0(w_raw, a1, cols),
        vec_dot_q4_0_q8_0(w_raw, a2, cols),
        vec_dot_q4_0_q8_0(w_raw, a3, cols),
    ]
}

/// Paired 4-row `Q4_0 × Q8_0` dot product sharing activation loads across 4 output rows.
pub fn vec_dot4_q4_0_q8_0(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot4_q4_0_q8_0_dotprod(w0, w1, w2, w3, act, cols) };
        }
    }
    let a = vec_dot2_q4_0_q8_0(w0, w1, act, cols);
    let b = vec_dot2_q4_0_q8_0(w2, w3, act, cols);
    [a[0], a[1], b[0], b[1]]
}

/// 8-token batched `Q4_0 × Q8_0` dot product amortizing nibble unpacking across prefill tokens.
pub fn vec_dot_q4_0_q8_0_m8(
    w_raw: &[u8],
    acts: [&[Q8_0ActivationBlock]; 8],
    cols: usize,
) -> [f32; 8] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q4_0_q8_0_m8_dotprod(w_raw, acts, cols) };
        }
    }
    let lo = vec_dot_q4_0_q8_0_m4(w_raw, acts[0], acts[1], acts[2], acts[3], cols);
    let hi = vec_dot_q4_0_q8_0_m4(w_raw, acts[4], acts[5], acts[6], acts[7], cols);
    [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot4_q4_0_q8_0_dotprod(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let mut sum_v = vdupq_n_f32(0.0);
    let wp0 = w0.as_ptr();
    let wp1 = w1.as_ptr();
    let wp2 = w2.as_ptr();
    let wp3 = w3.as_ptr();
    let mask0f = vdupq_n_u8(0x0F);
    let z = vdupq_n_s32(0);
    for (b, a) in act.iter().enumerate().take(nb) {
        let off = b * 18;
        let p0 = wp0.add(off);
        let p1 = wp1.add(off);
        let p2 = wp2.add(off);
        let p3 = wp3.add(off);
        if b + 8 < nb {
            prefetch_l1(p0.add(144));
            prefetch_l1(p1.add(144));
            prefetch_l1(p2.add(144));
            prefetch_l1(p3.add(144));
        }
        let ap = a.qs.as_ptr();
        let va0 = vld1q_s8(ap);
        let va1 = vld1q_s8(ap.add(16));
        let bias_v = vdupq_n_s32(a.bsum << 3);

        let r0 = vld1q_u8(p0.add(2));
        let r1 = vld1q_u8(p1.add(2));
        let r2 = vld1q_u8(p2.add(2));
        let r3 = vld1q_u8(p3.add(2));

        let acc0 = vdotq_s32(
            vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(r0, mask0f)), va0),
            vreinterpretq_s8_u8(vshrq_n_u8::<4>(r0)),
            va1,
        );
        let acc1 = vdotq_s32(
            vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(r1, mask0f)), va0),
            vreinterpretq_s8_u8(vshrq_n_u8::<4>(r1)),
            va1,
        );
        let acc2 = vdotq_s32(
            vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(r2, mask0f)), va0),
            vreinterpretq_s8_u8(vshrq_n_u8::<4>(r2)),
            va1,
        );
        let acc3 = vdotq_s32(
            vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(r3, mask0f)), va0),
            vreinterpretq_s8_u8(vshrq_n_u8::<4>(r3)),
            va1,
        );

        let dots4 = vsubq_s32(
            vpaddq_s32(vpaddq_s32(acc0, acc1), vpaddq_s32(acc2, acc3)),
            bias_v,
        );
        let d_vec = f16_four_to_f32_hw(p0, p1, p2, p3);
        let scale = vmulq_f32(d_vec, vdupq_n_f32(a.d));
        let term = vmulq_f32(scale, vcvtq_f32_s32(dots4));
        sum_v = vaddq_f32(sum_v, term);
    }
    let mut out = [0.0f32; 4];
    vst1q_f32(out.as_mut_ptr(), sum_v);
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q4_0_q8_0_m8_dotprod(
    w_raw: &[u8],
    acts: [&[Q8_0ActivationBlock]; 8],
    cols: usize,
) -> [f32; 8] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let mut s = [0.0f32; 8];
    let mask0f = vdupq_n_u8(0x0F);
    let bias8 = vdupq_n_s8(8);
    for (b, block) in w_raw.as_chunks::<18>().0.iter().take(nb).enumerate() {
        let blk_ptr = block.as_ptr();
        if b + 2 < nb {
            prefetch_l1(blk_ptr.add(36));
        }
        let d_w = f16_one_to_f32_hw(blk_ptr);
        let raw = vld1q_u8(blk_ptr.add(2));
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), bias8);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), bias8);
        for t in 0..8 {
            let a = &acts[t][b];
            let ap = a.qs.as_ptr();
            let acc = vdotq_s32(
                vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(ap)),
                hi,
                vld1q_s8(ap.add(16)),
            );
            s[t] += d_w * a.d * (vaddvq_s32(acc) as f32);
        }
    }
    s
}

pub fn vec_dot_q4_0_q8_0_scalar(w_raw: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    let nb = cols.div_ceil(32);
    let mut sumf = 0.0f32;
    for b in 0..nb {
        let blk = &w_raw[b * 18..(b + 1) * 18];
        let d_w = f16_to_f32(read_u16(&blk[0..2]));
        let a = &act[b];
        let mut sumi = 0i32;
        for j in 0..16 {
            let byte = blk[2 + j];
            let q0 = (byte & 0x0F) as i32 - 8;
            let q1 = (byte >> 4) as i32 - 8;
            sumi += q0 * (a.qs[j] as i32) + q1 * (a.qs[j + 16] as i32);
        }
        sumf += d_w * a.d * (sumi as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q4_0_q8_0_dotprod(w_raw: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let mut sumf = 0.0f32;
    let wp = w_raw.as_ptr();
    let mask0f = vdupq_n_u8(0x0F);
    let z = vdupq_n_s32(0);
    for (b, a) in act.iter().enumerate().take(nb) {
        let blk_ptr = wp.add(b * 18);
        if b + 8 < nb {
            prefetch_l1(blk_ptr.add(144));
        }
        let d_w = f16_one_to_f32_hw(blk_ptr);
        let raw = vld1q_u8(blk_ptr.add(2));
        let ap = a.qs.as_ptr();
        let va0 = vld1q_s8(ap);
        let va1 = vld1q_s8(ap.add(16));
        let acc = vdotq_s32(
            vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), va0),
            vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)),
            va1,
        );
        sumf += d_w * a.d * ((vaddvq_s32(acc) - (a.bsum << 3)) as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot2_q4_0_q8_0_dotprod(
    w0: &[u8],
    w1: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 2] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let mut sum_v = vdupq_n_f32(0.0);
    let wp0 = w0.as_ptr();
    let wp1 = w1.as_ptr();
    let mask0f = vdupq_n_u8(0x0F);
    let z = vdupq_n_s32(0);
    for (b, a) in act.iter().enumerate().take(nb) {
        let off = b * 18;
        let b0 = wp0.add(off);
        let b1 = wp1.add(off);
        if b + 8 < nb {
            prefetch_l1(b0.add(144));
            prefetch_l1(b1.add(144));
        }
        let ap = a.qs.as_ptr();
        let va0 = vld1q_s8(ap);
        let va1 = vld1q_s8(ap.add(16));
        let bias_v = vdupq_n_s32(a.bsum << 3);
        let r0 = vld1q_u8(b0.add(2));
        let r1 = vld1q_u8(b1.add(2));
        let acc0 = vdotq_s32(
            vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(r0, mask0f)), va0),
            vreinterpretq_s8_u8(vshrq_n_u8::<4>(r0)),
            va1,
        );
        let acc1 = vdotq_s32(
            vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(r1, mask0f)), va0),
            vreinterpretq_s8_u8(vshrq_n_u8::<4>(r1)),
            va1,
        );
        let pair = vpaddq_s32(vpaddq_s32(acc0, acc1), z);
        let dots2 = vsubq_s32(pair, bias_v);
        let d_vec = f16_two_to_f32_hw(b0, b1);
        let scale = vmulq_f32(d_vec, vdupq_n_f32(a.d));
        let term = vmulq_f32(scale, vcvtq_f32_s32(dots2));
        sum_v = vaddq_f32(sum_v, term);
    }
    [vgetq_lane_f32::<0>(sum_v), vgetq_lane_f32::<1>(sum_v)]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::needless_range_loop)]
unsafe fn vec_dot_q4_0_q8_0_mn_dotprod<const M: usize>(
    w_raw: &[u8],
    acts: [&[Q8_0ActivationBlock]; M],
    cols: usize,
) -> [f32; M] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let mut s = [0.0f32; M];
    let wp = w_raw.as_ptr();
    let mask0f = vdupq_n_u8(0x0F);
    let bias8 = vdupq_n_s8(8);
    for b in 0..nb {
        let blk_ptr = wp.add(b * 18);
        if b + 2 < nb {
            prefetch_l1(blk_ptr.add(36));
        }
        let d_w = f16_one_to_f32_hw(blk_ptr);
        let raw = vld1q_u8(blk_ptr.add(2));
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), bias8);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), bias8);
        for t in 0..M {
            let a = &acts[t][b];
            let ap = a.qs.as_ptr();
            let acc = vdotq_s32(
                vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(ap)),
                hi,
                vld1q_s8(ap.add(16)),
            );
            s[t] += d_w * a.d * (vaddvq_s32(acc) as f32);
        }
    }
    s
}

#[cfg(target_arch = "aarch64")]
#[cfg_attr(not(test), allow(dead_code))]
unsafe fn vec_dot_q4_0_q8_0_neon(w_raw: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let mut sumf = 0.0f32;
    let wp = w_raw.as_ptr();
    let mask0f = vdupq_n_u8(0x0F);
    let bias8 = vdupq_n_s8(8);
    for (b, a) in act.iter().enumerate().take(nb) {
        let blk_ptr = wp.add(b * 18);
        let d_w = f16_to_f32(read_u16(std::slice::from_raw_parts(blk_ptr, 2)));
        let raw = vld1q_u8(blk_ptr.add(2));
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), bias8);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias8);
        let ap = a.qs.as_ptr();
        let va0 = vld1q_s8(ap);
        let va1 = vld1q_s8(ap.add(16));
        let mut acc = vdupq_n_s32(0);
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(lo), vget_low_s8(va0)));
        acc = vpadalq_s16(acc, vmull_high_s8(lo, va0));
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(hi), vget_low_s8(va1)));
        acc = vpadalq_s16(acc, vmull_high_s8(hi, va1));
        sumf += d_w * a.d * (vaddvq_s32(acc) as f32);
    }
    sumf
}

/// Quantized `Q4_K × Q8_K` dot product (`vdotq_s32` -> NEON -> AVX2 -> scalar fallback).
pub fn vec_dot_q4_k_q8_k(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q4_k_q8_k_dotprod(w_raw, act, cols) };
        }
        unsafe { vec_dot_q4_k_q8_k_neon(w_raw, act, cols) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { crate::kernels_x86::vec_dot_q4_k_q8_k_avx2(w_raw, act, cols) };
        }
        vec_dot_q4_k_q8_k_scalar(w_raw, act, cols)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    vec_dot_q4_k_q8_k_scalar(w_raw, act, cols)
}

/// Paired 2-row `Q4_K × Q8_K` dot product sharing activation loads across adjacent rows.
pub fn vec_dot2_q4_k_q8_k(
    w0: &[u8],
    w1: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 2] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot2_q4_k_q8_k_dotprod(w0, w1, act, cols) };
        }
    }
    [
        vec_dot_q4_k_q8_k(w0, act, cols),
        vec_dot_q4_k_q8_k(w1, act, cols),
    ]
}

/// 2-token batched `Q4_K × Q8_K` dot product amortizing scale & nibble unpacking across tokens.
pub fn vec_dot_q4_k_q8_k_m2(
    w_raw: &[u8],
    a0: &[Q8_KActivationBlock],
    a1: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 2] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q4_k_q8_k_mn_dotprod(w_raw, [a0, a1], cols) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { crate::kernels_x86::dot_q4_batch(w_raw, [a0, a1], cols) };
    }
    [
        vec_dot_q4_k_q8_k(w_raw, a0, cols),
        vec_dot_q4_k_q8_k(w_raw, a1, cols),
    ]
}

/// 4-token batched `Q4_K × Q8_K` dot product amortizing scale & nibble unpacking across tokens.
pub fn vec_dot_q4_k_q8_k_m4(
    w_raw: &[u8],
    a0: &[Q8_KActivationBlock],
    a1: &[Q8_KActivationBlock],
    a2: &[Q8_KActivationBlock],
    a3: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q4_k_q8_k_mn_dotprod(w_raw, [a0, a1, a2, a3], cols) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { crate::kernels_x86::dot_q4_batch(w_raw, [a0, a1, a2, a3], cols) };
    }
    [
        vec_dot_q4_k_q8_k(w_raw, a0, cols),
        vec_dot_q4_k_q8_k(w_raw, a1, cols),
        vec_dot_q4_k_q8_k(w_raw, a2, cols),
        vec_dot_q4_k_q8_k(w_raw, a3, cols),
    ]
}

/// Paired 4-row `Q4_K × Q8_K` dot product sharing activation loads across 4 output rows.
pub fn vec_dot4_q4_k_q8_k(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot4_q4_k_q8_k_dotprod(w0, w1, w2, w3, act, cols) };
        }
    }
    let a = vec_dot2_q4_k_q8_k(w0, w1, act, cols);
    let b = vec_dot2_q4_k_q8_k(w2, w3, act, cols);
    [a[0], a[1], b[0], b[1]]
}

/// 8-token batched `Q4_K × Q8_K` dot product amortizing scale & nibble unpacking across 8 tokens.
pub fn vec_dot_q4_k_q8_k_m8(
    w_raw: &[u8],
    acts: [&[Q8_KActivationBlock]; 8],
    cols: usize,
) -> [f32; 8] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q4_k_q8_k_m8_dotprod(w_raw, acts, cols) };
        }
    }
    let lo = vec_dot_q4_k_q8_k_m4(w_raw, acts[0], acts[1], acts[2], acts[3], cols);
    let hi = vec_dot_q4_k_q8_k_m4(w_raw, acts[4], acts[5], acts[6], acts[7], cols);
    [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot4_q4_k_q8_k_dotprod(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mut sum_v = vdupq_n_f32(0.0);
    let wp0 = w0.as_ptr();
    let wp1 = w1.as_ptr();
    let wp2 = w2.as_ptr();
    let wp3 = w3.as_ptr();
    let mask0f = vdupq_n_u8(0x0F);
    let z = vdupq_n_s32(0);

    for (b, a) in act.iter().enumerate().take(nb) {
        let off = b * 144;
        let p0 = wp0.add(off);
        let p1 = wp1.add(off);
        let p2 = wp2.add(off);
        let p3 = wp3.add(off);
        if b + 2 < nb {
            prefetch_l1(p0.add(288));
            prefetch_l1(p1.add(288));
            prefetch_l1(p2.add(288));
            prefetch_l1(p3.add(288));
        }

        let sums = a.bsums.as_ptr();
        let sums_lo = vpaddq_s32(vld1q_s32(sums), vld1q_s32(sums.add(4)));
        let sums_hi = vpaddq_s32(vld1q_s32(sums.add(8)), vld1q_s32(sums.add(12)));
        let bsums16 = vcombine_s16(vqmovn_s32(sums_lo), vqmovn_s32(sums_hi));
        let bsums_lo16 = vget_low_s16(bsums16);

        let (sc0, mn0) = decode_q5_k_scales_mins(p0);
        let (sc1, mn1) = decode_q5_k_scales_mins(p1);
        let (sc2, mn2) = decode_q5_k_scales_mins(p2);
        let (sc3, mn3) = decode_q5_k_scales_mins(p3);

        let m0 = vmlal_high_s16(vmull_s16(vget_low_s16(mn0), bsums_lo16), mn0, bsums16);
        let m1 = vmlal_high_s16(vmull_s16(vget_low_s16(mn1), bsums_lo16), mn1, bsums16);
        let m2 = vmlal_high_s16(vmull_s16(vget_low_s16(mn2), bsums_lo16), mn2, bsums16);
        let m3 = vmlal_high_s16(vmull_s16(vget_low_s16(mn3), bsums_lo16), mn3, bsums16);
        let min_dots4 = vpaddq_s32(vpaddq_s32(m0, m1), vpaddq_s32(m2, m3));

        let ap = a.qs.as_ptr();
        macro_rules! q4k_dot_row {
            ($pk:expr, $ch:literal, $va0:expr, $va1:expr, $va2:expr, $va3:expr) => {{
                let qp = $pk.add(16 + $ch * 32);
                let q0 = vld1q_u8(qp);
                let q1 = vld1q_u8(qp.add(16));
                vpaddq_s32(
                    vdotq_s32(
                        vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(q0, mask0f)), $va0),
                        vreinterpretq_s8_u8(vandq_u8(q1, mask0f)),
                        $va1,
                    ),
                    vdotq_s32(
                        vdotq_s32(z, vreinterpretq_s8_u8(vshrq_n_u8::<4>(q0)), $va2),
                        vreinterpretq_s8_u8(vshrq_n_u8::<4>(q1)),
                        $va3,
                    ),
                )
            }};
        }

        // Chunk 0
        let (t0, t1, t2, t3) = {
            let va0 = vld1q_s8(ap);
            let va1 = vld1q_s8(ap.add(16));
            let va2 = vld1q_s8(ap.add(32));
            let va3 = vld1q_s8(ap.add(48));
            (
                q4k_dot_row!(p0, 0, va0, va1, va2, va3),
                q4k_dot_row!(p1, 0, va0, va1, va2, va3),
                q4k_dot_row!(p2, 0, va0, va1, va2, va3),
                q4k_dot_row!(p3, 0, va0, va1, va2, va3),
            )
        };
        // Chunk 1 -> scale low
        let (mut s0, mut s1, mut s2, mut s3) = {
            let ca = ap.add(64);
            let va0 = vld1q_s8(ca);
            let va1 = vld1q_s8(ca.add(16));
            let va2 = vld1q_s8(ca.add(32));
            let va3 = vld1q_s8(ca.add(48));
            (
                vmulq_s32(
                    vpaddq_s32(t0, q4k_dot_row!(p0, 1, va0, va1, va2, va3)),
                    vmovl_s16(vget_low_s16(sc0)),
                ),
                vmulq_s32(
                    vpaddq_s32(t1, q4k_dot_row!(p1, 1, va0, va1, va2, va3)),
                    vmovl_s16(vget_low_s16(sc1)),
                ),
                vmulq_s32(
                    vpaddq_s32(t2, q4k_dot_row!(p2, 1, va0, va1, va2, va3)),
                    vmovl_s16(vget_low_s16(sc2)),
                ),
                vmulq_s32(
                    vpaddq_s32(t3, q4k_dot_row!(p3, 1, va0, va1, va2, va3)),
                    vmovl_s16(vget_low_s16(sc3)),
                ),
            )
        };
        // Chunk 2
        let (u0, u1, u2, u3) = {
            let ca = ap.add(128);
            let va0 = vld1q_s8(ca);
            let va1 = vld1q_s8(ca.add(16));
            let va2 = vld1q_s8(ca.add(32));
            let va3 = vld1q_s8(ca.add(48));
            (
                q4k_dot_row!(p0, 2, va0, va1, va2, va3),
                q4k_dot_row!(p1, 2, va0, va1, va2, va3),
                q4k_dot_row!(p2, 2, va0, va1, va2, va3),
                q4k_dot_row!(p3, 2, va0, va1, va2, va3),
            )
        };
        // Chunk 3 -> scale high & accumulate
        {
            let ca = ap.add(192);
            let va0 = vld1q_s8(ca);
            let va1 = vld1q_s8(ca.add(16));
            let va2 = vld1q_s8(ca.add(32));
            let va3 = vld1q_s8(ca.add(48));
            s0 = vmlaq_s32(
                s0,
                vpaddq_s32(u0, q4k_dot_row!(p0, 3, va0, va1, va2, va3)),
                vmovl_high_s16(sc0),
            );
            s1 = vmlaq_s32(
                s1,
                vpaddq_s32(u1, q4k_dot_row!(p1, 3, va0, va1, va2, va3)),
                vmovl_high_s16(sc1),
            );
            s2 = vmlaq_s32(
                s2,
                vpaddq_s32(u2, q4k_dot_row!(p2, 3, va0, va1, va2, va3)),
                vmovl_high_s16(sc2),
            );
            s3 = vmlaq_s32(
                s3,
                vpaddq_s32(u3, q4k_dot_row!(p3, 3, va0, va1, va2, va3)),
                vmovl_high_s16(sc3),
            );
        }

        let dots4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
        let (d_vec, dmin_vec) = f16_four_pairs_to_f32_hw(p0, p1, p2, p3);
        let ad = vdupq_n_f32(a.d);
        let pos = vmulq_f32(vmulq_f32(d_vec, ad), vcvtq_f32_s32(dots4));
        let neg = vmulq_f32(vmulq_f32(dmin_vec, ad), vcvtq_f32_s32(min_dots4));
        sum_v = vaddq_f32(sum_v, vsubq_f32(pos, neg));
    }
    let mut out = [0.0f32; 4];
    vst1q_f32(out.as_mut_ptr(), sum_v);
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q4_k_q8_k_m8_dotprod(
    w_raw: &[u8],
    acts: [&[Q8_KActivationBlock]; 8],
    cols: usize,
) -> [f32; 8] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mut sumf = [0.0f32; 8];
    let wp = w_raw.as_ptr();
    let mask0f = vdupq_n_u8(0x0F);

    for b in 0..nb {
        let blk_ptr = wp.add(b * 144);
        if b + 1 < nb {
            prefetch_l1(blk_ptr.add(144));
        }
        let (d_w, dmin_w) = f16_pair_to_f32_hw(blk_ptr);
        let (scales, mins) = decode_q5_k_scales_mins(blk_ptr);
        let sc_lo = vmovl_s16(vget_low_s16(scales));
        let sc_hi = vmovl_high_s16(scales);
        let mn_lo = vmovl_s16(vget_low_s16(mins));
        let mn_hi = vmovl_high_s16(mins);
        let mut min_sums = [0i32; 8];
        for t in 0..8 {
            let sums = acts[t][b].bsums.as_ptr();
            let sums_lo = vpaddq_s32(vld1q_s32(sums), vld1q_s32(sums.add(4)));
            let sums_hi = vpaddq_s32(vld1q_s32(sums.add(8)), vld1q_s32(sums.add(12)));
            min_sums[t] = vaddvq_s32(vmlaq_s32(vmulq_s32(sums_lo, mn_lo), sums_hi, mn_hi));
        }

        let qp = blk_ptr.add(16);
        let mut c0 = [vdupq_n_s32(0); 8];
        let mut scaled = [vdupq_n_s32(0); 8];
        for chunk in 0..4 {
            let cq = qp.add(chunk * 32);
            let q0 = vld1q_u8(cq);
            let q1 = vld1q_u8(cq.add(16));
            let lo0 = vreinterpretq_s8_u8(vandq_u8(q0, mask0f));
            let lo1 = vreinterpretq_s8_u8(vandq_u8(q1, mask0f));
            let hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q0));
            let hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q1));
            for t in 0..8 {
                let ca = acts[t][b].qs.as_ptr().add(chunk * 64);
                let acc_lo = vdotq_s32(
                    vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(ca)),
                    lo1,
                    vld1q_s8(ca.add(16)),
                );
                let acc_hi = vdotq_s32(
                    vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(ca.add(32))),
                    hi1,
                    vld1q_s8(ca.add(48)),
                );
                let cur = vpaddq_s32(acc_lo, acc_hi);
                if chunk == 0 || chunk == 2 {
                    c0[t] = cur;
                } else if chunk == 1 {
                    scaled[t] = vmulq_s32(vpaddq_s32(c0[t], cur), sc_lo);
                } else {
                    scaled[t] = vmlaq_s32(scaled[t], vpaddq_s32(c0[t], cur), sc_hi);
                }
            }
        }
        for t in 0..8 {
            let ad = acts[t][b].d;
            sumf[t] +=
                d_w * ad * (vaddvq_s32(scaled[t]) as f32) - dmin_w * ad * (min_sums[t] as f32);
        }
    }
    sumf
}

pub fn vec_dot_q4_k_q8_k_scalar(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    let nb = cols.div_ceil(256);
    let mut sumf = 0.0f32;
    for (b, a) in act.iter().enumerate().take(nb) {
        let blk = &w_raw[b * 144..(b + 1) * 144];
        let d_w = f16_to_f32(read_u16(&blk[0..2]));
        let dmin_w = f16_to_f32(read_u16(&blk[2..4]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];

        let mut sumi_sc = 0i32;
        let mut sumi_m = 0i32;
        for chunk in 0..4 {
            let (sc0, m0) = get_scale_min_k4(2 * chunk, scales);
            let (sc1, m1) = get_scale_min_k4(2 * chunk + 1, scales);
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let a_off = chunk * 64;

            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            for l in 0..32 {
                let bq = q[l];
                dot0 += ((bq & 0x0F) as i32) * (a.qs[a_off + l] as i32);
                dot1 += ((bq >> 4) as i32) * (a.qs[a_off + 32 + l] as i32);
            }
            sumi_sc += (sc0 as i32) * dot0 + (sc1 as i32) * dot1;
            let bsum0 = a.bsums[4 * chunk] + a.bsums[4 * chunk + 1];
            let bsum1 = a.bsums[4 * chunk + 2] + a.bsums[4 * chunk + 3];
            sumi_m += (m0 as i32) * bsum0 + (m1 as i32) * bsum1;
        }
        sumf += d_w * a.d * (sumi_sc as f32) - dmin_w * a.d * (sumi_m as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q4_k_q8_k_dotprod(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mut sumf = 0.0f32;
    let wp = w_raw.as_ptr();
    let mask0f = vdupq_n_u8(0x0F);

    for (b, a) in act.iter().enumerate().take(nb) {
        let blk_ptr = wp.add(b * 144);
        if b + 2 < nb {
            prefetch_l1(blk_ptr.add(288));
        }
        let (d_w, dmin_w) = f16_pair_to_f32_hw(blk_ptr);
        let (scales, mins) = decode_q5_k_scales_mins(blk_ptr);
        let sums = a.bsums.as_ptr();
        let sums_lo = vpaddq_s32(vld1q_s32(sums), vld1q_s32(sums.add(4)));
        let sums_hi = vpaddq_s32(vld1q_s32(sums.add(8)), vld1q_s32(sums.add(12)));
        let bsums16 = vcombine_s16(vqmovn_s32(sums_lo), vqmovn_s32(sums_hi));
        let min_sum = vaddvq_s32(vmlal_high_s16(
            vmull_s16(vget_low_s16(mins), vget_low_s16(bsums16)),
            mins,
            bsums16,
        ));

        let qp = blk_ptr.add(16);
        let ap = a.qs.as_ptr();
        let mut chunk_dots = [vdupq_n_s32(0); 4];
        for (chunk, slot) in chunk_dots.iter_mut().enumerate() {
            let cq = qp.add(chunk * 32);
            let ca = ap.add(chunk * 64);
            let q0 = vld1q_u8(cq);
            let q1 = vld1q_u8(cq.add(16));
            let lo0 = vreinterpretq_s8_u8(vandq_u8(q0, mask0f));
            let lo1 = vreinterpretq_s8_u8(vandq_u8(q1, mask0f));
            let hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q0));
            let hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q1));
            let acc_lo = vdotq_s32(
                vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(ca)),
                lo1,
                vld1q_s8(ca.add(16)),
            );
            let acc_hi = vdotq_s32(
                vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(ca.add(32))),
                hi1,
                vld1q_s8(ca.add(48)),
            );
            *slot = vpaddq_s32(acc_lo, acc_hi);
        }
        let dots_lo = vpaddq_s32(chunk_dots[0], chunk_dots[1]);
        let dots_hi = vpaddq_s32(chunk_dots[2], chunk_dots[3]);
        let dots = vmlaq_s32(
            vmulq_s32(dots_lo, vmovl_s16(vget_low_s16(scales))),
            dots_hi,
            vmovl_high_s16(scales),
        );
        sumf += d_w * a.d * (vaddvq_s32(dots) as f32) - dmin_w * a.d * (min_sum as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot2_q4_k_q8_k_dotprod(
    w0: &[u8],
    w1: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 2] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mut sum_v = vdupq_n_f32(0.0);
    let wp0 = w0.as_ptr();
    let wp1 = w1.as_ptr();
    let mask0f = vdupq_n_u8(0x0F);
    let z = vdupq_n_s32(0);

    for (b, a) in act.iter().enumerate().take(nb) {
        let off = b * 144;
        let b0 = wp0.add(off);
        let b1 = wp1.add(off);
        if b + 2 < nb {
            prefetch_l1(b0.add(288));
            prefetch_l1(b1.add(288));
        }
        let (sc0, mn0) = decode_q5_k_scales_mins(b0);
        let (sc1, mn1) = decode_q5_k_scales_mins(b1);

        let sums = a.bsums.as_ptr();
        let sums_lo = vpaddq_s32(vld1q_s32(sums), vld1q_s32(sums.add(4)));
        let sums_hi = vpaddq_s32(vld1q_s32(sums.add(8)), vld1q_s32(sums.add(12)));
        let bsums16 = vcombine_s16(vqmovn_s32(sums_lo), vqmovn_s32(sums_hi));
        let bsums_lo16 = vget_low_s16(bsums16);
        let m0 = vmlal_high_s16(vmull_s16(vget_low_s16(mn0), bsums_lo16), mn0, bsums16);
        let m1 = vmlal_high_s16(vmull_s16(vget_low_s16(mn1), bsums_lo16), mn1, bsums16);

        let ap = a.qs.as_ptr();
        macro_rules! q4k_ch {
            ($pk:expr, $ch:literal, $va0:expr, $va1:expr, $va2:expr, $va3:expr) => {{
                let qp = $pk.add(16 + $ch * 32);
                let q0 = vld1q_u8(qp);
                let q1 = vld1q_u8(qp.add(16));
                vpaddq_s32(
                    vdotq_s32(
                        vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(q0, mask0f)), $va0),
                        vreinterpretq_s8_u8(vandq_u8(q1, mask0f)),
                        $va1,
                    ),
                    vdotq_s32(
                        vdotq_s32(z, vreinterpretq_s8_u8(vshrq_n_u8::<4>(q0)), $va2),
                        vreinterpretq_s8_u8(vshrq_n_u8::<4>(q1)),
                        $va3,
                    ),
                )
            }};
        }
        let (r0, r1) = {
            let va0 = vld1q_s8(ap);
            let va1 = vld1q_s8(ap.add(16));
            let va2 = vld1q_s8(ap.add(32));
            let va3 = vld1q_s8(ap.add(48));
            (
                q4k_ch!(b0, 0, va0, va1, va2, va3),
                q4k_ch!(b1, 0, va0, va1, va2, va3),
            )
        };
        let ca1 = ap.add(64);
        let sc_s0;
        let sc_s1;
        {
            let vb0 = vld1q_s8(ca1);
            let vb1 = vld1q_s8(ca1.add(16));
            let vb2 = vld1q_s8(ca1.add(32));
            let vb3 = vld1q_s8(ca1.add(48));
            sc_s0 = vmulq_s32(
                vpaddq_s32(r0, q4k_ch!(b0, 1, vb0, vb1, vb2, vb3)),
                vmovl_s16(vget_low_s16(sc0)),
            );
            sc_s1 = vmulq_s32(
                vpaddq_s32(r1, q4k_ch!(b1, 1, vb0, vb1, vb2, vb3)),
                vmovl_s16(vget_low_s16(sc1)),
            );
        }
        let ca2 = ap.add(128);
        let (u0, u1) = {
            let vc0 = vld1q_s8(ca2);
            let vc1 = vld1q_s8(ca2.add(16));
            let vc2 = vld1q_s8(ca2.add(32));
            let vc3 = vld1q_s8(ca2.add(48));
            (
                q4k_ch!(b0, 2, vc0, vc1, vc2, vc3),
                q4k_ch!(b1, 2, vc0, vc1, vc2, vc3),
            )
        };
        let ca3 = ap.add(192);
        let (sc_s0, sc_s1) = {
            let vd0 = vld1q_s8(ca3);
            let vd1 = vld1q_s8(ca3.add(16));
            let vd2 = vld1q_s8(ca3.add(32));
            let vd3 = vld1q_s8(ca3.add(48));
            (
                vmlaq_s32(
                    sc_s0,
                    vpaddq_s32(u0, q4k_ch!(b0, 3, vd0, vd1, vd2, vd3)),
                    vmovl_high_s16(sc0),
                ),
                vmlaq_s32(
                    sc_s1,
                    vpaddq_s32(u1, q4k_ch!(b1, 3, vd0, vd1, vd2, vd3)),
                    vmovl_high_s16(sc1),
                ),
            )
        };

        // Combine [dot0, dot1, min0, min1] in one 4-lane vector
        let all4 = vpaddq_s32(vpaddq_s32(sc_s0, sc_s1), vpaddq_s32(m0, m1));
        let all4_f = vcvtq_f32_s32(all4);
        let h01: float32x4_t = {
            let p = (core::ptr::read_unaligned(b0 as *const u32) as u64)
                | ((core::ptr::read_unaligned(b1 as *const u32) as u64) << 32);
            let c: float32x4_t;
            core::arch::asm!(
                "fcvtl {d:v}.4s, {s:v}.4h",
                d = out(vreg) c,
                s = in(vreg) f64::from_bits(p),
                options(pure, nomem, nostack)
            );
            c
        }; // [d0, dm0, d1, dm1]
        let d_pair = vuzp1q_f32(h01, h01); // [d0, d1, d0, d1]
        let m_pair = vuzp2q_f32(h01, h01); // [dm0, dm1, dm0, dm1]
        let dm_packed = vcombine_f32(vget_low_f32(d_pair), vget_low_f32(m_pair)); // [d0, d1, dm0, dm1]
        let prod = vmulq_f32(vmulq_f32(dm_packed, vdupq_n_f32(a.d)), all4_f); // [d0*ad*dots0, d1*ad*dots1, dm0*ad*min0, dm1*ad*min1]
        let delta = vsubq_f32(prod, vextq_f32::<2>(prod, prod)); // lane0 = term0, lane1 = term1
        sum_v = vaddq_f32(sum_v, delta);
    }
    [vgetq_lane_f32::<0>(sum_v), vgetq_lane_f32::<1>(sum_v)]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q4_k_q8_k_mn_dotprod<const M: usize>(
    w_raw: &[u8],
    acts: [&[Q8_KActivationBlock]; M],
    cols: usize,
) -> [f32; M] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mut sumf = [0.0f32; M];
    let wp = w_raw.as_ptr();
    let mask0f = vdupq_n_u8(0x0F);

    for b in 0..nb {
        let blk_ptr = wp.add(b * 144);
        if b + 1 < nb {
            prefetch_l1(blk_ptr.add(144));
        }
        let (d_w, dmin_w) = f16_pair_to_f32_hw(blk_ptr);
        let (scales, mins) = decode_q5_k_scales_mins(blk_ptr);
        let sc_lo = vmovl_s16(vget_low_s16(scales));
        let sc_hi = vmovl_high_s16(scales);
        let mn_lo = vmovl_s16(vget_low_s16(mins));
        let mn_hi = vmovl_high_s16(mins);
        let mut min_sums = [0i32; M];
        for t in 0..M {
            let sums = acts[t][b].bsums.as_ptr();
            let sums_lo = vpaddq_s32(vld1q_s32(sums), vld1q_s32(sums.add(4)));
            let sums_hi = vpaddq_s32(vld1q_s32(sums.add(8)), vld1q_s32(sums.add(12)));
            min_sums[t] = vaddvq_s32(vmlaq_s32(vmulq_s32(sums_lo, mn_lo), sums_hi, mn_hi));
        }

        let qp = blk_ptr.add(16);
        let mut cd = [[vdupq_n_s32(0); M]; 4];
        for (chunk, chunk_slot) in cd.iter_mut().enumerate() {
            let cq = qp.add(chunk * 32);
            let q0 = vld1q_u8(cq);
            let q1 = vld1q_u8(cq.add(16));
            let lo0 = vreinterpretq_s8_u8(vandq_u8(q0, mask0f));
            let lo1 = vreinterpretq_s8_u8(vandq_u8(q1, mask0f));
            let hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q0));
            let hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q1));
            for t in 0..M {
                let ca = acts[t][b].qs.as_ptr().add(chunk * 64);
                let acc_lo = vdotq_s32(
                    vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(ca)),
                    lo1,
                    vld1q_s8(ca.add(16)),
                );
                let acc_hi = vdotq_s32(
                    vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(ca.add(32))),
                    hi1,
                    vld1q_s8(ca.add(48)),
                );
                chunk_slot[t] = vpaddq_s32(acc_lo, acc_hi);
            }
        }
        for t in 0..M {
            let dots = vmlaq_s32(
                vmulq_s32(vpaddq_s32(cd[0][t], cd[1][t]), sc_lo),
                vpaddq_s32(cd[2][t], cd[3][t]),
                sc_hi,
            );
            sumf[t] += d_w * acts[t][b].d * (vaddvq_s32(dots) as f32)
                - dmin_w * acts[t][b].d * (min_sums[t] as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[cfg_attr(not(test), allow(dead_code))]
unsafe fn vec_dot_q4_k_q8_k_neon(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mut sumf = 0.0f32;
    let wp = w_raw.as_ptr();
    let mask0f = vdupq_n_u8(0x0F);

    for (b, a) in act.iter().enumerate().take(nb) {
        let blk_ptr = wp.add(b * 144);
        let hdr = std::slice::from_raw_parts(blk_ptr, 16);
        let d_w = f16_to_f32(read_u16(&hdr[0..2]));
        let dmin_w = f16_to_f32(read_u16(&hdr[2..4]));
        let scales = &hdr[4..16];
        let qp = blk_ptr.add(16);
        let ap = a.qs.as_ptr();

        let mut sumi_sc = 0i32;
        let mut sumi_m = 0i32;
        for chunk in 0..4 {
            let (sc0, m0) = get_scale_min_k4(2 * chunk, scales);
            let (sc1, m1) = get_scale_min_k4(2 * chunk + 1, scales);
            let cq = qp.add(chunk * 32);
            let ca = ap.add(chunk * 64);

            let q0 = vld1q_u8(cq);
            let q1 = vld1q_u8(cq.add(16));
            let lo0 = vreinterpretq_s8_u8(vandq_u8(q0, mask0f));
            let lo1 = vreinterpretq_s8_u8(vandq_u8(q1, mask0f));
            let hi0 = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
            let hi1 = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));

            let va0 = vld1q_s8(ca);
            let va1 = vld1q_s8(ca.add(16));
            let va2 = vld1q_s8(ca.add(32));
            let va3 = vld1q_s8(ca.add(48));

            let mut acc_lo = vdupq_n_s32(0);
            acc_lo = vpadalq_s16(acc_lo, vmull_s8(vget_low_s8(lo0), vget_low_s8(va0)));
            acc_lo = vpadalq_s16(acc_lo, vmull_high_s8(lo0, va0));
            acc_lo = vpadalq_s16(acc_lo, vmull_s8(vget_low_s8(lo1), vget_low_s8(va1)));
            acc_lo = vpadalq_s16(acc_lo, vmull_high_s8(lo1, va1));

            let mut acc_hi = vdupq_n_s32(0);
            acc_hi = vpadalq_s16(acc_hi, vmull_s8(vget_low_s8(hi0), vget_low_s8(va2)));
            acc_hi = vpadalq_s16(acc_hi, vmull_high_s8(hi0, va2));
            acc_hi = vpadalq_s16(acc_hi, vmull_s8(vget_low_s8(hi1), vget_low_s8(va3)));
            acc_hi = vpadalq_s16(acc_hi, vmull_high_s8(hi1, va3));

            sumi_sc += (sc0 as i32) * vaddvq_s32(acc_lo) + (sc1 as i32) * vaddvq_s32(acc_hi);
            let bsum0 = a.bsums[4 * chunk] + a.bsums[4 * chunk + 1];
            let bsum1 = a.bsums[4 * chunk + 2] + a.bsums[4 * chunk + 3];
            sumi_m += (m0 as i32) * bsum0 + (m1 as i32) * bsum1;
        }
        sumf += d_w * a.d * (sumi_sc as f32) - dmin_w * a.d * (sumi_m as f32);
    }
    sumf
}

/// Quantized `Q5_K × Q8_K` dot product (`vdotq_s32` -> NEON -> AVX2 -> scalar fallback).
pub fn vec_dot_q5_k_q8_k(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q5_k_q8_k_dotprod::<false>(w_raw, act, cols) };
        }
        unsafe { vec_dot_q5_k_q8_k_neon(w_raw, act, cols) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { crate::kernels_x86::vec_dot_q5_k_q8_k_avx2(w_raw, act, cols) };
        }
        vec_dot_q5_k_q8_k_scalar(w_raw, act, cols)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    vec_dot_q5_k_q8_k_scalar(w_raw, act, cols)
}

/// Paired 2-row `Q5_K × Q8_K` dot product sharing activation loads across adjacent rows.
pub fn vec_dot2_q5_k_q8_k(
    w0: &[u8],
    w1: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 2] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot2_q5_k_q8_k_dotprod::<false>(w0, w1, act, cols) };
        }
    }
    [
        vec_dot_q5_k_q8_k(w0, act, cols),
        vec_dot_q5_k_q8_k(w1, act, cols),
    ]
}

/// 2-token batched `Q5_K × Q8_K` dot product amortizing scale & bit unpacking across tokens.
pub fn vec_dot_q5_k_q8_k_m2(
    w_raw: &[u8],
    a0: &[Q8_KActivationBlock],
    a1: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 2] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q5_k_q8_k_mn_dotprod(w_raw, [a0, a1], cols) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { crate::kernels_x86::dot_q5_batch(w_raw, [a0, a1], cols) };
    }
    [
        vec_dot_q5_k_q8_k(w_raw, a0, cols),
        vec_dot_q5_k_q8_k(w_raw, a1, cols),
    ]
}

/// 4-token batched `Q5_K × Q8_K` dot product amortizing scale & bit unpacking across tokens.
pub fn vec_dot_q5_k_q8_k_m4(
    w_raw: &[u8],
    a0: &[Q8_KActivationBlock],
    a1: &[Q8_KActivationBlock],
    a2: &[Q8_KActivationBlock],
    a3: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q5_k_q8_k_mn_dotprod(w_raw, [a0, a1, a2, a3], cols) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { crate::kernels_x86::dot_q5_batch(w_raw, [a0, a1, a2, a3], cols) };
    }
    [
        vec_dot_q5_k_q8_k(w_raw, a0, cols),
        vec_dot_q5_k_q8_k(w_raw, a1, cols),
        vec_dot_q5_k_q8_k(w_raw, a2, cols),
        vec_dot_q5_k_q8_k(w_raw, a3, cols),
    ]
}

pub fn vec_dot_q5_k_q8_k_scalar(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    let nb = cols.div_ceil(256);
    let mut sumf = 0.0f32;
    for (b, a) in act.iter().enumerate().take(nb) {
        let blk = &w_raw[b * 176..(b + 1) * 176];
        let d_w = f16_to_f32(read_u16(&blk[0..2]));
        let dmin_w = f16_to_f32(read_u16(&blk[2..4]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];

        let mut sumi_sc = 0i32;
        let mut sumi_m = 0i32;
        for chunk in 0..4 {
            let (sc0, m0) = get_scale_min_k4(2 * chunk, scales);
            let (sc1, m1) = get_scale_min_k4(2 * chunk + 1, scales);
            let u1 = 1u8 << (2 * chunk);
            let u2 = 2u8 << (2 * chunk);
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let a_off = chunk * 64;
            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            for l in 0..32 {
                let bq = q[l];
                let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                dot0 += (((bq & 0x0F) + h1) as i32) * (a.qs[a_off + l] as i32);
                dot1 += (((bq >> 4) + h2) as i32) * (a.qs[a_off + 32 + l] as i32);
            }
            sumi_sc += (sc0 as i32) * dot0 + (sc1 as i32) * dot1;
            let bsum0 = a.bsums[4 * chunk] + a.bsums[4 * chunk + 1];
            let bsum1 = a.bsums[4 * chunk + 2] + a.bsums[4 * chunk + 3];
            sumi_m += (m0 as i32) * bsum0 + (m1 as i32) * bsum1;
        }
        sumf += d_w * a.d * (sumi_sc as f32) - dmin_w * a.d * (sumi_m as f32);
    }
    sumf
}

/// Paired 4-row `Q5_K × Q8_K` dot product sharing activation loads across 4 output rows.
pub fn vec_dot4_q5_k_q8_k(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot4_q5_k_q8_k_dotprod(w0, w1, w2, w3, act, cols) };
        }
    }
    let a = vec_dot2_q5_k_q8_k(w0, w1, act, cols);
    let b = vec_dot2_q5_k_q8_k(w2, w3, act, cols);
    [a[0], a[1], b[0], b[1]]
}

/// 8-token batched `Q5_K × Q8_K` dot product amortizing scale & bit unpacking across 8 tokens.
pub fn vec_dot_q5_k_q8_k_m8(
    w_raw: &[u8],
    acts: [&[Q8_KActivationBlock]; 8],
    cols: usize,
) -> [f32; 8] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q5_k_q8_k_m8_dotprod(w_raw, acts, cols) };
        }
    }
    let lo = vec_dot_q5_k_q8_k_m4(w_raw, acts[0], acts[1], acts[2], acts[3], cols);
    let hi = vec_dot_q5_k_q8_k_m4(w_raw, acts[4], acts[5], acts[6], acts[7], cols);
    [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
}

#[cfg(target_arch = "aarch64")]
pub(crate) mod stripes;

#[cfg(target_arch = "aarch64")]
fn prepare_k_decode<const SUMS: bool>(input: &[f32], blocks: &mut Vec<KDecodeBlock>) {
    // Down projections are wider than gate/up. Keep the high-water mark so
    // alternating widths don't zero the same spare blocks at every layer.
    if blocks.len() < input.len() / 256 {
        blocks.resize_with(input.len() / 256, || KDecodeBlock {
            qs: [0; 256],
            d: 0.0,
            sums: [0; 8],
        });
    }
    for (x, block) in input.as_chunks::<256>().0.iter().zip(blocks) {
        // DOTPROD implies NEON. Two adjacent vector sums fit in i16.
        block.d = unsafe {
            quantize_neon_block(x, &mut block.qs, |i, v| {
                if !SUMS {
                    return;
                }
                if i % 2 == 0 {
                    block.sums[i / 2] = v;
                } else {
                    block.sums[i / 2] += v;
                }
            })
        };
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn prepare_k_decode_fused(
    src: DecodeActivation<'_>,
    cols: usize,
    blocks: &mut Vec<KDecodeBlock>,
    sums: bool,
) -> Result<(), KernelError> {
    let n_blocks = cols / 256;
    if blocks.len() < n_blocks {
        blocks.resize_with(n_blocks, || KDecodeBlock {
            qs: [0; 256],
            d: 0.0,
            sums: [0; 8],
        });
    }
    src.stream_k_blocks(cols, |b, tile| {
        let block = &mut blocks[b];
        block.d = unsafe {
            quantize_neon_block(tile, &mut block.qs, |i, v| {
                if !sums {
                    return;
                }
                if i % 2 == 0 {
                    block.sums[i / 2] = v;
                } else {
                    block.sums[i / 2] += v;
                }
            })
        };
    })
}

// Q5_K uses 32-element sums (which fit in i16). Centered Q6_K uses
// the same codes and scale and never reads the optional sums.
#[cfg(target_arch = "aarch64")]
#[derive(Debug, Clone)]
#[repr(C, align(16))]
pub(crate) struct KDecodeBlock {
    qs: [i8; 256],
    sums: [i16; 8],
    d: f32,
}

#[cfg(target_arch = "aarch64")]
impl From<&Q8_KActivationBlock> for KDecodeBlock {
    fn from(a: &Q8_KActivationBlock) -> Self {
        let sums = std::array::from_fn(|i| (a.bsums[2 * i] + a.bsums[2 * i + 1]) as i16);
        Self {
            qs: a.qs,
            sums,
            d: a.d,
        }
    }
}

#[cfg(target_arch = "aarch64")]
trait Q5Input {
    unsafe fn parts(&self) -> (&[i8; 256], f32, core::arch::aarch64::int16x8_t);
}

#[cfg(target_arch = "aarch64")]
impl Q5Input for KDecodeBlock {
    #[inline(always)]
    unsafe fn parts(&self) -> (&[i8; 256], f32, core::arch::aarch64::int16x8_t) {
        (
            &self.qs,
            self.d,
            core::arch::aarch64::vld1q_s16(self.sums.as_ptr()),
        )
    }
}

#[cfg(target_arch = "aarch64")]
impl Q5Input for Q8_KActivationBlock {
    #[inline(always)]
    unsafe fn parts(&self) -> (&[i8; 256], f32, core::arch::aarch64::int16x8_t) {
        use core::arch::aarch64::*;
        let sums = self.bsums.as_ptr();
        let lo = vpaddq_s32(vld1q_s32(sums), vld1q_s32(sums.add(4)));
        let hi = vpaddq_s32(vld1q_s32(sums.add(8)), vld1q_s32(sums.add(12)));
        (
            &self.qs,
            self.d,
            vcombine_s16(vqmovn_s32(lo), vqmovn_s32(hi)),
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q5_k_q8_k_dotprod<const GROUPED: bool>(
    w_raw: &[u8],
    act: &[impl Q5Input],
    cols: usize,
) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mut sumf = 0.0f32;
    let mask0f = vdupq_n_u8(15);
    let v16 = vdupq_n_u8(16);
    for (b, (block, a)) in w_raw
        .as_chunks::<176>()
        .0
        .iter()
        .zip(act)
        .take(nb)
        .enumerate()
    {
        let bp = block.as_ptr();
        // Look ahead across contiguous output rows in grouped inference.
        // Restrict the standalone dot to its own slice.
        let ahead = if GROUPED { 4 } else { 2 };
        if b + ahead < w_raw.len() / 176 {
            let next = w_raw.as_ptr().add((b + ahead) * 176);
            prefetch_l1(next);
            if GROUPED {
                prefetch_l1(next.add(64));
                prefetch_l1(next.add(128));
            }
        }
        let (scales, mins) = decode_q5_k_scales_mins(bp);
        let (qs, ad, bsums16) = a.parts();
        let min_sum = vaddvq_s32(vmlal_high_s16(
            vmull_s16(vget_low_s16(mins), vget_low_s16(bsums16)),
            mins,
            bsums16,
        ));
        let hi0 = vld1q_u8(bp.add(16));
        let hi1 = vld1q_u8(bp.add(32));
        macro_rules! group {
            ($g:literal) => {{
                let [lo0, lo1, up0, up1] =
                    unpack_q5_k_group::<$g>(bp.add(48 + 32 * $g), hi0, hi1, mask0f, v16);
                let x = qs.as_ptr().add(64 * $g);
                let lo = vdotq_s32(
                    vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(x)),
                    lo1,
                    vld1q_s8(x.add(16)),
                );
                let up = vdotq_s32(
                    vdotq_s32(vdupq_n_s32(0), up0, vld1q_s8(x.add(32))),
                    up1,
                    vld1q_s8(x.add(48)),
                );
                vpaddq_s32(lo, up)
            }};
        }
        let dots_lo = vpaddq_s32(group!(0), group!(1));
        let dots_hi = vpaddq_s32(group!(2), group!(3));
        // Inference on the two big cores uses the same four 64-value
        // reductions and fused minimum correction as the prompt kernel.
        // Keep the raw dot API's single integer reduction for scalar parity.
        if GROUPED {
            let (d, dmin) = f16_pair_to_f32_hw(bp);
            let pairs = vpaddq_s32(
                vmulq_s32(dots_lo, vmovl_s16(vget_low_s16(scales))),
                vmulq_s32(dots_hi, vmovl_high_s16(scales)),
            );
            let values = vcvtq_f32_s32(pairs);
            let scale = d * ad;
            sumf = scale.mul_add(vgetq_lane_f32::<0>(values), sumf);
            sumf = scale.mul_add(vgetq_lane_f32::<1>(values), sumf);
            sumf = scale.mul_add(vgetq_lane_f32::<2>(values), sumf);
            sumf = scale.mul_add(vgetq_lane_f32::<3>(values), sumf);
            sumf = (-dmin * ad).mul_add(min_sum as f32, sumf);
        } else {
            let dots = vmlaq_s32(
                vmulq_s32(dots_lo, vmovl_s16(vget_low_s16(scales))),
                dots_hi,
                vmovl_high_s16(scales),
            );
            let (d, dmin) = f16_pair_to_f32_hw(bp);
            sumf += d * ad * (vaddvq_s32(dots) as f32) - dmin * ad * (min_sum as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot2_q5_k_q8_k_dotprod<const GROUPED: bool>(
    w0: &[u8],
    w1: &[u8],
    act: &[impl Q5Input],
    cols: usize,
) -> [f32; 2] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mut sum_v = vdupq_n_f32(0.0);
    let mask0f = vdupq_n_u8(15);
    let v16 = vdupq_n_u8(16);
    let z = vdupq_n_s32(0);
    // Grouped callers pass overlapping suffixes of one validated strip.
    debug_assert!(!GROUPED || w0.len() >= w1.len());
    let wp0 = w0.as_ptr();
    let wp1 = w1.as_ptr();

    for (b, a) in act.iter().enumerate().take(nb) {
        let off = b * 176;
        let b0 = wp0.add(off);
        let b1 = wp1.add(off);
        if GROUPED {
            // The second slice extends through the rest of this worker's strip.
            // Look ahead within both streams, including across row boundaries.
            if b + 3 < w1.len() / 176 {
                for ptr in [b0, b1] {
                    let next = ptr.add(3 * 176);
                    prefetch_l1(next);
                    prefetch_l1(next.add(64));
                    prefetch_l1(next.add(128));
                }
            }
        } else if b + 2 < nb {
            prefetch_l1(b0.add(352));
            prefetch_l1(b1.add(352));
        }
        let (sc0, mn0) = decode_q5_k_scales_mins(b0);
        let (sc1, mn1) = decode_q5_k_scales_mins(b1);
        let (qs, ad, bsums16) = a.parts();
        let bsums_lo16 = vget_low_s16(bsums16);
        let m0 = vmlal_high_s16(vmull_s16(vget_low_s16(mn0), bsums_lo16), mn0, bsums16);
        let m1 = vmlal_high_s16(vmull_s16(vget_low_s16(mn1), bsums_lo16), mn1, bsums16);

        let hi0_0 = vld1q_u8(b0.add(16));
        let hi1_0 = vld1q_u8(b0.add(32));
        let hi0_1 = vld1q_u8(b1.add(16));
        let hi1_1 = vld1q_u8(b1.add(32));
        macro_rules! group2 {
            ($g:literal) => {{
                let x = qs.as_ptr().add(64 * $g);
                let x0 = vld1q_s8(x);
                let x1 = vld1q_s8(x.add(16));
                let x2 = vld1q_s8(x.add(32));
                let x3 = vld1q_s8(x.add(48));
                let r0 = {
                    let [lo0, lo1, up0, up1] =
                        unpack_q5_k_group::<$g>(b0.add(48 + 32 * $g), hi0_0, hi1_0, mask0f, v16);
                    vpaddq_s32(
                        vdotq_s32(vdotq_s32(z, lo0, x0), lo1, x1),
                        vdotq_s32(vdotq_s32(z, up0, x2), up1, x3),
                    )
                };
                let r1 = {
                    let [lo0, lo1, up0, up1] =
                        unpack_q5_k_group::<$g>(b1.add(48 + 32 * $g), hi0_1, hi1_1, mask0f, v16);
                    vpaddq_s32(
                        vdotq_s32(vdotq_s32(z, lo0, x0), lo1, x1),
                        vdotq_s32(vdotq_s32(z, up0, x2), up1, x3),
                    )
                };
                (r0, r1)
            }};
        }
        let (g00, g10) = group2!(0);
        let (g01, g11) = group2!(1);
        let lo0_p = vpaddq_s32(g00, g01);
        let lo1_p = vpaddq_s32(g10, g11);
        let (g02, g12) = group2!(2);
        let (g03, g13) = group2!(3);
        if GROUPED {
            // Adjacent rows share activation loads. Preserve the four 64-value
            // reductions and FMA order of the one-row inference kernel in each lane.
            let pairs = |lo, hi, sc| {
                vcvtq_f32_s32(vpaddq_s32(
                    vmulq_s32(lo, vmovl_s16(vget_low_s16(sc))),
                    vmulq_s32(hi, vmovl_high_s16(sc)),
                ))
            };
            let left = pairs(lo0_p, vpaddq_s32(g02, g03), sc0);
            let right = pairs(lo1_p, vpaddq_s32(g12, g13), sc1);
            let (d0, dm0) = f16_pair_to_f32_hw(b0);
            let (d1, dm1) = f16_pair_to_f32_hw(b1);
            let scales = vmul_n_f32(vld1_f32([d0, d1].as_ptr()), ad);
            let mins = vmul_n_f32(vld1_f32([-dm0, -dm1].as_ptr()), ad);
            let first = vzip1q_f32(left, right);
            let last = vzip2q_f32(left, right);
            let mut sums = vget_low_f32(sum_v);
            sums = vfma_f32(sums, scales, vget_low_f32(first));
            sums = vfma_f32(sums, scales, vget_high_f32(first));
            sums = vfma_f32(sums, scales, vget_low_f32(last));
            sums = vfma_f32(sums, scales, vget_high_f32(last));
            let offsets = vpadd_s32(
                vpadd_s32(vget_low_s32(m0), vget_high_s32(m0)),
                vpadd_s32(vget_low_s32(m1), vget_high_s32(m1)),
            );
            sum_v = vcombine_f32(vfma_f32(sums, mins, vcvt_f32_s32(offsets)), vdup_n_f32(0.0));
            continue;
        }
        let dots0 = vmlaq_s32(
            vmulq_s32(lo0_p, vmovl_s16(vget_low_s16(sc0))),
            vpaddq_s32(g02, g03),
            vmovl_high_s16(sc0),
        );
        let dots1 = vmlaq_s32(
            vmulq_s32(lo1_p, vmovl_s16(vget_low_s16(sc1))),
            vpaddq_s32(g12, g13),
            vmovl_high_s16(sc1),
        );
        let all4 = vpaddq_s32(vpaddq_s32(dots0, dots1), vpaddq_s32(m0, m1));
        let all4_f = vcvtq_f32_s32(all4);
        let h01: float32x4_t = {
            let p = (core::ptr::read_unaligned(b0 as *const u32) as u64)
                | ((core::ptr::read_unaligned(b1 as *const u32) as u64) << 32);
            let c: float32x4_t;
            core::arch::asm!(
                "fcvtl {d:v}.4s, {s:v}.4h",
                d = out(vreg) c,
                s = in(vreg) f64::from_bits(p),
                options(pure, nomem, nostack)
            );
            c
        };
        let d_pair = vuzp1q_f32(h01, h01);
        let m_pair = vuzp2q_f32(h01, h01);
        let dm_packed = vcombine_f32(vget_low_f32(d_pair), vget_low_f32(m_pair));
        let prod = vmulq_f32(vmulq_f32(dm_packed, vdupq_n_f32(ad)), all4_f);
        let delta = vsubq_f32(prod, vextq_f32::<2>(prod, prod));
        sum_v = vaddq_f32(sum_v, delta);
    }
    [vgetq_lane_f32::<0>(sum_v), vgetq_lane_f32::<1>(sum_v)]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot4_q5_k_q8_k_dotprod(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    let a = vec_dot2_q5_k_q8_k_dotprod::<false>(w0, w1, act, cols);
    let b = vec_dot2_q5_k_q8_k_dotprod::<false>(w2, w3, act, cols);
    [a[0], a[1], b[0], b[1]]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q5_k_q8_k_mn_dotprod<const M: usize>(
    w_raw: &[u8],
    acts: [&[Q8_KActivationBlock]; M],
    cols: usize,
) -> [f32; M] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mut sumf = [0.0f32; M];
    let mask0f = vdupq_n_u8(15);
    let v16 = vdupq_n_u8(16);
    let wp = w_raw.as_ptr();

    for b in 0..nb {
        let bp = wp.add(b * 176);
        if b + 1 < nb {
            prefetch_l1(bp.add(176));
        }
        let (scales, mins) = decode_q5_k_scales_mins(bp);
        let sc_lo = vmovl_s16(vget_low_s16(scales));
        let sc_hi = vmovl_high_s16(scales);
        let mn_lo = vmovl_s16(vget_low_s16(mins));
        let mn_hi = vmovl_high_s16(mins);
        let mut min_sums = [0i32; M];
        for t in 0..M {
            let sums = acts[t][b].bsums.as_ptr();
            let sums_lo = vpaddq_s32(vld1q_s32(sums), vld1q_s32(sums.add(4)));
            let sums_hi = vpaddq_s32(vld1q_s32(sums.add(8)), vld1q_s32(sums.add(12)));
            min_sums[t] = vaddvq_s32(vmlaq_s32(vmulq_s32(sums_lo, mn_lo), sums_hi, mn_hi));
        }

        let hi0 = vld1q_u8(bp.add(16));
        let hi1 = vld1q_u8(bp.add(32));
        let mut c0 = [vdupq_n_s32(0); M];
        let mut scaled = [vdupq_n_s32(0); M];
        macro_rules! group_mn {
            ($g:literal) => {{
                let [lo0, lo1, up0, up1] =
                    unpack_q5_k_group::<$g>(bp.add(48 + 32 * $g), hi0, hi1, mask0f, v16);
                for t in 0..M {
                    let x = acts[t][b].qs.as_ptr().add(64 * $g);
                    let lo = vdotq_s32(
                        vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(x)),
                        lo1,
                        vld1q_s8(x.add(16)),
                    );
                    let up = vdotq_s32(
                        vdotq_s32(vdupq_n_s32(0), up0, vld1q_s8(x.add(32))),
                        up1,
                        vld1q_s8(x.add(48)),
                    );
                    let cur = vpaddq_s32(lo, up);
                    if $g == 0 || $g == 2 {
                        c0[t] = cur;
                    } else if $g == 1 {
                        scaled[t] = vmulq_s32(vpaddq_s32(c0[t], cur), sc_lo);
                    } else {
                        scaled[t] = vmlaq_s32(scaled[t], vpaddq_s32(c0[t], cur), sc_hi);
                    }
                }
            }};
        }
        group_mn!(0);
        group_mn!(1);
        group_mn!(2);
        group_mn!(3);

        let (d, dmin) = f16_pair_to_f32_hw(bp);
        for t in 0..M {
            sumf[t] += d * acts[t][b].d * (vaddvq_s32(scaled[t]) as f32)
                - dmin * acts[t][b].d * (min_sums[t] as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q5_k_q8_k_m8_dotprod(
    w_raw: &[u8],
    acts: [&[Q8_KActivationBlock]; 8],
    cols: usize,
) -> [f32; 8] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mut sumf = [0.0f32; 8];
    let mask0f = vdupq_n_u8(15);
    let v16 = vdupq_n_u8(16);
    let wp = w_raw.as_ptr();

    for b in 0..nb {
        let bp = wp.add(b * 176);
        if b + 1 < nb {
            prefetch_l1(bp.add(176));
        }
        let (scales, mins) = decode_q5_k_scales_mins(bp);
        let sc_lo = vmovl_s16(vget_low_s16(scales));
        let sc_hi = vmovl_high_s16(scales);
        let mn_lo = vmovl_s16(vget_low_s16(mins));
        let mn_hi = vmovl_high_s16(mins);
        let mut min_sums = [0i32; 8];
        for t in 0..8 {
            let sums = acts[t][b].bsums.as_ptr();
            let sums_lo = vpaddq_s32(vld1q_s32(sums), vld1q_s32(sums.add(4)));
            let sums_hi = vpaddq_s32(vld1q_s32(sums.add(8)), vld1q_s32(sums.add(12)));
            min_sums[t] = vaddvq_s32(vmlaq_s32(vmulq_s32(sums_lo, mn_lo), sums_hi, mn_hi));
        }

        let hi0 = vld1q_u8(bp.add(16));
        let hi1 = vld1q_u8(bp.add(32));
        let mut c0 = [vdupq_n_s32(0); 8];
        let mut scaled = [vdupq_n_s32(0); 8];
        macro_rules! group_m8 {
            ($g:literal) => {{
                let [lo0, lo1, up0, up1] =
                    unpack_q5_k_group::<$g>(bp.add(48 + 32 * $g), hi0, hi1, mask0f, v16);
                for t in 0..8 {
                    let x = acts[t][b].qs.as_ptr().add(64 * $g);
                    let lo = vdotq_s32(
                        vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(x)),
                        lo1,
                        vld1q_s8(x.add(16)),
                    );
                    let up = vdotq_s32(
                        vdotq_s32(vdupq_n_s32(0), up0, vld1q_s8(x.add(32))),
                        up1,
                        vld1q_s8(x.add(48)),
                    );
                    let cur = vpaddq_s32(lo, up);
                    if $g == 0 || $g == 2 {
                        c0[t] = cur;
                    } else if $g == 1 {
                        scaled[t] = vmulq_s32(vpaddq_s32(c0[t], cur), sc_lo);
                    } else {
                        scaled[t] = vmlaq_s32(scaled[t], vpaddq_s32(c0[t], cur), sc_hi);
                    }
                }
            }};
        }
        group_m8!(0);
        group_m8!(1);
        group_m8!(2);
        group_m8!(3);

        let (d, dmin) = f16_pair_to_f32_hw(bp);
        for t in 0..8 {
            let ad = acts[t][b].d;
            sumf[t] += d * ad * (vaddvq_s32(scaled[t]) as f32) - dmin * ad * (min_sums[t] as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[cfg_attr(not(test), allow(dead_code))]
unsafe fn vec_dot_q5_k_q8_k_neon(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mut sumf = 0.0f32;
    let wp = w_raw.as_ptr();
    let mask0f = vdupq_n_u8(0x0F);
    let v16 = vdupq_n_u8(16);

    for (b, a) in act.iter().enumerate().take(nb) {
        let blk_ptr = wp.add(b * 176);
        let hdr = std::slice::from_raw_parts(blk_ptr, 16);
        let d_w = f16_to_f32(read_u16(&hdr[0..2]));
        let dmin_w = f16_to_f32(read_u16(&hdr[2..4]));
        let scales = &hdr[4..16];
        let qhp = blk_ptr.add(16);
        let qp = blk_ptr.add(48);
        let ap = a.qs.as_ptr();

        let qh0 = vld1q_u8(qhp);
        let qh1 = vld1q_u8(qhp.add(16));
        let mut sumi_sc = 0i32;
        let mut sumi_m = 0i32;

        for chunk in 0..4 {
            let (sc0, m0) = get_scale_min_k4(2 * chunk, scales);
            let (sc1, m1) = get_scale_min_k4(2 * chunk + 1, scales);
            let vu1 = vdupq_n_u8(1u8 << (2 * chunk));
            let vu2 = vdupq_n_u8(2u8 << (2 * chunk));
            let cq = qp.add(chunk * 32);
            let ca = ap.add(chunk * 64);

            let q0 = vld1q_u8(cq);
            let q1 = vld1q_u8(cq.add(16));
            let lo0 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(q0, mask0f),
                vandq_u8(vtstq_u8(qh0, vu1), v16),
            ));
            let lo1 = vreinterpretq_s8_u8(vorrq_u8(
                vandq_u8(q1, mask0f),
                vandq_u8(vtstq_u8(qh1, vu1), v16),
            ));
            let hi0 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(q0, 4),
                vandq_u8(vtstq_u8(qh0, vu2), v16),
            ));
            let hi1 = vreinterpretq_s8_u8(vorrq_u8(
                vshrq_n_u8(q1, 4),
                vandq_u8(vtstq_u8(qh1, vu2), v16),
            ));

            let va0 = vld1q_s8(ca);
            let va1 = vld1q_s8(ca.add(16));
            let va2 = vld1q_s8(ca.add(32));
            let va3 = vld1q_s8(ca.add(48));

            let mut acc_lo = vdupq_n_s32(0);
            acc_lo = vpadalq_s16(acc_lo, vmull_s8(vget_low_s8(lo0), vget_low_s8(va0)));
            acc_lo = vpadalq_s16(acc_lo, vmull_high_s8(lo0, va0));
            acc_lo = vpadalq_s16(acc_lo, vmull_s8(vget_low_s8(lo1), vget_low_s8(va1)));
            acc_lo = vpadalq_s16(acc_lo, vmull_high_s8(lo1, va1));

            let mut acc_hi = vdupq_n_s32(0);
            acc_hi = vpadalq_s16(acc_hi, vmull_s8(vget_low_s8(hi0), vget_low_s8(va2)));
            acc_hi = vpadalq_s16(acc_hi, vmull_high_s8(hi0, va2));
            acc_hi = vpadalq_s16(acc_hi, vmull_s8(vget_low_s8(hi1), vget_low_s8(va3)));
            acc_hi = vpadalq_s16(acc_hi, vmull_high_s8(hi1, va3));

            sumi_sc += (sc0 as i32) * vaddvq_s32(acc_lo) + (sc1 as i32) * vaddvq_s32(acc_hi);
            let bsum0 = a.bsums[4 * chunk] + a.bsums[4 * chunk + 1];
            let bsum1 = a.bsums[4 * chunk + 2] + a.bsums[4 * chunk + 3];
            sumi_m += (m0 as i32) * bsum0 + (m1 as i32) * bsum1;
        }
        sumf += d_w * a.d * (sumi_sc as f32) - dmin_w * a.d * (sumi_m as f32);
    }
    sumf
}

/// Quantized `Q6_K × Q8_K` dot product (`vdotq_s32` -> NEON -> AVX2 -> scalar fallback).
pub fn vec_dot_q6_k_q8_k(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q6_k_q8_k_dotprod(w_raw, act, cols) };
        }
        unsafe { vec_dot_q6_k_q8_k_neon(w_raw, act, cols) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { crate::kernels_x86::vec_dot_q6_k_q8_k_avx2(w_raw, act, cols) };
        }
        vec_dot_q6_k_q8_k_scalar(w_raw, act, cols)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    vec_dot_q6_k_q8_k_scalar(w_raw, act, cols)
}

/// Paired 2-row `Q6_K × Q8_K` dot product sharing activation loads across adjacent rows.
pub fn vec_dot2_q6_k_q8_k(
    w0: &[u8],
    w1: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 2] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot2_q6_k_q8_k_dotprod(w0, w1, act, cols) };
        }
    }
    [
        vec_dot_q6_k_q8_k(w0, act, cols),
        vec_dot_q6_k_q8_k(w1, act, cols),
    ]
}

/// 2-token batched `Q6_K × Q8_K` dot product amortizing weight unpacking across tokens.
pub fn vec_dot_q6_k_q8_k_m2(
    w_raw: &[u8],
    a0: &[Q8_KActivationBlock],
    a1: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 2] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q6_k_q8_k_mn_dotprod(w_raw, [a0, a1], cols) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { crate::kernels_x86::dot_q6_batch(w_raw, [a0, a1], cols) };
    }
    [
        vec_dot_q6_k_q8_k(w_raw, a0, cols),
        vec_dot_q6_k_q8_k(w_raw, a1, cols),
    ]
}

/// 4-token batched `Q6_K × Q8_K` dot product amortizing weight unpacking across tokens.
pub fn vec_dot_q6_k_q8_k_m4(
    w_raw: &[u8],
    a0: &[Q8_KActivationBlock],
    a1: &[Q8_KActivationBlock],
    a2: &[Q8_KActivationBlock],
    a3: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q6_k_q8_k_mn_dotprod(w_raw, [a0, a1, a2, a3], cols) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return unsafe { crate::kernels_x86::dot_q6_batch(w_raw, [a0, a1, a2, a3], cols) };
    }
    [
        vec_dot_q6_k_q8_k(w_raw, a0, cols),
        vec_dot_q6_k_q8_k(w_raw, a1, cols),
        vec_dot_q6_k_q8_k(w_raw, a2, cols),
        vec_dot_q6_k_q8_k(w_raw, a3, cols),
    ]
}

pub fn vec_dot_q6_k_q8_k_scalar(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    let nb = cols.div_ceil(256);
    let mut sumf = 0.0f32;
    for (b, a) in act.iter().enumerate().take(nb) {
        let blk = &w_raw[b * 210..(b + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d_w = f16_to_f32(read_u16(&blk[208..210]));
        let mut block_sumi = 0i32;

        for half in 0..2 {
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &scales[half * 8..(half + 1) * 8];
            let a_h = &a.qs[half * 128..(half + 1) * 128];
            for sub in 0..2 {
                let off = sub * 16;
                let (mut s0, mut s1, mut s2, mut s3) = (0i32, 0i32, 0i32, 0i32);
                for l in 0..16 {
                    let ql0 = ql_h[off + l];
                    let ql1 = ql_h[off + 32 + l];
                    let qhv = qh_h[off + l];
                    let q1 = (((ql0 & 0x0F) | ((qhv & 0x03) << 4)) as i32) - 32;
                    let q2 = (((ql1 & 0x0F) | (((qhv >> 2) & 0x03) << 4)) as i32) - 32;
                    let q3 = (((ql0 >> 4) | (((qhv >> 4) & 0x03) << 4)) as i32) - 32;
                    let q4 = (((ql1 >> 4) | (((qhv >> 6) & 0x03) << 4)) as i32) - 32;
                    s0 += q1 * (a_h[off + l] as i32);
                    s1 += q2 * (a_h[off + 32 + l] as i32);
                    s2 += q3 * (a_h[off + 64 + l] as i32);
                    s3 += q4 * (a_h[off + 96 + l] as i32);
                }
                block_sumi += (sc_h[sub] as i8 as i32) * s0
                    + (sc_h[sub + 2] as i8 as i32) * s1
                    + (sc_h[sub + 4] as i8 as i32) * s2
                    + (sc_h[sub + 6] as i8 as i32) * s3;
            }
        }
        sumf += d_w * a.d * (block_sumi as f32);
    }
    sumf
}

/// Paired 4-row `Q6_K × Q8_K` dot product sharing activation loads across 4 output rows.
pub fn vec_dot4_q6_k_q8_k(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot4_q6_k_q8_k_dotprod(w0, w1, w2, w3, act, cols) };
        }
    }
    let a = vec_dot2_q6_k_q8_k(w0, w1, act, cols);
    let b = vec_dot2_q6_k_q8_k(w2, w3, act, cols);
    [a[0], a[1], b[0], b[1]]
}

/// 8-token batched `Q6_K × Q8_K` dot product amortizing weight unpacking across 8 tokens.
pub fn vec_dot_q6_k_q8_k_m8(
    w_raw: &[u8],
    acts: [&[Q8_KActivationBlock]; 8],
    cols: usize,
) -> [f32; 8] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q6_k_q8_k_m8_dotprod(w_raw, acts, cols) };
        }
    }
    let lo = vec_dot_q6_k_q8_k_m4(w_raw, acts[0], acts[1], acts[2], acts[3], cols);
    let hi = vec_dot_q6_k_q8_k_m4(w_raw, acts[4], acts[5], acts[6], acts[7], cols);
    [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
}

// Each Q6_K group contains 16 unsigned weights with zero point 32.
// Pack 32 * sum(x) in the same order as the four DOTPROD reductions:
// first 128 columns even/odd, then second 128 columns even/odd.
// Each subtotal is at most 16 * 128 * 32, so i32 is required.
#[cfg(any(target_arch = "aarch64", test))]
#[repr(C, align(16))]
#[derive(Clone, Debug)]
struct Q6Centers([[i32; 4]; 4]);

#[cfg(any(target_arch = "aarch64", test))]
impl Q6Centers {
    fn new(a: &Q8_KActivationBlock) -> Self {
        Self(std::array::from_fn(|group| {
            let first = 8 * (group / 2) + group % 2;
            std::array::from_fn(|lane| a.bsums[first + 2 * lane] << 5)
        }))
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q6_k_q8_k_dotprod(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    q6_dotprod::<false>(w_raw, act, cols, &[])
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn q6_dotprod<const PREPARED: bool>(
    w_raw: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
    centers: &[Q6Centers],
) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mut sumf = 0.0f32;
    let mask0f = vdupq_n_u8(0x0F);
    let mask30 = vdupq_n_u8(0x30);

    for (b, (block, a)) in w_raw
        .as_chunks::<210>()
        .0
        .iter()
        .zip(act)
        .take(nb)
        .enumerate()
    {
        let blk_ptr = block.as_ptr();
        if b + 2 < w_raw.len() / 210 {
            prefetch_l1(w_raw.as_ptr().add((b + 2) * 210));
            prefetch_l1(w_raw.as_ptr().add((b + 2) * 210 + 64));
            prefetch_l1(w_raw.as_ptr().add((b + 2) * 210 + 128));
        }
        let qlp = blk_ptr;
        let qhp = blk_ptr.add(128);
        let scp = blk_ptr.add(192);
        let d_w = f16_one_to_f32_hw(blk_ptr.add(208));
        let mut total = vdupq_n_s32(0);
        // Deinterleave scales once for the two 16-value subgroups.
        let groups = vld2_s8(scp.cast());
        let even = vmovl_s8(groups.0);
        let odd = vmovl_s8(groups.1);

        // The standalone API can receive arbitrary activation blocks. Only
        // inference prepares a reusable correction table outside the row loop.
        let center = if PREPARED {
            0
        } else {
            // Q6_K unsigned values (0..63) fit signed i8 (<=127); subtract the
            // -32 zero-point once per superblock via precomputed activation bsums
            // instead of 16 vsubq_s8 instructions inside the inner loop.
            let bsp = a.bsums.as_ptr();
            let bsum_lo = vld2q_s32(bsp);
            let bsum_hi = vld2q_s32(bsp.add(8));
            let c_ev = vmlaq_s32(
                vmulq_s32(vmovl_s16(vget_low_s16(even)), bsum_lo.0),
                vmovl_s16(vget_high_s16(even)),
                bsum_hi.0,
            );
            let c_od = vmlaq_s32(
                vmulq_s32(vmovl_s16(vget_low_s16(odd)), bsum_lo.1),
                vmovl_s16(vget_high_s16(odd)),
                bsum_hi.1,
            );
            vaddvq_s32(vaddq_s32(c_ev, c_od)) << 5
        };

        for half in 0..2 {
            let ql_h = qlp.add(half * 64);
            let qh_h = qhp.add(half * 32);

            let a_h = a.qs.as_ptr().add(half * 128);

            for sub in 0..2 {
                let off = sub * 16;
                let [q1, q2, q3, q4] = unpack_q6_k_sub_unsigned(ql_h, qh_h, off, mask0f, mask30);
                let z = vdupq_n_s32(0);
                let s0 = vdotq_s32(z, q1, vld1q_s8(a_h.add(off)));
                let s1 = vdotq_s32(z, q2, vld1q_s8(a_h.add(off + 32)));
                let s2 = vdotq_s32(z, q3, vld1q_s8(a_h.add(off + 64)));
                let s3 = vdotq_s32(z, q4, vld1q_s8(a_h.add(off + 96)));

                let dots = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                // Fold the correction into the integer group dot before
                // multiplication, preserving the single f32 conversion per block.
                let dots = if PREPARED {
                    vsubq_s32(dots, vld1q_s32(centers[b].0[half * 2 + sub].as_ptr()))
                } else {
                    dots
                };
                let scales = if sub == 0 { even } else { odd };
                let group_scales = if half == 0 {
                    vget_low_s16(scales)
                } else {
                    vget_high_s16(scales)
                };
                total = vmlaq_s32(total, dots, vmovl_s16(group_scales));
            }
        }
        sumf += d_w * a.d * ((vaddvq_s32(total) - center) as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot2_q6_k_q8_k_dotprod(
    w0: &[u8],
    w1: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 2] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mut sum_v = vdupq_n_f32(0.0);
    let mask0f = vdupq_n_u8(0x0F);
    let mask30 = vdupq_n_u8(0x30);
    let z = vdupq_n_s32(0);
    let wp0 = w0.as_ptr();
    let wp1 = w1.as_ptr();

    for (b, a) in act.iter().enumerate().take(nb) {
        let boff = b * 210;
        let b0 = wp0.add(boff);
        let b1 = wp1.add(boff);
        if b + 2 < nb {
            prefetch_l1(b0.add(420));
            prefetch_l1(b1.add(420));
        }
        let bsub0 = q6_k_bsum_dot_vec(b0.add(192), a.bsums.as_ptr());
        let bsub1 = q6_k_bsum_dot_vec(b1.add(192), a.bsums.as_ptr());
        let mut tot0 = z;
        let mut tot1 = z;

        for half in 0..2 {
            let sc0 = vmovl_s8(vld1_s8(b0.add(192 + half * 8).cast()));
            let sc1 = vmovl_s8(vld1_s8(b1.add(192 + half * 8).cast()));
            let a_h = a.qs.as_ptr().add(half * 128);
            for sub in 0..2 {
                let off = sub * 16;
                let va0 = vld1q_s8(a_h.add(off));
                let va1 = vld1q_s8(a_h.add(off + 32));
                let va2 = vld1q_s8(a_h.add(off + 64));
                let va3 = vld1q_s8(a_h.add(off + 96));

                let dots0 = {
                    let [w0_1, w0_2, w0_3, w0_4] = unpack_q6_k_sub_unsigned(
                        b0.add(half * 64),
                        b0.add(128 + half * 32),
                        off,
                        mask0f,
                        mask30,
                    );
                    vpaddq_s32(
                        vpaddq_s32(vdotq_s32(z, w0_1, va0), vdotq_s32(z, w0_2, va1)),
                        vpaddq_s32(vdotq_s32(z, w0_3, va2), vdotq_s32(z, w0_4, va3)),
                    )
                };
                let dots1 = {
                    let [w1_1, w1_2, w1_3, w1_4] = unpack_q6_k_sub_unsigned(
                        b1.add(half * 64),
                        b1.add(128 + half * 32),
                        off,
                        mask0f,
                        mask30,
                    );
                    vpaddq_s32(
                        vpaddq_s32(vdotq_s32(z, w1_1, va0), vdotq_s32(z, w1_2, va1)),
                        vpaddq_s32(vdotq_s32(z, w1_3, va2), vdotq_s32(z, w1_4, va3)),
                    )
                };
                let gs0 = if sub == 0 {
                    vuzp1_s16(vget_low_s16(sc0), vget_high_s16(sc0))
                } else {
                    vuzp2_s16(vget_low_s16(sc0), vget_high_s16(sc0))
                };
                let gs1 = if sub == 0 {
                    vuzp1_s16(vget_low_s16(sc1), vget_high_s16(sc1))
                } else {
                    vuzp2_s16(vget_low_s16(sc1), vget_high_s16(sc1))
                };
                tot0 = vmlaq_s32(tot0, dots0, vmovl_s16(gs0));
                tot1 = vmlaq_s32(tot1, dots1, vmovl_s16(gs1));
            }
        }
        let net2 = vpaddq_s32(
            vpaddq_s32(vsubq_s32(tot0, bsub0), vsubq_s32(tot1, bsub1)),
            z,
        );
        let d_vec = f16_two_to_f32_hw(b0.add(208), b1.add(208));
        let scale = vmulq_f32(d_vec, vdupq_n_f32(a.d));
        let term = vmulq_f32(scale, vcvtq_f32_s32(net2));
        sum_v = vaddq_f32(sum_v, term);
    }
    [vgetq_lane_f32::<0>(sum_v), vgetq_lane_f32::<1>(sum_v)]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot4_q6_k_q8_k_dotprod(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    let a = vec_dot2_q6_k_q8_k_dotprod(w0, w1, act, cols);
    let b = vec_dot2_q6_k_q8_k_dotprod(w2, w3, act, cols);
    [a[0], a[1], b[0], b[1]]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q6_k_q8_k_mn_dotprod<const M: usize>(
    w_raw: &[u8],
    acts: [&[Q8_KActivationBlock]; M],
    cols: usize,
) -> [f32; M] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mut sumf = [0.0f32; M];
    let mask0f = vdupq_n_u8(0x0F);
    let mask30 = vdupq_n_u8(0x30);
    let wp = w_raw.as_ptr();

    for b in 0..nb {
        let blk_ptr = wp.add(b * 210);
        if b + 1 < nb {
            prefetch_l1(blk_ptr.add(210));
        }
        let d_w = f16_one_to_f32_hw(blk_ptr.add(208));
        let mut bsubs = [0i32; M];
        for t in 0..M {
            bsubs[t] = q6_k_bsum_dot(blk_ptr.add(192), acts[t][b].bsums.as_ptr());
        }
        let mut totals = [vdupq_n_s32(0); M];

        for half in 0..2 {
            let ql_h = blk_ptr.add(half * 64);
            let qh_h = blk_ptr.add(128 + half * 32);
            let scales = vmovl_s8(vld1_s8(blk_ptr.add(192 + half * 8).cast()));
            let gs0 = vmovl_s16(vuzp1_s16(vget_low_s16(scales), vget_high_s16(scales)));
            let gs1 = vmovl_s16(vuzp2_s16(vget_low_s16(scales), vget_high_s16(scales)));

            for sub in 0..2 {
                let off = sub * 16;
                let gs = if sub == 0 { gs0 } else { gs1 };
                let [q1, q2, q3, q4] = unpack_q6_k_sub_unsigned(ql_h, qh_h, off, mask0f, mask30);
                let z = vdupq_n_s32(0);
                for t in 0..M {
                    let a_h = acts[t][b].qs.as_ptr().add(half * 128 + off);
                    let s0 = vdotq_s32(z, q1, vld1q_s8(a_h));
                    let s1 = vdotq_s32(z, q2, vld1q_s8(a_h.add(32)));
                    let s2 = vdotq_s32(z, q3, vld1q_s8(a_h.add(64)));
                    let s3 = vdotq_s32(z, q4, vld1q_s8(a_h.add(96)));
                    let dots = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                    totals[t] = vmlaq_s32(totals[t], dots, gs);
                }
            }
        }
        for t in 0..M {
            sumf[t] += d_w * acts[t][b].d * ((vaddvq_s32(totals[t]) - bsubs[t]) as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q6_k_q8_k_m8_dotprod(
    w_raw: &[u8],
    acts: [&[Q8_KActivationBlock]; 8],
    cols: usize,
) -> [f32; 8] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mut sumf = [0.0f32; 8];
    let mask0f = vdupq_n_u8(0x0F);
    let mask30 = vdupq_n_u8(0x30);
    let wp = w_raw.as_ptr();

    for b in 0..nb {
        let blk_ptr = wp.add(b * 210);
        if b + 1 < nb {
            prefetch_l1(blk_ptr.add(210));
        }
        let d_w = f16_one_to_f32_hw(blk_ptr.add(208));
        let mut bsubs = [0i32; 8];
        for t in 0..8 {
            bsubs[t] = q6_k_bsum_dot(blk_ptr.add(192), acts[t][b].bsums.as_ptr());
        }
        let mut totals = [vdupq_n_s32(0); 8];

        for half in 0..2 {
            let ql_h = blk_ptr.add(half * 64);
            let qh_h = blk_ptr.add(128 + half * 32);
            let scales = vmovl_s8(vld1_s8(blk_ptr.add(192 + half * 8).cast()));
            let gs0 = vmovl_s16(vuzp1_s16(vget_low_s16(scales), vget_high_s16(scales)));
            let gs1 = vmovl_s16(vuzp2_s16(vget_low_s16(scales), vget_high_s16(scales)));

            for sub in 0..2 {
                let off = sub * 16;
                let gs = if sub == 0 { gs0 } else { gs1 };
                let [q1, q2, q3, q4] = unpack_q6_k_sub_unsigned(ql_h, qh_h, off, mask0f, mask30);
                let z = vdupq_n_s32(0);
                for t in 0..8 {
                    let a_h = acts[t][b].qs.as_ptr().add(half * 128 + off);
                    let s0 = vdotq_s32(z, q1, vld1q_s8(a_h));
                    let s1 = vdotq_s32(z, q2, vld1q_s8(a_h.add(32)));
                    let s2 = vdotq_s32(z, q3, vld1q_s8(a_h.add(64)));
                    let s3 = vdotq_s32(z, q4, vld1q_s8(a_h.add(96)));
                    let dots = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                    totals[t] = vmlaq_s32(totals[t], dots, gs);
                }
            }
        }
        for t in 0..8 {
            sumf[t] += d_w * acts[t][b].d * ((vaddvq_s32(totals[t]) - bsubs[t]) as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[cfg_attr(not(test), allow(dead_code))]
unsafe fn vec_dot_q6_k_q8_k_neon(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mut sumf = 0.0f32;
    let wp = w_raw.as_ptr();
    let mask0f = vdupq_n_u8(0x0F);
    let mask03 = vdupq_n_u8(0x03);
    let bias32 = vdupq_n_s8(32);

    let dot16 = |w: int8x16_t, a: int8x16_t| -> i32 {
        let mut acc = vpadalq_s16(vdupq_n_s32(0), vmull_s8(vget_low_s8(w), vget_low_s8(a)));
        acc = vpadalq_s16(acc, vmull_high_s8(w, a));
        vaddvq_s32(acc)
    };

    for (b, a) in act.iter().enumerate().take(nb) {
        let blk_ptr = wp.add(b * 210);
        let qlp = blk_ptr;
        let qhp = blk_ptr.add(128);
        let scp = blk_ptr.add(192);
        let d_w = f16_to_f32(read_u16(std::slice::from_raw_parts(blk_ptr.add(208), 2)));
        let mut block_sumi = 0i32;

        for half in 0..2 {
            let ql_h = qlp.add(half * 64);
            let qh_h = qhp.add(half * 32);
            let sc_h = scp.add(half * 8);
            let a_h = a.qs.as_ptr().add(half * 128);

            for sub in 0..2 {
                let off = sub * 16;
                let ql0 = vld1q_u8(ql_h.add(off));
                let ql1 = vld1q_u8(ql_h.add(off + 32));
                let qhv = vld1q_u8(qh_h.add(off));

                let h0 = vshlq_n_u8(vandq_u8(qhv, mask03), 4);
                let h1 = vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), mask03), 4);
                let h2 = vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), mask03), 4);
                let h3 = vshlq_n_u8(vshrq_n_u8(qhv, 6), 4);

                let q1 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask0f), h0)),
                    bias32,
                );
                let q2 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask0f), h1)),
                    bias32,
                );
                let q3 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), h2)),
                    bias32,
                );
                let q4 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), h3)),
                    bias32,
                );

                let s0 = dot16(q1, vld1q_s8(a_h.add(off)));
                let s1 = dot16(q2, vld1q_s8(a_h.add(off + 32)));
                let s2 = dot16(q3, vld1q_s8(a_h.add(off + 64)));
                let s3 = dot16(q4, vld1q_s8(a_h.add(off + 96)));

                block_sumi += (*sc_h.add(sub) as i8 as i32) * s0
                    + (*sc_h.add(sub + 2) as i8 as i32) * s1
                    + (*sc_h.add(sub + 4) as i8 as i32) * s2
                    + (*sc_h.add(sub + 6) as i8 as i32) * s3;
            }
        }
        sumf += d_w * a.d * (block_sumi as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[repr(align(16))]
#[derive(Debug, Clone)]
struct Q8KQuad {
    quants: [[i8; 16]; 64],
    sums: [[i32; 4]; 8],
    scales: [f32; 4],
}

#[cfg(target_arch = "aarch64")]
impl Default for Q8KQuad {
    fn default() -> Self {
        Self {
            quants: [[0; 16]; 64],
            sums: [[0; 4]; 8],
            scales: [0.0; 4],
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn pack_q8_k_activation_tiles(rows: &[Q8_KActivationBlock], stride: usize, tiles: &mut [Q8KQuad]) {
    for (group, tile) in tiles.chunks_exact_mut(stride).enumerate() {
        for (b, block) in tile.iter_mut().enumerate() {
            for row in 0..4 {
                let source = &rows[(group * 4 + row) * stride + b];
                block.scales[row] = source.d;
                for (j, packed) in block.quants.iter_mut().enumerate() {
                    packed[row * 4..row * 4 + 4].copy_from_slice(&source.qs[j * 4..j * 4 + 4]);
                }
                for (j, sums) in block.sums.iter_mut().enumerate() {
                    sums[row] = source.bsums[2 * j] + source.bsums[2 * j + 1];
                }
            }
        }
    }
}

/// Four prompt tokens share an unpacked weight block. Each SDOT lane accumulates one token.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn q5_k_prefill_quad<const TAIL: bool>(
    weights: &[u8],
    acts: &[Q8KQuad],
    tail: &[Q8_KActivationBlock],
) -> ([f32; 4], f32) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_s32(0);
    let mask0f = vdupq_n_u8(15);
    let v16 = vdupq_n_u8(16);
    let mut output = vdupq_n_f32(0.0);

    let mut extra = 0.0f32;
    for (index, (weights, act)) in weights.as_chunks::<176>().0.iter().zip(acts).enumerate() {
        let mut dots = [zero; 4];
        let ptr = weights.as_ptr();
        let (scales, minima) = decode_q5_k_scales_mins(ptr);
        let hi0 = vld1q_u8(ptr.add(16));
        let hi1 = vld1q_u8(ptr.add(32));
        let (d, dmin) = f16_pair_to_f32_hw(ptr);
        let ad = vld1q_f32(act.scales.as_ptr());
        let scale = vmulq_n_f32(ad, d);
        let mut correction = zero;

        macro_rules! half {
            ($start:expr, $a:expr, $b:expr) => {{
                let p = act.quants.as_ptr().add($start);
                let mut sum = zero;
                let mut second = zero;
                macro_rules! accumulate {
                    ($lane:literal) => {{
                        sum = vdotq_laneq_s32::<$lane>(sum, vld1q_s8(p.add($lane).cast()), $a);
                        second =
                            vdotq_laneq_s32::<$lane>(second, vld1q_s8(p.add(4 + $lane).cast()), $b);
                    }};
                }
                accumulate!(0);
                accumulate!(1);
                accumulate!(2);
                accumulate!(3);
                vaddq_s32(sum, second)
            }};
        }
        macro_rules! group {
            ($group:literal) => {{
                let [lo0, lo1, up0, up1] =
                    unpack_q5_k_group::<$group>(ptr.add(48 + 32 * $group), hi0, hi1, mask0f, v16);
                // A final unpaired row can reuse the unpacked weights.
                if TAIL {
                    let x = tail[index].qs.as_ptr().add(64 * $group);
                    let lo = vdotq_s32(vdotq_s32(zero, lo0, vld1q_s8(x)), lo1, vld1q_s8(x.add(16)));
                    let hi = vdotq_s32(
                        vdotq_s32(zero, up0, vld1q_s8(x.add(32))),
                        up1,
                        vld1q_s8(x.add(48)),
                    );
                    dots[$group] = vpaddq_s32(lo, hi);
                }
                let scaled = vmlaq_n_s32(
                    zero,
                    half!(16 * $group, lo0, lo1),
                    i32::from(vgetq_lane_s16::<{ 2 * $group }>(scales)),
                );
                let scaled = vmlaq_n_s32(
                    scaled,
                    half!(16 * $group + 8, up0, up1),
                    i32::from(vgetq_lane_s16::<{ 2 * $group + 1 }>(scales)),
                );
                output = vfmaq_f32(output, scale, vcvtq_f32_s32(scaled));
                correction = vmlaq_n_s32(
                    correction,
                    vld1q_s32(act.sums[2 * $group].as_ptr()),
                    i32::from(vgetq_lane_s16::<{ 2 * $group }>(minima)),
                );
                correction = vmlaq_n_s32(
                    correction,
                    vld1q_s32(act.sums[2 * $group + 1].as_ptr()),
                    i32::from(vgetq_lane_s16::<{ 2 * $group + 1 }>(minima)),
                );
            }};
        }
        group!(0);
        group!(1);
        group!(2);
        group!(3);
        if TAIL {
            let a = &tail[index];
            let x = a.bsums.as_ptr();
            let paired = vcombine_s16(
                vmovn_s32(vpaddq_s32(vld1q_s32(x), vld1q_s32(x.add(4)))),
                vmovn_s32(vpaddq_s32(vld1q_s32(x.add(8)), vld1q_s32(x.add(12)))),
            );
            let offset = vaddvq_s32(vmlal_high_s16(
                vmull_s16(vget_low_s16(minima), vget_low_s16(paired)),
                minima,
                paired,
            ));
            let groups = vcvtq_f32_s32(vpaddq_s32(
                vmulq_s32(
                    vpaddq_s32(dots[0], dots[1]),
                    vmovl_s16(vget_low_s16(scales)),
                ),
                vmulq_s32(vpaddq_s32(dots[2], dots[3]), vmovl_high_s16(scales)),
            ));
            let scale = d * a.d;
            extra = scale.mul_add(vgetq_lane_f32::<0>(groups), extra);
            extra = scale.mul_add(vgetq_lane_f32::<1>(groups), extra);
            extra = scale.mul_add(vgetq_lane_f32::<2>(groups), extra);
            extra = scale.mul_add(vgetq_lane_f32::<3>(groups), extra);
            extra = (-dmin * a.d).mul_add(offset as f32, extra);
        }
        output = vfmsq_f32(output, vmulq_n_f32(ad, dmin), vcvtq_f32_s32(correction));
    }
    let mut values = [0.0; 4];
    vst1q_f32(values.as_mut_ptr(), output);
    (values, extra)
}

/// Each SDOT lane corresponds to one prompt row. The signed Q6 values
/// and per-group scales are shared by all four rows.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn q6_k_prefill_quad<const TAIL: bool, const VERIFY: bool>(
    weights: &[u8],
    acts: &[Q8KQuad],
    tail: &[Q8_KActivationBlock],
) -> ([f32; 4], f32) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_s32(0);
    let mut output = vdupq_n_f32(0.0);
    let mut extra = 0.0;
    for (b_idx, (block, act)) in weights.as_chunks::<210>().0.iter().zip(acts).enumerate() {
        let w = block.as_ptr();
        let mut total = zero;
        let mut tail_dot = zero;
        for half in 0..2 {
            for sub in 0..2 {
                let values = unpack_q6_k_sub_unsigned(
                    w.add(64 * half),
                    w.add(128 + 32 * half),
                    16 * sub,
                    vdupq_n_u8(15),
                    vdupq_n_u8(48),
                );
                for (group, value) in values.into_iter().enumerate() {
                    let index = 8 * half + 2 * group + sub;
                    let q = vsubq_s8(value, vdupq_n_s8(32));
                    let x = act.quants.as_ptr().add(index * 4);
                    let a = vdotq_laneq_s32::<0>(zero, vld1q_s8(x.cast()), q);
                    let b = vdotq_laneq_s32::<1>(zero, vld1q_s8(x.add(1).cast()), q);
                    let a = vdotq_laneq_s32::<2>(a, vld1q_s8(x.add(2).cast()), q);
                    let b = vdotq_laneq_s32::<3>(b, vld1q_s8(x.add(3).cast()), q);
                    let scale = i32::from(block[192 + index] as i8);
                    if TAIL {
                        // Share the unpacked weights with an unpaired fifth token.
                        let data = tail[b_idx].qs.as_ptr().add(index * 16);
                        let dot = vdotq_s32(zero, q, vld1q_s8(data));
                        tail_dot = vmlaq_n_s32(tail_dot, dot, scale);
                    }
                    total = vmlaq_n_s32(total, vaddq_s32(a, b), scale);
                }
            }
        }
        let weight_scale = f16_one_to_f32_hw(w.add(208));
        if TAIL {
            // Match the single-token tail's two separate rounding steps.
            extra += weight_scale * tail[b_idx].d * (vaddvq_s32(tail_dot) as f32);
        }
        let d = vmulq_n_f32(vld1q_f32(act.scales.as_ptr()), weight_scale);
        // Prompt prefill uses FMA. Verification must round the product
        // before the addition, exactly as in single-token Q6_K decode.
        let dot = vcvtq_f32_s32(total);
        output = if VERIFY {
            vaddq_f32(output, vmulq_f32(d, dot))
        } else {
            vfmaq_f32(output, d, dot)
        };
    }
    let mut result = [0.0; 4];
    vst1q_f32(result.as_mut_ptr(), output);
    (result, extra)
}

/// Pre-allocated activation quantization scratch buffers reused across all layers per token.
#[derive(Debug, Default, Clone)]
pub struct ActivationScratch {
    pub q8_0: Vec<Q8_0ActivationBlock>,
    pub q8_k: Vec<Q8_KActivationBlock>,
    #[cfg(target_arch = "aarch64")]
    q8_k_quads: Vec<Q8KQuad>,
    #[cfg(target_arch = "aarch64")]
    pub(crate) verify_decode: bool,
    #[cfg(target_arch = "aarch64")]
    k_decode: Vec<KDecodeBlock>,
    #[cfg(target_arch = "aarch64")]
    q6_centers: Vec<Q6Centers>,
    #[cfg(target_arch = "x86_64")]
    matrix: Vec<crate::kernels_x86::MatrixBlock>,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    q8_0_bm: Vec<Q8_0ActivationBlock>,
    f32_stage: Vec<f32>,
}

/// Fused single-token activation producer consumed directly into L1-resident K-quant tiles.
#[derive(Clone, Copy)]
pub(crate) enum DecodeActivation<'a> {
    RmsNorm {
        x: &'a [f32],
        weight: &'a [f32],
        eps: f32,
    },
    SiluMul {
        gate: &'a [f32],
        up: &'a [f32],
    },
}

impl DecodeActivation<'_> {
    pub(crate) fn len(self) -> usize {
        match self {
            Self::RmsNorm { x, .. } => x.len(),
            Self::SiluMul { gate, .. } => gate.len(),
        }
    }

    pub(crate) fn stream_k_blocks(
        self,
        cols: usize,
        mut on_block: impl FnMut(usize, &[f32; 256]),
    ) -> Result<(), KernelError> {
        if self.len() < cols {
            return Err(KernelError::LengthMismatch {
                expected: cols,
                actual: self.len(),
            });
        }
        match self {
            Self::RmsNorm { x, weight, eps } => {
                crate::ops::rmsnorm_into_tiles(&x[..cols], &weight[..cols], eps, on_block)
            }
            Self::SiluMul { gate, up } => {
                crate::ops::silu_mul_into_tiles(&gate[..cols], &up[..cols], |b, t| on_block(b, t))
            }
        }
    }

    pub(crate) fn materialize_into(self, cols: usize, out: &mut [f32]) -> Result<(), KernelError> {
        if out.len() < cols {
            return Err(KernelError::LengthMismatch {
                expected: cols,
                actual: out.len(),
            });
        }
        match self {
            Self::RmsNorm { x, weight, eps } => {
                crate::ops::rmsnorm_into(&x[..cols], &weight[..cols], eps, &mut out[..cols])
            }
            Self::SiluMul { gate, up } => {
                if gate.len() < cols || up.len() < cols {
                    return Err(KernelError::LengthMismatch {
                        expected: cols,
                        actual: gate.len().min(up.len()),
                    });
                }
                let _prof = crate::stage_profile::guard(crate::stage_profile::Stage::SiluMul);
                crate::ops::silu_mul_ptr(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), cols);
                Ok(())
            }
        }
    }
}

impl ActivationScratch {
    /// Allocate activation quantization buffers sized for `max_batch` tokens and `max_cols` width.
    pub fn new(max_batch: usize, max_cols: usize) -> Self {
        let b = max_batch.max(1);
        let c = max_cols.max(32);
        Self {
            q8_0: vec![Q8_0ActivationBlock::default(); b * c.div_ceil(32)],
            q8_k: vec![Q8_KActivationBlock::default(); b * c.div_ceil(256)],
            #[cfg(target_arch = "aarch64")]
            q8_k_quads: Vec::new(),
            #[cfg(target_arch = "aarch64")]
            verify_decode: false,
            #[cfg(target_arch = "aarch64")]
            k_decode: Vec::new(),
            #[cfg(target_arch = "aarch64")]
            q6_centers: Vec::new(),
            #[cfg(target_arch = "x86_64")]
            matrix: Vec::new(),
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            q8_0_bm: Vec::new(),
            f32_stage: Vec::new(),
        }
    }
}

/// One matrix projection (`[rows, cols]`) sharing a common input tensor `[m_rows, cols]`.
pub struct FusedProjection<'a> {
    pub quant: QuantType,
    pub weights_raw: &'a [u8],
    pub packed_payload: Option<&'a [u8]>,
    pub packed_stride: usize,
    pub rows: usize,
    pub out_m: &'a mut [f32],
}

#[derive(Clone, Copy)]
struct FusedProjMeta {
    start_row: usize,
    end_row: usize,
    quant: QuantType,
    weights_addr: usize,
    row_bytes: usize,
    packed_addr: usize,
    packed_stride: usize,
    rows: usize,
    out_addr: usize,
}

fn validate_matrix_geometry(
    quant: QuantType,
    weights_raw: &[u8],
    rows: usize,
    cols: usize,
) -> Result<usize, KernelError> {
    let row_bytes = quant
        .tensor_nbytes(cols as u64)
        .ok_or(KernelError::UnsupportedQuant(quant))? as usize;
    let total_needed = row_bytes.saturating_mul(rows);
    if weights_raw.len() < total_needed {
        return Err(KernelError::InvalidRowGeometry {
            quant,
            cols,
            expected_min_bytes: total_needed,
            actual_bytes: weights_raw.len(),
        });
    }
    Ok(row_bytes)
}

/// Matrix-vector multiply (`M=1` decode) over row-major GGUF quantized weights `[rows, cols]`.
#[allow(clippy::too_many_arguments)]
pub fn quantized_gemv(
    quant: QuantType,
    weights_raw: &[u8],
    rows: usize,
    cols: usize,
    act_f32: &[f32],
    out: &mut [f32],
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
) -> Result<(), KernelError> {
    if act_f32.len() < cols {
        return Err(KernelError::LengthMismatch {
            expected: cols,
            actual: act_f32.len(),
        });
    }
    if out.len() < rows {
        return Err(KernelError::LengthMismatch {
            expected: rows,
            actual: out.len(),
        });
    }
    quantized_gemm(
        quant,
        weights_raw,
        rows,
        cols,
        &act_f32[..cols],
        1,
        &mut out[..rows],
        pool,
        core_weights,
    )
}

/// Matrix-matrix multiply (`M>=1` prefill/decode) over row-major GGUF weights `[rows, cols]`.
/// `act_f32_m` is `[m_rows, cols]`, `out_m` is `[m_rows, rows]`.
#[allow(clippy::too_many_arguments)]
pub fn quantized_gemm(
    quant: QuantType,
    weights_raw: &[u8],
    rows: usize,
    cols: usize,
    act_f32_m: &[f32],
    m_rows: usize,
    out_m: &mut [f32],
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
) -> Result<(), KernelError> {
    let mut scratch = ActivationScratch::default();
    let mut single = [FusedProjection {
        quant,
        weights_raw,
        packed_payload: None,
        packed_stride: 0,
        rows,
        out_m,
    }];
    quantized_gemm_batch_shared(
        act_f32_m,
        cols,
        m_rows,
        &mut single,
        &mut scratch,
        pool,
        core_weights,
    )
}

/// Execute 1..=8 linear projections sharing a common `[m_rows, cols]` input matrix in a single
/// quantized activation pass and a single `ClusterPool` synchronization barrier, with zero
/// heap allocations once `scratch` is sized.
#[allow(clippy::too_many_arguments)]
pub fn quantized_gemm_batch_shared(
    act_f32_m: &[f32],
    cols: usize,
    m_rows: usize,
    projections: &mut [FusedProjection<'_>],
    scratch: &mut ActivationScratch,
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
) -> Result<(), KernelError> {
    quantized_gemm_batch_inner(
        act_f32_m,
        None,
        cols,
        m_rows,
        projections,
        scratch,
        pool,
        core_weights,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn quantized_gemm_batch_decode_fused(
    fused_src: DecodeActivation<'_>,
    cols: usize,
    projections: &mut [FusedProjection<'_>],
    scratch: &mut ActivationScratch,
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
) -> Result<(), KernelError> {
    quantized_gemm_batch_inner(
        &[],
        Some(fused_src),
        cols,
        1,
        projections,
        scratch,
        pool,
        core_weights,
    )
}

#[allow(clippy::too_many_arguments)]
fn quantized_gemm_batch_inner(
    act_f32_m: &[f32],
    fused_src: Option<DecodeActivation<'_>>,
    cols: usize,
    m_rows: usize,
    projections: &mut [FusedProjection<'_>],
    scratch: &mut ActivationScratch,
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
) -> Result<(), KernelError> {
    if m_rows == 0 || projections.is_empty() {
        return Ok(());
    }
    if fused_src.is_none() && act_f32_m.len() < m_rows * cols {
        return Err(KernelError::LengthMismatch {
            expected: m_rows * cols,
            actual: act_f32_m.len(),
        });
    }
    if let Some(src) = fused_src {
        if m_rows != 1 || src.len() < cols {
            return Err(KernelError::LengthMismatch {
                expected: cols,
                actual: src.len(),
            });
        }
    }
    if projections.len() > 8 {
        return Err(KernelError::LengthMismatch {
            expected: 8,
            actual: projections.len(),
        });
    }

    let mut needs_q8_0 = false;
    let mut needs_q8_k = false;
    let mut needs_f32 = false;
    let mut total_rows = 0usize;
    let mut metas = [FusedProjMeta {
        start_row: 0,
        end_row: 0,
        quant: QuantType::F32,
        weights_addr: 0,
        row_bytes: 0,
        packed_addr: 0,
        packed_stride: 0,
        rows: 0,
        out_addr: 0,
    }; 8];

    for (idx, p) in projections.iter_mut().enumerate() {
        if p.rows == 0 {
            continue;
        }
        if p.out_m.len() < m_rows * p.rows {
            return Err(KernelError::LengthMismatch {
                expected: m_rows * p.rows,
                actual: p.out_m.len(),
            });
        }
        let row_bytes = validate_matrix_geometry(p.quant, p.weights_raw, p.rows, cols)?;
        if let Some(payload) = p.packed_payload {
            let needed = p.rows.saturating_mul(p.packed_stride);
            if crate::pack::packed_row_stride(p.quant, cols) != Some(p.packed_stride)
                || payload.len() < needed
            {
                return Err(KernelError::InvalidRowGeometry {
                    quant: p.quant,
                    cols,
                    expected_min_bytes: needed,
                    actual_bytes: payload.len(),
                });
            }
        }
        match p.quant {
            QuantType::Q4_0
            | QuantType::Q5_0
            | QuantType::Q5_1
            | QuantType::Q8_0
            | QuantType::IQ4_NL => needs_q8_0 = true,
            QuantType::Q2_K
            | QuantType::Q3_K
            | QuantType::Q4_K
            | QuantType::Q5_K
            | QuantType::Q6_K
            | QuantType::IQ4_XS
            | QuantType::IQ2_XS
            | QuantType::IQ2_S
            | QuantType::IQ3_XXS => needs_q8_k = true,
            other => {
                needs_f32 = true;
                if other != QuantType::F32 {
                    let mut probe = vec![0.0f32; cols];
                    dequantize_row_to_f32(other, &p.weights_raw[..row_bytes], cols, &mut probe)?;
                }
            }
        }
        metas[idx] = FusedProjMeta {
            start_row: total_rows,
            end_row: total_rows + p.rows,
            quant: p.quant,
            weights_addr: p.weights_raw.as_ptr() as usize,
            row_bytes,
            packed_addr: p.packed_payload.map_or(0, |b| b.as_ptr() as usize),
            packed_stride: p.packed_stride,
            rows: p.rows,
            out_addr: p.out_m.as_mut_ptr() as usize,
        };
        total_rows += p.rows;
    }

    if total_rows == 0 {
        return Ok(());
    }

    let narrow_k_quant_decode = pool.is_some_and(|p| p.narrow_k_quant_decode);
    #[cfg(target_arch = "aarch64")]
    let direct_q5 = m_rows == 1
        && cols > 0
        && cols.is_multiple_of(256)
        && narrow_k_quant_decode
        && std::arch::is_aarch64_feature_detected!("dotprod")
        && projections
            .iter()
            .all(|p| p.quant == QuantType::Q5_K && p.packed_payload.is_none());
    #[cfg(not(target_arch = "aarch64"))]
    let direct_q5 = false;
    #[cfg(target_arch = "x86_64")]
    let fused_k_matrix = needs_q8_k
        && crate::kernels_x86::has_avx2_fma()
        && std::arch::is_x86_feature_detected!("f16c")
        && pool.is_some_and(|p| p.is_inference())
        && cols > 0
        && cols.is_multiple_of(256)
        && !projections.iter().any(|p| {
            p.rows != 0
                && (p.packed_payload.is_some()
                    || !matches!(p.quant, QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K))
        });
    #[cfg(not(target_arch = "x86_64"))]
    let fused_k_matrix = false;

    let fast_fused_k =
        fused_src.is_some() && !needs_q8_0 && !needs_f32 && (direct_q5 || fused_k_matrix);
    let act_f32_m: &[f32] = if let Some(src) = fused_src.filter(|_| !fast_fused_k) {
        if scratch.f32_stage.len() < cols {
            scratch.f32_stage.resize(cols, 0.0);
        }
        src.materialize_into(cols, &mut scratch.f32_stage[..cols])?;
        &scratch.f32_stage[..cols]
    } else {
        act_f32_m
    };

    let stride_q8_0 = cols.div_ceil(32);
    let q8_prof = if needs_q8_0 || needs_q8_k {
        crate::stage_profile::guard(crate::stage_profile::Stage::Q8Quant)
    } else {
        None
    };
    #[cfg(target_arch = "x86_64")]
    let q8_0_bm_only = needs_q8_0
        && crate::kernels_x86::has_avx2_fma()
        && std::arch::is_x86_feature_detected!("f16c")
        && pool.is_some_and(|p| p.is_inference())
        && m_rows > 1
        && !projections.iter().any(|p| {
            p.rows != 0
                && (p.packed_payload.is_some()
                    || !matches!(p.quant, QuantType::Q5_0 | QuantType::Q5_1 | QuantType::Q8_0))
        });
    #[cfg(target_arch = "aarch64")]
    let q8_0_bm_only = needs_q8_0
        && std::arch::is_aarch64_feature_detected!("dotprod")
        && m_rows > 1
        && !projections
            .iter()
            .any(|p| p.rows != 0 && (p.packed_payload.is_some() || p.quant != QuantType::Q8_0));
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let q8_0_bm_only = false;

    if needs_q8_0 && !q8_0_bm_only {
        let needed = m_rows * stride_q8_0;
        if scratch.q8_0.len() < needed {
            scratch.q8_0.resize(needed, Q8_0ActivationBlock::default());
        }
        if m_rows >= 256 {
            if let Some(p) = pool.filter(|p| p.worker_count() > 1) {
                let act_addr = act_f32_m.as_ptr() as usize;
                let dst_addr = scratch.q8_0.as_mut_ptr() as usize;
                let uniform = [100u32; 64];
                let w = &uniform[..p.worker_count().clamp(1, 64)];
                p.execute_weighted(m_rows, w, |_, range| {
                    for m in range {
                        let s = unsafe {
                            std::slice::from_raw_parts((act_addr as *const f32).add(m * cols), cols)
                        };
                        let d = unsafe {
                            std::slice::from_raw_parts_mut(
                                (dst_addr as *mut Q8_0ActivationBlock).add(m * stride_q8_0),
                                stride_q8_0,
                            )
                        };
                        quantize_row_q8_0_into(s, d);
                    }
                });
            } else {
                for m in 0..m_rows {
                    quantize_row_q8_0_into(
                        &act_f32_m[m * cols..(m + 1) * cols],
                        &mut scratch.q8_0[m * stride_q8_0..(m + 1) * stride_q8_0],
                    );
                }
            }
        } else {
            for m in 0..m_rows {
                quantize_row_q8_0_into(
                    &act_f32_m[m * cols..(m + 1) * cols],
                    &mut scratch.q8_0[m * stride_q8_0..(m + 1) * stride_q8_0],
                );
            }
        }
    }

    let stride_q8_k = cols.div_ceil(256);
    if needs_q8_k && !direct_q5 && !fused_k_matrix {
        let needed = m_rows * stride_q8_k;
        if scratch.q8_k.len() < needed {
            scratch.q8_k.resize(needed, Q8_KActivationBlock::default());
        }
        if m_rows >= 256 {
            if let Some(p) = pool.filter(|p| p.worker_count() > 1) {
                let act_addr = act_f32_m.as_ptr() as usize;
                let dst_addr = scratch.q8_k.as_mut_ptr() as usize;
                let uniform = [100u32; 64];
                let w = &uniform[..p.worker_count().clamp(1, 64)];
                p.execute_weighted(m_rows, w, |_, range| {
                    for m in range {
                        let s = unsafe {
                            std::slice::from_raw_parts((act_addr as *const f32).add(m * cols), cols)
                        };
                        let d = unsafe {
                            std::slice::from_raw_parts_mut(
                                (dst_addr as *mut Q8_KActivationBlock).add(m * stride_q8_k),
                                stride_q8_k,
                            )
                        };
                        quantize_row_q8_k_into(s, d);
                    }
                });
            } else {
                for m in 0..m_rows {
                    quantize_row_q8_k_into(
                        &act_f32_m[m * cols..(m + 1) * cols],
                        &mut scratch.q8_k[m * stride_q8_k..(m + 1) * stride_q8_k],
                    );
                }
            }
        } else {
            for m in 0..m_rows {
                quantize_row_q8_k_into(
                    &act_f32_m[m * cols..(m + 1) * cols],
                    &mut scratch.q8_k[m * stride_q8_k..(m + 1) * stride_q8_k],
                );
            }
        }
    }
    drop(q8_prof);
    let _transpose_prof = crate::stage_profile::guard(crate::stage_profile::Stage::Q8Transpose);

    #[cfg(target_arch = "aarch64")]
    let verify_decode = scratch.verify_decode;
    #[cfg(target_arch = "aarch64")]
    let k_quads = if m_rows >= 4
        && projections.iter().any(|p| {
            matches!(p.quant, QuantType::Q5_K | QuantType::Q6_K) && p.packed_payload.is_none()
        })
        && std::arch::is_aarch64_feature_detected!("dotprod")
        && pool.is_some_and(|p| p.k_prefill_tiles)
    {
        let len = (m_rows / 4) * stride_q8_k;
        scratch.q8_k_quads.resize_with(len, Q8KQuad::default);
        pack_q8_k_activation_tiles(&scratch.q8_k, stride_q8_k, &mut scratch.q8_k_quads);
        Some(scratch.q8_k_quads.as_slice())
    } else {
        None
    };

    let proj_count = projections.len();
    let q8_0_slice = &scratch.q8_0;
    let q8_k_slice = &scratch.q8_k;

    // The Q5_K offset uses eight sums of 32 signed activations. Compute
    // them once per token, instead of reducing them in every weight row.
    #[cfg(target_arch = "aarch64")]
    if m_rows == 1
        && narrow_k_quant_decode
        && projections
            .iter()
            .any(|p| p.quant == QuantType::Q5_K && p.packed_payload.is_none())
    {
        if direct_q5 {
            if let Some(src) = fused_src.filter(|_| fast_fused_k) {
                prepare_k_decode_fused(src, cols, &mut scratch.k_decode, true)?;
            } else {
                prepare_k_decode::<true>(&act_f32_m[..cols], &mut scratch.k_decode);
            }
        } else {
            scratch.k_decode.clear();
            scratch
                .k_decode
                .extend(q8_k_slice[..stride_q8_k].iter().map(KDecodeBlock::from));
        }
    }
    #[cfg(target_arch = "aarch64")]
    let k_decode = scratch.k_decode.as_slice();
    #[cfg(target_arch = "aarch64")]
    let q6_centers = {
        if m_rows == 1
            && narrow_k_quant_decode
            && std::arch::is_aarch64_feature_detected!("dotprod")
            && projections
                .iter()
                .any(|p| p.rows > 0 && p.quant == QuantType::Q6_K && p.packed_payload.is_none())
        {
            // One 64-byte table per activation block, shared across the entire
            // down or vocabulary projection. Never expand the weight matrix.
            scratch.q6_centers.clear();
            scratch
                .q6_centers
                .extend(q8_k_slice[..stride_q8_k].iter().map(Q6Centers::new));
        }
        scratch.q6_centers.as_slice()
    };

    #[cfg(target_arch = "x86_64")]
    let use_k_simd = pool.is_some_and(|p| p.is_inference())
        && crate::kernels_x86::has_avx2_fma()
        && std::arch::is_x86_feature_detected!("f16c");
    #[cfg(target_arch = "x86_64")]
    let matrix = {
        if fused_k_matrix {
            let total = m_rows * stride_q8_k;
            scratch.matrix.resize_with(total, || {
                crate::kernels_x86::MatrixBlock::from(&Q8_KActivationBlock::default())
            });
            let mat_addr = scratch.matrix.as_mut_ptr() as usize;
            if let Some(src) = fused_src.filter(|_| fast_fused_k) {
                let _ = src.stream_k_blocks(cols, |b, tile| unsafe {
                    let dst = &mut *(mat_addr as *mut crate::kernels_x86::MatrixBlock).add(b);
                    crate::kernels_x86::quantize_matrix_block(tile, dst);
                });
            } else {
                let fill_k_bm = |m_range: std::ops::Range<usize>| {
                    for m in m_range {
                        let (blocks, _) = act_f32_m[m * cols..(m + 1) * cols].as_chunks::<256>();
                        for (b, src) in blocks.iter().enumerate() {
                            // Small tile kernels use token-major storage. Larger
                            // prompts share each weight block across adjacent tokens.
                            let index = if m_rows < 6 {
                                m * stride_q8_k + b
                            } else {
                                b * m_rows + m
                            };
                            // SAFETY: each worker owns disjoint tokens. Both layouts
                            // map (m,b) uniquely into total entries. AVX2 was checked.
                            unsafe {
                                let dst = &mut *(mat_addr as *mut crate::kernels_x86::MatrixBlock)
                                    .add(index);
                                crate::kernels_x86::quantize_matrix_block(src, dst);
                            }
                        }
                    }
                };
                // A separate worker barrier for every input conversion costs
                // more than serial packing on medium prompts. Reserve it for
                // large batches that also have enough activation blocks.
                if m_rows >= 256 && total >= 512 {
                    if let Some(p) = pool.filter(|p| p.worker_count() > 1) {
                        let uniform = [100u32; 64];
                        let w = &uniform[..p.worker_count().clamp(1, 64)];
                        p.execute_weighted(m_rows, w, |_, range| fill_k_bm(range));
                    } else {
                        fill_k_bm(0..m_rows);
                    }
                } else {
                    fill_k_bm(0..m_rows);
                }
            }
        } else if use_k_simd
            && projections.iter().any(|p| {
                p.rows != 0
                    && p.packed_payload.is_none()
                    && matches!(p.quant, QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K)
            })
        {
            scratch.matrix.clear();
            let total = m_rows * stride_q8_k;
            scratch.matrix.reserve(total);
            if m_rows >= 6 {
                // Block-major `(b, m)` layout makes 8-token prefill tiles contiguous.
                for b in 0..stride_q8_k {
                    for m in 0..m_rows {
                        scratch.matrix.push(crate::kernels_x86::MatrixBlock::from(
                            &q8_k_slice[m * stride_q8_k + b],
                        ));
                    }
                }
            } else {
                scratch.matrix.extend(
                    q8_k_slice[..total]
                        .iter()
                        .map(crate::kernels_x86::MatrixBlock::from),
                );
            }
        }
        scratch.matrix.as_slice()
    };
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let q8_0_bm = {
        #[cfg(target_arch = "aarch64")]
        let use_q8_0_bm_transpose = std::arch::is_aarch64_feature_detected!("dotprod")
            && m_rows > 1
            && projections
                .iter()
                .any(|p| p.rows != 0 && p.packed_payload.is_none() && p.quant == QuantType::Q8_0);
        #[cfg(target_arch = "x86_64")]
        let use_q8_0_bm_transpose = use_k_simd
            && m_rows > 1
            && projections.iter().any(|p| {
                p.rows != 0
                    && p.packed_payload.is_none()
                    && matches!(p.quant, QuantType::Q5_0 | QuantType::Q5_1 | QuantType::Q8_0)
            });

        if q8_0_bm_only {
            let total = m_rows * stride_q8_0;
            scratch
                .q8_0_bm
                .resize(total, Q8_0ActivationBlock::default());
            let act_addr = act_f32_m.as_ptr() as usize;
            let dst_addr = scratch.q8_0_bm.as_mut_ptr() as usize;
            let full_blocks = cols / 32;
            let has_tail = !cols.is_multiple_of(32);
            let fill_q80_bm = |m_range: std::ops::Range<usize>| {
                let mut blk = Q8_0ActivationBlock::default();
                for m in m_range {
                    let row_ptr = unsafe { (act_addr as *const f32).add(m * cols) };
                    for b in 0..full_blocks {
                        let s = unsafe { std::slice::from_raw_parts(row_ptr.add(b * 32), 32) };
                        quantize_row_q8_0_into(s, std::slice::from_mut(&mut blk));
                        unsafe {
                            *(dst_addr as *mut Q8_0ActivationBlock).add(b * m_rows + m) = blk;
                        }
                    }
                    if has_tail {
                        let tail_start = full_blocks * 32;
                        let s = unsafe {
                            std::slice::from_raw_parts(row_ptr.add(tail_start), cols - tail_start)
                        };
                        quantize_q8_0_scalar(s, std::slice::from_mut(&mut blk));
                        unsafe {
                            *(dst_addr as *mut Q8_0ActivationBlock).add(full_blocks * m_rows + m) =
                                blk;
                        }
                    }
                }
            };
            let q8_par_min = if cfg!(target_arch = "aarch64") {
                32
            } else {
                256
            };
            if m_rows >= q8_par_min {
                if let Some(p) = pool.filter(|p| p.worker_count() > 1) {
                    let uniform = [100u32; 64];
                    let w = &uniform[..p.worker_count().clamp(1, 64)];
                    p.execute_weighted(m_rows, w, |_, range| fill_q80_bm(range));
                } else {
                    fill_q80_bm(0..m_rows);
                }
            } else {
                fill_q80_bm(0..m_rows);
            }
            scratch.q8_0_bm.as_slice()
        } else if use_q8_0_bm_transpose {
            scratch.q8_0_bm.clear();
            let total = m_rows * stride_q8_0;
            scratch.q8_0_bm.reserve(total);
            for b in 0..stride_q8_0 {
                for m in 0..m_rows {
                    scratch.q8_0_bm.push(q8_0_slice[m * stride_q8_0 + b]);
                }
            }
            scratch.q8_0_bm.as_slice()
        } else {
            q8_0_slice
        }
    };
    drop(_transpose_prof);
    crate::stage_profile::record_workers_meta(pool.map_or(1, |p| p.worker_count()));
    let worker_fn = |row_range: std::ops::Range<usize>| {
        let _worker_prof = crate::stage_profile::guard(crate::stage_profile::Stage::GemmWorkerCpu);
        let mut dequant_scratch = if needs_f32 {
            vec![0.0f32; cols]
        } else {
            Vec::new()
        };
        let mut cur_idx = 0usize;
        let mut global_r = row_range.start;

        while global_r < row_range.end {
            while cur_idx + 1 < proj_count && global_r >= metas[cur_idx].end_row {
                cur_idx += 1;
            }
            let meta = metas[cur_idx];
            if meta.rows == 0 {
                global_r += 1;
                continue;
            }
            let r = global_r - meta.start_row;
            let out_ptr = meta.out_addr as *mut f32;

            if meta.packed_addr != 0 {
                let packed_ptr = meta.packed_addr as *const u8;
                // Only Q4_0 / Q4_K / Q5_K gain from 4-row packed batching; Q8_0 (2 streams/row) and
                // Q6_K (3 streams/row) saturate A78 L1/L2 prefetch queues cleanly at 1 row per step.
                if m_rows == 1
                    && matches!(
                        meta.quant,
                        QuantType::Q4_0 | QuantType::Q4_K | QuantType::Q5_K
                    )
                    && global_r + 4 <= row_range.end
                    && global_r + 4 <= meta.end_row
                {
                    let p_row0 = unsafe {
                        std::slice::from_raw_parts(
                            packed_ptr.add(r * meta.packed_stride),
                            meta.packed_stride,
                        )
                    };
                    let p_row1 = unsafe {
                        std::slice::from_raw_parts(
                            packed_ptr.add((r + 1) * meta.packed_stride),
                            meta.packed_stride,
                        )
                    };
                    let p_row2 = unsafe {
                        std::slice::from_raw_parts(
                            packed_ptr.add((r + 2) * meta.packed_stride),
                            meta.packed_stride,
                        )
                    };
                    let p_row3 = unsafe {
                        std::slice::from_raw_parts(
                            packed_ptr.add((r + 3) * meta.packed_stride),
                            meta.packed_stride,
                        )
                    };
                    let vals = match meta.quant {
                        QuantType::Q4_0 => crate::pack::vec_dot4_packed_q4_0(
                            p_row0,
                            p_row1,
                            p_row2,
                            p_row3,
                            &q8_0_slice[..stride_q8_0],
                            cols,
                        ),
                        QuantType::Q4_K => crate::pack::vec_dot4_packed_q4_k(
                            p_row0,
                            p_row1,
                            p_row2,
                            p_row3,
                            &q8_k_slice[..stride_q8_k],
                            cols,
                        ),
                        QuantType::Q5_K => crate::pack::vec_dot4_packed_q5_k(
                            p_row0,
                            p_row1,
                            p_row2,
                            p_row3,
                            &q8_k_slice[..stride_q8_k],
                            cols,
                        ),
                        _ => unreachable!(),
                    };
                    for (k, &v) in vals.iter().enumerate() {
                        unsafe { *out_ptr.add(r + k) = v };
                    }
                    global_r += 4;
                    continue;
                }
                let p_row = unsafe {
                    std::slice::from_raw_parts(
                        packed_ptr.add(r * meta.packed_stride),
                        meta.packed_stride,
                    )
                };
                match meta.quant {
                    QuantType::Q4_0 | QuantType::Q8_0 => {
                        for m in 0..m_rows {
                            let a_row = &q8_0_slice[m * stride_q8_0..(m + 1) * stride_q8_0];
                            let val = if meta.quant == QuantType::Q4_0 {
                                crate::pack::vec_dot_packed_q4_0(p_row, a_row, cols)
                            } else {
                                crate::pack::vec_dot_packed_q8_0(p_row, a_row, cols)
                            };
                            unsafe { *out_ptr.add(m * meta.rows + r) = val };
                        }
                    }
                    QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K => {
                        for m in 0..m_rows {
                            let a_row = &q8_k_slice[m * stride_q8_k..(m + 1) * stride_q8_k];
                            let val = match meta.quant {
                                QuantType::Q4_K => {
                                    crate::pack::vec_dot_packed_q4_k(p_row, a_row, cols)
                                }
                                QuantType::Q5_K => {
                                    crate::pack::vec_dot_packed_q5_k(p_row, a_row, cols)
                                }
                                QuantType::Q6_K => {
                                    crate::pack::vec_dot_packed_q6_k(p_row, a_row, cols)
                                }
                                _ => unreachable!(),
                            };
                            unsafe { *out_ptr.add(m * meta.rows + r) = val };
                        }
                    }
                    _ => {}
                }
                global_r += 1;
                continue;
            }

            let w_ptr = meta.weights_addr as *const u8;
            #[cfg(target_arch = "x86_64")]
            if use_k_simd
                && matches!(
                    meta.quant,
                    QuantType::Q5_0 | QuantType::Q5_1 | QuantType::Q8_0
                )
                && cols > 0
            {
                let remaining = meta.end_row.min(row_range.end) - global_r;
                unsafe {
                    let weights = std::slice::from_raw_parts(
                        w_ptr.add(r * meta.row_bytes),
                        remaining * meta.row_bytes,
                    );
                    let out_r = out_ptr.add(r);
                    match meta.quant {
                        QuantType::Q5_0 => crate::kernels_x86::project_q80_family::<
                            { crate::kernels_x86::Q80_FMT_Q5_0 },
                        >(
                            weights, q8_0_bm, cols, m_rows, out_r, meta.rows
                        ),
                        QuantType::Q5_1 => crate::kernels_x86::project_q80_family::<
                            { crate::kernels_x86::Q80_FMT_Q5_1 },
                        >(
                            weights, q8_0_bm, cols, m_rows, out_r, meta.rows
                        ),
                        _ => crate::kernels_x86::project_q80_family::<
                            { crate::kernels_x86::Q80_FMT_Q8_0 },
                        >(
                            weights, q8_0_bm, cols, m_rows, out_r, meta.rows
                        ),
                    }
                }
                global_r += remaining;
                continue;
            }
            #[cfg(target_arch = "aarch64")]
            if m_rows > 1
                && meta.quant == QuantType::Q8_0
                && cols > 0
                && std::arch::is_aarch64_feature_detected!("dotprod")
            {
                let remaining = meta.end_row.min(row_range.end) - global_r;
                unsafe {
                    let weights = std::slice::from_raw_parts(
                        w_ptr.add(r * meta.row_bytes),
                        remaining * meta.row_bytes,
                    );
                    prefill_q8_0_dotprod(weights, q8_0_bm, cols, m_rows, out_ptr.add(r), meta.rows);
                }
                global_r += remaining;
                continue;
            }
            #[cfg(target_arch = "x86_64")]
            if use_k_simd
                && matches!(
                    meta.quant,
                    QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K
                )
                && cols > 0
            {
                let remaining = meta.end_row.min(row_range.end) - global_r;
                // All shape checks precede worker dispatch. Each worker writes
                // only its assigned contiguous strip, with one output stride per token.
                unsafe {
                    let weights = std::slice::from_raw_parts(
                        w_ptr.add(r * meta.row_bytes),
                        remaining * meta.row_bytes,
                    );
                    match meta.quant {
                        QuantType::Q4_K => crate::kernels_x86::project_k_fmt::<4>(
                            weights,
                            matrix,
                            cols,
                            m_rows,
                            out_ptr.add(r),
                            meta.rows,
                        ),
                        QuantType::Q5_K => crate::kernels_x86::project_k_fmt::<5>(
                            weights,
                            matrix,
                            cols,
                            m_rows,
                            out_ptr.add(r),
                            meta.rows,
                        ),
                        _ => crate::kernels_x86::project_k_fmt::<6>(
                            weights,
                            matrix,
                            cols,
                            m_rows,
                            out_ptr.add(r),
                            meta.rows,
                        ),
                    }
                }
                global_r += remaining;
                continue;
            }
            // Reuse one activation tile across a small group of weight rows
            // before advancing through long prompts. Both inputs stay close
            // to L1 size for common projections. Handle tails in the same run.
            #[cfg(target_arch = "aarch64")]
            if let Some(quads) =
                k_quads.filter(|_| matches!(meta.quant, QuantType::Q5_K | QuantType::Q6_K))
            {
                let count = (meta.end_row.min(row_range.end) - global_r).min(8);
                // The projection sizes and DOTPROD support were checked before
                // dispatch. Workers own disjoint rows in every output token.
                unsafe {
                    let weights = std::slice::from_raw_parts(
                        w_ptr.add(r * meta.row_bytes),
                        count * meta.row_bytes,
                    );
                    let mut m = 0;
                    for quad in quads.chunks_exact(stride_q8_k) {
                        let with_tail = m_rows - m == 5;

                        for (j, row) in weights.chunks_exact(meta.row_bytes).enumerate() {
                            let is_q5 = meta.quant == QuantType::Q5_K;
                            let values = if with_tail {
                                let tail =
                                    &q8_k_slice[(m + 4) * stride_q8_k..(m + 5) * stride_q8_k];
                                let (values, last) = if is_q5 {
                                    q5_k_prefill_quad::<true>(row, quad, tail)
                                } else {
                                    q6_k_prefill_quad::<true, false>(row, quad, tail)
                                };
                                *out_ptr.add((m + 4) * meta.rows + r + j) = last;
                                values
                            } else if is_q5 {
                                q5_k_prefill_quad::<false>(row, quad, &[]).0
                            } else if verify_decode {
                                q6_k_prefill_quad::<false, true>(row, quad, &[]).0
                            } else {
                                q6_k_prefill_quad::<false, false>(row, quad, &[]).0
                            };
                            for (i, value) in values.into_iter().enumerate() {
                                *out_ptr.add((m + i) * meta.rows + r + j) = value;
                            }
                        }
                        m += if with_tail { 5 } else { 4 };
                    }
                    for token in m..m_rows {
                        let act = &q8_k_slice[token * stride_q8_k..(token + 1) * stride_q8_k];
                        for (j, row) in weights.chunks_exact(meta.row_bytes).enumerate() {
                            *out_ptr.add(token * meta.rows + r + j) =
                                if meta.quant == QuantType::Q5_K {
                                    vec_dot_q5_k_q8_k_dotprod::<true>(row, act, cols)
                                } else {
                                    vec_dot_q6_k_q8_k_dotprod(row, act, cols)
                                };
                        }
                    }
                }
                global_r += count;
                continue;
            }
            // Dispatch once per contiguous run instead of rechecking the format
            // and CPU features for every row of a large quantized projection.
            #[cfg(target_arch = "aarch64")]
            if m_rows == 1
                && narrow_k_quant_decode
                && matches!(meta.quant, QuantType::Q5_K | QuantType::Q6_K)
                && std::arch::is_aarch64_feature_detected!("dotprod")
            {
                let count = meta.end_row.min(row_range.end) - global_r;
                // All matrix sizes were checked above. The worker owns these output rows.
                unsafe {
                    let src = std::slice::from_raw_parts(
                        w_ptr.add(r * meta.row_bytes),
                        count * meta.row_bytes,
                    );
                    let dst = std::slice::from_raw_parts_mut(out_ptr.add(r), count);
                    // Pass the remaining contiguous strip so lookahead can
                    // cross row boundaries. Both dot kernels consume exactly
                    // ceil(cols / 256) blocks, even when more are accessible.
                    if meta.quant == QuantType::Q5_K {
                        let (pairs, tail) = dst.as_chunks_mut::<2>();
                        for (index, y) in pairs.iter_mut().enumerate() {
                            let row = &src[2 * index * meta.row_bytes..];
                            *y = vec_dot2_q5_k_q8_k_dotprod::<true>(
                                row,
                                &row[meta.row_bytes..],
                                k_decode,
                                cols,
                            );
                        }
                        if let [y] = tail {
                            *y = vec_dot_q5_k_q8_k_dotprod::<true>(
                                &src[2 * pairs.len() * meta.row_bytes..],
                                k_decode,
                                cols,
                            );
                        }
                    } else {
                        let act = &q8_k_slice[..stride_q8_k];
                        for (index, y) in dst.iter_mut().enumerate() {
                            *y = q6_dotprod::<true>(
                                &src[index * meta.row_bytes..],
                                act,
                                cols,
                                q6_centers,
                            );
                        }
                    }
                }
                global_r += count;
                continue;
            }
            let w_row = unsafe {
                std::slice::from_raw_parts(w_ptr.add(r * meta.row_bytes), meta.row_bytes)
            };
            let fast_quant = matches!(
                meta.quant,
                QuantType::Q4_0
                    | QuantType::Q5_0
                    | QuantType::Q5_1
                    | QuantType::Q8_0
                    | QuantType::Q2_K
                    | QuantType::Q3_K
                    | QuantType::Q4_K
                    | QuantType::Q5_K
                    | QuantType::Q6_K
                    | QuantType::IQ4_NL
                    | QuantType::IQ4_XS
                    | QuantType::IQ2_XS
                    | QuantType::IQ2_S
                    | QuantType::IQ3_XXS
            );
            if m_rows == 1
                && fast_quant
                && !(narrow_k_quant_decode
                    && matches!(meta.quant, QuantType::Q5_K | QuantType::Q6_K))
                && global_r + 4 <= row_range.end
                && global_r + 4 <= meta.end_row
            {
                let w_row1 = unsafe {
                    std::slice::from_raw_parts(w_ptr.add((r + 1) * meta.row_bytes), meta.row_bytes)
                };
                let w_row2 = unsafe {
                    std::slice::from_raw_parts(w_ptr.add((r + 2) * meta.row_bytes), meta.row_bytes)
                };
                let w_row3 = unsafe {
                    std::slice::from_raw_parts(w_ptr.add((r + 3) * meta.row_bytes), meta.row_bytes)
                };
                let vals = match meta.quant {
                    QuantType::Q4_0 => vec_dot4_q4_0_q8_0(
                        w_row,
                        w_row1,
                        w_row2,
                        w_row3,
                        &q8_0_slice[..stride_q8_0],
                        cols,
                    ),
                    QuantType::Q5_0 => crate::kernels_iq::vec_dot4_q5_0_q8_0(
                        w_row,
                        w_row1,
                        w_row2,
                        w_row3,
                        &q8_0_slice[..stride_q8_0],
                        cols,
                    ),
                    QuantType::Q5_1 => crate::kernels_iq::vec_dot4_q5_1_q8_0(
                        w_row,
                        w_row1,
                        w_row2,
                        w_row3,
                        &q8_0_slice[..stride_q8_0],
                        cols,
                    ),
                    QuantType::Q8_0 => vec_dot4_q8_0_q8_0(
                        w_row,
                        w_row1,
                        w_row2,
                        w_row3,
                        &q8_0_slice[..stride_q8_0],
                        cols,
                    ),
                    QuantType::IQ4_NL => crate::kernels_iq::vec_dot4_iq4_nl_q8_0(
                        w_row,
                        w_row1,
                        w_row2,
                        w_row3,
                        &q8_0_slice[..stride_q8_0],
                        cols,
                    ),
                    QuantType::Q2_K => crate::kernels_iq::vec_dot4_q2_k_q8_k(
                        w_row,
                        w_row1,
                        w_row2,
                        w_row3,
                        &q8_k_slice[..stride_q8_k],
                        cols,
                    ),
                    QuantType::Q3_K => crate::kernels_iq::vec_dot4_q3_k_q8_k(
                        w_row,
                        w_row1,
                        w_row2,
                        w_row3,
                        &q8_k_slice[..stride_q8_k],
                        cols,
                    ),
                    QuantType::Q4_K => vec_dot4_q4_k_q8_k(
                        w_row,
                        w_row1,
                        w_row2,
                        w_row3,
                        &q8_k_slice[..stride_q8_k],
                        cols,
                    ),
                    QuantType::Q5_K => vec_dot4_q5_k_q8_k(
                        w_row,
                        w_row1,
                        w_row2,
                        w_row3,
                        &q8_k_slice[..stride_q8_k],
                        cols,
                    ),
                    QuantType::Q6_K => vec_dot4_q6_k_q8_k(
                        w_row,
                        w_row1,
                        w_row2,
                        w_row3,
                        &q8_k_slice[..stride_q8_k],
                        cols,
                    ),
                    QuantType::IQ4_XS => crate::kernels_iq::vec_dot4_iq4_xs_q8_k(
                        w_row,
                        w_row1,
                        w_row2,
                        w_row3,
                        &q8_k_slice[..stride_q8_k],
                        cols,
                    ),
                    QuantType::IQ2_XS => crate::kernels_iq23::vec_dot4_iq2_xs_q8_k(
                        w_row,
                        w_row1,
                        w_row2,
                        w_row3,
                        &q8_k_slice[..stride_q8_k],
                        cols,
                    ),
                    QuantType::IQ2_S => crate::kernels_iq23::vec_dot4_iq2_s_q8_k(
                        w_row,
                        w_row1,
                        w_row2,
                        w_row3,
                        &q8_k_slice[..stride_q8_k],
                        cols,
                    ),
                    QuantType::IQ3_XXS => crate::kernels_iq23::vec_dot4_iq3_xxs_q8_k(
                        w_row,
                        w_row1,
                        w_row2,
                        w_row3,
                        &q8_k_slice[..stride_q8_k],
                        cols,
                    ),
                    _ => unreachable!(),
                };
                for (k, &v) in vals.iter().enumerate() {
                    unsafe { *out_ptr.add(r + k) = v };
                }
                global_r += 4;
                continue;
            }
            if m_rows == 1
                && fast_quant
                && (!narrow_k_quant_decode
                    || (meta.quant != QuantType::Q5_K
                        && (meta.quant != QuantType::Q6_K || meta.rows < 16_384)))
                && global_r + 1 < row_range.end
                && global_r + 1 < meta.end_row
            {
                let w_row1 = unsafe {
                    std::slice::from_raw_parts(w_ptr.add((r + 1) * meta.row_bytes), meta.row_bytes)
                };
                let vals = match meta.quant {
                    QuantType::Q4_0 => {
                        vec_dot2_q4_0_q8_0(w_row, w_row1, &q8_0_slice[..stride_q8_0], cols)
                    }
                    QuantType::Q5_0 => crate::kernels_iq::vec_dot2_q5_0_q8_0(
                        w_row,
                        w_row1,
                        &q8_0_slice[..stride_q8_0],
                        cols,
                    ),
                    QuantType::Q5_1 => crate::kernels_iq::vec_dot2_q5_1_q8_0(
                        w_row,
                        w_row1,
                        &q8_0_slice[..stride_q8_0],
                        cols,
                    ),
                    QuantType::Q8_0 => {
                        vec_dot2_q8_0_q8_0(w_row, w_row1, &q8_0_slice[..stride_q8_0], cols)
                    }
                    QuantType::IQ4_NL => crate::kernels_iq::vec_dot2_iq4_nl_q8_0(
                        w_row,
                        w_row1,
                        &q8_0_slice[..stride_q8_0],
                        cols,
                    ),
                    QuantType::Q2_K => crate::kernels_iq::vec_dot2_q2_k_q8_k(
                        w_row,
                        w_row1,
                        &q8_k_slice[..stride_q8_k],
                        cols,
                    ),
                    QuantType::Q3_K => crate::kernels_iq::vec_dot2_q3_k_q8_k(
                        w_row,
                        w_row1,
                        &q8_k_slice[..stride_q8_k],
                        cols,
                    ),
                    QuantType::Q4_K => {
                        vec_dot2_q4_k_q8_k(w_row, w_row1, &q8_k_slice[..stride_q8_k], cols)
                    }
                    QuantType::Q5_K => {
                        vec_dot2_q5_k_q8_k(w_row, w_row1, &q8_k_slice[..stride_q8_k], cols)
                    }
                    QuantType::Q6_K => {
                        vec_dot2_q6_k_q8_k(w_row, w_row1, &q8_k_slice[..stride_q8_k], cols)
                    }
                    QuantType::IQ4_XS => crate::kernels_iq::vec_dot2_iq4_xs_q8_k(
                        w_row,
                        w_row1,
                        &q8_k_slice[..stride_q8_k],
                        cols,
                    ),
                    QuantType::IQ2_XS => crate::kernels_iq23::vec_dot2_iq2_xs_q8_k(
                        w_row,
                        w_row1,
                        &q8_k_slice[..stride_q8_k],
                        cols,
                    ),
                    QuantType::IQ2_S => crate::kernels_iq23::vec_dot2_iq2_s_q8_k(
                        w_row,
                        w_row1,
                        &q8_k_slice[..stride_q8_k],
                        cols,
                    ),
                    QuantType::IQ3_XXS => crate::kernels_iq23::vec_dot2_iq3_xxs_q8_k(
                        w_row,
                        w_row1,
                        &q8_k_slice[..stride_q8_k],
                        cols,
                    ),
                    _ => unreachable!(),
                };
                unsafe {
                    *out_ptr.add(r) = vals[0];
                    *out_ptr.add(r + 1) = vals[1];
                }
                global_r += 2;
                continue;
            }

            match meta.quant {
                QuantType::Q4_0
                | QuantType::Q5_0
                | QuantType::Q5_1
                | QuantType::Q8_0
                | QuantType::IQ4_NL => {
                    let mut m = 0usize;
                    while m + 8 <= m_rows {
                        let acts = [
                            &q8_0_slice[m * stride_q8_0..(m + 1) * stride_q8_0],
                            &q8_0_slice[(m + 1) * stride_q8_0..(m + 2) * stride_q8_0],
                            &q8_0_slice[(m + 2) * stride_q8_0..(m + 3) * stride_q8_0],
                            &q8_0_slice[(m + 3) * stride_q8_0..(m + 4) * stride_q8_0],
                            &q8_0_slice[(m + 4) * stride_q8_0..(m + 5) * stride_q8_0],
                            &q8_0_slice[(m + 5) * stride_q8_0..(m + 6) * stride_q8_0],
                            &q8_0_slice[(m + 6) * stride_q8_0..(m + 7) * stride_q8_0],
                            &q8_0_slice[(m + 7) * stride_q8_0..(m + 8) * stride_q8_0],
                        ];
                        let vals = match meta.quant {
                            QuantType::Q4_0 => vec_dot_q4_0_q8_0_m8(w_row, acts, cols),
                            QuantType::Q5_0 => {
                                crate::kernels_iq::vec_dot_q5_0_q8_0_m8(w_row, acts, cols)
                            }
                            QuantType::Q5_1 => {
                                crate::kernels_iq::vec_dot_q5_1_q8_0_m8(w_row, acts, cols)
                            }
                            QuantType::Q8_0 => vec_dot_q8_0_q8_0_m8(w_row, acts, cols),
                            QuantType::IQ4_NL => {
                                crate::kernels_iq::vec_dot_iq4_nl_q8_0_m8(w_row, acts, cols)
                            }
                            _ => unreachable!(),
                        };
                        for (k, &v) in vals.iter().enumerate() {
                            unsafe { *out_ptr.add((m + k) * meta.rows + r) = v };
                        }
                        m += 8;
                    }
                    while m + 4 <= m_rows {
                        let a0 = &q8_0_slice[m * stride_q8_0..(m + 1) * stride_q8_0];
                        let a1 = &q8_0_slice[(m + 1) * stride_q8_0..(m + 2) * stride_q8_0];
                        let a2 = &q8_0_slice[(m + 2) * stride_q8_0..(m + 3) * stride_q8_0];
                        let a3 = &q8_0_slice[(m + 3) * stride_q8_0..(m + 4) * stride_q8_0];
                        let vals = match meta.quant {
                            QuantType::Q4_0 => vec_dot_q4_0_q8_0_m4(w_row, a0, a1, a2, a3, cols),
                            QuantType::Q5_0 => {
                                crate::kernels_iq::vec_dot_q5_0_q8_0_m4(w_row, a0, a1, a2, a3, cols)
                            }
                            QuantType::Q5_1 => {
                                crate::kernels_iq::vec_dot_q5_1_q8_0_m4(w_row, a0, a1, a2, a3, cols)
                            }
                            QuantType::Q8_0 => vec_dot_q8_0_q8_0_m4(w_row, a0, a1, a2, a3, cols),
                            QuantType::IQ4_NL => crate::kernels_iq::vec_dot_iq4_nl_q8_0_m4(
                                w_row, a0, a1, a2, a3, cols,
                            ),
                            _ => unreachable!(),
                        };
                        for (k, &v) in vals.iter().enumerate() {
                            unsafe { *out_ptr.add((m + k) * meta.rows + r) = v };
                        }
                        m += 4;
                    }
                    while m + 2 <= m_rows {
                        let a0 = &q8_0_slice[m * stride_q8_0..(m + 1) * stride_q8_0];
                        let a1 = &q8_0_slice[(m + 1) * stride_q8_0..(m + 2) * stride_q8_0];
                        let vals = match meta.quant {
                            QuantType::Q4_0 => vec_dot_q4_0_q8_0_m2(w_row, a0, a1, cols),
                            QuantType::Q5_0 => {
                                crate::kernels_iq::vec_dot_q5_0_q8_0_m2(w_row, a0, a1, cols)
                            }
                            QuantType::Q5_1 => {
                                crate::kernels_iq::vec_dot_q5_1_q8_0_m2(w_row, a0, a1, cols)
                            }
                            QuantType::Q8_0 => vec_dot_q8_0_q8_0_m2(w_row, a0, a1, cols),
                            QuantType::IQ4_NL => {
                                crate::kernels_iq::vec_dot_iq4_nl_q8_0_m2(w_row, a0, a1, cols)
                            }
                            _ => unreachable!(),
                        };
                        for (k, &v) in vals.iter().enumerate() {
                            unsafe { *out_ptr.add((m + k) * meta.rows + r) = v };
                        }
                        m += 2;
                    }
                    while m < m_rows {
                        let a_row = &q8_0_slice[m * stride_q8_0..(m + 1) * stride_q8_0];
                        let val = match meta.quant {
                            QuantType::Q4_0 => vec_dot_q4_0_q8_0(w_row, a_row, cols),
                            QuantType::Q5_0 => {
                                crate::kernels_iq::vec_dot_q5_0_q8_0(w_row, a_row, cols)
                            }
                            QuantType::Q5_1 => {
                                crate::kernels_iq::vec_dot_q5_1_q8_0(w_row, a_row, cols)
                            }
                            QuantType::Q8_0 => vec_dot_q8_0_q8_0(w_row, a_row, cols),
                            QuantType::IQ4_NL => {
                                crate::kernels_iq::vec_dot_iq4_nl_q8_0(w_row, a_row, cols)
                            }
                            _ => unreachable!(),
                        };
                        unsafe { *out_ptr.add(m * meta.rows + r) = val };
                        m += 1;
                    }
                }
                QuantType::Q2_K
                | QuantType::Q3_K
                | QuantType::Q4_K
                | QuantType::Q5_K
                | QuantType::Q6_K
                | QuantType::IQ4_XS
                | QuantType::IQ2_XS
                | QuantType::IQ2_S
                | QuantType::IQ3_XXS => {
                    let mut m = 0usize;
                    while m + 8 <= m_rows {
                        let acts = [
                            &q8_k_slice[m * stride_q8_k..(m + 1) * stride_q8_k],
                            &q8_k_slice[(m + 1) * stride_q8_k..(m + 2) * stride_q8_k],
                            &q8_k_slice[(m + 2) * stride_q8_k..(m + 3) * stride_q8_k],
                            &q8_k_slice[(m + 3) * stride_q8_k..(m + 4) * stride_q8_k],
                            &q8_k_slice[(m + 4) * stride_q8_k..(m + 5) * stride_q8_k],
                            &q8_k_slice[(m + 5) * stride_q8_k..(m + 6) * stride_q8_k],
                            &q8_k_slice[(m + 6) * stride_q8_k..(m + 7) * stride_q8_k],
                            &q8_k_slice[(m + 7) * stride_q8_k..(m + 8) * stride_q8_k],
                        ];
                        let vals = match meta.quant {
                            QuantType::Q2_K => {
                                crate::kernels_iq::vec_dot_q2_k_q8_k_m8(w_row, acts, cols)
                            }
                            QuantType::Q3_K => {
                                crate::kernels_iq::vec_dot_q3_k_q8_k_m8(w_row, acts, cols)
                            }
                            QuantType::Q4_K => vec_dot_q4_k_q8_k_m8(w_row, acts, cols),
                            QuantType::Q5_K => vec_dot_q5_k_q8_k_m8(w_row, acts, cols),
                            QuantType::Q6_K => vec_dot_q6_k_q8_k_m8(w_row, acts, cols),
                            QuantType::IQ4_XS => {
                                crate::kernels_iq::vec_dot_iq4_xs_q8_k_m8(w_row, acts, cols)
                            }
                            QuantType::IQ2_XS => {
                                crate::kernels_iq23::vec_dot_iq2_xs_q8_k_m8(w_row, acts, cols)
                            }
                            QuantType::IQ2_S => {
                                crate::kernels_iq23::vec_dot_iq2_s_q8_k_m8(w_row, acts, cols)
                            }
                            QuantType::IQ3_XXS => {
                                crate::kernels_iq23::vec_dot_iq3_xxs_q8_k_m8(w_row, acts, cols)
                            }
                            _ => unreachable!(),
                        };
                        for (k, &v) in vals.iter().enumerate() {
                            unsafe { *out_ptr.add((m + k) * meta.rows + r) = v };
                        }
                        m += 8;
                    }
                    while m + 4 <= m_rows {
                        let a0 = &q8_k_slice[m * stride_q8_k..(m + 1) * stride_q8_k];
                        let a1 = &q8_k_slice[(m + 1) * stride_q8_k..(m + 2) * stride_q8_k];
                        let a2 = &q8_k_slice[(m + 2) * stride_q8_k..(m + 3) * stride_q8_k];
                        let a3 = &q8_k_slice[(m + 3) * stride_q8_k..(m + 4) * stride_q8_k];
                        let vals = match meta.quant {
                            QuantType::Q2_K => {
                                crate::kernels_iq::vec_dot_q2_k_q8_k_m4(w_row, a0, a1, a2, a3, cols)
                            }
                            QuantType::Q3_K => {
                                crate::kernels_iq::vec_dot_q3_k_q8_k_m4(w_row, a0, a1, a2, a3, cols)
                            }
                            QuantType::Q4_K => vec_dot_q4_k_q8_k_m4(w_row, a0, a1, a2, a3, cols),
                            QuantType::Q5_K => vec_dot_q5_k_q8_k_m4(w_row, a0, a1, a2, a3, cols),
                            QuantType::Q6_K => vec_dot_q6_k_q8_k_m4(w_row, a0, a1, a2, a3, cols),
                            QuantType::IQ4_XS => crate::kernels_iq::vec_dot_iq4_xs_q8_k_m4(
                                w_row, a0, a1, a2, a3, cols,
                            ),
                            QuantType::IQ2_XS => crate::kernels_iq23::vec_dot_iq2_xs_q8_k_m4(
                                w_row, a0, a1, a2, a3, cols,
                            ),
                            QuantType::IQ2_S => crate::kernels_iq23::vec_dot_iq2_s_q8_k_m4(
                                w_row, a0, a1, a2, a3, cols,
                            ),
                            QuantType::IQ3_XXS => crate::kernels_iq23::vec_dot_iq3_xxs_q8_k_m4(
                                w_row, a0, a1, a2, a3, cols,
                            ),
                            _ => unreachable!(),
                        };
                        for (k, &v) in vals.iter().enumerate() {
                            unsafe { *out_ptr.add((m + k) * meta.rows + r) = v };
                        }
                        m += 4;
                    }
                    while m + 2 <= m_rows {
                        let a0 = &q8_k_slice[m * stride_q8_k..(m + 1) * stride_q8_k];
                        let a1 = &q8_k_slice[(m + 1) * stride_q8_k..(m + 2) * stride_q8_k];
                        let vals = match meta.quant {
                            QuantType::Q2_K => {
                                crate::kernels_iq::vec_dot_q2_k_q8_k_m2(w_row, a0, a1, cols)
                            }
                            QuantType::Q3_K => {
                                crate::kernels_iq::vec_dot_q3_k_q8_k_m2(w_row, a0, a1, cols)
                            }
                            QuantType::Q4_K => vec_dot_q4_k_q8_k_m2(w_row, a0, a1, cols),
                            QuantType::Q5_K => vec_dot_q5_k_q8_k_m2(w_row, a0, a1, cols),
                            QuantType::Q6_K => vec_dot_q6_k_q8_k_m2(w_row, a0, a1, cols),
                            QuantType::IQ4_XS => {
                                crate::kernels_iq::vec_dot_iq4_xs_q8_k_m2(w_row, a0, a1, cols)
                            }
                            QuantType::IQ2_XS => {
                                crate::kernels_iq23::vec_dot_iq2_xs_q8_k_m2(w_row, a0, a1, cols)
                            }
                            QuantType::IQ2_S => {
                                crate::kernels_iq23::vec_dot_iq2_s_q8_k_m2(w_row, a0, a1, cols)
                            }
                            QuantType::IQ3_XXS => {
                                crate::kernels_iq23::vec_dot_iq3_xxs_q8_k_m2(w_row, a0, a1, cols)
                            }
                            _ => unreachable!(),
                        };
                        for (k, &v) in vals.iter().enumerate() {
                            unsafe { *out_ptr.add((m + k) * meta.rows + r) = v };
                        }
                        m += 2;
                    }
                    while m < m_rows {
                        let a_row = &q8_k_slice[m * stride_q8_k..(m + 1) * stride_q8_k];
                        let val = match meta.quant {
                            QuantType::Q2_K => {
                                crate::kernels_iq::vec_dot_q2_k_q8_k(w_row, a_row, cols)
                            }
                            QuantType::Q3_K => {
                                crate::kernels_iq::vec_dot_q3_k_q8_k(w_row, a_row, cols)
                            }
                            QuantType::Q4_K => vec_dot_q4_k_q8_k(w_row, a_row, cols),
                            #[cfg(target_arch = "aarch64")]
                            QuantType::Q5_K
                                if narrow_k_quant_decode
                                    && std::arch::is_aarch64_feature_detected!("dotprod") =>
                            unsafe { vec_dot_q5_k_q8_k_dotprod::<true>(w_row, a_row, cols) },
                            QuantType::Q5_K => vec_dot_q5_k_q8_k(w_row, a_row, cols),
                            QuantType::Q6_K => vec_dot_q6_k_q8_k(w_row, a_row, cols),
                            QuantType::IQ4_XS => {
                                crate::kernels_iq::vec_dot_iq4_xs_q8_k(w_row, a_row, cols)
                            }
                            QuantType::IQ2_XS => {
                                crate::kernels_iq23::vec_dot_iq2_xs_q8_k(w_row, a_row, cols)
                            }
                            QuantType::IQ2_S => {
                                crate::kernels_iq23::vec_dot_iq2_s_q8_k(w_row, a_row, cols)
                            }
                            QuantType::IQ3_XXS => {
                                crate::kernels_iq23::vec_dot_iq3_xxs_q8_k(w_row, a_row, cols)
                            }
                            _ => unreachable!(),
                        };
                        unsafe { *out_ptr.add(m * meta.rows + r) = val };
                        m += 1;
                    }
                }
                other => {
                    let _ = dequantize_row_to_f32(other, w_row, cols, &mut dequant_scratch);
                    let mut m = 0usize;
                    while m + 4 <= m_rows {
                        let vals = crate::bench::f32_dot_row_4m(
                            &act_f32_m[m * cols..(m + 1) * cols],
                            &act_f32_m[(m + 1) * cols..(m + 2) * cols],
                            &act_f32_m[(m + 2) * cols..(m + 3) * cols],
                            &act_f32_m[(m + 3) * cols..(m + 4) * cols],
                            &dequant_scratch,
                        );
                        for (k, &v) in vals.iter().enumerate() {
                            unsafe { *out_ptr.add((m + k) * meta.rows + r) = v };
                        }
                        m += 4;
                    }
                    while m < m_rows {
                        let val =
                            f32_dot_row(&dequant_scratch, &act_f32_m[m * cols..(m + 1) * cols]);
                        unsafe { *out_ptr.add(m * meta.rows + r) = val };
                        m += 1;
                    }
                }
            }
            global_r += 1;
        }
    };

    if let Some(p) = pool {
        let uniform = [100u32; 64];
        let w = core_weights.unwrap_or(&uniform[..p.worker_count().min(64)]);
        // Small strips let the other workers finish a large projection if
        // a worker is preempted. Keep prompt tiles on contiguous
        // weighted ranges to preserve cache locality.
        #[cfg(target_arch = "x86_64")]
        if use_k_simd
            && total_rows >= 512
            && p.worker_count() > 2
            && projections.iter().all(|p| {
                p.packed_payload.is_none()
                    && matches!(
                        p.quant,
                        QuantType::Q4_K
                            | QuantType::Q5_K
                            | QuantType::Q6_K
                            | QuantType::Q5_0
                            | QuantType::Q5_1
                            | QuantType::Q8_0
                    )
            })
        {
            #[cfg(target_os = "windows")]
            if m_rows == 1
                && projections
                    .iter()
                    .all(|p| matches!(p.quant, QuantType::Q5_K | QuantType::Q6_K))
            {
                p.execute_k_decode(total_rows, |_, r| worker_fn(r));
                return Ok(());
            }
            // Windows SMT workers share an L1. Keep eight-row VNNI tiles
            // intact while shortening tail work on a preempted sibling.
            let align = if m_rows == 1 || (cfg!(windows) && m_rows >= 32) {
                16
            } else {
                32
            };
            p.execute_dynamic_aligned(total_rows, align, |_, r| worker_fn(r));
            return Ok(());
        }
        if p.worker_count() > 2 && p.narrow_k_quant_decode {
            let align = if m_rows > 1
                && !projections
                    .iter()
                    .any(|p| matches!(p.quant, QuantType::Q5_K | QuantType::Q6_K))
            {
                16
            } else {
                4
            };
            p.execute_dynamic_aligned(total_rows, align, |_, r| worker_fn(r));
        } else {
            p.execute_weighted(total_rows, w, |_idx, range| worker_fn(range));
        }
    } else {
        worker_fn(0..total_rows);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q6_centers_match_signed_dot_for_extremes_and_lane_order() {
        for seed in 0..33 {
            let mut a = Q8_KActivationBlock::default();
            for (i, v) in a.qs.iter_mut().enumerate() {
                *v = match seed {
                    0 => -128,
                    1 => 127,
                    _ => (i * 29 + seed * 17) as i8,
                };
                a.bsums[i / 16] += i32::from(*v);
            }
            let centers = Q6Centers::new(&a);
            let mut expected = 0i64;
            let mut actual = 0i32;
            for (group, values) in a.qs.as_chunks::<16>().0.iter().enumerate() {
                let scale = i32::from((group * 47 + seed * 3) as i8);
                let mut dot = 0i32;
                for (lane, &value) in values.iter().enumerate() {
                    let i = group * 16 + lane;
                    let weight = ((i * 13 + seed * 7) % 64) as i32;
                    let x = i32::from(value);
                    dot += weight * x;
                    expected += i64::from((weight - 32) * x * scale);
                }
                let offset = centers.0[(group / 8) * 2 + group % 2][(group % 8) / 2];
                assert_eq!(offset, 32 * a.bsums[group]);
                actual += (dot - offset) * scale;
            }
            assert_eq!(i64::from(actual), expected);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn decode_lookahead_never_includes_the_next_weight_row() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        for blocks in [1, 2, 4, 6, 35] {
            let cols = blocks * 256;
            let values: Vec<_> = (0..cols * 3)
                .map(|j| ((j * 19 + j / 89) % 271) as f32 * 0.011 - 1.3)
                .collect();
            let mut act = vec![Q8_KActivationBlock::default(); blocks];
            quantize_row_q8_k_into(&values[..cols], &mut act);
            let short: Vec<_> = act.iter().map(KDecodeBlock::from).collect();
            let q5 = quantize_row_to_gguf_q5_k(&values);
            let centers: Vec<_> = act.iter().map(Q6Centers::new).collect();
            let q6 = quantize_row_to_gguf_q6_k(&values);
            for row in 0..3 {
                let f = &q5[row * blocks * 176..];
                let g = &q6[row * blocks * 210..];
                // SAFETY: DOTPROD is present and both slices have a full row.
                unsafe {
                    if row < 2 {
                        let next = &f[blocks * 176..];
                        let pair = vec_dot2_q5_k_q8_k_dotprod::<true>(f, next, &short, cols);
                        assert_eq!(
                            pair.map(f32::to_bits),
                            [f, next]
                                .map(|w| vec_dot_q5_k_q8_k_dotprod::<true>(w, &short, cols)
                                    .to_bits())
                        );
                    }
                    assert_eq!(
                        vec_dot_q5_k_q8_k_dotprod::<true>(f, &short, cols),
                        vec_dot_q5_k_q8_k_dotprod::<true>(&f[..blocks * 176], &short, cols)
                    );
                    assert_eq!(
                        q6_dotprod::<true>(g, &act, cols, &centers).to_bits(),
                        vec_dot_q6_k_q8_k_dotprod(g, &act, cols).to_bits()
                    );
                    assert_eq!(
                        vec_dot_q6_k_q8_k_dotprod(g, &act, cols),
                        vec_dot_q6_k_q8_k_dotprod(&g[..blocks * 210], &act, cols)
                    );
                }
            }
        }
    }

    #[test]
    fn k_quantization_matches_scalar_across_full_and_partial_blocks() {
        let mut x: Vec<f32> = (0..1811)
            .map(|i| ((i * 31 + i / 23) % 1009) as f32 * 0.0007 - 0.35)
            .collect();
        x[256..512].fill(0.0);
        x[768..1024].fill(f32::from_bits(1));
        let mut expected = vec![Q8_KActivationBlock::default(); x.len().div_ceil(256)];
        let mut actual = expected.clone();
        quantize_k_scalar(&x, &mut expected);
        quantize_row_q8_k_into(&x, &mut actual);
        for (a, b) in actual.iter().zip(expected) {
            assert_eq!(a.qs, b.qs);
            assert_eq!(a.bsums, b.bsums);
            assert_eq!(a.d, b.d);
        }
    }

    #[test]
    fn q8_k_rounds_midpoints_to_even_in_full_and_tail_blocks() {
        let mut src = vec![0.0; 261];
        for start in [0, 256] {
            src[start..start + 5].copy_from_slice(&[127.0, 0.5, 1.5, -2.5, -3.5]);
        }
        let mut blocks = vec![Q8_KActivationBlock::default(); 2];
        quantize_row_q8_k_into(&src, &mut blocks);
        for block in blocks {
            assert_eq!(&block.qs[..5], &[127, 0, 2, -2, -4]);
            assert_eq!(block.bsums[0], 123);
            assert_eq!(block.d, 1.0);
        }
    }

    #[test]
    fn q8_0_rounds_midpoints_to_even_in_full_and_tail_blocks() {
        let mut src = vec![0.0; 37];
        for start in [0, 32] {
            src[start..start + 5].copy_from_slice(&[127.0, 0.5, 1.5, -2.5, -3.5]);
        }
        let mut blocks = vec![Q8_0ActivationBlock::default(); 2];
        quantize_row_q8_0_into(&src, &mut blocks);
        for block in blocks {
            assert_eq!(&block.qs[..5], &[127, 0, 2, -2, -4]);
            assert_eq!(block.bsum, 123);
            assert_eq!(block.d, 1.0);
        }
    }

    #[test]
    fn q8_0_bm_prefill_matches_scalar_across_shapes() {
        let mk = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|j| ((j * 19 + seed + j / 37) % 127) as f32 * 0.015 - 0.95)
                .collect()
        };
        for cols in [64usize, 896, 2080] {
            for rows in [3usize, 7, 17] {
                let weights: Vec<u8> = mk(cols * rows, 17)
                    .chunks_exact(cols)
                    .flat_map(quantize_row_to_gguf_q8_0)
                    .collect();
                for m_rows in [2usize, 4, 5, 16] {
                    let act = mk(cols * m_rows, 31);
                    let mut out_pool = vec![f32::NAN; rows * m_rows];
                    let mut out_scalar = vec![0.0f32; rows * m_rows];
                    let pool = ClusterPool::for_inference(&[0, 1], false, false);
                    quantized_gemm(
                        QuantType::Q8_0,
                        &weights,
                        rows,
                        cols,
                        &act,
                        m_rows,
                        &mut out_pool,
                        Some(&pool),
                        None,
                    )
                    .unwrap();
                    let stride = cols.div_ceil(32);
                    let row_bytes = stride * 34;
                    let mut a8 = vec![Q8_0ActivationBlock::default(); stride];
                    for m in 0..m_rows {
                        quantize_row_q8_0_into(&act[m * cols..(m + 1) * cols], &mut a8);
                        for r in 0..rows {
                            out_scalar[m * rows + r] = vec_dot_q8_0_q8_0_scalar(
                                &weights[r * row_bytes..(r + 1) * row_bytes],
                                &a8,
                                cols,
                            );
                        }
                    }
                    for (idx, (&got, &want)) in out_pool.iter().zip(&out_scalar).enumerate() {
                        assert!(
                            (got - want).abs() < 2e-2,
                            "Q8_0 prefill cols={cols} rows={rows} m_rows={m_rows} idx={idx}: got={got} want={want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn half_subnormals_round_at_midpoints() {
        let unit = 2f32.powi(-24);
        for (x, bits) in [(0.5, 0), (0.75, 1), (1.5, 2), (2.5, 2), (1023.5, 1024)] {
            assert_eq!(f32_to_f16(x * unit), bits);
            assert_eq!(f32_to_f16(-x * unit), bits | 0x8000);
        }
    }

    #[test]
    fn f16_roundtrip_preserves_normals_negatives_and_zero() {
        for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.03125, -42.5, 123.75] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!(
                (v - back).abs() <= v.abs() * 1e-3 + 1e-4,
                "v={v} back={back}"
            );
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn k_quant_dotprod_matches_scalar_for_independent_scales_and_high_bits() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let mut seed = 0x9ec3_7a5bu32;
        let mut byte = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        };
        for blocks in [1, 2, 6] {
            let cols = blocks * 256;
            let mut weights = vec![0; blocks * 176];
            for (i, block) in weights.as_chunks_mut::<176>().0.iter_mut().enumerate() {
                let scales = [0x0001u16, 0x3210, 0x8003];
                block[..2].copy_from_slice(&scales[i % 3].to_le_bytes());
                block[2..4].copy_from_slice(&scales[(i + 1) % 3].to_le_bytes());
                block[4..].fill_with(&mut byte);
            }
            let inputs: Vec<_> = (0..cols).map(|_| f32::from(byte()) - 127.0).collect();
            let mut act = vec![Q8_KActivationBlock::default(); blocks];
            quantize_row_q8_k_into(&inputs, &mut act);
            let expected = vec_dot_q5_k_q8_k_scalar(&weights, &act, cols);
            assert_eq!(vec_dot_q5_k_q8_k(&weights, &act, cols), expected);
            assert_eq!(
                vec_dot2_q5_k_q8_k(&weights, &weights, &act, cols),
                [expected, expected]
            );
            assert_eq!(
                vec_dot_q5_k_q8_k_m4(&weights, &act, &act, &act, &act, cols),
                [expected; 4]
            );
            let mut q6 = vec![0; blocks * 210];
            for (i, block) in q6.as_chunks_mut::<210>().0.iter_mut().enumerate() {
                block[..208].fill_with(&mut byte);
                block[208..].copy_from_slice(&[0x0001u16, 0x3210, 0x8003][i % 3].to_le_bytes());
            }
            let expected_q6 = vec_dot_q6_k_q8_k_scalar(&q6, &act, cols);
            assert_eq!(vec_dot_q6_k_q8_k(&q6, &act, cols), expected_q6);
            assert_eq!(
                vec_dot2_q6_k_q8_k(&q6, &q6, &act, cols),
                [expected_q6, expected_q6]
            );
            assert_eq!(
                vec_dot_q6_k_q8_k_m4(&q6, &act, &act, &act, &act, cols),
                [expected_q6; 4]
            );
        }
    }

    #[test]
    fn fast_quant_kernels_match_scalar_and_fp32_reference_bounds() {
        let cols = 512usize;
        let rows = 8usize;
        let mut weights_f32 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                weights_f32[r * cols + c] = (((r * 37 + c * 13) % 200) as f32 - 100.0) * 0.015;
            }
        }
        let act: Vec<f32> = (0..cols)
            .map(|c| (((c * 29) % 160) as f32 - 80.0) * 0.02)
            .collect();

        let mut fp32_ref = vec![0.0f32; rows];
        for r in 0..rows {
            fp32_ref[r] = f32_dot_row(&weights_f32[r * cols..(r + 1) * cols], &act);
        }

        type QuantRowEncoder = fn(&[f32]) -> Vec<u8>;
        let cases: Vec<(QuantType, f64, QuantRowEncoder)> = vec![
            (QuantType::Q8_0, 0.9999, quantize_row_to_gguf_q8_0),
            (QuantType::Q4_0, 0.990, quantize_row_to_gguf_q4_0),
            (QuantType::Q4_K, 0.990, quantize_row_to_gguf_q4_k),
            (QuantType::Q5_K, 0.997, quantize_row_to_gguf_q5_k),
            (QuantType::Q6_K, 0.999, quantize_row_to_gguf_q6_k),
        ];

        for (qtype, min_cos, enc) in cases {
            let mut raw = Vec::new();
            let mut dequant_ref = vec![0.0f32; rows];
            let mut deq_buf = vec![0.0f32; cols];
            for r in 0..rows {
                let row_bytes = enc(&weights_f32[r * cols..(r + 1) * cols]);
                dequantize_row_to_f32(qtype, &row_bytes, cols, &mut deq_buf)
                    .expect("dequantize should succeed");
                dequant_ref[r] = f32_dot_row(&deq_buf, &act);
                raw.extend_from_slice(&row_bytes);
            }

            let mut out = vec![0.0f32; rows];
            quantized_gemv(qtype, &raw, rows, cols, &act, &mut out, None, None)
                .expect("quantized_gemv should succeed");

            let vs_fp32 = compute_parity_stats(&fp32_ref, &out);
            assert!(
                vs_fp32.cosine_similarity >= min_cos,
                "{:?} vs FP32 cosine too low: {}",
                qtype,
                vs_fp32.cosine_similarity
            );

            let vs_dequant = compute_parity_stats(&dequant_ref, &out);
            assert!(
                vs_dequant.cosine_similarity >= 0.999,
                "{:?} kernel vs dequantized reference cosine too low: {}",
                qtype,
                vs_dequant.cosine_similarity
            );

            // Also test multi-row M=4 GEMM through ClusterPool on Q4_K / Q8_0 / Q4_0.
            let pool = ClusterPool::new(&[0, 1]);
            let mut act_m = Vec::with_capacity(4 * cols);
            for _ in 0..4 {
                act_m.extend_from_slice(&act);
            }
            let mut gemm_out = vec![0.0f32; 4 * rows];
            quantized_gemm(
                qtype,
                &raw,
                rows,
                cols,
                &act_m,
                4,
                &mut gemm_out,
                Some(&pool),
                Some(&[60, 40]),
            )
            .expect("quantized_gemm should succeed");
            for m in 0..4 {
                assert_eq!(&gemm_out[m * rows..(m + 1) * rows], &out[..rows]);
            }
        }
    }

    #[test]
    fn f32_preallocation_fallback_q2k_q3k_q8k_f16_bf16_dequantize() {
        // Test Q2_K / Q3_K / Q8_K / F16 / BF16 / Q4_1 / Q5_0 / Q5_1 decoders never panic and satisfy bounds.
        let mut f16_raw = Vec::new();
        let mut bf16_raw = Vec::new();
        let vals = [1.5f32, -2.25, 0.0, 7.5];
        for &v in &vals {
            f16_raw.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            let bfbits = (v.to_bits() >> 16) as u16;
            bf16_raw.extend_from_slice(&bfbits.to_le_bytes());
        }
        let mut out = [0.0f32; 4];
        dequantize_row_to_f32(QuantType::F16, &f16_raw, 4, &mut out).unwrap();
        assert_eq!(out, vals);
        dequantize_row_to_f32(QuantType::BF16, &bf16_raw, 4, &mut out).unwrap();
        assert_eq!(out, vals);

        let mut big_out = [0.0f32; 256];
        for q in [
            QuantType::Q4_1,
            QuantType::Q5_0,
            QuantType::Q5_1,
            QuantType::Q2_K,
            QuantType::Q3_K,
            QuantType::Q8_K,
        ] {
            let nbytes = q.tensor_nbytes(256).unwrap() as usize;
            let raw = vec![0x5Au8; nbytes];
            dequantize_row_to_f32(q, &raw, 256, &mut big_out).unwrap();
            assert!(big_out.iter().all(|v| v.is_finite()));
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn k_inference_matches_decode_with_prompt_tiles_and_tails() {
        let pool = ClusterPool::for_inference(&[0, 1], false, false);
        let (cols, rows) = (768, 11);
        let inputs: Vec<_> = (0..37 * cols)
            .map(|j| ((j * 13 + j / 67) % 271) as f32 * 0.01 - 1.3)
            .collect();
        for q in [QuantType::Q5_K, QuantType::Q6_K] {
            let encode = if q == QuantType::Q5_K {
                quantize_row_to_gguf_q5_k
            } else {
                quantize_row_to_gguf_q6_k
            };
            let weights: Vec<u8> = inputs[..cols * rows]
                .chunks_exact(cols)
                .flat_map(encode)
                .collect();
            let mut scratch = ActivationScratch::default();
            for tokens in [1, 2, 3, 4, 5, 6, 7, 13, 16, 17, 37] {
                let mut result = vec![f32::NAN; tokens * rows];
                let mut projections = [FusedProjection {
                    quant: q,
                    weights_raw: &weights,
                    packed_payload: None,
                    packed_stride: 0,
                    rows,
                    out_m: &mut result,
                }];
                quantized_gemm_batch_shared(
                    &inputs[..tokens * cols],
                    cols,
                    tokens,
                    &mut projections,
                    &mut scratch,
                    Some(&pool),
                    None,
                )
                .unwrap();
                if crate::kernels_x86::has_avx2_fma() && std::arch::is_x86_feature_detected!("f16c")
                {
                    assert!(
                        scratch.q8_k.is_empty(),
                        "unexpected intermediate activation copy"
                    );
                }
                for (input, y) in inputs.chunks_exact(cols).zip(result.chunks_exact(rows)) {
                    let mut decode = vec![0.0; rows];
                    quantized_gemv(
                        q,
                        &weights,
                        rows,
                        cols,
                        input,
                        &mut decode,
                        Some(&pool),
                        None,
                    )
                    .unwrap();
                    assert_eq!(decode, y);
                    let mut act = vec![Q8_KActivationBlock::default(); cols / 256];
                    quantize_row_q8_k_into(input, &mut act);
                    for (row, &v) in weights.chunks_exact(weights.len() / rows).zip(y) {
                        let reference = if q == QuantType::Q5_K {
                            vec_dot_q5_k_q8_k_scalar(row, &act, cols)
                        } else {
                            vec_dot_q6_k_q8_k_scalar(row, &act, cols)
                        };
                        assert!((v - reference).abs() < 0.0001 * (1.0 + reference.abs()));
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn aligned_decode_blocks_preserve_group_sums() {
        let mut a = Q8_KActivationBlock::default();
        a.qs.fill(-127);
        a.bsums.fill(-127 * 16);
        a.d = -0.03125;
        let b = KDecodeBlock::from(&a);
        assert_eq!(std::mem::size_of_val(&b), 288);
        assert_eq!(b.qs, a.qs);
        assert_eq!(b.sums, [-4064; 8]);
        assert_eq!(b.d, a.d);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_shared_quantized_rows_preserve_scalar_rounding() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let x: Vec<_> = (0..768)
            .map(|j| ((j * 23 + j / 17) % 313) as f32 * 0.01 - 1.5)
            .collect();
        let a: [Vec<Q8_KActivationBlock>; 4] = std::array::from_fn(|i| {
            let mut y = x.clone();
            y.rotate_left(i * 67);
            let mut blocks = vec![Q8_KActivationBlock::default(); 3];
            quantize_row_q8_k_into(&y, &mut blocks);
            blocks
        });
        let q5 = quantize_row_to_gguf_q5_k(&x);
        let q6 = quantize_row_to_gguf_q6_k(&x);
        let r5 = vec_dot_q5_k_q8_k_m4(&q5, &a[0], &a[1], &a[2], &a[3], x.len());
        let r6 = vec_dot_q6_k_q8_k_m4(&q6, &a[0], &a[1], &a[2], &a[3], x.len());
        for i in 0..4 {
            assert_eq!(r5[i], vec_dot_q5_k_q8_k_scalar(&q5, &a[i], x.len()));
            assert_eq!(r6[i], vec_dot_q6_k_q8_k_scalar(&q6, &a[i], x.len()));
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn k_prefill_tiles_match_grouped_reference_with_a_partial_batch() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let cols = 512;
        let rows = 9;
        let tokens = 13;
        let input_values = |size: usize, salt: usize| -> Vec<f32> {
            (0..size)
                .map(|i| (((i * salt + i / 29) % 177) as f32 - 88.0) * 0.015)
                .collect()
        };
        for quant in [QuantType::Q5_K, QuantType::Q6_K] {
            let encode = if quant == QuantType::Q5_K {
                quantize_row_to_gguf_q5_k
            } else {
                quantize_row_to_gguf_q6_k
            };
            let weights: Vec<u8> = input_values(cols * rows, 41)
                .chunks_exact(cols)
                .flat_map(encode)
                .collect();
            let inputs = input_values(cols * tokens, 23);
            let mut output = vec![0.0; rows * tokens];
            let mut pool = ClusterPool::new(&[0, 1]);
            pool.k_prefill_tiles = true;
            pool.narrow_k_quant_decode = true;
            quantized_gemm(
                quant,
                &weights,
                rows,
                cols,
                &inputs,
                tokens,
                &mut output,
                Some(&pool),
                None,
            )
            .unwrap();
            let mut verified = vec![0.0; rows * 4];
            let mut scratch = ActivationScratch {
                verify_decode: true,
                ..Default::default()
            };
            let mut projections = [FusedProjection {
                quant,
                weights_raw: &weights,
                packed_payload: None,
                packed_stride: 0,
                rows,
                out_m: &mut verified,
            }];
            quantized_gemm_batch_shared(
                &inputs[..4 * cols],
                cols,
                4,
                &mut projections,
                &mut scratch,
                Some(&pool),
                None,
            )
            .unwrap();
            let mut act = vec![Q8_KActivationBlock::default(); cols / 256];
            for (m, (input, actual)) in inputs
                .chunks_exact(cols)
                .zip(output.chunks_exact(rows))
                .enumerate()
            {
                quantize_row_q8_k_into(input, &mut act);
                let mut decode = vec![0.0; rows];
                quantized_gemv(
                    quant,
                    &weights,
                    rows,
                    cols,
                    input,
                    &mut decode,
                    Some(&pool),
                    None,
                )
                .unwrap();
                if m < 4 {
                    assert_eq!(&verified[m * rows..(m + 1) * rows], &decode[..]);
                }
                for (i, w) in weights.chunks_exact(weights.len() / rows).enumerate() {
                    if quant == QuantType::Q5_K {
                        assert_eq!(actual[i], decode[i]);
                        let raw = vec_dot_q5_k_q8_k_scalar(w, &act, cols);
                        assert!((raw - actual[i]).abs() < 1e-4 * (1.0 + raw.abs()));
                    } else if m >= tokens / 4 * 4 {
                        assert_eq!(actual[i], decode[i]);
                    } else {
                        // Q6 prompt tiles fuse each block's multiplication and
                        // addition. Decode and residual rows round separately.
                        let mut expected = 0.0f32;
                        for (block, a) in w.as_chunks::<210>().0.iter().zip(&act) {
                            let mut unit = block.to_vec();
                            unit[208..].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
                            let mut x = *a;
                            x.d = 1.0;
                            let dot = vec_dot_q6_k_q8_k_scalar(&unit, &[x], 256);
                            expected =
                                (f16_to_f32(read_u16(&block[208..])) * a.d).mul_add(dot, expected);
                        }
                        assert_eq!(actual[i], expected);
                    }
                }
            }
        }
    }

    #[test]
    fn batched_m4_and_paired_row_gemm_match_scalar_reference() {
        let cols = 512usize;
        let rows = 11usize; // Covers two 4-row tiles + 2-row pair + 1-row tail.
        let m_rows = 13usize; // Covers M=8 + M=4 + 1-token tail.
        let mut weights_f32 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                weights_f32[r * cols + c] = (((r * 41 + c * 17) % 180) as f32 - 90.0) * 0.013;
            }
        }
        let act_m: Vec<f32> = (0..m_rows * cols)
            .map(|i| (((i * 23) % 140) as f32 - 70.0) * 0.017)
            .collect();
        let pool = ClusterPool::new(&[0, 1]);
        let mut scratch = ActivationScratch::new(m_rows, cols);

        type RowEnc = fn(&[f32]) -> Vec<u8>;
        for (qtype, enc) in [
            (QuantType::Q8_0, quantize_row_to_gguf_q8_0 as RowEnc),
            (QuantType::Q4_0, quantize_row_to_gguf_q4_0 as RowEnc),
            (QuantType::Q4_K, quantize_row_to_gguf_q4_k as RowEnc),
            (QuantType::Q5_K, quantize_row_to_gguf_q5_k as RowEnc),
            (QuantType::Q6_K, quantize_row_to_gguf_q6_k as RowEnc),
        ] {
            let mut raw = Vec::new();
            for r in 0..rows {
                raw.extend_from_slice(&enc(&weights_f32[r * cols..(r + 1) * cols]));
            }
            let mut out_m = vec![0.0f32; m_rows * rows];
            let mut fused = [FusedProjection {
                quant: qtype,
                weights_raw: &raw,
                packed_payload: None,
                packed_stride: 0,
                rows,
                out_m: &mut out_m,
            }];
            quantized_gemm_batch_shared(
                &act_m,
                cols,
                m_rows,
                &mut fused,
                &mut scratch,
                Some(&pool),
                None,
            )
            .expect("batched shared gemm should succeed");

            let mut out_1 = vec![0.0f32; rows];
            for m in 0..m_rows {
                quantized_gemm(
                    qtype,
                    &raw,
                    rows,
                    cols,
                    &act_m[m * cols..(m + 1) * cols],
                    1,
                    &mut out_1,
                    None,
                    None,
                )
                .expect("single-token reference should succeed");
                for r in 0..rows {
                    let diff = (out_m[m * rows + r] - out_1[r]).abs();
                    assert!(
                        diff <= 1e-4,
                        "{qtype:?} mismatch at m={m} r={r}: {} vs {}",
                        out_m[m * rows + r],
                        out_1[r]
                    );
                }
            }
        }
    }

    #[test]
    fn speculative_m2_to_m7_gemm_and_m2_dots_match_single_token_reference() {
        let cols = 512usize;
        let rows = 9usize;
        let mut weights_f32 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                weights_f32[r * cols + c] = (((r * 31 + c * 13) % 173) as f32 - 86.0) * 0.012;
            }
        }
        fn enc_q5_0(src: &[f32]) -> Vec<u8> {
            let mut out = Vec::with_capacity((src.len() / 32) * 22);
            for blk in src.as_chunks::<32>().0 {
                let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let d_bits = f32_to_f16(amax / 15.0);
                let d = f16_to_f32(d_bits);
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&d_bits.to_le_bytes());
                let (mut qh, mut qs) = (0u32, [0u8; 16]);
                for j in 0..16 {
                    let q0 = ((blk[j] * inv).round() as i32 + 16).clamp(0, 31) as u32;
                    let q1 = ((blk[j + 16] * inv).round() as i32 + 16).clamp(0, 31) as u32;
                    qs[j] = ((q0 & 0x0F) | ((q1 & 0x0F) << 4)) as u8;
                    qh |= (((q0 >> 4) & 1) << j) | (((q1 >> 4) & 1) << (j + 16));
                }
                out.extend_from_slice(&qh.to_le_bytes());
                out.extend_from_slice(&qs);
            }
            out
        }
        fn enc_q5_1(src: &[f32]) -> Vec<u8> {
            let mut out = Vec::with_capacity((src.len() / 32) * 24);
            for blk in src.as_chunks::<32>().0 {
                let (lo, hi) = blk
                    .iter()
                    .fold((f32::INFINITY, f32::NEG_INFINITY), |(mn, mx), &v| {
                        (mn.min(v), mx.max(v))
                    });
                let d_bits = f32_to_f16((hi - lo) / 31.0);
                let m_bits = f32_to_f16(lo);
                let d = f16_to_f32(d_bits);
                let m = f16_to_f32(m_bits);
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&d_bits.to_le_bytes());
                out.extend_from_slice(&m_bits.to_le_bytes());
                let (mut qh, mut qs) = (0u32, [0u8; 16]);
                for j in 0..16 {
                    let q0 = (((blk[j] - m) * inv).round() as i32).clamp(0, 31) as u32;
                    let q1 = (((blk[j + 16] - m) * inv).round() as i32).clamp(0, 31) as u32;
                    qs[j] = ((q0 & 0x0F) | ((q1 & 0x0F) << 4)) as u8;
                    qh |= (((q0 >> 4) & 1) << j) | (((q1 >> 4) & 1) << (j + 16));
                }
                out.extend_from_slice(&qh.to_le_bytes());
                out.extend_from_slice(&qs);
            }
            out
        }
        let pool = ClusterPool::for_inference(&[0, 1, 2, 3], false, false);
        type RowEnc = fn(&[f32]) -> Vec<u8>;
        for (qtype, enc) in [
            (QuantType::Q8_0, quantize_row_to_gguf_q8_0 as RowEnc),
            (QuantType::Q4_0, quantize_row_to_gguf_q4_0 as RowEnc),
            (QuantType::Q5_0, enc_q5_0 as RowEnc),
            (QuantType::Q5_1, enc_q5_1 as RowEnc),
            (QuantType::Q4_K, quantize_row_to_gguf_q4_k as RowEnc),
            (QuantType::Q5_K, quantize_row_to_gguf_q5_k as RowEnc),
            (QuantType::Q6_K, quantize_row_to_gguf_q6_k as RowEnc),
        ] {
            let mut raw = Vec::new();
            for r in 0..rows {
                raw.extend_from_slice(&enc(&weights_f32[r * cols..(r + 1) * cols]));
            }
            let row_bytes = raw.len() / rows;
            for m_rows in [2usize, 3, 4, 5, 6, 7] {
                let act_m: Vec<f32> = (0..m_rows * cols)
                    .map(|i| (((i * 29 + m_rows * 7) % 149) as f32 - 74.0) * 0.016)
                    .collect();
                let mut scratch = ActivationScratch::new(m_rows, cols);
                let mut out_m = vec![0.0f32; m_rows * rows];
                let mut fused = [FusedProjection {
                    quant: qtype,
                    weights_raw: &raw,
                    packed_payload: None,
                    packed_stride: 0,
                    rows,
                    out_m: &mut out_m,
                }];
                quantized_gemm_batch_shared(
                    &act_m,
                    cols,
                    m_rows,
                    &mut fused,
                    &mut scratch,
                    Some(&pool),
                    None,
                )
                .unwrap();
                let mut out_1 = vec![0.0f32; rows];
                for m in 0..m_rows {
                    quantized_gemm(
                        qtype,
                        &raw,
                        rows,
                        cols,
                        &act_m[m * cols..(m + 1) * cols],
                        1,
                        &mut out_1,
                        None,
                        None,
                    )
                    .unwrap();
                    for r in 0..rows {
                        let diff = (out_m[m * rows + r] - out_1[r]).abs();
                        assert!(
                            diff <= 1e-3,
                            "{qtype:?} M={m_rows} mismatch at m={m} r={r}: {} vs {} (diff={diff})",
                            out_m[m * rows + r],
                            out_1[r]
                        );
                    }
                }
            }
            // Directly exercise the exported _m2 dot helpers on row 0.
            let act0: Vec<f32> = (0..cols)
                .map(|i| (((i * 19 + 1) % 127) as f32 - 63.0) * 0.019)
                .collect();
            let act1: Vec<f32> = (0..cols)
                .map(|i| (((i * 23 + 5) % 127) as f32 - 63.0) * 0.019)
                .collect();
            let r0 = &raw[..row_bytes];
            match qtype {
                QuantType::Q8_0 | QuantType::Q4_0 => {
                    let mut a0 = vec![Q8_0ActivationBlock::default(); cols.div_ceil(32)];
                    let mut a1 = vec![Q8_0ActivationBlock::default(); cols.div_ceil(32)];
                    quantize_row_q8_0_into(&act0, &mut a0);
                    quantize_row_q8_0_into(&act1, &mut a1);
                    let (pair, want) = if qtype == QuantType::Q8_0 {
                        (
                            vec_dot_q8_0_q8_0_m2(r0, &a0, &a1, cols),
                            [
                                vec_dot_q8_0_q8_0(r0, &a0, cols),
                                vec_dot_q8_0_q8_0(r0, &a1, cols),
                            ],
                        )
                    } else {
                        (
                            vec_dot_q4_0_q8_0_m2(r0, &a0, &a1, cols),
                            [
                                vec_dot_q4_0_q8_0(r0, &a0, cols),
                                vec_dot_q4_0_q8_0(r0, &a1, cols),
                            ],
                        )
                    };
                    assert!((pair[0] - want[0]).abs() <= 1e-4 && (pair[1] - want[1]).abs() <= 1e-4);
                }
                QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K => {
                    let mut a0 = vec![Q8_KActivationBlock::default(); cols.div_ceil(256)];
                    let mut a1 = vec![Q8_KActivationBlock::default(); cols.div_ceil(256)];
                    quantize_row_q8_k_into(&act0, &mut a0);
                    quantize_row_q8_k_into(&act1, &mut a1);
                    let (pair, want) = match qtype {
                        QuantType::Q4_K => (
                            vec_dot_q4_k_q8_k_m2(r0, &a0, &a1, cols),
                            [
                                vec_dot_q4_k_q8_k(r0, &a0, cols),
                                vec_dot_q4_k_q8_k(r0, &a1, cols),
                            ],
                        ),
                        QuantType::Q5_K => (
                            vec_dot_q5_k_q8_k_m2(r0, &a0, &a1, cols),
                            [
                                vec_dot_q5_k_q8_k(r0, &a0, cols),
                                vec_dot_q5_k_q8_k(r0, &a1, cols),
                            ],
                        ),
                        _ => (
                            vec_dot_q6_k_q8_k_m2(r0, &a0, &a1, cols),
                            [
                                vec_dot_q6_k_q8_k(r0, &a0, cols),
                                vec_dot_q6_k_q8_k(r0, &a1, cols),
                            ],
                        ),
                    };
                    assert!((pair[0] - want[0]).abs() <= 1e-4 && (pair[1] - want[1]).abs() <= 1e-4);
                }
                _ => {}
            }
        }
    }

    #[test]
    fn mixed_quant_fused_projections_and_non_256_cols_match_single_token() {
        // Exercises arbitrary new LLM shapes (e.g. non-multiple-of-256 hidden dim 384)
        // and mixed Q4_K / Q8_0 / Q6_K / Q4_0 projections inside a single batch call.
        let cols = 384usize;
        let rows = 8usize;
        let weights_f32: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 37 + 13) % 191) as f32 - 95.0) * 0.011)
            .collect();
        let raw_q4k: Vec<u8> = weights_f32
            .chunks_exact(cols)
            .flat_map(quantize_row_to_gguf_q4_k)
            .collect();
        let raw_q80: Vec<u8> = weights_f32
            .chunks_exact(cols)
            .flat_map(quantize_row_to_gguf_q8_0)
            .collect();
        let raw_q6k: Vec<u8> = weights_f32
            .chunks_exact(cols)
            .flat_map(quantize_row_to_gguf_q6_k)
            .collect();
        let raw_q40: Vec<u8> = weights_f32
            .chunks_exact(cols)
            .flat_map(quantize_row_to_gguf_q4_0)
            .collect();
        let pool = ClusterPool::for_inference(&[0, 1, 2, 3], false, false);
        for m_rows in [1usize, 3, 6] {
            let act: Vec<f32> = (0..m_rows * cols)
                .map(|i| (((i * 23 + m_rows * 11) % 157) as f32 - 78.0) * 0.015)
                .collect();
            let mut scratch = ActivationScratch::new(m_rows, cols);
            let mut out_q4k = vec![0.0f32; m_rows * rows];
            let mut out_q80 = vec![0.0f32; m_rows * rows];
            let mut out_q6k = vec![0.0f32; m_rows * rows];
            let mut out_q40 = vec![0.0f32; m_rows * rows];
            let mut fused = [
                FusedProjection {
                    quant: QuantType::Q4_K,
                    weights_raw: &raw_q4k,
                    packed_payload: None,
                    packed_stride: 0,
                    rows,
                    out_m: &mut out_q4k,
                },
                FusedProjection {
                    quant: QuantType::Q8_0,
                    weights_raw: &raw_q80,
                    packed_payload: None,
                    packed_stride: 0,
                    rows,
                    out_m: &mut out_q80,
                },
                FusedProjection {
                    quant: QuantType::Q6_K,
                    weights_raw: &raw_q6k,
                    packed_payload: None,
                    packed_stride: 0,
                    rows,
                    out_m: &mut out_q6k,
                },
                FusedProjection {
                    quant: QuantType::Q4_0,
                    weights_raw: &raw_q40,
                    packed_payload: None,
                    packed_stride: 0,
                    rows,
                    out_m: &mut out_q40,
                },
            ];
            quantized_gemm_batch_shared(
                &act,
                cols,
                m_rows,
                &mut fused,
                &mut scratch,
                Some(&pool),
                None,
            )
            .unwrap();
            for (qt, raw, got) in [
                (QuantType::Q4_K, raw_q4k.as_slice(), out_q4k.as_slice()),
                (QuantType::Q8_0, raw_q80.as_slice(), out_q80.as_slice()),
                (QuantType::Q6_K, raw_q6k.as_slice(), out_q6k.as_slice()),
                (QuantType::Q4_0, raw_q40.as_slice(), out_q40.as_slice()),
            ] {
                let mut ref_1 = vec![0.0f32; rows];
                for m in 0..m_rows {
                    quantized_gemm(
                        qt,
                        raw,
                        rows,
                        cols,
                        &act[m * cols..(m + 1) * cols],
                        1,
                        &mut ref_1,
                        None,
                        None,
                    )
                    .unwrap();
                    for r in 0..rows {
                        let diff = (got[m * rows + r] - ref_1[r]).abs();
                        assert!(
                            diff <= 1e-3,
                            "mixed {qt:?} cols=384 M={m_rows} m={m} r={r}: {} vs {}",
                            got[m * rows + r],
                            ref_1[r]
                        );
                    }
                }
            }
        }
    }
}
