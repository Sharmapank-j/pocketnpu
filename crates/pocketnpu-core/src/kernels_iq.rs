//! High-speed ARM64 DotProd (`vdotq_s32`) + NEON (`vqtbl1q_s8`) and scalar reference kernels
//! for `IQ4_NL`, `IQ4_XS`, `Q2_K`, and `Q3_K` GGUF quantizations.

use crate::kernels::{f16_to_f32, f32_to_f16, Q8_0ActivationBlock, Q8_KActivationBlock};

/// Non-linear 4-bit quantization codebook from `ggml-quants.c` (`kvalues_iq4nl`).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Non-linear 4-bit codebook quantizer (exact inverse of `dequant_iq4_nl`).
pub fn quantize_row_iq4_nl(src: &[f32]) -> Vec<u8> {
    let nb = src.len().div_ceil(32);
    let mut out = Vec::with_capacity(nb * 18);
    for b in 0..nb {
        let start = b * 32;
        let mut amax = 0.0f32;
        for j in 0..32 {
            let v = src.get(start + j).copied().unwrap_or(0.0);
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        let nearest = |val: f32| -> u8 {
            let scaled = val * id;
            let mut best_idx = 0u8;
            let mut best_err = f32::INFINITY;
            for (idx, &kv) in KVALUES_IQ4NL.iter().enumerate() {
                let err = (scaled - (kv as f32)).abs();
                if err < best_err {
                    best_err = err;
                    best_idx = idx as u8;
                }
            }
            best_idx
        };
        for j in 0..16 {
            let v0 = src.get(start + j).copied().unwrap_or(0.0);
            let v1 = src.get(start + 16 + j).copied().unwrap_or(0.0);
            out.push((nearest(v0) & 0x0F) | ((nearest(v1) & 0x0F) << 4));
        }
    }
    out
}

#[inline(always)]
fn read_u16(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

#[inline(always)]
fn read_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline(always)]
fn unpack_q3_k_scales(raw_sc: &[u8]) -> [i8; 16] {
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
    scales
}

#[inline(always)]
fn iq4_xs_subblock_scale(scales_h: u16, scales_l: &[u8], ib: usize) -> i32 {
    let low = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F;
    let high = ((scales_h >> (2 * ib)) & 3) << 4;
    ((low as u16) | high) as i32 - 32
}

/// Scalar `f32` dequantization for `IQ4_NL` (32 weights per 18-byte block).
pub fn dequant_iq4_nl(raw: &[u8], numel: usize, out: &mut [f32]) {
    let nb = numel.div_ceil(32);
    for i in 0..nb {
        let blk = &raw[i * 18..(i + 1) * 18];
        let d = f16_to_f32(read_u16(&blk[0..2]));
        let qs = &blk[2..18];
        let base = i * 32;
        for j in 0..16 {
            if base + j < numel {
                out[base + j] = d * KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32;
            }
            if base + 16 + j < numel {
                out[base + 16 + j] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
            }
        }
    }
}

/// Scalar `f32` dequantization for `IQ4_XS` (256 weights per 136-byte superblock).
pub fn dequant_iq4_xs(raw: &[u8], numel: usize, out: &mut [f32]) {
    let nb = numel.div_ceil(256);
    for i in 0..nb {
        let blk = &raw[i * 136..(i + 1) * 136];
        let d = f16_to_f32(read_u16(&blk[0..2]));
        let scales_h = read_u16(&blk[2..4]);
        let scales_l = &blk[4..8];
        let qs_all = &blk[8..136];
        for ib in 0..8 {
            let dl = d * (iq4_xs_subblock_scale(scales_h, scales_l, ib) as f32);
            let qs = &qs_all[ib * 16..(ib + 1) * 16];
            let base = i * 256 + ib * 32;
            for j in 0..16 {
                if base + j < numel {
                    out[base + j] = dl * KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32;
                }
                if base + 16 + j < numel {
                    out[base + 16 + j] = dl * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
                }
            }
        }
    }
}

// =========================================================================
// Q5_0 x Q8_0 kernels (22 bytes per 32 weights: 2B f16 d, 4B u32 qh, 16B qs)
// =========================================================================

pub fn vec_dot_q5_0_q8_0_scalar(w_raw: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    let nb = cols.div_ceil(32);
    let mut sumf = 0.0f32;
    for (b, ablk) in act.iter().enumerate().take(nb) {
        let blk = &w_raw[b * 22..(b + 1) * 22];
        let d_w = f16_to_f32(read_u16(&blk[0..2]));
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let qs = &blk[6..22];
        let mut sumi = 0i32;
        for j in 0..16 {
            let xh0 = (((qh >> j) << 4) & 0x10) as i32;
            let xh1 = ((qh >> (j + 12)) & 0x10) as i32;
            let w0 = ((qs[j] & 0x0F) as i32 | xh0) - 16;
            let w1 = ((qs[j] >> 4) as i32 | xh1) - 16;
            sumi += w0 * (ablk.qs[j] as i32) + w1 * (ablk.qs[j + 16] as i32);
        }
        sumf += d_w * ablk.d * (sumi as f32);
    }
    sumf
}

pub fn vec_dot_q5_0_q8_0(w_raw: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q5_0_q8_0_dotprod(w_raw, act, cols) };
        }
        unsafe { vec_dot_q5_0_q8_0_neon(w_raw, act, cols) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { crate::kernels_x86::vec_dot_q5_0_q8_0_avx2(w_raw, act, cols) };
        }
        vec_dot_q5_0_q8_0_scalar(w_raw, act, cols)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    vec_dot_q5_0_q8_0_scalar(w_raw, act, cols)
}

pub fn vec_dot2_q5_0_q8_0(
    w0: &[u8],
    w1: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 2] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot2_q5_0_q8_0_dotprod(w0, w1, act, cols) };
        }
    }
    [
        vec_dot_q5_0_q8_0(w0, act, cols),
        vec_dot_q5_0_q8_0(w1, act, cols),
    ]
}

pub fn vec_dot4_q5_0_q8_0(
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
            return unsafe { vec_dot4_q5_0_q8_0_dotprod(w0, w1, w2, w3, act, cols) };
        }
    }
    let a = vec_dot2_q5_0_q8_0(w0, w1, act, cols);
    let b = vec_dot2_q5_0_q8_0(w2, w3, act, cols);
    [a[0], a[1], b[0], b[1]]
}

pub fn vec_dot_q5_0_q8_0_m2(
    w_raw: &[u8],
    a0: &[Q8_0ActivationBlock],
    a1: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 2] {
    [
        vec_dot_q5_0_q8_0(w_raw, a0, cols),
        vec_dot_q5_0_q8_0(w_raw, a1, cols),
    ]
}

pub fn vec_dot_q5_0_q8_0_m4(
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
            return unsafe { vec_dot_q5_0_q8_0_m4_dotprod(w_raw, a0, a1, a2, a3, cols) };
        }
    }
    [
        vec_dot_q5_0_q8_0(w_raw, a0, cols),
        vec_dot_q5_0_q8_0(w_raw, a1, cols),
        vec_dot_q5_0_q8_0(w_raw, a2, cols),
        vec_dot_q5_0_q8_0(w_raw, a3, cols),
    ]
}

pub fn vec_dot_q5_0_q8_0_m8(
    w_raw: &[u8],
    acts: [&[Q8_0ActivationBlock]; 8],
    cols: usize,
) -> [f32; 8] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q5_0_q8_0_m8_dotprod(w_raw, acts, cols) };
        }
    }
    let lo = vec_dot_q5_0_q8_0_m4(w_raw, acts[0], acts[1], acts[2], acts[3], cols);
    let hi = vec_dot_q5_0_q8_0_m4(w_raw, acts[4], acts[5], acts[6], acts[7], cols);
    [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q5_0_q8_0_m8_dotprod(
    w_raw: &[u8],
    acts: [&[Q8_0ActivationBlock]; 8],
    cols: usize,
) -> [f32; 8] {
    use core::arch::aarch64::*;
    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    const TBL_LO: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    const TBL_HI: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    let nb = cols.div_ceil(32);
    let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
    let tbl_lo = vld1q_u8(TBL_LO.as_ptr());
    let tbl_hi = vld1q_u8(TBL_HI.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mask_f0 = vdupq_n_u8(0xF0);
    let z = vdupq_n_s32(0);
    let mut sum_lo = vdupq_n_f32(0.0);
    let mut sum_hi = vdupq_n_f32(0.0);
    let wp_base = w_raw.as_ptr();

    for b in 0..nb {
        let wp = wp_base.add(b * 22);
        let dw_v = vdupq_n_f32(f16_to_f32(u16::from_le_bytes([*wp, *wp.add(1)])));
        let qh = vreinterpretq_u8_u32(vdupq_n_u32(core::ptr::read_unaligned(
            wp.add(2) as *const u32
        )));
        let qs = vld1q_u8(wp.add(6));
        let wl = vreinterpretq_s8_u8(vorrq_u8(
            vandq_u8(qs, mask0f),
            vbicq_u8(mask_f0, vtstq_u8(vqtbl1q_u8(qh, tbl_lo), bit_mask)),
        ));
        let wh = vreinterpretq_s8_u8(vorrq_u8(
            vshrq_n_u8::<4>(qs),
            vbicq_u8(mask_f0, vtstq_u8(vqtbl1q_u8(qh, tbl_hi), bit_mask)),
        ));
        macro_rules! dot_tok {
            ($ab:expr) => {{
                vdotq_s32(
                    vdotq_s32(z, wl, vld1q_s8($ab.qs.as_ptr())),
                    wh,
                    vld1q_s8($ab.qs.as_ptr().add(16)),
                )
            }};
        }
        let d0 = dot_tok!(acts[0][b]);
        let d1 = dot_tok!(acts[1][b]);
        let d2 = dot_tok!(acts[2][b]);
        let d3 = dot_tok!(acts[3][b]);
        let d4 = dot_tok!(acts[4][b]);
        let d5 = dot_tok!(acts[5][b]);
        let d6 = dot_tok!(acts[6][b]);
        let d7 = dot_tok!(acts[7][b]);
        let s_lo = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
        let s_hi = vpaddq_s32(vpaddq_s32(d4, d5), vpaddq_s32(d6, d7));
        let da_lo = [acts[0][b].d, acts[1][b].d, acts[2][b].d, acts[3][b].d];
        let da_hi = [acts[4][b].d, acts[5][b].d, acts[6][b].d, acts[7][b].d];
        sum_lo = vfmaq_f32(
            sum_lo,
            vcvtq_f32_s32(s_lo),
            vmulq_f32(dw_v, vld1q_f32(da_lo.as_ptr())),
        );
        sum_hi = vfmaq_f32(
            sum_hi,
            vcvtq_f32_s32(s_hi),
            vmulq_f32(dw_v, vld1q_f32(da_hi.as_ptr())),
        );
    }

    let mut out = [0.0f32; 8];
    vst1q_f32(out.as_mut_ptr(), sum_lo);
    vst1q_f32(out.as_mut_ptr().add(4), sum_hi);
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q5_0_q8_0_dotprod(w_raw: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    const TBL_LO: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    const TBL_HI: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    let nb = cols.div_ceil(32);
    let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
    let tbl_lo = vld1q_u8(TBL_LO.as_ptr());
    let tbl_hi = vld1q_u8(TBL_HI.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mask_f0 = vdupq_n_u8(0xF0);
    let z = vdupq_n_s32(0);
    let mut sumf = 0.0f32;
    let wp_base = w_raw.as_ptr();

    let mut b = 0usize;
    while b + 2 <= nb {
        let wp0 = wp_base.add(b * 22);
        let wp1 = wp0.add(22);
        let qh0 = vdupq_n_u32(core::ptr::read_unaligned(wp0.add(2) as *const u32));
        let qh1 = vdupq_n_u32(core::ptr::read_unaligned(wp1.add(2) as *const u32));
        let qs0 = vld1q_u8(wp0.add(6));
        let qs1 = vld1q_u8(wp1.add(6));

        let b0_lo = vqtbl1q_u8(vreinterpretq_u8_u32(qh0), tbl_lo);
        let b0_hi = vqtbl1q_u8(vreinterpretq_u8_u32(qh0), tbl_hi);
        let b1_lo = vqtbl1q_u8(vreinterpretq_u8_u32(qh1), tbl_lo);
        let b1_hi = vqtbl1q_u8(vreinterpretq_u8_u32(qh1), tbl_hi);

        let w00 = vreinterpretq_s8_u8(vorrq_u8(
            vandq_u8(qs0, mask0f),
            vbicq_u8(mask_f0, vtstq_u8(b0_lo, bit_mask)),
        ));
        let w01 = vreinterpretq_s8_u8(vorrq_u8(
            vshrq_n_u8::<4>(qs0),
            vbicq_u8(mask_f0, vtstq_u8(b0_hi, bit_mask)),
        ));
        let w10 = vreinterpretq_s8_u8(vorrq_u8(
            vandq_u8(qs1, mask0f),
            vbicq_u8(mask_f0, vtstq_u8(b1_lo, bit_mask)),
        ));
        let w11 = vreinterpretq_s8_u8(vorrq_u8(
            vshrq_n_u8::<4>(qs1),
            vbicq_u8(mask_f0, vtstq_u8(b1_hi, bit_mask)),
        ));

        let ab0 = &act[b];
        let ab1 = &act[b + 1];
        let a00 = vld1q_s8(ab0.qs.as_ptr());
        let a01 = vld1q_s8(ab0.qs.as_ptr().add(16));
        let a10 = vld1q_s8(ab1.qs.as_ptr());
        let a11 = vld1q_s8(ab1.qs.as_ptr().add(16));

        let dot0 = vdotq_s32(vdotq_s32(z, w00, a00), w01, a01);
        let dot1 = vdotq_s32(vdotq_s32(z, w10, a10), w11, a11);
        let pair_p = vpaddq_s32(dot0, dot1);
        let d0 = f16_to_f32(u16::from_le_bytes([*wp0, *wp0.add(1)]));
        let d1 = f16_to_f32(u16::from_le_bytes([*wp1, *wp1.add(1)]));
        sumf += d0 * ab0.d * (vaddvq_s32(vcombine_s32(vget_low_s32(pair_p), vdup_n_s32(0))) as f32)
            + d1 * ab1.d * (vaddvq_s32(vcombine_s32(vget_high_s32(pair_p), vdup_n_s32(0))) as f32);
        b += 2;
    }
    while b < nb {
        let wp = wp_base.add(b * 22);
        let d_w = f16_to_f32(u16::from_le_bytes([*wp, *wp.add(1)]));
        let qh = vreinterpretq_u8_u32(vdupq_n_u32(core::ptr::read_unaligned(
            wp.add(2) as *const u32
        )));
        let qs = vld1q_u8(wp.add(6));
        let w0 = vreinterpretq_s8_u8(vorrq_u8(
            vandq_u8(qs, mask0f),
            vbicq_u8(mask_f0, vtstq_u8(vqtbl1q_u8(qh, tbl_lo), bit_mask)),
        ));
        let w1 = vreinterpretq_s8_u8(vorrq_u8(
            vshrq_n_u8::<4>(qs),
            vbicq_u8(mask_f0, vtstq_u8(vqtbl1q_u8(qh, tbl_hi), bit_mask)),
        ));
        let ab = &act[b];
        let a0 = vld1q_s8(ab.qs.as_ptr());
        let a1 = vld1q_s8(ab.qs.as_ptr().add(16));
        let dot = vdotq_s32(vdotq_s32(z, w0, a0), w1, a1);
        sumf += d_w * ab.d * (vaddvq_s32(dot) as f32);
        b += 1;
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot2_q5_0_q8_0_dotprod(
    w0: &[u8],
    w1: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 2] {
    use core::arch::aarch64::*;
    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    const TBL_LO: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    const TBL_HI: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    let nb = cols.div_ceil(32);
    let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
    let tbl_lo = vld1q_u8(TBL_LO.as_ptr());
    let tbl_hi = vld1q_u8(TBL_HI.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mask_f0 = vdupq_n_u8(0xF0);
    let z = vdupq_n_s32(0);
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let wp0_base = w0.as_ptr();
    let wp1_base = w1.as_ptr();

    for (b, ablk) in act.iter().enumerate().take(nb) {
        let a0 = vld1q_s8(ablk.qs.as_ptr());
        let a1 = vld1q_s8(ablk.qs.as_ptr().add(16));
        let da = ablk.d;

        let p0 = wp0_base.add(b * 22);
        let qh0 = vreinterpretq_u8_u32(vdupq_n_u32(core::ptr::read_unaligned(
            p0.add(2) as *const u32
        )));
        let qs0 = vld1q_u8(p0.add(6));
        let u0 = vreinterpretq_s8_u8(vorrq_u8(
            vandq_u8(qs0, mask0f),
            vbicq_u8(mask_f0, vtstq_u8(vqtbl1q_u8(qh0, tbl_lo), bit_mask)),
        ));
        let u1 = vreinterpretq_s8_u8(vorrq_u8(
            vshrq_n_u8::<4>(qs0),
            vbicq_u8(mask_f0, vtstq_u8(vqtbl1q_u8(qh0, tbl_hi), bit_mask)),
        ));
        let d0 = vdotq_s32(vdotq_s32(z, u0, a0), u1, a1);

        let p1 = wp1_base.add(b * 22);
        let qh1 = vreinterpretq_u8_u32(vdupq_n_u32(core::ptr::read_unaligned(
            p1.add(2) as *const u32
        )));
        let qs1 = vld1q_u8(p1.add(6));
        let v0 = vreinterpretq_s8_u8(vorrq_u8(
            vandq_u8(qs1, mask0f),
            vbicq_u8(mask_f0, vtstq_u8(vqtbl1q_u8(qh1, tbl_lo), bit_mask)),
        ));
        let v1 = vreinterpretq_s8_u8(vorrq_u8(
            vshrq_n_u8::<4>(qs1),
            vbicq_u8(mask_f0, vtstq_u8(vqtbl1q_u8(qh1, tbl_hi), bit_mask)),
        ));
        let d1 = vdotq_s32(vdotq_s32(z, v0, a0), v1, a1);

        let dw0 = f16_to_f32(u16::from_le_bytes([*p0, *p0.add(1)]));
        let dw1 = f16_to_f32(u16::from_le_bytes([*p1, *p1.add(1)]));
        sum0 += dw0 * da * (vaddvq_s32(d0) as f32);
        sum1 += dw1 * da * (vaddvq_s32(d1) as f32);
    }
    [sum0, sum1]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot4_q5_0_q8_0_dotprod(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    const TBL_LO: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    const TBL_HI: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    let nb = cols.div_ceil(32);
    let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
    let tbl_lo = vld1q_u8(TBL_LO.as_ptr());
    let tbl_hi = vld1q_u8(TBL_HI.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mask_f0 = vdupq_n_u8(0xF0);
    let z = vdupq_n_s32(0);
    let mut sum_v = vdupq_n_f32(0.0);
    let wp0 = w0.as_ptr();
    let wp1 = w1.as_ptr();
    let wp2 = w2.as_ptr();
    let wp3 = w3.as_ptr();

    for (b, ablk) in act.iter().enumerate().take(nb) {
        let a0 = vld1q_s8(ablk.qs.as_ptr());
        let a1 = vld1q_s8(ablk.qs.as_ptr().add(16));
        let da_v = vdupq_n_f32(ablk.d);
        let boff = b * 22;

        macro_rules! q5_row_dot {
            ($base:expr) => {{
                let wp = $base.add(boff);
                let qh = vreinterpretq_u8_u32(vdupq_n_u32(core::ptr::read_unaligned(
                    wp.add(2) as *const u32
                )));
                let qs = vld1q_u8(wp.add(6));
                let wl = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(qs, mask0f),
                    vbicq_u8(mask_f0, vtstq_u8(vqtbl1q_u8(qh, tbl_lo), bit_mask)),
                ));
                let wh = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8::<4>(qs),
                    vbicq_u8(mask_f0, vtstq_u8(vqtbl1q_u8(qh, tbl_hi), bit_mask)),
                ));
                let dot = vdotq_s32(vdotq_s32(z, wl, a0), wh, a1);
                let d_bits = core::ptr::read_unaligned(wp as *const u16);
                (dot, d_bits)
            }};
        }

        let (d0, dw0) = q5_row_dot!(wp0);
        let (d1, dw1) = q5_row_dot!(wp1);
        let (d2, dw2) = q5_row_dot!(wp2);
        let (d3, dw3) = q5_row_dot!(wp3);

        let sum4 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
        let dw_arr = [dw0, dw1, dw2, dw3];
        let dw_v = vcvt_f32_f16(core::mem::transmute::<uint16x4_t, float16x4_t>(vld1_u16(
            dw_arr.as_ptr(),
        )));
        let scales = vmulq_f32(dw_v, da_v);
        sum_v = vfmaq_f32(sum_v, vcvtq_f32_s32(sum4), scales);
    }

    let mut out = [0.0f32; 4];
    vst1q_f32(out.as_mut_ptr(), sum_v);
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q5_0_q8_0_m4_dotprod(
    w_raw: &[u8],
    a0: &[Q8_0ActivationBlock],
    a1: &[Q8_0ActivationBlock],
    a2: &[Q8_0ActivationBlock],
    a3: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    const TBL_LO: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    const TBL_HI: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    let nb = cols.div_ceil(32);
    let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
    let tbl_lo = vld1q_u8(TBL_LO.as_ptr());
    let tbl_hi = vld1q_u8(TBL_HI.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mask_f0 = vdupq_n_u8(0xF0);
    let z = vdupq_n_s32(0);
    let mut sum_v = vdupq_n_f32(0.0);
    let wp_base = w_raw.as_ptr();

    for b in 0..nb {
        let wp = wp_base.add(b * 22);
        let dw_v = vdupq_n_f32(f16_to_f32(u16::from_le_bytes([*wp, *wp.add(1)])));
        let qh = vreinterpretq_u8_u32(vdupq_n_u32(core::ptr::read_unaligned(
            wp.add(2) as *const u32
        )));
        let qs = vld1q_u8(wp.add(6));
        let wl = vreinterpretq_s8_u8(vorrq_u8(
            vandq_u8(qs, mask0f),
            vbicq_u8(mask_f0, vtstq_u8(vqtbl1q_u8(qh, tbl_lo), bit_mask)),
        ));
        let wh = vreinterpretq_s8_u8(vorrq_u8(
            vshrq_n_u8::<4>(qs),
            vbicq_u8(mask_f0, vtstq_u8(vqtbl1q_u8(qh, tbl_hi), bit_mask)),
        ));
        let dot0 = vdotq_s32(
            vdotq_s32(z, wl, vld1q_s8(a0[b].qs.as_ptr())),
            wh,
            vld1q_s8(a0[b].qs.as_ptr().add(16)),
        );
        let dot1 = vdotq_s32(
            vdotq_s32(z, wl, vld1q_s8(a1[b].qs.as_ptr())),
            wh,
            vld1q_s8(a1[b].qs.as_ptr().add(16)),
        );
        let dot2 = vdotq_s32(
            vdotq_s32(z, wl, vld1q_s8(a2[b].qs.as_ptr())),
            wh,
            vld1q_s8(a2[b].qs.as_ptr().add(16)),
        );
        let dot3 = vdotq_s32(
            vdotq_s32(z, wl, vld1q_s8(a3[b].qs.as_ptr())),
            wh,
            vld1q_s8(a3[b].qs.as_ptr().add(16)),
        );
        let sum4 = vpaddq_s32(vpaddq_s32(dot0, dot1), vpaddq_s32(dot2, dot3));
        let da_arr = [a0[b].d, a1[b].d, a2[b].d, a3[b].d];
        let scales = vmulq_f32(dw_v, vld1q_f32(da_arr.as_ptr()));
        sum_v = vfmaq_f32(sum_v, vcvtq_f32_s32(sum4), scales);
    }

    let mut out = [0.0f32; 4];
    vst1q_f32(out.as_mut_ptr(), sum_v);
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vec_dot_q5_0_q8_0_neon(w_raw: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    const TBL_LO: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    const TBL_HI: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    let nb = cols.div_ceil(32);
    let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
    let tbl_lo = vld1q_u8(TBL_LO.as_ptr());
    let tbl_hi = vld1q_u8(TBL_HI.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mask_f0 = vdupq_n_u8(0xF0);
    let mut sumf = 0.0f32;
    for (b, ablk) in act.iter().enumerate().take(nb) {
        let wp = w_raw.as_ptr().add(b * 22);
        let d_w = f16_to_f32(u16::from_le_bytes([*wp, *wp.add(1)]));
        let qh = vreinterpretq_u8_u32(vdupq_n_u32(core::ptr::read_unaligned(
            wp.add(2) as *const u32
        )));
        let qs = vld1q_u8(wp.add(6));
        let w0 = vreinterpretq_s8_u8(vorrq_u8(
            vandq_u8(qs, mask0f),
            vbicq_u8(mask_f0, vtstq_u8(vqtbl1q_u8(qh, tbl_lo), bit_mask)),
        ));
        let w1 = vreinterpretq_s8_u8(vorrq_u8(
            vshrq_n_u8::<4>(qs),
            vbicq_u8(mask_f0, vtstq_u8(vqtbl1q_u8(qh, tbl_hi), bit_mask)),
        ));
        let ap = ablk.qs.as_ptr();
        let a0 = vld1q_s8(ap);
        let a1 = vld1q_s8(ap.add(16));
        let p0 = vpaddlq_s16(vaddq_s16(
            vmull_s8(vget_low_s8(w0), vget_low_s8(a0)),
            vmull_high_s8(w0, a0),
        ));
        let p1 = vpaddlq_s16(vaddq_s16(
            vmull_s8(vget_low_s8(w1), vget_low_s8(a1)),
            vmull_high_s8(w1, a1),
        ));
        let sumi = vaddvq_s32(vaddq_s32(p0, p1));
        sumf += d_w * ablk.d * (sumi as f32);
    }
    sumf
}

// =========================================================================
// Q5_1 x Q8_0 kernels (24 bytes per 32 weights: 2B f16 d, 2B f16 m, 4B u32 qh, 16B qs)
// =========================================================================

pub fn vec_dot_q5_1_q8_0_scalar(w_raw: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    let nb = cols.div_ceil(32);
    let mut sumf = 0.0f32;
    for (b, ablk) in act.iter().enumerate().take(nb) {
        let blk = &w_raw[b * 24..(b + 1) * 24];
        let d_w = f16_to_f32(read_u16(&blk[0..2]));
        let m_w = f16_to_f32(read_u16(&blk[2..4]));
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let qs = &blk[8..24];
        let mut sumi = 0i32;
        let mut suma = 0i32;
        for j in 0..16 {
            let xh0 = (((qh >> j) << 4) & 0x10) as i32;
            let xh1 = ((qh >> (j + 12)) & 0x10) as i32;
            let w0 = (qs[j] & 0x0F) as i32 | xh0;
            let w1 = (qs[j] >> 4) as i32 | xh1;
            let a0 = ablk.qs[j] as i32;
            let a1 = ablk.qs[j + 16] as i32;
            sumi += w0 * a0 + w1 * a1;
            suma += a0 + a1;
        }
        sumf += ablk.d * (d_w * (sumi as f32) + m_w * (suma as f32));
    }
    sumf
}

pub fn vec_dot_q5_1_q8_0(w_raw: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q5_1_q8_0_dotprod(w_raw, act, cols) };
        }
        unsafe { vec_dot_q5_1_q8_0_neon(w_raw, act, cols) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { crate::kernels_x86::vec_dot_q5_1_q8_0_avx2(w_raw, act, cols) };
        }
        vec_dot_q5_1_q8_0_scalar(w_raw, act, cols)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    vec_dot_q5_1_q8_0_scalar(w_raw, act, cols)
}

pub fn vec_dot2_q5_1_q8_0(
    w0: &[u8],
    w1: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 2] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot2_q5_1_q8_0_dotprod(w0, w1, act, cols) };
        }
    }
    [
        vec_dot_q5_1_q8_0(w0, act, cols),
        vec_dot_q5_1_q8_0(w1, act, cols),
    ]
}

pub fn vec_dot4_q5_1_q8_0(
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
            return unsafe { vec_dot4_q5_1_q8_0_dotprod(w0, w1, w2, w3, act, cols) };
        }
    }
    let a = vec_dot2_q5_1_q8_0(w0, w1, act, cols);
    let b = vec_dot2_q5_1_q8_0(w2, w3, act, cols);
    [a[0], a[1], b[0], b[1]]
}

pub fn vec_dot_q5_1_q8_0_m2(
    w_raw: &[u8],
    a0: &[Q8_0ActivationBlock],
    a1: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 2] {
    [
        vec_dot_q5_1_q8_0(w_raw, a0, cols),
        vec_dot_q5_1_q8_0(w_raw, a1, cols),
    ]
}

pub fn vec_dot_q5_1_q8_0_m4(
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
            return unsafe { vec_dot_q5_1_q8_0_m4_dotprod(w_raw, a0, a1, a2, a3, cols) };
        }
    }
    [
        vec_dot_q5_1_q8_0(w_raw, a0, cols),
        vec_dot_q5_1_q8_0(w_raw, a1, cols),
        vec_dot_q5_1_q8_0(w_raw, a2, cols),
        vec_dot_q5_1_q8_0(w_raw, a3, cols),
    ]
}

pub fn vec_dot_q5_1_q8_0_m8(
    w_raw: &[u8],
    acts: [&[Q8_0ActivationBlock]; 8],
    cols: usize,
) -> [f32; 8] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q5_1_q8_0_m8_dotprod(w_raw, acts, cols) };
        }
    }
    let lo = vec_dot_q5_1_q8_0_m4(w_raw, acts[0], acts[1], acts[2], acts[3], cols);
    let hi = vec_dot_q5_1_q8_0_m4(w_raw, acts[4], acts[5], acts[6], acts[7], cols);
    [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q5_1_q8_0_m8_dotprod(
    w_raw: &[u8],
    acts: [&[Q8_0ActivationBlock]; 8],
    cols: usize,
) -> [f32; 8] {
    use core::arch::aarch64::*;
    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    const TBL_LO: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    const TBL_HI: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    let nb = cols.div_ceil(32);
    let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
    let tbl_lo = vld1q_u8(TBL_LO.as_ptr());
    let tbl_hi = vld1q_u8(TBL_HI.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mask10 = vdupq_n_u8(0x10);
    let z = vdupq_n_s32(0);
    let mut sum_lo = vdupq_n_f32(0.0);
    let mut sum_hi = vdupq_n_f32(0.0);
    let wp_base = w_raw.as_ptr();

    for b in 0..nb {
        let wp = wp_base.add(b * 24);
        let dw_v = vdupq_n_f32(f16_to_f32(u16::from_le_bytes([*wp, *wp.add(1)])));
        let mw_v = vdupq_n_f32(f16_to_f32(u16::from_le_bytes([*wp.add(2), *wp.add(3)])));
        let qh = vreinterpretq_u8_u32(vdupq_n_u32(core::ptr::read_unaligned(
            wp.add(4) as *const u32
        )));
        let qs = vld1q_u8(wp.add(8));
        let wl = vreinterpretq_s8_u8(vorrq_u8(
            vandq_u8(qs, mask0f),
            vandq_u8(vtstq_u8(vqtbl1q_u8(qh, tbl_lo), bit_mask), mask10),
        ));
        let wh = vreinterpretq_s8_u8(vorrq_u8(
            vshrq_n_u8::<4>(qs),
            vandq_u8(vtstq_u8(vqtbl1q_u8(qh, tbl_hi), bit_mask), mask10),
        ));
        macro_rules! act_dot_q5_1 {
            ($ab:expr) => {{
                let x0 = vld1q_s8($ab.qs.as_ptr());
                let x1 = vld1q_s8($ab.qs.as_ptr().add(16));
                vdotq_s32(vdotq_s32(z, wl, x0), wh, x1)
            }};
        }
        let d0 = act_dot_q5_1!(acts[0][b]);
        let d1 = act_dot_q5_1!(acts[1][b]);
        let d2 = act_dot_q5_1!(acts[2][b]);
        let d3 = act_dot_q5_1!(acts[3][b]);
        let d4 = act_dot_q5_1!(acts[4][b]);
        let d5 = act_dot_q5_1!(acts[5][b]);
        let d6 = act_dot_q5_1!(acts[6][b]);
        let d7 = act_dot_q5_1!(acts[7][b]);
        let s_lo = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
        let s_hi = vpaddq_s32(vpaddq_s32(d4, d5), vpaddq_s32(d6, d7));
        let da_lo = vld1q_f32([acts[0][b].d, acts[1][b].d, acts[2][b].d, acts[3][b].d].as_ptr());
        let da_hi = vld1q_f32([acts[4][b].d, acts[5][b].d, acts[6][b].d, acts[7][b].d].as_ptr());
        let ds_lo = vld1q_f32(
            [
                acts[0][b].d_sum,
                acts[1][b].d_sum,
                acts[2][b].d_sum,
                acts[3][b].d_sum,
            ]
            .as_ptr(),
        );
        let ds_hi = vld1q_f32(
            [
                acts[4][b].d_sum,
                acts[5][b].d_sum,
                acts[6][b].d_sum,
                acts[7][b].d_sum,
            ]
            .as_ptr(),
        );
        sum_lo = vfmaq_f32(sum_lo, vcvtq_f32_s32(s_lo), vmulq_f32(dw_v, da_lo));
        sum_lo = vfmaq_f32(sum_lo, mw_v, ds_lo);
        sum_hi = vfmaq_f32(sum_hi, vcvtq_f32_s32(s_hi), vmulq_f32(dw_v, da_hi));
        sum_hi = vfmaq_f32(sum_hi, mw_v, ds_hi);
    }

    let mut out = [0.0f32; 8];
    vst1q_f32(out.as_mut_ptr(), sum_lo);
    vst1q_f32(out.as_mut_ptr().add(4), sum_hi);
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q5_1_q8_0_dotprod(w_raw: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    const TBL_LO: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    const TBL_HI: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    let nb = cols.div_ceil(32);
    let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
    let tbl_lo = vld1q_u8(TBL_LO.as_ptr());
    let tbl_hi = vld1q_u8(TBL_HI.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mask10 = vdupq_n_u8(0x10);
    let z = vdupq_n_s32(0);
    let mut sumf = 0.0f32;
    let wp_base = w_raw.as_ptr();

    for (b, ablk) in act.iter().enumerate().take(nb) {
        let wp = wp_base.add(b * 24);
        let d_w = f16_to_f32(u16::from_le_bytes([*wp, *wp.add(1)]));
        let m_w = f16_to_f32(u16::from_le_bytes([*wp.add(2), *wp.add(3)]));
        let qh = vreinterpretq_u8_u32(vdupq_n_u32(core::ptr::read_unaligned(
            wp.add(4) as *const u32
        )));
        let qs = vld1q_u8(wp.add(8));
        let w0 = vreinterpretq_s8_u8(vorrq_u8(
            vandq_u8(qs, mask0f),
            vandq_u8(vtstq_u8(vqtbl1q_u8(qh, tbl_lo), bit_mask), mask10),
        ));
        let w1 = vreinterpretq_s8_u8(vorrq_u8(
            vshrq_n_u8::<4>(qs),
            vandq_u8(vtstq_u8(vqtbl1q_u8(qh, tbl_hi), bit_mask), mask10),
        ));
        let a0 = vld1q_s8(ablk.qs.as_ptr());
        let a1 = vld1q_s8(ablk.qs.as_ptr().add(16));
        let dot = vdotq_s32(vdotq_s32(z, w0, a0), w1, a1);
        sumf += d_w * ablk.d * (vaddvq_s32(dot) as f32) + m_w * ablk.d_sum;
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot2_q5_1_q8_0_dotprod(
    w0: &[u8],
    w1: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 2] {
    use core::arch::aarch64::*;
    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    const TBL_LO: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    const TBL_HI: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    let nb = cols.div_ceil(32);
    let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
    let tbl_lo = vld1q_u8(TBL_LO.as_ptr());
    let tbl_hi = vld1q_u8(TBL_HI.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mask10 = vdupq_n_u8(0x10);
    let z = vdupq_n_s32(0);
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let wp0_base = w0.as_ptr();
    let wp1_base = w1.as_ptr();

    for (b, ablk) in act.iter().enumerate().take(nb) {
        let a0 = vld1q_s8(ablk.qs.as_ptr());
        let a1 = vld1q_s8(ablk.qs.as_ptr().add(16));
        let sum_a_da = ablk.d_sum;
        let p0 = wp0_base.add(b * 24);
        let qh0 = vreinterpretq_u8_u32(vdupq_n_u32(core::ptr::read_unaligned(
            p0.add(4) as *const u32
        )));
        let qs0 = vld1q_u8(p0.add(8));
        let u0 = vreinterpretq_s8_u8(vorrq_u8(
            vandq_u8(qs0, mask0f),
            vandq_u8(vtstq_u8(vqtbl1q_u8(qh0, tbl_lo), bit_mask), mask10),
        ));
        let u1 = vreinterpretq_s8_u8(vorrq_u8(
            vshrq_n_u8::<4>(qs0),
            vandq_u8(vtstq_u8(vqtbl1q_u8(qh0, tbl_hi), bit_mask), mask10),
        ));
        let d0 = vdotq_s32(vdotq_s32(z, u0, a0), u1, a1);

        let p1 = wp1_base.add(b * 24);
        let qh1 = vreinterpretq_u8_u32(vdupq_n_u32(core::ptr::read_unaligned(
            p1.add(4) as *const u32
        )));
        let qs1 = vld1q_u8(p1.add(8));
        let v0 = vreinterpretq_s8_u8(vorrq_u8(
            vandq_u8(qs1, mask0f),
            vandq_u8(vtstq_u8(vqtbl1q_u8(qh1, tbl_lo), bit_mask), mask10),
        ));
        let v1 = vreinterpretq_s8_u8(vorrq_u8(
            vshrq_n_u8::<4>(qs1),
            vandq_u8(vtstq_u8(vqtbl1q_u8(qh1, tbl_hi), bit_mask), mask10),
        ));
        let d1 = vdotq_s32(vdotq_s32(z, v0, a0), v1, a1);

        let dw0 = f16_to_f32(u16::from_le_bytes([*p0, *p0.add(1)]));
        let mw0 = f16_to_f32(u16::from_le_bytes([*p0.add(2), *p0.add(3)]));
        let dw1 = f16_to_f32(u16::from_le_bytes([*p1, *p1.add(1)]));
        let mw1 = f16_to_f32(u16::from_le_bytes([*p1.add(2), *p1.add(3)]));
        sum0 += dw0 * ablk.d * (vaddvq_s32(d0) as f32) + mw0 * sum_a_da;
        sum1 += dw1 * ablk.d * (vaddvq_s32(d1) as f32) + mw1 * sum_a_da;
    }
    [sum0, sum1]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot4_q5_1_q8_0_dotprod(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    const TBL_LO: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    const TBL_HI: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    let nb = cols.div_ceil(32);
    let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
    let tbl_lo = vld1q_u8(TBL_LO.as_ptr());
    let tbl_hi = vld1q_u8(TBL_HI.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mask10 = vdupq_n_u8(0x10);
    let z = vdupq_n_s32(0);
    let mut sum_v = vdupq_n_f32(0.0);
    let wp0 = w0.as_ptr();
    let wp1 = w1.as_ptr();
    let wp2 = w2.as_ptr();
    let wp3 = w3.as_ptr();

    for (b, ablk) in act.iter().enumerate().take(nb) {
        let a0 = vld1q_s8(ablk.qs.as_ptr());
        let a1 = vld1q_s8(ablk.qs.as_ptr().add(16));
        let da_v = vdupq_n_f32(ablk.d);
        let sum_a_da = ablk.d_sum;
        let boff = b * 24;

        macro_rules! q5_1_row_dot {
            ($base:expr) => {{
                let wp = $base.add(boff);
                let qh = vreinterpretq_u8_u32(vdupq_n_u32(core::ptr::read_unaligned(
                    wp.add(4) as *const u32
                )));
                let qs = vld1q_u8(wp.add(8));
                let wl = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(qs, mask0f),
                    vandq_u8(vtstq_u8(vqtbl1q_u8(qh, tbl_lo), bit_mask), mask10),
                ));
                let wh = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8::<4>(qs),
                    vandq_u8(vtstq_u8(vqtbl1q_u8(qh, tbl_hi), bit_mask), mask10),
                ));
                let dot = vdotq_s32(vdotq_s32(z, wl, a0), wh, a1);
                let d_bits = core::ptr::read_unaligned(wp as *const u16);
                let m_bits = core::ptr::read_unaligned(wp.add(2) as *const u16);
                (dot, d_bits, m_bits)
            }};
        }

        let (d0, dw0, mw0) = q5_1_row_dot!(wp0);
        let (d1, dw1, mw1) = q5_1_row_dot!(wp1);
        let (d2, dw2, mw2) = q5_1_row_dot!(wp2);
        let (d3, dw3, mw3) = q5_1_row_dot!(wp3);

        let sum4 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
        let d_v = vcvt_f32_f16(core::mem::transmute::<uint16x4_t, float16x4_t>(vld1_u16(
            [dw0, dw1, dw2, dw3].as_ptr(),
        )));
        let m_v = vcvt_f32_f16(core::mem::transmute::<uint16x4_t, float16x4_t>(vld1_u16(
            [mw0, mw1, mw2, mw3].as_ptr(),
        )));
        sum_v = vfmaq_f32(sum_v, vcvtq_f32_s32(sum4), vmulq_f32(d_v, da_v));
        sum_v = vfmaq_f32(sum_v, m_v, vdupq_n_f32(sum_a_da));
    }

    let mut out = [0.0f32; 4];
    vst1q_f32(out.as_mut_ptr(), sum_v);
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q5_1_q8_0_m4_dotprod(
    w_raw: &[u8],
    a0: &[Q8_0ActivationBlock],
    a1: &[Q8_0ActivationBlock],
    a2: &[Q8_0ActivationBlock],
    a3: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    const TBL_LO: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    const TBL_HI: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    let nb = cols.div_ceil(32);
    let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
    let tbl_lo = vld1q_u8(TBL_LO.as_ptr());
    let tbl_hi = vld1q_u8(TBL_HI.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mask10 = vdupq_n_u8(0x10);
    let z = vdupq_n_s32(0);
    let mut sum_v = vdupq_n_f32(0.0);
    let wp_base = w_raw.as_ptr();

    for b in 0..nb {
        let wp = wp_base.add(b * 24);
        let dw_v = vdupq_n_f32(f16_to_f32(u16::from_le_bytes([*wp, *wp.add(1)])));
        let mw_v = vdupq_n_f32(f16_to_f32(u16::from_le_bytes([*wp.add(2), *wp.add(3)])));
        let qh = vreinterpretq_u8_u32(vdupq_n_u32(core::ptr::read_unaligned(
            wp.add(4) as *const u32
        )));
        let qs = vld1q_u8(wp.add(8));
        let wl = vreinterpretq_s8_u8(vorrq_u8(
            vandq_u8(qs, mask0f),
            vandq_u8(vtstq_u8(vqtbl1q_u8(qh, tbl_lo), bit_mask), mask10),
        ));
        let wh = vreinterpretq_s8_u8(vorrq_u8(
            vshrq_n_u8::<4>(qs),
            vandq_u8(vtstq_u8(vqtbl1q_u8(qh, tbl_hi), bit_mask), mask10),
        ));

        macro_rules! act_dot_q5_1 {
            ($ab:expr) => {{
                let x0 = vld1q_s8($ab.qs.as_ptr());
                let x1 = vld1q_s8($ab.qs.as_ptr().add(16));
                vdotq_s32(vdotq_s32(z, wl, x0), wh, x1)
            }};
        }

        let d0 = act_dot_q5_1!(a0[b]);
        let d1 = act_dot_q5_1!(a1[b]);
        let d2 = act_dot_q5_1!(a2[b]);
        let d3 = act_dot_q5_1!(a3[b]);

        let sum4 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
        let da_v = vld1q_f32([a0[b].d, a1[b].d, a2[b].d, a3[b].d].as_ptr());
        let d_sum_v = vld1q_f32([a0[b].d_sum, a1[b].d_sum, a2[b].d_sum, a3[b].d_sum].as_ptr());
        sum_v = vfmaq_f32(sum_v, vcvtq_f32_s32(sum4), vmulq_f32(dw_v, da_v));
        sum_v = vfmaq_f32(sum_v, mw_v, d_sum_v);
    }

    let mut out = [0.0f32; 4];
    vst1q_f32(out.as_mut_ptr(), sum_v);
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vec_dot_q5_1_q8_0_neon(w_raw: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    const TBL_LO: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    const TBL_HI: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    let nb = cols.div_ceil(32);
    let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
    let tbl_lo = vld1q_u8(TBL_LO.as_ptr());
    let tbl_hi = vld1q_u8(TBL_HI.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mask10 = vdupq_n_u8(0x10);
    let mut sumf = 0.0f32;
    for (b, ablk) in act.iter().enumerate().take(nb) {
        let wp = w_raw.as_ptr().add(b * 24);
        let d_w = f16_to_f32(u16::from_le_bytes([*wp, *wp.add(1)]));
        let m_w = f16_to_f32(u16::from_le_bytes([*wp.add(2), *wp.add(3)]));
        let qh = vreinterpretq_u8_u32(vdupq_n_u32(core::ptr::read_unaligned(
            wp.add(4) as *const u32
        )));
        let qs = vld1q_u8(wp.add(8));
        let w0 = vreinterpretq_s8_u8(vorrq_u8(
            vandq_u8(qs, mask0f),
            vandq_u8(vtstq_u8(vqtbl1q_u8(qh, tbl_lo), bit_mask), mask10),
        ));
        let w1 = vreinterpretq_s8_u8(vorrq_u8(
            vshrq_n_u8::<4>(qs),
            vandq_u8(vtstq_u8(vqtbl1q_u8(qh, tbl_hi), bit_mask), mask10),
        ));
        let a0 = vld1q_s8(ablk.qs.as_ptr());
        let a1 = vld1q_s8(ablk.qs.as_ptr().add(16));
        let p0 = vpaddlq_s16(vaddq_s16(
            vmull_s8(vget_low_s8(w0), vget_low_s8(a0)),
            vmull_high_s8(w0, a0),
        ));
        let p1 = vpaddlq_s16(vaddq_s16(
            vmull_s8(vget_low_s8(w1), vget_low_s8(a1)),
            vmull_high_s8(w1, a1),
        ));
        let sum_a = vaddvq_s32(vpaddlq_s16(vaddq_s16(
            vmovl_s8(vget_low_s8(a0)),
            vmovl_s8(vget_high_s8(a0)),
        ))) + vaddvq_s32(vpaddlq_s16(vaddq_s16(
            vmovl_s8(vget_low_s8(a1)),
            vmovl_s8(vget_high_s8(a1)),
        )));
        let sumi = vaddvq_s32(vaddq_s32(p0, p1));
        sumf += ablk.d * (d_w * (sumi as f32) + m_w * (sum_a as f32));
    }
    sumf
}

// =========================================================================
// IQ4_NL x Q8_0 kernels
// =========================================================================

pub fn vec_dot_iq4_nl_q8_0_scalar(w_raw: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    let nb = cols.div_ceil(32);
    let mut sumf = 0.0f32;
    for (b, ablk) in act.iter().enumerate().take(nb) {
        let blk = &w_raw[b * 18..(b + 1) * 18];
        let d_w = f16_to_f32(read_u16(&blk[0..2]));
        let qs = &blk[2..18];
        let mut sumi = 0i32;
        for j in 0..16 {
            let w0 = KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as i32;
            let w1 = KVALUES_IQ4NL[(qs[j] >> 4) as usize] as i32;
            sumi += w0 * (ablk.qs[j] as i32) + w1 * (ablk.qs[16 + j] as i32);
        }
        sumf += d_w * ablk.d * (sumi as f32);
    }
    sumf
}

pub fn vec_dot_iq4_nl_q8_0(w_raw: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_iq4_nl_q8_0_dotprod(w_raw, act, cols) };
        }
        unsafe { vec_dot_iq4_nl_q8_0_neon(w_raw, act, cols) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    vec_dot_iq4_nl_q8_0_scalar(w_raw, act, cols)
}

pub fn vec_dot2_iq4_nl_q8_0(
    w0: &[u8],
    w1: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 2] {
    [
        vec_dot_iq4_nl_q8_0(w0, act, cols),
        vec_dot_iq4_nl_q8_0(w1, act, cols),
    ]
}

pub fn vec_dot4_iq4_nl_q8_0(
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
            return unsafe { vec_dot4_iq4_nl_q8_0_dotprod(w0, w1, w2, w3, act, cols) };
        }
    }
    [
        vec_dot_iq4_nl_q8_0(w0, act, cols),
        vec_dot_iq4_nl_q8_0(w1, act, cols),
        vec_dot_iq4_nl_q8_0(w2, act, cols),
        vec_dot_iq4_nl_q8_0(w3, act, cols),
    ]
}

pub fn vec_dot_iq4_nl_q8_0_m2(
    w_raw: &[u8],
    a0: &[Q8_0ActivationBlock],
    a1: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 2] {
    [
        vec_dot_iq4_nl_q8_0(w_raw, a0, cols),
        vec_dot_iq4_nl_q8_0(w_raw, a1, cols),
    ]
}

pub fn vec_dot_iq4_nl_q8_0_m4(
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
            return unsafe { vec_dot_iq4_nl_q8_0_m4_dotprod(w_raw, a0, a1, a2, a3, cols) };
        }
    }
    [
        vec_dot_iq4_nl_q8_0(w_raw, a0, cols),
        vec_dot_iq4_nl_q8_0(w_raw, a1, cols),
        vec_dot_iq4_nl_q8_0(w_raw, a2, cols),
        vec_dot_iq4_nl_q8_0(w_raw, a3, cols),
    ]
}

pub fn vec_dot_iq4_nl_q8_0_m8(
    w_raw: &[u8],
    acts: [&[Q8_0ActivationBlock]; 8],
    cols: usize,
) -> [f32; 8] {
    let lo = vec_dot_iq4_nl_q8_0_m4(w_raw, acts[0], acts[1], acts[2], acts[3], cols);
    let hi = vec_dot_iq4_nl_q8_0_m4(w_raw, acts[4], acts[5], acts[6], acts[7], cols);
    [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_iq4_nl_q8_0_dotprod(
    w_raw: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let tbl = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mut sumf = 0.0f32;
    for (b, ablk) in act.iter().enumerate().take(nb) {
        let wp = w_raw.as_ptr().add(b * 18);
        let d_w = f16_to_f32(u16::from_le_bytes([*wp, *wp.add(1)]));
        let q = vld1q_u8(wp.add(2));
        let w0 = vqtbl1q_s8(tbl, vandq_u8(q, mask0f));
        let w1 = vqtbl1q_s8(tbl, vshrq_n_u8::<4>(q));
        let ap = ablk.qs.as_ptr();
        let a0 = vld1q_s8(ap);
        let a1 = vld1q_s8(ap.add(16));
        let dot = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, a0), w1, a1);
        sumf += d_w * ablk.d * (vaddvq_s32(dot) as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot4_iq4_nl_q8_0_dotprod(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let tbl = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    for (b, ablk) in act.iter().enumerate().take(nb) {
        let ap = ablk.qs.as_ptr();
        let a0 = vld1q_s8(ap);
        let a1 = vld1q_s8(ap.add(16));
        let da = ablk.d;

        macro_rules! row_acc {
            ($w:expr, $sum:expr) => {{
                let wp = $w.as_ptr().add(b * 18);
                let dw = f16_to_f32(u16::from_le_bytes([*wp, *wp.add(1)]));
                let q = vld1q_u8(wp.add(2));
                let wl = vqtbl1q_s8(tbl, vandq_u8(q, mask0f));
                let wh = vqtbl1q_s8(tbl, vshrq_n_u8::<4>(q));
                let dot = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl, a0), wh, a1);
                $sum += dw * da * (vaddvq_s32(dot) as f32);
            }};
        }
        row_acc!(w0, s0);
        row_acc!(w1, s1);
        row_acc!(w2, s2);
        row_acc!(w3, s3);
    }
    [s0, s1, s2, s3]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_iq4_nl_q8_0_m4_dotprod(
    w_raw: &[u8],
    a0: &[Q8_0ActivationBlock],
    a1: &[Q8_0ActivationBlock],
    a2: &[Q8_0ActivationBlock],
    a3: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let tbl = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mut sum = [0.0f32; 4];
    for b in 0..nb {
        let wp = w_raw.as_ptr().add(b * 18);
        let d_w = f16_to_f32(u16::from_le_bytes([*wp, *wp.add(1)]));
        let q = vld1q_u8(wp.add(2));
        let wl = vqtbl1q_s8(tbl, vandq_u8(q, mask0f));
        let wh = vqtbl1q_s8(tbl, vshrq_n_u8::<4>(q));
        let acts = [&a0[b], &a1[b], &a2[b], &a3[b]];
        for (k, ab) in acts.iter().enumerate() {
            let ap = ab.qs.as_ptr();
            let v0 = vld1q_s8(ap);
            let v1 = vld1q_s8(ap.add(16));
            let dot = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl, v0), wh, v1);
            sum[k] += d_w * ab.d * (vaddvq_s32(dot) as f32);
        }
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vec_dot_iq4_nl_q8_0_neon(w_raw: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let tbl = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mut sumf = 0.0f32;
    for (b, ablk) in act.iter().enumerate().take(nb) {
        let wp = w_raw.as_ptr().add(b * 18);
        let d_w = f16_to_f32(u16::from_le_bytes([*wp, *wp.add(1)]));
        let q = vld1q_u8(wp.add(2));
        let w0 = vqtbl1q_s8(tbl, vandq_u8(q, mask0f));
        let w1 = vqtbl1q_s8(tbl, vshrq_n_u8::<4>(q));
        let ap = ablk.qs.as_ptr();
        let a0 = vld1q_s8(ap);
        let a1 = vld1q_s8(ap.add(16));
        let p0 = vpaddlq_s16(vaddq_s16(
            vmull_s8(vget_low_s8(w0), vget_low_s8(a0)),
            vmull_s8(vget_high_s8(w0), vget_high_s8(a0)),
        ));
        let p1 = vpaddlq_s16(vaddq_s16(
            vmull_s8(vget_low_s8(w1), vget_low_s8(a1)),
            vmull_s8(vget_high_s8(w1), vget_high_s8(a1)),
        ));
        let sumi = vaddvq_s32(vaddq_s32(p0, p1));
        sumf += d_w * ablk.d * (sumi as f32);
    }
    sumf
}

// =========================================================================
// IQ4_XS x Q8_K kernels
// =========================================================================

pub fn vec_dot_iq4_xs_q8_k_scalar(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    let nb = cols.div_ceil(256);
    let mut sumf = 0.0f32;
    for (b, ablk) in act.iter().enumerate().take(nb) {
        let blk = &w_raw[b * 136..(b + 1) * 136];
        let d_w = f16_to_f32(read_u16(&blk[0..2]));
        let scales_h = read_u16(&blk[2..4]);
        let scales_l = &blk[4..8];
        let qs_all = &blk[8..136];
        let mut sumi = 0i32;
        for ib in 0..8 {
            let ls = iq4_xs_subblock_scale(scales_h, scales_l, ib);
            let qs = &qs_all[ib * 16..(ib + 1) * 16];
            let a_sub = &ablk.qs[ib * 32..(ib + 1) * 32];
            let mut s_ib = 0i32;
            for j in 0..16 {
                let w0 = KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as i32;
                let w1 = KVALUES_IQ4NL[(qs[j] >> 4) as usize] as i32;
                s_ib += w0 * (a_sub[j] as i32) + w1 * (a_sub[16 + j] as i32);
            }
            sumi += ls * s_ib;
        }
        sumf += d_w * ablk.d * (sumi as f32);
    }
    sumf
}

pub fn vec_dot_iq4_xs_q8_k(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_iq4_xs_q8_k_dotprod(w_raw, act, cols) };
        }
        unsafe { vec_dot_iq4_xs_q8_k_neon(w_raw, act, cols) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    vec_dot_iq4_xs_q8_k_scalar(w_raw, act, cols)
}

pub fn vec_dot2_iq4_xs_q8_k(
    w0: &[u8],
    w1: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 2] {
    [
        vec_dot_iq4_xs_q8_k(w0, act, cols),
        vec_dot_iq4_xs_q8_k(w1, act, cols),
    ]
}

pub fn vec_dot4_iq4_xs_q8_k(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    [
        vec_dot_iq4_xs_q8_k(w0, act, cols),
        vec_dot_iq4_xs_q8_k(w1, act, cols),
        vec_dot_iq4_xs_q8_k(w2, act, cols),
        vec_dot_iq4_xs_q8_k(w3, act, cols),
    ]
}

pub fn vec_dot_iq4_xs_q8_k_m2(
    w_raw: &[u8],
    a0: &[Q8_KActivationBlock],
    a1: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 2] {
    [
        vec_dot_iq4_xs_q8_k(w_raw, a0, cols),
        vec_dot_iq4_xs_q8_k(w_raw, a1, cols),
    ]
}

/// Clean-room compatibility alias for unsloth dynamic `UD-IQ4_XS` 136-byte superblocks.
pub fn vec_dot_ud_iq4_xs_q8_k(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    vec_dot_iq4_xs_q8_k(w_raw, act, cols)
}

/// Clean-room signed-Hadamard `Q2_0` block format (2.5 bpw: 2-byte `f16` scale + 8 bytes of 2-bit
/// symmetric levels `{-1.5, -0.5, +0.5, +1.5}` per 32 weights in the Rademacher-Hadamard basis).
pub const HADAMARD_Q2_0_BLOCK_BYTES: usize = 10;
pub const HADAMARD_Q2_0_BLOCK_ELEMS: usize = 32;

#[inline(always)]
fn rademacher_sign(seed: u64, idx: usize) -> f32 {
    let mut x = seed ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    if ((x ^ (x >> 31)) & 1) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// In-place normalized Fast Walsh-Hadamard Transform over a 32-element block (`1 / sqrt(32)`).
pub fn fwht32_inplace(x: &mut [f32; 32]) {
    let mut len = 1usize;
    while len < 32 {
        let step = len * 2;
        let mut i = 0usize;
        while i < 32 {
            for j in 0..len {
                let u = x[i + j];
                let v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
            i += step;
        }
        len = step;
    }
    let inv_sqrt_32 = 1.0f32 / (32.0f32).sqrt();
    for v in x.iter_mut() {
        *v *= inv_sqrt_32;
    }
}

/// Quantize `src` (multiple of 32 elements) using deterministic signed-Hadamard `Q2_0`.
pub fn quantize_row_hadamard_q2_0(src: &[f32], seed: u64) -> Vec<u8> {
    let nb = src.len().div_ceil(32);
    let mut out = Vec::with_capacity(nb * HADAMARD_Q2_0_BLOCK_BYTES);
    for (b, chunk) in src.chunks(32).enumerate() {
        let mut rot = [0.0f32; 32];
        for (j, &v) in chunk.iter().enumerate() {
            rot[j] = v * rademacher_sign(seed, b * 32 + j);
        }
        fwht32_inplace(&mut rot);
        let amax = rot.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d_bits = f32_to_f16(amax / 1.5);
        let d = f16_to_f32(d_bits);
        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&d_bits.to_le_bytes());
        let mut qs = [0u8; 8];
        for (j, &val) in rot.iter().enumerate() {
            let scaled = val * inv_d;
            let code: u8 = if scaled < -1.0 {
                0
            } else if scaled < 0.0 {
                1
            } else if scaled < 1.0 {
                2
            } else {
                3
            };
            qs[j / 4] |= code << (2 * (j % 4));
        }
        out.extend_from_slice(&qs);
    }
    out
}

/// Dequantize a signed-Hadamard `Q2_0` row back into `out[..numel]`.
pub fn dequant_hadamard_q2_0(raw: &[u8], numel: usize, seed: u64, out: &mut [f32]) {
    let nb = numel.div_ceil(32);
    const LEVELS: [f32; 4] = [-1.5, -0.5, 0.5, 1.5];
    for b in 0..nb {
        let blk = &raw[b * HADAMARD_Q2_0_BLOCK_BYTES..(b + 1) * HADAMARD_Q2_0_BLOCK_BYTES];
        let d = f16_to_f32(read_u16(&blk[0..2]));
        let qs = &blk[2..10];
        let mut rot = [0.0f32; 32];
        for (j, r) in rot.iter_mut().enumerate() {
            let code = (qs[j / 4] >> (2 * (j % 4))) & 0x03;
            *r = d * LEVELS[code as usize];
        }
        // FWHT is self-inverse up to scaling (already normalized by 1/sqrt(32)).
        fwht32_inplace(&mut rot);
        let base = b * 32;
        for j in 0..32 {
            if base + j < numel {
                out[base + j] = rot[j] * rademacher_sign(seed, base + j);
            }
        }
    }
}

/// Compute `⟨w, x⟩` directly in the orthogonal signed-Hadamard domain without materializing `w`.
pub fn vec_dot_hadamard_q2_0_f32(w_raw: &[u8], act: &[f32], seed: u64) -> f32 {
    const LEVELS: [f32; 4] = [-1.5, -0.5, 0.5, 1.5];
    let nb = act.len().div_ceil(32);
    let mut sum = 0.0f32;
    for (b, chunk) in act.chunks(32).enumerate().take(nb) {
        let blk = &w_raw[b * HADAMARD_Q2_0_BLOCK_BYTES..(b + 1) * HADAMARD_Q2_0_BLOCK_BYTES];
        let d = f16_to_f32(read_u16(&blk[0..2]));
        let qs = &blk[2..10];
        let mut x_rot = [0.0f32; 32];
        for (j, &v) in chunk.iter().enumerate() {
            x_rot[j] = v * rademacher_sign(seed, b * 32 + j);
        }
        fwht32_inplace(&mut x_rot);
        let mut bdot = 0.0f32;
        for (j, &xr) in x_rot.iter().enumerate() {
            let code = (qs[j / 4] >> (2 * (j % 4))) & 0x03;
            bdot += LEVELS[code as usize] * xr;
        }
        sum += d * bdot;
    }
    sum
}

pub fn vec_dot_iq4_xs_q8_k_m4(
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
            return unsafe { vec_dot_iq4_xs_q8_k_m4_dotprod(w_raw, a0, a1, a2, a3, cols) };
        }
    }
    [
        vec_dot_iq4_xs_q8_k(w_raw, a0, cols),
        vec_dot_iq4_xs_q8_k(w_raw, a1, cols),
        vec_dot_iq4_xs_q8_k(w_raw, a2, cols),
        vec_dot_iq4_xs_q8_k(w_raw, a3, cols),
    ]
}

pub fn vec_dot_iq4_xs_q8_k_m8(
    w_raw: &[u8],
    acts: [&[Q8_KActivationBlock]; 8],
    cols: usize,
) -> [f32; 8] {
    let lo = vec_dot_iq4_xs_q8_k_m4(w_raw, acts[0], acts[1], acts[2], acts[3], cols);
    let hi = vec_dot_iq4_xs_q8_k_m4(w_raw, acts[4], acts[5], acts[6], acts[7], cols);
    [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_iq4_xs_q8_k_dotprod(
    w_raw: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let tbl = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mut sumf = 0.0f32;
    for (b, ablk) in act.iter().enumerate().take(nb) {
        let wp = w_raw.as_ptr().add(b * 136);
        let d_w = f16_to_f32(u16::from_le_bytes([*wp, *wp.add(1)]));
        let scales_h = u16::from_le_bytes([*wp.add(2), *wp.add(3)]);
        let scales_l = core::slice::from_raw_parts(wp.add(4), 4);
        let mut sumi = 0i32;
        for ib in 0..8 {
            let ls = iq4_xs_subblock_scale(scales_h, scales_l, ib);
            let q = vld1q_u8(wp.add(8 + ib * 16));
            let w0 = vqtbl1q_s8(tbl, vandq_u8(q, mask0f));
            let w1 = vqtbl1q_s8(tbl, vshrq_n_u8::<4>(q));
            let ap = ablk.qs.as_ptr().add(ib * 32);
            let a0 = vld1q_s8(ap);
            let a1 = vld1q_s8(ap.add(16));
            let dot = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, a0), w1, a1);
            sumi += ls * vaddvq_s32(dot);
        }
        sumf += d_w * ablk.d * (sumi as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_iq4_xs_q8_k_m4_dotprod(
    w_raw: &[u8],
    a0: &[Q8_KActivationBlock],
    a1: &[Q8_KActivationBlock],
    a2: &[Q8_KActivationBlock],
    a3: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let tbl = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mut sumf = [0.0f32; 4];
    for b in 0..nb {
        let wp = w_raw.as_ptr().add(b * 136);
        let d_w = f16_to_f32(u16::from_le_bytes([*wp, *wp.add(1)]));
        let scales_h = u16::from_le_bytes([*wp.add(2), *wp.add(3)]);
        let scales_l = core::slice::from_raw_parts(wp.add(4), 4);
        let mut sumi = [0i32; 4];
        for ib in 0..8 {
            let ls = iq4_xs_subblock_scale(scales_h, scales_l, ib);
            let q = vld1q_u8(wp.add(8 + ib * 16));
            let wl = vqtbl1q_s8(tbl, vandq_u8(q, mask0f));
            let wh = vqtbl1q_s8(tbl, vshrq_n_u8::<4>(q));
            let acts = [&a0[b], &a1[b], &a2[b], &a3[b]];
            for (k, ab) in acts.iter().enumerate() {
                let ap = ab.qs.as_ptr().add(ib * 32);
                let v0 = vld1q_s8(ap);
                let v1 = vld1q_s8(ap.add(16));
                let dot = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wl, v0), wh, v1);
                sumi[k] += ls * vaddvq_s32(dot);
            }
        }
        let da = [a0[b].d, a1[b].d, a2[b].d, a3[b].d];
        for k in 0..4 {
            sumf[k] += d_w * da[k] * (sumi[k] as f32);
        }
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vec_dot_iq4_xs_q8_k_neon(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let tbl = vld1q_s8(KVALUES_IQ4NL.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mut sumf = 0.0f32;
    for (b, ablk) in act.iter().enumerate().take(nb) {
        let wp = w_raw.as_ptr().add(b * 136);
        let d_w = f16_to_f32(u16::from_le_bytes([*wp, *wp.add(1)]));
        let scales_h = u16::from_le_bytes([*wp.add(2), *wp.add(3)]);
        let scales_l = core::slice::from_raw_parts(wp.add(4), 4);
        let mut sumi = 0i32;
        for ib in 0..8 {
            let ls = iq4_xs_subblock_scale(scales_h, scales_l, ib);
            let q = vld1q_u8(wp.add(8 + ib * 16));
            let w0 = vqtbl1q_s8(tbl, vandq_u8(q, mask0f));
            let w1 = vqtbl1q_s8(tbl, vshrq_n_u8::<4>(q));
            let ap = ablk.qs.as_ptr().add(ib * 32);
            let a0 = vld1q_s8(ap);
            let a1 = vld1q_s8(ap.add(16));
            let p0 = vpaddlq_s16(vaddq_s16(
                vmull_s8(vget_low_s8(w0), vget_low_s8(a0)),
                vmull_s8(vget_high_s8(w0), vget_high_s8(a0)),
            ));
            let p1 = vpaddlq_s16(vaddq_s16(
                vmull_s8(vget_low_s8(w1), vget_low_s8(a1)),
                vmull_s8(vget_high_s8(w1), vget_high_s8(a1)),
            ));
            sumi += ls * vaddvq_s32(vaddq_s32(p0, p1));
        }
        sumf += d_w * ablk.d * (sumi as f32);
    }
    sumf
}

// =========================================================================
// Q2_K x Q8_K kernels
// =========================================================================

pub fn vec_dot_q2_k_q8_k_scalar(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    let nb = cols.div_ceil(256);
    let mut sumf = 0.0f32;
    for (b, ablk) in act.iter().enumerate().take(nb) {
        let blk = &w_raw[b * 84..(b + 1) * 84];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d_w = f16_to_f32(read_u16(&blk[80..82]));
        let dmin_w = f16_to_f32(read_u16(&blk[82..84]));

        let mut is = 0usize;
        let mut sumi_sc = 0i32;
        let mut sumi_m = 0i32;
        for n in 0..2 {
            let q = &qs[n * 32..(n + 1) * 32];
            for shift in [0u8, 2, 4, 6] {
                for half in 0..2 {
                    let sc = scales[is];
                    let dl = (sc & 0x0F) as i32;
                    let ml = (sc >> 4) as i32;
                    let q_off = half * 16;
                    let a_off = is * 16;
                    let mut s16 = 0i32;
                    for l in 0..16 {
                        s16 += (((q[q_off + l] >> shift) & 3) as i32) * (ablk.qs[a_off + l] as i32);
                    }
                    sumi_sc += dl * s16;
                    sumi_m += ml * ablk.bsums[is];
                    is += 1;
                }
            }
        }
        sumf += ablk.d * (d_w * (sumi_sc as f32) - dmin_w * (sumi_m as f32));
    }
    sumf
}

pub fn vec_dot_q2_k_q8_k(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q2_k_q8_k_dotprod(w_raw, act, cols) };
        }
    }
    vec_dot_q2_k_q8_k_scalar(w_raw, act, cols)
}

pub fn vec_dot2_q2_k_q8_k(
    w0: &[u8],
    w1: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 2] {
    [
        vec_dot_q2_k_q8_k(w0, act, cols),
        vec_dot_q2_k_q8_k(w1, act, cols),
    ]
}

pub fn vec_dot4_q2_k_q8_k(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    [
        vec_dot_q2_k_q8_k(w0, act, cols),
        vec_dot_q2_k_q8_k(w1, act, cols),
        vec_dot_q2_k_q8_k(w2, act, cols),
        vec_dot_q2_k_q8_k(w3, act, cols),
    ]
}

pub fn vec_dot_q2_k_q8_k_m2(
    w_raw: &[u8],
    a0: &[Q8_KActivationBlock],
    a1: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 2] {
    [
        vec_dot_q2_k_q8_k(w_raw, a0, cols),
        vec_dot_q2_k_q8_k(w_raw, a1, cols),
    ]
}

pub fn vec_dot_q2_k_q8_k_m4(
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
            return unsafe { vec_dot_q2_k_q8_k_m4_dotprod(w_raw, a0, a1, a2, a3, cols) };
        }
    }
    [
        vec_dot_q2_k_q8_k(w_raw, a0, cols),
        vec_dot_q2_k_q8_k(w_raw, a1, cols),
        vec_dot_q2_k_q8_k(w_raw, a2, cols),
        vec_dot_q2_k_q8_k(w_raw, a3, cols),
    ]
}

pub fn vec_dot_q2_k_q8_k_m8(
    w_raw: &[u8],
    acts: [&[Q8_KActivationBlock]; 8],
    cols: usize,
) -> [f32; 8] {
    let lo = vec_dot_q2_k_q8_k_m4(w_raw, acts[0], acts[1], acts[2], acts[3], cols);
    let hi = vec_dot_q2_k_q8_k_m4(w_raw, acts[4], acts[5], acts[6], acts[7], cols);
    [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q2_k_q8_k_dotprod(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mask3 = vdupq_n_u8(3);
    let mut sumf = 0.0f32;
    for b in 0..nb {
        let wp = w_raw.as_ptr().add(b * 84);
        let d_w = f16_to_f32(u16::from_le_bytes([*wp.add(80), *wp.add(81)]));
        let dmin_w = f16_to_f32(u16::from_le_bytes([*wp.add(82), *wp.add(83)]));
        let mut is = 0usize;
        let mut sumi_sc = 0i32;
        let mut sumi_m = 0i32;
        for n in 0..2 {
            let q0 = vld1q_u8(wp.add(16 + n * 32));
            let q1 = vld1q_u8(wp.add(16 + n * 32 + 16));
            macro_rules! step_shift {
                ($w0:expr, $w1:expr) => {{
                    let w_lo = vreinterpretq_s8_u8(vandq_u8($w0, mask3));
                    let w_hi = vreinterpretq_s8_u8(vandq_u8($w1, mask3));

                    let sc0 = *wp.add(is);
                    let a0 = vld1q_s8(act[b].qs.as_ptr().add(is * 16));
                    let d0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, a0));
                    sumi_sc += ((sc0 & 0x0F) as i32) * d0;
                    sumi_m += ((sc0 >> 4) as i32) * act[b].bsums[is];
                    is += 1;

                    let sc1 = *wp.add(is);
                    let a1 = vld1q_s8(act[b].qs.as_ptr().add(is * 16));
                    let d1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w_hi, a1));
                    sumi_sc += ((sc1 & 0x0F) as i32) * d1;
                    sumi_m += ((sc1 >> 4) as i32) * act[b].bsums[is];
                    is += 1;
                }};
            }
            step_shift!(q0, q1);
            step_shift!(vshrq_n_u8::<2>(q0), vshrq_n_u8::<2>(q1));
            step_shift!(vshrq_n_u8::<4>(q0), vshrq_n_u8::<4>(q1));
            step_shift!(vshrq_n_u8::<6>(q0), vshrq_n_u8::<6>(q1));
        }
        sumf += act[b].d * (d_w * (sumi_sc as f32) - dmin_w * (sumi_m as f32));
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q2_k_q8_k_m4_dotprod(
    w_raw: &[u8],
    a0: &[Q8_KActivationBlock],
    a1: &[Q8_KActivationBlock],
    a2: &[Q8_KActivationBlock],
    a3: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mask3 = vdupq_n_u8(3);
    let mut sumf = [0.0f32; 4];
    for b in 0..nb {
        let wp = w_raw.as_ptr().add(b * 84);
        let d_w = f16_to_f32(u16::from_le_bytes([*wp.add(80), *wp.add(81)]));
        let dmin_w = f16_to_f32(u16::from_le_bytes([*wp.add(82), *wp.add(83)]));
        let acts = [&a0[b], &a1[b], &a2[b], &a3[b]];
        let mut sumi_sc = [0i32; 4];
        let mut sumi_m = [0i32; 4];
        let mut is = 0usize;
        for n in 0..2 {
            let q0 = vld1q_u8(wp.add(16 + n * 32));
            let q1 = vld1q_u8(wp.add(16 + n * 32 + 16));
            macro_rules! step_shift {
                ($w0:expr, $w1:expr) => {{
                    let w_lo = vreinterpretq_s8_u8(vandq_u8($w0, mask3));
                    let w_hi = vreinterpretq_s8_u8(vandq_u8($w1, mask3));
                    let sc0 = *wp.add(is);
                    let dl0 = (sc0 & 0x0F) as i32;
                    let ml0 = (sc0 >> 4) as i32;
                    let sc1 = *wp.add(is + 1);
                    let dl1 = (sc1 & 0x0F) as i32;
                    let ml1 = (sc1 >> 4) as i32;
                    for (k, ab) in acts.iter().enumerate() {
                        let va0 = vld1q_s8(ab.qs.as_ptr().add(is * 16));
                        let va1 = vld1q_s8(ab.qs.as_ptr().add((is + 1) * 16));
                        let d0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, va0));
                        let d1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w_hi, va1));
                        sumi_sc[k] += dl0 * d0 + dl1 * d1;
                        sumi_m[k] += ml0 * ab.bsums[is] + ml1 * ab.bsums[is + 1];
                    }
                    is += 2;
                }};
            }
            step_shift!(q0, q1);
            step_shift!(vshrq_n_u8::<2>(q0), vshrq_n_u8::<2>(q1));
            step_shift!(vshrq_n_u8::<4>(q0), vshrq_n_u8::<4>(q1));
            step_shift!(vshrq_n_u8::<6>(q0), vshrq_n_u8::<6>(q1));
        }
        for (k, ab) in acts.iter().enumerate() {
            sumf[k] += ab.d * (d_w * (sumi_sc[k] as f32) - dmin_w * (sumi_m[k] as f32));
        }
    }
    sumf
}

// =========================================================================
// Q3_K x Q8_K kernels
// =========================================================================

pub fn vec_dot_q3_k_q8_k_scalar(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    let nb = cols.div_ceil(256);
    let mut sumf = 0.0f32;
    for (b, ablk) in act.iter().enumerate().take(nb) {
        let blk = &w_raw[b * 110..(b + 1) * 110];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let scales = unpack_q3_k_scales(&blk[96..108]);
        let d_all = f16_to_f32(read_u16(&blk[108..110]));

        let mut is = 0usize;
        let mut sumi = 0i32;
        for n in 0..2 {
            let q = &qs[n * 32..(n + 1) * 32];
            let m_base = 1u8 << (4 * n);
            for j in 0..4 {
                let shift = j * 2;
                let m = m_base << j;
                for half16 in 0..2 {
                    let off = half16 * 16;
                    let a_sub = &ablk.qs[is * 16..(is + 1) * 16];
                    let mut s16 = 0i32;
                    for l in 0..16 {
                        let q2 = ((q[off + l] >> shift) & 3) as i32;
                        let hsub = if (hmask[off + l] & m) == 0 { 4 } else { 0 };
                        s16 += (q2 - hsub) * (a_sub[l] as i32);
                    }
                    sumi += (scales[is] as i32) * s16;
                    is += 1;
                }
            }
        }
        sumf += d_all * ablk.d * (sumi as f32);
    }
    sumf
}

pub fn vec_dot_q3_k_q8_k(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_q3_k_q8_k_dotprod(w_raw, act, cols) };
        }
    }
    vec_dot_q3_k_q8_k_scalar(w_raw, act, cols)
}

pub fn vec_dot2_q3_k_q8_k(
    w0: &[u8],
    w1: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 2] {
    [
        vec_dot_q3_k_q8_k(w0, act, cols),
        vec_dot_q3_k_q8_k(w1, act, cols),
    ]
}

pub fn vec_dot4_q3_k_q8_k(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    [
        vec_dot_q3_k_q8_k(w0, act, cols),
        vec_dot_q3_k_q8_k(w1, act, cols),
        vec_dot_q3_k_q8_k(w2, act, cols),
        vec_dot_q3_k_q8_k(w3, act, cols),
    ]
}

pub fn vec_dot_q3_k_q8_k_m2(
    w_raw: &[u8],
    a0: &[Q8_KActivationBlock],
    a1: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 2] {
    [
        vec_dot_q3_k_q8_k(w_raw, a0, cols),
        vec_dot_q3_k_q8_k(w_raw, a1, cols),
    ]
}

pub fn vec_dot_q3_k_q8_k_m4(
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
            return unsafe { vec_dot_q3_k_q8_k_m4_dotprod(w_raw, a0, a1, a2, a3, cols) };
        }
    }
    [
        vec_dot_q3_k_q8_k(w_raw, a0, cols),
        vec_dot_q3_k_q8_k(w_raw, a1, cols),
        vec_dot_q3_k_q8_k(w_raw, a2, cols),
        vec_dot_q3_k_q8_k(w_raw, a3, cols),
    ]
}

pub fn vec_dot_q3_k_q8_k_m8(
    w_raw: &[u8],
    acts: [&[Q8_KActivationBlock]; 8],
    cols: usize,
) -> [f32; 8] {
    let lo = vec_dot_q3_k_q8_k_m4(w_raw, acts[0], acts[1], acts[2], acts[3], cols);
    let hi = vec_dot_q3_k_q8_k_m4(w_raw, acts[4], acts[5], acts[6], acts[7], cols);
    [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q3_k_q8_k_dotprod(w_raw: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mask3 = vdupq_n_u8(3);
    let four = vdupq_n_u8(4);
    let mut sumf = 0.0f32;
    for b in 0..nb {
        let wp = w_raw.as_ptr().add(b * 110);
        let h0 = vld1q_u8(wp);
        let h1 = vld1q_u8(wp.add(16));
        let scales = unpack_q3_k_scales(core::slice::from_raw_parts(wp.add(96), 12));
        let d_all = f16_to_f32(u16::from_le_bytes([*wp.add(108), *wp.add(109)]));
        let mut is = 0usize;
        let mut sumi = 0i32;
        for n in 0..2 {
            let q0 = vld1q_u8(wp.add(32 + n * 32));
            let q1 = vld1q_u8(wp.add(32 + n * 32 + 16));
            let m_base = 1u8 << (4 * n);
            macro_rules! step_q3 {
                ($j:literal, $w0:expr, $w1:expr) => {{
                    let m = vdupq_n_u8(m_base << $j);
                    let hsub0 = vandq_u8(vmvnq_u8(vtstq_u8(h0, m)), four);
                    let hsub1 = vandq_u8(vmvnq_u8(vtstq_u8(h1, m)), four);
                    let w_lo = vreinterpretq_s8_u8(vsubq_u8(vandq_u8($w0, mask3), hsub0));
                    let w_hi = vreinterpretq_s8_u8(vsubq_u8(vandq_u8($w1, mask3), hsub1));
                    let a_lo = vld1q_s8(act[b].qs.as_ptr().add(is * 16));
                    let a_hi = vld1q_s8(act[b].qs.as_ptr().add((is + 1) * 16));
                    let d0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, a_lo));
                    let d1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w_hi, a_hi));
                    sumi += (scales[is] as i32) * d0 + (scales[is + 1] as i32) * d1;
                    is += 2;
                }};
            }
            step_q3!(0, q0, q1);
            step_q3!(1, vshrq_n_u8::<2>(q0), vshrq_n_u8::<2>(q1));
            step_q3!(2, vshrq_n_u8::<4>(q0), vshrq_n_u8::<4>(q1));
            step_q3!(3, vshrq_n_u8::<6>(q0), vshrq_n_u8::<6>(q1));
        }
        sumf += d_all * act[b].d * (sumi as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_q3_k_q8_k_m4_dotprod(
    w_raw: &[u8],
    a0: &[Q8_KActivationBlock],
    a1: &[Q8_KActivationBlock],
    a2: &[Q8_KActivationBlock],
    a3: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let mask3 = vdupq_n_u8(3);
    let four = vdupq_n_u8(4);
    let mut sumf = [0.0f32; 4];
    for b in 0..nb {
        let wp = w_raw.as_ptr().add(b * 110);
        let h0 = vld1q_u8(wp);
        let h1 = vld1q_u8(wp.add(16));
        let scales = unpack_q3_k_scales(core::slice::from_raw_parts(wp.add(96), 12));
        let d_all = f16_to_f32(u16::from_le_bytes([*wp.add(108), *wp.add(109)]));
        let acts = [&a0[b], &a1[b], &a2[b], &a3[b]];
        let mut sumi = [0i32; 4];
        let mut is = 0usize;
        for n in 0..2 {
            let q0 = vld1q_u8(wp.add(32 + n * 32));
            let q1 = vld1q_u8(wp.add(32 + n * 32 + 16));
            let m_base = 1u8 << (4 * n);
            macro_rules! step_q3 {
                ($j:literal, $w0:expr, $w1:expr) => {{
                    let m = vdupq_n_u8(m_base << $j);
                    let hsub0 = vandq_u8(vmvnq_u8(vtstq_u8(h0, m)), four);
                    let hsub1 = vandq_u8(vmvnq_u8(vtstq_u8(h1, m)), four);
                    let w_lo = vreinterpretq_s8_u8(vsubq_u8(vandq_u8($w0, mask3), hsub0));
                    let w_hi = vreinterpretq_s8_u8(vsubq_u8(vandq_u8($w1, mask3), hsub1));
                    let sc0 = scales[is] as i32;
                    let sc1 = scales[is + 1] as i32;
                    for (k, ab) in acts.iter().enumerate() {
                        let va0 = vld1q_s8(ab.qs.as_ptr().add(is * 16));
                        let va1 = vld1q_s8(ab.qs.as_ptr().add((is + 1) * 16));
                        let d0 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w_lo, va0));
                        let d1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), w_hi, va1));
                        sumi[k] += sc0 * d0 + sc1 * d1;
                    }
                    is += 2;
                }};
            }
            step_q3!(0, q0, q1);
            step_q3!(1, vshrq_n_u8::<2>(q0), vshrq_n_u8::<2>(q1));
            step_q3!(2, vshrq_n_u8::<4>(q0), vshrq_n_u8::<4>(q1));
            step_q3!(3, vshrq_n_u8::<6>(q0), vshrq_n_u8::<6>(q1));
        }
        for (k, ab) in acts.iter().enumerate() {
            sumf[k] += d_all * ab.d * (sumi[k] as f32);
        }
    }
    sumf
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{
        dequantize_row_to_f32, quantize_row_q8_0_into, quantize_row_q8_k_into, quantized_gemm,
        quantized_gemv,
    };
    use crate::quant::QuantType;

    fn pseudo_bytes(len: usize, salt: u8) -> Vec<u8> {
        (0..len)
            .map(|i| (((i * 37) ^ (salt as usize * 13 + i / 5)) & 0xFF) as u8)
            .collect()
    }

    fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let mut ab = 0.0f64;
        let mut aa = 0.0f64;
        let mut bb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            ab += (x as f64) * (y as f64);
            aa += (x as f64) * (x as f64);
            bb += (y as f64) * (y as f64);
        }
        if aa == 0.0 || bb == 0.0 {
            1.0
        } else {
            ab / (aa.sqrt() * bb.sqrt())
        }
    }

    #[test]
    fn iq4_nl_iq4_xs_q2_k_q3_k_match_f32_dequant_reference_and_batch() {
        let cols = 512usize;
        let rows = 8usize;
        let act_f32: Vec<f32> = (0..cols)
            .map(|i| (((i * 19) % 101) as f32 - 50.0) * 0.04)
            .collect();
        let mut a8_0 = vec![Q8_0ActivationBlock::default(); cols / 32];
        quantize_row_q8_0_into(&act_f32, &mut a8_0);
        let mut a8_k = vec![Q8_KActivationBlock::default(); cols / 256];
        quantize_row_q8_k_into(&act_f32, &mut a8_k);

        let configs = [
            (QuantType::Q5_0, (cols / 32) * 22),
            (QuantType::Q5_1, (cols / 32) * 24),
            (QuantType::IQ4_NL, (cols / 32) * 18),
            (QuantType::IQ4_XS, (cols / 256) * 136),
            (QuantType::Q2_K, (cols / 256) * 84),
            (QuantType::Q3_K, (cols / 256) * 110),
        ];

        for (qt, row_bytes) in configs {
            let mut weights = Vec::with_capacity(rows * row_bytes);
            for r in 0..rows {
                let mut row = pseudo_bytes(row_bytes, (r * 7 + 3) as u8);
                // Put clean normal f16 scales (0x3400 = 0.25) so random bytes never produce Inf/NaN.
                let blk_sz = qt.block_nbytes().unwrap();
                let nb = cols / qt.block_elements().unwrap();
                for b in 0..nb {
                    let off = b * blk_sz;
                    match qt {
                        QuantType::Q5_0 | QuantType::IQ4_NL | QuantType::IQ4_XS => {
                            row[off..off + 2].copy_from_slice(&0x3400u16.to_le_bytes());
                        }
                        QuantType::Q5_1 => {
                            row[off..off + 2].copy_from_slice(&0x3400u16.to_le_bytes());
                            row[off + 2..off + 4].copy_from_slice(&0x3000u16.to_le_bytes());
                        }
                        QuantType::Q2_K => {
                            row[off + 80..off + 82].copy_from_slice(&0x3400u16.to_le_bytes());
                            row[off + 82..off + 84].copy_from_slice(&0x3000u16.to_le_bytes());
                        }
                        QuantType::Q3_K => {
                            row[off + 108..off + 110].copy_from_slice(&0x3400u16.to_le_bytes());
                        }
                        _ => unreachable!(),
                    }
                }
                weights.extend_from_slice(&row);
            }

            let mut ref_out = vec![0.0f32; rows];
            let mut deq = vec![0.0f32; cols];
            for (r, out_v) in ref_out.iter_mut().enumerate() {
                let row = &weights[r * row_bytes..(r + 1) * row_bytes];
                dequantize_row_to_f32(qt, row, cols, &mut deq).unwrap();
                *out_v = dot_f32(&deq, &act_f32);
                let scalar_dot = match qt {
                    QuantType::Q5_0 => vec_dot_q5_0_q8_0_scalar(row, &a8_0, cols),
                    QuantType::Q5_1 => vec_dot_q5_1_q8_0_scalar(row, &a8_0, cols),
                    QuantType::IQ4_NL => vec_dot_iq4_nl_q8_0_scalar(row, &a8_0, cols),
                    QuantType::IQ4_XS => vec_dot_iq4_xs_q8_k_scalar(row, &a8_k, cols),
                    QuantType::Q2_K => vec_dot_q2_k_q8_k_scalar(row, &a8_k, cols),
                    QuantType::Q3_K => vec_dot_q3_k_q8_k_scalar(row, &a8_k, cols),
                    _ => unreachable!(),
                };
                let dispatch_dot = match qt {
                    QuantType::Q5_0 => vec_dot_q5_0_q8_0(row, &a8_0, cols),
                    QuantType::Q5_1 => vec_dot_q5_1_q8_0(row, &a8_0, cols),
                    QuantType::IQ4_NL => vec_dot_iq4_nl_q8_0(row, &a8_0, cols),
                    QuantType::IQ4_XS => vec_dot_iq4_xs_q8_k(row, &a8_k, cols),
                    QuantType::Q2_K => vec_dot_q2_k_q8_k(row, &a8_k, cols),
                    QuantType::Q3_K => vec_dot_q3_k_q8_k(row, &a8_k, cols),
                    _ => unreachable!(),
                };
                assert!(
                    (scalar_dot - dispatch_dot).abs() <= 1e-3,
                    "{qt:?} scalar vs dispatch mismatch: {scalar_dot} vs {dispatch_dot}"
                );
            }

            if matches!(qt, QuantType::Q5_0 | QuantType::Q5_1) {
                let d2 = if qt == QuantType::Q5_0 {
                    vec_dot2_q5_0_q8_0(
                        &weights[0..row_bytes],
                        &weights[row_bytes..2 * row_bytes],
                        &a8_0,
                        cols,
                    )
                } else {
                    vec_dot2_q5_1_q8_0(
                        &weights[0..row_bytes],
                        &weights[row_bytes..2 * row_bytes],
                        &a8_0,
                        cols,
                    )
                };
                let d4 = if qt == QuantType::Q5_0 {
                    vec_dot4_q5_0_q8_0(
                        &weights[0..row_bytes],
                        &weights[row_bytes..2 * row_bytes],
                        &weights[2 * row_bytes..3 * row_bytes],
                        &weights[3 * row_bytes..4 * row_bytes],
                        &a8_0,
                        cols,
                    )
                } else {
                    vec_dot4_q5_1_q8_0(
                        &weights[0..row_bytes],
                        &weights[row_bytes..2 * row_bytes],
                        &weights[2 * row_bytes..3 * row_bytes],
                        &weights[3 * row_bytes..4 * row_bytes],
                        &a8_0,
                        cols,
                    )
                };
                for r in 0..4 {
                    let scalar = if qt == QuantType::Q5_0 {
                        vec_dot_q5_0_q8_0_scalar(
                            &weights[r * row_bytes..(r + 1) * row_bytes],
                            &a8_0,
                            cols,
                        )
                    } else {
                        vec_dot_q5_1_q8_0_scalar(
                            &weights[r * row_bytes..(r + 1) * row_bytes],
                            &a8_0,
                            cols,
                        )
                    };
                    if r < 2 {
                        assert!(
                            (d2[r] - scalar).abs() <= 1e-3,
                            "{qt:?} vec_dot2 row {r}: {} vs {scalar}",
                            d2[r]
                        );
                    }
                    assert!(
                        (d4[r] - scalar).abs() <= 1e-3,
                        "{qt:?} vec_dot4 row {r}: {} vs {scalar}",
                        d4[r]
                    );
                }
                let dm4 = if qt == QuantType::Q5_0 {
                    vec_dot_q5_0_q8_0_m4(&weights[0..row_bytes], &a8_0, &a8_0, &a8_0, &a8_0, cols)
                } else {
                    vec_dot_q5_1_q8_0_m4(&weights[0..row_bytes], &a8_0, &a8_0, &a8_0, &a8_0, cols)
                };
                let scalar0 = if qt == QuantType::Q5_0 {
                    vec_dot_q5_0_q8_0_scalar(&weights[0..row_bytes], &a8_0, cols)
                } else {
                    vec_dot_q5_1_q8_0_scalar(&weights[0..row_bytes], &a8_0, cols)
                };
                for (k, &v) in dm4.iter().enumerate() {
                    assert!(
                        (v - scalar0).abs() <= 1e-3,
                        "{qt:?} m4 tok {k}: {v} vs {scalar0}"
                    );
                }
            }

            let mut gemv_out = vec![0.0f32; rows];
            quantized_gemv(
                qt,
                &weights,
                rows,
                cols,
                &act_f32,
                &mut gemv_out,
                None,
                None,
            )
            .unwrap();
            let cos = cosine(&ref_out, &gemv_out);
            assert!(cos >= 0.995, "{qt:?} GEMV cosine too low: {cos}");

            let mut inputs_m5 = Vec::with_capacity(5 * cols);
            for m in 0..5 {
                let scale = (m as f32 + 1.0) * 0.25;
                inputs_m5.extend(act_f32.iter().map(|v| v * scale));
            }
            let mut gemm_out = vec![0.0f32; 5 * rows];
            quantized_gemm(
                qt,
                &weights,
                rows,
                cols,
                &inputs_m5,
                5,
                &mut gemm_out,
                None,
                None,
            )
            .unwrap();
            for m in 0..5 {
                let scale = (m as f32 + 1.0) * 0.25;
                for (r, &gv) in gemv_out.iter().enumerate() {
                    let expected = gv * scale;
                    let actual = gemm_out[m * rows + r];
                    assert!(
                        (actual - expected).abs() <= expected.abs() * 0.02 + 1e-2,
                        "{qt:?} GEMM M=5 token={m} row={r}: {actual} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn hadamard_q2_0_orthogonality_dot_and_outlier_resilience() {
        let cols = 512usize;
        let seed = 0x51A7_E020u64;
        let mut w: Vec<f32> = (0..cols)
            .map(|i| (((i * 37 + 11) % 197) as f32 - 98.0) * 0.015)
            .collect();
        // Inject sparse outliers that severely distort naive 2-bit absmax quantization.
        w[17] = 6.5;
        w[143] = -5.8;
        w[401] = 7.1;
        let act: Vec<f32> = (0..cols)
            .map(|i| (((i * 23 + 5) % 151) as f32 - 75.0) * 0.019)
            .collect();

        let packed = quantize_row_hadamard_q2_0(&w, seed);
        assert_eq!(packed.len(), (cols / 32) * HADAMARD_Q2_0_BLOCK_BYTES);

        let mut deq = vec![0.0f32; cols];
        dequant_hadamard_q2_0(&packed, cols, seed, &mut deq);
        let dot_deq: f32 = deq.iter().zip(act.iter()).map(|(a, b)| a * b).sum();
        let dot_ortho = vec_dot_hadamard_q2_0_f32(&packed, &act, seed);
        assert!(
            (dot_deq - dot_ortho).abs() <= 1e-4,
            "Hadamard dot mismatch: deq={dot_deq} ortho={dot_ortho}"
        );
        let cos_w = cosine(&w, &deq);
        assert!(
            cos_w > 0.90,
            "Hadamard Q2_0 outlier cosine too low: {cos_w}"
        );
    }

    #[test]
    fn ud_iq4_xs_alias_and_m2_match_iq4_xs_scalar() {
        let cols = 512usize;
        let w: Vec<f32> = (0..cols)
            .map(|i| (((i * 41 + 3) % 181) as f32 - 90.0) * 0.014)
            .collect();
        let a0: Vec<f32> = (0..cols)
            .map(|i| (((i * 19 + 7) % 137) as f32 - 68.0) * 0.017)
            .collect();
        let a1: Vec<f32> = (0..cols)
            .map(|i| (((i * 29 + 1) % 139) as f32 - 69.0) * 0.013)
            .collect();
        let mut raw = Vec::with_capacity((cols / 256) * 136);
        for blk in w.as_chunks::<256>().0 {
            let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d_bits = f32_to_f16(amax / 127.0);
            let d = f16_to_f32(d_bits);
            raw.extend_from_slice(&d_bits.to_le_bytes());
            let mut scales_h: u16 = 0;
            let mut scales_l = [0u8; 4];
            let mut qs = [0u8; 128];
            for ib in 0..8 {
                let sub = &blk[ib * 32..(ib + 1) * 32];
                let sub_max = sub.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let sc_i = if d > 0.0 {
                    ((sub_max / (d * 127.0)).round() as i32).clamp(-32, 31)
                } else {
                    0
                };
                let sc_u = (sc_i + 32) as u16;
                scales_l[ib / 2] |= ((sc_u & 0x0F) as u8) << (4 * (ib % 2));
                scales_h |= ((sc_u >> 4) & 3) << (2 * ib);
                let dl = d * (sc_i as f32);
                for j in 0..16 {
                    let v0 = sub[j];
                    let v1 = sub[j + 16];
                    let best = |v: f32| -> u8 {
                        if dl == 0.0 {
                            return 0;
                        }
                        (0..16u8)
                            .min_by(|&a, &b| {
                                ((dl * KVALUES_IQ4NL[a as usize] as f32) - v)
                                    .abs()
                                    .total_cmp(&((dl * KVALUES_IQ4NL[b as usize] as f32) - v).abs())
                            })
                            .unwrap_or(0)
                    };
                    qs[ib * 16 + j] = best(v0) | (best(v1) << 4);
                }
            }
            raw.extend_from_slice(&scales_h.to_le_bytes());
            raw.extend_from_slice(&scales_l);
            raw.extend_from_slice(&qs);
        }
        let mut q0 = vec![Q8_KActivationBlock::default(); cols / 256];
        let mut q1 = vec![Q8_KActivationBlock::default(); cols / 256];
        crate::kernels::quantize_row_q8_k_into(&a0, &mut q0);
        crate::kernels::quantize_row_q8_k_into(&a1, &mut q1);
        let s0 = vec_dot_ud_iq4_xs_q8_k(&raw, &q0, cols);
        let s1 = vec_dot_ud_iq4_xs_q8_k(&raw, &q1, cols);
        let m2 = vec_dot_iq4_xs_q8_k_m2(&raw, &q0, &q1, cols);
        assert!((m2[0] - s0).abs() <= 1e-5 && (m2[1] - s1).abs() <= 1e-5);
    }
}
