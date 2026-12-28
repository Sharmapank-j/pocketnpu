//! Runtime-detected x86/x86-64 AVX2 + FMA SIMD kernels for FP32 and GGUF quantized dot products.
//!
//! All inner kernels are compiled cleanly behind `#[cfg(target_arch = "x86_64")]` and gated at
//! runtime via `std::arch::is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`
//! so binaries remain portable across older x86-64 CPUs and cross-compile cleanly to ARM64.

#[cfg(target_arch = "x86_64")]
use crate::kernels::{f16_to_f32, read_u16, Q8_0ActivationBlock, Q8_KActivationBlock};

#[inline]
pub fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn hsum256_epi32(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extracti128_si256::<1>(v);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo, hi);
    let hi64 = _mm_unpackhi_epi64(sum128, sum128);
    let sum64 = _mm_add_epi32(sum128, hi64);
    let hi32 = _mm_shuffle_epi32::<0x01>(sum64);
    _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32))
}

/// 4x unrolled AVX2 + FMA FP32 dot product (`32` elements per loop step).
///
/// # Safety
/// Caller must ensure `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")` holds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn f32_dot_row_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 8)),
            _mm256_loadu_ps(pb.add(i + 8)),
            acc1,
        );
        acc2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 16)),
            _mm256_loadu_ps(pb.add(i + 16)),
            acc2,
        );
        acc3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 24)),
            _mm256_loadu_ps(pb.add(i + 24)),
            acc3,
        );
        i += 32;
    }
    let mut acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    while i + 8 <= n {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc);
        i += 8;
    }
    let mut sum = hsum256_ps(acc);
    while i < n {
        sum += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    sum
}

/// 4-row-reusing AVX2 + FMA FP32 dot product loading `b` once for 4 activation rows (`a0..a3`).
///
/// # Safety
/// Caller must ensure `is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")` holds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn f32_dot_row_4m_avx2_fma(
    a0: &[f32],
    a1: &[f32],
    a2: &[f32],
    a3: &[f32],
    b: &[f32],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = b.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let p0 = a0.as_ptr();
    let p1 = a1.as_ptr();
    let p2 = a2.as_ptr();
    let p3 = a3.as_ptr();
    let pb = b.as_ptr();
    let mut i = 0usize;
    let mut a01 = _mm256_setzero_ps();
    let mut a02 = _mm256_setzero_ps();
    let mut a03 = _mm256_setzero_ps();
    let mut a11 = _mm256_setzero_ps();
    let mut a12 = _mm256_setzero_ps();
    let mut a13 = _mm256_setzero_ps();
    while i + 32 <= n {
        let vb0 = _mm256_loadu_ps(pb.add(i));
        let vb1 = _mm256_loadu_ps(pb.add(i + 8));
        let vb2 = _mm256_loadu_ps(pb.add(i + 16));
        let vb3 = _mm256_loadu_ps(pb.add(i + 24));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(i)), vb0, acc0);
        a01 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(i + 8)), vb1, a01);
        a02 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(i + 16)), vb2, a02);
        a03 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(i + 24)), vb3, a03);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(i)), vb0, acc1);
        a11 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(i + 8)), vb1, a11);
        a12 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(i + 16)), vb2, a12);
        a13 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(i + 24)), vb3, a13);
        i += 32;
    }
    let mut j = 0usize;
    let mut a21 = _mm256_setzero_ps();
    let mut a22 = _mm256_setzero_ps();
    let mut a23 = _mm256_setzero_ps();
    let mut a31 = _mm256_setzero_ps();
    let mut a32 = _mm256_setzero_ps();
    let mut a33 = _mm256_setzero_ps();
    while j + 32 <= n {
        let vb0 = _mm256_loadu_ps(pb.add(j));
        let vb1 = _mm256_loadu_ps(pb.add(j + 8));
        let vb2 = _mm256_loadu_ps(pb.add(j + 16));
        let vb3 = _mm256_loadu_ps(pb.add(j + 24));
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(j)), vb0, acc2);
        a21 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(j + 8)), vb1, a21);
        a22 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(j + 16)), vb2, a22);
        a23 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(j + 24)), vb3, a23);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(j)), vb0, acc3);
        a31 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(j + 8)), vb1, a31);
        a32 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(j + 16)), vb2, a32);
        a33 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(j + 24)), vb3, a33);
        j += 32;
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, a01), _mm256_add_ps(a02, a03));
    acc1 = _mm256_add_ps(_mm256_add_ps(acc1, a11), _mm256_add_ps(a12, a13));
    acc2 = _mm256_add_ps(_mm256_add_ps(acc2, a21), _mm256_add_ps(a22, a23));
    acc3 = _mm256_add_ps(_mm256_add_ps(acc3, a31), _mm256_add_ps(a32, a33));
    while i + 8 <= n {
        let vb = _mm256_loadu_ps(pb.add(i));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(i)), vb, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(i)), vb, acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(i)), vb, acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(i)), vb, acc3);
        i += 8;
    }
    let mut out = [
        hsum256_ps(acc0),
        hsum256_ps(acc1),
        hsum256_ps(acc2),
        hsum256_ps(acc3),
    ];
    while i < n {
        let bv = *pb.add(i);
        out[0] += *p0.add(i) * bv;
        out[1] += *p1.add(i) * bv;
        out[2] += *p2.add(i) * bv;
        out[3] += *p3.add(i) * bv;
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub(crate) unsafe fn rmsnorm_inv_rms_avx2_fma(x: &[f32], eps: f32) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let px = x.as_ptr();
    let mut sum = _mm256_setzero_pd();
    let mut i = 0;
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(px.add(i));
        let sq = _mm256_mul_ps(vx, vx);
        sum = _mm256_add_pd(sum, _mm256_cvtps_pd(_mm256_castps256_ps128(sq)));
        sum = _mm256_add_pd(sum, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(sq)));
        i += 8;
    }
    let mut ss = std::mem::transmute::<__m256d, [f64; 4]>(sum)
        .into_iter()
        .sum::<f64>();
    for &v in &x[i..] {
        ss += f64::from(v * v);
    }
    1.0 / ((ss / n as f64) as f32 + eps).sqrt()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub(crate) unsafe fn rmsnorm_scale_avx2_fma(
    x: &[f32],
    weight: &[f32],
    inv_rms: f32,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let n = x.len();
    let px = x.as_ptr();
    let pw = weight.as_ptr();
    let po = out.as_mut_ptr();
    let vinv = _mm256_set1_ps(inv_rms);
    let mut i = 0;
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(px.add(i));
        let vw = _mm256_loadu_ps(pw.add(i));
        _mm256_storeu_ps(po.add(i), _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
        i += 8;
    }
    while i < n {
        *po.add(i) = *px.add(i) * inv_rms * *pw.add(i);
        i += 1;
    }
}

/// AVX2 + FMA `rmsnorm` kernel matching scalar FP32 tolerances.
///
/// # Safety
/// Caller must guarantee `x.len() == weight.len() == out.len()` and `avx2`+`fma` CPU features.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn rmsnorm_avx2_fma(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let inv_rms = rmsnorm_inv_rms_avx2_fma(x, eps);
    rmsnorm_scale_avx2_fma(x, weight, inv_rms, out);
}

/// AVX2 integer `Q8_0 × Q8_0` dot product (`sign_epi8` + `maddubs_epi16` + `madd_epi16`).
/// Overflow-free because quantized activations are clamped to `-127..=127`.
///
/// # Safety
/// Caller must ensure `avx2`, `w_raw.len() >= cols.div_ceil(32) * 34`, and `act.len() >= cols.div_ceil(32)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_q8_0_q8_0_avx2(
    w_raw: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let nb = cols.div_ceil(32);
    let ones = _mm256_set1_epi16(1);
    let wp = w_raw.as_ptr();
    let mut sumf = 0.0f32;

    for (b, a) in act.iter().enumerate().take(nb) {
        let blk = wp.add(b * 34);
        let d_w = f16_to_f32(read_u16(std::slice::from_raw_parts(blk, 2)));
        let vw = _mm256_loadu_si256(blk.add(2).cast::<__m256i>());
        let va = _mm256_loadu_si256(a.qs.as_ptr().cast::<__m256i>());

        let abs_w = _mm256_sign_epi8(vw, vw);
        let signed_a = _mm256_sign_epi8(va, vw);
        let prod16 = _mm256_maddubs_epi16(abs_w, signed_a);
        let prod32 = _mm256_madd_epi16(prod16, ones);
        let sumi = hsum256_epi32(prod32);
        sumf += d_w * a.d * (sumi as f32);
    }
    sumf
}

/// AVX2 integer `Q4_0 × Q8_0` dot product leveraging precomputed `Q8_0ActivationBlock::bsum`.
///
/// # Safety
/// Caller must ensure `avx2`, `w_raw.len() >= cols.div_ceil(32) * 18`, and `act.len() >= cols.div_ceil(32)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_q4_0_q8_0_avx2(
    w_raw: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let nb = cols.div_ceil(32);
    let mask0f = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let wp = w_raw.as_ptr();
    let mut sumf = 0.0f32;

    for (b, a) in act.iter().enumerate().take(nb) {
        let blk = wp.add(b * 18);
        let d_w = f16_to_f32(read_u16(std::slice::from_raw_parts(blk, 2)));
        let raw16 = _mm_loadu_si128(blk.add(2).cast::<__m128i>());
        let raw256 = _mm256_set_m128i(_mm_srli_epi16::<4>(raw16), raw16);
        let nibs = _mm256_and_si256(raw256, mask0f);
        let va = _mm256_loadu_si256(a.qs.as_ptr().cast::<__m256i>());

        let prod16 = _mm256_maddubs_epi16(nibs, va);
        let prod32 = _mm256_madd_epi16(prod16, ones);
        let sumi = hsum256_epi32(prod32) - (a.bsum << 3);
        sumf += d_w * a.d * (sumi as f32);
    }
    sumf
}

/// AVX2 integer `Q4_K × Q8_K` dot product using `_mm256_maddubs_epi16` on unsigned nibbles.
///
/// # Safety
/// Caller must ensure `avx2`, `w_raw.len() >= cols.div_ceil(256) * 144`, and `act.len() >= cols.div_ceil(256)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_q4_k_q8_k_avx2(
    w_raw: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> f32 {
    dot_q4_batch(w_raw, [act], cols)[0]
}

/// Share Q4_K weight unpacking between prompt rows. The single-row specialization
/// matches the scalar per-block reduction order.
/// # Safety
/// Requires AVX2 and complete weight and activation blocks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn dot_q4_batch<const N: usize>(
    w_raw: &[u8],
    acts: [&[Q8_KActivationBlock]; N],
    cols: usize,
) -> [f32; N] {
    if !std::arch::is_x86_feature_detected!("f16c") || !has_avx2_fma() {
        return acts.map(|a| crate::kernels::vec_dot_q4_k_q8_k_scalar(w_raw, a, cols));
    }
    k4_rows::<N, false, false>(w_raw, acts, cols)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn unpack_k4_scales_offsets(blk: &[u8]) -> ([u8; 8], std::arch::x86_64::__m128i) {
    use std::arch::x86_64::*;
    let word = |start| u32::from_le_bytes(blk[start..start + 4].try_into().unwrap());
    let x = word(4);
    let y = word(8);
    let z = word(12);
    let unpack = |low: u32, bits: u32| {
        let high = (bits & 0x0f0f_0f0f) | ((low >> 2) & 0x3030_3030);
        (u64::from(low & 0x3f3f_3f3f) | (u64::from(high) << 32)).to_le_bytes()
    };
    let scales = unpack(x, z);
    let offsets = unpack(y, z >> 4);
    let offsets = _mm_cvtepu8_epi16(_mm_loadl_epi64(offsets.as_ptr().cast()));
    (scales, offsets)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn k4_rows<const N: usize, const INFER: bool, const VNNI: bool>(
    w_raw: &[u8],
    acts: [&[impl KInput]; N],
    cols: usize,
) -> [f32; N] {
    use std::arch::x86_64::*;
    let nb = cols.div_ceil(256);
    let mask0f = _mm256_set1_epi8(0x0F);
    let mut correction = [0.0f32; N];
    let wp = w_raw.as_ptr();
    let mut lanes = [_mm256_setzero_ps(); N];
    let mut scalar = [0.0f32; N];

    for b in 0..nb {
        let blk = std::slice::from_raw_parts(wp.add(b * 144), 144);
        let d_pair = _mm_cvtph_ps(_mm_loadl_epi64(blk.as_ptr().cast()));
        let d_w = _mm_cvtss_f32(d_pair);
        let dmin_w = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(d_pair, d_pair));
        let (scales, offsets) = unpack_k4_scales_offsets(blk);
        let qs = blk[16..].as_ptr();

        let mut acc = [_mm256_setzero_si256(); N];
        for chunk in 0..4 {
            let s0 = _mm256_set1_epi16(i16::from(scales[2 * chunk]));
            let s1 = _mm256_set1_epi16(i16::from(scales[2 * chunk + 1]));
            let qraw = _mm256_loadu_si256(qs.add(chunk * 32).cast::<__m256i>());
            let u0 = _mm256_and_si256(qraw, mask0f);
            let u1 = _mm256_and_si256(_mm256_srli_epi16::<4>(qraw), mask0f);
            for i in 0..N {
                let ap = acts[i][b].qs().as_ptr().add(chunk * 64);
                let dot0 = _mm256_maddubs_epi16(u0, _mm256_loadu_si256(ap.cast()));
                let dot1 = _mm256_maddubs_epi16(u1, _mm256_loadu_si256(ap.add(32).cast()));
                if VNNI {
                    acc[i] = _mm256_dpwssd_avx_epi32(
                        _mm256_dpwssd_avx_epi32(acc[i], dot0, s0),
                        dot1,
                        s1,
                    );
                } else {
                    let scaled =
                        _mm256_add_epi32(_mm256_madd_epi16(dot0, s0), _mm256_madd_epi16(dot1, s1));
                    acc[i] = _mm256_add_epi32(acc[i], scaled);
                }
            }
        }
        for i in 0..N {
            let small = _mm_loadu_si128(acts[i][b].sums32().as_ptr().cast());
            let prod = _mm_madd_epi16(small, offsets);
            let pair = _mm_add_epi32(prod, _mm_srli_si128::<8>(prod));
            let offset = _mm_cvtsi128_si32(_mm_add_epi32(pair, _mm_srli_si128::<4>(pair)));
            let d = acts[i][b].scale();
            if !INFER {
                scalar[i] +=
                    d_w * d * (hsum256_epi32(acc[i]) as f32) - dmin_w * d * (offset as f32);
                continue;
            }
            lanes[i] = _mm256_fmadd_ps(
                _mm256_set1_ps(d_w * d),
                _mm256_cvtepi32_ps(acc[i]),
                lanes[i],
            );
            correction[i] = _mm_cvtss_f32(_mm_fmadd_ss(
                _mm_set_ss(-dmin_w * d),
                _mm_set_ss(offset as f32),
                _mm_set_ss(correction[i]),
            ));
        }
    }
    if INFER {
        std::array::from_fn(|i| reduce_k(lanes[i]) + correction[i])
    } else {
        scalar
    }
}

/// AVX2 integer `Q5_K × Q8_K` dot product using unsigned 5-bit unpacking (`_mm256_maddubs_epi16`).
///
/// # Safety
/// Caller must ensure `avx2`, `w_raw.len() >= cols.div_ceil(256) * 176`, and `act.len() >= cols.div_ceil(256)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_q5_k_q8_k_avx2(
    w_raw: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> f32 {
    dot_q5_batch(w_raw, [act], cols)[0]
}

/// Combine opposite lanes only after the last superblock. Summing all eight
/// integer lanes first rounds away information at a different point.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn reduce_k(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let y = _mm_add_ps(x, _mm_movehl_ps(x, x));
    _mm_cvtss_f32(_mm_add_ss(y, _mm_movehdup_ps(y)))
}

/// Share weight unpacking between prompt rows. The single-row specialization
/// is also used by decode, with identical per-block rounding.
/// # Safety
/// Requires AVX2 and complete weight and activation blocks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn dot_q5_batch<const N: usize>(
    w_raw: &[u8],
    acts: [&[Q8_KActivationBlock]; N],
    cols: usize,
) -> [f32; N] {
    if !std::arch::is_x86_feature_detected!("f16c") || !has_avx2_fma() {
        return acts.map(|a| crate::kernels::vec_dot_q5_k_q8_k_scalar(w_raw, a, cols));
    }
    k5_rows::<N, false, false>(w_raw, acts, cols)
}

// Projection input is immutable across all weight rows. Pack both group
// widths once, and align every 32-byte quantized load for the matrix kernel.
#[cfg(target_arch = "x86_64")]
#[derive(Debug, Clone)]
#[repr(C, align(32))]
pub(crate) struct MatrixBlock {
    pub(crate) qs: [i8; 256],
    pub(crate) sums16: [i16; 16],
    pub(crate) sums32: [i16; 8],
    pub(crate) d: f32,
}

#[cfg(target_arch = "x86_64")]
impl From<&Q8_KActivationBlock> for MatrixBlock {
    fn from(a: &Q8_KActivationBlock) -> Self {
        let sums16 = a.bsums.map(|v| v as i16);
        let sums32 = std::array::from_fn(|i| sums16[i * 2] + sums16[i * 2 + 1]);
        Self {
            qs: a.qs,
            sums16,
            sums32,
            d: a.d,
        }
    }
}

#[cfg(target_arch = "x86_64")]
trait KInput {
    fn qs(&self) -> &[i8; 256];
    fn scale(&self) -> f32;
    fn sums16(&self) -> [i16; 16];
    fn sums32(&self) -> [i16; 8];
}

#[cfg(target_arch = "x86_64")]
impl KInput for MatrixBlock {
    fn qs(&self) -> &[i8; 256] {
        &self.qs
    }
    fn scale(&self) -> f32 {
        self.d
    }
    fn sums16(&self) -> [i16; 16] {
        self.sums16
    }
    fn sums32(&self) -> [i16; 8] {
        self.sums32
    }
}

#[cfg(target_arch = "x86_64")]
impl KInput for Q8_KActivationBlock {
    fn qs(&self) -> &[i8; 256] {
        &self.qs
    }
    fn scale(&self) -> f32 {
        self.d
    }
    fn sums16(&self) -> [i16; 16] {
        self.bsums.map(|x| x as i16)
    }
    fn sums32(&self) -> [i16; 8] {
        std::array::from_fn(|i| (self.bsums[2 * i] + self.bsums[2 * i + 1]) as i16)
    }
}

// Split the integer dependency chain across four accumulators. Each
// byte pair and scaled group fits its lane. Keep the original lane order
// when converting back to float for the cross-block reduction.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn dot_superblock(
    weights: &[std::arch::x86_64::__m256i; 8],
    factors: &[std::arch::x86_64::__m256i; 8],
    input: &[i8; 256],
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let mut sums = [_mm256_setzero_si256(); 4];
    for j in 0..8 {
        let x = _mm256_loadu_si256(input.as_ptr().add(j * 32).cast());
        let pairs = _mm256_maddubs_epi16(weights[j], x);
        sums[j % 4] = _mm256_dpwssd_avx_epi32(sums[j % 4], pairs, factors[j]);
    }
    _mm256_add_epi32(
        _mm256_add_epi32(sums[0], sums[1]),
        _mm256_add_epi32(sums[2], sums[3]),
    )
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn k5_rows<const N: usize, const INFER: bool, const VNNI: bool>(
    w_raw: &[u8],
    acts: [&[impl KInput]; N],
    cols: usize,
) -> [f32; N] {
    use std::arch::x86_64::*;
    let nb = cols.div_ceil(256);
    let mask0f = _mm256_set1_epi8(0x0F);
    let mask_bit4 = _mm256_set1_epi8(0x10);
    let mut correction = [0.0f32; N];
    let wp = w_raw.as_ptr();
    let mut lanes = [_mm256_setzero_ps(); N];
    let mut scalar = [0.0f32; N];

    for b in 0..nb {
        let blk = std::slice::from_raw_parts(wp.add(b * 176), 176);
        let d_pair = _mm_cvtph_ps(_mm_loadl_epi64(blk.as_ptr().cast()));
        let d_w = _mm_cvtss_f32(d_pair);
        let dmin_w = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(d_pair, d_pair));
        // Decode all eight scales and offsets with three packed loads.
        let word = |start| u32::from_le_bytes(blk[start..start + 4].try_into().unwrap());
        let x = word(4);
        let y = word(8);
        let z = word(12);
        let unpack = |low: u32, bits: u32| {
            let high = (bits & 0x0f0f_0f0f) | ((low >> 2) & 0x3030_3030);
            (u64::from(low & 0x3f3f_3f3f) | (u64::from(high) << 32)).to_le_bytes()
        };
        let scales = unpack(x, z);
        let offsets = unpack(y, z >> 4);
        let offsets = _mm_cvtepu8_epi16(_mm_loadl_epi64(offsets.as_ptr().cast()));
        let qh = _mm256_loadu_si256(blk[16..48].as_ptr().cast::<__m256i>());
        let qs = blk[48..].as_ptr();

        let mut acc = [_mm256_setzero_si256(); N];
        let mut weights = [_mm256_setzero_si256(); 8];
        let mut factors = [_mm256_setzero_si256(); 8];

        for chunk in 0..4 {
            let sc0 = scales[2 * chunk];
            let sc1 = scales[2 * chunk + 1];
            let qraw = _mm256_loadu_si256(qs.add(chunk * 32).cast::<__m256i>());
            let lo4 = _mm256_and_si256(qraw, mask0f);
            let hi4 = _mm256_and_si256(_mm256_srli_epi16::<4>(qraw), mask0f);

            let shift0 = (2 * chunk) as i32;
            let shift1 = (2 * chunk + 1) as i32;
            let h0 = match shift0 {
                0 => _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_bit4),
                2 => _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_bit4),
                4 => _mm256_and_si256(qh, mask_bit4),
                _ => _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_bit4),
            };
            let h1 = match shift1 {
                1 => _mm256_and_si256(_mm256_slli_epi16::<3>(qh), mask_bit4),
                3 => _mm256_and_si256(_mm256_slli_epi16::<1>(qh), mask_bit4),
                5 => _mm256_and_si256(_mm256_srli_epi16::<1>(qh), mask_bit4),
                _ => _mm256_and_si256(_mm256_srli_epi16::<3>(qh), mask_bit4),
            };

            let u0 = _mm256_or_si256(lo4, h0);
            let u1 = _mm256_or_si256(hi4, h1);

            // Each pair fits i16 (2 * 31 * 128). Apply the group scale
            // before summing lanes so only one horizontal sum remains per block.
            let s0 = _mm256_set1_epi16(i16::from(sc0));
            let s1 = _mm256_set1_epi16(i16::from(sc1));
            if VNNI && (N == 1 || N >= 16) {
                weights[2 * chunk] = u0;
                weights[2 * chunk + 1] = u1;
                factors[2 * chunk] = s0;
                factors[2 * chunk + 1] = s1;
                continue;
            }
            for i in 0..N {
                let a = &acts[i][b];
                let ap = a.qs().as_ptr().add(chunk * 64);
                let dot0 = _mm256_maddubs_epi16(u0, _mm256_loadu_si256(ap.cast()));
                let dot1 = _mm256_maddubs_epi16(u1, _mm256_loadu_si256(ap.add(32).cast()));
                // Word dot products fold the group scale and accumulation into
                // one instruction. No saturation or floating point reordering.
                if VNNI {
                    acc[i] = _mm256_dpwssd_avx_epi32(
                        _mm256_dpwssd_avx_epi32(acc[i], dot0, s0),
                        dot1,
                        s1,
                    );
                } else {
                    let scaled =
                        _mm256_add_epi32(_mm256_madd_epi16(dot0, s0), _mm256_madd_epi16(dot1, s1));
                    acc[i] = _mm256_add_epi32(acc[i], scaled);
                }
            }
        }
        for i in 0..N {
            if VNNI && (N == 1 || N >= 16) {
                acc[i] = dot_superblock(&weights, &factors, acts[i][b].qs());
            }
            let small = _mm_loadu_si128(acts[i][b].sums32().as_ptr().cast());
            let prod = _mm_madd_epi16(small, offsets);
            let pair = _mm_add_epi32(prod, _mm_srli_si128::<8>(prod));
            let offset = _mm_cvtsi128_si32(_mm_add_epi32(pair, _mm_srli_si128::<4>(pair)));
            let d = acts[i][b].scale();
            if !INFER {
                scalar[i] +=
                    d_w * d * (hsum256_epi32(acc[i]) as f32) - dmin_w * d * (offset as f32);
                continue;
            }
            lanes[i] = _mm256_fmadd_ps(
                _mm256_set1_ps(d_w * d),
                _mm256_cvtepi32_ps(acc[i]),
                lanes[i],
            );
            // Force the hardware FMA even when the fallback is inlined into
            // a generic caller using the Windows GNU software math runtime.
            correction[i] = _mm_cvtss_f32(_mm_fmadd_ss(
                _mm_set_ss(-dmin_w * d),
                _mm_set_ss(offset as f32),
                _mm_set_ss(correction[i]),
            ));
        }
    }
    if INFER {
        std::array::from_fn(|i| reduce_k(lanes[i]) + correction[i])
    } else {
        scalar
    }
}

/// AVX2 integer `Q6_K × Q8_K` dot product using unsigned 6-bit reconstruction (`- 32 * bsum`).
///
/// # Safety
/// Caller must ensure `avx2`, `w_raw.len() >= cols.div_ceil(256) * 210`, and `act.len() >= cols.div_ceil(256)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_q6_k_q8_k_avx2(
    w_raw: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> f32 {
    dot_q6_batch(w_raw, [act], cols)[0]
}

/// Share weight unpacking between prompt rows. The single-row specialization
/// is also used by decode, with identical per-block rounding.
/// # Safety
/// Requires AVX2 and complete weight and activation blocks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn dot_q6_batch<const N: usize>(
    w_raw: &[u8],
    acts: [&[Q8_KActivationBlock]; N],
    cols: usize,
) -> [f32; N] {
    if !std::arch::is_x86_feature_detected!("f16c") || !has_avx2_fma() {
        return acts.map(|a| crate::kernels::vec_dot_q6_k_q8_k_scalar(w_raw, a, cols));
    }
    k6_rows::<N, false, false>(w_raw, acts, cols)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn k6_rows<const N: usize, const INFER: bool, const VNNI: bool>(
    w_raw: &[u8],
    acts: [&[impl KInput]; N],
    cols: usize,
) -> [f32; N] {
    use std::arch::x86_64::*;
    let nb = cols.div_ceil(256);
    let mask0f = _mm256_set1_epi8(0x0F);
    let mask30 = _mm256_set1_epi8(0x30);
    let wp = w_raw.as_ptr();
    let mut lanes = [_mm256_setzero_ps(); N];
    let mut scalar = [0.0f32; N];

    for b in 0..nb {
        let blk = std::slice::from_raw_parts(wp.add(b * 210), 210);
        let ql = blk[0..128].as_ptr();
        let qh = blk[128..192].as_ptr();
        let scales = blk[192..208].as_ptr();
        let d_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(read_u16(
            &blk[208..210],
        )))));

        let mut acc = [_mm256_setzero_si256(); N];
        let mut weights = [_mm256_setzero_si256(); 8];
        let mut multipliers = [_mm256_setzero_si256(); 8];
        let packed_scales = _mm_loadu_si128(scales.cast());
        for half in 0..2 {
            let ql_h = ql.add(half * 64);
            let qh_h = qh.add(half * 32);
            let a_off = half * 128;

            let ql_lo32 = _mm256_loadu_si256(ql_h.cast::<__m256i>());
            let ql_hi32 = _mm256_loadu_si256(ql_h.add(32).cast::<__m256i>());
            let qh_32 = _mm256_loadu_si256(qh_h.cast::<__m256i>());

            let q1 = _mm256_or_si256(
                _mm256_and_si256(ql_lo32, mask0f),
                _mm256_and_si256(_mm256_slli_epi16::<4>(qh_32), mask30),
            );
            let q2 = _mm256_or_si256(
                _mm256_and_si256(ql_hi32, mask0f),
                _mm256_and_si256(_mm256_slli_epi16::<2>(qh_32), mask30),
            );
            let q3 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql_lo32), mask0f),
                _mm256_and_si256(qh_32, mask30),
            );
            let q4 = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16::<4>(ql_hi32), mask0f),
                _mm256_and_si256(_mm256_srli_epi16::<2>(qh_32), mask30),
            );

            for (j, quant) in [q1, q2, q3, q4].into_iter().enumerate() {
                // Each 128-bit lane contains one 16-value group.
                let index = 4 * half + j;
                let byte = (index * 2) as i64;
                let spread = 0x0101_0101_0101_0101;
                let select = _mm_set_epi64x((byte + 1) * spread, byte * spread);
                let factors = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(packed_scales, select));
                if VNNI && (N == 1 || N >= 16) {
                    weights[index] = quant;
                    multipliers[index] = factors;
                    continue;
                }
                for i in 0..N {
                    let x = acts[i][b].qs().as_ptr().add(a_off + j * 32);
                    let pairs = _mm256_maddubs_epi16(quant, _mm256_loadu_si256(x.cast()));
                    acc[i] = if VNNI {
                        _mm256_dpwssd_avx_epi32(acc[i], pairs, factors)
                    } else {
                        _mm256_add_epi32(acc[i], _mm256_madd_epi16(pairs, factors))
                    };
                }
            }
        }
        let scales = _mm256_cvtepi8_epi16(packed_scales);
        for i in 0..N {
            let a = &acts[i][b];
            if VNNI && (N == 1 || N >= 16) {
                acc[i] = dot_superblock(&weights, &multipliers, a.qs());
            }
            let sums = _mm256_loadu_si256(a.sums16().as_ptr().cast());
            let center = _mm256_slli_epi32::<5>(_mm256_madd_epi16(scales, sums));
            let integer = _mm256_sub_epi32(acc[i], center);
            if !INFER {
                scalar[i] += d_w * a.scale() * hsum256_epi32(integer) as f32;
                continue;
            }
            let dot = _mm256_cvtepi32_ps(integer);
            lanes[i] = _mm256_fmadd_ps(_mm256_set1_ps(d_w * a.scale()), dot, lanes[i]);
        }
    }
    if INFER {
        lanes.map(|v| reduce_k(v))
    } else {
        scalar
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::bench::f32_dot_row;
    use crate::kernels::{
        quantize_row_q8_0_into, quantize_row_q8_k_into, quantize_row_to_gguf_q4_0,
        quantize_row_to_gguf_q4_k, quantize_row_to_gguf_q5_k, quantize_row_to_gguf_q6_k,
        quantize_row_to_gguf_q8_0, vec_dot_q4_0_q8_0_scalar, vec_dot_q4_k_q8_k_scalar,
        vec_dot_q5_k_q8_k_scalar, vec_dot_q6_k_q8_k_scalar, vec_dot_q8_0_q8_0_scalar,
    };

    #[test]
    fn direct_matrix_quantization_overwrites_all_fields() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut out = MatrixBlock::from(&Q8_KActivationBlock::default());
        for seed in 0..12 {
            let mut src = std::array::from_fn(|i| ((i * 17 + seed * 23) % 251) as f32 - 125.0);
            match seed {
                0 => src.fill(127.0),
                1 => src.fill(-127.0),
                2 => src.fill(0.0),
                3 => src[37] = f32::NAN,
                4 => src[9] = f32::INFINITY,
                5 => src.fill(f32::from_bits(1)),
                _ => {}
            }
            let mut raw = Q8_KActivationBlock::default();
            quantize_row_q8_k_into(&src, std::slice::from_mut(&mut raw));
            let expected = MatrixBlock::from(&raw);
            // SAFETY: AVX2 was detected and the source has one complete block.
            unsafe {
                quantize_matrix_block(&src, &mut out);
            }
            assert_eq!(out.qs, expected.qs);
            assert_eq!(out.sums16, expected.sums16);
            assert_eq!(out.sums32, expected.sums32);
            assert_eq!(out.d.to_bits(), expected.d.to_bits());
        }
    }

    #[test]
    fn paired_scale_decode_preserves_every_header_bit() {
        if !has_avx2_fma() {
            return;
        }
        // Include the bits shared between the first and last four groups.
        // Select different fields in the second row to catch lane swaps.
        for bit in 0..96 {
            let mut a = [0u8; 16];
            let mut b = [255u8; 16];
            a[4 + bit / 8] = 1 << (bit % 8);
            b[15 - bit / 8] ^= 1 << (bit % 8);
            // SAFETY: AVX2 checked above, both headers have 16 bytes.
            unsafe {
                use std::arch::x86_64::*;
                let [x, y, mins] = unpack_scale_pair(&a, &b);
                let mut offsets = [0i16; 16];
                _mm256_storeu_si256(offsets.as_mut_ptr().cast(), mins);
                for (row, (raw, sc)) in [(&a, x), (&b, y)].into_iter().enumerate() {
                    for group in 0..8 {
                        let (s, m) = crate::kernels::get_scale_min_k4(group, &raw[4..]);
                        let mut lanes = [0i16; 16];
                        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), decode_factor(sc, group));
                        assert_eq!(lanes, [i16::from(s); 16]);
                        assert_eq!(offsets[8 * row + group], i16::from(m));
                    }
                }
            }
        }
    }

    #[test]
    fn tiled_prefill_preserves_full_groups_and_output_stride() {
        if !has_avx2_fma()
            || !std::arch::is_x86_feature_detected!("f16c")
            || !std::arch::is_x86_feature_detected!("avxvnni")
        {
            return;
        }
        const COLS: usize = 512;
        const ROWS: usize = 17;
        const PITCH: usize = 19;
        let mut state = 983744u32;
        let mut random = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 16) as f32 / 16384. - 2.
        };
        let floats: Vec<_> = (0..COLS * 129).map(|_| random()).collect();
        let mut raw = vec![Q8_KActivationBlock::default(); floats.len() / 256];
        quantize_row_q8_k_into(&floats, &mut raw);
        for quant in [4u8, 5, 6] {
            let weights: Vec<_> = (0..ROWS)
                .flat_map(|_| {
                    let samples = std::array::from_fn::<_, COLS, _>(|_| random());
                    match quant {
                        4 => quantize_row_to_gguf_q4_k(&samples),
                        5 => quantize_row_to_gguf_q5_k(&samples),
                        _ => quantize_row_to_gguf_q6_k(&samples),
                    }
                })
                .collect();
            for tokens in [31, 32, 33, 63, 64, 65, 97, 128, 129] {
                let mut inputs = Vec::new();
                for b in 0..2 {
                    for t in 0..tokens {
                        inputs.push(MatrixBlock::from(&raw[t * 2 + b]));
                    }
                }
                let mut expected = vec![42.; PITCH * tokens];
                let mut got = expected.clone();
                macro_rules! check {
                    ($q:literal) => {{
                        // SAFETY: feature detection above, exact block-major inputs
                        // and a padded output row for every prompt token.
                        unsafe {
                            project_tiles_fmt_avx2::<$q>(
                                &weights,
                                &inputs,
                                COLS,
                                tokens,
                                expected.as_mut_ptr(),
                                PITCH,
                            );
                            project_k_fmt_vnni::<$q>(
                                &weights,
                                &inputs,
                                COLS,
                                tokens,
                                got.as_mut_ptr(),
                                PITCH,
                            );
                        }
                    }};
                }
                match quant {
                    4 => check!(4),
                    5 => check!(5),
                    _ => check!(6),
                }
                assert_eq!(expected, got, "Q{quant}, tokens={tokens}");
            }
        }
    }

    #[test]
    fn pair_lookahead_follows_the_next_two_rows() {
        for nb in [4, 5, 6, 7, 8, 9, 35] {
            let order: Vec<_> = (0..8)
                .step_by(2)
                .flat_map(|r| (0..nb).map(move |b| r * nb + b))
                .collect();
            for (k, &idx) in order.iter().enumerate().take(order.len() - nb.min(8)) {
                assert_eq!(
                    next_pair_block(idx / nb, idx % nb, nb),
                    order[k + nb.min(8)]
                );
            }
        }
    }

    #[test]
    fn q6_signed_factors_match_each_group() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        use std::arch::x86_64::*;
        for seed in 0..=255u8 {
            let b = std::array::from_fn::<_, 16, _>(|i| seed.wrapping_add(i as u8 * 13));
            // SAFETY: the complete scale group is present and AVX2 was checked.
            unsafe {
                let q6 = q6_decode_scales(_mm_loadu_si128(b.as_ptr().cast()));
                for i in 0..8 {
                    let mut got = [0i16; 16];
                    _mm256_storeu_si256(got.as_mut_ptr().cast(), decode_factor(q6, i));
                    for (j, v) in got.iter().enumerate() {
                        assert_eq!(*v, b[2 * i + j / 8] as i8 as i16);
                    }
                }
            }
        }
    }

    #[test]
    fn vnni_matches_avx2_for_q5_q6_and_remainders() {
        if !has_avx2_fma()
            || !std::arch::is_x86_feature_detected!("f16c")
            || !std::arch::is_x86_feature_detected!("avxvnni")
        {
            return;
        }
        const COLS: usize = 768;
        let input: Vec<f32> = (0..257 * COLS)
            .map(|j| ((j * 17 + j / 43) % 127) as f32 * 0.017 - 1.1)
            .collect();
        let mut raw = vec![Q8_KActivationBlock::default(); input.len() / 256];
        quantize_row_q8_k_into(&input, &mut raw);
        let matrix: Vec<_> = raw.iter().map(MatrixBlock::from).collect();
        for q in [4u8, 5, 6] {
            let weights: Vec<_> = input[..COLS * 7]
                .as_chunks::<COLS>()
                .0
                .iter()
                .flat_map(|row| match q {
                    4 => quantize_row_to_gguf_q4_k(row),
                    5 => quantize_row_to_gguf_q5_k(row),
                    _ => quantize_row_to_gguf_q6_k(row),
                })
                .collect();
            let nb = COLS / 256;
            for tokens in [
                1, 2, 3, 4, 5, 6, 8, 9, 13, 16, 17, 31, 32, 33, 37, 64, 65, 97, 128, 129, 255, 256,
                257,
            ] {
                // `tokens >= 6` expects block-major `(b, m)` layout matching `quantized_gemm_batch_shared`.
                let input_arg: Vec<MatrixBlock> = if tokens >= 6 {
                    let mut bm = Vec::with_capacity(tokens * nb);
                    for b in 0..nb {
                        for t in 0..tokens {
                            bm.push(matrix[t * nb + b].clone());
                        }
                    }
                    bm
                } else {
                    matrix[..tokens * nb].to_vec()
                };
                let mut fallback = vec![0.0; tokens * 7];
                let mut vnni = vec![f32::NAN; tokens * 7];
                // Both variants consume seven complete rows of the selected format.
                unsafe {
                    match q {
                        4 => {
                            project_tiles_fmt_avx2::<4>(
                                &weights,
                                &input_arg,
                                COLS,
                                tokens,
                                fallback.as_mut_ptr(),
                                7,
                            );
                            project_k_fmt_vnni::<4>(
                                &weights,
                                &input_arg,
                                COLS,
                                tokens,
                                vnni.as_mut_ptr(),
                                7,
                            );
                        }
                        5 => {
                            project_tiles_fmt_avx2::<5>(
                                &weights,
                                &input_arg,
                                COLS,
                                tokens,
                                fallback.as_mut_ptr(),
                                7,
                            );
                            project_k_fmt_vnni::<5>(
                                &weights,
                                &input_arg,
                                COLS,
                                tokens,
                                vnni.as_mut_ptr(),
                                7,
                            );
                        }
                        _ => {
                            project_tiles_fmt_avx2::<6>(
                                &weights,
                                &input_arg,
                                COLS,
                                tokens,
                                fallback.as_mut_ptr(),
                                7,
                            );
                            project_k_fmt_vnni::<6>(
                                &weights,
                                &input_arg,
                                COLS,
                                tokens,
                                vnni.as_mut_ptr(),
                                7,
                            );
                        }
                    }
                }
                assert_eq!(vnni, fallback, "Q={q}, tokens={tokens}");
                if tokens == 1 {
                    for row in 0..7 {
                        let rb = weights.len() / 7;
                        let r_bytes = &weights[row * rb..(row + 1) * rb];
                        let ref_val = match q {
                            4 => vec_dot_q4_k_q8_k_scalar(r_bytes, &raw[..COLS / 256], COLS),
                            5 => vec_dot_q5_k_q8_k_scalar(r_bytes, &raw[..COLS / 256], COLS),
                            _ => vec_dot_q6_k_q8_k_scalar(r_bytes, &raw[..COLS / 256], COLS),
                        };
                        assert!(
                            (vnni[row] - ref_val).abs() < 1e-3,
                            "Q={q}, row={row}, vnni={}, ref={ref_val}",
                            vnni[row]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn avx2_quantized_and_f32_kernels_match_scalar_reference() {
        if !has_avx2_fma() {
            return;
        }
        let cols = 512usize;
        let w: Vec<f32> = (0..cols)
            .map(|i| (((i * 29 + 7) % 199) as f32 - 99.0) * 0.013)
            .collect();
        let a: Vec<f32> = (0..cols)
            .map(|i| (((i * 37 + 3) % 173) as f32 - 86.0) * 0.017)
            .collect();

        let ref_f32: f32 = w.iter().zip(&a).map(|(x, y)| x * y).sum();
        let simd_f32 = unsafe { f32_dot_row_avx2_fma(&w, &a) };
        assert!((ref_f32 - simd_f32).abs() < 1e-3);
        assert!((f32_dot_row(&w, &a) - ref_f32).abs() < 1e-3);

        let mut act8 = vec![Q8_0ActivationBlock::default(); cols / 32];
        quantize_row_q8_0_into(&a, &mut act8);
        let mut actk = vec![Q8_KActivationBlock::default(); cols / 256];
        quantize_row_q8_k_into(&a, &mut actk);

        let w_q80 = quantize_row_to_gguf_q8_0(&w);
        assert!(
            (unsafe { vec_dot_q8_0_q8_0_avx2(&w_q80, &act8, cols) }
                - vec_dot_q8_0_q8_0_scalar(&w_q80, &act8, cols))
            .abs()
                < 1e-3
        );

        let w_q40 = quantize_row_to_gguf_q4_0(&w);
        assert!(
            (unsafe { vec_dot_q4_0_q8_0_avx2(&w_q40, &act8, cols) }
                - vec_dot_q4_0_q8_0_scalar(&w_q40, &act8, cols))
            .abs()
                < 1e-3
        );

        let w_q4k = quantize_row_to_gguf_q4_k(&w);
        assert!(
            (unsafe { vec_dot_q4_k_q8_k_avx2(&w_q4k, &actk, cols) }
                - vec_dot_q4_k_q8_k_scalar(&w_q4k, &actk, cols))
            .abs()
                < 1e-3
        );

        let w_q5k = quantize_row_to_gguf_q5_k(&w);
        assert!(
            (unsafe { vec_dot_q5_k_q8_k_avx2(&w_q5k, &actk, cols) }
                - vec_dot_q5_k_q8_k_scalar(&w_q5k, &actk, cols))
            .abs()
                < 1e-3
        );

        let w_q6k = quantize_row_to_gguf_q6_k(&w);
        assert!(
            (unsafe { vec_dot_q6_k_q8_k_avx2(&w_q6k, &actk, cols) }
                - vec_dot_q6_k_q8_k_scalar(&w_q6k, &actk, cols))
            .abs()
                < 1e-3
        );
    }

    #[test]
    fn q5_1_avx2_and_vnni_match_scalar() {
        if !has_avx2_fma() || !std::arch::is_x86_feature_detected!("f16c") {
            return;
        }
        const COLS: usize = 896;
        const ROWS: usize = 3;
        const NB: usize = COLS / 32;
        let input: Vec<f32> = (0..65 * COLS)
            .map(|j| ((j * 23 + j / 29) % 127) as f32 * 0.015 - 0.95)
            .collect();
        let mut act8 = vec![Q8_0ActivationBlock::default(); input.len() / 32];
        quantize_row_q8_0_into(&input, &mut act8);

        let mut q5_1_rows = Vec::with_capacity(ROWS * NB * 24);
        for r in 0..ROWS {
            for b in 0..NB {
                let d_bits = 0x3000u16; // f16 0.125
                let m_bits = if (r + b) % 2 == 0 {
                    0xB400u16
                } else {
                    0x3400u16
                };
                q5_1_rows.extend_from_slice(&d_bits.to_le_bytes());
                q5_1_rows.extend_from_slice(&m_bits.to_le_bytes());
                let qh: u32 =
                    (r as u32).wrapping_mul(0x9E37_79B9) ^ (b as u32).wrapping_mul(0x85EB_CA6B);
                q5_1_rows.extend_from_slice(&qh.to_le_bytes());
                for k in 0..16 {
                    q5_1_rows.push(((r * 11 + b * 17 + k * 5) & 0xFF) as u8);
                }
            }
        }

        let single_dot =
            unsafe { vec_dot_q5_1_q8_0_avx2(&q5_1_rows[..NB * 24], &act8[..NB], COLS) };
        let scalar_dot =
            crate::kernels_iq::vec_dot_q5_1_q8_0_scalar(&q5_1_rows[..NB * 24], &act8[..NB], COLS);
        assert!(
            (single_dot - scalar_dot).abs() < 1e-3,
            "single q5_1 avx2={single_dot} vs scalar={scalar_dot}"
        );

        for tokens in [1, 3, 5, 16, 64, 65] {
            let act_arg: Vec<Q8_0ActivationBlock> = if tokens > 1 {
                let mut bm = Vec::with_capacity(tokens * NB);
                for b in 0..NB {
                    for t in 0..tokens {
                        bm.push(act8[t * NB + b]);
                    }
                }
                bm
            } else {
                act8[..NB].to_vec()
            };
            let mut out_a = vec![f32::NAN; tokens * ROWS];
            unsafe {
                if tokens == 1 {
                    decode_q80_family_avx2::<Q80_FMT_Q5_1>(
                        &q5_1_rows,
                        &act_arg,
                        COLS,
                        out_a.as_mut_ptr(),
                    );
                } else {
                    prefill_q80_family_avx2::<Q80_FMT_Q5_1>(
                        &q5_1_rows,
                        &act_arg,
                        COLS,
                        tokens,
                        out_a.as_mut_ptr(),
                        ROWS,
                    );
                }
            }
            if std::arch::is_x86_feature_detected!("avxvnni") {
                let mut out_v = vec![f32::NAN; tokens * ROWS];
                unsafe {
                    if tokens == 1 {
                        decode_q80_family_vnni::<Q80_FMT_Q5_1>(
                            &q5_1_rows,
                            &act_arg,
                            COLS,
                            out_v.as_mut_ptr(),
                        );
                    } else {
                        prefill_q80_family_vnni::<Q80_FMT_Q5_1>(
                            &q5_1_rows,
                            &act_arg,
                            COLS,
                            tokens,
                            out_v.as_mut_ptr(),
                            ROWS,
                        );
                    }
                }
                assert_eq!(out_a, out_v, "Q5_1 avxvnni mismatch tokens={tokens}");
            }
            for t in [0, tokens - 1] {
                for r in 0..ROWS {
                    let row = &q5_1_rows[r * NB * 24..(r + 1) * NB * 24];
                    let ref_val = crate::kernels_iq::vec_dot_q5_1_q8_0_scalar(
                        row,
                        &act8[t * NB..(t + 1) * NB],
                        COLS,
                    );
                    let diff = (out_a[t * ROWS + r] - ref_val).abs();
                    assert!(
                        diff < 5e-3,
                        "Q5_1 tokens={tokens} t={t} r={r}: got={} ref={ref_val} diff={diff}",
                        out_a[t * ROWS + r]
                    );
                }
            }
        }
    }

    #[test]
    fn q5_0_and_q8_0_vnni_match_avx2_and_scalar() {
        if !has_avx2_fma()
            || !std::arch::is_x86_feature_detected!("f16c")
            || !std::arch::is_x86_feature_detected!("avxvnni")
        {
            return;
        }
        const COLS: usize = 896;
        const ROWS: usize = 3;
        const NB: usize = COLS / 32;
        let input: Vec<f32> = (0..65 * COLS)
            .map(|j| ((j * 19 + j / 31) % 127) as f32 * 0.015 - 0.95)
            .collect();
        let mut act8 = vec![Q8_0ActivationBlock::default(); input.len() / 32];
        quantize_row_q8_0_into(&input, &mut act8);

        // Synthetic Q8_0 rows including -128 edge-case weights.
        let mut q8_rows = Vec::with_capacity(ROWS * NB * 34);
        let mut q5_rows = Vec::with_capacity(ROWS * NB * 22);
        for r in 0..ROWS {
            q8_rows.extend_from_slice(&quantize_row_to_gguf_q8_0(&input[r * COLS..(r + 1) * COLS]));
            if r == 0 {
                // Inject -128 into the first Q8_0 block.
                q8_rows[2] = (-128i8) as u8;
                q8_rows[3] = (-128i8) as u8;
            }
            for b in 0..NB {
                let d_bits = 0x3000u16; // f16 0.125
                q5_rows.extend_from_slice(&d_bits.to_le_bytes());
                let qh: u32 =
                    (r as u32).wrapping_mul(0x9E37_79B9) ^ (b as u32).wrapping_mul(0x85EB_CA6B);
                q5_rows.extend_from_slice(&qh.to_le_bytes());
                for k in 0..16 {
                    q5_rows.push(((r * 7 + b * 13 + k * 5) & 0xFF) as u8);
                }
            }
        }

        for tokens in [1, 3, 5, 16, 64, 65] {
            // `tokens > 1` expects block-major `(b, m)` layout matching `quantized_gemm_batch_shared`.
            let act_arg: Vec<Q8_0ActivationBlock> = if tokens > 1 {
                let mut bm = Vec::with_capacity(tokens * NB);
                for b in 0..NB {
                    for t in 0..tokens {
                        bm.push(act8[t * NB + b]);
                    }
                }
                bm
            } else {
                act8[..NB].to_vec()
            };
            let mut out_q8_a = vec![0.0f32; tokens * ROWS];
            let mut out_q8_v = vec![f32::NAN; tokens * ROWS];
            let mut out_q5_a = vec![0.0f32; tokens * ROWS];
            let mut out_q5_v = vec![f32::NAN; tokens * ROWS];
            unsafe {
                if tokens == 1 {
                    decode_q80_family_avx2::<Q80_FMT_Q8_0>(
                        &q8_rows,
                        &act_arg,
                        COLS,
                        out_q8_a.as_mut_ptr(),
                    );
                    decode_q80_family_vnni::<Q80_FMT_Q8_0>(
                        &q8_rows,
                        &act_arg,
                        COLS,
                        out_q8_v.as_mut_ptr(),
                    );
                    decode_q80_family_avx2::<Q80_FMT_Q5_0>(
                        &q5_rows,
                        &act_arg,
                        COLS,
                        out_q5_a.as_mut_ptr(),
                    );
                    decode_q80_family_vnni::<Q80_FMT_Q5_0>(
                        &q5_rows,
                        &act_arg,
                        COLS,
                        out_q5_v.as_mut_ptr(),
                    );
                } else {
                    prefill_q80_family_avx2::<Q80_FMT_Q8_0>(
                        &q8_rows,
                        &act_arg,
                        COLS,
                        tokens,
                        out_q8_a.as_mut_ptr(),
                        ROWS,
                    );
                    prefill_q80_family_vnni::<Q80_FMT_Q8_0>(
                        &q8_rows,
                        &act_arg,
                        COLS,
                        tokens,
                        out_q8_v.as_mut_ptr(),
                        ROWS,
                    );
                    prefill_q80_family_avx2::<Q80_FMT_Q5_0>(
                        &q5_rows,
                        &act_arg,
                        COLS,
                        tokens,
                        out_q5_a.as_mut_ptr(),
                        ROWS,
                    );
                    prefill_q80_family_vnni::<Q80_FMT_Q5_0>(
                        &q5_rows,
                        &act_arg,
                        COLS,
                        tokens,
                        out_q5_v.as_mut_ptr(),
                        ROWS,
                    );
                }
            }
            assert_eq!(out_q8_a, out_q8_v, "Q8_0 tokens={tokens}");
            assert_eq!(out_q5_a, out_q5_v, "Q5_0 tokens={tokens}");
            for t in [0, tokens - 1] {
                for r in 0..ROWS {
                    let ref_q8 = vec_dot_q8_0_q8_0_scalar(
                        &q8_rows[r * NB * 34..(r + 1) * NB * 34],
                        &act8[t * NB..(t + 1) * NB],
                        COLS,
                    );
                    let ref_q5 = crate::kernels_iq::vec_dot_q5_0_q8_0_scalar(
                        &q5_rows[r * NB * 22..(r + 1) * NB * 22],
                        &act8[t * NB..(t + 1) * NB],
                        COLS,
                    );
                    assert!(
                        (out_q8_v[t * ROWS + r] - ref_q8).abs() < 1e-3,
                        "Q8_0 t={t} r={r} got={} ref={ref_q8}",
                        out_q8_v[t * ROWS + r]
                    );
                    assert!(
                        (out_q5_v[t * ROWS + r] - ref_q5).abs() < 1e-3,
                        "Q5_0 t={t} r={r} got={} ref={ref_q5}",
                        out_q5_v[t * ROWS + r]
                    );
                }
            }
        }
    }

    #[test]
    fn quantize_q8_0_avx2_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let n: usize = 896 + 17;
        let src: Vec<f32> = (0..n)
            .map(|i| (((i * 73 + 19) % 401) as f32 - 200.0) * 0.037)
            .collect();
        let nb = n.div_ceil(32);
        let mut scalar = vec![crate::kernels::Q8_0ActivationBlock::default(); nb];
        for (b, sblk) in scalar.iter_mut().enumerate().take(nb) {
            let start = b * 32;
            let end = (start + 32).min(n);
            let mut amax = 0.0f32;
            for &v in &src[start..end] {
                amax = amax.max(v.abs());
            }
            let d = amax / 127.0;
            let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            sblk.d = d;
            let mut bsum = 0i32;
            for (j, &v) in src[start..end].iter().enumerate() {
                let q = (v * id).round_ties_even().clamp(-127.0, 127.0) as i8;
                sblk.qs[j] = q;
                bsum += q as i32;
            }
            sblk.bsum = bsum;
            sblk.d_sum = d * (bsum as f32);
        }
        let mut simd = vec![crate::kernels::Q8_0ActivationBlock::default(); nb];
        crate::kernels::quantize_row_q8_0_into(&src, &mut simd);
        for b in 0..nb {
            assert!((simd[b].d - scalar[b].d).abs() < 1e-6, "block {b} d");
            assert_eq!(simd[b].qs, scalar[b].qs, "block {b} qs");
            assert_eq!(simd[b].bsum, scalar[b].bsum, "block {b} bsum");
            assert!(
                (simd[b].d_sum - scalar[b].d_sum).abs() < 1e-4,
                "block {b} d_sum"
            );
        }
    }
}

/// Stream a contiguous strip of raw K-quant weight rows through `MatrixBlock` activations.
/// Dispatches to isolated `#[inline(never)]` functions so decode never allocates or
/// probes prefill stack frames (`lanes[MAX_PASS]`).
/// Caller checks the ISA, full blocks and disjoint output row ranges.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn project_k_fmt<const Q: u8>(
    weights: &[u8],
    input: &[MatrixBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
) {
    if std::arch::is_x86_feature_detected!("avxvnni") {
        if tokens == 1 {
            decode_k_strip_vnni::<Q>(weights, input, cols, out);
        } else if tokens >= 6 {
            prefill_k_single_pass_vnni::<Q>(weights, input, cols, tokens, out, pitch);
        } else {
            small_prefill_k_vnni::<Q>(weights, input, cols, tokens, out, pitch);
        }
    } else if tokens == 1 {
        decode_k_strip_avx2::<Q>(weights, input, cols, out);
    } else if tokens >= 6 {
        prefill_k_single_pass_avx2::<Q>(weights, input, cols, tokens, out, pitch);
    } else {
        small_prefill_k_avx2::<Q>(weights, input, cols, tokens, out, pitch);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(dead_code)]
pub(crate) unsafe fn project_k<const Q5: bool>(
    weights: &[u8],
    input: &[MatrixBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
) {
    if Q5 {
        project_k_fmt::<5>(weights, input, cols, tokens, out, pitch)
    } else {
        project_k_fmt::<6>(weights, input, cols, tokens, out, pitch)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn decode_k_strip_vnni<const Q: u8>(
    weights: &[u8],
    input: &[MatrixBlock],
    cols: usize,
    out: *mut f32,
) {
    decode_k_strip::<Q, true>(weights, input, cols, out);
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn decode_k_strip_avx2<const Q: u8>(
    weights: &[u8],
    input: &[MatrixBlock],
    cols: usize,
    out: *mut f32,
) {
    decode_k_strip::<Q, false>(weights, input, cols, out);
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn prefill_k_single_pass_vnni<const Q: u8>(
    weights: &[u8],
    input: &[MatrixBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
) {
    with_k_prefill_scratch::<Q>(
        tokens.min(PROMPT_TILE) * prefill_rows(tokens),
        |lanes_ptr, corr_ptr| {
            prefill_k_vnni_body::<Q>(
                weights, input, cols, tokens, out, pitch, lanes_ptr, corr_ptr,
            );
        },
    );
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn prefill_k_single_pass_avx2<const Q: u8>(
    weights: &[u8],
    input: &[MatrixBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
) {
    with_k_prefill_scratch::<Q>(tokens, |lanes_ptr, corr_ptr| {
        prefill_k_avx2_body::<Q>(
            weights, input, cols, tokens, out, pitch, lanes_ptr, corr_ptr,
        );
    });
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn prefill_k_vnni_body<const Q: u8>(
    weights: &[u8],
    input: &[MatrixBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
    lanes_ptr: *mut std::arch::x86_64::__m256,
    corr_ptr: *mut f32,
) {
    prefill_k_single_pass::<Q, true>(
        weights, input, cols, tokens, out, pitch, lanes_ptr, corr_ptr,
    );
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn prefill_k_avx2_body<const Q: u8>(
    weights: &[u8],
    input: &[MatrixBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
    lanes_ptr: *mut std::arch::x86_64::__m256,
    corr_ptr: *mut f32,
) {
    prefill_k_single_pass::<Q, false>(
        weights, input, cols, tokens, out, pitch, lanes_ptr, corr_ptr,
    );
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct AlignedVec8([f32; 8]);

#[cfg(target_arch = "x86_64")]
unsafe fn with_k_prefill_scratch<const Q: u8>(
    tokens: usize,
    f: impl FnOnce(*mut std::arch::x86_64::__m256, *mut f32),
) {
    std::thread_local! {
        static K_PREFILL_LANES: std::cell::RefCell<Vec<AlignedVec8>> = const { std::cell::RefCell::new(Vec::new()) };
        static K_PREFILL_CORR: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    K_PREFILL_LANES.with(|lanes_cell| {
        K_PREFILL_CORR.with(|corr_cell| {
            let mut lanes_vec = lanes_cell.borrow_mut();
            if lanes_vec.len() < tokens {
                lanes_vec.resize(tokens, AlignedVec8([0.0; 8]));
            }
            let mut corr_vec = corr_cell.borrow_mut();
            if Q != 6 && corr_vec.len() < tokens {
                corr_vec.resize(tokens, 0.0);
            }
            f(lanes_vec.as_mut_ptr().cast(), corr_vec.as_mut_ptr());
        });
    });
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn small_prefill_k_vnni<const Q: u8>(
    weights: &[u8],
    input: &[MatrixBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
) {
    small_prefill_k::<Q, true>(weights, input, cols, tokens, out, pitch);
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn small_prefill_k_avx2<const Q: u8>(
    weights: &[u8],
    input: &[MatrixBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
) {
    small_prefill_k::<Q, false>(weights, input, cols, tokens, out, pitch);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[cfg(test)]
unsafe fn project_k_fmt_vnni<const Q: u8>(
    weights: &[u8],
    input: &[MatrixBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
) {
    if tokens == 1 {
        decode_k_strip_vnni::<Q>(weights, input, cols, out);
    } else if tokens >= 6 {
        prefill_k_single_pass_vnni::<Q>(weights, input, cols, tokens, out, pitch);
    } else {
        small_prefill_k_vnni::<Q>(weights, input, cols, tokens, out, pitch);
    }
}

#[cfg(target_arch = "x86_64")]
#[cfg(test)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn project_tiles_fmt_avx2<const Q: u8>(
    weights: &[u8],
    input: &[MatrixBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
) {
    if tokens == 1 {
        decode_k_strip_avx2::<Q>(weights, input, cols, out);
    } else if tokens >= 6 {
        prefill_k_single_pass_avx2::<Q>(weights, input, cols, tokens, out, pitch);
    } else {
        small_prefill_k_avx2::<Q>(weights, input, cols, tokens, out, pitch);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
const fn k_block_bytes<const Q: u8>() -> usize {
    match Q {
        4 => 144,
        5 => 176,
        _ => 210,
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_block<const Q: u8>(strip: &[u8], index: usize) {
    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
    let bytes = k_block_bytes::<Q>();
    if index >= strip.len() / bytes {
        return;
    }
    // Validate before doing pointer arithmetic, including the last pair of rows.
    let ptr = strip.as_ptr().add(index * bytes);
    _mm_prefetch::<_MM_HINT_T0>(ptr.cast());
    _mm_prefetch::<_MM_HINT_T0>(ptr.add(64).cast());
    _mm_prefetch::<_MM_HINT_T0>(ptr.add(128).cast());
    _mm_prefetch::<_MM_HINT_T0>(ptr.add(bytes - 1).cast());
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn unpack_k_superblock<const Q: u8>(
    blk: &[u8],
    weights: &mut [std::arch::x86_64::__m256i; 8],
    factors: &mut [std::arch::x86_64::__m256i; 8],
) -> (
    f32,
    f32,
    std::arch::x86_64::__m128i,
    std::arch::x86_64::__m256i,
) {
    use std::arch::x86_64::*;
    let mask0f = _mm256_set1_epi8(0x0F);
    if Q == 4 {
        let d_pair = _mm_cvtph_ps(_mm_loadl_epi64(blk.as_ptr().cast()));
        let d_w = _mm_cvtss_f32(d_pair);
        let dmin_w = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(d_pair, d_pair));
        let (scales, offsets) = unpack_k4_scales_offsets(blk);
        let qs = blk[16..].as_ptr();
        for chunk in 0..4 {
            let qraw = _mm256_loadu_si256(qs.add(chunk * 32).cast::<__m256i>());
            weights[2 * chunk] = _mm256_and_si256(qraw, mask0f);
            weights[2 * chunk + 1] = _mm256_and_si256(_mm256_srli_epi16::<4>(qraw), mask0f);
            factors[2 * chunk] = _mm256_set1_epi16(i16::from(scales[2 * chunk]));
            factors[2 * chunk + 1] = _mm256_set1_epi16(i16::from(scales[2 * chunk + 1]));
        }
        (d_w, dmin_w, offsets, _mm256_setzero_si256())
    } else if Q == 5 {
        let mask_bit4 = _mm256_set1_epi8(0x10);
        let d_pair = _mm_cvtph_ps(_mm_loadl_epi64(blk.as_ptr().cast()));
        let d_w = _mm_cvtss_f32(d_pair);
        let dmin_w = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(d_pair, d_pair));
        let (scales, offsets) = unpack_k4_scales_offsets(blk);
        let qh = _mm256_loadu_si256(blk[16..48].as_ptr().cast::<__m256i>());
        let qs = blk[48..].as_ptr();
        for chunk in 0..4 {
            let qraw = _mm256_loadu_si256(qs.add(chunk * 32).cast::<__m256i>());
            let lo4 = _mm256_and_si256(qraw, mask0f);
            let hi4 = _mm256_and_si256(_mm256_srli_epi16::<4>(qraw), mask0f);
            let h0 = match 2 * chunk {
                0 => _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_bit4),
                2 => _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_bit4),
                4 => _mm256_and_si256(qh, mask_bit4),
                _ => _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_bit4),
            };
            let h1 = match 2 * chunk + 1 {
                1 => _mm256_and_si256(_mm256_slli_epi16::<3>(qh), mask_bit4),
                3 => _mm256_and_si256(_mm256_slli_epi16::<1>(qh), mask_bit4),
                5 => _mm256_and_si256(_mm256_srli_epi16::<1>(qh), mask_bit4),
                _ => _mm256_and_si256(_mm256_srli_epi16::<3>(qh), mask_bit4),
            };
            weights[2 * chunk] = _mm256_or_si256(lo4, h0);
            weights[2 * chunk + 1] = _mm256_or_si256(hi4, h1);
            factors[2 * chunk] = _mm256_set1_epi16(i16::from(scales[2 * chunk]));
            factors[2 * chunk + 1] = _mm256_set1_epi16(i16::from(scales[2 * chunk + 1]));
        }
        (d_w, dmin_w, offsets, _mm256_setzero_si256())
    } else {
        let mask30 = _mm256_set1_epi8(0x30);
        let ql = blk[0..128].as_ptr();
        let qh = blk[128..192].as_ptr();
        let packed_scales = _mm_loadu_si128(blk[192..208].as_ptr().cast());
        let d_w = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(read_u16(
            &blk[208..210],
        )))));
        let group_scales = q6_decode_scales(packed_scales);
        for half in 0..2 {
            let ql_h = ql.add(half * 64);
            let qh_h = qh.add(half * 32);
            let ql_lo32 = _mm256_loadu_si256(ql_h.cast::<__m256i>());
            let ql_hi32 = _mm256_loadu_si256(ql_h.add(32).cast::<__m256i>());
            let qh_32 = _mm256_loadu_si256(qh_h.cast::<__m256i>());
            let quants = [
                _mm256_or_si256(
                    _mm256_and_si256(ql_lo32, mask0f),
                    _mm256_and_si256(_mm256_slli_epi16::<4>(qh_32), mask30),
                ),
                _mm256_or_si256(
                    _mm256_and_si256(ql_hi32, mask0f),
                    _mm256_and_si256(_mm256_slli_epi16::<2>(qh_32), mask30),
                ),
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql_lo32), mask0f),
                    _mm256_and_si256(qh_32, mask30),
                ),
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql_hi32), mask0f),
                    _mm256_and_si256(_mm256_srli_epi16::<2>(qh_32), mask30),
                ),
            ];
            for (j, q) in quants.into_iter().enumerate() {
                let index = 4 * half + j;
                weights[index] = q;
                factors[index] = decode_factor(group_scales, index);
            }
        }
        (
            d_w,
            0.0,
            _mm_setzero_si128(),
            _mm256_cvtepi8_epi16(packed_scales),
        )
    }
}

// Limit the hot set per core. 64 aligned MatrixBlocks occupy 20 KiB,
// with at most 18 KiB of partial sums for eight output rows.
#[cfg(target_arch = "x86_64")]
const PROMPT_TILE: usize = 64;

#[cfg(target_arch = "x86_64")]
fn prefill_rows(tokens: usize) -> usize {
    if tokens >= 32 {
        8
    } else {
        1
    }
}

/// Share one unpack per weight block across each prompt tile.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn prefill_k_single_pass<const Q: u8, const VNNI: bool>(
    weights: &[u8],
    input: &[MatrixBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
    lanes_ptr: *mut std::arch::x86_64::__m256,
    corr_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let nb = cols.div_ceil(256);
    let blk_bytes = k_block_bytes::<Q>();
    let row_bytes = nb * blk_bytes;
    let mut w_buf = [_mm256_setzero_si256(); 8];
    let mut f_buf = [_mm256_setzero_si256(); 8];

    let mut row_offset: usize;
    let mut start: usize;
    let mut count: usize;
    macro_rules! tile_pass {
        ($t:expr, $b:expr, $d_w:expr, $dmin_w:expr, $offsets:expr, $q6_scales:expr, $n:literal, $first:expr) => {{
            let mut acc = [_mm256_setzero_si256(); $n];
            // Block-major layout: consecutive tokens at block `$b` are contiguous in memory.
            let b_base = input.as_ptr().add($b * tokens + start + $t);
            for c in 0..8 {
                let w = w_buf[c];
                let f = f_buf[c];
                for k in 0..$n {
                    let x = _mm256_loadu_si256((*b_base.add(k)).qs.as_ptr().add(c * 32).cast());
                    let pairs = _mm256_maddubs_epi16(w, x);
                    acc[k] = if VNNI {
                        _mm256_dpwssd_avx_epi32(acc[k], pairs, f)
                    } else {
                        _mm256_add_epi32(acc[k], _mm256_madd_epi16(pairs, f))
                    };
                }
            }
            // Each 128-bit half holds the four pair sums of one token.
            // Pair tokens 0/4 through 3/7 so two horizontal adds produce
            // corrections in token order. Leave the scalar tail unchanged.
            if VNNI && Q != 6 && $n == 8 {
                let off = _mm256_broadcastsi128_si256($offsets);
                let products = |i: usize| {
                    let sums = |k: usize| _mm_loadu_si128((*b_base.add(k)).sums32.as_ptr().cast());
                    _mm256_madd_epi16(_mm256_set_m128i(sums(i + 4), sums(i)), off)
                };
                let ab = _mm256_hadd_epi32(products(0), products(1));
                let cd = _mm256_hadd_epi32(products(2), products(3));
                let offsets = _mm256_cvtepi32_ps(_mm256_hadd_epi32(ab, cd));
                let ds = std::array::from_fn::<_, 8, _>(|i| (*b_base.add(i)).d);
                let factor = _mm256_mul_ps(_mm256_set1_ps(-$dmin_w), _mm256_loadu_ps(ds.as_ptr()));
                let dst = corr_ptr.add(row_offset + $t);
                let old = if $first {
                    _mm256_setzero_ps()
                } else {
                    _mm256_loadu_ps(dst)
                };
                _mm256_storeu_ps(dst, _mm256_fmadd_ps(factor, offsets, old));
            }
            for k in 0..$n {
                let a = &*b_base.add(k);
                let d = a.d;
                if Q == 6 {
                    let sums = _mm256_loadu_si256(a.sums16.as_ptr().cast());
                    let center = _mm256_slli_epi32::<5>(_mm256_madd_epi16($q6_scales, sums));
                    let integer = _mm256_sub_epi32(acc[k], center);
                    let scale = _mm256_set1_ps($d_w * d);
                    let fval = _mm256_cvtepi32_ps(integer);
                    let out_v = if $first {
                        _mm256_mul_ps(scale, fval)
                    } else {
                        _mm256_fmadd_ps(scale, fval, *lanes_ptr.add(row_offset + $t + k))
                    };
                    lanes_ptr.add(row_offset + $t + k).write(out_v);
                } else {
                    let scale = _mm256_set1_ps($d_w * d);
                    let fval = _mm256_cvtepi32_ps(acc[k]);
                    let out_v = if $first {
                        _mm256_mul_ps(scale, fval)
                    } else {
                        _mm256_fmadd_ps(scale, fval, *lanes_ptr.add(row_offset + $t + k))
                    };
                    lanes_ptr.add(row_offset + $t + k).write(out_v);
                    if !VNNI || $n != 8 {
                        let small = _mm_loadu_si128(a.sums32.as_ptr().cast());
                        let prod = _mm_madd_epi16(small, $offsets);
                        let pair = _mm_add_epi32(prod, _mm_srli_si128::<8>(prod));
                        let offset =
                            _mm_cvtsi128_si32(_mm_add_epi32(pair, _mm_srli_si128::<4>(pair)));
                        let c_prev = if $first {
                            0.0
                        } else {
                            *corr_ptr.add(row_offset + $t + k)
                        };
                        *corr_ptr.add(row_offset + $t + k) = _mm_cvtss_f32(_mm_fmadd_ss(
                            _mm_set_ss(-$dmin_w * d),
                            _mm_set_ss(offset as f32),
                            _mm_set_ss(c_prev),
                        ));
                    }
                }
            }
        }};
    }

    macro_rules! run_block {
        ($row:expr, $b:expr, $first:expr) => {{
            let blk = $row.get_unchecked($b * blk_bytes..($b + 1) * blk_bytes);
            let (d_w, dmin_w, offsets, q6_scales) =
                unpack_k_superblock::<Q>(blk, &mut w_buf, &mut f_buf);
            let mut t = 0usize;
            while t + 8 <= count {
                tile_pass!(t, $b, d_w, dmin_w, offsets, q6_scales, 8, $first);
                t += 8;
            }
            while t + 4 <= count {
                tile_pass!(t, $b, d_w, dmin_w, offsets, q6_scales, 4, $first);
                t += 4;
            }
            while t < count {
                tile_pass!(t, $b, d_w, dmin_w, offsets, q6_scales, 1, $first);
                t += 1;
            }
        }};
    }

    let group = if VNNI { prefill_rows(tokens) } else { 1 };
    for (strip, rows) in weights.chunks(group * row_bytes).enumerate() {
        // Keep the block-major input stride at the full token count. Only
        // accumulation scratch is tiled. Reduce each row in original order.
        let step = if VNNI { PROMPT_TILE } else { tokens };
        for first in (0..tokens).step_by(step) {
            start = first;
            count = step.min(tokens - first);
            // Scratch holds group * count entries. Use the actual row count
            // for the final partial strip. Never read the Q6 correction pointer.
            for (r, row) in rows.chunks_exact(row_bytes).enumerate() {
                row_offset = r * count;
                run_block!(row, 0, true);
            }
            for b in 1..nb {
                for (r, row) in rows.chunks_exact(row_bytes).enumerate() {
                    row_offset = r * count;
                    run_block!(row, b, false);
                }
            }
            for t in 0..count {
                for r in 0..rows.len() / row_bytes {
                    let idx = r * count + t;
                    let v = *lanes_ptr.add(idx);
                    let value = if Q == 6 {
                        reduce_k(v)
                    } else {
                        reduce_k(v) + *corr_ptr.add(idx)
                    };
                    *out.add((start + t) * pitch + strip * group + r) = value;
                }
            }
        }
    }
}

// The two rows run concurrently. When the lookahead crosses a boundary,
// advance both streams to the next pair, skipping the already consumed row.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn next_pair_block(row: usize, block: usize, nb: usize) -> usize {
    // Keep a longer distance for FFN down projections without
    // skipping over a pair on short vocabulary rows.
    let ahead = block + nb.min(8);
    row * nb + ahead + if ahead >= nb { nb } else { 0 }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn q6_decode_scales(ps: std::arch::x86_64::__m128i) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    // Place the two signed scales for each 32-byte group in opposite
    // 128-bit halves, so a single lane-local shuffle expands each pair.
    let order = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    _mm256_cvtepi8_epi16(_mm_shuffle_epi8(ps, order))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn decode_factor(
    sc: std::arch::x86_64::__m256i,
    index: usize,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    _mm256_shuffle_epi8(sc, _mm256_set1_epi16(0x0100 + index as i16 * 0x0202))
}

// Expand both Q4_K/Q5_K headers in parallel, one row per 128-bit lane.
// Each lane starts with [d,dmin | x | y | z] as four dwords. x and y
// carry the low four scales and minima, plus the top bits for groups 4..8.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn unpack_scale_pair(a: &[u8], b: &[u8]) -> [std::arch::x86_64::__m256i; 3] {
    use std::arch::x86_64::*;
    let header = _mm256_set_m128i(
        _mm_loadu_si128(b.as_ptr().cast()),
        _mm_loadu_si128(a.as_ptr().cast()),
    );
    let xy = _mm256_srli_si256::<4>(header);
    let z = _mm256_shuffle_epi32::<0xff>(header);
    let nibbles = _mm256_unpacklo_epi32(z, _mm256_srli_epi16::<4>(z));
    let lo = _mm256_and_si256(xy, _mm256_set1_epi8(63));
    let hi = _mm256_or_si256(
        _mm256_and_si256(nibbles, _mm256_set1_epi8(15)),
        _mm256_and_si256(_mm256_srli_epi16::<2>(xy), _mm256_set1_epi8(48)),
    );
    let both = _mm256_unpacklo_epi32(lo, hi);
    let scales = _mm256_unpacklo_epi8(both, _mm256_setzero_si256());
    let mins = _mm256_unpackhi_epi8(both, _mm256_setzero_si256());
    [
        _mm256_permute2x128_si256::<0x00>(scales, scales),
        _mm256_permute2x128_si256::<0x11>(scales, scales),
        mins,
    ]
}

/// Two-row decode strip with lookahead prefetching into L1 across row boundaries.
/// Shares quantized activation loads across adjacent weight rows while preserving exact
/// per-block floating-point reduction order.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn decode_k_strip<const Q: u8, const VNNI: bool>(
    weights: &[u8],
    input: &[MatrixBlock],
    cols: usize,
    out: *mut f32,
) {
    use std::arch::x86_64::*;
    let nb = cols.div_ceil(256);
    let blk_bytes = k_block_bytes::<Q>();
    let row_bytes = nb * blk_bytes;
    let n_rows = weights.len() / row_bytes;
    let mask0f = _mm256_set1_epi8(0x0F);
    let mask_bit4 = _mm256_set1_epi8(0x10);
    let mask30 = _mm256_set1_epi8(0x30);

    let mut j = 0usize;
    while j + 2 <= n_rows {
        let r0 = weights.as_ptr().add(j * row_bytes);
        let r1 = r0.add(row_bytes);
        let mut lanes0 = _mm256_setzero_ps();
        let mut lanes1 = _mm256_setzero_ps();
        let mut corrections = _mm_setzero_ps();

        for b in 0..nb {
            if nb >= 4 {
                let next = next_pair_block(j, b, nb);
                prefetch_block::<Q>(weights, next);
                prefetch_block::<Q>(weights, next + nb);
            }
            let a = input.get_unchecked(b);
            let ap = a.qs.as_ptr();
            let d = a.d;
            let b0 = std::slice::from_raw_parts(r0.add(b * blk_bytes), blk_bytes);
            let b1 = std::slice::from_raw_parts(r1.add(b * blk_bytes), blk_bytes);

            if Q == 6 {
                let d0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(read_u16(
                    &b0[208..210],
                )))));
                let d1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(read_u16(
                    &b1[208..210],
                )))));
                let ps0 = _mm_loadu_si128(b0[192..208].as_ptr().cast());
                let ps1 = _mm_loadu_si128(b1[192..208].as_ptr().cast());
                let mut acc0 = _mm256_setzero_si256();
                let mut acc1 = _mm256_setzero_si256();
                // Two independent integer chains avoid a dependency through
                // all eight VNNI groups. Rejoin before correction and FMA.
                let mut high0 = _mm256_setzero_si256();
                let mut high1 = _mm256_setzero_si256();
                let scales0 = q6_decode_scales(ps0);
                let scales1 = q6_decode_scales(ps1);
                for half in 0..2 {
                    let ql0_lo = _mm256_loadu_si256(b0.as_ptr().add(half * 64).cast());
                    let ql0_hi = _mm256_loadu_si256(b0.as_ptr().add(half * 64 + 32).cast());
                    let qh0 = _mm256_loadu_si256(b0.as_ptr().add(128 + half * 32).cast());
                    let ql1_lo = _mm256_loadu_si256(b1.as_ptr().add(half * 64).cast());
                    let ql1_hi = _mm256_loadu_si256(b1.as_ptr().add(half * 64 + 32).cast());
                    let qh1 = _mm256_loadu_si256(b1.as_ptr().add(128 + half * 32).cast());
                    let q0s = [
                        _mm256_or_si256(
                            _mm256_and_si256(ql0_lo, mask0f),
                            _mm256_and_si256(_mm256_slli_epi16::<4>(qh0), mask30),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(ql0_hi, mask0f),
                            _mm256_and_si256(_mm256_slli_epi16::<2>(qh0), mask30),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ql0_lo), mask0f),
                            _mm256_and_si256(qh0, mask30),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ql0_hi), mask0f),
                            _mm256_and_si256(_mm256_srli_epi16::<2>(qh0), mask30),
                        ),
                    ];
                    let q1s = [
                        _mm256_or_si256(
                            _mm256_and_si256(ql1_lo, mask0f),
                            _mm256_and_si256(_mm256_slli_epi16::<4>(qh1), mask30),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(ql1_hi, mask0f),
                            _mm256_and_si256(_mm256_slli_epi16::<2>(qh1), mask30),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ql1_lo), mask0f),
                            _mm256_and_si256(qh1, mask30),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ql1_hi), mask0f),
                            _mm256_and_si256(_mm256_srli_epi16::<2>(qh1), mask30),
                        ),
                    ];
                    for k in 0..4 {
                        let x = _mm256_loadu_si256(ap.add(half * 128 + k * 32).cast());
                        let index = 4 * half + k;
                        let f0 = decode_factor(scales0, index);
                        let f1 = decode_factor(scales1, index);
                        let p0 = _mm256_maddubs_epi16(q0s[k], x);
                        let p1 = _mm256_maddubs_epi16(q1s[k], x);
                        if VNNI {
                            if k % 2 == 0 {
                                acc0 = _mm256_dpwssd_avx_epi32(acc0, p0, f0);
                                acc1 = _mm256_dpwssd_avx_epi32(acc1, p1, f1);
                            } else {
                                high0 = _mm256_dpwssd_avx_epi32(high0, p0, f0);
                                high1 = _mm256_dpwssd_avx_epi32(high1, p1, f1);
                            }
                        } else {
                            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, f0));
                            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, f1));
                        }
                    }
                }
                if VNNI {
                    acc0 = _mm256_add_epi32(acc0, high0);
                    acc1 = _mm256_add_epi32(acc1, high1);
                }
                let sums = _mm256_loadu_si256(a.sums16.as_ptr().cast());
                let c0 = _mm256_slli_epi32::<5>(_mm256_madd_epi16(_mm256_cvtepi8_epi16(ps0), sums));
                let c1 = _mm256_slli_epi32::<5>(_mm256_madd_epi16(_mm256_cvtepi8_epi16(ps1), sums));
                lanes0 = _mm256_fmadd_ps(
                    _mm256_set1_ps(d0 * d),
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0, c0)),
                    lanes0,
                );
                lanes1 = _mm256_fmadd_ps(
                    _mm256_set1_ps(d1 * d),
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1, c1)),
                    lanes1,
                );
            } else {
                let dp0 = _mm_cvtph_ps(_mm_loadl_epi64(b0.as_ptr().cast()));
                let dp1 = _mm_cvtph_ps(_mm_loadl_epi64(b1.as_ptr().cast()));
                let d0 = _mm_cvtss_f32(dp0);
                let d1 = _mm_cvtss_f32(dp1);
                let [sc0, sc1, offsets] = unpack_scale_pair(b0, b1);
                let qs_off = if Q == 4 { 16 } else { 48 };
                let qh0 = if Q == 5 {
                    _mm256_loadu_si256(b0[16..48].as_ptr().cast())
                } else {
                    _mm256_setzero_si256()
                };
                let qh1 = if Q == 5 {
                    _mm256_loadu_si256(b1[16..48].as_ptr().cast())
                } else {
                    _mm256_setzero_si256()
                };
                let mut acc0 = _mm256_setzero_si256();
                let mut acc1 = _mm256_setzero_si256();
                let mut upper0 = _mm256_setzero_si256();
                let mut upper1 = _mm256_setzero_si256();
                for chunk in 0..4 {
                    let va0 = _mm256_loadu_si256(ap.add(chunk * 64).cast());
                    let va1 = _mm256_loadu_si256(ap.add(chunk * 64 + 32).cast());
                    let qr0 = _mm256_loadu_si256(b0.as_ptr().add(qs_off + chunk * 32).cast());
                    let qr1 = _mm256_loadu_si256(b1.as_ptr().add(qs_off + chunk * 32).cast());
                    let (mut u00, mut u01) = (
                        _mm256_and_si256(qr0, mask0f),
                        _mm256_and_si256(_mm256_srli_epi16::<4>(qr0), mask0f),
                    );
                    let (mut u10, mut u11) = (
                        _mm256_and_si256(qr1, mask0f),
                        _mm256_and_si256(_mm256_srli_epi16::<4>(qr1), mask0f),
                    );
                    if Q == 5 {
                        let (h00, h01, h10, h11) = match chunk {
                            0 => (
                                _mm256_and_si256(_mm256_slli_epi16::<4>(qh0), mask_bit4),
                                _mm256_and_si256(_mm256_slli_epi16::<3>(qh0), mask_bit4),
                                _mm256_and_si256(_mm256_slli_epi16::<4>(qh1), mask_bit4),
                                _mm256_and_si256(_mm256_slli_epi16::<3>(qh1), mask_bit4),
                            ),
                            1 => (
                                _mm256_and_si256(_mm256_slli_epi16::<2>(qh0), mask_bit4),
                                _mm256_and_si256(_mm256_slli_epi16::<1>(qh0), mask_bit4),
                                _mm256_and_si256(_mm256_slli_epi16::<2>(qh1), mask_bit4),
                                _mm256_and_si256(_mm256_slli_epi16::<1>(qh1), mask_bit4),
                            ),
                            2 => (
                                _mm256_and_si256(qh0, mask_bit4),
                                _mm256_and_si256(_mm256_srli_epi16::<1>(qh0), mask_bit4),
                                _mm256_and_si256(qh1, mask_bit4),
                                _mm256_and_si256(_mm256_srli_epi16::<1>(qh1), mask_bit4),
                            ),
                            _ => (
                                _mm256_and_si256(_mm256_srli_epi16::<2>(qh0), mask_bit4),
                                _mm256_and_si256(_mm256_srli_epi16::<3>(qh0), mask_bit4),
                                _mm256_and_si256(_mm256_srli_epi16::<2>(qh1), mask_bit4),
                                _mm256_and_si256(_mm256_srli_epi16::<3>(qh1), mask_bit4),
                            ),
                        };
                        u00 = _mm256_or_si256(u00, h00);
                        u01 = _mm256_or_si256(u01, h01);
                        u10 = _mm256_or_si256(u10, h10);
                        u11 = _mm256_or_si256(u11, h11);
                    }
                    let f00 = decode_factor(sc0, 2 * chunk);
                    let f01 = decode_factor(sc0, 2 * chunk + 1);
                    let f10 = decode_factor(sc1, 2 * chunk);
                    let f11 = decode_factor(sc1, 2 * chunk + 1);
                    let p00 = _mm256_maddubs_epi16(u00, va0);
                    let p01 = _mm256_maddubs_epi16(u01, va1);
                    let p10 = _mm256_maddubs_epi16(u10, va0);
                    let p11 = _mm256_maddubs_epi16(u11, va1);
                    if VNNI {
                        acc0 = _mm256_dpwssd_avx_epi32(acc0, p00, f00);
                        acc1 = _mm256_dpwssd_avx_epi32(acc1, p10, f10);
                        upper0 = _mm256_dpwssd_avx_epi32(upper0, p01, f01);
                        upper1 = _mm256_dpwssd_avx_epi32(upper1, p11, f11);
                    } else {
                        acc0 = _mm256_add_epi32(
                            acc0,
                            _mm256_add_epi32(
                                _mm256_madd_epi16(p00, f00),
                                _mm256_madd_epi16(p01, f01),
                            ),
                        );
                        acc1 = _mm256_add_epi32(
                            acc1,
                            _mm256_add_epi32(
                                _mm256_madd_epi16(p10, f10),
                                _mm256_madd_epi16(p11, f11),
                            ),
                        );
                    }
                }
                if VNNI {
                    acc0 = _mm256_add_epi32(acc0, upper0);
                    acc1 = _mm256_add_epi32(acc1, upper1);
                }
                let small = _mm_loadu_si128(a.sums32.as_ptr().cast());
                let correction = _mm256_madd_epi16(_mm256_broadcastsi128_si256(small), offsets);
                let pairs = _mm_hadd_epi32(
                    _mm256_castsi256_si128(correction),
                    _mm256_extracti128_si256::<1>(correction),
                );
                let sums = _mm_cvtepi32_ps(_mm_hadd_epi32(pairs, pairs));
                let factors = _mm_unpacklo_ps(dp0, dp1);
                let mins = _mm_movehl_ps(factors, factors);
                corrections = _mm_fnmadd_ps(_mm_mul_ps(mins, _mm_set1_ps(d)), sums, corrections);
                lanes0 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * d), _mm256_cvtepi32_ps(acc0), lanes0);
                lanes1 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * d), _mm256_cvtepi32_ps(acc1), lanes1);
            }
        }
        if Q == 6 {
            *out.add(j) = reduce_k(lanes0);
            *out.add(j + 1) = reduce_k(lanes1);
        } else {
            *out.add(j) = reduce_k(lanes0) + _mm_cvtss_f32(corrections);
            *out.add(j + 1) =
                reduce_k(lanes1) + _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(corrections, corrections));
        }
        j += 2;
    }
    if j < n_rows {
        let row = &weights[j * row_bytes..(j + 1) * row_bytes];
        let y = if Q == 4 {
            k4_rows::<1, true, VNNI>(row, [input], cols)[0]
        } else if Q == 5 {
            k5_rows::<1, true, VNNI>(row, [input], cols)[0]
        } else {
            k6_rows::<1, true, VNNI>(row, [input], cols)[0]
        };
        *out.add(j) = y;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn small_prefill_k<const Q: u8, const VNNI: bool>(
    weights: &[u8],
    input: &[MatrixBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
) {
    let stride = cols.div_ceil(256);
    let bytes = stride * k_block_bytes::<Q>();
    let mut m = 0;
    macro_rules! tile {
        ($n:literal) => {{
            let acts: [&[MatrixBlock]; $n] =
                std::array::from_fn(|i| &input[(m + i) * stride..(m + i + 1) * stride]);
            for (j, row) in weights.chunks_exact(bytes).enumerate() {
                let y = if Q == 4 {
                    k4_rows::<$n, true, VNNI>(row, acts, cols)
                } else if Q == 5 {
                    k5_rows::<$n, true, VNNI>(row, acts, cols)
                } else {
                    k6_rows::<$n, true, VNNI>(row, acts, cols)
                };
                for (i, value) in y.into_iter().enumerate() {
                    *out.add((m + i) * pitch + j) = value;
                }
            }
            m += $n;
        }};
    }
    while tokens - m >= 4 {
        if tokens - m == 5 {
            tile!(5);
        } else {
            tile!(4);
        }
    }
    while m < tokens {
        tile!(1);
    }
}

/// AVX2/AVX-VNNI `Q5_0` dot product (`22` bytes per `32` elements).
///
/// # Safety
/// Caller must ensure `avx2`, `w_raw.len() >= cols.div_ceil(32) * 22`, and `act.len() >= cols.div_ceil(32)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_q5_0_q8_0_avx2(
    w_raw: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let nb = cols.div_ceil(32);
    let mask0f = _mm_set1_epi8(0x0F);
    let sel = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let bit16 = _mm256_set1_epi8(0x10);
    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    let wp = w_raw.as_ptr();
    let mut sumf = 0.0f32;
    for (b, a) in act.iter().enumerate().take(nb) {
        let blk = wp.add(b * 22);
        let d_w = f16_to_f32(read_u16(std::slice::from_raw_parts(blk, 2)));
        let qh = std::ptr::read_unaligned(blk.add(2).cast::<i32>());
        let qs16 = _mm_loadu_si128(blk.add(6).cast::<__m128i>());
        let hi_raw = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(qh), sel), bits);
        let hi = _mm256_andnot_si256(_mm256_cmpeq_epi8(hi_raw, zero), bit16);
        let nibs = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16::<4>(qs16), mask0f),
            _mm_and_si128(qs16, mask0f),
        );
        let u5 = _mm256_or_si256(nibs, hi);
        let va = _mm256_loadu_si256(a.qs.as_ptr().cast::<__m256i>());
        let prod32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u5, va), ones);
        let sumi = hsum256_epi32(prod32) - (a.bsum << 4);
        sumf += d_w * a.d * (sumi as f32);
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
pub(crate) const Q80_FMT_Q8_0: u8 = 0;
#[cfg(target_arch = "x86_64")]
pub(crate) const Q80_FMT_Q5_0: u8 = 1;
#[cfg(target_arch = "x86_64")]
pub(crate) const Q80_FMT_Q5_1: u8 = 2;

/// AVX2 integer `Q5_1 × Q8_0` dot product leveraging precomputed `Q8_0ActivationBlock::d_sum`.
///
/// # Safety
/// Caller must ensure `avx2`, `w_raw.len() >= cols.div_ceil(32) * 24`, and `act.len() >= cols.div_ceil(32)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn vec_dot_q5_1_q8_0_avx2(
    w_raw: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> f32 {
    use std::arch::x86_64::*;
    let nb = cols.div_ceil(32);
    let mask0f = _mm_set1_epi8(0x0F);
    let sel = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let bit16 = _mm256_set1_epi8(0x10);
    let zero = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    let wp = w_raw.as_ptr();
    let mut sumf = 0.0f32;
    for (b, a) in act.iter().enumerate().take(nb) {
        let blk = wp.add(b * 24);
        let d_w = f16_to_f32(read_u16(std::slice::from_raw_parts(blk, 2)));
        let m_w = f16_to_f32(read_u16(std::slice::from_raw_parts(blk.add(2), 2)));
        let qh = std::ptr::read_unaligned(blk.add(4).cast::<i32>());
        let qs16 = _mm_loadu_si128(blk.add(8).cast::<__m128i>());
        let hi_raw = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(qh), sel), bits);
        let hi = _mm256_andnot_si256(_mm256_cmpeq_epi8(hi_raw, zero), bit16);
        let nibs = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16::<4>(qs16), mask0f),
            _mm_and_si128(qs16, mask0f),
        );
        let u5 = _mm256_or_si256(nibs, hi);
        let va = _mm256_loadu_si256(a.qs.as_ptr().cast::<__m256i>());
        let prod32 = _mm256_madd_epi16(_mm256_maddubs_epi16(u5, va), ones);
        let sumi = hsum256_epi32(prod32);
        sumf += d_w * a.d * (sumi as f32) + m_w * a.d_sum;
    }
    sumf
}

/// Stream a contiguous strip of `Q8_0` (`Q80_FMT_Q8_0`), `Q5_0` (`Q80_FMT_Q5_0`), or
/// `Q5_1` (`Q80_FMT_Q5_1`) rows through `Q8_0ActivationBlock` inputs.
///
/// # Safety
/// Caller checks AVX2+FMA+F16C, complete block geometry, and disjoint output row ranges.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn project_q80_family<const FMT: u8>(
    weights: &[u8],
    input: &[Q8_0ActivationBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
) {
    if std::arch::is_x86_feature_detected!("avxvnni") {
        if tokens == 1 {
            decode_q80_family_vnni::<FMT>(weights, input, cols, out);
        } else {
            prefill_q80_family_vnni::<FMT>(weights, input, cols, tokens, out, pitch);
        }
    } else if tokens == 1 {
        decode_q80_family_avx2::<FMT>(weights, input, cols, out);
    } else {
        prefill_q80_family_avx2::<FMT>(weights, input, cols, tokens, out, pitch);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn unpack_q5_block<const Q5_1: bool>(
    blk: *const u8,
) -> (f32, f32, std::arch::x86_64::__m256i) {
    use std::arch::x86_64::*;
    let mask0f = _mm_set1_epi8(0x0F);
    let sel = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let bit16 = _mm256_set1_epi8(0x10);
    let (d_w, m_w, qh_off, qs_off) = if Q5_1 {
        let dm = _mm_cvtph_ps(_mm_cvtsi32_si128(std::ptr::read_unaligned(
            blk.cast::<i32>(),
        )));
        let d = _mm_cvtss_f32(dm);
        let m = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(dm, dm));
        (d, m, 4usize, 8usize)
    } else {
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(
            std::ptr::read_unaligned(blk.cast::<u16>()),
        ))));
        (d, 0.0f32, 2usize, 6usize)
    };
    let qh = std::ptr::read_unaligned(blk.add(qh_off).cast::<i32>());
    let qs16 = _mm_loadu_si128(blk.add(qs_off).cast::<__m128i>());
    let hi_raw = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(qh), sel), bits);
    let hi = _mm256_andnot_si256(_mm256_cmpeq_epi8(hi_raw, _mm256_setzero_si256()), bit16);
    let nibs = _mm256_set_m128i(
        _mm_and_si128(_mm_srli_epi16::<4>(qs16), mask0f),
        _mm_and_si128(qs16, mask0f),
    );
    (d_w, m_w, _mm256_or_si256(nibs, hi))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn dot_q80_fmt<const FMT: u8, const VNNI: bool>(
    vw: std::arch::x86_64::__m256i,
    va: std::arch::x86_64::__m256i,
    ones: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let pairs = if FMT != Q80_FMT_Q8_0 {
        _mm256_maddubs_epi16(vw, va)
    } else {
        // Exact for all vw in [-128, 127] and va in [-127, 127].
        _mm256_maddubs_epi16(_mm256_sign_epi8(vw, vw), _mm256_sign_epi8(va, vw))
    };
    if VNNI {
        _mm256_dpwssd_avx_epi32(_mm256_setzero_si256(), pairs, ones)
    } else {
        _mm256_madd_epi16(pairs, ones)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn decode_q80_family_vnni<const FMT: u8>(
    weights: &[u8],
    input: &[Q8_0ActivationBlock],
    cols: usize,
    out: *mut f32,
) {
    decode_q80_family::<FMT, true>(weights, input, cols, out);
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn decode_q80_family_avx2<const FMT: u8>(
    weights: &[u8],
    input: &[Q8_0ActivationBlock],
    cols: usize,
    out: *mut f32,
) {
    decode_q80_family::<FMT, false>(weights, input, cols, out);
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn load_q80_family_block<const FMT: u8>(
    bp: *const u8,
) -> (f32, f32, std::arch::x86_64::__m256i) {
    use std::arch::x86_64::*;
    if FMT == Q80_FMT_Q5_0 {
        unpack_q5_block::<false>(bp)
    } else if FMT == Q80_FMT_Q5_1 {
        unpack_q5_block::<true>(bp)
    } else {
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(
            std::ptr::read_unaligned(bp.cast::<u16>()),
        ))));
        (d, 0.0, _mm256_loadu_si256(bp.add(2).cast()))
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn decode_q80_family<const FMT: u8, const VNNI: bool>(
    weights: &[u8],
    input: &[Q8_0ActivationBlock],
    cols: usize,
    out: *mut f32,
) {
    use std::arch::x86_64::*;
    let nb = cols.div_ceil(32);
    let blk_bytes = match FMT {
        Q80_FMT_Q5_0 => 22,
        Q80_FMT_Q5_1 => 24,
        _ => 34,
    };
    let row_bytes = nb * blk_bytes;
    let n_rows = weights.len() / row_bytes;
    let ones = _mm256_set1_epi16(1);
    let mut j = 0usize;
    while j + 4 <= n_rows {
        let r0 = weights.as_ptr().add(j * row_bytes);
        let r1 = r0.add(row_bytes);
        let r2 = r1.add(row_bytes);
        let r3 = r2.add(row_bytes);
        let mut lanes0 = _mm256_setzero_ps();
        let mut lanes1 = _mm256_setzero_ps();
        let mut lanes2 = _mm256_setzero_ps();
        let mut lanes3 = _mm256_setzero_ps();
        let mut corr0 = 0.0f32;
        let mut corr1 = 0.0f32;
        let mut corr2 = 0.0f32;
        let mut corr3 = 0.0f32;
        for b in 0..nb {
            for index in [
                j * nb + b + 4,
                (j + 1) * nb + b + 4,
                (j + 2) * nb + b + 4,
                (j + 3) * nb + b + 4,
            ] {
                if index < n_rows * nb {
                    _mm_prefetch::<_MM_HINT_T0>(weights.as_ptr().add(index * blk_bytes).cast());
                }
            }
            let a = input.get_unchecked(b);
            let va = _mm256_loadu_si256(a.qs.as_ptr().cast());
            let (d0, m0, w0) = load_q80_family_block::<FMT>(r0.add(b * blk_bytes));
            let (d1, m1, w1) = load_q80_family_block::<FMT>(r1.add(b * blk_bytes));
            let (d2, m2, w2) = load_q80_family_block::<FMT>(r2.add(b * blk_bytes));
            let (d3, m3, w3) = load_q80_family_block::<FMT>(r3.add(b * blk_bytes));
            let i0 = dot_q80_fmt::<FMT, VNNI>(w0, va, ones);
            let i1 = dot_q80_fmt::<FMT, VNNI>(w1, va, ones);
            let i2 = dot_q80_fmt::<FMT, VNNI>(w2, va, ones);
            let i3 = dot_q80_fmt::<FMT, VNNI>(w3, va, ones);
            lanes0 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * a.d), _mm256_cvtepi32_ps(i0), lanes0);
            lanes1 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * a.d), _mm256_cvtepi32_ps(i1), lanes1);
            lanes2 = _mm256_fmadd_ps(_mm256_set1_ps(d2 * a.d), _mm256_cvtepi32_ps(i2), lanes2);
            lanes3 = _mm256_fmadd_ps(_mm256_set1_ps(d3 * a.d), _mm256_cvtepi32_ps(i3), lanes3);
            if FMT == Q80_FMT_Q5_0 {
                let bs = (a.bsum << 4) as f32;
                corr0 = (-d0 * a.d).mul_add(bs, corr0);
                corr1 = (-d1 * a.d).mul_add(bs, corr1);
                corr2 = (-d2 * a.d).mul_add(bs, corr2);
                corr3 = (-d3 * a.d).mul_add(bs, corr3);
            } else if FMT == Q80_FMT_Q5_1 {
                corr0 = m0.mul_add(a.d_sum, corr0);
                corr1 = m1.mul_add(a.d_sum, corr1);
                corr2 = m2.mul_add(a.d_sum, corr2);
                corr3 = m3.mul_add(a.d_sum, corr3);
            }
        }
        *out.add(j) = reduce_k(lanes0) + corr0;
        *out.add(j + 1) = reduce_k(lanes1) + corr1;
        *out.add(j + 2) = reduce_k(lanes2) + corr2;
        *out.add(j + 3) = reduce_k(lanes3) + corr3;
        j += 4;
    }
    while j + 2 <= n_rows {
        let r0 = weights.as_ptr().add(j * row_bytes);
        let r1 = r0.add(row_bytes);
        let mut lanes0 = _mm256_setzero_ps();
        let mut lanes1 = _mm256_setzero_ps();
        let mut corr0 = 0.0f32;
        let mut corr1 = 0.0f32;
        for b in 0..nb {
            for index in [j * nb + b + 4, (j + 1) * nb + b + 4] {
                if index < n_rows * nb {
                    _mm_prefetch::<_MM_HINT_T0>(weights.as_ptr().add(index * blk_bytes).cast());
                }
            }
            let a = input.get_unchecked(b);
            let va = _mm256_loadu_si256(a.qs.as_ptr().cast());
            let (d0, m0, w0) = load_q80_family_block::<FMT>(r0.add(b * blk_bytes));
            let (d1, m1, w1) = load_q80_family_block::<FMT>(r1.add(b * blk_bytes));
            let i0 = dot_q80_fmt::<FMT, VNNI>(w0, va, ones);
            let i1 = dot_q80_fmt::<FMT, VNNI>(w1, va, ones);
            lanes0 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * a.d), _mm256_cvtepi32_ps(i0), lanes0);
            lanes1 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * a.d), _mm256_cvtepi32_ps(i1), lanes1);
            if FMT == Q80_FMT_Q5_0 {
                let bs = (a.bsum << 4) as f32;
                corr0 = (-d0 * a.d).mul_add(bs, corr0);
                corr1 = (-d1 * a.d).mul_add(bs, corr1);
            } else if FMT == Q80_FMT_Q5_1 {
                corr0 = m0.mul_add(a.d_sum, corr0);
                corr1 = m1.mul_add(a.d_sum, corr1);
            }
        }
        *out.add(j) = reduce_k(lanes0) + corr0;
        *out.add(j + 1) = reduce_k(lanes1) + corr1;
        j += 2;
    }
    if j < n_rows {
        let r0 = weights.as_ptr().add(j * row_bytes);
        let mut lanes0 = _mm256_setzero_ps();
        let mut corr0 = 0.0f32;
        for b in 0..nb {
            let a = input.get_unchecked(b);
            let va = _mm256_loadu_si256(a.qs.as_ptr().cast());
            let (d0, m0, w0) = load_q80_family_block::<FMT>(r0.add(b * blk_bytes));
            let i0 = dot_q80_fmt::<FMT, VNNI>(w0, va, ones);
            lanes0 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * a.d), _mm256_cvtepi32_ps(i0), lanes0);
            if FMT == Q80_FMT_Q5_0 {
                corr0 = (-d0 * a.d).mul_add((a.bsum << 4) as f32, corr0);
            } else if FMT == Q80_FMT_Q5_1 {
                corr0 = m0.mul_add(a.d_sum, corr0);
            }
        }
        *out.add(j) = reduce_k(lanes0) + corr0;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn prefill_q80_family_vnni<const FMT: u8>(
    weights: &[u8],
    input: &[Q8_0ActivationBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
) {
    with_q80_prefill_scratch::<FMT>(tokens, |lanes_ptr, corr_ptr| {
        prefill_q80_family::<FMT, true>(
            weights, input, cols, tokens, out, pitch, lanes_ptr, corr_ptr,
        );
    });
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn prefill_q80_family_avx2<const FMT: u8>(
    weights: &[u8],
    input: &[Q8_0ActivationBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
) {
    with_q80_prefill_scratch::<FMT>(tokens, |lanes_ptr, corr_ptr| {
        prefill_q80_family::<FMT, false>(
            weights, input, cols, tokens, out, pitch, lanes_ptr, corr_ptr,
        );
    });
}

#[cfg(target_arch = "x86_64")]
unsafe fn with_q80_prefill_scratch<const FMT: u8>(
    tokens: usize,
    f: impl FnOnce(*mut std::arch::x86_64::__m256, *mut f32),
) {
    std::thread_local! {
        static Q80_PREFILL_LANES: std::cell::RefCell<Vec<AlignedVec8>> = const { std::cell::RefCell::new(Vec::new()) };
        static Q80_PREFILL_CORR: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    Q80_PREFILL_LANES.with(|lanes_cell| {
        Q80_PREFILL_CORR.with(|corr_cell| {
            let mut lanes_vec = lanes_cell.borrow_mut();
            if lanes_vec.len() < tokens {
                lanes_vec.resize(tokens, AlignedVec8([0.0; 8]));
            }
            let mut corr_vec = corr_cell.borrow_mut();
            if FMT != Q80_FMT_Q8_0 && corr_vec.len() < tokens {
                corr_vec.resize(tokens, 0.0);
            }
            f(lanes_vec.as_mut_ptr().cast(), corr_vec.as_mut_ptr());
        });
    });
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn prefill_q80_family<const FMT: u8, const VNNI: bool>(
    weights: &[u8],
    input: &[Q8_0ActivationBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
    lanes_ptr: *mut std::arch::x86_64::__m256,
    corr_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    const BK: usize = 8;
    let nb = cols.div_ceil(32);
    let blk_bytes = match FMT {
        Q80_FMT_Q5_0 => 22,
        Q80_FMT_Q5_1 => 24,
        _ => 34,
    };
    let row_bytes = nb * blk_bytes;
    let ones = _mm256_set1_epi16(1);
    let mut dw_buf = [0.0f32; BK];
    let mut mw_buf = [0.0f32; BK];
    let mut w_buf = [_mm256_setzero_si256(); BK];
    let mut abs_buf = [_mm256_setzero_si256(); BK];
    let _ = VNNI;

    macro_rules! tile_q80 {
        ($j:expr, $t:expr, $n:literal, $b_count:expr, $b_base_idx:expr, $first:expr, $lanes_ptr:expr, $corr_ptr:expr) => {{
            let mut lanes = if $first {
                [_mm256_setzero_ps(); $n]
            } else {
                std::array::from_fn(|k| *$lanes_ptr.add($t + k))
            };
            let mut corr = if FMT != Q80_FMT_Q8_0 && !$first {
                std::array::from_fn(|k| *$corr_ptr.add($t + k))
            } else {
                [0.0f32; $n]
            };
            for bi in 0..$b_count {
                let d_w = dw_buf[bi];
                let m_w = mw_buf[bi];
                let vw = w_buf[bi];
                let abs_w = abs_buf[bi];
                // Block-major layout: consecutive tokens at block `b` are contiguous.
                let b_base = input.as_ptr().add(($b_base_idx + bi) * tokens + $t);
                for k in 0..$n {
                    let a = &*b_base.add(k);
                    let va = _mm256_loadu_si256(a.qs.as_ptr().cast());
                    let pairs = if FMT != Q80_FMT_Q8_0 {
                        _mm256_maddubs_epi16(vw, va)
                    } else {
                        _mm256_maddubs_epi16(abs_w, _mm256_sign_epi8(va, vw))
                    };
                    // `madd_epi16` avoids wasting a 5-cycle `dpwssd` on multiplying by 1 with zero acc.
                    let prod = _mm256_madd_epi16(pairs, ones);
                    lanes[k] = _mm256_fmadd_ps(
                        _mm256_set1_ps(d_w * a.d),
                        _mm256_cvtepi32_ps(prod),
                        lanes[k],
                    );
                    if FMT == Q80_FMT_Q5_0 {
                        corr[k] = (-d_w * a.d).mul_add((a.bsum << 4) as f32, corr[k]);
                    } else if FMT == Q80_FMT_Q5_1 {
                        corr[k] = m_w.mul_add(a.d_sum, corr[k]);
                    }
                }
            }
            for k in 0..$n {
                lanes_ptr_write!($lanes_ptr, $t + k, lanes[k]);
                if FMT != Q80_FMT_Q8_0 {
                    *$corr_ptr.add($t + k) = corr[k];
                }
            }
        }};
    }
    macro_rules! lanes_ptr_write {
        ($ptr:expr, $idx:expr, $val:expr) => {
            *$ptr.add($idx) = $val;
        };
    }

    // Fast path: keep full row accumulation in registers when `nb <= BK` (zero scratch touch!).
    if nb <= BK {
        for (j, row) in weights.chunks_exact(row_bytes).enumerate() {
            for bi in 0..nb {
                let (d_w, m_w, vw) = load_q80_family_block::<FMT>(row.as_ptr().add(bi * blk_bytes));
                dw_buf[bi] = d_w;
                if FMT == Q80_FMT_Q5_1 {
                    mw_buf[bi] = m_w;
                }
                w_buf[bi] = vw;
                if FMT == Q80_FMT_Q8_0 {
                    abs_buf[bi] = _mm256_sign_epi8(vw, vw);
                }
            }
            let mut t = 0usize;
            while t + 8 <= tokens {
                let mut lanes = [_mm256_setzero_ps(); 8];
                let mut corr = [0.0f32; 8];
                for bi in 0..nb {
                    let d_w = dw_buf[bi];
                    let m_w = mw_buf[bi];
                    let vw = w_buf[bi];
                    let abs_w = abs_buf[bi];
                    let b_base = input.as_ptr().add(bi * tokens + t);
                    for k in 0..8 {
                        let a = &*b_base.add(k);
                        let va = _mm256_loadu_si256(a.qs.as_ptr().cast());
                        let pairs = if FMT != Q80_FMT_Q8_0 {
                            _mm256_maddubs_epi16(vw, va)
                        } else {
                            _mm256_maddubs_epi16(abs_w, _mm256_sign_epi8(va, vw))
                        };
                        let prod = _mm256_madd_epi16(pairs, ones);
                        lanes[k] = _mm256_fmadd_ps(
                            _mm256_set1_ps(d_w * a.d),
                            _mm256_cvtepi32_ps(prod),
                            lanes[k],
                        );
                        if FMT == Q80_FMT_Q5_0 {
                            corr[k] = (-d_w * a.d).mul_add((a.bsum << 4) as f32, corr[k]);
                        } else if FMT == Q80_FMT_Q5_1 {
                            corr[k] = m_w.mul_add(a.d_sum, corr[k]);
                        }
                    }
                }
                for k in 0..8 {
                    *out.add((t + k) * pitch + j) = if FMT != Q80_FMT_Q8_0 {
                        reduce_k(lanes[k]) + corr[k]
                    } else {
                        reduce_k(lanes[k])
                    };
                }
                t += 8;
            }
            while t + 4 <= tokens {
                let mut lanes = [_mm256_setzero_ps(); 4];
                let mut corr = [0.0f32; 4];
                for bi in 0..nb {
                    let d_w = dw_buf[bi];
                    let m_w = mw_buf[bi];
                    let vw = w_buf[bi];
                    let abs_w = abs_buf[bi];
                    let b_base = input.as_ptr().add(bi * tokens + t);
                    for k in 0..4 {
                        let a = &*b_base.add(k);
                        let va = _mm256_loadu_si256(a.qs.as_ptr().cast());
                        let pairs = if FMT != Q80_FMT_Q8_0 {
                            _mm256_maddubs_epi16(vw, va)
                        } else {
                            _mm256_maddubs_epi16(abs_w, _mm256_sign_epi8(va, vw))
                        };
                        let prod = _mm256_madd_epi16(pairs, ones);
                        lanes[k] = _mm256_fmadd_ps(
                            _mm256_set1_ps(d_w * a.d),
                            _mm256_cvtepi32_ps(prod),
                            lanes[k],
                        );
                        if FMT == Q80_FMT_Q5_0 {
                            corr[k] = (-d_w * a.d).mul_add((a.bsum << 4) as f32, corr[k]);
                        } else if FMT == Q80_FMT_Q5_1 {
                            corr[k] = m_w.mul_add(a.d_sum, corr[k]);
                        }
                    }
                }
                for k in 0..4 {
                    *out.add((t + k) * pitch + j) = if FMT != Q80_FMT_Q8_0 {
                        reduce_k(lanes[k]) + corr[k]
                    } else {
                        reduce_k(lanes[k])
                    };
                }
                t += 4;
            }
            while t < tokens {
                let mut lanes = _mm256_setzero_ps();
                let mut corr = 0.0f32;
                for bi in 0..nb {
                    let d_w = dw_buf[bi];
                    let m_w = mw_buf[bi];
                    let vw = w_buf[bi];
                    let abs_w = abs_buf[bi];
                    let a = input.get_unchecked(bi * tokens + t);
                    let va = _mm256_loadu_si256(a.qs.as_ptr().cast());
                    let pairs = if FMT != Q80_FMT_Q8_0 {
                        _mm256_maddubs_epi16(vw, va)
                    } else {
                        _mm256_maddubs_epi16(abs_w, _mm256_sign_epi8(va, vw))
                    };
                    let prod = _mm256_madd_epi16(pairs, ones);
                    lanes =
                        _mm256_fmadd_ps(_mm256_set1_ps(d_w * a.d), _mm256_cvtepi32_ps(prod), lanes);
                    if FMT == Q80_FMT_Q5_0 {
                        corr = (-d_w * a.d).mul_add((a.bsum << 4) as f32, corr);
                    } else if FMT == Q80_FMT_Q5_1 {
                        corr = m_w.mul_add(a.d_sum, corr);
                    }
                }
                *out.add(t * pitch + j) = if FMT != Q80_FMT_Q8_0 {
                    reduce_k(lanes) + corr
                } else {
                    reduce_k(lanes)
                };
                t += 1;
            }
        }
        return;
    }

    // Wide-row path (`nb > 32`, e.g., FFN down projections): chunk `b` into 32-block
    // L1-resident strips using thread-local partial accumulators (outside closures so
    // `#[target_feature]` stays active on every AVX2/FMA instruction!).
    for (j, row) in weights.chunks_exact(row_bytes).enumerate() {
        let mut b0 = 0usize;
        while b0 < nb {
            let b_count = (nb - b0).min(BK);
            let first = b0 == 0;
            for bi in 0..b_count {
                let (d_w, m_w, vw) =
                    load_q80_family_block::<FMT>(row.as_ptr().add((b0 + bi) * blk_bytes));
                dw_buf[bi] = d_w;
                if FMT == Q80_FMT_Q5_1 {
                    mw_buf[bi] = m_w;
                }
                w_buf[bi] = vw;
                if FMT == Q80_FMT_Q8_0 {
                    abs_buf[bi] = _mm256_sign_epi8(vw, vw);
                }
            }
            let mut t = 0usize;
            while t + 8 <= tokens {
                tile_q80!(j, t, 8, b_count, b0, first, lanes_ptr, corr_ptr);
                t += 8;
            }
            while t + 4 <= tokens {
                tile_q80!(j, t, 4, b_count, b0, first, lanes_ptr, corr_ptr);
                t += 4;
            }
            while t < tokens {
                tile_q80!(j, t, 1, b_count, b0, first, lanes_ptr, corr_ptr);
                t += 1;
            }
            b0 += b_count;
        }
        for t in 0..tokens {
            *out.add(t * pitch + j) = if FMT != Q80_FMT_Q8_0 {
                reduce_k(*lanes_ptr.add(t)) + *corr_ptr.add(t)
            } else {
                reduce_k(*lanes_ptr.add(t))
            };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hmax256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let p128 = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let p64 = _mm_max_ps(p128, _mm_movehl_ps(p128, p128));
    _mm_cvtss_f32(_mm_max_ss(p64, _mm_shuffle_ps::<1>(p64, p64)))
}

/// Quantize complete `32`-element `Q8_0ActivationBlock` chunks with AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn quantize_q8_0_blocks(
    src: &[[f32; 32]],
    dst: &mut [crate::kernels::Q8_0ActivationBlock],
) {
    use std::arch::x86_64::*;
    let sign_mask = _mm256_set1_ps(-0.0);
    let vmax_q = _mm256_set1_ps(127.0);
    let vmin_q = _mm256_set1_ps(-127.0);
    let ones_u8 = _mm256_set1_epi8(1);
    let ones_i16 = _mm256_set1_epi16(1);
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    for (input, block) in src.iter().zip(dst.iter_mut()) {
        let sp = input.as_ptr();
        let v0 = _mm256_loadu_ps(sp);
        let v1 = _mm256_loadu_ps(sp.add(8));
        let v2 = _mm256_loadu_ps(sp.add(16));
        let v3 = _mm256_loadu_ps(sp.add(24));
        let clean = |v: __m256| {
            let av = _mm256_andnot_ps(sign_mask, v);
            _mm256_and_ps(av, _mm256_cmp_ps::<_CMP_ORD_Q>(av, av))
        };
        let peak = _mm256_max_ps(
            _mm256_max_ps(clean(v0), clean(v1)),
            _mm256_max_ps(clean(v2), clean(v3)),
        );
        let amax = hmax256_ps(peak);
        let d = amax / 127.0;
        let id = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let vid = _mm256_set1_ps(id);
        let quant8 = |v: __m256| {
            let s = _mm256_mul_ps(v, vid);
            let finite = _mm256_and_ps(s, _mm256_cmp_ps::<_CMP_ORD_Q>(s, s));
            let clamped = _mm256_min_ps(vmax_q, _mm256_max_ps(vmin_q, finite));
            _mm256_cvttps_epi32(_mm256_round_ps::<8>(clamped))
        };
        let lo = _mm256_packs_epi32(quant8(v0), quant8(v1));
        let hi = _mm256_packs_epi32(quant8(v2), quant8(v3));
        let q = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(lo, hi), perm);
        _mm256_storeu_si256(block.qs.as_mut_ptr().cast(), q);

        let s16 = _mm256_maddubs_epi16(ones_u8, q);
        let s32 = _mm256_madd_epi16(s16, ones_i16);
        let s128 = _mm_add_epi32(
            _mm256_castsi256_si128(s32),
            _mm256_extracti128_si256::<1>(s32),
        );
        let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32::<0b01_00_11_10>(s128));
        let s32_1 = _mm_add_epi32(s64, _mm_shuffle_epi32::<0b00_00_00_01>(s64));
        let bsum = _mm_cvtsi128_si32(s32_1);

        block.d = d;
        block.bsum = bsum;
        block.d_sum = d * (bsum as f32);
    }
}

/// Quantize complete blocks only. The caller handles the final partial block.
/// Mask unordered products before conversion to preserve Rust's NaN-to-zero cast.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn quantize_blocks(src: &[[f32; 256]], dst: &mut [Q8_KActivationBlock]) {
    for (input, block) in src.iter().zip(dst) {
        block.d = quantize_k_block(input, &mut block.qs, |i, a, b| {
            block.bsums[i * 2] = a;
            block.bsums[i * 2 + 1] = b;
        });
    }
}

/// Write directly into the inference layout. Each 16-value subtotal and
/// the adjacent 32-value sum fit in i16 even at the negative limit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn quantize_matrix_block(input: &[f32; 256], block: &mut MatrixBlock) {
    block.d = quantize_k_block(input, &mut block.qs, |i, a, b| {
        block.sums16[i * 2] = a as i16;
        block.sums16[i * 2 + 1] = b as i16;
        block.sums32[i] = (a + b) as i16;
    });
}

#[cfg(target_arch = "x86_64")]
// Keep the conversion closure in an AVX2 codegen context too. Without
// this attribute the compiler may emit calls for individual intrinsics.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn quantize_k_block(
    input: &[f32; 256],
    qs: &mut [i8; 256],
    mut store_pair: impl FnMut(usize, i32, i32),
) -> f32 {
    use std::arch::x86_64::*;
    let sign_mask = _mm256_set1_ps(-0.0);

    let sp = input.as_ptr();
    let mut peaks = [_mm256_setzero_ps(); 4];
    for j in (0..256).step_by(32) {
        for (i, peak) in peaks.iter_mut().enumerate() {
            let v = _mm256_loadu_ps(sp.add(j + 8 * i));
            let av = _mm256_andnot_ps(sign_mask, v);
            *peak = _mm256_max_ps(
                _mm256_and_ps(av, _mm256_cmp_ps::<_CMP_ORD_Q>(av, av)),
                *peak,
            );
        }
    }
    let peak = _mm256_max_ps(
        _mm256_max_ps(peaks[0], peaks[1]),
        _mm256_max_ps(peaks[2], peaks[3]),
    );
    let max = hmax256_ps(peak);
    let factor = if max > 0.0 { 127.0 / max } else { 0.0 };
    let d = if factor > 0.0 { factor.recip() } else { 0.0 };
    for j in (0..256).step_by(32) {
        let convert = |offset: usize| {
            let v = _mm256_mul_ps(_mm256_loadu_ps(sp.add(j + offset)), _mm256_set1_ps(factor));
            let finite = _mm256_and_ps(v, _mm256_cmp_ps::<_CMP_ORD_Q>(v, v));
            let clamped = _mm256_min_ps(
                _mm256_set1_ps(127.0),
                _mm256_max_ps(_mm256_set1_ps(-127.0), finite),
            );
            _mm256_cvttps_epi32(_mm256_round_ps::<8>(clamped))
        };
        let lo = _mm256_packs_epi32(convert(0), convert(8));
        let hi = _mm256_packs_epi32(convert(16), convert(24));
        // Both packing operations act independently in each 128-bit half.
        let q = _mm256_permutevar8x32_epi32(
            _mm256_packs_epi16(lo, hi),
            _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7),
        );
        _mm256_storeu_si256(qs.as_mut_ptr().add(j).cast(), q);
        let sums = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_set1_epi8(1), q),
            _mm256_set1_epi16(1),
        );
        let pairs = _mm256_hadd_epi32(sums, sums);
        let totals = _mm256_hadd_epi32(pairs, pairs);
        store_pair(
            j / 32,
            _mm256_extract_epi32::<0>(totals),
            _mm256_extract_epi32::<4>(totals),
        );
    }
    d
}
