//! Runtime-detected x86/x86-64 AVX2 + FMA SIMD kernels for FP32 and GGUF quantized dot products.
//!
//! All inner kernels are compiled cleanly behind `#[cfg(target_arch = "x86_64")]` and gated at
//! runtime via `std::arch::is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")`
//! so binaries remain portable across older x86-64 CPUs and cross-compile cleanly to ARM64.

#[cfg(target_arch = "x86_64")]
use crate::kernels::{
    f16_to_f32, get_scale_min_k4, read_u16, Q8_0ActivationBlock, Q8_KActivationBlock,
};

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

/// AVX2 + FMA `rmsnorm` kernel matching scalar FP32 tolerances.
///
/// # Safety
/// Caller must guarantee `x.len() == weight.len() == out.len()` and `avx2`+`fma` CPU features.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn rmsnorm_avx2_fma(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let px = x.as_ptr();
    let pw = weight.as_ptr();
    let po = out.as_mut_ptr();

    let mut sum = _mm256_setzero_pd();
    let mut i = 0;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(px.add(i));
        let sq = _mm256_mul_ps(x, x);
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
    let inv_rms = 1.0 / ((ss / n as f64) as f32 + eps).sqrt();
    let vinv = _mm256_set1_ps(inv_rms);
    i = 0;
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
    use std::arch::x86_64::*;
    let nb = cols.div_ceil(256);
    let mask0f = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let wp = w_raw.as_ptr();
    let mut sumf = 0.0f32;

    for (b, a) in act.iter().enumerate().take(nb) {
        let blk = std::slice::from_raw_parts(wp.add(b * 144), 144);
        let d_w = f16_to_f32(read_u16(&blk[0..2]));
        let dmin_w = f16_to_f32(read_u16(&blk[2..4]));
        let scales = &blk[4..16];
        let qs = blk[16..].as_ptr();
        let ap = a.qs.as_ptr();

        let mut sumi_sc = 0i32;
        let mut sumi_m = 0i32;
        for chunk in 0..4 {
            let (sc0, m0) = get_scale_min_k4(2 * chunk, scales);
            let (sc1, m1) = get_scale_min_k4(2 * chunk + 1, scales);

            let qraw = _mm256_loadu_si256(qs.add(chunk * 32).cast::<__m256i>());
            let lo = _mm256_and_si256(qraw, mask0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qraw), mask0f);

            let va0 = _mm256_loadu_si256(ap.add(chunk * 64).cast::<__m256i>());
            let va1 = _mm256_loadu_si256(ap.add(chunk * 64 + 32).cast::<__m256i>());

            let dot0 = hsum256_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(lo, va0), ones));
            let dot1 = hsum256_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(hi, va1), ones));

            sumi_sc += (sc0 as i32) * dot0 + (sc1 as i32) * dot1;
            let bsum0 = a.bsums[4 * chunk] + a.bsums[4 * chunk + 1];
            let bsum1 = a.bsums[4 * chunk + 2] + a.bsums[4 * chunk + 3];
            sumi_m += (m0 as i32) * bsum0 + (m1 as i32) * bsum1;
        }
        sumf += d_w * a.d * (sumi_sc as f32) - dmin_w * a.d * (sumi_m as f32);
    }
    sumf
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
    qs: [i8; 256],
    sums16: [i16; 16],
    sums32: [i16; 8],
    d: f32,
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
            correction[i] = (-dmin_w * d).mul_add(offset as f32, correction[i]);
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
                let scale = scales.add(half * 8 + j * 2).cast::<i8>();
                let factors = _mm256_set_m128i(
                    _mm_set1_epi16(i16::from(*scale.add(1))),
                    _mm_set1_epi16(i16::from(*scale)),
                );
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
        let scales = _mm256_cvtepi8_epi16(_mm_loadu_si128(scales.cast()));
        for i in 0..N {
            let a = &acts[i][b];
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
    fn vnni_matches_avx2_for_q5_q6_and_remainders() {
        if !has_avx2_fma()
            || !std::arch::is_x86_feature_detected!("f16c")
            || !std::arch::is_x86_feature_detected!("avxvnni")
        {
            return;
        }
        const COLS: usize = 768;
        let input: Vec<f32> = (0..13 * COLS)
            .map(|j| ((j * 17 + j / 43) % 127) as f32 * 0.017 - 1.1)
            .collect();
        let mut raw = vec![Q8_KActivationBlock::default(); input.len() / 256];
        quantize_row_q8_k_into(&input, &mut raw);
        let matrix: Vec<_> = raw.iter().map(MatrixBlock::from).collect();
        for q5 in [true, false] {
            let encode = if q5 {
                quantize_row_to_gguf_q5_k
            } else {
                quantize_row_to_gguf_q6_k
            };
            let weights: Vec<_> = input[..COLS * 3]
                .as_chunks::<COLS>()
                .0
                .iter()
                .flat_map(|row| encode(row))
                .collect();
            for tokens in [1, 3, 4, 5, 13] {
                let mut fallback = vec![0.0; tokens * 3];
                let mut vnni = vec![f32::NAN; tokens * 3];
                // Both variants consume three complete rows of the selected format.
                unsafe {
                    if q5 {
                        project_tiles::<true, false>(
                            &weights,
                            &matrix,
                            COLS,
                            tokens,
                            fallback.as_mut_ptr(),
                            3,
                        );
                        project_k_vnni::<true>(
                            &weights,
                            &matrix,
                            COLS,
                            tokens,
                            vnni.as_mut_ptr(),
                            3,
                        );
                    } else {
                        project_tiles::<false, false>(
                            &weights,
                            &matrix,
                            COLS,
                            tokens,
                            fallback.as_mut_ptr(),
                            3,
                        );
                        project_k_vnni::<false>(
                            &weights,
                            &matrix,
                            COLS,
                            tokens,
                            vnni.as_mut_ptr(),
                            3,
                        );
                    }
                }
                assert_eq!(vnni, fallback);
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
}

/// Stream a small strip of raw weight rows through the activation tile.
/// Caller checks the ISA, full blocks and disjoint output row ranges.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn project_k<const Q5: bool>(
    weights: &[u8],
    input: &[MatrixBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
) {
    if std::arch::is_x86_feature_detected!("avxvnni") {
        project_k_vnni::<Q5>(weights, input, cols, tokens, out, pitch)
    } else {
        project_tiles::<Q5, false>(weights, input, cols, tokens, out, pitch)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
unsafe fn project_k_vnni<const Q5: bool>(
    weights: &[u8],
    input: &[MatrixBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
) {
    project_tiles::<Q5, true>(weights, input, cols, tokens, out, pitch)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn project_tiles<const Q5: bool, const VNNI: bool>(
    weights: &[u8],
    input: &[MatrixBlock],
    cols: usize,
    tokens: usize,
    out: *mut f32,
    pitch: usize,
) {
    let stride = cols.div_ceil(256);
    let bytes = stride * if Q5 { 176 } else { 210 };
    let mut m = 0;
    macro_rules! tile {
        ($n:literal) => {{
            let acts: [&[MatrixBlock]; $n] =
                std::array::from_fn(|i| &input[(m + i) * stride..(m + i + 1) * stride]);
            for (j, row) in weights.chunks_exact(bytes).enumerate() {
                let y = if Q5 {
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

/// Quantize complete blocks only. The caller handles the final partial block.
/// Mask unordered products before conversion to preserve Rust's NaN-to-zero cast.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn quantize_blocks(src: &[[f32; 256]], dst: &mut [Q8_KActivationBlock]) {
    use std::arch::x86_64::*;
    for (input, block) in src.iter().zip(dst) {
        let sp = input.as_ptr();
        let mut peaks = [_mm256_setzero_ps(); 4];
        for j in (0..256).step_by(32) {
            for (i, peak) in peaks.iter_mut().enumerate() {
                let v = _mm256_loadu_ps(sp.add(j + 8 * i));
                *peak = _mm256_max_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0), v), *peak);
            }
        }
        let peak = _mm256_max_ps(
            _mm256_max_ps(peaks[0], peaks[1]),
            _mm256_max_ps(peaks[2], peaks[3]),
        );
        let max = std::mem::transmute::<__m256, [f32; 8]>(peak)
            .into_iter()
            .fold(0.0, f32::max);
        let factor = if max > 0.0 { 127.0 / max } else { 0.0 };
        block.d = if factor > 0.0 { factor.recip() } else { 0.0 };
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
            _mm256_storeu_si256(block.qs.as_mut_ptr().add(j).cast(), q);
            let sums = _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_set1_epi8(1), q),
                _mm256_set1_epi16(1),
            );
            let pairs = _mm256_hadd_epi32(sums, sums);
            let totals = _mm256_hadd_epi32(pairs, pairs);
            block.bsums[j / 16] = _mm256_extract_epi32::<0>(totals);
            block.bsums[j / 16 + 1] = _mm256_extract_epi32::<4>(totals);
        }
    }
}
