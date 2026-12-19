//! Cache-aligned 4-row interleaved weight repacking (`Tile4`) and SIMD GEMV/GEMM kernels.
//!
//! Repacks eligible GGUF linear weights in memory at load time into sequential `[tile_r/4][block]`
//! tiles with pre-decoded `f32` block scales (`d`, `-dmin`) and byte-unpacked K-quant subblock scales
//! (`sc`, `mins`) so both `M=1` decode and `M>1` prefill stream four rows contiguously with minimal
//! scale overhead and ~1–9% compact footprint.

use crate::kernels::{f16_to_f32, get_scale_min_k4, Q8_0ActivationBlock, Q8_KActivationBlock};
#[cfg(target_arch = "x86_64")]
#[cfg(test)]
use crate::kernels_x86::MatrixBlock;
use crate::pool::ClusterPool;
use crate::quant::QuantType;

pub const TILE4_Q8_0_BLOCK: usize = 144;
pub const TILE4_Q5_0_BLOCK: usize = 96;
pub const TILE4_Q4_K_BLOCK: usize = 608;
pub const TILE4_Q5_K_BLOCK: usize = 736;
pub const TILE4_Q6_K_BLOCK: usize = 848;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tile4Quant {
    Q8_0,
    Q5_0,
    Q4K,
    Q5K,
    Q6K,
}

impl Tile4Quant {
    #[inline]
    pub fn from_quant_type(q: QuantType) -> Option<Self> {
        match q {
            QuantType::Q8_0 => Some(Self::Q8_0),
            QuantType::Q5_0 => Some(Self::Q5_0),
            QuantType::Q4_K => Some(Self::Q4K),
            QuantType::Q5_K => Some(Self::Q5K),
            QuantType::Q6_K => Some(Self::Q6K),
            _ => None,
        }
    }

    #[inline]
    pub const fn block_elems(self) -> usize {
        match self {
            Self::Q8_0 | Self::Q5_0 => 32,
            Self::Q4K | Self::Q5K | Self::Q6K => 256,
        }
    }

    #[inline]
    pub const fn raw_block_bytes(self) -> usize {
        match self {
            Self::Q8_0 => 34,
            Self::Q5_0 => 22,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
        }
    }

    #[inline]
    pub const fn tile_block_bytes(self) -> usize {
        match self {
            Self::Q8_0 => TILE4_Q8_0_BLOCK,
            Self::Q5_0 => TILE4_Q5_0_BLOCK,
            Self::Q4K => TILE4_Q4_K_BLOCK,
            Self::Q5K => TILE4_Q5_K_BLOCK,
            Self::Q6K => TILE4_Q6_K_BLOCK,
        }
    }
}

/// Four-row contiguous interleaved weight matrix owned in 16-byte aligned memory.
pub struct Tile4Weight {
    pub quant: QuantType,
    pub tile_quant: Tile4Quant,
    pub rows: usize,
    pub cols: usize,
    pub nb: usize,
    pub bias128: bool,
    pub tile_bytes: usize,
    data: Vec<u128>,
}

impl Tile4Weight {
    /// Estimate packed byte size (`None` if `quant` unsupported or shape misaligned).
    pub fn packed_byte_len(quant: QuantType, rows: usize, cols: usize) -> Option<usize> {
        let tq = Tile4Quant::from_quant_type(quant)?;
        let be = tq.block_elems();
        if rows == 0 || cols == 0 || !cols.is_multiple_of(be) {
            return None;
        }
        let nb = cols / be;
        let tiles = rows.div_ceil(4);
        tiles.checked_mul(nb)?.checked_mul(tq.tile_block_bytes())
    }

    /// Raw packed payload byte slice (`16`-byte aligned base and block stride).
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.data.as_ptr().cast(), self.data.len() * 16) }
    }

    /// Repack a raw GGUF 2D matrix `[rows, cols]` into `Tile4` layout using optional worker pool.
    pub fn from_raw(
        quant: QuantType,
        raw: &[u8],
        rows: usize,
        cols: usize,
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
    ) -> Option<Self> {
        let tq = Tile4Quant::from_quant_type(quant)?;
        let total_bytes = Self::packed_byte_len(quant, rows, cols)?;
        let be = tq.block_elems();
        let nb = cols / be;
        let raw_blk = tq.raw_block_bytes();
        let raw_row_bytes = nb * raw_blk;
        if raw.len() < rows.checked_mul(raw_row_bytes)? {
            return None;
        }

        #[cfg(target_arch = "x86_64")]
        let bias128 = tq == Tile4Quant::Q8_0
            && crate::kernels_x86::has_avx2_fma()
            && std::arch::is_x86_feature_detected!("avxvnni");
        #[cfg(not(target_arch = "x86_64"))]
        let bias128 = false;

        let tile_blk = tq.tile_block_bytes();
        let tile_bytes = nb * tile_blk;
        let n_tiles = rows.div_ceil(4);
        let mut data = vec![0u128; total_bytes / 16];
        let raw_addr = raw.as_ptr() as usize;
        let dst_addr = data.as_mut_ptr() as usize;

        let repack_tiles = |tile_range: std::ops::Range<usize>| {
            let rp = raw_addr as *const u8;
            let dp = dst_addr as *mut u8;
            for t in tile_range {
                let r_base = t * 4;
                let dst_tile =
                    unsafe { std::slice::from_raw_parts_mut(dp.add(t * tile_bytes), tile_bytes) };
                repack_single_tile(tq, bias128, rp, raw_row_bytes, rows, r_base, nb, dst_tile);
            }
        };

        if n_tiles >= 64 {
            if let Some(p) = pool.filter(|p| p.worker_count() > 1) {
                let uniform = [100u32; 64];
                let w = core_weights.unwrap_or(&uniform[..p.worker_count().clamp(1, 64)]);
                p.execute_weighted(n_tiles, w, |_, range| repack_tiles(range));
            } else {
                repack_tiles(0..n_tiles);
            }
        } else {
            repack_tiles(0..n_tiles);
        }

        Some(Self {
            quant,
            tile_quant: tq,
            rows,
            cols,
            nb,
            bias128,
            tile_bytes,
            data,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn repack_single_tile(
    tq: Tile4Quant,
    bias128: bool,
    raw_ptr: *const u8,
    raw_row_bytes: usize,
    rows: usize,
    r_base: usize,
    nb: usize,
    dst_tile: &mut [u8],
) {
    let blk_bytes = tq.tile_block_bytes();
    let raw_blk = tq.raw_block_bytes();
    for b in 0..nb {
        let blk_dst = &mut dst_tile[b * blk_bytes..(b + 1) * blk_bytes];
        for lane in 0..4 {
            let r = r_base + lane;
            if r >= rows {
                continue;
            }
            let src = unsafe {
                std::slice::from_raw_parts(raw_ptr.add(r * raw_row_bytes + b * raw_blk), raw_blk)
            };
            match tq {
                Tile4Quant::Q8_0 => {
                    let d = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
                    blk_dst[lane * 4..lane * 4 + 4].copy_from_slice(&d.to_le_bytes());
                    let dst_q = &mut blk_dst[16 + lane * 32..16 + (lane + 1) * 32];
                    if bias128 {
                        for (d_b, &s_b) in dst_q.iter_mut().zip(src[2..34].iter()) {
                            *d_b = s_b ^ 0x80;
                        }
                    } else {
                        dst_q.copy_from_slice(&src[2..34]);
                    }
                }
                Tile4Quant::Q5_0 => {
                    let d = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
                    blk_dst[lane * 4..lane * 4 + 4].copy_from_slice(&d.to_le_bytes());
                    blk_dst[16 + lane * 4..16 + (lane + 1) * 4].copy_from_slice(&src[2..6]);
                    blk_dst[32 + lane * 16..32 + (lane + 1) * 16].copy_from_slice(&src[6..22]);
                }
                Tile4Quant::Q4K => {
                    let d = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
                    let neg_dmin = -f16_to_f32(u16::from_le_bytes([src[2], src[3]]));
                    blk_dst[lane * 4..lane * 4 + 4].copy_from_slice(&d.to_le_bytes());
                    blk_dst[16 + lane * 4..16 + (lane + 1) * 4]
                        .copy_from_slice(&neg_dmin.to_le_bytes());
                    for j in 0..8 {
                        let (sc, mn) = get_scale_min_k4(j, &src[4..16]);
                        blk_dst[32 + lane * 8 + j] = sc;
                        blk_dst[64 + lane * 8 + j] = mn;
                    }
                    blk_dst[96 + lane * 128..96 + (lane + 1) * 128].copy_from_slice(&src[16..144]);
                }
                Tile4Quant::Q5K => {
                    let d = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
                    let neg_dmin = -f16_to_f32(u16::from_le_bytes([src[2], src[3]]));
                    blk_dst[lane * 4..lane * 4 + 4].copy_from_slice(&d.to_le_bytes());
                    blk_dst[16 + lane * 4..16 + (lane + 1) * 4]
                        .copy_from_slice(&neg_dmin.to_le_bytes());
                    for j in 0..8 {
                        let (sc, mn) = get_scale_min_k4(j, &src[4..16]);
                        blk_dst[32 + lane * 8 + j] = sc;
                        blk_dst[64 + lane * 8 + j] = mn;
                    }
                    blk_dst[96 + lane * 32..96 + (lane + 1) * 32].copy_from_slice(&src[16..48]);
                    blk_dst[224 + lane * 128..224 + (lane + 1) * 128]
                        .copy_from_slice(&src[48..176]);
                }
                Tile4Quant::Q6K => {
                    let d = f16_to_f32(u16::from_le_bytes([src[208], src[209]]));
                    blk_dst[lane * 4..lane * 4 + 4].copy_from_slice(&d.to_le_bytes());
                    blk_dst[16 + lane * 16..16 + (lane + 1) * 16].copy_from_slice(&src[192..208]);
                    blk_dst[80 + lane * 128..80 + (lane + 1) * 128].copy_from_slice(&src[0..128]);
                    blk_dst[592 + lane * 64..592 + (lane + 1) * 64].copy_from_slice(&src[128..192]);
                }
            }
        }
    }
}

#[inline]
fn read_f32(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn read_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Scalar reference for one 4-row `Tile4` block slice (`M=1` Q8_0 / Q5_0).
pub fn tile4_dot_q80_family_scalar(
    tq: Tile4Quant,
    bias128: bool,
    tile: &[u8],
    act: &[Q8_0ActivationBlock],
    nb: usize,
) -> [f32; 4] {
    let blk_bytes = tq.tile_block_bytes();
    let mut acc = [0.0f32; 4];
    for (b, ablk) in act.iter().enumerate().take(nb) {
        let bp = &tile[b * blk_bytes..(b + 1) * blk_bytes];
        match tq {
            Tile4Quant::Q8_0 => {
                for (lane, out_acc) in acc.iter_mut().enumerate() {
                    let d_w = read_f32(&bp[lane * 4..lane * 4 + 4]);
                    let qs = &bp[16 + lane * 32..16 + (lane + 1) * 32];
                    let mut sumi = 0i32;
                    for j in 0..32 {
                        let w = if bias128 {
                            (qs[j] ^ 0x80) as i8
                        } else {
                            qs[j] as i8
                        };
                        sumi += (w as i32) * (ablk.qs[j] as i32);
                    }
                    *out_acc += d_w * ablk.d * (sumi as f32);
                }
            }
            Tile4Quant::Q5_0 => {
                for (lane, out_acc) in acc.iter_mut().enumerate() {
                    let d_w = read_f32(&bp[lane * 4..lane * 4 + 4]);
                    let qh = read_u32(&bp[16 + lane * 4..16 + (lane + 1) * 4]);
                    let qs = &bp[32 + lane * 16..32 + (lane + 1) * 16];
                    let mut sumi = 0i32;
                    for j in 0..16 {
                        let xh0 = (((qh >> j) << 4) & 0x10) as i32;
                        let xh1 = ((qh >> (j + 12)) & 0x10) as i32;
                        let w0 = ((qs[j] & 0x0F) as i32 | xh0) - 16;
                        let w1 = ((qs[j] >> 4) as i32 | xh1) - 16;
                        sumi += w0 * (ablk.qs[j] as i32) + w1 * (ablk.qs[j + 16] as i32);
                    }
                    *out_acc += d_w * ablk.d * (sumi as f32);
                }
            }
            _ => {}
        }
    }
    acc
}

/// Scalar reference for one 4-row `Tile4` K-quant tile (`M=1`).
pub fn tile4_dot_k_scalar(
    tq: Tile4Quant,
    tile: &[u8],
    act: &[Q8_KActivationBlock],
    nb: usize,
) -> [f32; 4] {
    let blk_bytes = tq.tile_block_bytes();
    let mut acc = [0.0f32; 4];
    for (b, ablk) in act.iter().enumerate().take(nb) {
        let bp = &tile[b * blk_bytes..(b + 1) * blk_bytes];
        match tq {
            Tile4Quant::Q4K => {
                for (lane, out_acc) in acc.iter_mut().enumerate() {
                    let d = read_f32(&bp[lane * 4..lane * 4 + 4]);
                    let neg_dmin = read_f32(&bp[16 + lane * 4..16 + (lane + 1) * 4]);
                    let sc = &bp[32 + lane * 8..32 + (lane + 1) * 8];
                    let mn = &bp[64 + lane * 8..64 + (lane + 1) * 8];
                    let qs = &bp[96 + lane * 128..96 + (lane + 1) * 128];
                    let mut sumi = 0i32;
                    let mut msum = 0i32;
                    for c in 0..4 {
                        let q = &qs[c * 32..(c + 1) * 32];
                        let a0 = &ablk.qs[c * 64..c * 64 + 32];
                        let a1 = &ablk.qs[c * 64 + 32..(c + 1) * 64];
                        let mut s0 = 0i32;
                        let mut s1 = 0i32;
                        for l in 0..32 {
                            s0 += ((q[l] & 0x0F) as i32) * (a0[l] as i32);
                            s1 += ((q[l] >> 4) as i32) * (a1[l] as i32);
                        }
                        sumi += (sc[2 * c] as i32) * s0 + (sc[2 * c + 1] as i32) * s1;
                        let bsum0 = ablk.bsums[4 * c] + ablk.bsums[4 * c + 1];
                        let bsum1 = ablk.bsums[4 * c + 2] + ablk.bsums[4 * c + 3];
                        msum += (mn[2 * c] as i32) * bsum0 + (mn[2 * c + 1] as i32) * bsum1;
                    }
                    *out_acc += (d * ablk.d) * (sumi as f32) + (neg_dmin * ablk.d) * (msum as f32);
                }
            }
            Tile4Quant::Q5K => {
                for (lane, out_acc) in acc.iter_mut().enumerate() {
                    let d = read_f32(&bp[lane * 4..lane * 4 + 4]);
                    let neg_dmin = read_f32(&bp[16 + lane * 4..16 + (lane + 1) * 4]);
                    let sc = &bp[32 + lane * 8..32 + (lane + 1) * 8];
                    let mn = &bp[64 + lane * 8..64 + (lane + 1) * 8];
                    let qh = &bp[96 + lane * 32..96 + (lane + 1) * 32];
                    let qs = &bp[224 + lane * 128..224 + (lane + 1) * 128];
                    let mut sumi = 0i32;
                    let mut msum = 0i32;
                    for c in 0..4 {
                        let q = &qs[c * 32..(c + 1) * 32];
                        let a0 = &ablk.qs[c * 64..c * 64 + 32];
                        let a1 = &ablk.qs[c * 64 + 32..(c + 1) * 64];
                        let m0 = 1u8 << (2 * c);
                        let m1 = 1u8 << (2 * c + 1);
                        let mut s0 = 0i32;
                        let mut s1 = 0i32;
                        for l in 0..32 {
                            let u0 = (q[l] & 0x0F) | if (qh[l] & m0) != 0 { 16 } else { 0 };
                            let u1 = (q[l] >> 4) | if (qh[l] & m1) != 0 { 16 } else { 0 };
                            s0 += (u0 as i32) * (a0[l] as i32);
                            s1 += (u1 as i32) * (a1[l] as i32);
                        }
                        sumi += (sc[2 * c] as i32) * s0 + (sc[2 * c + 1] as i32) * s1;
                        let bsum0 = ablk.bsums[4 * c] + ablk.bsums[4 * c + 1];
                        let bsum1 = ablk.bsums[4 * c + 2] + ablk.bsums[4 * c + 3];
                        msum += (mn[2 * c] as i32) * bsum0 + (mn[2 * c + 1] as i32) * bsum1;
                    }
                    *out_acc += (d * ablk.d) * (sumi as f32) + (neg_dmin * ablk.d) * (msum as f32);
                }
            }
            Tile4Quant::Q6K => {
                for (lane, out_acc) in acc.iter_mut().enumerate() {
                    let d = read_f32(&bp[lane * 4..lane * 4 + 4]);
                    let scales = &bp[16 + lane * 16..16 + (lane + 1) * 16];
                    let ql = &bp[80 + lane * 128..80 + (lane + 1) * 128];
                    let qh = &bp[592 + lane * 64..592 + (lane + 1) * 64];
                    let mut sumi = 0i32;
                    for half in 0..2 {
                        let ql_h = &ql[half * 64..(half + 1) * 64];
                        let qh_h = &qh[half * 32..(half + 1) * 32];
                        let a_h = &ablk.qs[half * 128..(half + 1) * 128];
                        let sc_h = &scales[half * 8..half * 8 + 8];
                        for l in 0..32 {
                            let is = l / 16;
                            let q1 = ((ql_h[l] & 0x0F) | ((qh_h[l] & 0x03) << 4)) as i8 - 32;
                            let q2 =
                                ((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 0x03) << 4)) as i8 - 32;
                            let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i8 - 32;
                            let q4 =
                                ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i8 - 32;
                            sumi += (sc_h[is] as i8 as i32) * (q1 as i32) * (a_h[l] as i32);
                            sumi +=
                                (sc_h[is + 2] as i8 as i32) * (q2 as i32) * (a_h[l + 32] as i32);
                            sumi +=
                                (sc_h[is + 4] as i8 as i32) * (q3 as i32) * (a_h[l + 64] as i32);
                            sumi +=
                                (sc_h[is + 6] as i8 as i32) * (q4 as i32) * (a_h[l + 96] as i32);
                        }
                    }
                    *out_acc += (d * ablk.d) * (sumi as f32);
                }
            }
            _ => {}
        }
    }
    acc
}

// =========================================================================
// x86_64 AVX2 / FMA / F16C (+ AVX-VNNI) Tile4 Kernels
// =========================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn q5_0_unpack_u5(
    qh: u32,
    qs_ptr: *const u8,
    shuf_qh: std::arch::x86_64::__m256i,
    bit_mask: std::arch::x86_64::__m256i,
    mask0f: std::arch::x86_64::__m256i,
    mask10: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let q128 = _mm_loadu_si128(qs_ptr.cast());
    let q_lo = _mm_and_si128(q128, _mm256_castsi256_si128(mask0f));
    let q_hi = _mm_and_si128(_mm_srli_epi16::<4>(q128), _mm256_castsi256_si128(mask0f));
    let nib = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(q_lo), q_hi);
    let qh_rep = _mm256_shuffle_epi8(_mm256_set1_epi32(qh as i32), shuf_qh);
    let hit = _mm256_cmpeq_epi8(_mm256_and_si256(qh_rep, bit_mask), bit_mask);
    _mm256_or_si256(nib, _mm256_and_si256(hit, mask10))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tile4_gemv_q80_avx2_inner<const Q5_0: bool, const VNNI: bool>(
    tile: &[u8],
    act: &[Q8_0ActivationBlock],
    nb: usize,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let blk_bytes = if Q5_0 {
        TILE4_Q5_0_BLOCK
    } else {
        TILE4_Q8_0_BLOCK
    };
    let tp = tile.as_ptr();
    let end_ptr = tp.add(nb * blk_bytes);
    let mut lanes = [_mm256_setzero_ps(); 4];
    let ones = _mm256_set1_epi16(1);
    let mask0f = _mm256_set1_epi8(0x0F);
    let mask10 = _mm256_set1_epi8(0x10);
    let shuf_qh = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bit_mask = _mm256_setr_epi64x(
        0x8040_2010_0804_0201u64 as i64,
        0x8040_2010_0804_0201u64 as i64,
        0x8040_2010_0804_0201u64 as i64,
        0x8040_2010_0804_0201u64 as i64,
    );

    for (b, ablk) in act.iter().enumerate().take(nb) {
        let bp = tp.add(b * blk_bytes);
        if bp.add(2 * blk_bytes) < end_ptr {
            _mm_prefetch(bp.add(2 * blk_bytes).cast(), _MM_HINT_T0);
        }
        let va = _mm256_loadu_si256(ablk.qs.as_ptr().cast());
        let da = ablk.d;
        let d_ws = _mm_loadu_ps(bp.cast());
        let mut dw = [0.0f32; 4];
        _mm_storeu_ps(dw.as_mut_ptr(), d_ws);

        if Q5_0 {
            let corr = _mm256_zextsi128_si256(_mm_cvtsi32_si128(ablk.bsum << 4));
            let mut qhs = [0u32; 4];
            _mm_storeu_si128(qhs.as_mut_ptr().cast(), _mm_loadu_si128(bp.add(16).cast()));
            for r in 0..4 {
                let u5 = q5_0_unpack_u5(
                    qhs[r],
                    bp.add(32 + r * 16),
                    shuf_qh,
                    bit_mask,
                    mask0f,
                    mask10,
                );
                let dot8 = if VNNI {
                    {
                        _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u5, va)
                    }
                } else {
                    _mm256_madd_epi16(_mm256_maddubs_epi16(u5, va), ones)
                };
                let exact = _mm256_sub_epi32(dot8, corr);
                lanes[r] = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw[r] * da),
                    _mm256_cvtepi32_ps(exact),
                    lanes[r],
                );
            }
        } else if VNNI {
            {
                let corr = _mm256_zextsi128_si256(_mm_cvtsi32_si128(ablk.bsum << 7));
                for r in 0..4 {
                    let uw = _mm256_loadu_si256(bp.add(16 + r * 32).cast());
                    let dot8 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), uw, va);
                    let exact = _mm256_sub_epi32(dot8, corr);
                    lanes[r] = _mm256_fmadd_ps(
                        _mm256_set1_ps(dw[r] * da),
                        _mm256_cvtepi32_ps(exact),
                        lanes[r],
                    );
                }
            }
        } else {
            for r in 0..4 {
                let vw = _mm256_loadu_si256(bp.add(16 + r * 32).cast());
                let aw = _mm256_sign_epi8(vw, vw);
                let sa = _mm256_sign_epi8(va, vw);
                let dot8 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sa), ones);
                lanes[r] = _mm256_fmadd_ps(
                    _mm256_set1_ps(dw[r] * da),
                    _mm256_cvtepi32_ps(dot8),
                    lanes[r],
                );
            }
        }
    }
    [
        hsum256_ps(lanes[0]),
        hsum256_ps(lanes[1]),
        hsum256_ps(lanes[2]),
        hsum256_ps(lanes[3]),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn tile4_gemv_q80_vnni<const Q5_0: bool>(
    tile: &[u8],
    act: &[Q8_0ActivationBlock],
    nb: usize,
) -> [f32; 4] {
    tile4_gemv_q80_avx2_inner::<Q5_0, true>(tile, act, nb)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tile4_gemv_q80_avx2<const Q5_0: bool>(
    tile: &[u8],
    act: &[Q8_0ActivationBlock],
    nb: usize,
) -> [f32; 4] {
    tile4_gemv_q80_avx2_inner::<Q5_0, false>(tile, act, nb)
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
#[cfg(test)]
unsafe fn tile4_gemm_q80_avx2_inner<const Q5_0: bool, const VNNI: bool>(
    tile: &[u8],
    act_bm: &[Q8_0ActivationBlock],
    nb: usize,
    tokens: usize,
    out_tile_ptr: *mut f32,
    pitch: usize,
    valid_rows: usize,
) {
    use std::arch::x86_64::*;
    let blk_bytes = if Q5_0 {
        TILE4_Q5_0_BLOCK
    } else {
        TILE4_Q8_0_BLOCK
    };
    let tp = tile.as_ptr();
    let ap_base = act_bm.as_ptr();
    let ones = _mm256_set1_epi16(1);
    let mask0f = _mm256_set1_epi8(0x0F);
    let mask10 = _mm256_set1_epi8(0x10);
    let shuf_qh = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bit_mask = _mm256_setr_epi64x(
        0x8040_2010_0804_0201u64 as i64,
        0x8040_2010_0804_0201u64 as i64,
        0x8040_2010_0804_0201u64 as i64,
        0x8040_2010_0804_0201u64 as i64,
    );

    macro_rules! run_t_group {
        ($t:expr, $n:literal) => {{
            let mut lanes = [[_mm256_setzero_ps(); $n]; 4];
            for b in 0..nb {
                let bp = tp.add(b * blk_bytes);
                let mut dw = [0.0f32; 4];
                _mm_storeu_ps(dw.as_mut_ptr(), _mm_loadu_ps(bp.cast()));
                let b_ptr = ap_base.add(b * tokens + $t);
                let mut vas = [_mm256_setzero_si256(); $n];
                let mut das = [0.0f32; $n];
                let mut bsums = [0i32; $n];
                for k in 0..$n {
                    let a = &*b_ptr.add(k);
                    vas[k] = _mm256_loadu_si256(a.qs.as_ptr().cast());
                    das[k] = a.d;
                    bsums[k] = a.bsum;
                }
                if Q5_0 {
                    let mut qhs = [0u32; 4];
                    _mm_storeu_si128(qhs.as_mut_ptr().cast(), _mm_loadu_si128(bp.add(16).cast()));
                    for r in 0..4 {
                        let u5 = q5_0_unpack_u5(
                            qhs[r],
                            bp.add(32 + r * 16),
                            shuf_qh,
                            bit_mask,
                            mask0f,
                            mask10,
                        );
                        for k in 0..$n {
                            let corr = _mm256_zextsi128_si256(_mm_cvtsi32_si128(bsums[k] << 4));
                            let dot8 = if VNNI {
                                {
                                    _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u5, vas[k])
                                }
                            } else {
                                _mm256_madd_epi16(_mm256_maddubs_epi16(u5, vas[k]), ones)
                            };
                            let exact = _mm256_sub_epi32(dot8, corr);
                            lanes[r][k] = _mm256_fmadd_ps(
                                _mm256_set1_ps(dw[r] * das[k]),
                                _mm256_cvtepi32_ps(exact),
                                lanes[r][k],
                            );
                        }
                    }
                } else if VNNI {
                    {
                        for r in 0..4 {
                            let uw = _mm256_loadu_si256(bp.add(16 + r * 32).cast());
                            for k in 0..$n {
                                let corr = _mm256_zextsi128_si256(_mm_cvtsi32_si128(bsums[k] << 7));
                                let dot8 =
                                    _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), uw, vas[k]);
                                let exact = _mm256_sub_epi32(dot8, corr);
                                lanes[r][k] = _mm256_fmadd_ps(
                                    _mm256_set1_ps(dw[r] * das[k]),
                                    _mm256_cvtepi32_ps(exact),
                                    lanes[r][k],
                                );
                            }
                        }
                    }
                } else {
                    for r in 0..4 {
                        let vw = _mm256_loadu_si256(bp.add(16 + r * 32).cast());
                        let aw = _mm256_sign_epi8(vw, vw);
                        for k in 0..$n {
                            let sa = _mm256_sign_epi8(vas[k], vw);
                            let dot8 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sa), ones);
                            lanes[r][k] = _mm256_fmadd_ps(
                                _mm256_set1_ps(dw[r] * das[k]),
                                _mm256_cvtepi32_ps(dot8),
                                lanes[r][k],
                            );
                        }
                    }
                }
            }
            for r in 0..valid_rows {
                for k in 0..$n {
                    *out_tile_ptr.add(($t + k) * pitch + r) = hsum256_ps(lanes[r][k]);
                }
            }
        }};
    }

    let mut t = 0usize;
    while t + 3 <= tokens {
        run_t_group!(t, 3);
        t += 3;
    }
    while t < tokens {
        run_t_group!(t, 1);
        t += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[cfg(test)]
unsafe fn tile4_gemm_q80_vnni<const Q5_0: bool>(
    tile: &[u8],
    act_bm: &[Q8_0ActivationBlock],
    nb: usize,
    tokens: usize,
    out_tile_ptr: *mut f32,
    pitch: usize,
    valid_rows: usize,
) {
    tile4_gemm_q80_avx2_inner::<Q5_0, true>(
        tile,
        act_bm,
        nb,
        tokens,
        out_tile_ptr,
        pitch,
        valid_rows,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[cfg(test)]
unsafe fn tile4_gemm_q80_avx2<const Q5_0: bool>(
    tile: &[u8],
    act_bm: &[Q8_0ActivationBlock],
    nb: usize,
    tokens: usize,
    out_tile_ptr: *mut f32,
    pitch: usize,
    valid_rows: usize,
) {
    tile4_gemm_q80_avx2_inner::<Q5_0, false>(
        tile,
        act_bm,
        nb,
        tokens,
        out_tile_ptr,
        pitch,
        valid_rows,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[cfg(test)]
unsafe fn tile4_gemv_k_inner<const Q: u8, const VNNI: bool>(
    tile: &[u8],
    input: &[MatrixBlock],
    nb: usize,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let blk_bytes = match Q {
        4 => TILE4_Q4_K_BLOCK,
        5 => TILE4_Q5_K_BLOCK,
        _ => TILE4_Q6_K_BLOCK,
    };
    let tp = tile.as_ptr();
    let end_ptr = tp.add(nb * blk_bytes);
    let mut lanes = [_mm256_setzero_ps(); 4];
    let mut corrs = [0.0f32; 4];
    let mask0f = _mm256_set1_epi8(0x0F);
    let mask_bit4 = _mm256_set1_epi8(0x10);
    let mask30 = _mm256_set1_epi8(0x30);
    let spread = 0x0101_0101_0101_0101i64;

    for (b, a) in input.iter().enumerate().take(nb) {
        let bp = tp.add(b * blk_bytes);
        if bp.add(2 * blk_bytes) < end_ptr {
            _mm_prefetch(bp.add(2 * blk_bytes).cast(), _MM_HINT_T0);
        }
        let ap = a.qs.as_ptr();
        let d_a = a.d;
        let mut d_w = [0.0f32; 4];
        _mm_storeu_ps(d_w.as_mut_ptr(), _mm_loadu_ps(bp.cast()));

        if Q == 6 {
            let sums16 = _mm256_loadu_si256(a.sums16.as_ptr().cast());
            for r in 0..4 {
                let ps_ptr = bp.add(16 + r * 16);
                let ps = _mm_loadu_si128(ps_ptr.cast());
                let ql_r = bp.add(80 + r * 128);
                let qh_r = bp.add(592 + r * 64);
                let mut acc = _mm256_setzero_si256();
                for half in 0..2 {
                    let ql_lo = _mm256_loadu_si256(ql_r.add(half * 64).cast());
                    let ql_hi = _mm256_loadu_si256(ql_r.add(half * 64 + 32).cast());
                    let qh = _mm256_loadu_si256(qh_r.add(half * 32).cast());
                    let qs = [
                        _mm256_or_si256(
                            _mm256_and_si256(ql_lo, mask0f),
                            _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask30),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(ql_hi, mask0f),
                            _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask30),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ql_lo), mask0f),
                            _mm256_and_si256(qh, mask30),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ql_hi), mask0f),
                            _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask30),
                        ),
                    ];
                    for (k, &q) in qs.iter().enumerate() {
                        let x = _mm256_loadu_si256(ap.add(half * 128 + k * 32).cast());
                        let index = 4 * half + k;
                        let byte = (index * 2) as i64;
                        let select = _mm_set_epi64x((byte + 1) * spread, byte * spread);
                        let f = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(ps, select));
                        let p = _mm256_maddubs_epi16(q, x);
                        if VNNI {
                            {
                                acc = _mm256_dpwssd_avx_epi32(acc, p, f);
                            }
                        } else {
                            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, f));
                        }
                    }
                }
                let c = _mm256_slli_epi32::<5>(_mm256_madd_epi16(_mm256_cvtepi8_epi16(ps), sums16));
                lanes[r] = _mm256_fmadd_ps(
                    _mm256_set1_ps(d_w[r] * d_a),
                    _mm256_cvtepi32_ps(_mm256_sub_epi32(acc, c)),
                    lanes[r],
                );
            }
        } else {
            let mut neg_dm = [0.0f32; 4];
            _mm_storeu_ps(neg_dm.as_mut_ptr(), _mm_loadu_ps(bp.add(16).cast()));
            let small = _mm_loadu_si128(a.sums32.as_ptr().cast());
            let qs_off = if Q == 4 { 96 } else { 224 };
            for r in 0..4 {
                let sc_ptr = bp.add(32 + r * 8);
                let mn_ptr = bp.add(64 + r * 8);
                let mn16 = _mm_cvtepu8_epi16(_mm_loadl_epi64(mn_ptr.cast()));
                let pr = _mm_madd_epi16(small, mn16);
                let p2 = _mm_add_epi32(pr, _mm_srli_si128::<8>(pr));
                let o = _mm_cvtsi128_si32(_mm_add_epi32(p2, _mm_srli_si128::<4>(p2)));
                corrs[r] = (neg_dm[r] * d_a).mul_add(o as f32, corrs[r]);

                let qh = if Q == 5 {
                    _mm256_loadu_si256(bp.add(96 + r * 32).cast())
                } else {
                    _mm256_setzero_si256()
                };
                let qs_r = bp.add(qs_off + r * 128);
                let sc_bytes = std::slice::from_raw_parts(sc_ptr, 8);
                let mut acc = _mm256_setzero_si256();
                for chunk in 0..4 {
                    let va0 = _mm256_loadu_si256(ap.add(chunk * 64).cast());
                    let va1 = _mm256_loadu_si256(ap.add(chunk * 64 + 32).cast());
                    let qr = _mm256_loadu_si256(qs_r.add(chunk * 32).cast());
                    let mut u0 = _mm256_and_si256(qr, mask0f);
                    let mut u1 = _mm256_and_si256(_mm256_srli_epi16::<4>(qr), mask0f);
                    if Q == 5 {
                        let (h0, h1) = match chunk {
                            0 => (
                                _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_bit4),
                                _mm256_and_si256(_mm256_slli_epi16::<3>(qh), mask_bit4),
                            ),
                            1 => (
                                _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_bit4),
                                _mm256_and_si256(_mm256_slli_epi16::<1>(qh), mask_bit4),
                            ),
                            2 => (
                                _mm256_and_si256(qh, mask_bit4),
                                _mm256_and_si256(_mm256_srli_epi16::<1>(qh), mask_bit4),
                            ),
                            _ => (
                                _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_bit4),
                                _mm256_and_si256(_mm256_srli_epi16::<3>(qh), mask_bit4),
                            ),
                        };
                        u0 = _mm256_or_si256(u0, h0);
                        u1 = _mm256_or_si256(u1, h1);
                    }
                    let f0 = _mm256_set1_epi16(i16::from(sc_bytes[2 * chunk]));
                    let f1 = _mm256_set1_epi16(i16::from(sc_bytes[2 * chunk + 1]));
                    let p0 = _mm256_maddubs_epi16(u0, va0);
                    let p1 = _mm256_maddubs_epi16(u1, va1);
                    if VNNI {
                        {
                            acc = _mm256_dpwssd_avx_epi32(
                                _mm256_dpwssd_avx_epi32(acc, p0, f0),
                                p1,
                                f1,
                            );
                        }
                    } else {
                        acc = _mm256_add_epi32(
                            acc,
                            _mm256_add_epi32(_mm256_madd_epi16(p0, f0), _mm256_madd_epi16(p1, f1)),
                        );
                    }
                }
                lanes[r] = _mm256_fmadd_ps(
                    _mm256_set1_ps(d_w[r] * d_a),
                    _mm256_cvtepi32_ps(acc),
                    lanes[r],
                );
            }
        }
    }
    if Q == 6 {
        [
            hsum256_ps(lanes[0]),
            hsum256_ps(lanes[1]),
            hsum256_ps(lanes[2]),
            hsum256_ps(lanes[3]),
        ]
    } else {
        [
            hsum256_ps(lanes[0]) + corrs[0],
            hsum256_ps(lanes[1]) + corrs[1],
            hsum256_ps(lanes[2]) + corrs[2],
            hsum256_ps(lanes[3]) + corrs[3],
        ]
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[cfg(test)]
unsafe fn tile4_gemv_k_vnni<const Q: u8>(
    tile: &[u8],
    input: &[MatrixBlock],
    nb: usize,
) -> [f32; 4] {
    tile4_gemv_k_inner::<Q, true>(tile, input, nb)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[cfg(test)]
unsafe fn tile4_gemv_k_avx2<const Q: u8>(
    tile: &[u8],
    input: &[MatrixBlock],
    nb: usize,
) -> [f32; 4] {
    tile4_gemv_k_inner::<Q, false>(tile, input, nb)
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
#[cfg(test)]
unsafe fn tile4_gemm_k_inner<const Q: u8, const VNNI: bool>(
    tile: &[u8],
    input_bm: &[MatrixBlock],
    nb: usize,
    tokens: usize,
    out_tile_ptr: *mut f32,
    pitch: usize,
    valid_rows: usize,
) {
    use std::arch::x86_64::*;
    let blk_bytes = match Q {
        4 => TILE4_Q4_K_BLOCK,
        5 => TILE4_Q5_K_BLOCK,
        _ => TILE4_Q6_K_BLOCK,
    };
    let tp = tile.as_ptr();
    let ap_base = input_bm.as_ptr();
    let mask0f = _mm256_set1_epi8(0x0F);
    let mask_bit4 = _mm256_set1_epi8(0x10);
    let mask30 = _mm256_set1_epi8(0x30);
    let spread = 0x0101_0101_0101_0101i64;

    macro_rules! run_t_k {
        ($t:expr, $n:literal) => {{
            // For each row in the tile (up to 4), hold `lanes[k]` (`$n` <= 4 YMMs) across all `nb` blocks,
            // unpacking every superblock's weights ONCE and applying them to all `$n` tokens in L1.
            for r in 0..valid_rows {
                let mut lanes = [_mm256_setzero_ps(); $n];
                let mut corrs = [0.0f32; $n];
                for b in 0..nb {
                    let bp = tp.add(b * blk_bytes);
                    let d_w = *(bp.cast::<f32>().add(r));
                    let b_ptr = ap_base.add(b * tokens + $t);
                    let mut acc = [_mm256_setzero_si256(); $n];
                    if Q == 6 {
                        let ps = _mm_loadu_si128(bp.add(16 + r * 16).cast());
                        let ql_r = bp.add(80 + r * 128);
                        let qh_r = bp.add(592 + r * 64);
                        for half in 0..2 {
                            let ql_lo = _mm256_loadu_si256(ql_r.add(half * 64).cast());
                            let ql_hi = _mm256_loadu_si256(ql_r.add(half * 64 + 32).cast());
                            let qh = _mm256_loadu_si256(qh_r.add(half * 32).cast());
                            let qs = [
                                _mm256_or_si256(
                                    _mm256_and_si256(ql_lo, mask0f),
                                    _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask30),
                                ),
                                _mm256_or_si256(
                                    _mm256_and_si256(ql_hi, mask0f),
                                    _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask30),
                                ),
                                _mm256_or_si256(
                                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql_lo), mask0f),
                                    _mm256_and_si256(qh, mask30),
                                ),
                                _mm256_or_si256(
                                    _mm256_and_si256(_mm256_srli_epi16::<4>(ql_hi), mask0f),
                                    _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask30),
                                ),
                            ];
                            for (q_idx, &w_vec) in qs.iter().enumerate() {
                                let index = 4 * half + q_idx;
                                let byte = (index * 2) as i64;
                                let select = _mm_set_epi64x((byte + 1) * spread, byte * spread);
                                let f = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(ps, select));
                                let x_off = half * 128 + q_idx * 32;
                                for k in 0..$n {
                                    let a = &*b_ptr.add(k);
                                    let x = _mm256_loadu_si256(a.qs.as_ptr().add(x_off).cast());
                                    let p = _mm256_maddubs_epi16(w_vec, x);
                                    if VNNI {

                                        {
                                            acc[k] = _mm256_dpwssd_avx_epi32(acc[k], p, f);
                                        }

                                    } else {
                                        acc[k] = _mm256_add_epi32(acc[k], _mm256_madd_epi16(p, f));
                                    }
                                }
                            }
                        }
                        let ps16 = _mm256_cvtepi8_epi16(ps);
                        for k in 0..$n {
                            let a = &*b_ptr.add(k);
                            let sums16 = _mm256_loadu_si256(a.sums16.as_ptr().cast());
                            let c = _mm256_slli_epi32::<5>(_mm256_madd_epi16(ps16, sums16));
                            lanes[k] = _mm256_fmadd_ps(
                                _mm256_set1_ps(d_w * a.d),
                                _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[k], c)),
                                lanes[k],
                            );
                        }
                    } else {
                        let neg_dm = *(bp.add(16).cast::<f32>().add(r));
                        let sc_bytes = std::slice::from_raw_parts(bp.add(32 + r * 8), 8);
                        let mn16 = _mm_cvtepu8_epi16(_mm_loadl_epi64(bp.add(64 + r * 8).cast()));
                        let qs_off = if Q == 4 { 96 } else { 224 };
                        let qh = if Q == 5 {
                            _mm256_loadu_si256(bp.add(96 + r * 32).cast())
                        } else {
                            _mm256_setzero_si256()
                        };
                        let qs_r = bp.add(qs_off + r * 128);
                        for chunk in 0..4 {
                            let qr = _mm256_loadu_si256(qs_r.add(chunk * 32).cast());
                            let mut u0 = _mm256_and_si256(qr, mask0f);
                            let mut u1 = _mm256_and_si256(_mm256_srli_epi16::<4>(qr), mask0f);
                            if Q == 5 {
                                let (h0, h1) = match chunk {
                                    0 => (
                                        _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_bit4),
                                        _mm256_and_si256(_mm256_slli_epi16::<3>(qh), mask_bit4),
                                    ),
                                    1 => (
                                        _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_bit4),
                                        _mm256_and_si256(_mm256_slli_epi16::<1>(qh), mask_bit4),
                                    ),
                                    2 => (
                                        _mm256_and_si256(qh, mask_bit4),
                                        _mm256_and_si256(_mm256_srli_epi16::<1>(qh), mask_bit4),
                                    ),
                                    _ => (
                                        _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_bit4),
                                        _mm256_and_si256(_mm256_srli_epi16::<3>(qh), mask_bit4),
                                    ),
                                };
                                u0 = _mm256_or_si256(u0, h0);
                                u1 = _mm256_or_si256(u1, h1);
                            }
                            let f0 = _mm256_set1_epi16(i16::from(sc_bytes[2 * chunk]));
                            let f1 = _mm256_set1_epi16(i16::from(sc_bytes[2 * chunk + 1]));
                            for k in 0..$n {
                                let a = &*b_ptr.add(k);
                                let va0 = _mm256_loadu_si256(a.qs.as_ptr().add(chunk * 64).cast());
                                let va1 =
                                    _mm256_loadu_si256(a.qs.as_ptr().add(chunk * 64 + 32).cast());
                                let p0 = _mm256_maddubs_epi16(u0, va0);
                                let p1 = _mm256_maddubs_epi16(u1, va1);
                                if VNNI {

                                    {
                                        acc[k] = _mm256_dpwssd_avx_epi32(
                                            _mm256_dpwssd_avx_epi32(acc[k], p0, f0),
                                            p1,
                                            f1,
                                        );
                                    }

                                } else {
                                    acc[k] = _mm256_add_epi32(
                                        acc[k],
                                        _mm256_add_epi32(
                                            _mm256_madd_epi16(p0, f0),
                                            _mm256_madd_epi16(p1, f1),
                                        ),
                                    );
                                }
                            }
                        }
                        for k in 0..$n {
                            let a = &*b_ptr.add(k);
                            let small = _mm_loadu_si128(a.sums32.as_ptr().cast());
                            let pr = _mm_madd_epi16(small, mn16);
                            let p2 = _mm_add_epi32(pr, _mm_srli_si128::<8>(pr));
                            let o = _mm_cvtsi128_si32(_mm_add_epi32(p2, _mm_srli_si128::<4>(p2)));
                            corrs[k] = (neg_dm * a.d).mul_add(o as f32, corrs[k]);
                            lanes[k] = _mm256_fmadd_ps(
                                _mm256_set1_ps(d_w * a.d),
                                _mm256_cvtepi32_ps(acc[k]),
                                lanes[k],
                            );
                        }
                    }
                }
                for k in 0..$n {
                    *out_tile_ptr.add(($t + k) * pitch + r) = if Q == 6 {
                        hsum256_ps(lanes[k])
                    } else {
                        hsum256_ps(lanes[k]) + corrs[k]
                    };
                }
            }
        }};
    }

    let mut t = 0usize;
    while t + 4 <= tokens {
        run_t_k!(t, 4);
        t += 4;
    }
    while t < tokens {
        run_t_k!(t, 1);
        t += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma,avxvnni")]
#[cfg(test)]
unsafe fn tile4_gemm_k_vnni<const Q: u8>(
    tile: &[u8],
    input_bm: &[MatrixBlock],
    nb: usize,
    tokens: usize,
    out_tile_ptr: *mut f32,
    pitch: usize,
    valid_rows: usize,
) {
    tile4_gemm_k_inner::<Q, true>(tile, input_bm, nb, tokens, out_tile_ptr, pitch, valid_rows);
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
#[cfg(test)]
unsafe fn tile4_gemm_k_avx2<const Q: u8>(
    tile: &[u8],
    input_bm: &[MatrixBlock],
    nb: usize,
    tokens: usize,
    out_tile_ptr: *mut f32,
    pitch: usize,
    valid_rows: usize,
) {
    tile4_gemm_k_inner::<Q, false>(tile, input_bm, nb, tokens, out_tile_ptr, pitch, valid_rows);
}

// =========================================================================
// aarch64 NEON DotProd Tile4 Kernels
// =========================================================================

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn tile4_gemv_q80_dotprod<const Q5_0: bool>(
    tile: &[u8],
    act: &[Q8_0ActivationBlock],
    nb: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    const TBL_LO: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    const TBL_HI: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    let blk_bytes = if Q5_0 {
        TILE4_Q5_0_BLOCK
    } else {
        TILE4_Q8_0_BLOCK
    };
    let tp = tile.as_ptr();
    let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
    let tbl_lo = vld1q_u8(TBL_LO.as_ptr());
    let tbl_hi = vld1q_u8(TBL_HI.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mask_f0 = vdupq_n_u8(0xF0);
    let z = vdupq_n_s32(0);
    let mut sum_v = vdupq_n_f32(0.0);

    for (b, ablk) in act.iter().enumerate().take(nb) {
        let bp = tp.add(b * blk_bytes);
        let d_w = vld1q_f32(bp.cast());
        let d_a = vdupq_n_f32(ablk.d);
        let a0 = vld1q_s8(ablk.qs.as_ptr());
        let a1 = vld1q_s8(ablk.qs.as_ptr().add(16));
        let mut dots = [0i32; 4];

        if Q5_0 {
            let qh_all = vld1q_u32(bp.add(16).cast());
            let mut qhs = [0u32; 4];
            vst1q_u32(qhs.as_mut_ptr(), qh_all);
            for r in 0..4 {
                let qh_v = vreinterpretq_u8_u32(vdupq_n_u32(qhs[r]));
                let b_lo = vqtbl1q_u8(qh_v, tbl_lo);
                let b_hi = vqtbl1q_u8(qh_v, tbl_hi);
                let qs = vld1q_u8(bp.add(32 + r * 16));
                let w0 = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(qs, mask0f),
                    vbicq_u8(mask_f0, vtstq_u8(b_lo, bit_mask)),
                ));
                let w1 = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8::<4>(qs),
                    vbicq_u8(mask_f0, vtstq_u8(b_hi, bit_mask)),
                ));
                let d_vec = vdotq_s32(vdotq_s32(z, w0, a0), w1, a1);
                dots[r] = vaddvq_s32(d_vec);
            }
        } else {
            for (r, dot) in dots.iter_mut().enumerate() {
                let w0 = vld1q_s8(bp.add(16 + r * 32).cast());
                let w1 = vld1q_s8(bp.add(32 + r * 32).cast());
                let d_vec = vdotq_s32(vdotq_s32(z, w0, a0), w1, a1);
                *dot = vaddvq_s32(d_vec);
            }
        }
        let d_f32 = vcvtq_f32_s32(vld1q_s32(dots.as_ptr()));
        sum_v = vfmaq_f32(sum_v, vmulq_f32(d_w, d_a), d_f32);
    }

    let mut out = [0.0f32; 4];
    vst1q_f32(out.as_mut_ptr(), sum_v);
    out
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "dotprod")]
#[cfg(test)]
unsafe fn tile4_gemm_q80_dotprod<const Q5_0: bool>(
    tile: &[u8],
    act_bm: &[Q8_0ActivationBlock],
    nb: usize,
    tokens: usize,
    out_tile_ptr: *mut f32,
    pitch: usize,
    valid_rows: usize,
) {
    use core::arch::aarch64::*;
    const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    const TBL_LO: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    const TBL_HI: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    let blk_bytes = if Q5_0 {
        TILE4_Q5_0_BLOCK
    } else {
        TILE4_Q8_0_BLOCK
    };
    let tp = tile.as_ptr();
    let ap_base = act_bm.as_ptr();
    let bit_mask = vld1q_u8(BIT_MASK.as_ptr());
    let tbl_lo = vld1q_u8(TBL_LO.as_ptr());
    let tbl_hi = vld1q_u8(TBL_HI.as_ptr());
    let mask0f = vdupq_n_u8(0x0F);
    let mask_f0 = vdupq_n_u8(0xF0);
    let z = vdupq_n_s32(0);

    let mut t = 0usize;
    while t + 4 <= tokens {
        let mut sums = [vdupq_n_f32(0.0); 4];
        for b in 0..nb {
            let bp = tp.add(b * blk_bytes);
            let mut dw = [0.0f32; 4];
            vst1q_f32(dw.as_mut_ptr(), vld1q_f32(bp.cast()));
            let b_ptr = ap_base.add(b * tokens + t);
            let a00 = vld1q_s8((*b_ptr).qs.as_ptr());
            let a01 = vld1q_s8((*b_ptr).qs.as_ptr().add(16));
            let a10 = vld1q_s8((*b_ptr.add(1)).qs.as_ptr());
            let a11 = vld1q_s8((*b_ptr.add(1)).qs.as_ptr().add(16));
            let a20 = vld1q_s8((*b_ptr.add(2)).qs.as_ptr());
            let a21 = vld1q_s8((*b_ptr.add(2)).qs.as_ptr().add(16));
            let a30 = vld1q_s8((*b_ptr.add(3)).qs.as_ptr());
            let a31 = vld1q_s8((*b_ptr.add(3)).qs.as_ptr().add(16));
            let da_arr = [
                (*b_ptr).d,
                (*b_ptr.add(1)).d,
                (*b_ptr.add(2)).d,
                (*b_ptr.add(3)).d,
            ];
            let da_v = vld1q_f32(da_arr.as_ptr());
            let mut qhs = [0u32; 4];
            if Q5_0 {
                vst1q_u32(qhs.as_mut_ptr(), vld1q_u32(bp.add(16).cast()));
            }
            for r in 0..valid_rows {
                let (w0, w1) = if Q5_0 {
                    let qh_v = vreinterpretq_u8_u32(vdupq_n_u32(qhs[r]));
                    let qs = vld1q_u8(bp.add(32 + r * 16));
                    (
                        vreinterpretq_s8_u8(vorrq_u8(
                            vandq_u8(qs, mask0f),
                            vbicq_u8(mask_f0, vtstq_u8(vqtbl1q_u8(qh_v, tbl_lo), bit_mask)),
                        )),
                        vreinterpretq_s8_u8(vorrq_u8(
                            vshrq_n_u8::<4>(qs),
                            vbicq_u8(mask_f0, vtstq_u8(vqtbl1q_u8(qh_v, tbl_hi), bit_mask)),
                        )),
                    )
                } else {
                    (
                        vld1q_s8(bp.add(16 + r * 32).cast()),
                        vld1q_s8(bp.add(32 + r * 32).cast()),
                    )
                };
                let d0 = vdotq_s32(vdotq_s32(z, w0, a00), w1, a01);
                let d1 = vdotq_s32(vdotq_s32(z, w0, a10), w1, a11);
                let d2 = vdotq_s32(vdotq_s32(z, w0, a20), w1, a21);
                let d3 = vdotq_s32(vdotq_s32(z, w0, a30), w1, a31);
                let packed_dots = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                sums[r] = vfmaq_f32(
                    sums[r],
                    vmulq_f32(vdupq_n_f32(dw[r]), da_v),
                    vcvtq_f32_s32(packed_dots),
                );
            }
        }
        for (r, &sv) in sums.iter().enumerate().take(valid_rows) {
            let mut vals = [0.0f32; 4];
            vst1q_f32(vals.as_mut_ptr(), sv);
            for (k, &v) in vals.iter().enumerate() {
                *out_tile_ptr.add((t + k) * pitch + r) = v;
            }
        }
        t += 4;
    }
    while t < tokens {
        let mut sums = vdupq_n_f32(0.0);
        for b in 0..nb {
            let bp = tp.add(b * blk_bytes);
            let ablk = &*ap_base.add(b * tokens + t);
            let d_w = vld1q_f32(bp.cast());
            let d_a = vdupq_n_f32(ablk.d);
            let a0 = vld1q_s8(ablk.qs.as_ptr());
            let a1 = vld1q_s8(ablk.qs.as_ptr().add(16));
            let mut dots = [0i32; 4];
            let mut qhs = [0u32; 4];
            if Q5_0 {
                vst1q_u32(qhs.as_mut_ptr(), vld1q_u32(bp.add(16).cast()));
            }
            for r in 0..valid_rows {
                let (w0, w1) = if Q5_0 {
                    let qh_v = vreinterpretq_u8_u32(vdupq_n_u32(qhs[r]));
                    let qs = vld1q_u8(bp.add(32 + r * 16));
                    (
                        vreinterpretq_s8_u8(vorrq_u8(
                            vandq_u8(qs, mask0f),
                            vbicq_u8(mask_f0, vtstq_u8(vqtbl1q_u8(qh_v, tbl_lo), bit_mask)),
                        )),
                        vreinterpretq_s8_u8(vorrq_u8(
                            vshrq_n_u8::<4>(qs),
                            vbicq_u8(mask_f0, vtstq_u8(vqtbl1q_u8(qh_v, tbl_hi), bit_mask)),
                        )),
                    )
                } else {
                    (
                        vld1q_s8(bp.add(16 + r * 32).cast()),
                        vld1q_s8(bp.add(32 + r * 32).cast()),
                    )
                };
                dots[r] = vaddvq_s32(vdotq_s32(vdotq_s32(z, w0, a0), w1, a1));
            }
            sums = vfmaq_f32(
                sums,
                vmulq_f32(d_w, d_a),
                vcvtq_f32_s32(vld1q_s32(dots.as_ptr())),
            );
        }
        let mut vals = [0.0f32; 4];
        vst1q_f32(vals.as_mut_ptr(), sums);
        for (r, &v) in vals.iter().enumerate().take(valid_rows) {
            *out_tile_ptr.add(t * pitch + r) = v;
        }
        t += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn tile4_gemv_k_dotprod<const Q: u8>(
    tile: &[u8],
    act: &[Q8_KActivationBlock],
    nb: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    let blk_bytes = match Q {
        4 => TILE4_Q4_K_BLOCK,
        5 => TILE4_Q5_K_BLOCK,
        _ => TILE4_Q6_K_BLOCK,
    };
    let tp = tile.as_ptr();
    let z = vdupq_n_s32(0);
    let mask0f = vdupq_n_u8(0x0F);
    let mask03 = vdupq_n_u8(0x03);
    let mut sum_v = vdupq_n_f32(0.0);

    for (b, a) in act.iter().enumerate().take(nb) {
        let bp = tp.add(b * blk_bytes);
        let ap = a.qs.as_ptr();
        let d_w = vld1q_f32(bp.cast());
        let d_a = vdupq_n_f32(a.d);

        if Q == 6 {
            let mut r_accs = [0.0f32; 4];
            let sp = a.bsums.as_ptr();
            let bs0 = vpaddq_s32(vld1q_s32(sp), vld1q_s32(sp.add(4)));
            let bs1 = vpaddq_s32(vld1q_s32(sp.add(8)), vld1q_s32(sp.add(12)));
            let b_all = vcombine_s16(vmovn_s32(bs0), vmovn_s32(bs1));
            let b0_s16 = vget_low_s16(b_all);
            let b1_s16 = vget_high_s16(b_all);
            let _ = (b0_s16, b1_s16);

            let va00 = vld1q_s8(ap);
            let va01 = vld1q_s8(ap.add(16));
            let va02 = vld1q_s8(ap.add(32));
            let va03 = vld1q_s8(ap.add(48));
            let va04 = vld1q_s8(ap.add(64));
            let va05 = vld1q_s8(ap.add(80));
            let va06 = vld1q_s8(ap.add(96));
            let va07 = vld1q_s8(ap.add(112));
            let va10 = vld1q_s8(ap.add(128));
            let va11 = vld1q_s8(ap.add(144));
            let va12 = vld1q_s8(ap.add(160));
            let va13 = vld1q_s8(ap.add(176));
            let va14 = vld1q_s8(ap.add(192));
            let va15 = vld1q_s8(ap.add(208));
            let va16 = vld1q_s8(ap.add(224));
            let va17 = vld1q_s8(ap.add(240));

            let bsums_all: [i32; 16] = a.bsums;
            for (r, acc) in r_accs.iter_mut().enumerate() {
                let sc_r = core::slice::from_raw_parts(bp.add(16 + r * 16).cast::<i8>(), 16);
                let ql_r = bp.add(80 + r * 128);
                let qh_r = bp.add(592 + r * 64);
                let mut sumi = 0i32;

                // half 0
                let ql0 = vld1q_u8(ql_r);
                let ql1 = vld1q_u8(ql_r.add(16));
                let ql2 = vld1q_u8(ql_r.add(32));
                let ql3 = vld1q_u8(ql_r.add(48));
                let qh0 = vld1q_u8(qh_r);
                let qh1 = vld1q_u8(qh_r.add(16));

                let q00 = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql0, mask0f),
                    vshlq_n_u8::<4>(vandq_u8(qh0, mask03)),
                ));
                let q01 = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql1, mask0f),
                    vshlq_n_u8::<4>(vandq_u8(qh1, mask03)),
                ));
                let q02 = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql2, mask0f),
                    vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh0), mask03)),
                ));
                let q03 = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql3, mask0f),
                    vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh1), mask03)),
                ));
                let q04 = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8::<4>(ql0),
                    vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh0), mask03)),
                ));
                let q05 = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8::<4>(ql1),
                    vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh1), mask03)),
                ));
                let q06 = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8::<4>(ql2),
                    vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh0)),
                ));
                let q07 = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8::<4>(ql3),
                    vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh1)),
                ));
                sumi +=
                    sc_r[0] as i32 * (vaddvq_s32(vdotq_s32(z, q00, va00)) - (bsums_all[0] << 5));
                sumi +=
                    sc_r[1] as i32 * (vaddvq_s32(vdotq_s32(z, q01, va01)) - (bsums_all[1] << 5));
                sumi +=
                    sc_r[2] as i32 * (vaddvq_s32(vdotq_s32(z, q02, va02)) - (bsums_all[2] << 5));
                sumi +=
                    sc_r[3] as i32 * (vaddvq_s32(vdotq_s32(z, q03, va03)) - (bsums_all[3] << 5));
                sumi +=
                    sc_r[4] as i32 * (vaddvq_s32(vdotq_s32(z, q04, va04)) - (bsums_all[4] << 5));
                sumi +=
                    sc_r[5] as i32 * (vaddvq_s32(vdotq_s32(z, q05, va05)) - (bsums_all[5] << 5));
                sumi +=
                    sc_r[6] as i32 * (vaddvq_s32(vdotq_s32(z, q06, va06)) - (bsums_all[6] << 5));
                sumi +=
                    sc_r[7] as i32 * (vaddvq_s32(vdotq_s32(z, q07, va07)) - (bsums_all[7] << 5));

                // half 1
                let ql0 = vld1q_u8(ql_r.add(64));
                let ql1 = vld1q_u8(ql_r.add(80));
                let ql2 = vld1q_u8(ql_r.add(96));
                let ql3 = vld1q_u8(ql_r.add(112));
                let qh0 = vld1q_u8(qh_r.add(32));
                let qh1 = vld1q_u8(qh_r.add(48));

                let q10 = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql0, mask0f),
                    vshlq_n_u8::<4>(vandq_u8(qh0, mask03)),
                ));
                let q11 = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql1, mask0f),
                    vshlq_n_u8::<4>(vandq_u8(qh1, mask03)),
                ));
                let q12 = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql2, mask0f),
                    vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh0), mask03)),
                ));
                let q13 = vreinterpretq_s8_u8(vorrq_u8(
                    vandq_u8(ql3, mask0f),
                    vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh1), mask03)),
                ));
                let q14 = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8::<4>(ql0),
                    vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh0), mask03)),
                ));
                let q15 = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8::<4>(ql1),
                    vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh1), mask03)),
                ));
                let q16 = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8::<4>(ql2),
                    vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh0)),
                ));
                let q17 = vreinterpretq_s8_u8(vorrq_u8(
                    vshrq_n_u8::<4>(ql3),
                    vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh1)),
                ));
                sumi +=
                    sc_r[8] as i32 * (vaddvq_s32(vdotq_s32(z, q10, va10)) - (bsums_all[8] << 5));
                sumi +=
                    sc_r[9] as i32 * (vaddvq_s32(vdotq_s32(z, q11, va11)) - (bsums_all[9] << 5));
                sumi +=
                    sc_r[10] as i32 * (vaddvq_s32(vdotq_s32(z, q12, va12)) - (bsums_all[10] << 5));
                sumi +=
                    sc_r[11] as i32 * (vaddvq_s32(vdotq_s32(z, q13, va13)) - (bsums_all[11] << 5));
                sumi +=
                    sc_r[12] as i32 * (vaddvq_s32(vdotq_s32(z, q14, va14)) - (bsums_all[12] << 5));
                sumi +=
                    sc_r[13] as i32 * (vaddvq_s32(vdotq_s32(z, q15, va15)) - (bsums_all[13] << 5));
                sumi +=
                    sc_r[14] as i32 * (vaddvq_s32(vdotq_s32(z, q16, va16)) - (bsums_all[14] << 5));
                sumi +=
                    sc_r[15] as i32 * (vaddvq_s32(vdotq_s32(z, q17, va17)) - (bsums_all[15] << 5));

                *acc = sumi as f32;
            }
            sum_v = vfmaq_f32(sum_v, vmulq_f32(d_w, d_a), vld1q_f32(r_accs.as_ptr()));
        } else {
            let neg_dm = vld1q_f32(bp.add(16).cast());
            let mut b32 = [0i32; 8];
            for j in 0..8 {
                b32[j] = a.bsums[2 * j] + a.bsums[2 * j + 1];
            }
            let qs_off = if Q == 4 { 96 } else { 224 };
            let mut va_lo = [vdupq_n_s8(0); 8];
            let mut va_hi = [vdupq_n_s8(0); 8];
            for chunk in 0..4 {
                va_lo[2 * chunk] = vld1q_s8(ap.add(chunk * 64));
                va_lo[2 * chunk + 1] = vld1q_s8(ap.add(chunk * 64 + 16));
                va_hi[2 * chunk] = vld1q_s8(ap.add(chunk * 64 + 32));
                va_hi[2 * chunk + 1] = vld1q_s8(ap.add(chunk * 64 + 48));
            }
            let mut sumi_arr = [0.0f32; 4];
            let mut msum_arr = [0.0f32; 4];
            for r in 0..4 {
                let sc = core::slice::from_raw_parts(bp.add(32 + r * 8), 8);
                let mn = core::slice::from_raw_parts(bp.add(64 + r * 8), 8);
                let qh_r = bp.add(96 + r * 32);
                let qs_r = bp.add(qs_off + r * 128);
                let mut row_dot = 0i32;
                let mut row_min = 0i32;
                for j in 0..8 {
                    row_min += (mn[j] as i32) * b32[j];
                }
                for chunk in 0..4 {
                    let ql0 = vld1q_u8(qs_r.add(chunk * 32));
                    let ql1 = vld1q_u8(qs_r.add(chunk * 32 + 16));
                    let mut u0 = vandq_u8(ql0, mask0f);
                    let mut u1 = vandq_u8(ql1, mask0f);
                    let mut u2 = vshrq_n_u8::<4>(ql0);
                    let mut u3 = vshrq_n_u8::<4>(ql1);
                    if Q == 5 {
                        let qh0 = vld1q_u8(qh_r);
                        let qh1 = vld1q_u8(qh_r.add(16));
                        let m0 = vdupq_n_u8(1 << (2 * chunk));
                        let m1 = vdupq_n_u8(1 << (2 * chunk + 1));
                        let h10 = vdupq_n_u8(0x10);
                        u0 = vorrq_u8(u0, vandq_u8(vtstq_u8(qh0, m0), h10));
                        u1 = vorrq_u8(u1, vandq_u8(vtstq_u8(qh1, m0), h10));
                        u2 = vorrq_u8(u2, vandq_u8(vtstq_u8(qh0, m1), h10));
                        u3 = vorrq_u8(u3, vandq_u8(vtstq_u8(qh1, m1), h10));
                    }
                    let d_lo = vdotq_s32(
                        vdotq_s32(z, vreinterpretq_s8_u8(u0), va_lo[2 * chunk]),
                        vreinterpretq_s8_u8(u1),
                        va_lo[2 * chunk + 1],
                    );
                    let d_hi = vdotq_s32(
                        vdotq_s32(z, vreinterpretq_s8_u8(u2), va_hi[2 * chunk]),
                        vreinterpretq_s8_u8(u3),
                        va_hi[2 * chunk + 1],
                    );
                    row_dot += (sc[2 * chunk] as i32) * vaddvq_s32(d_lo)
                        + (sc[2 * chunk + 1] as i32) * vaddvq_s32(d_hi);
                }
                sumi_arr[r] = row_dot as f32;
                msum_arr[r] = row_min as f32;
            }
            sum_v = vfmaq_f32(sum_v, vmulq_f32(d_w, d_a), vld1q_f32(sumi_arr.as_ptr()));
            sum_v = vfmaq_f32(sum_v, vmulq_f32(neg_dm, d_a), vld1q_f32(msum_arr.as_ptr()));
        }
    }

    let mut out = [0.0f32; 4];
    vst1q_f32(out.as_mut_ptr(), sum_v);
    out
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "dotprod")]
#[cfg(test)]
unsafe fn tile4_gemm_k_dotprod<const Q: u8>(
    tile: &[u8],
    act_bm: &[Q8_KActivationBlock],
    nb: usize,
    tokens: usize,
    out_tile_ptr: *mut f32,
    pitch: usize,
    valid_rows: usize,
) {
    use core::arch::aarch64::*;
    let blk_bytes = match Q {
        4 => TILE4_Q4_K_BLOCK,
        5 => TILE4_Q5_K_BLOCK,
        _ => TILE4_Q6_K_BLOCK,
    };
    let tp = tile.as_ptr();
    let ap_base = act_bm.as_ptr();
    let z = vdupq_n_s32(0);
    let mask0f = vdupq_n_u8(0x0F);
    let mask03 = vdupq_n_u8(0x03);

    let mut t = 0usize;
    while t + 4 <= tokens {
        let mut sums = [vdupq_n_f32(0.0); 4];
        for b in 0..nb {
            let bp = tp.add(b * blk_bytes);
            let mut d_w = [0.0f32; 4];
            vst1q_f32(d_w.as_mut_ptr(), vld1q_f32(bp.cast()));
            let b_ptr = ap_base.add(b * tokens + t);
            let a_t = [&*b_ptr, &*b_ptr.add(1), &*b_ptr.add(2), &*b_ptr.add(3)];
            let da_arr = [a_t[0].d, a_t[1].d, a_t[2].d, a_t[3].d];
            let da_v = vld1q_f32(da_arr.as_ptr());

            if Q == 6 {
                for (r, sum_r) in sums.iter_mut().enumerate().take(valid_rows) {
                    let sc_r = core::slice::from_raw_parts(bp.add(16 + r * 16).cast::<i8>(), 16);
                    let ql_r = bp.add(80 + r * 128);
                    let qh_r = bp.add(592 + r * 64);
                    let mut acc = [0i32; 4];
                    for half in 0..2 {
                        let ql0 = vld1q_u8(ql_r.add(half * 64));
                        let ql1 = vld1q_u8(ql_r.add(half * 64 + 16));
                        let ql2 = vld1q_u8(ql_r.add(half * 64 + 32));
                        let ql3 = vld1q_u8(ql_r.add(half * 64 + 48));
                        let qh0 = vld1q_u8(qh_r.add(half * 32));
                        let qh1 = vld1q_u8(qh_r.add(half * 32 + 16));
                        let qs = [
                            vreinterpretq_s8_u8(vorrq_u8(
                                vandq_u8(ql0, mask0f),
                                vshlq_n_u8::<4>(vandq_u8(qh0, mask03)),
                            )),
                            vreinterpretq_s8_u8(vorrq_u8(
                                vandq_u8(ql1, mask0f),
                                vshlq_n_u8::<4>(vandq_u8(qh1, mask03)),
                            )),
                            vreinterpretq_s8_u8(vorrq_u8(
                                vandq_u8(ql2, mask0f),
                                vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh0), mask03)),
                            )),
                            vreinterpretq_s8_u8(vorrq_u8(
                                vandq_u8(ql3, mask0f),
                                vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh1), mask03)),
                            )),
                            vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8::<4>(ql0),
                                vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh0), mask03)),
                            )),
                            vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8::<4>(ql1),
                                vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh1), mask03)),
                            )),
                            vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8::<4>(ql2),
                                vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh0)),
                            )),
                            vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8::<4>(ql3),
                                vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh1)),
                            )),
                        ];
                        for (sub, &w_v) in qs.iter().enumerate() {
                            let s_idx = half * 8 + sub;
                            let sc_v = sc_r[s_idx] as i32;
                            let a_off = s_idx * 16;
                            for k in 0..4 {
                                let av = vld1q_s8(a_t[k].qs.as_ptr().add(a_off));
                                let dot = vaddvq_s32(vdotq_s32(z, w_v, av));
                                acc[k] += sc_v * (dot - (a_t[k].bsums[s_idx] << 5));
                            }
                        }
                    }
                    let dv = vcvtq_f32_s32(vld1q_s32(acc.as_ptr()));
                    *sum_r = vfmaq_f32(*sum_r, vmulq_f32(vdupq_n_f32(d_w[r]), da_v), dv);
                }
            } else {
                let mut neg_dm = [0.0f32; 4];
                vst1q_f32(neg_dm.as_mut_ptr(), vld1q_f32(bp.add(16).cast()));
                let qs_off = if Q == 4 { 96 } else { 224 };
                for (r, sum_r) in sums.iter_mut().enumerate().take(valid_rows) {
                    let sc = core::slice::from_raw_parts(bp.add(32 + r * 8), 8);
                    let mn = core::slice::from_raw_parts(bp.add(64 + r * 8), 8);
                    let qh_r = bp.add(96 + r * 32);
                    let qs_r = bp.add(qs_off + r * 128);
                    let mut sumi = [0i32; 4];
                    let mut msum = [0i32; 4];
                    for k in 0..4 {
                        let mut m = 0i32;
                        for j in 0..8 {
                            m += (mn[j] as i32) * (a_t[k].bsums[2 * j] + a_t[k].bsums[2 * j + 1]);
                        }
                        msum[k] = m;
                    }
                    for chunk in 0..4 {
                        let ql0 = vld1q_u8(qs_r.add(chunk * 32));
                        let ql1 = vld1q_u8(qs_r.add(chunk * 32 + 16));
                        let mut u0 = vandq_u8(ql0, mask0f);
                        let mut u1 = vandq_u8(ql1, mask0f);
                        let mut u2 = vshrq_n_u8::<4>(ql0);
                        let mut u3 = vshrq_n_u8::<4>(ql1);
                        if Q == 5 {
                            let qh0 = vld1q_u8(qh_r);
                            let qh1 = vld1q_u8(qh_r.add(16));
                            let m0 = vdupq_n_u8(1 << (2 * chunk));
                            let m1 = vdupq_n_u8(1 << (2 * chunk + 1));
                            let h10 = vdupq_n_u8(0x10);
                            u0 = vorrq_u8(u0, vandq_u8(vtstq_u8(qh0, m0), h10));
                            u1 = vorrq_u8(u1, vandq_u8(vtstq_u8(qh1, m0), h10));
                            u2 = vorrq_u8(u2, vandq_u8(vtstq_u8(qh0, m1), h10));
                            u3 = vorrq_u8(u3, vandq_u8(vtstq_u8(qh1, m1), h10));
                        }
                        let w0 = vreinterpretq_s8_u8(u0);
                        let w1 = vreinterpretq_s8_u8(u1);
                        let w2 = vreinterpretq_s8_u8(u2);
                        let w3 = vreinterpretq_s8_u8(u3);
                        let sc0 = sc[2 * chunk] as i32;
                        let sc1 = sc[2 * chunk + 1] as i32;
                        let c_off = chunk * 64;
                        for k in 0..4 {
                            let ap = a_t[k].qs.as_ptr().add(c_off);
                            let d_lo =
                                vdotq_s32(vdotq_s32(z, w0, vld1q_s8(ap)), w1, vld1q_s8(ap.add(16)));
                            let d_hi = vdotq_s32(
                                vdotq_s32(z, w2, vld1q_s8(ap.add(32))),
                                w3,
                                vld1q_s8(ap.add(48)),
                            );
                            sumi[k] += sc0 * vaddvq_s32(d_lo) + sc1 * vaddvq_s32(d_hi);
                        }
                    }
                    *sum_r = vfmaq_f32(
                        *sum_r,
                        vmulq_f32(vdupq_n_f32(d_w[r]), da_v),
                        vcvtq_f32_s32(vld1q_s32(sumi.as_ptr())),
                    );
                    *sum_r = vfmaq_f32(
                        *sum_r,
                        vmulq_f32(vdupq_n_f32(neg_dm[r]), da_v),
                        vcvtq_f32_s32(vld1q_s32(msum.as_ptr())),
                    );
                }
            }
        }
        for (r, &sv) in sums.iter().enumerate().take(valid_rows) {
            let mut vals = [0.0f32; 4];
            vst1q_f32(vals.as_mut_ptr(), sv);
            for (k, &v) in vals.iter().enumerate() {
                *out_tile_ptr.add((t + k) * pitch + r) = v;
            }
        }
        t += 4;
    }
    while t < tokens {
        let mut act_single = Vec::with_capacity(nb);
        for b in 0..nb {
            act_single.push(*ap_base.add(b * tokens + t));
        }
        let tile_slice = std::slice::from_raw_parts(tp, nb * blk_bytes);
        let vals = tile4_gemv_k_dotprod::<Q>(tile_slice, &act_single, nb);
        for (r, &v) in vals.iter().enumerate().take(valid_rows) {
            *out_tile_ptr.add(t * pitch + r) = v;
        }
        t += 1;
    }
}

// =========================================================================
// Unified Dispatchers Called by `kernels::quantized_gemm_batch_shared`
// =========================================================================

/// Compute `M=1` 4-row dot product for one `Tile4` block tile (`Q8_0` / `Q5_0`).
#[inline]
pub fn tile4_dot4_q80_family(
    tq: Tile4Quant,
    bias128: bool,
    tile: &[u8],
    act: &[Q8_0ActivationBlock],
    nb: usize,
) -> [f32; 4] {
    assert!(matches!(tq, Tile4Quant::Q8_0 | Tile4Quant::Q5_0));
    assert!(nb <= act.len() && nb <= tile.len() / tq.tile_block_bytes());

    #[cfg(target_arch = "x86_64")]
    if crate::kernels_x86::has_avx2_fma()
        && (!bias128 || std::arch::is_x86_feature_detected!("avxvnni"))
    {
        let vnni = std::arch::is_x86_feature_detected!("avxvnni");
        return match (tq, vnni && (tq == Tile4Quant::Q5_0 || bias128)) {
            (Tile4Quant::Q5_0, true) => unsafe { tile4_gemv_q80_vnni::<true>(tile, act, nb) },
            (Tile4Quant::Q5_0, false) => unsafe { tile4_gemv_q80_avx2::<true>(tile, act, nb) },
            (Tile4Quant::Q8_0, true) => unsafe { tile4_gemv_q80_vnni::<false>(tile, act, nb) },
            (Tile4Quant::Q8_0, false) => unsafe { tile4_gemv_q80_avx2::<false>(tile, act, nb) },
            _ => unreachable!(),
        };
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") && !bias128 {
        return match tq {
            Tile4Quant::Q5_0 => unsafe { tile4_gemv_q80_dotprod::<true>(tile, act, nb) },
            Tile4Quant::Q8_0 => unsafe { tile4_gemv_q80_dotprod::<false>(tile, act, nb) },
            _ => unreachable!(),
        };
    }
    tile4_dot_q80_family_scalar(tq, bias128, tile, act, nb)
}

/// Compute `M>1` batched 4-row tile (`Tile4`) over block-major `[nb][tokens]` `Q8_0` activations.
/// Compute `M>1` batched 4-row `Q8_0`/`Q5_0` tile over block-major `[nb][tokens]` activations.
///
/// # Safety
/// `out_tile_ptr` must be valid for writes at offsets `t * pitch + r` for `t < tokens` and `r < valid_rows <= 4`.
#[allow(clippy::too_many_arguments)]
#[inline]
#[cfg(test)]
pub(crate) unsafe fn tile4_gemm4_q80_family(
    tq: Tile4Quant,
    bias128: bool,
    tile: &[u8],
    act_bm: &[Q8_0ActivationBlock],
    nb: usize,
    tokens: usize,
    out_tile_ptr: *mut f32,
    pitch: usize,
    valid_rows: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels_x86::has_avx2_fma() {
        let vnni = std::arch::is_x86_feature_detected!("avxvnni");
        match (tq, vnni && (tq == Tile4Quant::Q5_0 || bias128)) {
            (Tile4Quant::Q5_0, true) => unsafe {
                tile4_gemm_q80_vnni::<true>(
                    tile,
                    act_bm,
                    nb,
                    tokens,
                    out_tile_ptr,
                    pitch,
                    valid_rows,
                )
            },
            (Tile4Quant::Q5_0, false) => unsafe {
                tile4_gemm_q80_avx2::<true>(
                    tile,
                    act_bm,
                    nb,
                    tokens,
                    out_tile_ptr,
                    pitch,
                    valid_rows,
                )
            },
            (Tile4Quant::Q8_0, true) => unsafe {
                tile4_gemm_q80_vnni::<false>(
                    tile,
                    act_bm,
                    nb,
                    tokens,
                    out_tile_ptr,
                    pitch,
                    valid_rows,
                )
            },
            (Tile4Quant::Q8_0, false) => unsafe {
                tile4_gemm_q80_avx2::<false>(
                    tile,
                    act_bm,
                    nb,
                    tokens,
                    out_tile_ptr,
                    pitch,
                    valid_rows,
                )
            },
            _ => unreachable!(),
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") && !bias128 {
        match tq {
            Tile4Quant::Q5_0 => unsafe {
                tile4_gemm_q80_dotprod::<true>(
                    tile,
                    act_bm,
                    nb,
                    tokens,
                    out_tile_ptr,
                    pitch,
                    valid_rows,
                )
            },
            Tile4Quant::Q8_0 => unsafe {
                tile4_gemm_q80_dotprod::<false>(
                    tile,
                    act_bm,
                    nb,
                    tokens,
                    out_tile_ptr,
                    pitch,
                    valid_rows,
                )
            },
            _ => unreachable!(),
        }
        return;
    }
    let mut act_single = vec![Q8_0ActivationBlock::default(); nb];
    for t in 0..tokens {
        for (b, slot) in act_single.iter_mut().enumerate() {
            *slot = act_bm[b * tokens + t];
        }
        let vals = tile4_dot_q80_family_scalar(tq, bias128, tile, &act_single, nb);
        for (r, &v) in vals.iter().enumerate().take(valid_rows) {
            unsafe { *out_tile_ptr.add(t * pitch + r) = v };
        }
    }
}

/// Compute `M=1` 4-row dot product for one `Tile4` K-quant tile (`x86_64`).
#[cfg(target_arch = "x86_64")]
#[inline]
#[cfg(test)]
pub(crate) fn tile4_dot4_k_x86(
    tq: Tile4Quant,
    tile: &[u8],
    act: &[MatrixBlock],
    nb: usize,
) -> [f32; 4] {
    if crate::kernels_x86::has_avx2_fma() {
        let vnni = std::arch::is_x86_feature_detected!("avxvnni");
        return match (tq, vnni) {
            (Tile4Quant::Q4K, true) => unsafe { tile4_gemv_k_vnni::<4>(tile, act, nb) },
            (Tile4Quant::Q4K, false) => unsafe { tile4_gemv_k_avx2::<4>(tile, act, nb) },
            (Tile4Quant::Q5K, true) => unsafe { tile4_gemv_k_vnni::<5>(tile, act, nb) },
            (Tile4Quant::Q5K, false) => unsafe { tile4_gemv_k_avx2::<5>(tile, act, nb) },
            (Tile4Quant::Q6K, true) => unsafe { tile4_gemv_k_vnni::<6>(tile, act, nb) },
            (Tile4Quant::Q6K, false) => unsafe { tile4_gemv_k_avx2::<6>(tile, act, nb) },
            _ => unreachable!(),
        };
    }
    [0.0; 4]
}

/// Compute `M>1` batched 4-row K-quant tile over block-major `MatrixBlock`s (`x86_64`).
///
/// # Safety
/// `out_tile_ptr` must be valid for writes at offsets `t * pitch + r` for `t < tokens` and `r < valid_rows <= 4`.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[inline]
#[cfg(test)]
pub(crate) unsafe fn tile4_gemm4_k_x86(
    tq: Tile4Quant,
    tile: &[u8],
    act_bm: &[MatrixBlock],
    nb: usize,
    tokens: usize,
    out_tile_ptr: *mut f32,
    pitch: usize,
    valid_rows: usize,
) {
    let vnni = std::arch::is_x86_feature_detected!("avxvnni");
    match (tq, vnni) {
        (Tile4Quant::Q4K, true) => unsafe {
            tile4_gemm_k_vnni::<4>(tile, act_bm, nb, tokens, out_tile_ptr, pitch, valid_rows)
        },
        (Tile4Quant::Q4K, false) => unsafe {
            tile4_gemm_k_avx2::<4>(tile, act_bm, nb, tokens, out_tile_ptr, pitch, valid_rows)
        },
        (Tile4Quant::Q5K, true) => unsafe {
            tile4_gemm_k_vnni::<5>(tile, act_bm, nb, tokens, out_tile_ptr, pitch, valid_rows)
        },
        (Tile4Quant::Q5K, false) => unsafe {
            tile4_gemm_k_avx2::<5>(tile, act_bm, nb, tokens, out_tile_ptr, pitch, valid_rows)
        },
        (Tile4Quant::Q6K, true) => unsafe {
            tile4_gemm_k_vnni::<6>(tile, act_bm, nb, tokens, out_tile_ptr, pitch, valid_rows)
        },
        (Tile4Quant::Q6K, false) => unsafe {
            tile4_gemm_k_avx2::<6>(tile, act_bm, nb, tokens, out_tile_ptr, pitch, valid_rows)
        },
        _ => unreachable!(),
    }
}

/// Compute `M=1` 4-row dot product for one `Tile4` K-quant tile (ARM64 / portable).
#[inline]
pub fn tile4_dot4_k(
    tq: Tile4Quant,
    tile: &[u8],
    act: &[Q8_KActivationBlock],
    nb: usize,
) -> [f32; 4] {
    assert!(matches!(
        tq,
        Tile4Quant::Q4K | Tile4Quant::Q5K | Tile4Quant::Q6K
    ));
    assert!(nb <= act.len() && nb <= tile.len() / tq.tile_block_bytes());

    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        return match tq {
            Tile4Quant::Q4K => unsafe { tile4_gemv_k_dotprod::<4>(tile, act, nb) },
            Tile4Quant::Q5K => unsafe { tile4_gemv_k_dotprod::<5>(tile, act, nb) },
            Tile4Quant::Q6K => unsafe { tile4_gemv_k_dotprod::<6>(tile, act, nb) },
            _ => unreachable!(),
        };
    }
    tile4_dot_k_scalar(tq, tile, act, nb)
}

/// Compute `M>1` batched 4-row K-quant tile over block-major `[nb][tokens]` `Q8_K` activations (ARM64 / portable).
///
/// # Safety
/// `out_tile_ptr` must be valid for writes at offsets `t * pitch + r` for `t < tokens` and `r < valid_rows <= 4`.
#[allow(clippy::too_many_arguments)]
#[inline]
#[cfg(all(test, not(target_arch = "x86_64")))]
pub(crate) unsafe fn tile4_gemm4_k_bm(
    tq: Tile4Quant,
    tile: &[u8],
    act_bm: &[Q8_KActivationBlock],
    nb: usize,
    tokens: usize,
    out_tile_ptr: *mut f32,
    pitch: usize,
    valid_rows: usize,
) {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        match tq {
            Tile4Quant::Q4K => unsafe {
                tile4_gemm_k_dotprod::<4>(tile, act_bm, nb, tokens, out_tile_ptr, pitch, valid_rows)
            },
            Tile4Quant::Q5K => unsafe {
                tile4_gemm_k_dotprod::<5>(tile, act_bm, nb, tokens, out_tile_ptr, pitch, valid_rows)
            },
            Tile4Quant::Q6K => unsafe {
                tile4_gemm_k_dotprod::<6>(tile, act_bm, nb, tokens, out_tile_ptr, pitch, valid_rows)
            },
            _ => unreachable!(),
        }
        return;
    }
    let mut act_single = vec![Q8_KActivationBlock::default(); nb];
    for t in 0..tokens {
        for (b, slot) in act_single.iter_mut().enumerate() {
            *slot = act_bm[b * tokens + t];
        }
        let vals = tile4_dot_k_scalar(tq, tile, &act_single, nb);
        for (r, &v) in vals.iter().enumerate().take(valid_rows) {
            unsafe { *out_tile_ptr.add(t * pitch + r) = v };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{
        f16_to_f32, f32_to_f16, quantize_row_q8_0_into, quantize_row_q8_k_into,
        quantize_row_to_gguf_q4_k, quantize_row_to_gguf_q5_k, quantize_row_to_gguf_q6_k,
        quantize_row_to_gguf_q8_0, quantized_gemm_batch_shared, ActivationScratch, FusedProjection,
    };

    fn quantize_row_to_gguf_q5_0(src: &[f32]) -> Vec<u8> {
        let nb = src.len() / 32;
        let mut out = Vec::with_capacity(nb * 22);
        for blk in src.as_chunks::<32>().0 {
            let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = amax / 15.0;
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            let d_bits = f32_to_f16(d);
            let d_rec = f16_to_f32(d_bits);
            let inv_rec = if d_rec > 0.0 { 1.0 / d_rec } else { inv_d };
            out.extend_from_slice(&d_bits.to_le_bytes());
            let mut qh: u32 = 0;
            let mut qs = [0u8; 16];
            for j in 0..16 {
                let q0 = ((blk[j] * inv_rec).round() as i32 + 16).clamp(0, 31) as u32;
                let q1 = ((blk[j + 16] * inv_rec).round() as i32 + 16).clamp(0, 31) as u32;
                qs[j] = ((q0 & 0x0F) | ((q1 & 0x0F) << 4)) as u8;
                qh |= ((q0 >> 4) & 1) << j;
                qh |= ((q1 >> 4) & 1) << (j + 16);
            }
            out.extend_from_slice(&qh.to_le_bytes());
            out.extend_from_slice(&qs);
        }
        out
    }

    #[test]
    fn tile4_matches_raw_across_all_quants_and_batches() {
        const COLS: usize = 512;
        const ROWS: usize = 31; // Deliberately non-multiple-of-4 to verify partial tail tiles
        let weights_f32: Vec<f32> = (0..ROWS * COLS)
            .map(|i| (((i * 37 + i / 11) % 251) as f32 - 125.0) * 0.017)
            .collect();
        let act_f32: Vec<f32> = (0..65 * COLS)
            .map(|i| (((i * 53 + 7) % 199) as f32 - 99.0) * 0.023)
            .collect();

        type EncFn = fn(&[f32]) -> Vec<u8>;
        for (quant, enc) in [
            (QuantType::Q8_0, quantize_row_to_gguf_q8_0 as EncFn),
            (QuantType::Q5_0, quantize_row_to_gguf_q5_0 as EncFn),
            (QuantType::Q4_K, quantize_row_to_gguf_q4_k as EncFn),
            (QuantType::Q5_K, quantize_row_to_gguf_q5_k as EncFn),
            (QuantType::Q6_K, quantize_row_to_gguf_q6_k as EncFn),
        ] {
            let mut raw = Vec::new();
            for r in 0..ROWS {
                raw.extend_from_slice(&enc(&weights_f32[r * COLS..(r + 1) * COLS]));
            }
            let tile4 = Tile4Weight::from_raw(quant, &raw, ROWS, COLS, None, None)
                .expect("tile4 repack should succeed");
            let tile_bytes = tile4.tile_bytes;
            let bytes = tile4.as_bytes();
            let nb = tile4.nb;
            let n_tiles = ROWS.div_ceil(4);
            let mut scratch = ActivationScratch::new(65, COLS);

            for m_rows in [1usize, 2, 3, 4, 5, 13, 65] {
                let mut ref_out = vec![0.0f32; m_rows * ROWS];
                let mut fused = [FusedProjection {
                    quant,
                    weights_raw: &raw,
                    packed_payload: None,
                    packed_stride: 0,
                    rows: ROWS,
                    out_m: &mut ref_out,
                }];
                quantized_gemm_batch_shared(
                    &act_f32[..m_rows * COLS],
                    COLS,
                    m_rows,
                    &mut fused,
                    &mut scratch,
                    None,
                    None,
                )
                .unwrap();

                let mut got_out = vec![0.0f32; m_rows * ROWS];
                if matches!(quant, QuantType::Q8_0 | QuantType::Q5_0) {
                    let mut act = vec![Q8_0ActivationBlock::default(); m_rows * nb];
                    for m in 0..m_rows {
                        quantize_row_q8_0_into(
                            &act_f32[m * COLS..(m + 1) * COLS],
                            &mut act[m * nb..(m + 1) * nb],
                        );
                    }
                    if m_rows == 1 {
                        for t in 0..n_tiles {
                            let tile = &bytes[t * tile_bytes..(t + 1) * tile_bytes];
                            let sc_vals = tile4_dot_q80_family_scalar(
                                tile4.tile_quant,
                                tile4.bias128,
                                tile,
                                &act,
                                nb,
                            );
                            let vals = tile4_dot4_q80_family(
                                tile4.tile_quant,
                                tile4.bias128,
                                tile,
                                &act,
                                nb,
                            );
                            let valid = (ROWS - t * 4).min(4);
                            for k in 0..valid {
                                assert!(
                                    (vals[k] - sc_vals[k]).abs() < 1e-3,
                                    "{:?} M=1 scalar vs simd row {} got={} sc={}",
                                    quant,
                                    t * 4 + k,
                                    vals[k],
                                    sc_vals[k]
                                );
                                got_out[t * 4 + k] = vals[k];
                            }
                        }
                    } else {
                        let mut act_bm = Vec::with_capacity(m_rows * nb);
                        for b in 0..nb {
                            for m in 0..m_rows {
                                act_bm.push(act[m * nb + b]);
                            }
                        }
                        for t in 0..n_tiles {
                            let tile = &bytes[t * tile_bytes..(t + 1) * tile_bytes];
                            let valid = (ROWS - t * 4).min(4);
                            unsafe {
                                tile4_gemm4_q80_family(
                                    tile4.tile_quant,
                                    tile4.bias128,
                                    tile,
                                    &act_bm,
                                    nb,
                                    m_rows,
                                    got_out.as_mut_ptr().add(t * 4),
                                    ROWS,
                                    valid,
                                );
                            }
                        }
                    }
                } else {
                    let mut act = vec![Q8_KActivationBlock::default(); m_rows * nb];
                    for m in 0..m_rows {
                        quantize_row_q8_k_into(
                            &act_f32[m * COLS..(m + 1) * COLS],
                            &mut act[m * nb..(m + 1) * nb],
                        );
                    }
                    #[cfg(target_arch = "x86_64")]
                    {
                        let mut mat_bm = Vec::with_capacity(m_rows * nb);
                        if m_rows == 1 {
                            mat_bm.extend(act.iter().map(MatrixBlock::from));
                            for t in 0..n_tiles {
                                let tile = &bytes[t * tile_bytes..(t + 1) * tile_bytes];
                                let sc_vals = tile4_dot_k_scalar(tile4.tile_quant, tile, &act, nb);
                                let vals = tile4_dot4_k_x86(tile4.tile_quant, tile, &mat_bm, nb);
                                let valid = (ROWS - t * 4).min(4);
                                for k in 0..valid {
                                    assert!(
                                        (vals[k] - sc_vals[k]).abs() < 5e-3,
                                        "{:?} x86 M=1 got={} sc={}",
                                        quant,
                                        vals[k],
                                        sc_vals[k]
                                    );
                                    got_out[t * 4 + k] = vals[k];
                                }
                            }
                        } else {
                            for b in 0..nb {
                                for m in 0..m_rows {
                                    mat_bm.push(MatrixBlock::from(&act[m * nb + b]));
                                }
                            }
                            for t in 0..n_tiles {
                                let tile = &bytes[t * tile_bytes..(t + 1) * tile_bytes];
                                let valid = (ROWS - t * 4).min(4);
                                unsafe {
                                    tile4_gemm4_k_x86(
                                        tile4.tile_quant,
                                        tile,
                                        &mat_bm,
                                        nb,
                                        m_rows,
                                        got_out.as_mut_ptr().add(t * 4),
                                        ROWS,
                                        valid,
                                    );
                                }
                            }
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        if m_rows == 1 {
                            for t in 0..n_tiles {
                                let tile = &bytes[t * tile_bytes..(t + 1) * tile_bytes];
                                let sc_vals = tile4_dot_k_scalar(tile4.tile_quant, tile, &act, nb);
                                let vals = tile4_dot4_k(tile4.tile_quant, tile, &act, nb);
                                let valid = (ROWS - t * 4).min(4);
                                for k in 0..valid {
                                    assert!(
                                        (vals[k] - sc_vals[k]).abs() < 5e-3,
                                        "{:?} ARM M=1 got={} sc={}",
                                        quant,
                                        vals[k],
                                        sc_vals[k]
                                    );
                                    got_out[t * 4 + k] = vals[k];
                                }
                            }
                        } else {
                            let mut act_bm = Vec::with_capacity(m_rows * nb);
                            for b in 0..nb {
                                for m in 0..m_rows {
                                    act_bm.push(act[m * nb + b]);
                                }
                            }
                            for t in 0..n_tiles {
                                let tile = &bytes[t * tile_bytes..(t + 1) * tile_bytes];
                                let valid = (ROWS - t * 4).min(4);
                                unsafe {
                                    tile4_gemm4_k_bm(
                                        tile4.tile_quant,
                                        tile,
                                        &act_bm,
                                        nb,
                                        m_rows,
                                        got_out.as_mut_ptr().add(t * 4),
                                        ROWS,
                                        valid,
                                    );
                                }
                            }
                        }
                    }
                }

                for i in 0..m_rows * ROWS {
                    let err = (got_out[i] - ref_out[i]).abs();
                    assert!(
                        err < 2e-2,
                        "{:?} m={m_rows} idx={i}: got={} ref={} err={err}",
                        quant,
                        got_out[i],
                        ref_out[i]
                    );
                }
            }
        }
    }
}
