//! Optional DOTPROD decode layout. The GGUF mapping remains the source for
//! prefill, partial rows, unsupported devices and requests with a small budget.
use super::*;

pub(crate) struct Stripes {
    rows: usize,
    blocks: usize,
    data: Payload,
}
enum Payload {
    Q5(Vec<[u8; Q5_STRIPE]>),
    Q6(Vec<[u8; Q6_STRIPE]>),
}

impl Stripes {
    pub(crate) fn prepare(
        quant: QuantType,
        raw: &[u8],
        rows: usize,
        cols: usize,
        limit: usize,
    ) -> Option<Self> {
        if rows == 0 || !rows.is_multiple_of(4) || cols == 0 || !cols.is_multiple_of(256) {
            return None;
        }
        let blocks = cols / 256;
        let len = (rows / 4).checked_mul(blocks)?;
        let data = match quant {
            QuantType::Q5_K => Payload::Q5(pack(raw, 176, len, blocks, limit, stripe_q5)?),
            QuantType::Q6_K => Payload::Q6(pack(raw, 210, len, blocks, limit, stripe_q6)?),
            _ => return None,
        };
        Some(Self { rows, blocks, data })
    }
    pub(crate) fn bytes(&self) -> usize {
        match &self.data {
            Payload::Q5(v) => v.len() * Q5_STRIPE,
            Payload::Q6(v) => v.len() * Q6_STRIPE,
        }
    }
}

fn pack<const N: usize>(
    raw: &[u8],
    bytes: usize,
    len: usize,
    blocks: usize,
    limit: usize,
    encode: fn([&[u8]; 4], &mut [u8; N]),
) -> Option<Vec<[u8; N]>> {
    if len.checked_mul(N)? > limit || len.checked_mul(4)?.checked_mul(bytes)? != raw.len() {
        return None;
    }
    let stride = blocks * bytes;
    let mut result = Vec::new();
    result.try_reserve_exact(len).ok()?;
    for rows in raw.chunks_exact(4 * stride) {
        for b in 0..blocks {
            let mut tile = [0u8; N];
            let slices = std::array::from_fn(|r| &rows[r * stride + b * bytes..][..bytes]);
            encode(slices, &mut tile);
            result.push(tile);
        }
    }
    Some(result)
}

// Only raw two-core K-quant decode uses this reduction order. Do not route
// general GEMM, packed sidecars, or cooldown worker pools through it.
pub(crate) fn project<const N: usize>(
    mats: [&Stripes; N],
    input: &[f32],
    outputs: &mut [&mut [f32]],
    scratch: &mut ActivationScratch,
    pool: Option<&ClusterPool>,
) -> bool {
    let Some(pool) = pool.filter(|p| p.narrow_k_quant_decode) else {
        return false;
    };
    if N == 0 || outputs.len() != N || !std::arch::is_aarch64_feature_detected!("dotprod") {
        return false;
    }
    let rows = mats[0].rows;
    let blocks = mats[0].blocks;
    if input.len() < blocks * 256
        || mats
            .iter()
            .zip(outputs.iter())
            .any(|(m, o)| m.rows != rows || m.blocks != blocks || o.len() < rows)
    {
        return false;
    }
    let ptrs: [usize; N] = std::array::from_fn(|i| outputs[i].as_mut_ptr() as usize);
    let q5 = mats.iter().any(|m| matches!(m.data, Payload::Q5(_)));
    let q6 = mats.iter().any(|m| matches!(m.data, Payload::Q6(_)));
    let quantize = crate::stage_profile::guard(crate::stage_profile::Stage::Q8Quant);
    let input = &input[..blocks * 256];
    if q6 {
        scratch
            .q8_k
            .resize_with(blocks, Q8_KActivationBlock::default);
        quantize_row_q8_k_into(input, &mut scratch.q8_k);
    }
    if q5 {
        prepare_q5(input, &mut scratch.q5_decode);
    }
    drop(quantize);
    crate::stage_profile::record_workers_meta(pool.worker_count());
    let act5 = &scratch.q5_decode;
    let act6 = &scratch.q8_k;
    pool.execute_weighted(rows / 4, &[], |_, range| {
        let _worker = crate::stage_profile::guard(crate::stage_profile::Stage::GemmWorkerCpu);
        // The synchronous pool assigns disjoint whole four-row tiles. Every
        // pointer comes from an exclusive output with at least rows entries.
        for (mat, ptr) in mats.iter().zip(ptrs) {
            let dst = unsafe {
                std::slice::from_raw_parts_mut((ptr as *mut [f32; 4]).add(range.start), range.len())
            };
            let src = range.start * blocks..range.end * blocks;
            match &mat.data {
                Payload::Q5(v) => {
                    for (w, out) in v[src].chunks_exact(blocks).zip(dst) {
                        *out = unsafe { stripe_dot_q5(w, act5) };
                    }
                }
                Payload::Q6(v) => {
                    for (w, out) in v[src].chunks_exact(blocks).zip(dst) {
                        *out = unsafe { stripe_dot_q6(w, act6) };
                    }
                }
            }
        }
    });
    true
}

// A tile holds four Q5_K rows for one 256-column block. Consecutive
// four-byte words feed the four independent output lanes of SDOT.
const Q5_STRIPE: usize = 720;

// Transpose four 32-bit words per lane with one interleaved store. The
// upper half contributes three bits to each byte and a two-bit remainder.
// This is only a layout conversion. No scale or dot-product rounding changes.
fn stripe_q5(rows: [&[u8]; 4], dst: &mut [u8; Q5_STRIPE]) {
    use core::arch::aarch64::*;
    assert!(rows.iter().all(|r| r.len() == 176));
    for (lane, row) in rows.iter().enumerate() {
        dst[lane * 2..lane * 2 + 2].copy_from_slice(&row[..2]);
        dst[8 + lane * 2..10 + lane * 2].copy_from_slice(&row[2..4]);
    }
    // SAFETY: AArch64 NEON, 176-byte validated source blocks. Each group
    // reads 32 bytes of high bits at 16, then 32 bytes at 48..=144.
    // The interleaved store and remainders fill exactly 80 bytes per group.
    unsafe {
        let shift = vld1q_s32([0, 2, 4, 6].as_ptr());
        for g in 0..8 {
            let src = 48 + (g / 2) * 32;
            let base = 80 + g * 80;
            let bit = vdupq_n_s8(-(g as i8));
            let mut words = [vdupq_n_u32(0); 4];
            for (lane, row) in rows.iter().enumerate() {
                let (sc, mn) = get_scale_min_k4(g, &row[4..16]);
                dst[16 + g * 4 + lane] = sc;
                dst[48 + g * 4 + lane] = mn;
                let unpack = |off| {
                    let q = vld1q_u8(row.as_ptr().add(src + off));
                    let h = vld1q_u8(row.as_ptr().add(16 + off));
                    let low = if g % 2 == 0 {
                        vandq_u8(q, vdupq_n_u8(15))
                    } else {
                        vshrq_n_u8::<4>(q)
                    };
                    let high = vandq_u8(vshlq_u8(h, bit), vdupq_n_u8(1));
                    vorrq_u8(low, vshlq_n_u8::<4>(high))
                };
                let upper = unpack(16usize);
                words[lane] = vreinterpretq_u32_u8(vorrq_u8(unpack(0), vshlq_n_u8::<5>(upper)));
                let rem = vreinterpretq_u32_u8(vshrq_n_u8::<3>(upper));
                let hi = vaddvq_u32(vshlq_u32(rem, shift));
                let pos = base + 64 + lane * 4;
                dst[pos..pos + 4].copy_from_slice(&hi.to_le_bytes());
            }
            vst4q_u32(
                dst.as_mut_ptr().add(base).cast(),
                uint32x4x4_t(words[0], words[1], words[2], words[3]),
            );
        }
    }
}

#[cfg(test)]
fn stripe_q5_reference(rows: [&[u8]; 4], dst: &mut [u8; Q5_STRIPE]) {
    for (lane, row) in rows.iter().enumerate() {
        dst[lane * 2..lane * 2 + 2].copy_from_slice(&row[..2]);
        dst[8 + lane * 2..10 + lane * 2].copy_from_slice(&row[2..4]);
        let read = |pos: usize| u32::from_le_bytes(row[pos..pos + 4].try_into().unwrap());
        for group in 0..8 {
            let (sc, mn) = get_scale_min_k4(group, &row[4..16]);
            dst[16 + group * 4 + lane] = sc;
            dst[48 + group * 4 + lane] = mn;
            let value = |word: usize| {
                let q = read(48 + (group / 2) * 32 + word * 4);
                let high = read(16 + word * 4);
                ((q >> (4 * (group % 2))) & 0x0f0f0f0f) | (((high >> group) & 0x01010101) << 4)
            };
            let base = 80 + group * 80 + lane * 4;
            let mut hi = 0;
            for j in 0..4 {
                let upper = value(j + 4);
                let bits = value(j) | ((upper & 0x07070707) << 5);
                hi |= ((upper >> 3) & 0x03030303) << (2 * j);
                dst[base + 16 * j..base + 16 * j + 4].copy_from_slice(&bits.to_le_bytes());
            }
            dst[base + 64..base + 68].copy_from_slice(&hi.to_le_bytes());
        }
    }
}

#[target_feature(enable = "dotprod")]
unsafe fn stripe_dot_q5(weights: &[[u8; Q5_STRIPE]], act: &[Q5DecodeBlock]) -> [f32; 4] {
    use core::arch::aarch64::*;
    let mut y = vdupq_n_f32(0.0);
    let z = vdupq_n_s32(0);
    let mask = vdupq_n_u8(31);
    for (i, (w, a)) in weights.iter().zip(act).enumerate() {
        let p = w.as_ptr();
        let d: float32x4_t;
        let dm: float32x4_t;
        let fp16 = vld1q_u16(p.cast());
        core::arch::asm!(
            "fcvtl {d:v}.4s, {h:v}.4h",
            "fcvtl2 {m:v}.4s, {h:v}.8h",
            d=out(vreg) d, m=out(vreg) dm, h=in(vreg) fp16, options(pure, nomem, nostack)
        );
        let scale = vmulq_n_f32(d, a.d);
        let mut offset = z;
        let dot = |g: usize| {
            let base = p.add(80 + g * 80);
            let ptr = a.qs.as_ptr().add(32 * g);
            let x = vld1q_s8(ptr);
            let xx = vld1q_s8(ptr.add(16));
            let q0 = vld1q_u8(base);
            let q1 = vld1q_u8(base.add(16));
            let q2 = vld1q_u8(base.add(32));
            let q3 = vld1q_u8(base.add(48));
            let h = vld1q_u8(base.add(64));
            let lo = |q| vreinterpretq_s8_u8(vandq_u8(q, mask));
            let mut s0 = vdotq_laneq_s32::<0>(z, lo(q0), x);
            let mut s1 = vdotq_laneq_s32::<1>(z, lo(q1), x);
            s0 = vdotq_laneq_s32::<2>(s0, lo(q2), x);
            s1 = vdotq_laneq_s32::<3>(s1, lo(q3), x);
            s0 = vdotq_laneq_s32::<0>(s0, lo(vsriq_n_u8::<5>(vshlq_n_u8::<3>(h), q0)), xx);
            s1 = vdotq_laneq_s32::<1>(s1, lo(vsriq_n_u8::<5>(vshlq_n_u8::<1>(h), q1)), xx);
            s0 = vdotq_laneq_s32::<2>(s0, lo(vsriq_n_u8::<5>(vshrq_n_u8::<1>(h), q2)), xx);
            s1 = vdotq_laneq_s32::<3>(s1, lo(vsriq_n_u8::<5>(vshrq_n_u8::<3>(h), q3)), xx);
            vaddq_s32(s0, s1)
        };
        for j in 0..4 {
            if let Some(future) = weights.get(i + 1) {
                // One hint per 64-byte interval, including the tail.
                let next = future.as_ptr().add(j * 192);
                prefetch_l1(next);
                prefetch_l1(next.add(64));
                prefetch_l1(next.add(128));
            }
            let s = vmovl_u8(vld1_u8(p.add(16 + j * 8)));
            let m = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p.add(48 + j * 8))));
            offset = vmlal_n_s16(offset, vget_low_s16(m), a.sums[2 * j]);
            offset = vmlal_n_s16(offset, vget_high_s16(m), a.sums[2 * j + 1]);
            let v = vmulq_s32(
                dot(2 * j),
                vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s))),
            );
            let pair = vmlaq_s32(v, dot(2 * j + 1), vreinterpretq_s32_u32(vmovl_high_u16(s)));
            y = vfmaq_f32(y, scale, vcvtq_f32_s32(pair));
        }
        y = vfmsq_f32(y, vmulq_n_f32(dm, a.d), vcvtq_f32_s32(offset));
    }
    let mut out = [0.; 4];
    vst1q_f32(out.as_mut_ptr(), y);
    out
}

const Q6_STRIPE: usize = 848;

// Two low-six-bit words leave two bits each for the remaining
// words, whose upper four bits share the last byte.
fn stripe_q6(rows: [&[u8]; 4], dst: &mut [u8; Q6_STRIPE]) {
    for (lane, row) in rows.iter().enumerate() {
        let d = f16_to_f32(read_u16(&row[208..]));
        dst[lane * 4..lane * 4 + 4].copy_from_slice(&d.to_le_bytes());
        let read = |pos: usize| u32::from_le_bytes(row[pos..pos + 4].try_into().unwrap());
        for g in 0..16 {
            dst[16 + 4 * g + lane] = row[192 + g];
            let half = g / 8;
            let index = g % 8 / 2;
            let val = |k: usize| {
                let off = 16 * (g % 2) + 4 * k;
                let lo = read(half * 64 + (index % 2) * 32 + off);
                let hi = read(128 + half * 32 + off);
                ((lo >> (4 * (index / 2))) & 0x0f0f0f0f) | (((hi >> (index * 2)) & 0x03030303) << 4)
            };
            let v2 = val(2);
            let v3 = val(3);
            let words = [
                val(0) | ((v2 & 0x03030303) << 6),
                val(1) | ((v3 & 0x03030303) << 6),
                ((v2 >> 2) & 0x0f0f0f0f) | ((v3 & 0x3c3c3c3c) << 2),
            ];
            for (k, v) in words.into_iter().enumerate() {
                let pos = 80 + g * 48 + k * 16 + 4 * lane;
                dst[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
    }
}

#[target_feature(enable = "dotprod")]
unsafe fn stripe_dot_q6(weights: &[[u8; Q6_STRIPE]], act: &[Q8_KActivationBlock]) -> [f32; 4] {
    use core::arch::aarch64::*;
    let mut y = vdupq_n_f32(0.);
    let z = vdupq_n_s32(0);
    let mask = vdupq_n_u8(63);
    for (i, (w, a)) in weights.iter().zip(act).enumerate() {
        let p = w.as_ptr();
        let d = vmulq_n_f32(vld1q_f32(p.cast()), a.d);
        let mut total = z;
        for pair in 0..8 {
            if let Some(next) = weights.get(i + 1) {
                prefetch_l1(next.as_ptr().add(pair * 96));
            }
            let dot = |g: usize| {
                let base = p.add(80 + 48 * g);
                let x = vld1q_s8(a.qs.as_ptr().add(16 * g));
                let q0 = vld1q_u8(base);
                let q1 = vld1q_u8(base.add(16));
                let h = vld1q_u8(base.add(32));
                let lo = |q| vreinterpretq_s8_u8(vandq_u8(q, mask));
                let mut s0 = vdotq_laneq_s32::<0>(z, lo(q0), x);
                let mut s1 = vdotq_laneq_s32::<1>(z, lo(q1), x);
                s0 = vdotq_laneq_s32::<2>(s0, lo(vsriq_n_u8::<6>(vshlq_n_u8::<2>(h), q0)), x);
                s1 = vdotq_laneq_s32::<3>(s1, lo(vsriq_n_u8::<6>(vshrq_n_u8::<2>(h), q1)), x);
                vsubq_s32(vaddq_s32(s0, s1), vdupq_n_s32(a.bsums[g] << 5))
            };
            let sc = vmovl_s8(vld1_s8(p.add(16 + pair * 8).cast()));
            total = vmlaq_s32(total, dot(pair * 2), vmovl_s16(vget_low_s16(sc)));
            total = vmlaq_s32(total, dot(pair * 2 + 1), vmovl_high_s16(sc));
        }
        // Keep block rounding identical to single-row decode.
        y = vaddq_f32(y, vmulq_f32(d, vcvtq_f32_s32(total)));
    }
    let mut out = [0.; 4];
    vst1q_f32(out.as_mut_ptr(), y);
    out
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neon_packing_matches_every_byte_of_q5_reference() {
        let mut state = 1u32;
        for round in 0..96 {
            let mut raw = [[0u8; 176]; 4];
            for byte in raw.iter_mut().flatten() {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                *byte = match round {
                    0 => 0,
                    1 => 255,
                    2..=9 => 1 << (round - 2),
                    _ => (state >> 24) as u8,
                };
            }
            let lanes = raw.each_ref().map(|r| r.as_slice());
            let mut got = [0; Q5_STRIPE];
            let mut expected = [0; Q5_STRIPE];
            stripe_q5(lanes, &mut got);
            stripe_q5_reference(lanes, &mut expected);
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn stripe_geometry_respects_budget_and_truncation() {
        for (quant, bs, n) in [
            (QuantType::Q5_K, 176, Q5_STRIPE),
            (QuantType::Q6_K, 210, Q6_STRIPE),
        ] {
            let src = vec![0; 4 * bs];
            assert!(Stripes::prepare(quant, &src, 4, 256, n - 1).is_none());
            assert!(Stripes::prepare(quant, &src[1..], 4, 256, n).is_none());
            assert!(Stripes::prepare(quant, &src, 4, 255, n).is_none());
            assert!(Stripes::prepare(quant, &src, 3, 256, n).is_none());
            assert!(Stripes::prepare(quant, &src, usize::MAX - 3, 512, n).is_none());
            assert_eq!(Stripes::prepare(quant, &src, 4, 256, n).unwrap().bytes(), n);
        }
    }

    #[test]
    fn stripes_match_raw_arm_decode_across_groups_and_workers() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let mut pool = ClusterPool::new(&[0, 1]);
        pool.narrow_k_quant_decode = true;
        let mut scratch = ActivationScratch::default();
        let mut seed = 12345u32;
        let mut value = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 16) as f32 - 32768.) / 8192.
        };
        for cols in [256, 1536, 8960] {
            let rows = 12;
            let sample: Vec<_> = (0..cols).map(|_| value()).collect();
            for quant in [QuantType::Q5_K, QuantType::Q6_K] {
                let encode = if quant == QuantType::Q5_K {
                    quantize_row_to_gguf_q5_k
                } else {
                    quantize_row_to_gguf_q6_k
                };
                let weights: Vec<_> = (0..rows * cols / 256)
                    .flat_map(|_| encode(&std::array::from_fn::<_, 256, _>(|_| value())))
                    .collect();
                let packed = Stripes::prepare(quant, &weights, rows, cols, usize::MAX).unwrap();
                let mut expected = vec![0.; rows];
                let mut gate = vec![0.; rows];
                let mut up = vec![0.; rows];
                for input in [&sample, &vec![0.; cols]] {
                    quantized_gemv(
                        quant,
                        &weights,
                        rows,
                        cols,
                        input,
                        &mut expected,
                        Some(&pool),
                        None,
                    )
                    .unwrap();
                    assert!(project(
                        [&packed, &packed],
                        input,
                        &mut [&mut gate, &mut up],
                        &mut scratch,
                        Some(&pool)
                    ));
                    assert_eq!(expected, gate);
                    assert_eq!(expected, up);
                    assert!(!project(
                        [&packed],
                        input,
                        &mut [&mut up[1..]],
                        &mut scratch,
                        Some(&pool)
                    ));
                }
            }
        }
    }
}
