//! Optional DOTPROD decode layout. The GGUF mapping remains the source for
//! prefill, partial rows, unsupported devices and requests with a small budget.
use super::*;

pub(crate) struct Stripes {
    rows: usize,
    blocks: usize,
    data: Payload,
}

#[derive(Clone, Copy)]
pub(crate) enum StripesRef<'a> {
    Q5 {
        tiles: &'a [[u8; Q5_STRIPE]],
        rows: usize,
        blocks: usize,
    },
    Q6 {
        tiles: &'a [[u8; Q6_STRIPE]],
        rows: usize,
        blocks: usize,
    },
}

enum Payload {
    Q5(Vec<[u8; Q5_STRIPE]>),
    Q6(Vec<[u8; Q6_STRIPE]>),
}

impl Stripes {
    pub(crate) fn as_ref(&self) -> StripesRef<'_> {
        match &self.data {
            Payload::Q5(tiles) => StripesRef::Q5 {
                tiles,
                rows: self.rows,
                blocks: self.blocks,
            },
            Payload::Q6(tiles) => StripesRef::Q6 {
                tiles,
                rows: self.rows,
                blocks: self.blocks,
            },
        }
    }
}

impl<'a> StripesRef<'a> {
    pub(crate) fn rows(self) -> usize {
        match self {
            Self::Q5 { rows, .. } | Self::Q6 { rows, .. } => rows,
        }
    }

    pub(crate) fn blocks(self) -> usize {
        match self {
            Self::Q5 { blocks, .. } | Self::Q6 { blocks, .. } => blocks,
        }
    }

    pub(crate) fn from_q5_bytes(bytes: &'a [u8], rows: usize, cols: usize) -> Option<Self> {
        if rows == 0 || !rows.is_multiple_of(4) || cols == 0 || !cols.is_multiple_of(256) {
            return None;
        }
        let blocks = cols / 256;
        let tile_count = (rows / 4).checked_mul(blocks)?;
        let expected_bytes = tile_count.checked_mul(Q5_STRIPE)?;
        if bytes.len() != expected_bytes {
            return None;
        }
        let (tiles, _) = bytes.as_chunks::<Q5_STRIPE>();
        Some(Self::Q5 {
            tiles,
            rows,
            blocks,
        })
    }

    pub(crate) fn from_q6_bytes(bytes: &'a [u8], rows: usize, cols: usize) -> Option<Self> {
        if rows == 0 || !rows.is_multiple_of(4) || cols == 0 || !cols.is_multiple_of(256) {
            return None;
        }
        let blocks = cols / 256;
        let tile_count = (rows / 4).checked_mul(blocks)?;
        let expected_bytes = tile_count.checked_mul(Q6_STRIPE)?;
        if bytes.len() != expected_bytes {
            return None;
        }
        let (tiles, _) = bytes.as_chunks::<Q6_STRIPE>();
        Some(Self::Q6 {
            tiles,
            rows,
            blocks,
        })
    }
}

pub(crate) fn gemv_stripes_ref(
    mat: StripesRef<'_>,
    input: &[f32],
    output: &mut [f32],
    pool: Option<&ClusterPool>,
) -> bool {
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return false;
    }
    let rows = mat.rows();
    let blocks = mat.blocks();
    if rows == 0 || !rows.is_multiple_of(4) || input.len() < blocks * 256 || output.len() < rows {
        return false;
    }
    let mut scratch = ActivationScratch::default();
    let q5 = matches!(mat, StripesRef::Q5 { .. });
    if q5 {
        prepare_k_decode::<true>(&input[..blocks * 256], &mut scratch.k_decode);
    } else {
        prepare_k_decode::<false>(&input[..blocks * 256], &mut scratch.k_decode);
    }
    let act = &scratch.k_decode[..blocks];
    let ptr = output.as_mut_ptr() as usize;
    let run_range = |range: std::ops::Range<usize>| {
        let dst = unsafe {
            std::slice::from_raw_parts_mut((ptr as *mut [f32; 4]).add(range.start), range.len())
        };
        let src = range.start * blocks..range.end * blocks;
        unsafe {
            match mat {
                StripesRef::Q5 { tiles, .. } => stripe_dot_q5(&tiles[src], act, dst),
                StripesRef::Q6 { tiles, .. } => stripe_dot_q6(&tiles[src], act, dst),
            }
        }
    };
    if let Some(p) = pool {
        if p.worker_count() > 2 {
            p.execute_dynamic_aligned(rows / 4, 4, |_, range| run_range(range));
        } else {
            p.execute_weighted(rows / 4, &[], |_, range| run_range(range));
        }
    } else {
        run_range(0..rows / 4);
    }
    true
}

impl Stripes {
    pub(crate) fn prepare(
        quant: QuantType,
        raw: &[u8],
        rows: usize,
        cols: usize,
        limit: usize,
        pool: Option<&ClusterPool>,
    ) -> Option<Self> {
        if rows == 0 || !rows.is_multiple_of(4) || cols == 0 || !cols.is_multiple_of(256) {
            return None;
        }
        let blocks = cols / 256;
        let len = (rows / 4).checked_mul(blocks)?;
        let data = match quant {
            QuantType::Q5_K => Payload::Q5(pack(raw, 176, len, blocks, limit, stripe_q5, pool)?),
            QuantType::Q6_K => Payload::Q6(pack(raw, 210, len, blocks, limit, stripe_q6, pool)?),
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
    pool: Option<&ClusterPool>,
) -> Option<Vec<[u8; N]>> {
    if len.checked_mul(N)? > limit || len.checked_mul(4)?.checked_mul(bytes)? != raw.len() {
        return None;
    }
    let stride = blocks * bytes;
    let mut result = Vec::<[u8; N]>::new();
    result.try_reserve_exact(len).ok()?;
    let fill = |input: &[u8], dest: &mut [std::mem::MaybeUninit<[u8; N]>]| {
        let mut slots = dest.iter_mut();
        for rows in input.chunks_exact(4 * stride) {
            for b in 0..blocks {
                let slices = std::array::from_fn(|r| &rows[r * stride + b * bytes..][..bytes]);
                encode(slices, slots.next().unwrap().write([0u8; N]));
            }
        }
        assert!(slots.next().is_none());
    };
    let slots = &mut result.spare_capacity_mut()[..len];
    let middle = (len / blocks / 2) * blocks;
    if let Some(pool) = pool.filter(|p| p.worker_count() == 2 && middle != 0) {
        // Partition on four-row boundaries. Each worker writes its own
        // final destination, with no matrix-sized concatenation buffer.
        let (a, b) = slots.split_at_mut(middle);
        let (left, right) = raw.split_at(middle * 4 * bytes);
        let parts = [
            std::sync::Mutex::new(Some(a)),
            std::sync::Mutex::new(Some(b)),
        ];
        pool.execute(|worker, _| {
            let target = parts[worker].lock().unwrap().take().unwrap();
            fill(if worker == 0 { left } else { right }, target);
        });
        assert!(parts
            .into_iter()
            .all(|part| part.into_inner().unwrap().is_none()));
    } else {
        fill(raw, slots);
    }
    // SAFETY: fill writes every destination slot and checks exhaustion.
    // The synchronous pool joins both halves and propagates any panic
    // before we expose initialized tiles to the caller.
    unsafe {
        result.set_len(len);
    }
    Some(result)
}

// Only raw single-token K-quant projections use this reduction order,
// including the final prompt position. Keep general GEMM and cooldown
// worker pools on the original path.
pub(crate) fn project<const N: usize>(
    mats: [StripesRef<'_>; N],
    input: &[f32],
    outputs: &mut [&mut [f32]],
    scratch: &mut ActivationScratch,
    pool: Option<&ClusterPool>,
) -> bool {
    let Some(pool) = validate_project_inputs(&mats, outputs, pool) else {
        return false;
    };
    let blocks = mats[0].blocks();
    if input.len() < blocks * 256 {
        return false;
    }
    let q5 = mats.iter().any(|m| matches!(m, StripesRef::Q5 { .. }));
    let quantize = crate::stage_profile::guard(crate::stage_profile::Stage::Q8Quant);
    let input = &input[..blocks * 256];
    // Centered Q6_K needs no activation sums. A mixed projection shares
    // a single set of quantized codes with the Q5_K projection.
    if q5 {
        prepare_k_decode::<true>(input, &mut scratch.k_decode);
    } else {
        prepare_k_decode::<false>(input, &mut scratch.k_decode);
    }
    drop(quantize);
    project_prepared(&mats, blocks, outputs, &scratch.k_decode[..blocks], pool);
    true
}

pub(crate) fn project_fused<const N: usize>(
    mats: [StripesRef<'_>; N],
    src: crate::kernels::DecodeActivation<'_>,
    outputs: &mut [&mut [f32]],
    scratch: &mut ActivationScratch,
    pool: Option<&ClusterPool>,
) -> bool {
    let Some(pool) = validate_project_inputs(&mats, outputs, pool) else {
        return false;
    };
    let blocks = mats[0].blocks();
    let cols = blocks * 256;
    if src.len() < cols {
        return false;
    }
    let q5 = mats.iter().any(|m| matches!(m, StripesRef::Q5 { .. }));
    let quantize = crate::stage_profile::guard(crate::stage_profile::Stage::Q8Quant);
    if prepare_k_decode_fused(src, cols, &mut scratch.k_decode, q5).is_err() {
        return false;
    }
    drop(quantize);
    project_prepared(&mats, blocks, outputs, &scratch.k_decode[..blocks], pool);
    true
}

fn validate_project_inputs<'a, const N: usize>(
    mats: &[StripesRef<'_>; N],
    outputs: &[&mut [f32]],
    pool: Option<&'a ClusterPool>,
) -> Option<&'a ClusterPool> {
    let pool = pool.filter(|p| p.narrow_k_quant_decode)?;
    if N == 0 || outputs.len() != N || !std::arch::is_aarch64_feature_detected!("dotprod") {
        return None;
    }
    let blocks = mats[0].blocks();
    if mats
        .iter()
        .zip(outputs.iter())
        .any(|(m, o)| m.blocks() != blocks || m.rows() == 0 || o.len() < m.rows())
    {
        return None;
    }
    Some(pool)
}

fn project_prepared<const N: usize>(
    mats: &[StripesRef<'_>; N],
    blocks: usize,
    outputs: &mut [&mut [f32]],
    act: &[KDecodeBlock],
    pool: &ClusterPool,
) {
    let same_rows = mats.iter().all(|m| m.rows() == mats[0].rows());
    let ptrs: [usize; N] = std::array::from_fn(|i| outputs[i].as_mut_ptr() as usize);
    let tile_counts: [usize; N] = std::array::from_fn(|i| mats[i].rows() / 4);
    let total_tiles: usize = tile_counts.iter().sum();
    crate::stage_profile::record_workers_meta(pool.worker_count());
    let run_tile_mat = |mat: StripesRef<'_>, ptr: usize, start_tile: usize, end_tile: usize| {
        let dst = unsafe {
            std::slice::from_raw_parts_mut(
                (ptr as *mut [f32; 4]).add(start_tile),
                end_tile - start_tile,
            )
        };
        let src = start_tile * blocks..end_tile * blocks;
        // SAFETY: DOTPROD was checked above. Each worker owns a validated
        // strip of complete tiles and one output vector for every tile.
        unsafe {
            match mat {
                StripesRef::Q5 { tiles, .. } => stripe_dot_q5(&tiles[src], act, dst),
                StripesRef::Q6 { tiles, .. } => stripe_dot_q6(&tiles[src], act, dst),
            }
        }
    };
    let worker = |_: usize, range: std::ops::Range<usize>| {
        let _worker = crate::stage_profile::guard(crate::stage_profile::Stage::GemmWorkerCpu);
        // The synchronous pool assigns disjoint whole four-row tiles. Every
        // pointer comes from an exclusive output with at least rows entries.
        if same_rows {
            for (mat, ptr) in mats.iter().zip(ptrs) {
                run_tile_mat(*mat, ptr, range.start, range.end);
            }
        } else {
            let mut offset = 0usize;
            for ((mat, ptr), &count) in mats.iter().zip(ptrs).zip(tile_counts.iter()) {
                let mat_end = offset + count;
                let s = range.start.max(offset);
                let e = range.end.min(mat_end);
                if s < e {
                    run_tile_mat(*mat, ptr, s - offset, e - offset);
                }
                offset = mat_end;
            }
        }
    };
    let work_tiles = if same_rows {
        tile_counts[0]
    } else {
        total_tiles
    };
    // Final-position vocabulary projection may use the mixed-core prompt
    // pool. Keep the two big decode cores on contiguous, equal ranges.
    if pool.worker_count() > 2 {
        pool.execute_dynamic_aligned(work_tiles, 4, worker);
    } else {
        pool.execute_weighted(work_tiles, &[], worker);
    }
}

// Look across adjacent four-row tiles, but never outside this worker's
// strip. A two-block tail still has one usable prefetch target.
#[inline(always)]
fn ahead<T>(strip: &[T], i: usize) -> Option<&T> {
    strip.get(i + 2).or_else(|| strip.get(i + 1))
}

// A tile holds four Q5_K rows for one 256-column block. Consecutive
// four-byte words feed the four independent output lanes of SDOT.
// A 64-byte header plus 8 groups of 80 bytes matches four raw Q5_K
// blocks exactly. The final four minima occupy the spare top two bits
// in each of the other three vectors of six-bit factors.
pub(crate) const Q5_STRIPE: usize = 704;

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
        for (lane, row) in rows.iter().enumerate() {
            for g in 0..4 {
                let (a, c) = get_scale_min_k4(g, &row[4..16]);
                let (b, d) = get_scale_min_k4(g + 4, &row[4..16]);
                let pos = g * 4 + lane;
                dst[16 + pos] = a | (d << 6);
                dst[32 + pos] = b | ((d & 12) << 4);
                dst[48 + pos] = c | ((d & 48) << 2);
            }
        }
        for g in 0..8 {
            let src = 48 + (g / 2) * 32;
            let base = 64 + g * 80;
            let bit = vdupq_n_s8(-(g as i8));
            let mut words = [vdupq_n_u32(0); 4];
            for (lane, row) in rows.iter().enumerate() {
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

pub(crate) fn stripe_q5_4rows(rows: [&[u8]; 4], dst: &mut [u8; Q5_STRIPE]) {
    stripe_q5(rows, dst);
}

#[cfg(test)]
fn stripe_q5_reference(rows: [&[u8]; 4], dst: &mut [u8; Q5_STRIPE]) {
    for (lane, row) in rows.iter().enumerate() {
        dst[lane * 2..lane * 2 + 2].copy_from_slice(&row[..2]);
        dst[8 + lane * 2..10 + lane * 2].copy_from_slice(&row[2..4]);
        let read = |pos: usize| u32::from_le_bytes(row[pos..pos + 4].try_into().unwrap());
        for group in 0..8 {
            let (sc, mn) = get_scale_min_k4(group, &row[4..16]);
            dst[16 + group * 4 + lane] |= sc;
            if group < 4 {
                dst[48 + group * 4 + lane] |= mn;
            } else {
                for pair in 0..3 {
                    dst[16 + pair * 16 + (group - 4) * 4 + lane] |= ((mn >> (pair * 2)) & 3) << 6;
                }
            }
            let value = |word: usize| {
                let q = read(48 + (group / 2) * 32 + word * 4);
                let high = read(16 + word * 4);
                ((q >> (4 * (group % 2))) & 0x0f0f0f0f) | (((high >> group) & 0x01010101) << 4)
            };
            let base = 64 + group * 80 + lane * 4;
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
unsafe fn stripe_dot_q5(strip: &[[u8; Q5_STRIPE]], act: &[KDecodeBlock], dst: &mut [[f32; 4]]) {
    use core::arch::aarch64::*;
    // Enter the target-feature kernel once per strip. Keep constants live
    // across tiles and store the four result lanes in one vector write.
    for (tile, out) in dst.iter_mut().enumerate() {
        let weights = &strip[tile * act.len()..];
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
            // Accumulate even/odd minima independently. Each term is
            // bounded by 63 * 32 * 127, so the exact i32 sum is unchanged.
            let mut offset_even = z;
            let mut offset_odd = z;
            let a0 = vld1q_u8(p.add(16));
            let a1 = vld1q_u8(p.add(32));
            let m0 = vld1q_u8(p.add(48));
            let m1 = vshrq_n_u8::<2>(vsriq_n_u8::<2>(m0, vsriq_n_u8::<2>(a1, a0)));
            let six = vdupq_n_u8(63);
            let sc0 = vandq_u8(a0, six);
            let sc1 = vandq_u8(a1, six);
            let m0 = vandq_u8(m0, six);
            let groups = |x, y| {
                [
                    vget_low_u8(x),
                    vget_high_u8(x),
                    vget_low_u8(y),
                    vget_high_u8(y),
                ]
            };
            let scales = groups(sc0, sc1);
            let mins = groups(m0, m1);
            let dot = |g: usize| {
                let base = p.add(64 + g * 80);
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
                s1 = vdotq_laneq_s32::<3>(
                    s1,
                    vreinterpretq_s8_u8(vsriq_n_u8::<5>(vshrq_n_u8::<3>(h), q3)),
                    xx,
                );
                vaddq_s32(s0, s1)
            };
            let lookahead = ahead(weights, i);
            for j in 0..4 {
                if let Some(future) = lookahead {
                    // One hint per 64-byte interval, including the tail.
                    let next = future.as_ptr().add(j * 192);
                    prefetch_l1(next);
                    prefetch_l1(next.add(64));
                    if j < 3 {
                        prefetch_l1(next.add(128));
                    }
                }
                let s = vmovl_u8(scales[j]);
                let m = vreinterpretq_s16_u16(vmovl_u8(mins[j]));
                offset_even = vmlal_n_s16(offset_even, vget_low_s16(m), a.sums[2 * j]);
                offset_odd = vmlal_n_s16(offset_odd, vget_high_s16(m), a.sums[2 * j + 1]);
                let v = vmulq_s32(
                    dot(2 * j),
                    vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(s))),
                );
                let pair = vmlaq_s32(v, dot(2 * j + 1), vreinterpretq_s32_u32(vmovl_high_u16(s)));
                y = vfmaq_f32(y, scale, vcvtq_f32_s32(pair));
            }
            y = vfmsq_f32(
                y,
                vmulq_n_f32(dm, a.d),
                vcvtq_f32_s32(vaddq_s32(offset_even, offset_odd)),
            );
        }
        vst1q_f32(out.as_mut_ptr(), y);
    }
}

pub(crate) const Q6_STRIPE: usize = 848;

pub(crate) fn stripe_q6_4rows(rows: [&[u8]; 4], dst: &mut [u8; Q6_STRIPE]) {
    stripe_q6(rows, dst);
}

// Center the six-bit codes once in the packed copy. Each of the first
// two vectors carries one signed code in bits 7:2 and the sign and next
// highest bit of a second code in bits 1:0. The third vector holds the
// remaining low nibbles. SDOT can consume the sign-extended codes directly.
fn stripe_q6(rows: [&[u8]; 4], dst: &mut [u8; Q6_STRIPE]) {
    use core::arch::aarch64::*;
    assert!(rows.iter().all(|r| r.len() == 210));
    for (lane, row) in rows.iter().enumerate() {
        let d = f16_to_f32(read_u16(&row[208..]));
        dst[lane * 4..lane * 4 + 4].copy_from_slice(&d.to_le_bytes());
    }
    // SAFETY: Each row has 128 low bytes, 64 high bytes and 16 scales,
    // followed by the two-byte scale above. Each group writes 48 bytes.
    unsafe {
        let nib = vdupq_n_u8(15);
        let high_mask = vdupq_n_u8(3);
        let sign = vdupq_n_u8(0x82);
        for g in 0..16 {
            let part = (g % 8) / 2;
            let offset = 16 * (g % 2);
            let low = (g / 8) * 64 + (part % 2) * 32 + offset;
            let high = 128 + (g / 8) * 32 + offset;
            let shift = vdupq_n_s8(-((part * 2) as i8));
            let mut x = [vdupq_n_u32(0); 4];
            for (lane, row) in rows.iter().enumerate() {
                dst[16 + 4 * g + lane] = row[192 + g];
                let q = vld1q_u8(row.as_ptr().add(low));
                let h = vld1q_u8(row.as_ptr().add(high));
                let lo = if part < 2 {
                    vandq_u8(q, nib)
                } else {
                    vshrq_n_u8::<4>(q)
                };
                let hi = vandq_u8(vshlq_u8(h, shift), high_mask);
                x[lane] = vreinterpretq_u32_u8(vorrq_u8(lo, vshlq_n_u8::<4>(hi)));
            }
            // Transpose 4x4 words so each SDOT lane addresses one output row.
            let a = vreinterpretq_u64_u32(vzip1q_u32(x[0], x[1]));
            let b = vreinterpretq_u64_u32(vzip1q_u32(x[2], x[3]));
            let c = vreinterpretq_u64_u32(vzip2q_u32(x[0], x[1]));
            let d = vreinterpretq_u64_u32(vzip2q_u32(x[2], x[3]));
            let v0 = vreinterpretq_u8_u64(vzip1q_u64(a, b));
            let v1 = vreinterpretq_u8_u64(vzip2q_u64(a, b));
            let v2 = vreinterpretq_u8_u64(vzip1q_u64(c, d));
            let v3 = vreinterpretq_u8_u64(vzip2q_u64(c, d));
            let encode =
                |lo, hi| veorq_u8(vorrq_u8(vshlq_n_u8::<2>(lo), vshrq_n_u8::<4>(hi)), sign);
            let out = dst.as_mut_ptr().add(80 + g * 48);
            vst1q_u8(out, encode(v0, v2));
            vst1q_u8(out.add(16), encode(v1, v3));
            vst1q_u8(out.add(32), vsliq_n_u8::<4>(v3, v2));
        }
    }
}

#[target_feature(enable = "dotprod")]
unsafe fn stripe_dot_q6(strip: &[[u8; Q6_STRIPE]], act: &[KDecodeBlock], dst: &mut [[f32; 4]]) {
    use core::arch::aarch64::*;
    // Enter the target-feature kernel once per strip. Keep constants live
    // across tiles and store the four result lanes in one vector write.
    for (tile, out) in dst.iter_mut().enumerate() {
        let weights = &strip[tile * act.len()..];
        let mut y = vdupq_n_f32(0.);
        let z = vdupq_n_s32(0);
        let signed = |q| vshrq_n_s8::<2>(vreinterpretq_s8_u8(q));
        for (i, (w, a)) in weights.iter().zip(act).enumerate() {
            let p = w.as_ptr();
            let d = vmulq_n_f32(vld1q_f32(p.cast()), a.d);
            let mut even = z;
            let mut odd = z;
            let future = ahead(weights, i);
            for pair in 0..8 {
                if let Some(next) = future {
                    // 848 bytes span fourteen 64-byte intervals.
                    let offset = pair * 128;
                    if offset < Q6_STRIPE {
                        prefetch_l1(next.as_ptr().add(offset));
                        prefetch_l1(next.as_ptr().add(offset + 64));
                    }
                }
                let dot = |g: usize| {
                    let base = p.add(80 + 48 * g);
                    let x = vld1q_s8(a.qs.as_ptr().add(16 * g));
                    let q0 = vld1q_u8(base);
                    let q1 = vld1q_u8(base.add(16));
                    let h = vld1q_u8(base.add(32));
                    let q2 = vsliq_n_u8::<6>(vshrq_n_u8::<2>(h), q0);
                    let q3 = vsliq_n_u8::<6>(vshlq_n_u8::<2>(h), q1);
                    let s0 = vdotq_laneq_s32::<0>(z, signed(q0), x);
                    let s1 = vdotq_laneq_s32::<1>(z, signed(q1), x);
                    let s0 = vdotq_laneq_s32::<2>(s0, signed(q2), x);
                    let s1 = vdotq_laneq_s32::<3>(s1, signed(q3), x);
                    vaddq_s32(s0, s1)
                };
                let sc = vmovl_s8(vld1_s8(p.add(16 + pair * 8).cast()));
                even = vmlaq_s32(even, dot(pair * 2), vmovl_s16(vget_low_s16(sc)));
                odd = vmlaq_s32(odd, dot(pair * 2 + 1), vmovl_high_s16(sc));
            }
            let total = vaddq_s32(even, odd);
            // Keep block rounding identical to single-row decode.
            y = vaddq_f32(y, vmulq_f32(d, vcvtq_f32_s32(total)));
        }
        vst1q_f32(out.as_mut_ptr(), y);
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_decode_reuses_storage_and_matches_q8_codes_and_scales() {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        let mut compact = Vec::new();
        for n in [35, 6, 1, 35] {
            let values: Vec<_> = (0..n * 256)
                .map(|i| match i / 256 {
                    0 => 0.0,
                    1 => f32::from_bits(1),
                    2 => {
                        if i % 2 == 0 {
                            -127.0
                        } else {
                            1.5
                        }
                    }
                    _ => ((i * 97) % 211) as f32 / 5. - 19.,
                })
                .collect();
            let mut reference = vec![Q8_KActivationBlock::default(); n];
            quantize_row_q8_k_into(&values, &mut reference);
            prepare_k_decode::<true>(&values, &mut compact);
            assert_eq!(compact.len(), 35);
            for (a, b) in compact.iter_mut().zip(&reference) {
                assert_eq!(a.qs, b.qs);
                assert_eq!(a.d.to_bits(), b.d.to_bits());
                assert_eq!(a.sums, KDecodeBlock::from(b).sums);
                a.sums.fill(42);
                a.qs.fill(-128);
                a.d = f32::NAN;
            }
            prepare_k_decode::<false>(&values, &mut compact);
            for (a, b) in compact.iter().zip(&reference) {
                assert_eq!(a.qs, b.qs);
                assert_eq!(a.d.to_bits(), b.d.to_bits());
                assert_eq!(a.sums, [42; 8]);
            }
        }
    }

    #[test]
    fn stripe_prefetch_stays_inside_each_worker_strip() {
        let strip = [0, 1, 2, 3];
        assert_eq!(ahead(&strip, 0), Some(&2));
        assert_eq!(ahead(&strip, 1), Some(&3));
        assert_eq!(ahead(&strip, 2), Some(&3));
        assert_eq!(ahead(&strip, 3), None);
        assert_eq!(ahead(&strip[..1], 0), None);
    }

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
    fn q6_centered_tiles_cover_every_code_and_lane() {
        // Build independent GGUF codes for each group, row and column.
        for seed in 0..64usize {
            let code =
                |lane: usize, g: usize, k: usize| ((seed + lane * 7 + g * 11 + k * 17) % 64) as u8;
            let mut rows = [[0u8; 210]; 4];
            for (lane, row) in rows.iter_mut().enumerate() {
                for g in 0..16 {
                    let part = (g % 8) / 2;
                    row[192 + g] = (lane * 16 + g) as u8;
                    for k in 0..16 {
                        let offset = 16 * (g % 2) + k;
                        let v = code(lane, g, k);
                        row[64 * (g / 8) + 32 * (part % 2) + offset] |=
                            (v & 15) << (4 * (part / 2));
                        row[128 + 32 * (g / 8) + offset] |= (v >> 4) << (2 * part);
                    }
                }
            }
            let mut dst = [0; Q6_STRIPE];
            stripe_q6(rows.each_ref().map(|r| r.as_slice()), &mut dst);
            for lane in 0..4 {
                for g in 0..16 {
                    assert_eq!(dst[16 + 4 * g + lane], (lane * 16 + g) as u8);
                    for k in 0..16 {
                        let p = 80 + g * 48 + lane * 4 + k % 4;
                        let a = dst[p + 16 * ((k / 4) % 2)];
                        let h = dst[p + 32];
                        // Read each six-bit field independently. The low
                        // nibble of h must not include its neighbour's bits.
                        let field = match k / 4 {
                            0 | 1 => a >> 2,
                            2 => ((a & 3) << 4) | (h >> 4),
                            _ => ((a & 3) << 4) | (h & 15),
                        };
                        assert_eq!(field ^ 32, code(lane, g, k));
                    }
                }
            }
        }
    }

    #[test]
    fn stripe_geometry_respects_budget_and_truncation() {
        for (quant, bs, n) in [
            (QuantType::Q5_K, 176, Q5_STRIPE),
            (QuantType::Q6_K, 210, Q6_STRIPE),
        ] {
            let src = vec![0; 4 * bs];
            assert!(Stripes::prepare(quant, &src, 4, 256, n - 1, None).is_none());
            assert!(Stripes::prepare(quant, &src[1..], 4, 256, n, None).is_none());
            assert!(Stripes::prepare(quant, &src, 4, 255, n, None).is_none());
            assert!(Stripes::prepare(quant, &src, 3, 256, n, None).is_none());
            assert!(Stripes::prepare(quant, &src, usize::MAX - 3, 512, n, None).is_none());
            assert_eq!(
                Stripes::prepare(quant, &src, 4, 256, n, None)
                    .unwrap()
                    .bytes(),
                n
            );
        }
    }

    #[test]
    fn stripes_match_raw_arm_decode_across_groups_and_workers() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let mut pool = ClusterPool::new(&[0, 1]);
        pool.narrow_k_quant_decode = true;
        let mut mixed = ClusterPool::new(&[0, 1, 2, 3]);
        mixed.narrow_k_quant_decode = true;
        let mut scratch = ActivationScratch::default();
        let mut seed = 12345u32;
        let mut value = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 16) as f32 - 32768.) / 8192.
        };
        for cols in [256, 1536, 8960] {
            let rows = if cols == 1536 { 68 } else { 12 };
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
                let packed =
                    Stripes::prepare(quant, &weights, rows, cols, usize::MAX, None).unwrap();
                let parallel =
                    Stripes::prepare(quant, &weights, rows, cols, packed.bytes(), Some(&pool))
                        .unwrap();
                match (&packed.data, &parallel.data) {
                    (Payload::Q5(a), Payload::Q5(b)) => assert_eq!(a, b),
                    (Payload::Q6(a), Payload::Q6(b)) => assert_eq!(a, b),
                    _ => unreachable!(),
                }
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
                        [packed.as_ref(), packed.as_ref()],
                        input,
                        &mut [&mut gate, &mut up],
                        &mut scratch,
                        Some(&pool)
                    ));
                    assert_eq!(expected, gate);
                    assert_eq!(expected, up);
                    up.fill(f32::NAN);
                    assert!(project(
                        [packed.as_ref()],
                        input,
                        &mut [&mut up],
                        &mut scratch,
                        Some(&mixed)
                    ));
                    assert_eq!(expected, up);
                    assert!(!project(
                        [packed.as_ref()],
                        input,
                        &mut [&mut up[1..]],
                        &mut scratch,
                        Some(&pool)
                    ));
                }
                let q_rows = 24;
                let kv_rows = 8;
                let q_raw: Vec<u8> = (0..q_rows * cols / 256)
                    .flat_map(|_| encode(&std::array::from_fn::<_, 256, _>(|_| value())))
                    .collect();
                let k_raw: Vec<u8> = (0..kv_rows * cols / 256)
                    .flat_map(|_| encode(&std::array::from_fn::<_, 256, _>(|_| value())))
                    .collect();
                let v_raw: Vec<u8> = (0..kv_rows * cols / 256)
                    .flat_map(|_| encode(&std::array::from_fn::<_, 256, _>(|_| value())))
                    .collect();
                let qp = Stripes::prepare(quant, &q_raw, q_rows, cols, usize::MAX, None).unwrap();
                let kp = Stripes::prepare(quant, &k_raw, kv_rows, cols, usize::MAX, None).unwrap();
                let vp = Stripes::prepare(quant, &v_raw, kv_rows, cols, usize::MAX, None).unwrap();
                let (mut eq, mut ek, mut ev) =
                    (vec![0.; q_rows], vec![0.; kv_rows], vec![0.; kv_rows]);
                let (mut gq, mut gk, mut gv) =
                    (vec![0.; q_rows], vec![0.; kv_rows], vec![0.; kv_rows]);
                assert!(project(
                    [qp.as_ref()],
                    &sample,
                    &mut [&mut eq],
                    &mut scratch,
                    Some(&pool)
                ));
                assert!(project(
                    [kp.as_ref()],
                    &sample,
                    &mut [&mut ek],
                    &mut scratch,
                    Some(&pool)
                ));
                assert!(project(
                    [vp.as_ref()],
                    &sample,
                    &mut [&mut ev],
                    &mut scratch,
                    Some(&pool)
                ));
                assert!(project(
                    [qp.as_ref(), kp.as_ref(), vp.as_ref()],
                    &sample,
                    &mut [&mut gq, &mut gk, &mut gv],
                    &mut scratch,
                    Some(&pool),
                ));
                assert_eq!(eq, gq);
                assert_eq!(ek, gk);
                assert_eq!(ev, gv);
            }
        }
    }
}
