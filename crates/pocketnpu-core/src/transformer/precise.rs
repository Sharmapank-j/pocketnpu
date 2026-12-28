//! FP32 activations for dense Q8_0 projections. Share one work queue
//! across Q/K/V or gate/up, without concatenating memory-mapped weights.
use super::{ClusterPool, LinearWeight, QuantType, TransformerError};
use crate::kernels::f16_to_f32;

pub(super) fn project(
    weights: &[&LinearWeight<'_>],
    outputs: &mut [&mut [f32]],
    x: &[f32],
    tokens: usize,
    pool: Option<&ClusterPool>,
) -> Result<(), TransformerError> {
    let cols = weights.first().map_or(0, |w| w.cols);
    let destinations = outputs.len();
    let invalid = || TransformerError::ShapeMismatch {
        tensor: "dense Q8_0 group".into(),
        expected: format!("1..=3 matrices, aligned width {cols}, {tokens} tokens"),
        actual: format!(
            "{} matrices, {} outputs, {} inputs",
            weights.len(),
            destinations,
            x.len()
        ),
    };
    if !(1..=3).contains(&weights.len())
        || outputs.len() != weights.len()
        || cols == 0
        || !cols.is_multiple_of(32)
        || x.len() / cols < tokens
    {
        return Err(invalid());
    }
    let stride = (cols / 32).checked_mul(34).ok_or_else(invalid)?;
    let mut total = 0usize;
    let mut addresses = [0usize; 3];
    for (i, (w, out)) in weights.iter().zip(outputs.iter_mut()).enumerate() {
        if w.quant != QuantType::Q8_0
            || w.cols != cols
            || w.rows == 0
            || out.len() / w.rows < tokens
            || w.raw_bytes.len() / stride < w.rows
        {
            return Err(invalid());
        }
        total = total.checked_add(w.rows).ok_or_else(invalid)?;
        addresses[i] = out.as_mut_ptr() as usize;
    }
    if tokens == 0 {
        return Ok(());
    }
    let job = |_: usize, range: std::ops::Range<usize>| {
        // Prefill expands each row once for all tokens on this worker.
        // Decode streams blocks directly into the accumulators.
        let mut scratch = if tokens > 1 {
            vec![0.; cols]
        } else {
            Vec::new()
        };
        let mut first = 0;
        for (&w, &addr) in weights.iter().zip(&addresses) {
            let end = first + w.rows;
            let lo = range.start.max(first);
            let hi = range.end.min(end);
            if lo < hi {
                let from = lo - first;
                let to = hi - first;
                let strip = &w.raw_bytes[from * stride..to * stride];
                let write = |r: usize, m: usize, result: f32| {
                    // SAFETY: the synchronous pool assigns disjoint global rows.
                    // Each matrix owns an exclusive output of >= tokens * rows.
                    debug_assert!(r < to - from && m < tokens);
                    unsafe {
                        (addr as *mut f32).add(m * w.rows + from + r).write(result);
                    }
                };
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 is checked on the executing thread.
                    unsafe { avx_strip(strip, stride, x, tokens, &mut scratch, write) }
                } else {
                    run_strip(strip, stride, x, tokens, &mut scratch, write);
                }
                #[cfg(target_arch = "aarch64")]
                if std::arch::is_aarch64_feature_detected!("neon") {
                    // SAFETY: NEON is checked on the executing thread.
                    unsafe { neon_strip(strip, stride, x, tokens, &mut scratch, write) }
                } else {
                    run_strip(strip, stride, x, tokens, &mut scratch, write);
                }
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                run_strip(strip, stride, x, tokens, &mut scratch, write);
            }
            first = end;
            if first >= range.end {
                break;
            }
        }
    };
    if let Some(p) = pool {
        crate::stage_profile::record_workers_meta(p.worker_count());
        let tagged = |id: usize, range: std::ops::Range<usize>| {
            let _w = crate::stage_profile::guard(crate::stage_profile::Stage::GemmWorkerCpu);
            job(id, range);
        };
        if tokens == 1 {
            p.execute_dynamic_aligned(total, 16, tagged);
        } else {
            // Reuse worker scratch across every row and projection in this job.
            p.execute_weighted(total, &[], tagged);
        }
    } else {
        job(0, 0..total);
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx_decode_strip(
    rows: &[u8],
    stride: usize,
    x: &[f32],
    write: impl Fn(usize, usize, f32),
) {
    use std::arch::x86_64::*;
    let n_rows = rows.len() / stride;
    let nb = stride / 34;
    let mut r = 0usize;
    while r + 2 <= n_rows {
        let row0 = rows.as_ptr().add(r * stride);
        let row1 = row0.add(stride);
        let mut lo0 = _mm256_setzero_ps();
        let mut hi0 = _mm256_setzero_ps();
        let mut lo1 = _mm256_setzero_ps();
        let mut hi1 = _mm256_setzero_ps();
        for b in 0..nb {
            if b % 4 == 0 && r + 2 < n_rows {
                // The last row may have only one 34-byte block left.
                let next = &rows[(r + 2) * stride + b * 34..(r + 3) * stride];
                prefetch(next);
                if next.len() > 64 {
                    prefetch(&next[64..]);
                }
            }
            let p0 = row0.add(b * 34);
            let p1 = row1.add(b * 34);
            let s0 = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([*p0, *p0.add(1)])));
            let s1 = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([*p1, *p1.add(1)])));
            let ap = x.as_ptr().add(b * 32);
            for part in 0..2 {
                let xp = ap.add(part * 16);
                let al = _mm256_loadu_ps(xp);
                let ah = _mm256_loadu_ps(xp.add(8));
                let q0_off = 2 + part * 16;
                let w0l = _mm256_mul_ps(
                    s0,
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        p0.add(q0_off).cast(),
                    ))),
                );
                let w0h = _mm256_mul_ps(
                    s0,
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        p0.add(q0_off + 8).cast(),
                    ))),
                );
                let w1l = _mm256_mul_ps(
                    s1,
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        p1.add(q0_off).cast(),
                    ))),
                );
                let w1h = _mm256_mul_ps(
                    s1,
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        p1.add(q0_off + 8).cast(),
                    ))),
                );
                lo0 = _mm256_add_ps(lo0, _mm256_mul_ps(w0l, al));
                hi0 = _mm256_add_ps(hi0, _mm256_mul_ps(w0h, ah));
                lo1 = _mm256_add_ps(lo1, _mm256_mul_ps(w1l, al));
                hi1 = _mm256_add_ps(hi1, _mm256_mul_ps(w1h, ah));
            }
        }
        for (idx, (lo, hi)) in [(lo0, hi0), (lo1, hi1)].into_iter().enumerate() {
            let mut lanes = [0f32; 16];
            _mm256_storeu_ps(lanes.as_mut_ptr(), lo);
            _mm256_storeu_ps(lanes.as_mut_ptr().add(8), hi);
            write(r + idx, 0, lanes.iter().sum());
        }
        r += 2;
    }
    if r < n_rows {
        let row0 = rows.as_ptr().add(r * stride);
        let mut lo0 = _mm256_setzero_ps();
        let mut hi0 = _mm256_setzero_ps();
        for b in 0..nb {
            let p0 = row0.add(b * 34);
            let s0 = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([*p0, *p0.add(1)])));
            let ap = x.as_ptr().add(b * 32);
            for part in 0..2 {
                let xp = ap.add(part * 16);
                let al = _mm256_loadu_ps(xp);
                let ah = _mm256_loadu_ps(xp.add(8));
                let q0_off = 2 + part * 16;
                let w0l = _mm256_mul_ps(
                    s0,
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        p0.add(q0_off).cast(),
                    ))),
                );
                let w0h = _mm256_mul_ps(
                    s0,
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        p0.add(q0_off + 8).cast(),
                    ))),
                );
                lo0 = _mm256_add_ps(lo0, _mm256_mul_ps(w0l, al));
                hi0 = _mm256_add_ps(hi0, _mm256_mul_ps(w0h, ah));
            }
        }
        let mut lanes = [0f32; 16];
        _mm256_storeu_ps(lanes.as_mut_ptr(), lo0);
        _mm256_storeu_ps(lanes.as_mut_ptr().add(8), hi0);
        write(r, 0, lanes.iter().sum());
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_expand_pair(pair: &[u8], scratch: &mut [f32]) {
    use core::arch::aarch64::*;
    let (blocks, _) = pair.as_chunks::<34>();
    let (dst_chunks, _) = scratch.as_chunks_mut::<32>();
    for (raw, dst) in blocks.iter().zip(dst_chunks.iter_mut()) {
        let scale = vdupq_n_f32(f16_to_f32(u16::from_le_bytes([raw[0], raw[1]])));
        let q0 = vld1q_s8(raw.as_ptr().add(2).cast());
        let q1 = vld1q_s8(raw.as_ptr().add(18).cast());
        let s0 = vmovl_s8(vget_low_s8(q0));
        let s1 = vmovl_high_s8(q0);
        let s2 = vmovl_s8(vget_low_s8(q1));
        let s3 = vmovl_high_s8(q1);
        let f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s0))), scale);
        let f1 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(s0)), scale);
        let f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s1))), scale);
        let f3 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(s1)), scale);
        let f4 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s2))), scale);
        let f5 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(s2)), scale);
        let f6 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(s3))), scale);
        let f7 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(s3)), scale);
        let dp = dst.as_mut_ptr();
        vst1q_f32(dp, f0);
        vst1q_f32(dp.add(4), f1);
        vst1q_f32(dp.add(8), f2);
        vst1q_f32(dp.add(12), f3);
        vst1q_f32(dp.add(16), f4);
        vst1q_f32(dp.add(20), f5);
        vst1q_f32(dp.add(24), f6);
        vst1q_f32(dp.add(28), f7);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_decode_strip(
    rows: &[u8],
    stride: usize,
    x: &[f32],
    write: impl Fn(usize, usize, f32),
) {
    use core::arch::aarch64::*;
    let n_rows = rows.len() / stride;
    let nb = stride / 34;
    let mut r = 0usize;
    while r + 2 <= n_rows {
        let row0 = rows.as_ptr().add(r * stride);
        let row1 = row0.add(stride);
        let mut a0 = [vdupq_n_f32(0.0); 4];
        let mut a1 = [vdupq_n_f32(0.0); 4];
        for b in 0..nb {
            if b % 2 == 0 && r + 2 < n_rows {
                // The last row may have only one 34-byte block left.
                let next = &rows[(r + 2) * stride + b * 34..(r + 3) * stride];
                prefetch(next);
                if next.len() > 64 {
                    prefetch(&next[64..]);
                }
            }
            let p0 = row0.add(b * 34);
            let p1 = row1.add(b * 34);
            let s0 = vdupq_n_f32(f16_to_f32(u16::from_le_bytes([*p0, *p0.add(1)])));
            let s1 = vdupq_n_f32(f16_to_f32(u16::from_le_bytes([*p1, *p1.add(1)])));
            let ap = x.as_ptr().add(b * 32);
            for part in 0..2 {
                let xp = ap.add(part * 16);
                let x0 = vld1q_f32(xp);
                let x1 = vld1q_f32(xp.add(4));
                let x2 = vld1q_f32(xp.add(8));
                let x3 = vld1q_f32(xp.add(12));
                let q0 = vld1q_s8(p0.add(2 + part * 16).cast());
                let q1 = vld1q_s8(p1.add(2 + part * 16).cast());
                let lo0 = vmovl_s8(vget_low_s8(q0));
                let hi0 = vmovl_high_s8(q0);
                let lo1 = vmovl_s8(vget_low_s8(q1));
                let hi1 = vmovl_high_s8(q1);
                let w00 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), s0);
                let w01 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(lo0)), s0);
                let w02 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), s0);
                let w03 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(hi0)), s0);
                let w10 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), s1);
                let w11 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(lo1)), s1);
                let w12 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), s1);
                let w13 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(hi1)), s1);
                a0[0] = vaddq_f32(a0[0], vmulq_f32(w00, x0));
                a0[1] = vaddq_f32(a0[1], vmulq_f32(w01, x1));
                a0[2] = vaddq_f32(a0[2], vmulq_f32(w02, x2));
                a0[3] = vaddq_f32(a0[3], vmulq_f32(w03, x3));
                a1[0] = vaddq_f32(a1[0], vmulq_f32(w10, x0));
                a1[1] = vaddq_f32(a1[1], vmulq_f32(w11, x1));
                a1[2] = vaddq_f32(a1[2], vmulq_f32(w12, x2));
                a1[3] = vaddq_f32(a1[3], vmulq_f32(w13, x3));
            }
        }
        for (idx, acc) in [a0, a1].into_iter().enumerate() {
            let mut lanes = [0f32; 16];
            for (k, v) in acc.into_iter().enumerate() {
                vst1q_f32(lanes.as_mut_ptr().add(k * 4), v);
            }
            write(r + idx, 0, lanes.iter().sum());
        }
        r += 2;
    }
    if r < n_rows {
        let row0 = rows.as_ptr().add(r * stride);
        let mut a0 = [vdupq_n_f32(0.0); 4];
        for b in 0..nb {
            let p0 = row0.add(b * 34);
            let s0 = vdupq_n_f32(f16_to_f32(u16::from_le_bytes([*p0, *p0.add(1)])));
            let ap = x.as_ptr().add(b * 32);
            for part in 0..2 {
                let xp = ap.add(part * 16);
                let x0 = vld1q_f32(xp);
                let x1 = vld1q_f32(xp.add(4));
                let x2 = vld1q_f32(xp.add(8));
                let x3 = vld1q_f32(xp.add(12));
                let q0 = vld1q_s8(p0.add(2 + part * 16).cast());
                let lo0 = vmovl_s8(vget_low_s8(q0));
                let hi0 = vmovl_high_s8(q0);
                a0[0] = vaddq_f32(
                    a0[0],
                    vmulq_f32(
                        vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), s0),
                        x0,
                    ),
                );
                a0[1] = vaddq_f32(
                    a0[1],
                    vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(lo0)), s0), x1),
                );
                a0[2] = vaddq_f32(
                    a0[2],
                    vmulq_f32(
                        vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), s0),
                        x2,
                    ),
                );
                a0[3] = vaddq_f32(
                    a0[3],
                    vmulq_f32(vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(hi0)), s0), x3),
                );
            }
        }
        let mut lanes = [0f32; 16];
        for (k, v) in a0.into_iter().enumerate() {
            vst1q_f32(lanes.as_mut_ptr().add(k * 4), v);
        }
        write(r, 0, lanes.iter().sum());
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_strip(
    rows: &[u8],
    stride: usize,
    x: &[f32],
    tokens: usize,
    scratch: &mut Vec<f32>,
    write: impl Fn(usize, usize, f32),
) {
    if tokens == 1 {
        neon_decode_strip(rows, stride, x, write);
        return;
    }
    let cols = stride / 34 * 32;
    if rows.len() / stride < 2 {
        scratch.truncate(cols);
        run_strip(rows, stride, x, tokens, scratch, write);
        return;
    }
    use core::arch::aarch64::*;
    scratch.resize(2 * cols, 0.0);
    let pairs = rows.chunks_exact(2 * stride);
    let last = pairs.remainder();
    for (r, pair) in pairs.enumerate() {
        neon_expand_pair(pair, scratch);
        for m in (0..tokens).step_by(2) {
            let mut acc = [[vdupq_n_f32(0.0); 4]; 4];
            let next = (m + 1).min(tokens - 1);
            let inputs = [&x[m * cols..], &x[next * cols..]];
            for b in (0..cols).step_by(16) {
                let w0_p = scratch.as_ptr().add(b);
                let w1_p = scratch.as_ptr().add(cols + b);
                let w0 = [
                    vld1q_f32(w0_p),
                    vld1q_f32(w0_p.add(4)),
                    vld1q_f32(w0_p.add(8)),
                    vld1q_f32(w0_p.add(12)),
                ];
                let w1 = [
                    vld1q_f32(w1_p),
                    vld1q_f32(w1_p.add(4)),
                    vld1q_f32(w1_p.add(8)),
                    vld1q_f32(w1_p.add(12)),
                ];
                for (k, input) in inputs.iter().enumerate() {
                    let ap = input.as_ptr().add(b);
                    let a = [
                        vld1q_f32(ap),
                        vld1q_f32(ap.add(4)),
                        vld1q_f32(ap.add(8)),
                        vld1q_f32(ap.add(12)),
                    ];
                    let base0 = k * 2;
                    let base1 = k * 2 + 1;
                    for lane in 0..4 {
                        acc[base0][lane] =
                            vaddq_f32(acc[base0][lane], vmulq_f32(w0[lane], a[lane]));
                        acc[base1][lane] =
                            vaddq_f32(acc[base1][lane], vmulq_f32(w1[lane], a[lane]));
                    }
                }
            }
            for k in 0..(tokens - m).min(2) {
                for i in 0..2 {
                    let mut lanes = [0f32; 16];
                    for (part, v) in acc[k * 2 + i].into_iter().enumerate() {
                        vst1q_f32(lanes.as_mut_ptr().add(part * 4), v);
                    }
                    write(2 * r + i, m + k, lanes.iter().sum());
                }
            }
        }
    }
    if !last.is_empty() {
        let r = rows.len() / stride - 1;
        scratch.truncate(cols);
        neon_expand_pair(last, scratch);
        for (m, act) in x.chunks_exact(cols).take(tokens).enumerate() {
            let mut acc = [vdupq_n_f32(0.0); 4];
            for b in (0..cols).step_by(16) {
                let wp = scratch.as_ptr().add(b);
                let ap = act.as_ptr().add(b);
                for (part, value) in acc.iter_mut().enumerate() {
                    *value = vaddq_f32(
                        *value,
                        vmulq_f32(vld1q_f32(wp.add(part * 4)), vld1q_f32(ap.add(part * 4))),
                    );
                }
            }
            let mut lanes = [0f32; 16];
            for (part, v) in acc.into_iter().enumerate() {
                vst1q_f32(lanes.as_mut_ptr().add(part * 4), v);
            }
            write(r, m, lanes.iter().sum());
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx_strip(
    rows: &[u8],
    stride: usize,
    x: &[f32],
    tokens: usize,
    scratch: &mut Vec<f32>,
    write: impl Fn(usize, usize, f32),
) {
    let cols = stride / 34 * 32;
    if tokens == 1 {
        avx_decode_strip(rows, stride, x, write);
        return;
    }
    if rows.len() / stride < 2 {
        scratch.truncate(cols);
        run_strip(rows, stride, x, tokens, scratch, write);
        return;
    }
    use std::arch::x86_64::*;
    // Two rows by two tokens fit eight independent AVX2 accumulators.
    // Both rows reuse the same activations. Separate multiply and add keep
    // the exact reduction order of the portable sixteen-lane implementation.
    scratch.resize(2 * cols, 0.0);
    let pairs = rows.chunks_exact(2 * stride);
    let last = pairs.remainder();
    for (r, pair) in pairs.enumerate() {
        expand_row(pair, scratch);
        for m in (0..tokens).step_by(2) {
            let mut lo = [[_mm256_setzero_ps(); 2]; 2];
            let mut hi = lo;
            // Duplicate the final input for an odd tail and only store it once.
            let next = (m + 1).min(tokens - 1);
            let inputs = [&x[m * cols..], &x[next * cols..]];
            for b in (0..cols).step_by(16) {
                for (k, input) in inputs.iter().enumerate() {
                    // SAFETY: project checks tokens * cols and block alignment.
                    // Each load stays within one complete group of 16 floats.
                    let (al, ah) = unsafe {
                        let a = input.as_ptr().add(b);
                        (_mm256_loadu_ps(a), _mm256_loadu_ps(a.add(8)))
                    };
                    for i in 0..2 {
                        // SAFETY: scratch holds two full expanded rows.
                        let (wl, wh) = unsafe {
                            let w = scratch.as_ptr().add(i * cols + b);
                            (_mm256_loadu_ps(w), _mm256_loadu_ps(w.add(8)))
                        };
                        lo[i][k] = _mm256_add_ps(lo[i][k], _mm256_mul_ps(wl, al));
                        hi[i][k] = _mm256_add_ps(hi[i][k], _mm256_mul_ps(wh, ah));
                    }
                }
            }
            for k in 0..(tokens - m).min(2) {
                for i in 0..2 {
                    let mut lanes = [0f32; 16];
                    // SAFETY: both stores cover disjoint halves of lanes.
                    unsafe {
                        _mm256_storeu_ps(lanes.as_mut_ptr(), lo[i][k]);
                        _mm256_storeu_ps(lanes.as_mut_ptr().add(8), hi[i][k]);
                    }
                    write(2 * r + i, m + k, lanes.iter().sum());
                }
            }
        }
    }
    if !last.is_empty() {
        let r = rows.len() / stride - 1;
        run_strip(last, stride, x, tokens, &mut scratch[..cols], |_, m, v| {
            write(r, m, v)
        });
    }
}

// The same sixteen independent sums lower to AVX2 or NEON. Keep products
// and adds separate, and reduce in lane order even when the ISA supports FMA.
#[inline(always)]
fn run_strip(
    rows: &[u8],
    stride: usize,
    x: &[f32],
    tokens: usize,
    scratch: &mut [f32],
    write: impl Fn(usize, usize, f32),
) {
    for (r, row) in rows.chunks_exact(stride).enumerate() {
        if tokens == 1 {
            let mut acc = [0f32; 16];
            for (b, (raw, act)) in row
                .as_chunks::<34>()
                .0
                .iter()
                .zip(x.as_chunks::<32>().0)
                .enumerate()
            {
                // Advance through the following row in cache-line pairs.
                // Never form a pointer outside this worker's strip.
                if b % 4 == 0 && (r + 1) < rows.len() / stride {
                    let next = &rows[(r + 1) * stride + b * 34..(r + 2) * stride];
                    prefetch(next);
                    if next.len() > 64 {
                        prefetch(&next[64..]);
                    }
                }
                let scale = f16_to_f32(u16::from_le_bytes([raw[0], raw[1]]));
                for part in 0..2 {
                    for (i, lane) in acc.iter_mut().enumerate() {
                        let j = part * 16 + i;
                        *lane += (scale * (raw[j + 2] as i8 as f32)) * act[j];
                    }
                }
            }
            write(r, 0, acc.iter().sum());
            continue;
        }
        expand_row(row, scratch);
        let cols = scratch.len();
        for (m, act) in x.chunks_exact(cols).take(tokens).enumerate() {
            let mut acc = [0f32; 16];
            for (w, a) in scratch
                .as_chunks::<16>()
                .0
                .iter()
                .zip(act.as_chunks::<16>().0)
            {
                for i in 0..16 {
                    acc[i] += w[i] * a[i];
                }
            }
            write(r, m, acc.iter().sum());
        }
    }
}

#[inline(always)]
fn prefetch(_slice: &[u8]) {
    // SAFETY: callers supply a non-empty suffix of the next row.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::*;
        _mm_prefetch::<_MM_HINT_T0>(_slice.as_ptr().cast());
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("prfm pldl1keep, [{ptr}]",ptr=in(reg) _slice.as_ptr(),options(nostack,readonly,preserves_flags));
    }
}

#[inline(always)]
fn expand_row(row: &[u8], scratch: &mut [f32]) {
    for (raw, dst) in row
        .as_chunks::<34>()
        .0
        .iter()
        .zip(scratch.as_chunks_mut::<32>().0)
    {
        let scale = f16_to_f32(u16::from_le_bytes([raw[0], raw[1]]));
        for (d, &code) in dst.iter_mut().zip(&raw[2..]) {
            *d = scale * (code as i8 as f32);
        }
    }
}

#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx_pairs_match_portable_for_odd_rows_and_prompt_tails() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        for cols in [32, 96, 160, 896, 4864] {
            let stride = cols / 32 * 34;
            let mut bytes: Vec<_> = (0..7 * stride).map(|i| (i * 37 + i / 31) as u8).collect();
            for (i, b) in bytes.as_chunks_mut::<34>().0.iter_mut().enumerate() {
                b[1] = ((i % 18) + 22) as u8;
            }
            let x: Vec<_> = (0..cols * 97)
                .map(|i| ((i * 47 % 89) as f32 - 30.) / 48.)
                .collect();
            for n in [1, 2, 3, 8, 97] {
                let mut tmp = vec![0.; cols];
                for rows in [2, 1, 3, 5, 6, 7] {
                    let w = &bytes[..rows * stride];
                    let expected = std::cell::RefCell::new(vec![f32::NAN; n * rows]);
                    let actual = std::cell::RefCell::new(vec![f32::NAN; n * rows]);
                    run_strip(w, stride, &x, n, &mut vec![0.; cols], |r, m, v| {
                        expected.borrow_mut()[m * rows + r] = v
                    });
                    // SAFETY: AVX2 was checked and all row dimensions are valid.
                    unsafe {
                        avx_strip(w, stride, &x, n, &mut tmp, |r, m, v| {
                            actual.borrow_mut()[m * rows + r] = v
                        })
                    }
                    assert!(
                        expected
                            .borrow()
                            .iter()
                            .zip(actual.borrow().iter())
                            .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
                        "cols={cols} rows={rows} tokens={n}"
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_pairs_match_portable_for_odd_rows_and_prompt_tails() {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        for cols in [32, 96, 160, 896, 4864] {
            let stride = cols / 32 * 34;
            let mut bytes: Vec<_> = (0..7 * stride).map(|i| (i * 37 + i / 31) as u8).collect();
            for (i, b) in bytes.as_chunks_mut::<34>().0.iter_mut().enumerate() {
                b[1] = ((i % 18) + 22) as u8;
            }
            let x: Vec<_> = (0..cols * 17)
                .map(|i| ((i * 47 % 89) as f32 - 30.) / 48.)
                .collect();
            for n in [1, 2, 3, 9, 17] {
                let mut tmp = vec![0.; cols];
                for rows in [2, 1, 3, 5, 6, 7] {
                    let w = &bytes[..rows * stride];
                    let expected = std::cell::RefCell::new(vec![f32::NAN; n * rows]);
                    let actual = std::cell::RefCell::new(vec![f32::NAN; n * rows]);
                    run_strip(w, stride, &x, n, &mut vec![0.; cols], |r, m, v| {
                        expected.borrow_mut()[m * rows + r] = v
                    });
                    unsafe {
                        neon_strip(w, stride, &x, n, &mut tmp, |r, m, v| {
                            actual.borrow_mut()[m * rows + r] = v
                        })
                    }
                    assert!(
                        expected
                            .borrow()
                            .iter()
                            .zip(actual.borrow().iter())
                            .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
                        "cols={cols} rows={rows} tokens={n}"
                    );
                }
            }
        }
    }
}
