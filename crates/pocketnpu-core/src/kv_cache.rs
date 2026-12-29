//! Pre-allocated `F16`/`Q8_0` KV cache and tiled online-softmax GQA attention.
//!
//! Avoids any dynamic reallocation during token generation and computes exact causal attention
//! in fixed `KV_TILE = 64` chunks so attention scratch memory stays constant regardless of context length.

use crate::bench::f32_dot_row;
use crate::kernels::{f16_to_f32, f32_to_f16, KernelError};
use crate::loader::{LoaderError, MappedGgufFile, MemoryGatePolicy};
use crate::memory::KvCacheDtype;
use crate::pool::ClusterPool;
use pocketnpu_hw::memory::MemoryProfile;

/// KV tile size for online-softmax FlashAttention-style accumulation.
pub const KV_TILE: usize = 64;
/// Query tile size for prefill GQA batching across cached KV tiles.
pub const PREFILL_TILE_Q: usize = 64;

const MAX_STACK_HEAD_DIM: usize = 256;

/// Errors returned by KV cache allocation, bounds checking, or attention execution.
#[derive(Debug)]
pub enum KvCacheError {
    InvalidShape(String),
    OutOfCapacity {
        requested_end: usize,
        max_seq_len: usize,
    },
    MemoryGate(LoaderError),
    Kernel(KernelError),
}

impl From<LoaderError> for KvCacheError {
    fn from(e: LoaderError) -> Self {
        Self::MemoryGate(e)
    }
}

impl From<KernelError> for KvCacheError {
    fn from(e: KernelError) -> Self {
        Self::Kernel(e)
    }
}

impl std::fmt::Display for KvCacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidShape(msg) => write!(f, "invalid KV cache shape: {msg}"),
            Self::OutOfCapacity {
                requested_end,
                max_seq_len,
            } => write!(
                f,
                "KV cache overflow: sequence end {requested_end} exceeds max_seq_len {max_seq_len}"
            ),
            Self::MemoryGate(e) => write!(f, "KV cache budget check failed: {e}"),
            Self::Kernel(e) => write!(f, "attention kernel error: {e}"),
        }
    }
}

impl std::error::Error for KvCacheError {}

/// Fixed-capacity pre-allocated K/V cache across all Transformer layers.
///
/// Storage layout `[layer][kv_head][pos][slot_bytes]` keeps sequential KV scans
/// (`pos = 0..valid_len`) contiguous per head in L1/L2 cache.
pub struct KvCache {
    n_layers: usize,
    max_seq_len: usize,
    n_kv_heads: usize,
    head_dim: usize,
    dtype: KvCacheDtype,
    slot_bytes: usize,
    k_buf: Vec<u8>,
    v_buf: Vec<u8>,
    k_scales: Vec<f32>,
    k_mu: Vec<f32>,
    k_head_scaled: Vec<u8>,
    seq_len: usize,
}

impl KvCache {
    /// Allocate a fixed-capacity KV cache directly (`F16` or symmetric `Q8_0`).
    pub fn new(
        n_layers: usize,
        max_seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        dtype: KvCacheDtype,
    ) -> Result<Self, KvCacheError> {
        Self::allocate(n_layers, max_seq_len, n_kv_heads, head_dim, dtype, None)
    }

    /// Allocate a fixed-capacity KV cache after checking total footprint against `MemoryGatePolicy`.
    pub fn new_checked(
        n_layers: usize,
        max_seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        dtype: KvCacheDtype,
        mem: &MemoryProfile,
        policy: MemoryGatePolicy,
    ) -> Result<Self, KvCacheError> {
        Self::allocate(
            n_layers,
            max_seq_len,
            n_kv_heads,
            head_dim,
            dtype,
            Some((mem, policy)),
        )
    }

    fn allocate(
        n_layers: usize,
        max_seq_len: usize,
        n_kv_heads: usize,
        head_dim: usize,
        dtype: KvCacheDtype,
        gate: Option<(&MemoryProfile, MemoryGatePolicy)>,
    ) -> Result<Self, KvCacheError> {
        if n_layers == 0 || max_seq_len == 0 || n_kv_heads == 0 || head_dim == 0 {
            return Err(KvCacheError::InvalidShape(
                "n_layers, max_seq_len, n_kv_heads, and head_dim must all be > 0".to_string(),
            ));
        }
        let overflow = || KvCacheError::InvalidShape("KV cache byte size overflow".to_string());
        let slot_bytes = match dtype {
            KvCacheDtype::F16 => head_dim.checked_mul(2),
            KvCacheDtype::Q8_0 => head_dim.div_ceil(32).checked_mul(34),
        }
        .ok_or_else(overflow)?;
        let buffer_bytes = n_layers
            .checked_mul(n_kv_heads)
            .and_then(|n| n.checked_mul(max_seq_len))
            .and_then(|n| n.checked_mul(slot_bytes))
            .ok_or_else(overflow)?;
        // The combined size must fit usize, so each equal-sized buffer also
        // fits the isize::MAX per-allocation limit. Validate before either Vec.
        let total = buffer_bytes.checked_mul(2).ok_or_else(overflow)?;
        let scale_len = if dtype == KvCacheDtype::Q8_0 {
            n_layers
                .checked_mul(n_kv_heads)
                .and_then(|n| n.checked_mul(head_dim))
                .ok_or_else(overflow)?
        } else {
            0
        };
        let flag_len = if dtype == KvCacheDtype::Q8_0 {
            n_layers.checked_mul(n_kv_heads).ok_or_else(overflow)?
        } else {
            0
        };
        // Account for both per-channel calibration vectors and the per-head
        // flags before allocating either cache buffer.
        let total = scale_len
            .checked_mul(2 * std::mem::size_of::<f32>())
            .and_then(|n| n.checked_add(flag_len))
            .and_then(|n| n.checked_add(total))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(overflow)?;
        if let Some((mem, policy)) = gate {
            MappedGgufFile::check_budget(total as u64, mem, policy)?;
        }
        Ok(Self {
            n_layers,
            max_seq_len,
            n_kv_heads,
            head_dim,
            dtype,
            slot_bytes,
            k_buf: vec![0u8; buffer_bytes],
            v_buf: vec![0u8; buffer_bytes],
            k_scales: vec![1.0f32; scale_len],
            k_mu: vec![0.0f32; scale_len],
            k_head_scaled: vec![0u8; flag_len],
            seq_len: 0,
        })
    }

    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn dtype(&self) -> KvCacheDtype {
        self.dtype
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Heap bytes reserved by K, V and the Q8 calibration tables.
    pub fn allocated_bytes(&self) -> usize {
        self.k_buf.len()
            + self.v_buf.len()
            + std::mem::size_of_val(self.k_scales.as_slice())
            + std::mem::size_of_val(self.k_mu.as_slice())
            + self.k_head_scaled.len()
    }

    /// Reset active sequence length to 0 without freeing or reallocating backing buffers.
    pub fn reset(&mut self) {
        self.seq_len = 0;
        if !self.k_scales.is_empty() {
            self.k_scales.fill(1.0);
            self.k_mu.fill(0.0);
            self.k_head_scaled.fill(0);
        }
    }

    /// Advance committed token count after all layers complete for `tokens_added`.
    pub fn advance(&mut self, tokens_added: usize) -> Result<(), KvCacheError> {
        let next = self.seq_len.saturating_add(tokens_added);
        if next > self.max_seq_len {
            return Err(KvCacheError::OutOfCapacity {
                requested_end: next,
                max_seq_len: self.max_seq_len,
            });
        }
        self.seq_len = next;
        Ok(())
    }

    /// Set the active sequence length explicitly (clamped/checked against `max_seq_len`).
    pub fn set_seq_len(&mut self, len: usize) -> Result<(), KvCacheError> {
        if len > self.max_seq_len {
            return Err(KvCacheError::OutOfCapacity {
                requested_end: len,
                max_seq_len: self.max_seq_len,
            });
        }
        self.seq_len = len;
        Ok(())
    }

    #[inline]
    fn slot_offset(&self, layer: usize, kv_head: usize, pos: usize) -> usize {
        // A flattened offset alone would let an invalid position alias the next head.
        assert!(
            layer < self.n_layers && kv_head < self.n_kv_heads && pos < self.max_seq_len,
            "KV slot index out of bounds"
        );
        ((layer * self.n_kv_heads + kv_head) * self.max_seq_len + pos) * self.slot_bytes
    }

    /// Append `seq_count` tokens of K and V (`[seq_count, n_kv_heads * head_dim]`) at `start_pos` for `layer`.
    pub fn append_kv(
        &mut self,
        layer: usize,
        start_pos: usize,
        seq_count: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), KvCacheError> {
        let _prof = crate::stage_profile::guard(crate::stage_profile::Stage::KvWrite);
        if layer >= self.n_layers {
            return Err(KvCacheError::InvalidShape(format!(
                "layer index {layer} >= n_layers {}",
                self.n_layers
            )));
        }
        let end = start_pos.saturating_add(seq_count);
        if end > self.max_seq_len {
            return Err(KvCacheError::OutOfCapacity {
                requested_end: end,
                max_seq_len: self.max_seq_len,
            });
        }
        let stride = self.n_kv_heads * self.head_dim;
        let expected = seq_count.saturating_mul(stride);
        if k.len() != expected || v.len() != expected {
            return Err(KvCacheError::InvalidShape(format!(
                "expected k/v len {expected}, got k={} v={}",
                k.len(),
                v.len()
            )));
        }

        if seq_count == 0 {
            return Ok(());
        }
        if self.dtype == KvCacheDtype::Q8_0 && start_pos == 0 {
            let head_base = layer * self.n_kv_heads;
            for kvh in 0..self.n_kv_heads {
                let hi = head_base + kvh;
                let s_off = hi * self.head_dim;
                self.k_head_scaled[hi] = u8::from(calibrate_head_scales(
                    k,
                    seq_count,
                    stride,
                    kvh * self.head_dim,
                    self.head_dim,
                    &mut self.k_scales[s_off..s_off + self.head_dim],
                    &mut self.k_mu[s_off..s_off + self.head_dim],
                ));
            }
        }

        let mut scaled_stack = [0.0f32; MAX_STACK_HEAD_DIM];
        let mut scaled_heap =
            if self.dtype == KvCacheDtype::Q8_0 && self.head_dim > MAX_STACK_HEAD_DIM {
                vec![0.0f32; self.head_dim]
            } else {
                Vec::new()
            };
        for t in 0..seq_count {
            let pos = start_pos + t;
            let row_base = t * stride;
            for kvh in 0..self.n_kv_heads {
                let src_start = row_base + kvh * self.head_dim;
                let k_head = &k[src_start..src_start + self.head_dim];
                let v_head = &v[src_start..src_start + self.head_dim];
                let off = self.slot_offset(layer, kvh, pos);
                if self.dtype == KvCacheDtype::Q8_0 {
                    let hi = layer * self.n_kv_heads + kvh;
                    if self.k_head_scaled[hi] != 0 {
                        let s_off = hi * self.head_dim;
                        let tmp: &mut [f32] = if self.head_dim <= MAX_STACK_HEAD_DIM {
                            &mut scaled_stack[..self.head_dim]
                        } else {
                            &mut scaled_heap[..self.head_dim]
                        };
                        shift_scale_div_into(
                            k_head,
                            &self.k_mu[s_off..s_off + self.head_dim],
                            &self.k_scales[s_off..s_off + self.head_dim],
                            tmp,
                        );
                        encode_kv_slot(
                            self.dtype,
                            tmp,
                            &mut self.k_buf[off..off + self.slot_bytes],
                        );
                    } else {
                        encode_kv_slot(
                            self.dtype,
                            k_head,
                            &mut self.k_buf[off..off + self.slot_bytes],
                        );
                    }
                    encode_kv_slot(
                        self.dtype,
                        v_head,
                        &mut self.v_buf[off..off + self.slot_bytes],
                    );
                } else {
                    encode_kv_slot(
                        self.dtype,
                        k_head,
                        &mut self.k_buf[off..off + self.slot_bytes],
                    );
                    encode_kv_slot(
                        self.dtype,
                        v_head,
                        &mut self.v_buf[off..off + self.slot_bytes],
                    );
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn k_scales_for(&self, layer: usize, kv_head: usize) -> Option<(&[f32], &[f32])> {
        if self.dtype != KvCacheDtype::Q8_0 {
            return None;
        }
        let hi = layer * self.n_kv_heads + kv_head;
        (self.k_head_scaled[hi] != 0).then(|| {
            let s_off = hi * self.head_dim;
            (
                &self.k_scales[s_off..s_off + self.head_dim],
                &self.k_mu[s_off..s_off + self.head_dim],
            )
        })
    }

    #[inline]
    fn dot_k_raw(&self, layer: usize, kv_head: usize, pos: usize, q_head: &[f32]) -> f32 {
        let off = self.slot_offset(layer, kv_head, pos);
        let slot = &self.k_buf[off..off + self.slot_bytes];
        dot_kv_slot(self.dtype, slot, &q_head[..self.head_dim], self.head_dim)
    }

    #[inline]
    fn accum_v_raw(&self, layer: usize, kv_head: usize, pos: usize, weight: f32, acc: &mut [f32]) {
        let off = self.slot_offset(layer, kv_head, pos);
        let slot = &self.v_buf[off..off + self.slot_bytes];
        accum_kv_slot(
            self.dtype,
            slot,
            weight,
            &mut acc[..self.head_dim],
            self.head_dim,
        );
    }

    /// Compute the dot product of the first head of the query and one key.
    /// Panics on an invalid cache coordinate or a short query.
    #[inline]
    pub fn dot_k(&self, layer: usize, kv_head: usize, pos: usize, q_head: &[f32]) -> f32 {
        if let Some((scales, mu)) = self.k_scales_for(layer, kv_head) {
            let bias = f32_dot_row(&q_head[..self.head_dim], mu);
            if self.head_dim <= MAX_STACK_HEAD_DIM {
                let mut q_scaled = [0.0f32; MAX_STACK_HEAD_DIM];
                let q_slice = &mut q_scaled[..self.head_dim];
                scale_mul_into(&q_head[..self.head_dim], scales, q_slice);
                return self.dot_k_raw(layer, kv_head, pos, q_slice) + bias;
            }
            let mut q_scaled = vec![0.0f32; self.head_dim];
            scale_mul_into(&q_head[..self.head_dim], scales, &mut q_scaled);
            return self.dot_k_raw(layer, kv_head, pos, &q_scaled) + bias;
        }
        self.dot_k_raw(layer, kv_head, pos, q_head)
    }

    /// Accumulate `weight * V[layer, kv_head, pos]` into `acc[0..head_dim]`.
    /// Panics on an invalid cache coordinate or a short accumulator.
    #[inline]
    pub fn accum_v(&self, layer: usize, kv_head: usize, pos: usize, weight: f32, acc: &mut [f32]) {
        self.accum_v_raw(layer, kv_head, pos, weight, acc);
    }

    /// Read and dequantize one cached K vector into `out[0..head_dim]`.
    pub fn read_k_f32(&self, layer: usize, kv_head: usize, pos: usize, out: &mut [f32]) {
        let off = self.slot_offset(layer, kv_head, pos);
        decode_kv_slot(
            self.dtype,
            &self.k_buf[off..off + self.slot_bytes],
            &mut out[..self.head_dim],
        );
        if let Some((scales, mu)) = self.k_scales_for(layer, kv_head) {
            scale_mul_add_inplace(&mut out[..self.head_dim], scales, mu);
        }
    }

    /// Read and dequantize one cached V vector into `out[0..head_dim]`.
    pub fn read_v_f32(&self, layer: usize, kv_head: usize, pos: usize, out: &mut [f32]) {
        let off = self.slot_offset(layer, kv_head, pos);
        decode_kv_slot(
            self.dtype,
            &self.v_buf[off..off + self.slot_bytes],
            &mut out[..self.head_dim],
        );
    }
}

/// Calibrate per-channel SmoothQuant-style KV scales and DC bias `mu_out`
/// for constant-bias outlier channels when a head exhibits extreme channel imbalance.
/// Returns `false` (leaving `scales_out` = 1.0, `mu_out` = 0.0) when balanced.
fn calibrate_head_scales(
    data: &[f32],
    seq_count: usize,
    stride: usize,
    head_off: usize,
    head_dim: usize,
    scales_out: &mut [f32],
    mu_out: &mut [f32],
) -> bool {
    let mut mins_stack = [f32::INFINITY; MAX_STACK_HEAD_DIM];
    let mut maxs_stack = [f32::NEG_INFINITY; MAX_STACK_HEAD_DIM];
    let mut mins_heap = if head_dim > MAX_STACK_HEAD_DIM {
        vec![f32::INFINITY; head_dim]
    } else {
        Vec::new()
    };
    let mut maxs_heap = if head_dim > MAX_STACK_HEAD_DIM {
        vec![f32::NEG_INFINITY; head_dim]
    } else {
        Vec::new()
    };
    let mins: &mut [f32] = if head_dim <= MAX_STACK_HEAD_DIM {
        &mut mins_stack[..head_dim]
    } else {
        &mut mins_heap
    };
    let maxs: &mut [f32] = if head_dim <= MAX_STACK_HEAD_DIM {
        &mut maxs_stack[..head_dim]
    } else {
        &mut maxs_heap
    };
    for t in 0..seq_count {
        let row = &data[t * stride + head_off..t * stride + head_off + head_dim];
        for ((mn, mx), &v) in mins.iter_mut().zip(maxs.iter_mut()).zip(row.iter()) {
            if v < *mn {
                *mn = v;
            }
            if v > *mx {
                *mx = v;
            }
        }
    }
    for ((sc, &mn), &mx) in scales_out.iter_mut().zip(mins.iter()).zip(maxs.iter()) {
        *sc = mn.abs().max(mx.abs());
    }
    let mut stack_sorted = [0.0f32; MAX_STACK_HEAD_DIM];
    let mut heap_sorted = if head_dim > MAX_STACK_HEAD_DIM {
        scales_out.to_vec()
    } else {
        Vec::new()
    };
    let sorted: &mut [f32] = if head_dim <= MAX_STACK_HEAD_DIM {
        let s = &mut stack_sorted[..head_dim];
        s.copy_from_slice(scales_out);
        s
    } else {
        &mut heap_sorted
    };
    sorted.sort_by(|a, b| a.total_cmp(b));
    let med = sorted[head_dim / 2];
    let p75 = sorted[(head_dim * 3 / 4).min(head_dim - 1)];
    let global_max = sorted[head_dim - 1];
    if global_max == 0.0 || global_max <= 3.0 * p75 {
        scales_out.fill(1.0);
        mu_out.fill(0.0);
        return false;
    }
    let floor = if med > 0.0 {
        med * if seq_count >= 2 { 0.1 } else { 0.25 }
    } else {
        (global_max * 0.05).max(1e-6)
    };
    mu_out.fill(0.0);
    for d in 0..head_dim {
        if seq_count >= 4 {
            let mid = 0.5 * (mins[d] + maxs[d]);
            let span = maxs[d] - mins[d];
            if mid.abs() > 2.0 * med && span < 0.5 * mid.abs() {
                mu_out[d] = mid;
                scales_out[d] = span.max(floor);
                continue;
            }
        }
        if scales_out[d] < floor {
            scales_out[d] = floor;
        }
    }
    true
}

#[inline]
fn shift_scale_div_into(src: &[f32], mu: &[f32], scales: &[f32], dst: &mut [f32]) {
    for (((d, &v), &m), &s) in dst
        .iter_mut()
        .zip(src.iter())
        .zip(mu.iter())
        .zip(scales.iter())
    {
        *d = (v - m) / s;
    }
}

#[inline]
fn scale_mul_into(src: &[f32], scales: &[f32], dst: &mut [f32]) {
    for ((d, &v), &s) in dst.iter_mut().zip(src.iter()).zip(scales.iter()) {
        *d = v * s;
    }
}

#[inline]
fn scale_mul_add_inplace(buf: &mut [f32], scales: &[f32], mu: &[f32]) {
    for ((v, &s), &m) in buf.iter_mut().zip(scales.iter()).zip(mu.iter()) {
        *v = *v * s + m;
    }
}

fn encode_kv_slot(dtype: KvCacheDtype, src: &[f32], dst: &mut [u8]) {
    match dtype {
        KvCacheDtype::F16 => {
            for (i, &val) in src.iter().enumerate() {
                let bits = f32_to_f16(val).to_le_bytes();
                dst[2 * i] = bits[0];
                dst[2 * i + 1] = bits[1];
            }
        }
        KvCacheDtype::Q8_0 => {
            let nblocks = src.len().div_ceil(32);
            for b in 0..nblocks {
                let start = b * 32;
                let end = (start + 32).min(src.len());
                let mut amax = 0.0f32;
                for &v in &src[start..end] {
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
                let d = amax / 127.0f32;
                let d_bits = f32_to_f16(d);
                let d_q = f16_to_f32(d_bits);
                let id = if d_q > 0.0 { 1.0f32 / d_q } else { 0.0 };
                let out_blk = &mut dst[b * 34..(b + 1) * 34];
                let d_bytes = d_bits.to_le_bytes();
                out_blk[0] = d_bytes[0];
                out_blk[1] = d_bytes[1];
                for j in 0..32 {
                    let v = if start + j < src.len() {
                        src[start + j]
                    } else {
                        0.0
                    };
                    let q = (v * id).round_ties_even().clamp(-127.0, 127.0) as i8;
                    out_blk[2 + j] = q as u8;
                }
            }
        }
    }
}

fn decode_kv_slot(dtype: KvCacheDtype, src: &[u8], out: &mut [f32]) {
    let head_dim = out.len();
    match dtype {
        KvCacheDtype::F16 => {
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("neon") {
                    unsafe {
                        use std::arch::aarch64::*;
                        let mut i = 0usize;
                        while i + 4 <= head_dim {
                            let bits =
                                core::ptr::read_unaligned(src.as_ptr().add(2 * i) as *const u64);
                            let converted: float32x4_t;
                            core::arch::asm!(
                                "fcvtl {dst:v}.4s, {src:v}.4h",
                                dst = out(vreg) converted,
                                src = in(vreg) f64::from_bits(bits),
                                options(pure, nomem, nostack)
                            );
                            vst1q_f32(out.as_mut_ptr().add(i), converted);
                            i += 4;
                        }
                        while i < head_dim {
                            let bits = u16::from_le_bytes([src[2 * i], src[2 * i + 1]]);
                            *out.get_unchecked_mut(i) = f16_to_f32(bits);
                            i += 1;
                        }
                    }
                    return;
                }
            }
            for (i, o) in out.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([src[2 * i], src[2 * i + 1]]);
                *o = f16_to_f32(bits);
            }
        }
        KvCacheDtype::Q8_0 => {
            let nblocks = head_dim.div_ceil(32);
            #[cfg(target_arch = "aarch64")]
            {
                if std::arch::is_aarch64_feature_detected!("neon") && head_dim == nblocks * 32 {
                    unsafe {
                        use std::arch::aarch64::*;
                        for b in 0..nblocks {
                            let blk = src.as_ptr().add(b * 34);
                            let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
                            let vd = vdupq_n_f32(d);
                            let qp = blk.add(2).cast::<i8>();
                            let dst = out.as_mut_ptr().add(b * 32);
                            for half in 0..2 {
                                let v8 = vld1q_s8(qp.add(half * 16));
                                let v16_lo = vmovl_s8(vget_low_s8(v8));
                                let v16_hi = vmovl_high_s8(v8);
                                let f0 =
                                    vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_lo))), vd);
                                let f1 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(v16_lo)), vd);
                                let f2 =
                                    vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16_hi))), vd);
                                let f3 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(v16_hi)), vd);
                                vst1q_f32(dst.add(half * 16), f0);
                                vst1q_f32(dst.add(half * 16 + 4), f1);
                                vst1q_f32(dst.add(half * 16 + 8), f2);
                                vst1q_f32(dst.add(half * 16 + 12), f3);
                            }
                        }
                    }
                    return;
                }
            }
            for b in 0..nblocks {
                let blk = &src[b * 34..(b + 1) * 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let base = b * 32;
                let take = (head_dim - base).min(32);
                for j in 0..take {
                    out[base + j] = d * ((blk[2 + j] as i8) as f32);
                }
            }
        }
    }
}

// Widen four binary16 cache entries directly into a vector register.
// The caller must provide at least eight readable bytes.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_half4(ptr: *const u8) -> std::arch::aarch64::float32x4_t {
    let bits = core::ptr::read_unaligned(ptr.cast::<u64>());
    let out;
    core::arch::asm!(
        "fcvtl {d:v}.4s, {s:v}.4h",
        d = out(vreg) out,
        s = in(vreg) f64::from_bits(bits),
        options(pure, nomem, nostack)
    );
    out
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::needless_range_loop)]
#[inline]
unsafe fn dot_kv_slot_f16_group_neon(
    slot: &[u8],
    q_base: *const f32,
    head_dim: usize,
    group_size: usize,
    dots_out: &mut [f32],
) {
    use std::arch::aarch64::*;
    if !head_dim.is_multiple_of(16) || group_size > 16 {
        for g in 0..group_size {
            let q = std::slice::from_raw_parts(q_base.add(g * head_dim), head_dim);
            dots_out[g] = dot_kv_slot(KvCacheDtype::F16, slot, q, head_dim);
        }
        return;
    }
    let mut acc_f64 = [0.0f64; 16];
    let sp = slot.as_ptr();
    for start in (0..head_dim).step_by(64) {
        let mut s0 = [vdupq_n_f32(0.0); 16];
        let mut s1 = [vdupq_n_f32(0.0); 16];
        let mut s2 = [vdupq_n_f32(0.0); 16];
        let mut s3 = [vdupq_n_f32(0.0); 16];
        let end = (start + 64).min(head_dim);
        for i in (start..end).step_by(16) {
            let k0 = load_half4(sp.add(i * 2));
            let k1 = load_half4(sp.add((i + 4) * 2));
            let k2 = load_half4(sp.add((i + 8) * 2));
            let k3 = load_half4(sp.add((i + 12) * 2));
            for g in 0..group_size {
                let qp = q_base.add(g * head_dim + i);
                s0[g] = vfmaq_f32(s0[g], vld1q_f32(qp), k0);
                s1[g] = vfmaq_f32(s1[g], vld1q_f32(qp.add(4)), k1);
                s2[g] = vfmaq_f32(s2[g], vld1q_f32(qp.add(8)), k2);
                s3[g] = vfmaq_f32(s3[g], vld1q_f32(qp.add(12)), k3);
            }
        }
        for g in 0..group_size {
            acc_f64[g] += f64::from(vaddvq_f32(vaddq_f32(
                vaddq_f32(s0[g], s2[g]),
                vaddq_f32(s1[g], s3[g]),
            )));
        }
    }
    for g in 0..group_size {
        dots_out[g] = acc_f64[g] as f32;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::needless_range_loop)]
#[inline]
unsafe fn accum_kv_slot_f16_group_neon(
    slot: &[u8],
    weights: &[f32],
    acc_base: *mut f32,
    head_dim: usize,
    group_size: usize,
) {
    use std::arch::aarch64::*;
    if !head_dim.is_multiple_of(4) {
        for g in 0..group_size {
            let acc = std::slice::from_raw_parts_mut(acc_base.add(g * head_dim), head_dim);
            accum_kv_slot(KvCacheDtype::F16, slot, weights[g], acc, head_dim);
        }
        return;
    }
    let sp = slot.as_ptr();
    for i in (0..head_dim).step_by(4) {
        let v = load_half4(sp.add(i * 2));
        for g in 0..group_size {
            let dst = acc_base.add(g * head_dim + i);
            let vw = vdupq_n_f32(weights[g]);
            vst1q_f32(dst, vfmaq_f32(vld1q_f32(dst), v, vw));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_kv_slot_f16_avx2(slot: *const u8, q: *const f32, head_dim: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= head_dim {
        let k0 = _mm256_cvtph_ps(_mm_loadu_si128(slot.add(i * 2).cast()));
        let k1 = _mm256_cvtph_ps(_mm_loadu_si128(slot.add((i + 8) * 2).cast()));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i)), k0, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i + 8)), k1, a1);
        i += 16;
    }
    while i + 8 <= head_dim {
        let k0 = _mm256_cvtph_ps(_mm_loadu_si128(slot.add(i * 2).cast()));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(i)), k0, a0);
        i += 8;
    }
    let sum = _mm256_add_ps(a0, a1);
    let r = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps::<1>(sum));
    let r = _mm_hadd_ps(r, r);
    let mut acc = _mm_cvtss_f32(_mm_hadd_ps(r, r));
    while i < head_dim {
        let bits = u16::from_le_bytes([*slot.add(2 * i), *slot.add(2 * i + 1)]);
        acc += *q.add(i) * f16_to_f32(bits);
        i += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn accum_kv_slot_f16_avx2(slot: *const u8, weight: f32, acc: *mut f32, head_dim: usize) {
    use std::arch::x86_64::*;
    let vw = _mm256_set1_ps(weight);
    let mut i = 0usize;
    while i + 8 <= head_dim {
        let v = _mm256_cvtph_ps(_mm_loadu_si128(slot.add(i * 2).cast()));
        let cur = _mm256_loadu_ps(acc.add(i));
        _mm256_storeu_ps(acc.add(i), _mm256_fmadd_ps(v, vw, cur));
        i += 8;
    }
    while i < head_dim {
        let bits = u16::from_le_bytes([*slot.add(2 * i), *slot.add(2 * i + 1)]);
        *acc.add(i) += weight * f16_to_f32(bits);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_kv_slot_f16_group_avx2(
    slot: *const u8,
    q_base: *const f32,
    head_dim: usize,
    group_size: usize,
    dots_out: &mut [f32],
) {
    use std::arch::x86_64::*;
    if !head_dim.is_multiple_of(16) || group_size > 16 {
        for (g, out_slot) in dots_out.iter_mut().enumerate().take(group_size) {
            *out_slot = dot_kv_slot_f16_avx2(slot, q_base.add(g * head_dim), head_dim);
        }
        return;
    }
    let mut a0 = [_mm256_setzero_ps(); 16];
    let mut a1 = [_mm256_setzero_ps(); 16];
    for i in (0..head_dim).step_by(16) {
        let k0 = _mm256_cvtph_ps(_mm_loadu_si128(slot.add(i * 2).cast()));
        let k1 = _mm256_cvtph_ps(_mm_loadu_si128(slot.add((i + 8) * 2).cast()));
        for g in 0..group_size {
            let qp = q_base.add(g * head_dim + i);
            a0[g] = _mm256_fmadd_ps(_mm256_loadu_ps(qp), k0, a0[g]);
            a1[g] = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(8)), k1, a1[g]);
        }
    }
    for g in 0..group_size {
        let sum = _mm256_add_ps(a0[g], a1[g]);
        let r = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps::<1>(sum));
        let r = _mm_hadd_ps(r, r);
        dots_out[g] = _mm_cvtss_f32(_mm_hadd_ps(r, r));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn accum_kv_slot_f16_group_avx2(
    slot: *const u8,
    weights: &[f32],
    acc_base: *mut f32,
    head_dim: usize,
    group_size: usize,
) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= head_dim {
        let v = _mm256_cvtph_ps(_mm_loadu_si128(slot.add(i * 2).cast()));
        for (g, &wt) in weights.iter().enumerate().take(group_size) {
            let dst = acc_base.add(g * head_dim + i);
            let vw = _mm256_set1_ps(wt);
            _mm256_storeu_ps(dst, _mm256_fmadd_ps(v, vw, _mm256_loadu_ps(dst)));
        }
        i += 8;
    }
    while i < head_dim {
        let bits = u16::from_le_bytes([*slot.add(2 * i), *slot.add(2 * i + 1)]);
        let fv = f16_to_f32(bits);
        for (g, &wt) in weights.iter().enumerate().take(group_size) {
            let dst = acc_base.add(g * head_dim + i);
            *dst += wt * fv;
        }
        i += 1;
    }
}

#[inline]
fn dot_kv_slot(dtype: KvCacheDtype, slot: &[u8], q_head: &[f32], head_dim: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if dtype == KvCacheDtype::F16
        && q_head.len() == head_dim
        && crate::kernels_x86::has_avx2_fma()
        && std::arch::is_x86_feature_detected!("f16c")
    {
        assert!(head_dim * 2 <= slot.len());
        return unsafe { dot_kv_slot_f16_avx2(slot.as_ptr(), q_head.as_ptr(), head_dim) };
    }
    #[cfg(target_arch = "aarch64")]
    if dtype == KvCacheDtype::F16 && head_dim.is_multiple_of(16) && q_head.len() == head_dim {
        assert!(head_dim <= slot.len() / 2);
        // Widen each partial dot after 64 elements. Keep the four partial
        // sums independent and convert F16 keys directly in registers.
        unsafe {
            use std::arch::aarch64::*;
            let mut dot = 0.0f64;
            for start in (0..head_dim).step_by(64) {
                let mut sums = [vdupq_n_f32(0.0); 4];
                for i in (start..(start + 64).min(head_dim)).step_by(16) {
                    for (j, sum) in sums.iter_mut().enumerate() {
                        let k = i + j * 4;
                        *sum = vfmaq_f32(
                            *sum,
                            vld1q_f32(q_head.as_ptr().add(k)),
                            load_half4(slot.as_ptr().add(k * 2)),
                        );
                    }
                }
                dot += f64::from(vaddvq_f32(vaddq_f32(
                    vaddq_f32(sums[0], sums[2]),
                    vaddq_f32(sums[1], sums[3]),
                )));
            }
            return dot as f32;
        }
    }
    if head_dim <= MAX_STACK_HEAD_DIM {
        let mut scratch = [0.0f32; MAX_STACK_HEAD_DIM];
        let k_slice = &mut scratch[..head_dim];
        decode_kv_slot(dtype, slot, k_slice);
        return f32_dot_row(q_head, k_slice);
    }
    let mut sum = 0.0f32;
    match dtype {
        KvCacheDtype::F16 => {
            for i in 0..head_dim {
                let kv = f16_to_f32(u16::from_le_bytes([slot[2 * i], slot[2 * i + 1]]));
                sum += q_head[i] * kv;
            }
        }
        KvCacheDtype::Q8_0 => {
            let nblocks = head_dim.div_ceil(32);
            for b in 0..nblocks {
                let blk = &slot[b * 34..(b + 1) * 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let base = b * 32;
                let take = (head_dim - base).min(32);
                let mut block_sum = 0.0f32;
                for j in 0..take {
                    block_sum += q_head[base + j] * ((blk[2 + j] as i8) as f32);
                }
                sum += d * block_sum;
            }
        }
    }
    sum
}

#[inline]
fn accum_kv_slot(dtype: KvCacheDtype, slot: &[u8], weight: f32, acc: &mut [f32], head_dim: usize) {
    #[cfg(target_arch = "x86_64")]
    if dtype == KvCacheDtype::F16
        && acc.len() == head_dim
        && crate::kernels_x86::has_avx2_fma()
        && std::arch::is_x86_feature_detected!("f16c")
    {
        assert!(head_dim * 2 <= slot.len());
        unsafe { accum_kv_slot_f16_avx2(slot.as_ptr(), weight, acc.as_mut_ptr(), head_dim) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if dtype == KvCacheDtype::F16 && head_dim.is_multiple_of(4) && acc.len() == head_dim {
        assert!(head_dim <= slot.len() / 2);
        // Widen each V vector once, immediately consuming it in the weighted sum.
        unsafe {
            use std::arch::aarch64::*;
            let w = vdupq_n_f32(weight);
            for i in (0..head_dim).step_by(4) {
                let dst = acc.as_mut_ptr().add(i);
                let value = load_half4(slot.as_ptr().add(i * 2));
                vst1q_f32(dst, vfmaq_f32(vld1q_f32(dst), value, w));
            }
        }
        return;
    }
    if head_dim <= MAX_STACK_HEAD_DIM {
        let mut scratch = [0.0f32; MAX_STACK_HEAD_DIM];
        let v_slice = &mut scratch[..head_dim];
        decode_kv_slot(dtype, slot, v_slice);
        accum_weighted_f32(acc, v_slice, weight);
        return;
    }
    match dtype {
        KvCacheDtype::F16 => {
            for i in 0..head_dim {
                let vv = f16_to_f32(u16::from_le_bytes([slot[2 * i], slot[2 * i + 1]]));
                acc[i] += weight * vv;
            }
        }
        KvCacheDtype::Q8_0 => {
            let nblocks = head_dim.div_ceil(32);
            for b in 0..nblocks {
                let blk = &slot[b * 34..(b + 1) * 34];
                let wd = weight * f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let base = b * 32;
                let take = (head_dim - base).min(32);
                for j in 0..take {
                    acc[base + j] += wd * ((blk[2 + j] as i8) as f32);
                }
            }
        }
    }
}

#[inline]
fn accum_weighted_f32(acc: &mut [f32], v: &[f32], weight: f32) {
    // Both scalar and NEON paths must consume exactly one decoded head.
    assert_eq!(acc.len(), v.len());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            unsafe {
                use std::arch::aarch64::*;
                let n = acc.len();
                let vw = vdupq_n_f32(weight);
                let mut i = 0usize;
                while i + 4 <= n {
                    let va = vld1q_f32(acc.as_ptr().add(i));
                    let vv = vld1q_f32(v.as_ptr().add(i));
                    vst1q_f32(acc.as_mut_ptr().add(i), vfmaq_f32(va, vv, vw));
                    i += 4;
                }
                while i < n {
                    *acc.get_unchecked_mut(i) += weight * *v.get_unchecked(i);
                    i += 1;
                }
            }
            return;
        }
    }
    for (a, &vv) in acc.iter_mut().zip(v.iter()) {
        *a += weight * vv;
    }
}

// The Windows F16 flash path rounds the query once and retains a half
// accumulator across positions. Perform products in F32 and narrow on store.
#[inline]
fn attention_exp(x: f32) -> f32 {
    #[cfg(all(target_arch = "x86_64", windows))]
    {
        crate::ops::windows_math::exp(x)
    }
    #[cfg(not(all(target_arch = "x86_64", windows)))]
    {
        x.exp()
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct HalfSplitPartial {
    peak: [f32; 8],
    denom: [f32; 8],
    sum: [[f32; MAX_STACK_HEAD_DIM]; 8],
}

#[cfg(target_arch = "x86_64")]
impl HalfSplitPartial {
    const EMPTY: Self = Self {
        peak: [f32::NEG_INFINITY; 8],
        denom: [0.0f32; 8],
        sum: [[0.0f32; MAX_STACK_HEAD_DIM]; 8],
    };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
unsafe fn half_attention_group_x86_core(
    kv: &KvCache,
    layer: usize,
    kvh: usize,
    q_group: &[f32],
    head_dim: usize,
    g_start: usize,
    g_end: usize,
    t_start: usize,
    t_end: usize,
    scale: f32,
    partial_out: Option<&mut HalfSplitPartial>,
    final_out: Option<*mut f32>,
) {
    use std::arch::x86_64::*;
    debug_assert!(
        head_dim <= MAX_STACK_HEAD_DIM
            && g_start <= g_end
            && g_end - g_start <= 8
            && head_dim.is_multiple_of(16)
    );
    let count = g_end - g_start;
    let mut query = [[0u16; MAX_STACK_HEAD_DIM]; 8];
    let mut sum = [[0u16; MAX_STACK_HEAD_DIM]; 8];
    let mut peak = [f32::NEG_INFINITY; 8];
    let mut denom = [0.0f32; 8];

    for slot in 0..count {
        let g = g_start + slot;
        let qp = q_group.as_ptr().add(g * head_dim);
        for i in (0..head_dim).step_by(8) {
            _mm_storeu_si128(
                query[slot].as_mut_ptr().add(i).cast(),
                _mm256_cvtps_ph::<0>(_mm256_loadu_ps(qp.add(i))),
            );
        }
    }

    for t in t_start..t_end {
        let off = kv.slot_offset(layer, kvh, t);
        let keys = kv.k_buf.as_ptr().add(off);
        let values = kv.v_buf.as_ptr().add(off);
        let mut p0 = [_mm256_setzero_ps(); 8];
        let mut p1 = [_mm256_setzero_ps(); 8];
        let mut p2 = [_mm256_setzero_ps(); 8];
        let mut p3 = [_mm256_setzero_ps(); 8];

        let mut i = 0usize;
        while i + 32 <= head_dim {
            let k0 = _mm256_cvtph_ps(_mm_loadu_si128(keys.add(i * 2).cast()));
            let k1 = _mm256_cvtph_ps(_mm_loadu_si128(keys.add((i + 8) * 2).cast()));
            let k2 = _mm256_cvtph_ps(_mm_loadu_si128(keys.add((i + 16) * 2).cast()));
            let k3 = _mm256_cvtph_ps(_mm_loadu_si128(keys.add((i + 24) * 2).cast()));
            for slot in 0..count {
                let qp = query[slot].as_ptr().add(i);
                p0[slot] =
                    _mm256_fmadd_ps(k0, _mm256_cvtph_ps(_mm_loadu_si128(qp.cast())), p0[slot]);
                p1[slot] = _mm256_fmadd_ps(
                    k1,
                    _mm256_cvtph_ps(_mm_loadu_si128(qp.add(8).cast())),
                    p1[slot],
                );
                p2[slot] = _mm256_fmadd_ps(
                    k2,
                    _mm256_cvtph_ps(_mm_loadu_si128(qp.add(16).cast())),
                    p2[slot],
                );
                p3[slot] = _mm256_fmadd_ps(
                    k3,
                    _mm256_cvtph_ps(_mm_loadu_si128(qp.add(24).cast())),
                    p3[slot],
                );
            }
            i += 32;
        }
        while i < head_dim {
            let k0 = _mm256_cvtph_ps(_mm_loadu_si128(keys.add(i * 2).cast()));
            let k1 = _mm256_cvtph_ps(_mm_loadu_si128(keys.add((i + 8) * 2).cast()));
            for slot in 0..count {
                let qp = query[slot].as_ptr().add(i);
                p0[slot] =
                    _mm256_fmadd_ps(k0, _mm256_cvtph_ps(_mm_loadu_si128(qp.cast())), p0[slot]);
                p1[slot] = _mm256_fmadd_ps(
                    k1,
                    _mm256_cvtph_ps(_mm_loadu_si128(qp.add(8).cast())),
                    p1[slot],
                );
            }
            i += 16;
        }

        let mut shifts = [1.0f32; 8];
        let mut ws = [0.0f32; 8];
        for slot in 0..count {
            let r = _mm256_add_ps(
                _mm256_add_ps(p0[slot], p2[slot]),
                _mm256_add_ps(p1[slot], p3[slot]),
            );
            let r = _mm_add_ps(_mm256_castps256_ps128(r), _mm256_extractf128_ps::<1>(r));
            let r = _mm_hadd_ps(r, r);
            let score = scale * _mm_cvtss_f32(_mm_hadd_ps(r, r));
            let (shift, w) = if score > peak[slot] {
                let sh = attention_exp(peak[slot] - score);
                peak[slot] = score;
                (sh, 1.0)
            } else {
                (1.0, attention_exp(score - peak[slot]))
            };
            denom[slot] = denom[slot].mul_add(shift, w);
            shifts[slot] = shift;
            ws[slot] = w;
        }

        for i in (0..head_dim).step_by(8) {
            let val = _mm256_cvtph_ps(_mm_loadu_si128(values.add(i * 2).cast()));
            for slot in 0..count {
                let dst = sum[slot].as_mut_ptr().add(i).cast::<__m128i>();
                let mut cur = _mm256_cvtph_ps(_mm_loadu_si128(dst));
                if shifts[slot] != 1.0 {
                    cur = _mm256_cvtph_ps(_mm256_cvtps_ph::<0>(_mm256_mul_ps(
                        cur,
                        _mm256_set1_ps(shifts[slot]),
                    )));
                }
                _mm_storeu_si128(
                    dst,
                    _mm256_cvtps_ph::<0>(_mm256_fmadd_ps(val, _mm256_set1_ps(ws[slot]), cur)),
                );
            }
        }
    }

    if let Some(out) = partial_out {
        out.peak[..count].copy_from_slice(&peak[..count]);
        out.denom[..count].copy_from_slice(&denom[..count]);
        for slot in 0..count {
            for i in (0..head_dim).step_by(8) {
                _mm256_storeu_ps(
                    out.sum[slot].as_mut_ptr().add(i),
                    _mm256_cvtph_ps(_mm_loadu_si128(sum[slot].as_ptr().add(i).cast())),
                );
            }
        }
    }
    if let Some(out_ptr) = final_out {
        for slot in 0..count {
            let g = g_start + slot;
            let inv = if denom[slot] > 0.0 {
                1.0 / denom[slot]
            } else {
                0.0
            };
            let vinv = _mm256_set1_ps(inv);
            let dst = out_ptr.add(g * head_dim);
            for i in (0..head_dim).step_by(8) {
                _mm256_storeu_ps(
                    dst.add(i),
                    _mm256_mul_ps(
                        _mm256_cvtph_ps(_mm_loadu_si128(sum[slot].as_ptr().add(i).cast())),
                        vinv,
                    ),
                );
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
unsafe fn half_attention_group_x86_range(
    kv: &KvCache,
    layer: usize,
    kvh: usize,
    q_group: &[f32],
    head_dim: usize,
    g_start: usize,
    g_end: usize,
    t_start: usize,
    t_end: usize,
    scale: f32,
    out: &mut HalfSplitPartial,
) {
    half_attention_group_x86_core(
        kv,
        layer,
        kvh,
        q_group,
        head_dim,
        g_start,
        g_end,
        t_start,
        t_end,
        scale,
        Some(out),
        None,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
unsafe fn half_attention_group_x86_heads(
    kv: &KvCache,
    layer: usize,
    kvh: usize,
    q_group: &[f32],
    head_dim: usize,
    g_start: usize,
    g_end: usize,
    limit: usize,
    scale: f32,
    out_ptr: *mut f32,
) {
    let mut lo = g_start;
    while lo < g_end {
        let hi = (lo + 8).min(g_end);
        half_attention_group_x86_core(
            kv,
            layer,
            kvh,
            q_group,
            head_dim,
            lo,
            hi,
            0,
            limit,
            scale,
            None,
            Some(out_ptr),
        );
        lo = hi;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
unsafe fn half_attention_group_x86(
    kv: &KvCache,
    layer: usize,
    kvh: usize,
    q_group: &[f32],
    head_dim: usize,
    group_size: usize,
    limit: usize,
    scale: f32,
    out_ptr: *mut f32,
) {
    half_attention_group_x86_heads(
        kv, layer, kvh, q_group, head_dim, 0, group_size, limit, scale, out_ptr,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn half_attention(
    kv: &KvCache,
    layer: usize,
    h: usize,
    q: &[f32],
    limit: usize,
    scale: f32,
    out: &mut [f32],
) -> f32 {
    use std::arch::x86_64::*;
    let n = q.len();
    let mut query = [0u16; MAX_STACK_HEAD_DIM];
    let mut sum = [0u16; MAX_STACK_HEAD_DIM];
    let mut peak = f32::NEG_INFINITY;
    let mut denom = 0.0f32;
    for i in (0..n).step_by(8) {
        _mm_storeu_si128(
            query.as_mut_ptr().add(i).cast(),
            _mm256_cvtps_ph::<0>(_mm256_loadu_ps(q.as_ptr().add(i))),
        );
    }
    for t in 0..limit {
        let off = kv.slot_offset(layer, h, t);
        let keys = &kv.k_buf[off..off + n * 2];
        let values = &kv.v_buf[off..off + n * 2];
        let mut partial = [_mm256_setzero_ps(); 4];
        for i in (0..n).step_by(32) {
            for (j, dot) in partial.iter_mut().enumerate() {
                let lane = i + 8 * j;
                let k = _mm256_cvtph_ps(_mm_loadu_si128(keys.as_ptr().add(lane * 2).cast()));
                let x = _mm256_cvtph_ps(_mm_loadu_si128(query.as_ptr().add(lane).cast()));
                *dot = _mm256_fmadd_ps(k, x, *dot);
            }
        }
        let r = _mm256_add_ps(
            _mm256_add_ps(partial[0], partial[2]),
            _mm256_add_ps(partial[1], partial[3]),
        );
        let r = _mm_add_ps(_mm256_castps256_ps128(r), _mm256_extractf128_ps::<1>(r));
        let r = _mm_hadd_ps(r, r);
        let score = scale * _mm_cvtss_f32(_mm_hadd_ps(r, r));
        let (shift, w) = if score > peak {
            let shift = attention_exp(peak - score);
            peak = score;
            (shift, 1.0)
        } else {
            (1.0, attention_exp(score - peak))
        };
        denom = denom.mul_add(shift, w);
        for i in (0..n).step_by(8) {
            let dst = sum.as_mut_ptr().add(i).cast::<__m128i>();
            let mut cur = _mm256_cvtph_ps(_mm_loadu_si128(dst));
            if shift != 1.0 {
                cur = _mm256_cvtph_ps(_mm256_cvtps_ph::<0>(_mm256_mul_ps(
                    cur,
                    _mm256_set1_ps(shift),
                )));
            }
            let val = _mm256_cvtph_ps(_mm_loadu_si128(values.as_ptr().add(i * 2).cast()));
            _mm_storeu_si128(
                dst,
                _mm256_cvtps_ph::<0>(_mm256_fmadd_ps(val, _mm256_set1_ps(w), cur)),
            );
        }
    }
    for i in (0..n).step_by(8) {
        _mm256_storeu_ps(
            out.as_mut_ptr().add(i),
            _mm256_cvtph_ps(_mm_loadu_si128(sum.as_ptr().add(i).cast())),
        );
    }
    denom
}

/// Causal Grouped-Query Attention using tiled online softmax over `KV_TILE = 64` chunks.
///
/// `q` is `[m_rows, n_heads * head_dim]` corresponding to sequence positions
/// `start_pos .. start_pos + m_rows`. Query `m` attends causally to `0 ..= start_pos + m`.
#[allow(clippy::too_many_arguments)]
pub fn tiled_gqa_attention(
    kv: &KvCache,
    layer: usize,
    q: &[f32],
    start_pos: usize,
    m_rows: usize,
    n_heads: usize,
    out: &mut [f32],
    pool: Option<&ClusterPool>,
) -> Result<(), KvCacheError> {
    tiled_gqa_attention_weighted(kv, layer, q, start_pos, m_rows, n_heads, out, pool, None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tiled_gqa_attention_weighted(
    kv: &KvCache,
    layer: usize,
    q: &[f32],
    start_pos: usize,
    m_rows: usize,
    n_heads: usize,
    out: &mut [f32],
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
) -> Result<(), KvCacheError> {
    attention_with_fresh_kv(
        kv,
        layer,
        q,
        start_pos,
        m_rows,
        n_heads,
        out,
        pool,
        core_weights,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_with_fresh_kv(
    kv: &KvCache,
    layer: usize,
    q: &[f32],
    start_pos: usize,
    m_rows: usize,
    n_heads: usize,
    out: &mut [f32],
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
    fresh: Option<(&[f32], &[f32])>,
) -> Result<(), KvCacheError> {
    let _prof = crate::stage_profile::guard(crate::stage_profile::Stage::Attn);
    if m_rows == 0 {
        return Ok(());
    }
    if layer >= kv.n_layers {
        return Err(KvCacheError::InvalidShape(format!(
            "layer {layer} >= n_layers {}",
            kv.n_layers
        )));
    }
    let n_kv_heads = kv.n_kv_heads;
    if n_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
        return Err(KvCacheError::InvalidShape(format!(
            "n_heads ({n_heads}) must be non-zero multiple of n_kv_heads ({n_kv_heads})"
        )));
    }
    let end_pos = start_pos.saturating_add(m_rows);
    if end_pos > kv.max_seq_len {
        return Err(KvCacheError::OutOfCapacity {
            requested_end: end_pos,
            max_seq_len: kv.max_seq_len,
        });
    }
    let head_dim = kv.head_dim;
    // Validate the full matrix before deriving any worker or SIMD offsets.
    let overflow = || KvCacheError::InvalidShape("attention dimensions overflow".to_string());
    let q_stride = n_heads.checked_mul(head_dim).ok_or_else(overflow)?;
    let expected = m_rows.checked_mul(q_stride).ok_or_else(overflow)?;
    if q.len() != expected || out.len() != expected {
        return Err(KvCacheError::InvalidShape(format!(
            "expected q/out len {expected}, got q={} out={}",
            q.len(),
            out.len()
        )));
    }

    // The current batch is still available before compression. Previous
    // positions always use the serialized cache, including resumed turns.
    if let Some((keys, values)) = fresh {
        let n = m_rows * n_kv_heads * head_dim;
        if kv.dtype != KvCacheDtype::Q8_0 || keys.len() != n || values.len() != n {
            return Err(KvCacheError::InvalidShape("invalid fresh KV batch".into()));
        }
    }
    let group_size = n_heads / n_kv_heads;
    let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
    let total_heads = m_rows * n_heads;
    let out_addr = out.as_mut_ptr() as usize;

    let run_head_range = |range: std::ops::Range<usize>| {
        let out_ptr = out_addr as *mut f32;
        let mut scores = [0.0f32; KV_TILE];
        let mut acc_heap = if head_dim > MAX_STACK_HEAD_DIM {
            vec![0.0f32; head_dim]
        } else {
            Vec::new()
        };
        let mut acc_stack = [0.0f32; MAX_STACK_HEAD_DIM];

        for item in range {
            let m = item / n_heads;
            let qh = item % n_heads;
            let kvh = qh / group_size;
            let causal_limit = start_pos + m + 1;
            let q_off = m * q_stride + qh * head_dim;
            let q_vec = &q[q_off..q_off + head_dim];

            let acc: &mut [f32] = if head_dim <= MAX_STACK_HEAD_DIM {
                &mut acc_stack[..head_dim]
            } else {
                &mut acc_heap[..head_dim]
            };
            acc.fill(0.0);
            let mut running_m = f32::NEG_INFINITY;
            let mut running_l = 0.0f32;

            let mut t_start = 0usize;
            #[cfg(target_arch = "x86_64")]
            if kv.dtype == KvCacheDtype::F16
                && head_dim <= MAX_STACK_HEAD_DIM
                && head_dim.is_multiple_of(32)
                && m_rows <= 512
                && pool.is_some_and(|p| p.is_inference())
                && crate::kernels_x86::has_avx2_fma()
                && std::arch::is_x86_feature_detected!("f16c")
            {
                running_l =
                    unsafe { half_attention(kv, layer, kvh, q_vec, causal_limit, attn_scale, acc) };
                t_start = causal_limit;
            }
            // For decode and small batches use one online update per key.
            // This avoids a second pass over scores and preserves the order
            // of rescaling when a new maximum appears.
            if cfg!(target_arch = "aarch64")
                && kv.dtype == KvCacheDtype::F16
                && m_rows < PREFILL_TILE_Q
            {
                for t in 0..causal_limit {
                    let score = kv.dot_k(layer, kvh, t, q_vec) * attn_scale;
                    let mut weight = 1.0;
                    if score > running_m {
                        let shift = (running_m - score).exp();
                        running_m = score;
                        running_l = running_l.mul_add(shift, 1.0);
                        for v in acc.iter_mut() {
                            *v *= shift;
                        }
                    } else {
                        weight = (score - running_m).exp();
                        running_l += weight;
                    }
                    kv.accum_v(layer, kvh, t, weight, acc);
                }
                t_start = causal_limit;
            }
            let mut q_scaled_stack = [0.0f32; MAX_STACK_HEAD_DIM];
            let mut q_scaled_heap = if head_dim > MAX_STACK_HEAD_DIM {
                vec![0.0f32; head_dim]
            } else {
                Vec::new()
            };
            let (q_cached, q_dot_mu): (&[f32], f32) =
                if let Some((scales, mu)) = kv.k_scales_for(layer, kvh) {
                    let dst: &mut [f32] = if head_dim <= MAX_STACK_HEAD_DIM {
                        &mut q_scaled_stack[..head_dim]
                    } else {
                        &mut q_scaled_heap
                    };
                    scale_mul_into(q_vec, scales, dst);
                    (dst, f32_dot_row(q_vec, mu))
                } else {
                    (q_vec, 0.0)
                };
            let cached_end = if fresh.is_some() {
                start_pos.min(causal_limit)
            } else {
                causal_limit
            };
            while t_start < cached_end {
                let tile_len = (cached_end - t_start).min(KV_TILE);
                let mut tile_max = f32::NEG_INFINITY;
                for (offset, slot) in scores[..tile_len].iter_mut().enumerate() {
                    let pos = t_start + offset;
                    let s = (kv.dot_k_raw(layer, kvh, pos, q_cached) + q_dot_mu) * attn_scale;
                    *slot = s;
                    if s > tile_max {
                        tile_max = s;
                    }
                }
                let new_m = running_m.max(tile_max);
                let alpha = if running_l > 0.0 {
                    (running_m - new_m).exp()
                } else {
                    0.0
                };
                if alpha != 1.0 {
                    for a in acc.iter_mut() {
                        *a *= alpha;
                    }
                }
                let mut tile_l = 0.0f32;
                for (offset, &s) in scores[..tile_len].iter().enumerate() {
                    let p = (s - new_m).exp();
                    tile_l += p;
                    kv.accum_v_raw(layer, kvh, t_start + offset, p, acc);
                }
                running_l = running_l * alpha + tile_l;
                running_m = new_m;
                t_start += tile_len;
            }
            while t_start < causal_limit {
                let tile_len = (causal_limit - t_start).min(KV_TILE);
                let mut tile_max = f32::NEG_INFINITY;
                for (offset, slot) in scores[..tile_len].iter_mut().enumerate() {
                    let pos = t_start + offset;
                    let dot = if let Some((keys, _)) = fresh.filter(|_| pos >= start_pos) {
                        let index = ((pos - start_pos) * n_kv_heads + kvh) * head_dim;
                        keys[index..index + head_dim]
                            .iter()
                            .zip(q_vec)
                            .map(|(a, b)| a * b)
                            .sum()
                    } else {
                        kv.dot_k(layer, kvh, pos, q_vec)
                    };
                    let s = dot * attn_scale;
                    *slot = s;
                    if s > tile_max {
                        tile_max = s;
                    }
                }
                let new_m = running_m.max(tile_max);
                let alpha = if running_l > 0.0 {
                    (running_m - new_m).exp()
                } else {
                    0.0
                };
                if alpha != 1.0 {
                    for a in acc.iter_mut() {
                        *a *= alpha;
                    }
                }
                let mut tile_l = 0.0f32;
                for (offset, &s) in scores[..tile_len].iter().enumerate() {
                    let p = (s - new_m).exp();
                    tile_l += p;
                    let pos = t_start + offset;
                    if let Some((_, values)) = fresh.filter(|_| pos >= start_pos) {
                        let index = ((pos - start_pos) * n_kv_heads + kvh) * head_dim;
                        for (a, v) in acc.iter_mut().zip(&values[index..index + head_dim]) {
                            *a += p * v;
                        }
                    } else {
                        kv.accum_v(layer, kvh, pos, p, acc);
                    }
                }
                running_l = running_l * alpha + tile_l;
                running_m = new_m;
                t_start += tile_len;
            }

            let inv_l = if running_l > 0.0 {
                1.0f32 / running_l
            } else {
                0.0
            };
            unsafe {
                let dst = std::slice::from_raw_parts_mut(out_ptr.add(q_off), head_dim);
                for (d, &a) in dst.iter_mut().zip(acc.iter()) {
                    *d = a * inv_l;
                }
            }
        }
    };

    let worker_n = pool.map_or(1, |p| p.worker_count());
    let total_kv_groups = m_rows * n_kv_heads;

    #[cfg(target_arch = "x86_64")]
    if kv.dtype == KvCacheDtype::F16
        && pool.is_some_and(|p| p.is_inference())
        && m_rows <= 512
        && group_size > 1
        && head_dim <= MAX_STACK_HEAD_DIM
        && head_dim.is_multiple_of(16)
        && crate::kernels_x86::has_avx2_fma()
        && std::arch::is_x86_feature_detected!("f16c")
    {
        let run_half_group = |range: std::ops::Range<usize>| {
            let out_ptr = out_addr as *mut f32;
            for item in range {
                let m = item / n_kv_heads;
                let kvh = item % n_kv_heads;
                let causal_limit = start_pos + m + 1;
                let qh_base = kvh * group_size;
                let q_off = m * q_stride + qh_base * head_dim;
                let q_group = &q[q_off..q_off + group_size * head_dim];
                unsafe {
                    half_attention_group_x86(
                        kv,
                        layer,
                        kvh,
                        q_group,
                        head_dim,
                        group_size,
                        causal_limit,
                        attn_scale,
                        out_ptr.add(q_off),
                    );
                }
            }
        };
        if let Some(p) = pool {
            let uniform = [100u32; 64];
            if total_kv_groups >= p.worker_count() {
                let w = core_weights.unwrap_or(&uniform[..p.worker_count().clamp(1, 64)]);
                p.execute_weighted(total_kv_groups, w, |_idx, range| run_half_group(range));
                return Ok(());
            }
            if m_rows <= 4 && total_kv_groups < p.worker_count() && total_kv_groups >= 1 {
                let min_causal = start_pos + 1;
                let sub_groups = (p.worker_count() / total_kv_groups).min(group_size).max(1);
                let max_splits = (8 / total_kv_groups).max(1);
                let use_split_k = total_kv_groups * sub_groups < p.worker_count()
                    && (p.worker_count() / total_kv_groups).min(min_causal / 128) >= 2
                    && max_splits >= 2;
                if sub_groups > 1 && !use_split_k {
                    let total_tasks = total_kv_groups * sub_groups;
                    p.execute_weighted(
                        total_tasks,
                        &uniform[..p.worker_count().min(64)],
                        |_idx, range| {
                            let out_ptr_base = out_addr as *mut f32;
                            for task in range {
                                let item = task / sub_groups;
                                let sub = task % sub_groups;
                                let m = item / n_kv_heads;
                                let kvh = item % n_kv_heads;
                                let causal_limit = start_pos + m + 1;
                                let g_start = (sub * group_size) / sub_groups;
                                let g_end = ((sub + 1) * group_size) / sub_groups;
                                if g_start < g_end {
                                    let q_off = m * q_stride + kvh * group_size * head_dim;
                                    let q_group = &q[q_off..q_off + group_size * head_dim];
                                    unsafe {
                                        half_attention_group_x86_heads(
                                            kv,
                                            layer,
                                            kvh,
                                            q_group,
                                            head_dim,
                                            g_start,
                                            g_end,
                                            causal_limit,
                                            attn_scale,
                                            out_ptr_base.add(q_off),
                                        );
                                    }
                                }
                            }
                        },
                    );
                    return Ok(());
                }
                let splits = (p.worker_count() / total_kv_groups)
                    .min(min_causal / 128)
                    .clamp(1, max_splits);
                if splits > 1 && group_size <= 8 {
                    let total_tasks = total_kv_groups * splits;
                    let mut partials = vec![HalfSplitPartial::EMPTY; total_tasks];
                    let partials_addr = partials.as_mut_ptr() as usize;
                    p.execute_weighted(
                        total_tasks,
                        &uniform[..p.worker_count().min(64)],
                        |_idx, range| {
                            for task in range {
                                let item = task / splits;
                                let split = task % splits;
                                let m = item / n_kv_heads;
                                let kvh = item % n_kv_heads;
                                let causal_limit = start_pos + m + 1;
                                let t_start = (split * causal_limit) / splits;
                                let t_end = ((split + 1) * causal_limit) / splits;
                                let q_off = m * q_stride + kvh * group_size * head_dim;
                                let q_group = &q[q_off..q_off + group_size * head_dim];
                                let part = unsafe {
                                    &mut *(partials_addr as *mut HalfSplitPartial).add(task)
                                };
                                unsafe {
                                    half_attention_group_x86_range(
                                        kv, layer, kvh, q_group, head_dim, 0, group_size, t_start,
                                        t_end, attn_scale, part,
                                    );
                                }
                            }
                        },
                    );
                    let out_ptr = out_addr as *mut f32;
                    for item in 0..total_kv_groups {
                        let m = item / n_kv_heads;
                        let kvh = item % n_kv_heads;
                        let base = item * splits;
                        let q_off = m * q_stride + kvh * group_size * head_dim;
                        for g in 0..group_size {
                            let mut peak = partials[base].peak[g];
                            let mut denom = partials[base].denom[g];
                            let mut acc = [0.0f32; MAX_STACK_HEAD_DIM];
                            acc[..head_dim].copy_from_slice(&partials[base].sum[g][..head_dim]);
                            for part in &partials[base + 1..base + splits] {
                                if part.denom[g] == 0.0 {
                                    continue;
                                }
                                let np = peak.max(part.peak[g]);
                                let sh_cur = attention_exp(peak - np);
                                let sh_new = attention_exp(part.peak[g] - np);
                                denom = denom.mul_add(sh_cur, part.denom[g] * sh_new);
                                peak = np;
                                for (a, &p_val) in acc[..head_dim]
                                    .iter_mut()
                                    .zip(part.sum[g][..head_dim].iter())
                                {
                                    *a = a.mul_add(sh_cur, p_val * sh_new);
                                }
                            }
                            let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                            unsafe {
                                let dst = std::slice::from_raw_parts_mut(
                                    out_ptr.add(q_off + g * head_dim),
                                    head_dim,
                                );
                                for (d, &a) in dst.iter_mut().zip(acc[..head_dim].iter()) {
                                    *d = a * inv;
                                }
                            }
                        }
                    }
                    return Ok(());
                }
                if total_kv_groups >= 2 {
                    p.execute_weighted(
                        total_kv_groups,
                        &uniform[..p.worker_count().min(64)],
                        |_idx, range| run_half_group(range),
                    );
                    return Ok(());
                }
            }
        }
        run_half_group(0..total_kv_groups);
        return Ok(());
    }

    #[cfg(target_arch = "x86_64")]
    let skip_grouped_for_x86_half = kv.dtype == KvCacheDtype::F16
        && m_rows <= 512
        && crate::kernels_x86::has_avx2_fma()
        && std::arch::is_x86_feature_detected!("f16c");
    #[cfg(not(target_arch = "x86_64"))]
    let skip_grouped_for_x86_half = false;

    if !skip_grouped_for_x86_half
        && group_size > 1
        && group_size <= 16
        && head_dim <= MAX_STACK_HEAD_DIM
        && kv.dtype == KvCacheDtype::F16
        && m_rows >= PREFILL_TILE_Q
        && (total_kv_groups >= worker_n * 2 || worker_n <= 1)
    {
        #[cfg(target_arch = "x86_64")]
        let x86_f16_ok =
            crate::kernels_x86::has_avx2_fma() && std::arch::is_x86_feature_detected!("f16c");
        let run_kv_group_range = |range: std::ops::Range<usize>| {
            let out_ptr = out_addr as *mut f32;
            let mut scores = [[0.0f32; KV_TILE]; 16];
            let mut acc_group = [0.0f32; 16 * MAX_STACK_HEAD_DIM];
            let mut running_m = [f32::NEG_INFINITY; 16];
            let mut running_l = [0.0f32; 16];
            let mut dots_t = [0.0f32; 16];
            let mut weights_t = [0.0f32; 16];

            for item in range {
                let m = item / n_kv_heads;
                let kvh = item % n_kv_heads;
                let causal_limit = start_pos + m + 1;
                let qh_base = kvh * group_size;
                let q_off = m * q_stride + qh_base * head_dim;
                let q_group = &q[q_off..q_off + group_size * head_dim];

                for g in 0..group_size {
                    running_m[g] = f32::NEG_INFINITY;
                    running_l[g] = 0.0f32;
                    acc_group[g * head_dim..(g + 1) * head_dim].fill(0.0);
                }

                let mut t_start = 0usize;
                while t_start < causal_limit {
                    let tile_len = (causal_limit - t_start).min(KV_TILE);
                    let mut tile_max = [f32::NEG_INFINITY; 16];

                    #[allow(clippy::needless_range_loop)]
                    for offset in 0..tile_len {
                        let off = kv.slot_offset(layer, kvh, t_start + offset);
                        let slot = &kv.k_buf[off..off + kv.slot_bytes];
                        #[cfg(target_arch = "aarch64")]
                        if std::arch::is_aarch64_feature_detected!("neon") {
                            unsafe {
                                dot_kv_slot_f16_group_neon(
                                    slot,
                                    q_group.as_ptr(),
                                    head_dim,
                                    group_size,
                                    &mut dots_t,
                                );
                            }
                        } else {
                            for g in 0..group_size {
                                dots_t[g] = dot_kv_slot(
                                    KvCacheDtype::F16,
                                    slot,
                                    &q_group[g * head_dim..(g + 1) * head_dim],
                                    head_dim,
                                );
                            }
                        }
                        #[cfg(target_arch = "x86_64")]
                        if x86_f16_ok {
                            unsafe {
                                dot_kv_slot_f16_group_avx2(
                                    slot.as_ptr(),
                                    q_group.as_ptr(),
                                    head_dim,
                                    group_size,
                                    &mut dots_t,
                                );
                            }
                        } else {
                            for g in 0..group_size {
                                dots_t[g] = dot_kv_slot(
                                    KvCacheDtype::F16,
                                    slot,
                                    &q_group[g * head_dim..(g + 1) * head_dim],
                                    head_dim,
                                );
                            }
                        }
                        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                        for g in 0..group_size {
                            dots_t[g] = dot_kv_slot(
                                KvCacheDtype::F16,
                                slot,
                                &q_group[g * head_dim..(g + 1) * head_dim],
                                head_dim,
                            );
                        }
                        for g in 0..group_size {
                            let s = dots_t[g] * attn_scale;
                            scores[g][offset] = s;
                            if s > tile_max[g] {
                                tile_max[g] = s;
                            }
                        }
                    }

                    let mut new_m = [0.0f32; 16];
                    for g in 0..group_size {
                        new_m[g] = running_m[g].max(tile_max[g]);
                        let alpha = if running_l[g] > 0.0 {
                            (running_m[g] - new_m[g]).exp()
                        } else {
                            0.0
                        };
                        if alpha != 1.0 {
                            for a in &mut acc_group[g * head_dim..(g + 1) * head_dim] {
                                *a *= alpha;
                            }
                        }
                        running_l[g] *= alpha;
                        running_m[g] = new_m[g];
                    }

                    #[allow(clippy::needless_range_loop)]
                    for offset in 0..tile_len {
                        for g in 0..group_size {
                            let p = (scores[g][offset] - new_m[g]).exp();
                            weights_t[g] = p;
                            running_l[g] += p;
                        }
                        let off = kv.slot_offset(layer, kvh, t_start + offset);
                        let slot = &kv.v_buf[off..off + kv.slot_bytes];
                        #[cfg(target_arch = "aarch64")]
                        if std::arch::is_aarch64_feature_detected!("neon") {
                            unsafe {
                                accum_kv_slot_f16_group_neon(
                                    slot,
                                    &weights_t,
                                    acc_group.as_mut_ptr(),
                                    head_dim,
                                    group_size,
                                );
                            }
                        } else {
                            for g in 0..group_size {
                                accum_kv_slot(
                                    KvCacheDtype::F16,
                                    slot,
                                    weights_t[g],
                                    &mut acc_group[g * head_dim..(g + 1) * head_dim],
                                    head_dim,
                                );
                            }
                        }
                        #[cfg(target_arch = "x86_64")]
                        if x86_f16_ok {
                            unsafe {
                                accum_kv_slot_f16_group_avx2(
                                    slot.as_ptr(),
                                    &weights_t,
                                    acc_group.as_mut_ptr(),
                                    head_dim,
                                    group_size,
                                );
                            }
                        } else {
                            for g in 0..group_size {
                                accum_kv_slot(
                                    KvCacheDtype::F16,
                                    slot,
                                    weights_t[g],
                                    &mut acc_group[g * head_dim..(g + 1) * head_dim],
                                    head_dim,
                                );
                            }
                        }
                        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                        for g in 0..group_size {
                            accum_kv_slot(
                                KvCacheDtype::F16,
                                slot,
                                weights_t[g],
                                &mut acc_group[g * head_dim..(g + 1) * head_dim],
                                head_dim,
                            );
                        }
                    }

                    t_start += tile_len;
                }

                for g in 0..group_size {
                    let inv_l = if running_l[g] > 0.0 {
                        1.0f32 / running_l[g]
                    } else {
                        0.0
                    };
                    unsafe {
                        let dst = std::slice::from_raw_parts_mut(
                            out_ptr.add(q_off + g * head_dim),
                            head_dim,
                        );
                        let src = &acc_group[g * head_dim..(g + 1) * head_dim];
                        for (d, &a) in dst.iter_mut().zip(src.iter()) {
                            *d = a * inv_l;
                        }
                    }
                }
            }
        };

        if let Some(p) = pool {
            if total_kv_groups >= p.worker_count() * 2 {
                let uniform = [100u32; 64];
                let w = core_weights.unwrap_or(&uniform[..p.worker_count().clamp(1, 64)]);
                p.execute_weighted(total_kv_groups, w, |_idx, range| run_kv_group_range(range));
                return Ok(());
            }
        }
        run_kv_group_range(0..total_kv_groups);
        return Ok(());
    }

    if let Some(p) = pool {
        let uniform = [100u32; 64];
        let min_causal = start_pos + 1;
        if total_heads >= p.worker_count() * 2
            || (total_heads >= p.worker_count() && min_causal >= 128)
        {
            let w = core_weights.unwrap_or(&uniform[..p.worker_count().clamp(1, 64)]);
            p.execute_weighted(total_heads, w, |_idx, range| run_head_range(range));
            return Ok(());
        }
        if fresh.is_none()
            && p.worker_count() > 1
            && total_heads >= 1
            && total_heads < p.worker_count()
            && min_causal >= 128
        {
            let max_splits = (32 / total_heads).max(1);
            let splits = (p.worker_count() / total_heads)
                .min(min_causal / 128)
                .clamp(1, max_splits);
            if splits > 1 {
                let total_tasks = total_heads * splits;
                let mut partial_peaks = vec![f32::NEG_INFINITY; total_tasks];
                let mut partial_denoms = vec![0.0f32; total_tasks];
                let mut partial_sums = vec![0.0f32; total_tasks * head_dim];
                let peaks_addr = partial_peaks.as_mut_ptr() as usize;
                let denoms_addr = partial_denoms.as_mut_ptr() as usize;
                let sums_addr = partial_sums.as_mut_ptr() as usize;
                p.execute_weighted(
                    total_tasks,
                    &uniform[..p.worker_count().min(64)],
                    |_idx, range| {
                        let mut scores = [0.0f32; KV_TILE];
                        let mut acc_heap = if head_dim > MAX_STACK_HEAD_DIM {
                            vec![0.0f32; head_dim]
                        } else {
                            Vec::new()
                        };
                        let mut acc_stack = [0.0f32; MAX_STACK_HEAD_DIM];
                        let mut q_scaled_stack = [0.0f32; MAX_STACK_HEAD_DIM];
                        let mut q_scaled_heap = if head_dim > MAX_STACK_HEAD_DIM {
                            vec![0.0f32; head_dim]
                        } else {
                            Vec::new()
                        };
                        for task in range {
                            let item = task / splits;
                            let split = task % splits;
                            let m = item / n_heads;
                            let qh = item % n_heads;
                            let kvh = qh / group_size;
                            let causal_limit = start_pos + m + 1;
                            let t_begin = (split * causal_limit) / splits;
                            let t_end = ((split + 1) * causal_limit) / splits;
                            let q_off = m * q_stride + qh * head_dim;
                            let q_vec = &q[q_off..q_off + head_dim];
                            let acc: &mut [f32] = if head_dim <= MAX_STACK_HEAD_DIM {
                                &mut acc_stack[..head_dim]
                            } else {
                                &mut acc_heap[..head_dim]
                            };
                            acc.fill(0.0);
                            let mut running_m = f32::NEG_INFINITY;
                            let mut running_l = 0.0f32;
                            let (q_cached, q_dot_mu): (&[f32], f32) =
                                if let Some((scales, mu)) = kv.k_scales_for(layer, kvh) {
                                    let dst: &mut [f32] = if head_dim <= MAX_STACK_HEAD_DIM {
                                        &mut q_scaled_stack[..head_dim]
                                    } else {
                                        &mut q_scaled_heap
                                    };
                                    scale_mul_into(q_vec, scales, dst);
                                    (dst, f32_dot_row(q_vec, mu))
                                } else {
                                    (q_vec, 0.0)
                                };
                            let mut t_start = t_begin;
                            while t_start < t_end {
                                let tile_len = (t_end - t_start).min(KV_TILE);
                                let mut tile_max = f32::NEG_INFINITY;
                                for (offset, slot) in scores[..tile_len].iter_mut().enumerate() {
                                    let pos = t_start + offset;
                                    let s = (kv.dot_k_raw(layer, kvh, pos, q_cached) + q_dot_mu)
                                        * attn_scale;
                                    *slot = s;
                                    if s > tile_max {
                                        tile_max = s;
                                    }
                                }
                                let new_m = running_m.max(tile_max);
                                let alpha = if running_l > 0.0 {
                                    attention_exp(running_m - new_m)
                                } else {
                                    0.0
                                };
                                if alpha != 1.0 {
                                    for a in acc.iter_mut() {
                                        *a *= alpha;
                                    }
                                }
                                let mut tile_l = 0.0f32;
                                for (offset, &s) in scores[..tile_len].iter().enumerate() {
                                    let p = attention_exp(s - new_m);
                                    tile_l += p;
                                    kv.accum_v_raw(layer, kvh, t_start + offset, p, acc);
                                }
                                running_l = running_l * alpha + tile_l;
                                running_m = new_m;
                                t_start += tile_len;
                            }
                            unsafe {
                                *(peaks_addr as *mut f32).add(task) = running_m;
                                *(denoms_addr as *mut f32).add(task) = running_l;
                                std::ptr::copy_nonoverlapping(
                                    acc.as_ptr(),
                                    (sums_addr as *mut f32).add(task * head_dim),
                                    head_dim,
                                );
                            }
                        }
                    },
                );
                let out_ptr = out_addr as *mut f32;
                let mut acc_buf = vec![0.0f32; head_dim];
                for item in 0..total_heads {
                    let m = item / n_heads;
                    let qh = item % n_heads;
                    let base = item * splits;
                    let mut peak = partial_peaks[base];
                    let mut denom = partial_denoms[base];
                    acc_buf.copy_from_slice(&partial_sums[base * head_dim..(base + 1) * head_dim]);
                    for s in 1..splits {
                        let idx = base + s;
                        let p_denom = partial_denoms[idx];
                        if p_denom == 0.0 {
                            continue;
                        }
                        let p_peak = partial_peaks[idx];
                        let np = peak.max(p_peak);
                        let sh_cur = attention_exp(peak - np);
                        let sh_new = attention_exp(p_peak - np);
                        denom = denom.mul_add(sh_cur, p_denom * sh_new);
                        peak = np;
                        let src = &partial_sums[idx * head_dim..(idx + 1) * head_dim];
                        for (a, &v) in acc_buf.iter_mut().zip(src.iter()) {
                            *a = a.mul_add(sh_cur, v * sh_new);
                        }
                    }
                    let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                    let q_off = m * q_stride + qh * head_dim;
                    unsafe {
                        let dst = std::slice::from_raw_parts_mut(out_ptr.add(q_off), head_dim);
                        for (d, &a) in dst.iter_mut().zip(acc_buf.iter()) {
                            *d = a * inv;
                        }
                    }
                }
                return Ok(());
            }
        }
    }
    run_head_range(0..total_heads);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::compute_parity_stats;
    use crate::ops::softmax_inplace;

    #[test]
    fn fresh_attention_keeps_cached_prefix_and_causal_group_boundaries() {
        let mut kv = KvCache::new(1, 68, 2, 2, KvCacheDtype::Q8_0).unwrap();
        let zeros = vec![0.0; 68 * 4];
        // The prefix ends just before a tile boundary. Values in the
        // compressed suffix intentionally differ from the live projection.
        kv.append_kv(0, 0, 68, &zeros, &zeros).unwrap();
        let keys = [0.0; 12];
        let vals = [1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.];
        let mut out = [0.; 24];
        let q = [0.; 24];
        attention_with_fresh_kv(
            &kv,
            0,
            &q,
            63,
            3,
            4,
            &mut out,
            None,
            None,
            Some((&keys, &vals)),
        )
        .unwrap();
        for m in 0..3 {
            for h in 0..4 {
                for d in 0..2 {
                    let want = (0..=m).map(|t| vals[4 * t + 2 * (h / 2) + d]).sum::<f32>()
                        / (64 + m) as f32;
                    assert!((out[8 * m + 2 * h + d] - want).abs() < 1e-6);
                }
            }
        }
        assert!(attention_with_fresh_kv(
            &kv,
            0,
            &q,
            63,
            3,
            4,
            &mut out,
            None,
            None,
            Some((&keys[..11], &vals))
        )
        .is_err());
    }

    #[test]
    fn cache_shape_is_checked_before_budget_and_allocation() {
        let mut mem = pocketnpu_hw::memory::parse_meminfo("");
        mem.safe_model_budget_kib = 2;
        mem.available_kib = 16;
        for dtype in [KvCacheDtype::F16, KvCacheDtype::Q8_0] {
            for (layers, positions, heads, width) in [
                (1, 1, 1, usize::MAX),
                (usize::MAX, 2, 1, 1),
                (1, 2, usize::MAX, 1),
                (1, usize::MAX / 2, 1, 1),
            ] {
                assert!(matches!(
                    KvCache::new(layers, positions, heads, width, dtype),
                    Err(KvCacheError::InvalidShape(_))
                ));
                assert!(matches!(
                    KvCache::new_checked(
                        layers,
                        positions,
                        heads,
                        width,
                        dtype,
                        &mem,
                        MemoryGatePolicy::Safe
                    ),
                    Err(KvCacheError::InvalidShape(_))
                ));
            }
        }
        // Two 34-byte Q8 blocks per 33-element head. Each buffer alone
        // fits 2 KiB. The buffers and calibration tables need 3 KiB.
        let allocate =
            |policy| KvCache::new_checked(1, 16, 1, 33, KvCacheDtype::Q8_0, &mem, policy);
        assert!(matches!(
            allocate(MemoryGatePolicy::Safe),
            Err(KvCacheError::MemoryGate(LoaderError::ExceedsMemoryBudget {
                requested_kib: 3,
                ..
            }))
        ));
        assert_eq!(
            allocate(MemoryGatePolicy::Unchecked)
                .unwrap()
                .allocated_bytes(),
            2176 + 2 * 33 * 4 + 1
        );
    }

    #[test]
    fn attention_rejects_wrapping_strides_and_matrices() {
        let cache = KvCache::new(1, 2, 1, 8, KvCacheDtype::F16).unwrap();
        for (rows, heads) in [(1, usize::MAX / 8 + 1), (2, usize::MAX / 16 + 1)] {
            assert!(matches!(
                tiled_gqa_attention(&cache, 0, &[], 0, rows, heads, &mut [], None),
                Err(KvCacheError::InvalidShape(_))
            ));
        }
    }

    #[test]
    fn single_head_operations_ignore_padding() {
        for width in [33, 64, 257] {
            for dtype in [KvCacheDtype::F16, KvCacheDtype::Q8_0] {
                let mut kv = KvCache::new(1, 1, 1, width, dtype).unwrap();
                let row = vec![1.0; width];
                kv.append_kv(0, 0, 1, &row, &row).unwrap();
                let mut padded = row.clone();
                padded.extend_from_slice(&[73.0; 16]);
                assert_eq!(kv.dot_k(0, 0, 0, &padded), kv.dot_k(0, 0, 0, &row));
                let mut expected = row;
                kv.accum_v(0, 0, 0, 0.5, &mut expected);
                kv.accum_v(0, 0, 0, 0.5, &mut padded);
                assert_eq!(&padded[..width], expected.as_slice());
                assert_eq!(&padded[width..], &[73.0; 16]);
            }
        }
    }

    #[test]
    #[should_panic(expected = "KV slot index out of bounds")]
    fn kv_coordinates_cannot_alias_the_next_head() {
        let kv = KvCache::new(1, 1, 2, 4, KvCacheDtype::F16).unwrap();
        kv.dot_k(0, 0, 1, &[1.0; 4]);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn half_key_dot_rounds_each_64_element_segment_before_combining() {
        // Opposite large terms straddle a reduction boundary. One continuous
        // lane accumulation would lose the small term between them.
        let keys = f32_to_f16(1.0).to_le_bytes().repeat(128);
        let mut query = [0.0_f32; 128];
        query[0] = 16_777_216.0;
        query[64] = 1.0;
        query[80] = -16_777_216.0;
        assert_eq!(dot_kv_slot(KvCacheDtype::F16, &keys, &query, 128), 1.0);
        query[64] = 0.0;
        query[16] = 1.0;
        assert_eq!(dot_kv_slot(KvCacheDtype::F16, &keys, &query, 128), 0.0);
    }

    #[allow(clippy::too_many_arguments)]
    fn naive_causal_attention_ref(
        q: &[f32],
        k_seq: &[f32],
        v_seq: &[f32],
        m_rows: usize,
        start_pos: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Vec<f32> {
        let group_size = n_heads / n_kv_heads;
        let q_stride = n_heads * head_dim;
        let kv_stride = n_kv_heads * head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut out = vec![0.0f32; m_rows * q_stride];

        for m in 0..m_rows {
            let causal = start_pos + m + 1;
            for qh in 0..n_heads {
                let kvh = qh / group_size;
                let qv = &q[m * q_stride + qh * head_dim..m * q_stride + (qh + 1) * head_dim];
                let mut scores = vec![0.0f32; causal];
                for (t, sc) in scores.iter_mut().enumerate() {
                    let kv = &k_seq
                        [t * kv_stride + kvh * head_dim..t * kv_stride + (kvh + 1) * head_dim];
                    let dot: f32 = qv.iter().zip(kv.iter()).map(|(&a, &b)| a * b).sum();
                    *sc = dot * scale;
                }
                softmax_inplace(&mut scores);
                let out_v =
                    &mut out[m * q_stride + qh * head_dim..m * q_stride + (qh + 1) * head_dim];
                for (t, &w) in scores.iter().enumerate() {
                    let vv = &v_seq
                        [t * kv_stride + kvh * head_dim..t * kv_stride + (kvh + 1) * head_dim];
                    for d in 0..head_dim {
                        out_v[d] += w * vv[d];
                    }
                }
            }
        }
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn f16_inference_matches_incremental_attention() {
        let (tokens, heads, width) = (7, 4, 128);
        let values = |count: usize, k: usize| -> Vec<f32> {
            (0..count)
                .map(|i| ((i * k + i / 17) % 97) as f32 * 0.02 - 0.91)
                .collect()
        };
        let q = values(tokens * heads * width, 11);
        let k = values(tokens * width, 7);
        let v = values(tokens * width, 23);
        let mut kv = KvCache::new(1, 32, 1, width, KvCacheDtype::F16).unwrap();
        kv.append_kv(0, 0, tokens, &k, &v).unwrap();
        let pool = ClusterPool::for_inference(&[0, 1], false, false);
        let mut result = vec![0.0; q.len()];
        tiled_gqa_attention(&kv, 0, &q, 0, tokens, heads, &mut result, Some(&pool)).unwrap();
        let expected = naive_causal_attention_ref(&q, &k, &v, tokens, 0, heads, 1, width);
        assert!(compute_parity_stats(&expected, &result).cosine_similarity > 0.99999);
        for (t, x) in q.chunks_exact(heads * width).enumerate() {
            let mut y = vec![0.0; x.len()];
            tiled_gqa_attention(&kv, 0, x, t, 1, heads, &mut y, Some(&pool)).unwrap();
            assert_eq!(y, &result[t * x.len()..(t + 1) * x.len()]);
        }
    }

    #[test]
    fn tiled_gqa_attention_matches_fp32_across_multiple_tiles_in_f16_and_q8_0() {
        let n_layers = 2;
        let seq_len = 140; // spans >2 KV_TILE=64 chunks
        let n_heads = 12;
        let n_kv_heads = 2; // 6x GQA ratio (matches Qwen2-1.5B)
        let head_dim = 64;

        let k_seq: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
            .map(|i| (((i * 29) % 53) as f32 - 26.0) * 0.07)
            .collect();
        let v_seq: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
            .map(|i| (((i * 17) % 47) as f32 - 23.0) * 0.08)
            .collect();
        let q_seq: Vec<f32> = (0..seq_len * n_heads * head_dim)
            .map(|i| (((i * 31) % 59) as f32 - 29.0) * 0.06)
            .collect();

        let ref_prefill = naive_causal_attention_ref(
            &q_seq, &k_seq, &v_seq, seq_len, 0, n_heads, n_kv_heads, head_dim,
        );

        for dtype in [KvCacheDtype::F16, KvCacheDtype::Q8_0] {
            let mut cache = KvCache::new(n_layers, 256, n_kv_heads, head_dim, dtype).unwrap();
            cache.append_kv(1, 0, seq_len, &k_seq, &v_seq).unwrap();

            // Multi-token prefill parity
            let mut out_prefill = vec![0.0f32; q_seq.len()];
            tiled_gqa_attention(
                &cache,
                1,
                &q_seq,
                0,
                seq_len,
                n_heads,
                &mut out_prefill,
                None,
            )
            .unwrap();
            let stats = compute_parity_stats(&ref_prefill, &out_prefill);
            assert!(
                stats.cosine_similarity > 0.9999,
                "prefill {:?} cosine={}",
                dtype,
                stats.cosine_similarity
            );

            // Single-token decode step at final position
            let last_q = &q_seq[(seq_len - 1) * n_heads * head_dim..];
            let mut out_decode = vec![0.0f32; n_heads * head_dim];
            tiled_gqa_attention(
                &cache,
                1,
                last_q,
                seq_len - 1,
                1,
                n_heads,
                &mut out_decode,
                None,
            )
            .unwrap();
            let decode_stats = compute_parity_stats(
                &ref_prefill[(seq_len - 1) * n_heads * head_dim..],
                &out_decode,
            );
            assert!(
                decode_stats.cosine_similarity > 0.9999,
                "decode {:?} cosine={}",
                dtype,
                decode_stats.cosine_similarity
            );
        }
    }

    #[test]
    fn q8_0_outlier_keys_preserve_attention_and_dot_parity() {
        let n_layers = 1;
        let seq_len = 140;
        let n_heads = 8;
        let n_kv_heads = 2;
        let head_dim = 64;

        let mut k_seq = vec![0.0f32; seq_len * n_kv_heads * head_dim];
        let mut v_seq = vec![0.0f32; seq_len * n_kv_heads * head_dim];
        for t in 0..seq_len {
            for h in 0..n_kv_heads {
                let base = (t * n_kv_heads + h) * head_dim;
                for d in 0..head_dim {
                    k_seq[base + d] = ((((t * 31 + h * 17 + d * 13) % 41) as f32) - 20.0) * 0.08;
                    v_seq[base + d] = ((((t * 19 + h * 23 + d * 7) % 37) as f32) - 18.0) * 0.07;
                }
                // Inject Qwen-style near-constant DC outlier channels and one oscillatory outlier channel.
                k_seq[base + 29] = 112.0 + ((t % 11) as f32 - 5.0) * 0.18;
                k_seq[base + 31] = -121.0 + ((t % 7) as f32 - 3.0) * 0.15;
                k_seq[base + 62] = -130.0 + ((t % 9) as f32 - 4.0) * 0.12;
                k_seq[base + 63] = if t % 2 == 0 { 68.0 } else { -68.0 };
            }
        }
        let q_seq: Vec<f32> = (0..seq_len * n_heads * head_dim)
            .map(|i| {
                let d = i % head_dim;
                let base = (((i * 29) % 43) as f32 - 21.0) * 0.05;
                if matches!(d, 29 | 31 | 62 | 63) {
                    base * 0.04
                } else {
                    base
                }
            })
            .collect();

        let ref_prefill = naive_causal_attention_ref(
            &q_seq, &k_seq, &v_seq, seq_len, 0, n_heads, n_kv_heads, head_dim,
        );
        let mut cache =
            KvCache::new(n_layers, 256, n_kv_heads, head_dim, KvCacheDtype::Q8_0).unwrap();
        let prefix = 97;
        cache
            .append_kv(
                0,
                0,
                prefix,
                &k_seq[..prefix * n_kv_heads * head_dim],
                &v_seq[..prefix * n_kv_heads * head_dim],
            )
            .unwrap();
        for t in prefix..seq_len {
            let off = t * n_kv_heads * head_dim;
            cache
                .append_kv(
                    0,
                    t,
                    1,
                    &k_seq[off..off + n_kv_heads * head_dim],
                    &v_seq[off..off + n_kv_heads * head_dim],
                )
                .unwrap();
        }
        assert_ne!(
            cache.k_head_scaled[0], 0,
            "expected outlier key calibration"
        );

        // Verify raw key reconstruction and direct dot_k parity.
        let mut rec_k = vec![0.0f32; head_dim];
        cache.read_k_f32(0, 0, seq_len - 1, &mut rec_k);
        let orig_off = (seq_len - 1) * n_kv_heads * head_dim;
        assert!(
            compute_parity_stats(&k_seq[orig_off..orig_off + head_dim], &rec_k).cosine_similarity
                > 0.99999
        );
        let q_last = &q_seq[(seq_len - 1) * n_heads * head_dim..][..head_dim];
        let dot_ref: f32 = q_last
            .iter()
            .zip(&k_seq[orig_off..orig_off + head_dim])
            .map(|(a, b)| a * b)
            .sum();
        assert!((cache.dot_k(0, 0, seq_len - 1, q_last) - dot_ref).abs() < 0.15);

        let mut out_decode = vec![0.0f32; n_heads * head_dim];
        tiled_gqa_attention(
            &cache,
            0,
            &q_seq[(seq_len - 1) * n_heads * head_dim..],
            seq_len - 1,
            1,
            n_heads,
            &mut out_decode,
            None,
        )
        .unwrap();
        let decode_stats = compute_parity_stats(
            &ref_prefill[(seq_len - 1) * n_heads * head_dim..],
            &out_decode,
        );
        assert!(
            decode_stats.cosine_similarity > 0.99999,
            "outlier decode Q8_0 cosine={}",
            decode_stats.cosine_similarity
        );

        // Resetting clears scaling metadata for subsequent balanced inputs.
        cache.reset();
        let balanced = vec![0.5f32; 8 * n_kv_heads * head_dim];
        cache.append_kv(0, 0, 8, &balanced, &balanced).unwrap();
        assert_eq!(cache.k_head_scaled[0], 0);
    }

    #[test]
    fn split_k_long_context_f16_and_q8_0_match_single_thread_reference() {
        use crate::pool::ClusterPool;
        let seq_len = 560usize;
        let ref_pool = ClusterPool::for_inference(&[0], false, false);
        let pool = ClusterPool::for_inference(&[0, 1, 2, 3, 4, 5], false, false);
        for (dtype, head_dim, n_heads, n_kv_heads, m_rows) in [
            (KvCacheDtype::F16, 64, 4, 2, 1),
            (KvCacheDtype::F16, 64, 4, 2, 2),
            (KvCacheDtype::F16, 64, 2, 1, 1), // Triggers HalfSplitPartial on 6 workers
            (KvCacheDtype::F16, 256, 4, 2, 1), // Gemma-class head_dim=256
            (KvCacheDtype::F16, 96, 16, 1, 1), // Odd head_dim=96 + group_size=16 (>8)
            (KvCacheDtype::F16, 64, 2, 2, 1),
            (KvCacheDtype::Q8_0, 64, 4, 2, 1),
            (KvCacheDtype::Q8_0, 64, 4, 2, 2),
            (KvCacheDtype::Q8_0, 64, 2, 2, 3),
        ] {
            let mut cache = KvCache::new(1, seq_len + 8, n_kv_heads, head_dim, dtype).unwrap();
            let k_seq: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
                .map(|i| (((i * 29 + 7) % 199) as f32 - 99.0) * 0.011)
                .collect();
            let v_seq: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
                .map(|i| (((i * 37 + 13) % 197) as f32 - 98.0) * 0.013)
                .collect();
            cache.append_kv(0, 0, seq_len, &k_seq, &v_seq).unwrap();
            let q: Vec<f32> = (0..m_rows * n_heads * head_dim)
                .map(|i| (((i * 19 + 3) % 131) as f32 - 65.0) * 0.023)
                .collect();
            let start_pos = seq_len - m_rows;
            let mut out_ref = vec![0.0f32; q.len()];
            let mut out_par = vec![0.0f32; q.len()];
            tiled_gqa_attention(
                &cache,
                0,
                &q,
                start_pos,
                m_rows,
                n_heads,
                &mut out_ref,
                Some(&ref_pool),
            )
            .unwrap();
            tiled_gqa_attention(
                &cache,
                0,
                &q,
                start_pos,
                m_rows,
                n_heads,
                &mut out_par,
                Some(&pool),
            )
            .unwrap();
            let stats = compute_parity_stats(&out_ref, &out_par);
            let f16_split_k = dtype == KvCacheDtype::F16 && {
                let total_g = m_rows * n_kv_heads;
                let gs = n_heads / n_kv_heads;
                let sub = (6 / total_g).min(gs).max(1);
                gs <= 8 && total_g < 6 && total_g * sub < 6 && (8 / total_g) >= 2
            };
            let (tol, min_cos) = if f16_split_k {
                (1e-2, 0.9999)
            } else {
                (1e-4, 0.99999)
            };
            assert!(
                stats.max_abs_err < tol && stats.cosine_similarity > min_cos,
                "split-K mismatch dtype={dtype:?} d={head_dim} h={n_heads}/{n_kv_heads} m={m_rows}: max_err={} cos={}",
                stats.max_abs_err,
                stats.cosine_similarity
            );
        }
    }
}
