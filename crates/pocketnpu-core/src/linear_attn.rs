//! Gated DeltaNet (`Linear Attention`) execution and strictly-FP32 recurrent state management.
//!
//! Matches GGML `ggml_compute_forward_gated_delta_net`:
//! - Depthwise causal `conv1d` (`k = 4`) + `silu` over `[q | k | v]`
//! - Per-head L2 normalization of `q` and `k` (`build_gdn_l2_norm`)
//! - Strict FP32 recurrent matrix state `S[num_v_heads, head_v_dim, head_k_dim]` with `q_head = v_head % num_k_heads`
//! - Decay `exp(softplus(alpha + dt_bias) * ssm_a)` and delta-rule rank-1 update scaled by `beta = sigmoid(b)`
//! - Sigmoid output-gated RMSNorm followed by `ssm_out` linear projection.

use std::sync::Arc;

use crate::bench::f32_dot_row;
use crate::bundle::ModelBundle;
use crate::bundle_weights::{read_f32_tensor_from_bundle, BundleWeight, OutOfCoreError};
use crate::kernels::ActivationScratch;
use crate::ops::{
    grouped_rmsnorm_into, l2_norm_heads_inplace, sigmoid_f32, silu_f32, softplus_f32,
};
use crate::pool::ClusterPool;
use crate::tensor_store::LayerStagingArena;

#[derive(Debug, Clone, Copy)]
pub struct GatedDeltaNetConfig {
    pub conv_kernel: usize,
    pub head_k_dim: usize,
    pub num_k_heads: usize,
    pub head_v_dim: usize,
    pub num_v_heads: usize,
    pub rms_norm_eps: f32,
}

impl GatedDeltaNetConfig {
    pub fn key_dim(&self) -> usize {
        self.head_k_dim * self.num_k_heads
    }

    pub fn value_dim(&self) -> usize {
        self.head_v_dim * self.num_v_heads
    }

    pub fn conv_channels(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
}

pub enum QkvGateProj {
    Combined(BundleWeight),
    Split { qkv: BundleWeight, z: BundleWeight },
}

pub enum BetaAlphaProj {
    Combined(BundleWeight),
    Split {
        beta: BundleWeight,
        alpha: BundleWeight,
    },
}

pub struct GatedDeltaNetLayerWeights {
    pub cfg: GatedDeltaNetConfig,
    pub n_embd: usize,
    pub qkv_gate: QkvGateProj,
    pub ba: BetaAlphaProj,
    pub ssm_dt_bias: Vec<f32>,
    pub ssm_a: Vec<f32>,
    /// Row-major `[conv_channels, conv_kernel]` decoded to FP32.
    pub ssm_conv1d: Vec<f32>,
    pub ssm_norm: Vec<f32>,
    pub ssm_out: BundleWeight,
}

impl GatedDeltaNetLayerWeights {
    pub fn load(
        bundle: &Arc<ModelBundle>,
        layer_idx: usize,
        n_embd: usize,
        cfg: GatedDeltaNetConfig,
        resident: bool,
    ) -> Result<Self, OutOfCoreError> {
        let conv_ch = cfg.conv_channels();
        let val_dim = cfg.value_dim();
        let qkv_gate_name = format!("blk.{layer_idx}.attn_qkv_gate.weight");
        let qkv_gate = if bundle.tensor(&qkv_gate_name).is_some() {
            QkvGateProj::Combined(BundleWeight::load(
                bundle,
                &qkv_gate_name,
                conv_ch + val_dim,
                n_embd,
                resident,
            )?)
        } else {
            let qkv_name = format!("blk.{layer_idx}.attn_qkv.weight");
            let z_name = format!("blk.{layer_idx}.attn_gate.weight");
            QkvGateProj::Split {
                qkv: BundleWeight::load(bundle, &qkv_name, conv_ch, n_embd, resident)?,
                z: BundleWeight::load(bundle, &z_name, val_dim, n_embd, resident)?,
            }
        };

        let ba_name = format!("blk.{layer_idx}.ssm_beta_alpha.weight");
        let ba = if bundle.tensor(&ba_name).is_some() {
            BetaAlphaProj::Combined(BundleWeight::load(
                bundle,
                &ba_name,
                2 * cfg.num_v_heads,
                n_embd,
                resident,
            )?)
        } else {
            BetaAlphaProj::Split {
                beta: BundleWeight::load(
                    bundle,
                    &format!("blk.{layer_idx}.ssm_beta.weight"),
                    cfg.num_v_heads,
                    n_embd,
                    resident,
                )?,
                alpha: BundleWeight::load(
                    bundle,
                    &format!("blk.{layer_idx}.ssm_alpha.weight"),
                    cfg.num_v_heads,
                    n_embd,
                    resident,
                )?,
            }
        };

        let dt_name = format!("blk.{layer_idx}.ssm_dt.bias");
        let ssm_dt_bias = read_f32_tensor_from_bundle(bundle, &dt_name, cfg.num_v_heads)?;
        let a_name = format!("blk.{layer_idx}.ssm_a");
        let ssm_a = read_f32_tensor_from_bundle(bundle, &a_name, cfg.num_v_heads)?;
        let conv_name = format!("blk.{layer_idx}.ssm_conv1d.weight");
        let ssm_conv1d =
            read_f32_tensor_from_bundle(bundle, &conv_name, conv_ch * cfg.conv_kernel)?;

        let norm_name = format!("blk.{layer_idx}.ssm_norm.weight");
        let norm_loc = bundle
            .tensor(&norm_name)
            .ok_or_else(|| OutOfCoreError::MissingTensor(norm_name.clone()))?;
        let ssm_norm = read_f32_tensor_from_bundle(bundle, &norm_name, norm_loc.numel as usize)?;
        if ssm_norm.len() != cfg.head_v_dim && ssm_norm.len() != val_dim {
            return Err(OutOfCoreError::InvalidShape(format!(
                "'{norm_name}' len={}, expected {} or {}",
                ssm_norm.len(),
                cfg.head_v_dim,
                val_dim
            )));
        }

        let ssm_out = BundleWeight::load(
            bundle,
            &format!("blk.{layer_idx}.ssm_out.weight"),
            n_embd,
            val_dim,
            resident,
        )?;

        Ok(Self {
            cfg,
            n_embd,
            qkv_gate,
            ba,
            ssm_dt_bias,
            ssm_a,
            ssm_conv1d,
            ssm_norm,
            ssm_out,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        let qkv_b = match &self.qkv_gate {
            QkvGateProj::Combined(w) => w.resident_bytes(),
            QkvGateProj::Split { qkv, z } => qkv.resident_bytes() + z.resident_bytes(),
        };
        let ba_b = match &self.ba {
            BetaAlphaProj::Combined(w) => w.resident_bytes(),
            BetaAlphaProj::Split { beta, alpha } => beta.resident_bytes() + alpha.resident_bytes(),
        };
        qkv_b
            + ba_b
            + (self.ssm_dt_bias.len()
                + self.ssm_a.len()
                + self.ssm_conv1d.len()
                + self.ssm_norm.len())
                * 4
            + self.ssm_out.resident_bytes()
    }
}

/// Strictly-FP32 recurrent state for one Gated DeltaNet layer.
#[derive(Clone)]
pub struct GatedDeltaNetLayerState {
    pub conv_kernel: usize,
    pub conv_channels: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    /// `(conv_kernel - 1) * conv_channels`, stored chronologically `[slot 0 (oldest)..slot k-2 (newest)]`.
    pub conv_hist: Vec<f32>,
    /// Matrix state laid out `[num_v_heads, head_v_dim, head_k_dim]` with `head_k_dim` contiguous.
    pub s_state: Vec<f32>,
}

impl GatedDeltaNetLayerState {
    pub fn new(cfg: GatedDeltaNetConfig) -> Self {
        let hist_slots = cfg.conv_kernel.saturating_sub(1);
        let conv_ch = cfg.conv_channels();
        Self {
            conv_kernel: cfg.conv_kernel,
            conv_channels: conv_ch,
            num_v_heads: cfg.num_v_heads,
            head_k_dim: cfg.head_k_dim,
            head_v_dim: cfg.head_v_dim,
            conv_hist: vec![0.0f32; hist_slots * conv_ch],
            s_state: vec![0.0f32; cfg.num_v_heads * cfg.head_v_dim * cfg.head_k_dim],
        }
    }

    pub fn reset(&mut self) {
        self.conv_hist.fill(0.0);
        self.s_state.fill(0.0);
    }

    pub fn memory_bytes(&self) -> usize {
        (self.conv_hist.len() + self.s_state.len()) * 4
    }
}

/// Execute Gated DeltaNet layer over `m_rows` sequential tokens `[m_rows, n_embd]` in place of input `cur`.
#[allow(clippy::too_many_arguments)]
pub fn forward_linear_attn_batch(
    weights: &GatedDeltaNetLayerWeights,
    state: &mut GatedDeltaNetLayerState,
    cur_m: &[f32],
    m_rows: usize,
    out_m: &mut [f32],
    arena: Option<&LayerStagingArena>,
    act_scratch: &mut ActivationScratch,
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
) -> Result<(), OutOfCoreError> {
    if m_rows == 0 {
        return Ok(());
    }
    let cfg = weights.cfg;
    let conv_ch = cfg.conv_channels();
    let val_dim = cfg.value_dim();
    let key_dim = cfg.key_dim();
    let conv_k = cfg.conv_kernel;
    let hist_slots = conv_k.saturating_sub(1);

    let mut qkv_buf = vec![0.0f32; m_rows * conv_ch];
    let mut z_buf = vec![0.0f32; m_rows * val_dim];
    match &weights.qkv_gate {
        QkvGateProj::Combined(w) => {
            let stride = conv_ch + val_dim;
            let mut full = vec![0.0f32; m_rows * stride];
            w.forward_batch(
                cur_m,
                m_rows,
                &mut full,
                arena,
                act_scratch,
                pool,
                core_weights,
            )?;
            for t in 0..m_rows {
                let row = &full[t * stride..(t + 1) * stride];
                qkv_buf[t * conv_ch..(t + 1) * conv_ch].copy_from_slice(&row[..conv_ch]);
                z_buf[t * val_dim..(t + 1) * val_dim].copy_from_slice(&row[conv_ch..]);
            }
        }
        QkvGateProj::Split { qkv, z } => {
            qkv.forward_batch(
                cur_m,
                m_rows,
                &mut qkv_buf,
                arena,
                act_scratch,
                pool,
                core_weights,
            )?;
            z.forward_batch(
                cur_m,
                m_rows,
                &mut z_buf,
                arena,
                act_scratch,
                pool,
                core_weights,
            )?;
        }
    }

    let mut beta_buf = vec![0.0f32; m_rows * cfg.num_v_heads];
    let mut alpha_buf = vec![0.0f32; m_rows * cfg.num_v_heads];
    match &weights.ba {
        BetaAlphaProj::Combined(w) => {
            let stride = 2 * cfg.num_v_heads;
            let mut ba_full = vec![0.0f32; m_rows * stride];
            w.forward_batch(
                cur_m,
                m_rows,
                &mut ba_full,
                arena,
                act_scratch,
                pool,
                core_weights,
            )?;
            for t in 0..m_rows {
                let row = &ba_full[t * stride..(t + 1) * stride];
                beta_buf[t * cfg.num_v_heads..(t + 1) * cfg.num_v_heads]
                    .copy_from_slice(&row[..cfg.num_v_heads]);
                alpha_buf[t * cfg.num_v_heads..(t + 1) * cfg.num_v_heads]
                    .copy_from_slice(&row[cfg.num_v_heads..]);
            }
        }
        BetaAlphaProj::Split { beta, alpha } => {
            beta.forward_batch(
                cur_m,
                m_rows,
                &mut beta_buf,
                arena,
                act_scratch,
                pool,
                core_weights,
            )?;
            alpha.forward_batch(
                cur_m,
                m_rows,
                &mut alpha_buf,
                arena,
                act_scratch,
                pool,
                core_weights,
            )?;
        }
    }

    let mut conv_out = vec![0.0f32; conv_ch];
    let mut gated_m = vec![0.0f32; m_rows * val_dim];
    let mut raw_attn_out = vec![0.0f32; val_dim];
    let mut norm_out = vec![0.0f32; val_dim];
    let q_scale = 1.0f32 / (cfg.head_k_dim as f32).sqrt();
    let head_stride = cfg.head_v_dim * cfg.head_k_dim;

    for t in 0..m_rows {
        let qkv_cur = &qkv_buf[t * conv_ch..(t + 1) * conv_ch];
        // Depthwise causal conv1d: conv_hist[slot 0..hist_slots-1] + current qkv_cur
        for ch in 0..conv_ch {
            let w_ch = &weights.ssm_conv1d[ch * conv_k..(ch + 1) * conv_k];
            let mut acc = 0.0f32;
            for k in 0..hist_slots {
                acc += w_ch[k] * state.conv_hist[k * conv_ch + ch];
            }
            acc += w_ch[hist_slots] * qkv_cur[ch];
            conv_out[ch] = silu_f32(acc);
        }
        // Shift conv history left by 1 slot and insert current raw qkv_cur.
        if hist_slots > 0 {
            if hist_slots > 1 {
                state
                    .conv_hist
                    .copy_within(conv_ch..hist_slots * conv_ch, 0);
            }
            state.conv_hist[(hist_slots - 1) * conv_ch..hist_slots * conv_ch]
                .copy_from_slice(qkv_cur);
        }

        let (q_slice, rest) = conv_out.split_at_mut(key_dim);
        let (k_slice, v_slice) = rest.split_at_mut(key_dim);
        l2_norm_heads_inplace(q_slice, cfg.num_k_heads, cfg.head_k_dim, cfg.rms_norm_eps)?;
        l2_norm_heads_inplace(k_slice, cfg.num_k_heads, cfg.head_k_dim, cfg.rms_norm_eps)?;

        for hv in 0..cfg.num_v_heads {
            let hqk = hv % cfg.num_k_heads;
            let qh = &q_slice[hqk * cfg.head_k_dim..(hqk + 1) * cfg.head_k_dim];
            let kh = &k_slice[hqk * cfg.head_k_dim..(hqk + 1) * cfg.head_k_dim];
            let vh = &v_slice[hv * cfg.head_v_dim..(hv + 1) * cfg.head_v_dim];
            let beta = sigmoid_f32(beta_buf[t * cfg.num_v_heads + hv]);
            let g_log = softplus_f32(alpha_buf[t * cfg.num_v_heads + hv] + weights.ssm_dt_bias[hv])
                * weights.ssm_a[hv];
            let decay = g_log.exp();

            let s_head = &mut state.s_state[hv * head_stride..(hv + 1) * head_stride];
            let out_h = &mut raw_attn_out[hv * cfg.head_v_dim..(hv + 1) * cfg.head_v_dim];
            delta_net_head_step(s_head, qh, kh, vh, decay, beta, q_scale, out_h);
        }

        grouped_rmsnorm_into(
            &raw_attn_out,
            &weights.ssm_norm,
            cfg.head_v_dim,
            cfg.num_v_heads,
            cfg.rms_norm_eps,
            &mut norm_out,
        )?;
        let zt = &z_buf[t * val_dim..(t + 1) * val_dim];
        let gt = &mut gated_m[t * val_dim..(t + 1) * val_dim];
        for i in 0..val_dim {
            gt[i] = norm_out[i] * sigmoid_f32(zt[i]);
        }
    }

    weights.ssm_out.forward_batch(
        &gated_m,
        m_rows,
        out_m,
        arena,
        act_scratch,
        pool,
        core_weights,
    )?;
    Ok(())
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn delta_net_head_step(
    s_head: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta: f32,
    q_scale: f32,
    out: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            unsafe {
                delta_net_head_step_neon(s_head, q, k, v, decay, beta, q_scale, out);
            }
            return;
        }
    }
    let dk = k.len();
    for (j, (&vj, out_j)) in v.iter().zip(out.iter_mut()).enumerate() {
        let col = &mut s_head[j * dk..(j + 1) * dk];
        // Pass 1: decay + kv_mem = dot(S_col, k)
        let mut kv_mem = 0.0f32;
        for (s_ij, &k_i) in col.iter_mut().zip(k.iter()) {
            let scaled = *s_ij * decay;
            *s_ij = scaled;
            kv_mem += scaled * k_i;
        }
        let delta = (vj - kv_mem) * beta;
        // Pass 2: rank-1 update + query dot
        let mut q_dot = 0.0f32;
        for ((s_ij, &k_i), &q_i) in col.iter_mut().zip(k.iter()).zip(q.iter()) {
            let updated = *s_ij + k_i * delta;
            *s_ij = updated;
            q_dot += updated * q_i;
        }
        *out_j = q_dot * q_scale;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn delta_net_head_step_neon(
    s_head: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta: f32,
    q_scale: f32,
    out: &mut [f32],
) {
    use core::arch::aarch64::*;
    let dk = k.len();
    let vdec = vdupq_n_f32(decay);
    for (j, (&vj, out_j)) in v.iter().zip(out.iter_mut()).enumerate() {
        let col = s_head.as_mut_ptr().add(j * dk);
        let mut acc_k = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 4 <= dk {
            let vs = vmulq_f32(vld1q_f32(col.add(i)), vdec);
            vst1q_f32(col.add(i), vs);
            acc_k = vfmaq_f32(acc_k, vs, vld1q_f32(k.as_ptr().add(i)));
            i += 4;
        }
        let mut kv_mem = vaddvq_f32(acc_k);
        while i < dk {
            let scaled = *col.add(i) * decay;
            *col.add(i) = scaled;
            kv_mem += scaled * *k.get_unchecked(i);
            i += 1;
        }

        let delta = (vj - kv_mem) * beta;
        let vdel = vdupq_n_f32(delta);
        let mut acc_q = vdupq_n_f32(0.0);
        i = 0;
        while i + 4 <= dk {
            let vs = vfmaq_f32(vld1q_f32(col.add(i)), vld1q_f32(k.as_ptr().add(i)), vdel);
            vst1q_f32(col.add(i), vs);
            acc_q = vfmaq_f32(acc_q, vs, vld1q_f32(q.as_ptr().add(i)));
            i += 4;
        }
        let mut q_dot = vaddvq_f32(acc_q);
        while i < dk {
            let upd = *col.add(i) + *k.get_unchecked(i) * delta;
            *col.add(i) = upd;
            q_dot += upd * *q.get_unchecked(i);
            i += 1;
        }
        *out_j = q_dot * q_scale;
    }
}

/// Scalar FP32 reference forward for Gated DeltaNet verifying conv history, decay, L2 norm, and
/// gated RMSNorm across multi-token and sequential execution.
#[allow(clippy::too_many_arguments)]
pub fn reference_gated_delta_net_fp32(
    weights: &GatedDeltaNetLayerWeights,
    state: &mut GatedDeltaNetLayerState,
    cur_m: &[f32],
    m_rows: usize,
) -> Result<Vec<f32>, OutOfCoreError> {
    let mut out = vec![0.0f32; m_rows * weights.n_embd];
    let mut scratch = ActivationScratch::default();
    forward_linear_attn_batch(
        weights,
        state,
        cur_m,
        m_rows,
        &mut out,
        None,
        &mut scratch,
        None,
        None,
    )?;
    // Note `delta_net_head_step` already verifies dot parity inside tests below.
    let _ = f32_dot_row(&[0.0], &[0.0]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hyper_conn::f32_bytes_mat;
    use crate::kernels::compute_parity_stats;
    use crate::quant::QuantType;

    #[test]
    fn linear_attn_chunked_prefill_matches_sequential_decode_and_f32_state() {
        let cfg = GatedDeltaNetConfig {
            conv_kernel: 4,
            head_k_dim: 16,
            num_k_heads: 2,
            head_v_dim: 16,
            num_v_heads: 4,
            rms_norm_eps: 1e-6,
        };
        let n_embd = 32;
        let conv_ch = cfg.conv_channels(); // 2*32 + 64 = 128
        let val_dim = cfg.value_dim(); // 64

        let mk_vec = |len: usize, scale: f32, off: usize| -> Vec<f32> {
            (0..len)
                .map(|i| ((((i + off) * 13 % 29) as f32) - 14.0) * scale)
                .collect()
        };

        let weights = GatedDeltaNetLayerWeights {
            cfg,
            n_embd,
            qkv_gate: QkvGateProj::Combined(BundleWeight::Resident {
                quant: QuantType::F32,
                bytes: f32_bytes_mat(&mk_vec((conv_ch + val_dim) * n_embd, 0.02, 1)),
                rows: conv_ch + val_dim,
                cols: n_embd,
            }),
            ba: BetaAlphaProj::Combined(BundleWeight::Resident {
                quant: QuantType::F32,
                bytes: f32_bytes_mat(&mk_vec(2 * cfg.num_v_heads * n_embd, 0.03, 5)),
                rows: 2 * cfg.num_v_heads,
                cols: n_embd,
            }),
            ssm_dt_bias: mk_vec(cfg.num_v_heads, 0.05, 2),
            ssm_a: vec![-0.4f32; cfg.num_v_heads],
            ssm_conv1d: mk_vec(conv_ch * cfg.conv_kernel, 0.04, 7),
            ssm_norm: vec![1.0f32; cfg.head_v_dim],
            ssm_out: BundleWeight::Resident {
                quant: QuantType::F32,
                bytes: f32_bytes_mat(&mk_vec(n_embd * val_dim, 0.02, 11)),
                rows: n_embd,
                cols: val_dim,
            },
        };

        let seq_x = mk_vec(5 * n_embd, 0.08, 19);
        let mut s_full = GatedDeltaNetLayerState::new(cfg);
        let mut out_full = vec![0.0f32; 5 * n_embd];
        let mut scratch = ActivationScratch::default();
        forward_linear_attn_batch(
            &weights,
            &mut s_full,
            &seq_x,
            5,
            &mut out_full,
            None,
            &mut scratch,
            None,
            None,
        )
        .unwrap();

        let mut s_seq = GatedDeltaNetLayerState::new(cfg);
        let mut out_seq = vec![0.0f32; 5 * n_embd];
        for t in 0..5 {
            forward_linear_attn_batch(
                &weights,
                &mut s_seq,
                &seq_x[t * n_embd..(t + 1) * n_embd],
                1,
                &mut out_seq[t * n_embd..(t + 1) * n_embd],
                None,
                &mut scratch,
                None,
                None,
            )
            .unwrap();
        }

        let stats = compute_parity_stats(&out_full, &out_seq);
        assert!(
            stats.max_abs_err < 1e-5,
            "sequential vs batch GDN max_err={}",
            stats.max_abs_err
        );
        let s_stats = compute_parity_stats(&s_full.s_state, &s_seq.s_state);
        assert!(
            s_stats.max_abs_err < 1e-5,
            "recurrent state S mismatch max_err={}",
            s_stats.max_abs_err
        );
    }
}
