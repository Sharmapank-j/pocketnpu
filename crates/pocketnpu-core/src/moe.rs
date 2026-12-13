//! Mixture-of-Experts (`256` experts, `top-k = 8`, gated shared expert) router and
//! out-of-core execution via `ExpertCachePool` and `ExpertTransitionPredictor`.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::bench::f32_dot_row;
use crate::bundle::ModelBundle;
use crate::bundle_weights::{read_f32_tensor_from_bundle, BundleWeight, OutOfCoreError};
use crate::kernels::{
    quantized_gemm_batch_shared, ActivationScratch, FusedProjection, KernelError,
};
use crate::ops::{add_assign, sigmoid_f32, silu_mul_inplace, softmax_inplace};
use crate::pool::ClusterPool;
use crate::tensor_store::{ExpertCachePool, ExpertTransitionPredictor, LayerStagingArena};

pub struct SharedExpertWeights {
    pub gate: BundleWeight,
    pub up: BundleWeight,
    pub down: BundleWeight,
    pub gate_inp: Vec<f32>,
}

impl SharedExpertWeights {
    pub fn load(
        bundle: &Arc<ModelBundle>,
        layer_idx: usize,
        n_embd: usize,
        shexp_ffn_dim: usize,
        resident: bool,
    ) -> Result<Option<Self>, OutOfCoreError> {
        let g_name = format!("blk.{layer_idx}.ffn_gate_shexp.weight");
        let u_name = format!("blk.{layer_idx}.ffn_up_shexp.weight");
        let d_name = format!("blk.{layer_idx}.ffn_down_shexp.weight");
        let inp_name = format!("blk.{layer_idx}.ffn_gate_inp_shexp.weight");
        if bundle.tensor(&u_name).is_none() || bundle.tensor(&g_name).is_none() {
            return Ok(None);
        }
        let gate = BundleWeight::load(bundle, &g_name, shexp_ffn_dim, n_embd, resident)?;
        let up = BundleWeight::load(bundle, &u_name, shexp_ffn_dim, n_embd, resident)?;
        let down = BundleWeight::load(bundle, &d_name, n_embd, shexp_ffn_dim, resident)?;
        let gate_inp = read_f32_tensor_from_bundle(bundle, &inp_name, n_embd)?;
        Ok(Some(Self {
            gate,
            up,
            down,
            gate_inp,
        }))
    }

    pub fn resident_bytes(&self) -> usize {
        self.gate.resident_bytes()
            + self.up.resident_bytes()
            + self.down.resident_bytes()
            + self.gate_inp.len() * 4
    }
}

pub struct MoeLayerWeights {
    pub layer_idx: usize,
    pub n_embd: usize,
    pub expert_ffn_dim: usize,
    pub n_experts: usize,
    pub n_expert_used: usize,
    pub expert_weights_scale: f32,
    pub router_gate_inp: BundleWeight,
    pub shared_expert: Option<SharedExpertWeights>,
}

impl MoeLayerWeights {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        bundle: &Arc<ModelBundle>,
        layer_idx: usize,
        n_embd: usize,
        expert_ffn_dim: usize,
        shexp_ffn_dim: usize,
        n_experts: usize,
        n_expert_used: usize,
        expert_weights_scale: f32,
        resident: bool,
    ) -> Result<Self, OutOfCoreError> {
        let router_gate_inp = BundleWeight::load(
            bundle,
            &format!("blk.{layer_idx}.ffn_gate_inp.weight"),
            n_experts,
            n_embd,
            resident,
        )?;
        let shared_expert =
            SharedExpertWeights::load(bundle, layer_idx, n_embd, shexp_ffn_dim, resident)?;
        Ok(Self {
            layer_idx,
            n_embd,
            expert_ffn_dim,
            n_experts,
            n_expert_used,
            expert_weights_scale,
            router_gate_inp,
            shared_expert,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        self.router_gate_inp.resident_bytes()
            + self
                .shared_expert
                .as_ref()
                .map_or(0, SharedExpertWeights::resident_bytes)
    }
}

/// Evaluate the MoE router for `m_rows` tokens: softmax over all `n_experts` logits, select
/// top `k_used`, normalize by clamped sum `>= 6.103515625e-5`, and apply optional `w_scale`.
#[allow(clippy::too_many_arguments)]
pub fn route_moe_tokens(
    weights: &MoeLayerWeights,
    cur_m: &[f32],
    m_rows: usize,
    arena: Option<&LayerStagingArena>,
    act_scratch: &mut ActivationScratch,
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
) -> Result<Vec<Vec<(usize, f32)>>, OutOfCoreError> {
    let ne = weights.n_experts;
    let ku = weights.n_expert_used.min(ne);
    let mut logits = vec![0.0f32; m_rows * ne];
    weights.router_gate_inp.forward_batch(
        cur_m,
        m_rows,
        &mut logits,
        arena,
        act_scratch,
        pool,
        core_weights,
    )?;

    let mut ranked: Vec<(usize, f32)> = Vec::with_capacity(ne);
    let mut out = Vec::with_capacity(m_rows);
    let scale = if weights.expert_weights_scale != 0.0 && weights.expert_weights_scale != 1.0 {
        weights.expert_weights_scale
    } else {
        1.0
    };

    for t in 0..m_rows {
        let row = &mut logits[t * ne..(t + 1) * ne];
        softmax_inplace(row);
        ranked.clear();
        for (e, &p) in row.iter().enumerate() {
            ranked.push((e, p));
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(ku);

        let sum_w: f32 = ranked.iter().map(|x| x.1).sum::<f32>().max(6.103_515_6e-5);
        let inv_sum = scale / sum_w;
        for (_, w) in ranked.iter_mut() {
            *w *= inv_sum;
        }
        out.push(ranked.clone());
    }
    Ok(out)
}

/// Execute MoE layer `weights.layer_idx` out-of-core across `m_rows` tokens, batching tokens per
/// active expert and running the gated shared expert when present.
#[allow(clippy::too_many_arguments)]
pub fn forward_moe_batch(
    weights: &MoeLayerWeights,
    expert_cache: &Arc<ExpertCachePool>,
    predictor: Option<&mut ExpertTransitionPredictor>,
    prev_primary_expert: Option<usize>,
    cur_m: &[f32],
    m_rows: usize,
    out_m: &mut [f32],
    arena: Option<&LayerStagingArena>,
    act_scratch: &mut ActivationScratch,
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
) -> Result<Option<usize>, OutOfCoreError> {
    if m_rows == 0 {
        return Ok(prev_primary_expert);
    }
    let d = weights.n_embd;
    let ffn_d = weights.expert_ffn_dim;
    let selections = route_moe_tokens(
        weights,
        cur_m,
        m_rows,
        arena,
        act_scratch,
        pool,
        core_weights,
    )?;

    // Group tokens per unique active expert so each streamed expert runs once across all tokens needing it.
    let mut by_expert: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
    for (t, picks) in selections.iter().enumerate() {
        for &(exp_id, w) in picks {
            by_expert.entry(exp_id).or_default().push((t, w));
        }
    }

    let first_tok_experts: Vec<usize> = selections
        .first()
        .map(|v| v.iter().map(|&(e, _)| e).collect())
        .unwrap_or_default();
    let cur_primary = first_tok_experts.first().copied();

    // Overlap I/O: submit async prefetches for active experts in THIS layer AND transition hints for layer+1.
    let all_layer_experts: Vec<usize> = by_expert.keys().copied().collect();
    if all_layer_experts.len() > 1 {
        expert_cache.submit_prefetch(weights.layer_idx, &all_layer_experts[1..]);
    }
    if let Some(pred) = predictor {
        pred.observe_and_prefetch(
            weights.layer_idx,
            &first_tok_experts,
            prev_primary_expert,
            expert_cache,
        );
    }

    out_m[..m_rows * d].fill(0.0);
    let mut sub_in = Vec::new();
    let mut gate_buf = Vec::new();
    let mut up_buf = Vec::new();
    let mut down_buf = Vec::new();

    for (exp_id, tok_weights) in &by_expert {
        let k_toks = tok_weights.len();
        sub_in.resize(k_toks * d, 0.0);
        for (i, &(tok_idx, _)) in tok_weights.iter().enumerate() {
            sub_in[i * d..(i + 1) * d].copy_from_slice(&cur_m[tok_idx * d..(tok_idx + 1) * d]);
        }
        gate_buf.resize(k_toks * ffn_d, 0.0);
        up_buf.resize(k_toks * ffn_d, 0.0);
        down_buf.resize(k_toks * d, 0.0);

        let guard = expert_cache.acquire_expert(weights.layer_idx, *exp_id)?;
        let mut inner_err: Option<KernelError> = None;
        guard.slice(|raw, layout| {
            let w_gate = &raw[layout.gate_range.0..layout.gate_range.1];
            let w_up = &raw[layout.up_range.0..layout.up_range.1];
            let w_down = &raw[layout.down_range.0..layout.down_range.1];

            if layout.gate_quant == layout.up_quant {
                let mut both = [
                    FusedProjection {
                        quant: layout.gate_quant,
                        weights_raw: w_gate,
                        packed_payload: None,
                        packed_stride: 0,
                        rows: ffn_d,
                        out_m: &mut gate_buf[..k_toks * ffn_d],
                    },
                    FusedProjection {
                        quant: layout.up_quant,
                        weights_raw: w_up,
                        packed_payload: None,
                        packed_stride: 0,
                        rows: ffn_d,
                        out_m: &mut up_buf[..k_toks * ffn_d],
                    },
                ];
                if let Err(e) = quantized_gemm_batch_shared(
                    &sub_in[..k_toks * d],
                    d,
                    k_toks,
                    &mut both,
                    act_scratch,
                    pool,
                    core_weights,
                ) {
                    inner_err = Some(e);
                    return;
                }
            } else {
                let mut g = [FusedProjection {
                    quant: layout.gate_quant,
                    weights_raw: w_gate,
                    packed_payload: None,
                    packed_stride: 0,
                    rows: ffn_d,
                    out_m: &mut gate_buf[..k_toks * ffn_d],
                }];
                if let Err(e) = quantized_gemm_batch_shared(
                    &sub_in[..k_toks * d],
                    d,
                    k_toks,
                    &mut g,
                    act_scratch,
                    pool,
                    core_weights,
                ) {
                    inner_err = Some(e);
                    return;
                }
                let mut u = [FusedProjection {
                    quant: layout.up_quant,
                    weights_raw: w_up,
                    packed_payload: None,
                    packed_stride: 0,
                    rows: ffn_d,
                    out_m: &mut up_buf[..k_toks * ffn_d],
                }];
                if let Err(e) = quantized_gemm_batch_shared(
                    &sub_in[..k_toks * d],
                    d,
                    k_toks,
                    &mut u,
                    act_scratch,
                    pool,
                    core_weights,
                ) {
                    inner_err = Some(e);
                    return;
                }
            }

            if let Err(e) =
                silu_mul_inplace(&mut gate_buf[..k_toks * ffn_d], &up_buf[..k_toks * ffn_d])
            {
                inner_err = Some(e);
                return;
            }

            let mut dn = [FusedProjection {
                quant: layout.down_quant,
                weights_raw: w_down,
                packed_payload: None,
                packed_stride: 0,
                rows: d,
                out_m: &mut down_buf[..k_toks * d],
            }];
            if let Err(e) = quantized_gemm_batch_shared(
                &gate_buf[..k_toks * ffn_d],
                ffn_d,
                k_toks,
                &mut dn,
                act_scratch,
                pool,
                core_weights,
            ) {
                inner_err = Some(e);
            }
        });
        drop(guard);
        if let Some(e) = inner_err {
            return Err(e.into());
        }

        for (i, &(tok_idx, weight)) in tok_weights.iter().enumerate() {
            let src = &down_buf[i * d..(i + 1) * d];
            let dst = &mut out_m[tok_idx * d..(tok_idx + 1) * d];
            for j in 0..d {
                dst[j] += weight * src[j];
            }
        }
    }

    if let Some(sh) = &weights.shared_expert {
        let sh_d = sh.gate.rows();
        let mut sh_gate = vec![0.0f32; m_rows * sh_d];
        let mut sh_up = vec![0.0f32; m_rows * sh_d];
        let mut sh_down = vec![0.0f32; m_rows * d];
        sh.gate.forward_batch(
            cur_m,
            m_rows,
            &mut sh_gate,
            arena,
            act_scratch,
            pool,
            core_weights,
        )?;
        sh.up.forward_batch(
            cur_m,
            m_rows,
            &mut sh_up,
            arena,
            act_scratch,
            pool,
            core_weights,
        )?;
        silu_mul_inplace(&mut sh_gate, &sh_up)?;
        sh.down.forward_batch(
            &sh_gate,
            m_rows,
            &mut sh_down,
            arena,
            act_scratch,
            pool,
            core_weights,
        )?;
        for t in 0..m_rows {
            let g_val = sigmoid_f32(f32_dot_row(&sh.gate_inp, &cur_m[t * d..(t + 1) * d]));
            for j in 0..d {
                sh_down[t * d + j] *= g_val;
            }
        }
        add_assign(&mut out_m[..m_rows * d], &sh_down)?;
    }

    Ok(cur_primary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::{BundleInputSpec, ModelBundle};
    use crate::gguf::GGUF_MAGIC;
    use crate::hyper_conn::f32_bytes_mat;
    use crate::kernels::compute_parity_stats;
    use crate::ops::silu_f32;
    use crate::tensor_store::ExpertCacheConfig;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn moe_streaming_matches_scalar_fp32_reference_and_respects_cache_budget() {
        let dir = std::env::temp_dir().join("pnpu_moe_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let d = 32usize;
        let ffn_d = 16usize;
        let shexp_d = 16usize;
        let n_exp = 6usize;
        let k_used = 2usize;
        let m_rows = 3usize;

        let mk = |n: usize, s: f32, off: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((((i + off) * 17 % 37) as f32) - 18.0) * s)
                .collect()
        };

        let gate_inp_f = mk(n_exp * d, 0.05, 1);
        let gate_exps_f = mk(n_exp * ffn_d * d, 0.03, 7);
        let up_exps_f = mk(n_exp * ffn_d * d, 0.03, 13);
        let down_exps_f = mk(n_exp * d * ffn_d, 0.03, 19);
        let sh_gate_f = mk(shexp_d * d, 0.04, 23);
        let sh_up_f = mk(shexp_d * d, 0.04, 29);
        let sh_down_f = mk(d * shexp_d, 0.04, 31);
        let sh_inp_f = mk(d, 0.05, 37);

        let path = dir.join("moe_test.gguf");
        let tensors: Vec<(&str, Vec<u64>, u32, Vec<u8>)> = vec![
            (
                "token_embd.weight",
                vec![d as u64, 16],
                0,
                vec![0; d * 16 * 4],
            ),
            (
                "blk.0.ffn_gate_inp.weight",
                vec![d as u64, n_exp as u64],
                0,
                f32_bytes_mat(&gate_inp_f),
            ),
            (
                "blk.0.ffn_gate_exps.weight",
                vec![d as u64, ffn_d as u64, n_exp as u64],
                0,
                f32_bytes_mat(&gate_exps_f),
            ),
            (
                "blk.0.ffn_up_exps.weight",
                vec![d as u64, ffn_d as u64, n_exp as u64],
                0,
                f32_bytes_mat(&up_exps_f),
            ),
            (
                "blk.0.ffn_down_exps.weight",
                vec![ffn_d as u64, d as u64, n_exp as u64],
                0,
                f32_bytes_mat(&down_exps_f),
            ),
            (
                "blk.0.ffn_gate_shexp.weight",
                vec![d as u64, shexp_d as u64],
                0,
                f32_bytes_mat(&sh_gate_f),
            ),
            (
                "blk.0.ffn_up_shexp.weight",
                vec![d as u64, shexp_d as u64],
                0,
                f32_bytes_mat(&sh_up_f),
            ),
            (
                "blk.0.ffn_down_shexp.weight",
                vec![shexp_d as u64, d as u64],
                0,
                f32_bytes_mat(&sh_down_f),
            ),
            (
                "blk.0.ffn_gate_inp_shexp.weight",
                vec![d as u64],
                0,
                f32_bytes_mat(&sh_inp_f),
            ),
        ];
        let mut arch_bytes = Vec::new();
        push_str(&mut arch_bytes, "qwen4exp");
        let kvs = vec![
            ("general.architecture", 8u32, arch_bytes),
            ("qwen4exp.block_count", 4u32, 1u32.to_le_bytes().to_vec()),
            (
                "qwen4exp.attention.head_count_kv",
                4u32,
                1u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.key_length",
                4u32,
                16u32.to_le_bytes().to_vec(),
            ),
        ];

        let mut gguf = Vec::new();
        gguf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        gguf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, vt, val) in &kvs {
            push_str(&mut gguf, k);
            gguf.extend_from_slice(&vt.to_le_bytes());
            gguf.extend_from_slice(val);
        }
        let mut off = 0u64;
        for (name, dims, gt, data) in &tensors {
            push_str(&mut gguf, name);
            gguf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for dm in dims {
                gguf.extend_from_slice(&dm.to_le_bytes());
            }
            gguf.extend_from_slice(&gt.to_le_bytes());
            gguf.extend_from_slice(&off.to_le_bytes());
            off += data.len() as u64;
        }
        while gguf.len() % 32 != 0 {
            gguf.push(0);
        }
        for (_, _, _, data) in &tensors {
            gguf.extend_from_slice(data);
        }
        std::fs::write(&path, gguf).unwrap();

        let bundle = Arc::new(
            ModelBundle::discover_and_validate(&BundleInputSpec {
                model_inputs: vec![path.to_string_lossy().into_owned()],
                discover_siblings: false,
                ..BundleInputSpec::default()
            })
            .unwrap(),
        );
        // Tiny budget forcing repeated eviction while validating exact results.
        let expert_bytes = (2 * ffn_d * d + d * ffn_d) * 4;
        let cache = ExpertCachePool::open_from_bundle(
            Arc::clone(&bundle),
            ExpertCacheConfig {
                budget_bytes: expert_bytes * 2,
                io_threads: 1,
                verify_sidecar_checksums: false,
                enable_prefetch: true,
                decay_interval: 16,
            },
        )
        .unwrap();
        let moe = MoeLayerWeights::load(&bundle, 0, d, ffn_d, shexp_d, n_exp, k_used, 1.0, false)
            .unwrap();

        let cur = mk(m_rows * d, 0.08, 3);
        let mut out_batched = vec![0.0f32; m_rows * d];
        let mut scratch = ActivationScratch::default();
        let arena = LayerStagingArena::new(32 * 1024);
        forward_moe_batch(
            &moe,
            &cache,
            None,
            None,
            &cur,
            m_rows,
            &mut out_batched,
            Some(&arena),
            &mut scratch,
            None,
            None,
        )
        .unwrap();

        // Scalar FP32 naive token-by-token reference
        let mut out_ref = vec![0.0f32; m_rows * d];
        for t in 0..m_rows {
            let x = &cur[t * d..(t + 1) * d];
            let mut logits: Vec<f32> = (0..n_exp)
                .map(|e| f32_dot_row(&gate_inp_f[e * d..(e + 1) * d], x))
                .collect();
            softmax_inplace(&mut logits);
            let mut picks: Vec<(usize, f32)> = logits.into_iter().enumerate().collect();
            picks.sort_by(|a, b| b.1.total_cmp(&a.1));
            picks.truncate(k_used);
            let s: f32 = picks.iter().map(|p| p.1).sum();
            for (e, w) in picks {
                let wn = w / s;
                let g_base = e * ffn_d * d;
                let u_base = e * ffn_d * d;
                let d_base = e * d * ffn_d;
                let mut h = vec![0.0f32; ffn_d];
                for r in 0..ffn_d {
                    let g = f32_dot_row(&gate_exps_f[g_base + r * d..g_base + (r + 1) * d], x);
                    let u = f32_dot_row(&up_exps_f[u_base + r * d..u_base + (r + 1) * d], x);
                    h[r] = silu_f32(g) * u;
                }
                for j in 0..d {
                    out_ref[t * d + j] += wn
                        * f32_dot_row(
                            &down_exps_f[d_base + j * ffn_d..d_base + (j + 1) * ffn_d],
                            &h,
                        );
                }
            }
            let sh_gate = sigmoid_f32(f32_dot_row(&sh_inp_f, x));
            let mut sh_h = vec![0.0f32; shexp_d];
            for r in 0..shexp_d {
                let g = f32_dot_row(&sh_gate_f[r * d..(r + 1) * d], x);
                let u = f32_dot_row(&sh_up_f[r * d..(r + 1) * d], x);
                sh_h[r] = silu_f32(g) * u;
            }
            for j in 0..d {
                out_ref[t * d + j] +=
                    sh_gate * f32_dot_row(&sh_down_f[j * shexp_d..(j + 1) * shexp_d], &sh_h);
            }
        }

        let stats = compute_parity_stats(&out_ref, &out_batched);
        assert!(
            stats.max_abs_err < 1e-5,
            "MoE batched streaming mismatch max_err={}",
            stats.max_abs_err
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
