//! Engram / Per-Layer Embedding (PLE) out-of-core N-gram lookup and dilated causal conv1d.
//!
//! Matches GGML PLE N-gram gating + dilated causal conv1d semantics:
//! - Exact u64 N-gram hashing across `[t_p, t_{p-1}, ..., t_{p-n+1}]` with EOS reset
//! - Out-of-core quantized row slices via `ModelBundle::read_tensor_slice` (`IQ4_NL` / any quant)
//!   backed by a small bounded row cache (never allocating the full 10+ GiB PLE table in RAM)
//! - `ple_key` / `ple_value` projections, grouped per-branch RMSNorm, signed-sqrt sigmoid gate
//! - Dilated causal `conv1d` (`dilation = ngram_size = 3`, `kernel = 4`) + `silu`, added to `res_hc`.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use crate::bundle::ModelBundle;
use crate::bundle_weights::{read_f32_tensor_from_bundle, BundleWeight, OutOfCoreError};
use crate::kernels::{dequantize_row_to_f32, ActivationScratch};
use crate::ops::{grouped_rmsnorm_into, sigmoid_f32, silu_f32};
use crate::pool::ClusterPool;
use crate::quant::QuantType;
use crate::tensor_store::LayerStagingArena;

/// Default maximum dequantized PLE rows retained in RAM (~8,192 rows * 512 B ≈ 4 MiB).
pub const DEFAULT_PLE_ROW_CACHE_CAPACITY: usize = 8192;

#[derive(Debug, Clone)]
pub struct EngramConfig {
    pub layers: Vec<usize>,
    pub embed_dim: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub conv_kernel: usize,
    pub eos_token_id: u64,
    pub image_token_id: u64,
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
    pub hc: usize,
    pub n_embd: usize,
    pub rms_norm_eps: f32,
}

impl EngramConfig {
    pub fn n_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    pub fn ple_in_dim(&self) -> usize {
        self.n_heads() * self.embed_dim
    }
}

pub struct EngramLayerWeights {
    pub layer_idx: usize,
    pub ple_key: BundleWeight,
    pub ple_value: BundleWeight,
    pub ple_norm_key: Vec<f32>,
    pub ple_norm_query: Vec<f32>,
    pub ple_norm_conv: Vec<f32>,
    /// Row-major `[hc * n_embd, conv_kernel]` decoded to FP32.
    pub ple_conv1d: Vec<f32>,
}

/// Out-of-core shared `per_layer_token_embd` table + bounded hot row cache.
pub struct PleEmbeddingTable {
    bundle: Arc<ModelBundle>,
    tensor_name: String,
    rows: usize,
    head_dim: usize,
    quant: QuantType,
    row_bytes: usize,
    scale: f32,
}

impl PleEmbeddingTable {
    pub fn open(bundle: &Arc<ModelBundle>, head_dim: usize) -> Result<Self, OutOfCoreError> {
        let name = "per_layer_token_embd.weight";
        let loc = bundle
            .tensor(name)
            .ok_or_else(|| OutOfCoreError::MissingTensor(name.to_string()))?;
        let cols = loc.dims.first().copied().unwrap_or(0) as usize;
        let rows = loc.dims.get(1).copied().unwrap_or(1) as usize;
        if cols != head_dim {
            return Err(OutOfCoreError::InvalidShape(format!(
                "per_layer_token_embd cols={cols}, expected {head_dim}"
            )));
        }
        let row_bytes = loc.quant_type.tensor_nbytes(cols as u64).ok_or(
            crate::kernels::KernelError::UnsupportedQuant(loc.quant_type),
        )? as usize;
        let scale = if bundle.tensor("per_layer_token_embd.scale").is_some() {
            read_f32_tensor_from_bundle(bundle, "per_layer_token_embd.scale", 1)?[0]
        } else {
            1.0f32
        };
        Ok(Self {
            bundle: Arc::clone(bundle),
            tensor_name: name.to_string(),
            rows,
            head_dim: cols,
            quant: loc.quant_type,
            row_bytes,
            scale,
        })
    }

    pub fn lookup_row_cached(
        &self,
        row_idx: usize,
        cache: &mut PleRowCache,
        raw_scratch: &mut Vec<u8>,
        out: &mut [f32],
    ) -> Result<(), OutOfCoreError> {
        if row_idx >= self.rows || out.len() < self.head_dim {
            return Err(OutOfCoreError::InvalidShape(format!(
                "PLE row {row_idx}/{} out of bounds",
                self.rows
            )));
        }
        if let Some(cached) = cache.get(row_idx) {
            out[..self.head_dim].copy_from_slice(cached);
            return Ok(());
        }
        if raw_scratch.len() < self.row_bytes {
            raw_scratch.resize(self.row_bytes, 0);
        }
        let rel_off = (row_idx as u64) * (self.row_bytes as u64);
        self.bundle.read_tensor_slice(
            &self.tensor_name,
            rel_off,
            &mut raw_scratch[..self.row_bytes],
        )?;
        dequantize_row_to_f32(
            self.quant,
            &raw_scratch[..self.row_bytes],
            self.head_dim,
            &mut out[..self.head_dim],
        )?;
        if (self.scale - 1.0).abs() > 1e-7 {
            for v in out[..self.head_dim].iter_mut() {
                *v *= self.scale;
            }
        }
        cache.insert(row_idx, &out[..self.head_dim]);
        Ok(())
    }
}

/// Small bounded FIFO/LRU cache of recently decoded PLE rows avoiding repeated `pread`s on hot N-grams.
pub struct PleRowCache {
    capacity: usize,
    map: HashMap<usize, Vec<f32>>,
    order: VecDeque<usize>,
}

impl PleRowCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(64),
            map: HashMap::with_capacity(capacity.min(4096)),
            order: VecDeque::with_capacity(capacity.min(4096)),
        }
    }

    pub fn get(&self, row: usize) -> Option<&[f32]> {
        self.map.get(&row).map(Vec::as_slice)
    }

    pub fn insert(&mut self, row: usize, vals: &[f32]) {
        if self.map.contains_key(&row) {
            return;
        }
        if self.map.len() >= self.capacity {
            if let Some(evict) = self.order.pop_front() {
                self.map.remove(&evict);
            }
        }
        self.map.insert(row, vals.to_vec());
        self.order.push_back(row);
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
    }

    pub fn shrink_to(&mut self, max_entries: usize) -> usize {
        let mut evicted = 0usize;
        while self.map.len() > max_entries {
            if let Some(old_row) = self.order.pop_front() {
                if self.map.remove(&old_row).is_some() {
                    evicted += 1;
                }
            } else {
                break;
            }
        }
        evicted
    }
}

/// Dilated causal conv1d ring state for a single PLE layer plus bounded row cache.
pub struct EngramState {
    pub conv_kernel: usize,
    pub ngram_size: usize,
    pub hc_dim: usize,
    /// `(conv_kernel - 1) * ngram_size` slots of length `hc_dim`, chronological oldest -> newest.
    pub conv_hist: Vec<f32>,
    pub row_cache: PleRowCache,
}

impl EngramState {
    pub fn new(cfg: &EngramConfig) -> Self {
        let hist_slots = cfg.conv_kernel.saturating_sub(1) * cfg.ngram_size;
        let hc_dim = cfg.hc * cfg.n_embd;
        Self {
            conv_kernel: cfg.conv_kernel,
            ngram_size: cfg.ngram_size,
            hc_dim,
            conv_hist: vec![0.0f32; hist_slots * hc_dim],
            row_cache: PleRowCache::new(DEFAULT_PLE_ROW_CACHE_CAPACITY),
        }
    }

    pub fn reset(&mut self) {
        self.conv_hist.fill(0.0);
    }

    pub fn clone_conv_hist(&self) -> Vec<f32> {
        self.conv_hist.clone()
    }

    pub fn restore_conv_hist(&mut self, saved: &[f32]) {
        let n = self.conv_hist.len().min(saved.len());
        self.conv_hist[..n].copy_from_slice(&saved[..n]);
    }
}

impl EngramLayerWeights {
    pub fn load(
        bundle: &Arc<ModelBundle>,
        layer_idx: usize,
        cfg: &EngramConfig,
        resident: bool,
    ) -> Result<Self, OutOfCoreError> {
        let hc_dim = cfg.hc * cfg.n_embd;
        let in_dim = cfg.ple_in_dim();
        let ple_key = BundleWeight::load(
            bundle,
            &format!("blk.{layer_idx}.ple_key.weight"),
            hc_dim,
            in_dim,
            resident,
        )?;
        let ple_value = BundleWeight::load(
            bundle,
            &format!("blk.{layer_idx}.ple_value.weight"),
            cfg.n_embd,
            in_dim,
            resident,
        )?;
        let ple_norm_key = read_f32_tensor_from_bundle(
            bundle,
            &format!("blk.{layer_idx}.ple_norm_key.weight"),
            hc_dim,
        )?;
        let ple_norm_query = read_f32_tensor_from_bundle(
            bundle,
            &format!("blk.{layer_idx}.ple_norm_query.weight"),
            hc_dim,
        )?;
        let ple_norm_conv = read_f32_tensor_from_bundle(
            bundle,
            &format!("blk.{layer_idx}.ple_norm_conv.weight"),
            hc_dim,
        )?;
        let ple_conv1d = read_f32_tensor_from_bundle(
            bundle,
            &format!("blk.{layer_idx}.ple_conv1d.weight"),
            hc_dim * cfg.conv_kernel,
        )?;
        Ok(Self {
            layer_idx,
            ple_key,
            ple_value,
            ple_norm_key,
            ple_norm_query,
            ple_norm_conv,
            ple_conv1d,
        })
    }

    pub fn resident_bytes(&self) -> usize {
        self.ple_key.resident_bytes()
            + self.ple_value.resident_bytes()
            + (self.ple_norm_key.len()
                + self.ple_norm_query.len()
                + self.ple_norm_conv.len()
                + self.ple_conv1d.len())
                * 4
    }
}

/// Compute `n_heads` row indices in `per_layer_token_embd` for token at index `tok_pos`
/// within the full sequence `full_history` (`None` stands in for image/embedding tokens or BOS boundaries).
pub fn compute_ple_row_indices(
    cfg: &EngramConfig,
    full_history: &[Option<u64>],
    tok_pos: usize,
) -> Result<Vec<usize>, OutOfCoreError> {
    let n_gram = cfg.ngram_size;
    let n_heads = cfg.n_heads();
    if cfg.layer_multipliers.len() < n_gram
        || cfg.head_offsets.len() < n_heads
        || cfg.head_vocab_sizes.len() < n_heads
    {
        return Err(OutOfCoreError::InvalidShape(
            "PLE multiplier/head offset metadata shorter than ngram_size/n_heads".into(),
        ));
    }
    let img_tok = if cfg.image_token_id != 0 {
        cfg.image_token_id
    } else {
        cfg.eos_token_id
    };
    let tok_val = |idx: usize| -> u64 { full_history[idx].unwrap_or(img_tok) };

    let mut ctx = vec![0u64; n_gram];
    ctx[0] = tok_val(tok_pos);
    let mut cut = false;
    for s in 1..n_gram {
        if cut || tok_pos < s {
            cut = true;
            ctx[s] = cfg.eos_token_id;
        } else {
            let prev = full_history[tok_pos - s].unwrap_or(img_tok);
            if prev == cfg.eos_token_id {
                cut = true;
                ctx[s] = cfg.eos_token_id;
            } else {
                ctx[s] = prev;
            }
        }
    }

    let mut indices = vec![0usize; n_heads];
    for n in 2..=n_gram {
        let mut mixed = ctx[0].wrapping_mul(cfg.layer_multipliers[0]);
        for j in 1..n {
            mixed ^= ctx[j].wrapping_mul(cfg.layer_multipliers[j]);
        }
        let base = (n - 2) * cfg.heads_per_ngram;
        for g in 0..cfg.heads_per_ngram {
            let h_i = base + g;
            let row = (mixed % cfg.head_vocab_sizes[h_i].max(1)) + cfg.head_offsets[h_i];
            indices[h_i] = row as usize;
        }
    }
    Ok(indices)
}

/// Execute PLE/Engram at `weights.layer_idx`, reading out-of-core embedding rows for tokens at
/// `history_start_pos .. history_start_pos + m_rows` and updating `res_hc` in place.
#[allow(clippy::too_many_arguments)]
pub fn forward_engram_batch(
    cfg: &EngramConfig,
    table: &PleEmbeddingTable,
    weights: &EngramLayerWeights,
    state: &mut EngramState,
    full_history: &[Option<u64>],
    history_start_pos: usize,
    m_rows: usize,
    res_hc: &mut [f32],
    arena: Option<&LayerStagingArena>,
    act_scratch: &mut ActivationScratch,
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
) -> Result<(), OutOfCoreError> {
    if m_rows == 0 {
        return Ok(());
    }
    let hc = cfg.hc;
    let d = cfg.n_embd;
    let hc_dim = hc * d;
    let in_dim = cfg.ple_in_dim();
    let n_heads = cfg.n_heads();
    let kern = cfg.conv_kernel;
    let dil = cfg.ngram_size;
    let hist_slots = kern.saturating_sub(1) * dil;

    let mut emb_m = vec![0.0f32; m_rows * in_dim];
    let mut raw_scratch = Vec::new();
    for t in 0..m_rows {
        let rows = compute_ple_row_indices(cfg, full_history, history_start_pos + t)?;
        for (h_i, &row_idx) in rows.iter().enumerate() {
            let off = t * in_dim + h_i * cfg.embed_dim;
            table.lookup_row_cached(
                row_idx,
                &mut state.row_cache,
                &mut raw_scratch,
                &mut emb_m[off..off + cfg.embed_dim],
            )?;
        }
    }

    let mut key_m = vec![0.0f32; m_rows * hc_dim];
    let mut val_m = vec![0.0f32; m_rows * d];
    weights.ple_key.forward_batch(
        &emb_m,
        m_rows,
        &mut key_m,
        arena,
        act_scratch,
        pool,
        core_weights,
    )?;
    weights.ple_value.forward_batch(
        &emb_m,
        m_rows,
        &mut val_m,
        arena,
        act_scratch,
        pool,
        core_weights,
    )?;

    let scale_inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
    let mut key_norm = vec![0.0f32; hc_dim];
    let mut qry_norm = vec![0.0f32; hc_dim];
    let mut gated = vec![0.0f32; hc_dim];
    let mut norm_conv = vec![0.0f32; hc_dim];
    let mut conv_out = vec![0.0f32; hc_dim];

    for t in 0..m_rows {
        let rh = &mut res_hc[t * hc_dim..(t + 1) * hc_dim];
        let kt = &key_m[t * hc_dim..(t + 1) * hc_dim];
        let vt = &val_m[t * d..(t + 1) * d];

        grouped_rmsnorm_into(
            kt,
            &weights.ple_norm_key,
            d,
            hc,
            cfg.rms_norm_eps,
            &mut key_norm,
        )?;
        grouped_rmsnorm_into(
            rh,
            &weights.ple_norm_query,
            d,
            hc,
            cfg.rms_norm_eps,
            &mut qry_norm,
        )?;

        for c in 0..hc {
            let kc = &key_norm[c * d..(c + 1) * d];
            let qc = &qry_norm[c * d..(c + 1) * d];
            let mut s = crate::bench::f32_dot_row(kc, qc) * scale_inv_sqrt_d;
            let mag = s.abs().max(1e-6f32).sqrt();
            let sgn = if s > 0.0 {
                1.0
            } else if s < 0.0 {
                -1.0
            } else {
                0.0
            };
            s = sigmoid_f32(sgn * mag);
            let gc = &mut gated[c * d..(c + 1) * d];
            for i in 0..d {
                gc[i] = vt[i] * s;
            }
        }

        grouped_rmsnorm_into(
            &gated,
            &weights.ple_norm_conv,
            d,
            hc,
            cfg.rms_norm_eps,
            &mut norm_conv,
        )?;

        // Dilated causal conv1d over ring history `conv_hist` + current `norm_conv`.
        // `tap k` reads `(kern - 1 - k) * dil` steps back from current position `hist_slots`.
        for ch in 0..hc_dim {
            let w_ch = &weights.ple_conv1d[ch * kern..(ch + 1) * kern];
            let mut acc = 0.0f32;
            for (k, &wk) in w_ch.iter().enumerate() {
                let back = (kern - 1 - k) * dil;
                let x_tap = if back == 0 {
                    norm_conv[ch]
                } else {
                    let slot = hist_slots - back;
                    state.conv_hist[slot * hc_dim + ch]
                };
                acc += wk * x_tap;
            }
            conv_out[ch] = silu_f32(acc);
        }

        if hist_slots > 0 {
            if hist_slots > 1 {
                state.conv_hist.copy_within(hc_dim..hist_slots * hc_dim, 0);
            }
            state.conv_hist[(hist_slots - 1) * hc_dim..hist_slots * hc_dim]
                .copy_from_slice(&norm_conv);
        }

        for i in 0..hc_dim {
            rh[i] += gated[i] + conv_out[i];
        }
    }
    let _ = n_heads;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::{BundleInputSpec, ModelBundle};
    use crate::gguf::GGUF_MAGIC;
    use crate::hyper_conn::f32_bytes_mat;
    use crate::kernels::compute_parity_stats;
    use crate::kernels_iq::quantize_row_iq4_nl;
    use std::path::PathBuf;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_ple_test_bundle(dir: &std::path::Path) -> (EngramConfig, Vec<PathBuf>) {
        let cfg = EngramConfig {
            layers: vec![1],
            embed_dim: 32,
            ngram_size: 3,
            heads_per_ngram: 2,
            conv_kernel: 4,
            eos_token_id: 99,
            image_token_id: 98,
            layer_multipliers: vec![131, 257, 509],
            head_offsets: vec![0, 16, 32, 48],
            head_vocab_sizes: vec![16, 16, 16, 16],
            hc: 4,
            n_embd: 16,
            rms_norm_eps: 1e-6,
        };
        let hc_dim = cfg.hc * cfg.n_embd; // 64
        let in_dim = cfg.ple_in_dim(); // 4 * 32 = 128
        let ple_rows = 64usize;

        let mk_vals = |n: usize, s: f32, off: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((((i + off) * 19 % 31) as f32) - 15.0) * s)
                .collect()
        };

        let key_f = mk_vals(hc_dim * in_dim, 0.02, 1);
        let val_f = mk_vals(cfg.n_embd * in_dim, 0.03, 3);
        let nk_f = vec![1.0f32; hc_dim];
        let nq_f = vec![1.0f32; hc_dim];
        let nc_f = vec![1.0f32; hc_dim];
        let conv_f = mk_vals(hc_dim * cfg.conv_kernel, 0.05, 9);

        let write_gguf = |path: &std::path::Path,
                          kvs: &[(&str, u32, Vec<u8>)],
                          tensors: &[(&str, Vec<u64>, u32, Vec<u8>)]| {
            let mut hdr = Vec::new();
            hdr.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
            hdr.extend_from_slice(&3u32.to_le_bytes());
            hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
            for (k, vt, bytes) in kvs {
                push_str(&mut hdr, k);
                hdr.extend_from_slice(&vt.to_le_bytes());
                hdr.extend_from_slice(bytes);
            }
            let mut off = 0u64;
            for (name, dims, gtype, data) in tensors {
                push_str(&mut hdr, name);
                hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for d in dims {
                    hdr.extend_from_slice(&d.to_le_bytes());
                }
                hdr.extend_from_slice(&gtype.to_le_bytes());
                hdr.extend_from_slice(&off.to_le_bytes());
                off += data.len() as u64;
            }
            while hdr.len() % 32 != 0 {
                hdr.push(0);
            }
            for (_, _, _, data) in tensors {
                hdr.extend_from_slice(data);
            }
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(path, hdr).unwrap();
        };

        let mut str_arch = Vec::new();
        push_str(&mut str_arch, "qwen4exp");
        let kv_meta = vec![
            ("general.architecture", 8u32, str_arch),
            ("qwen4exp.block_count", 4u32, 2u32.to_le_bytes().to_vec()),
            (
                "qwen4exp.embedding_length",
                4u32,
                (cfg.n_embd as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.head_count",
                4u32,
                2u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.head_count_kv",
                4u32,
                2u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.key_length",
                4u32,
                8u32.to_le_bytes().to_vec(),
            ),
            ("split.no", 4u32, 0u32.to_le_bytes().to_vec()),
            ("split.count", 4u32, 2u32.to_le_bytes().to_vec()),
        ];

        let mut str_arch2 = Vec::new();
        push_str(&mut str_arch2, "qwen4exp");
        let kv_ple = vec![
            ("general.architecture", 8u32, str_arch2),
            ("split.no", 4u32, 1u32.to_le_bytes().to_vec()),
            ("split.count", 4u32, 2u32.to_le_bytes().to_vec()),
        ];

        let mut ple_iq = Vec::new();
        for r in 0..ple_rows {
            let row = mk_vals(cfg.embed_dim, 0.04, r * 3);
            ple_iq.extend_from_slice(&quantize_row_iq4_nl(&row));
        }

        let p1 = dir.join("m-00001-of-00002.gguf");
        let p2 = dir.join("m-00002-of-00002.gguf");
        write_gguf(
            &p1,
            &kv_meta,
            &[
                (
                    "token_embd.weight",
                    vec![cfg.n_embd as u64, 128],
                    0,
                    vec![0; cfg.n_embd * 128 * 4],
                ),
                (
                    "blk.1.ple_key.weight",
                    vec![in_dim as u64, hc_dim as u64],
                    0,
                    f32_bytes_mat(&key_f),
                ),
                (
                    "blk.1.ple_value.weight",
                    vec![in_dim as u64, cfg.n_embd as u64],
                    0,
                    f32_bytes_mat(&val_f),
                ),
                (
                    "blk.1.ple_norm_key.weight",
                    vec![hc_dim as u64],
                    0,
                    f32_bytes_mat(&nk_f),
                ),
                (
                    "blk.1.ple_norm_query.weight",
                    vec![hc_dim as u64],
                    0,
                    f32_bytes_mat(&nq_f),
                ),
                (
                    "blk.1.ple_norm_conv.weight",
                    vec![hc_dim as u64],
                    0,
                    f32_bytes_mat(&nc_f),
                ),
                (
                    "blk.1.ple_conv1d.weight",
                    vec![cfg.conv_kernel as u64, hc_dim as u64],
                    0,
                    f32_bytes_mat(&conv_f),
                ),
            ],
        );
        // GGML_TYPE_IQ4_NL = 20
        write_gguf(
            &p2,
            &kv_ple,
            &[(
                "per_layer_token_embd.weight",
                vec![cfg.embed_dim as u64, ple_rows as u64],
                20,
                ple_iq,
            )],
        );

        (cfg, vec![p1, p2])
    }

    #[test]
    fn engram_eos_cut_and_chunked_vs_sequential_conv_match() {
        let dir = std::env::temp_dir().join(format!("pnpu_engram_eos_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (cfg, paths) = build_ple_test_bundle(&dir);

        // Verify EOS cut semantics directly.
        let h_eos_mid = vec![Some(5), Some(99), Some(7), Some(8)];
        let h_fresh = vec![Some(99), Some(7), Some(8)];
        let i1 = compute_ple_row_indices(&cfg, &h_eos_mid, 3).unwrap();
        let i2 = compute_ple_row_indices(&cfg, &h_fresh, 2).unwrap();
        assert_eq!(
            i1, i2,
            "EOS in predecessor window must reset n-gram context"
        );

        let spec = BundleInputSpec {
            model_inputs: paths
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect(),
            discover_siblings: false,
            ..BundleInputSpec::default()
        };
        let bundle = Arc::new(ModelBundle::discover_and_validate(&spec).unwrap());
        let table = PleEmbeddingTable::open(&bundle, cfg.embed_dim).unwrap();
        let weights = EngramLayerWeights::load(&bundle, 1, &cfg, false).unwrap();
        let arena = LayerStagingArena::new(64 * 1024);

        let tokens = [
            Some(5),
            Some(11),
            Some(99),
            Some(4),
            Some(17),
            Some(21),
            Some(33),
        ];
        let hc_dim = cfg.hc * cfg.n_embd;
        let init_rh: Vec<f32> = (0..tokens.len() * hc_dim)
            .map(|i| (((i * 7 % 17) as f32) - 8.0) * 0.05)
            .collect();

        let mut rh_full = init_rh.clone();
        let mut st_full = EngramState::new(&cfg);
        let mut scratch = ActivationScratch::default();
        forward_engram_batch(
            &cfg,
            &table,
            &weights,
            &mut st_full,
            &tokens,
            0,
            tokens.len(),
            &mut rh_full,
            Some(&arena),
            &mut scratch,
            None,
            None,
        )
        .unwrap();

        let mut rh_seq = init_rh;
        let mut st_seq = EngramState::new(&cfg);
        for t in 0..tokens.len() {
            forward_engram_batch(
                &cfg,
                &table,
                &weights,
                &mut st_seq,
                &tokens,
                t,
                1,
                &mut rh_seq[t * hc_dim..(t + 1) * hc_dim],
                Some(&arena),
                &mut scratch,
                None,
                None,
            )
            .unwrap();
        }
        let stats = compute_parity_stats(&rh_full, &rh_seq);
        assert!(
            stats.max_abs_err < 1e-5,
            "Engram batch vs sequential mismatch max_err={}",
            stats.max_abs_err
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
