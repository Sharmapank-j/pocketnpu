//! Phased multimodal vision encoder (`mmproj`, e.g. `qwen3vl_merger`) with layer-wise GGUF streaming.
//!
//! Designed for memory-constrained Android targets (such as SM6375 6 GiB devices): the encoder
//! binds only to `mmproj`'s component view, streams transformer layers through a bounded
//! [`LayerStagingArena`], emits continuous 4D M-RoPE coordinates + visual embeddings ready for
//! `HybridMoeModel::forward_tokens_with_hc_tail`, and drops all vision storage before LLM decoding.

use std::sync::Arc;

use crate::bundle::{BundleError, ModelBundle};
use crate::bundle_weights::{read_f32_tensor_from_bundle, BundleWeight, OutOfCoreError};
use crate::kernels::{
    quantized_gemm_batch_shared, ActivationScratch, FusedProjection, KernelError,
};
use crate::ops::{
    gelu_inplace, layernorm_into, rmsnorm_into, rope_pixtral_2d_apply_batch,
    rope_vision_2d_apply_batch, silu_mul_inplace, softmax_inplace,
};
use crate::pool::ClusterPool;
use crate::quant::QuantType;
use crate::tensor_store::LayerStagingArena;

const DEFAULT_VISION_ROPE_FREQ_BASE: f32 = 10_000.0;
const DEFAULT_VISION_STAGING_ARENA_BYTES: usize = 32 * 1024 * 1024;
const DEFAULT_MOBILE_MIN_PIXELS: usize = 112 * 112;
const DEFAULT_MOBILE_MAX_PIXELS: usize = 336 * 336;

/// Interleaved 8-bit sRGB image passed into the phased vision encoder.
#[derive(Debug, Clone)]
pub struct RgbImageInput {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

impl RgbImageInput {
    pub fn new(width: usize, height: usize, pixels: Vec<u8>) -> Result<Self, OutOfCoreError> {
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| OutOfCoreError::InvalidShape("image dimensions overflow".into()))?;
        if width == 0 || height == 0 || pixels.len() != expected {
            return Err(OutOfCoreError::InvalidShape(format!(
                "invalid RGB buffer: {}x{}, got {} bytes (expected {})",
                width,
                height,
                pixels.len(),
                expected
            )));
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }
}

/// Configuration controlling resolution bounds and bounded streaming staging during ViT encode.
#[derive(Debug, Clone, Copy)]
pub struct VisionEncodeOptions {
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub staging_arena_bytes: usize,
    pub resident_weights: bool,
}

impl Default for VisionEncodeOptions {
    fn default() -> Self {
        Self {
            min_pixels: DEFAULT_MOBILE_MIN_PIXELS,
            max_pixels: DEFAULT_MOBILE_MAX_PIXELS,
            staging_arena_bytes: DEFAULT_VISION_STAGING_ARENA_BYTES,
            resident_weights: false,
        }
    }
}

/// Validated ViT + merger hyperparameters parsed from the bundle's `mmproj` component.
#[derive(Debug, Clone)]
pub struct MmprojConfig {
    pub projector_type: String,
    pub projection_dim: usize,
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub patch_size: usize,
    pub spatial_merge: usize,
    pub image_size: usize,
    pub preproc_image_size: usize,
    pub image_min_pixels: usize,
    pub image_max_pixels: usize,
    pub eps: f32,
    pub use_gelu: bool,
    pub use_silu: bool,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl MmprojConfig {
    pub fn from_bundle(
        mmproj_bundle: &ModelBundle,
        llm_embed_dim: usize,
    ) -> Result<Self, OutOfCoreError> {
        let meta = &mmproj_bundle.primary().meta;
        if !meta.has_vision_encoder {
            return Err(OutOfCoreError::Bundle(BundleError::IncompatibleComponent {
                component: mmproj_bundle.primary().source_id.clone(),
                reason: "mmproj component does not advertise clip.has_vision_encoder".into(),
            }));
        }
        let projector_type = meta
            .clip_projector_type
            .as_deref()
            .unwrap_or("unknown")
            .to_string();
        let proj_lc = projector_type.trim().to_ascii_lowercase();
        let is_pixtral = matches!(proj_lc.as_str(), "pixtral" | "lightonocr");
        let is_qwen3vl = proj_lc == "qwen3vl_merger";
        if !is_qwen3vl && !is_pixtral {
            return Err(OutOfCoreError::Bundle(BundleError::IncompatibleComponent {
                component: mmproj_bundle.primary().source_id.clone(),
                reason: format!(
                    "mmproj projector_type '{projector_type}' is unsupported (supported: qwen3vl_merger, pixtral, lightonocr)"
                ),
            }));
        }
        let projection_dim = meta.clip_projection_dim.ok_or_else(|| {
            OutOfCoreError::InvalidShape("missing clip.vision.projection_dim".into())
        })?;
        if projection_dim != llm_embed_dim {
            return Err(OutOfCoreError::InvalidShape(format!(
                "mmproj projection_dim ({projection_dim}) != LLM embed_dim ({llm_embed_dim})"
            )));
        }
        if meta.clip_is_deepstack_layers.iter().any(|&v| v) {
            return Err(OutOfCoreError::Bundle(BundleError::IncompatibleComponent {
                component: mmproj_bundle.primary().source_id.clone(),
                reason: "mmproj deepstack visual layers are enabled but unsupported by single-stream HybridMoe trunk".into(),
            }));
        }

        let n_embd = meta.embed_dim.ok_or_else(|| {
            OutOfCoreError::InvalidShape("missing clip.vision.embedding_length".into())
        })?;
        let n_heads = meta.n_heads.ok_or_else(|| {
            OutOfCoreError::InvalidShape("missing clip.vision.attention.head_count".into())
        })?;
        if n_heads == 0 || !n_embd.is_multiple_of(n_heads) {
            return Err(OutOfCoreError::InvalidShape(format!(
                "invalid vision head geometry: embd={n_embd}, heads={n_heads}"
            )));
        }
        let head_dim = n_embd / n_heads;
        if head_dim < 4 || !head_dim.is_multiple_of(4) {
            return Err(OutOfCoreError::InvalidShape(format!(
                "vision head_dim ({head_dim}) must be a non-zero multiple of 4 for 2D M-RoPE"
            )));
        }
        let ffn_dim = meta.clip_vision_ffn_dim.or(meta.ffn_dim).ok_or_else(|| {
            OutOfCoreError::InvalidShape("missing clip.vision.feed_forward_length".into())
        })?;
        if meta.n_layers == 0 {
            return Err(OutOfCoreError::InvalidShape(
                "missing or zero clip.vision.block_count".into(),
            ));
        }
        let default_patch = if is_pixtral { 14 } else { 16 };
        let default_merge = if is_pixtral { 1 } else { 2 };
        let patch_size = meta.clip_patch_size.unwrap_or(default_patch).max(1);
        let spatial_merge = meta.clip_spatial_merge_size.unwrap_or(default_merge).max(1);
        let image_size = meta
            .clip_image_size
            .unwrap_or(patch_size * spatial_merge * 16);

        let mean = if meta.clip_image_mean.len() >= 3 {
            [
                meta.clip_image_mean[0],
                meta.clip_image_mean[1],
                meta.clip_image_mean[2],
            ]
        } else {
            [0.5, 0.5, 0.5]
        };
        let std = if meta.clip_image_std.len() >= 3 {
            [
                meta.clip_image_std[0].max(1e-6),
                meta.clip_image_std[1].max(1e-6),
                meta.clip_image_std[2].max(1e-6),
            ]
        } else {
            [0.5, 0.5, 0.5]
        };

        Ok(Self {
            projector_type,
            projection_dim,
            n_layers: meta.n_layers,
            n_embd,
            n_heads,
            head_dim,
            ffn_dim,
            patch_size,
            spatial_merge,
            image_size,
            preproc_image_size: meta.clip_preproc_image_size.unwrap_or(0),
            image_min_pixels: meta.clip_image_min_pixels.unwrap_or(0),
            image_max_pixels: meta.clip_image_max_pixels.unwrap_or(0),
            eps: meta.rms_norm_eps.unwrap_or(1e-6),
            use_gelu: meta.clip_use_gelu,
            use_silu: meta.clip_use_silu,
            mean,
            std,
        })
    }

    pub fn is_pixtral(&self) -> bool {
        let lc = self.projector_type.trim().to_ascii_lowercase();
        matches!(lc.as_str(), "pixtral" | "lightonocr")
    }
}

/// Result of encoding one image into continuous LLM input-space vectors `[grid_h * grid_w, llm_embd]`.
#[derive(Debug, Clone)]
pub struct EncodedImageTokens {
    pub grid_w: usize,
    pub grid_h: usize,
    pub n_tokens: usize,
    pub embed_dim: usize,
    pub embeddings: Vec<f32>,
}

/// Prompt segment used to compose continuous multimodal token IDs, embeddings, and 4D M-RoPE positions.
pub enum MultimodalPromptSegment<'a> {
    Text(&'a [usize]),
    Image {
        image_token_id: usize,
        encoded: &'a EncodedImageTokens,
    },
}

/// Prepared prompt inputs ready for `HybridMoeModel::forward_tokens_with_hc_tail`.
#[derive(Debug, Clone)]
pub struct PreparedMultimodalPrompt {
    pub token_ids: Vec<usize>,
    pub input_embeddings: Vec<f32>,
    pub pos_ids_4d: Vec<[usize; 4]>,
    pub next_pos_cursor: usize,
}

/// Out-of-core streaming `qwen3vl_merger` ViT encoder bound exclusively to `mmproj`'s component.
pub struct Qwen3VlVisionEncoder {
    pub config: MmprojConfig,
    mmproj_bundle: Arc<ModelBundle>,
    staging_arena: LayerStagingArena,
}

impl Qwen3VlVisionEncoder {
    /// Open a streaming vision encoder for `bundle`'s `mmproj` component without keeping it attached
    /// to the main LLM trunk bundle.
    pub fn open_from_bundle(
        bundle: &ModelBundle,
        llm_embed_dim: usize,
        staging_arena_bytes: usize,
    ) -> Result<Self, OutOfCoreError> {
        let mmproj_idx = bundle.mmproj_idx.ok_or_else(|| {
            OutOfCoreError::Bundle(BundleError::IncompatibleComponent {
                component: bundle.primary().source_id.clone(),
                reason: "bundle has no mmproj component".into(),
            })
        })?;
        let mmproj_bundle = bundle
            .component_bundle_view(mmproj_idx)
            .map_err(OutOfCoreError::from)?;
        Self::open_component_bundle(mmproj_bundle, llm_embed_dim, staging_arena_bytes)
    }

    pub fn open_component_bundle(
        mmproj_bundle: Arc<ModelBundle>,
        llm_embed_dim: usize,
        staging_arena_bytes: usize,
    ) -> Result<Self, OutOfCoreError> {
        let config = MmprojConfig::from_bundle(&mmproj_bundle, llm_embed_dim)?;
        let staging_arena = LayerStagingArena::new(staging_arena_bytes.max(1024 * 1024));
        Ok(Self {
            config,
            mmproj_bundle,
            staging_arena,
        })
    }

    /// Encode a single RGB image, streaming one `v.blk.{il}` layer at a time.
    pub fn encode_image(
        &self,
        img: &RgbImageInput,
        opts: VisionEncodeOptions,
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
    ) -> Result<EncodedImageTokens, OutOfCoreError> {
        let cfg = &self.config;
        let is_pixtral = cfg.is_pixtral();
        let factor = cfg.patch_size * cfg.spatial_merge;
        let cap_max = if cfg.image_max_pixels > 0 {
            opts.max_pixels.min(cfg.image_max_pixels)
        } else {
            opts.max_pixels
        };
        let (target_w, target_h) = smart_resize_dims(
            img.width,
            img.height,
            factor,
            if cfg.image_size > 0 {
                opts.min_pixels
                    .min(cfg.image_size.saturating_mul(cfg.image_size))
                    .max(factor * factor)
            } else {
                opts.min_pixels.max(factor * factor)
            },
            cap_max.max(factor * factor),
        )?;
        let planar = resize_and_normalize_rgb(img, target_w, target_h, cfg.mean, cfg.std);

        let nx = target_w / cfg.patch_size;
        let ny = target_h / cfg.patch_size;
        let grid_w = nx / cfg.spatial_merge;
        let grid_h = ny / cfg.spatial_merge;
        let n_pos = nx * ny;
        let n_merged = grid_w * grid_h;

        // 1. Patch convolution (+ optional temporal `.1` / pos embd / v.pre_ln).
        let mut hidden = self.compute_patch_and_position_embeddings(
            &planar,
            target_w,
            nx,
            ny,
            pool,
            core_weights,
        )?;

        let mut positions_4d = Vec::with_capacity(if is_pixtral { 0 } else { n_pos });
        let mut pos_h = Vec::with_capacity(if is_pixtral { n_pos } else { 0 });
        let mut pos_w = Vec::with_capacity(if is_pixtral { n_pos } else { 0 });
        if is_pixtral {
            for py in 0..ny {
                for px in 0..nx {
                    pos_h.push(py);
                    pos_w.push(px);
                }
            }
        } else {
            for ty in 0..grid_h {
                for tx in 0..grid_w {
                    for dy in 0..cfg.spatial_merge {
                        for dx in 0..cfg.spatial_merge {
                            let py = ty * cfg.spatial_merge + dy;
                            let px = tx * cfg.spatial_merge + dx;
                            positions_4d.push([py, px, py, px]);
                        }
                    }
                }
            }
        }

        // Reusable per-layer activation buffers (tiny compared to 1.7 GiB weights).
        let mut ln_buf = vec![0.0f32; n_pos * cfg.n_embd];
        let mut qkv_buf = vec![0.0f32; n_pos * 3 * cfg.n_embd];
        let mut q_buf = vec![0.0f32; n_pos * cfg.n_embd];
        let mut k_buf = vec![0.0f32; n_pos * cfg.n_embd];
        let mut v_buf = vec![0.0f32; n_pos * cfg.n_embd];
        let mut attn_acc = vec![0.0f32; n_pos * cfg.n_embd];
        let mut proj_buf = vec![0.0f32; n_pos * cfg.n_embd];
        let mut ffn_h = vec![0.0f32; n_pos * cfg.ffn_dim];
        let mut ffn_gate_buf = Vec::new();
        let mut scratch = ActivationScratch::default();
        let arena_opt = Some(&self.staging_arena);

        // 2. Stream ViT blocks `0..n_layers` sequentially so only one block's matrices touch RAM.
        for il in 0..cfg.n_layers {
            self.forward_vit_layer(
                il,
                n_pos,
                opts.resident_weights,
                is_pixtral,
                &positions_4d,
                &pos_h,
                &pos_w,
                &mut hidden,
                &mut ln_buf,
                &mut qkv_buf,
                &mut q_buf,
                &mut k_buf,
                &mut v_buf,
                &mut attn_acc,
                &mut proj_buf,
                &mut ffn_h,
                &mut ffn_gate_buf,
                arena_opt,
                &mut scratch,
                pool,
                core_weights,
            )?;
        }

        if is_pixtral {
            // 3a. Pixtral / Mistral3 merger (`mm.input_norm -> patch_merger(unfold(c,dy,dx)) -> mm.1 -> gelu -> mm.2 + img_break`).
            let inp_norm_w =
                read_optional_f32_vector(&self.mmproj_bundle, "mm.input_norm.weight", cfg.n_embd)?;
            let inp_norm_b =
                read_optional_f32_vector(&self.mmproj_bundle, "mm.input_norm.bias", cfg.n_embd)?;
            if inp_norm_w.is_some() || inp_norm_b.is_some() {
                for t in 0..n_pos {
                    let src = &hidden[t * cfg.n_embd..(t + 1) * cfg.n_embd];
                    let dst = &mut ln_buf[t * cfg.n_embd..(t + 1) * cfg.n_embd];
                    if inp_norm_b.is_none() {
                        if let Some(ref w) = inp_norm_w {
                            rmsnorm_into(src, w, cfg.eps, dst)
                                .map_err(|e| kernel_err("mm.input_norm", e))?;
                            continue;
                        }
                    }
                    layernorm_into(
                        src,
                        inp_norm_w.as_deref(),
                        inp_norm_b.as_deref(),
                        cfg.eps,
                        dst,
                    )
                    .map_err(|e| kernel_err("mm.input_norm", e))?;
                }
            } else {
                ln_buf.copy_from_slice(&hidden);
            }

            let merger_inp = if self
                .mmproj_bundle
                .tensor("mm.patch_merger.weight")
                .is_some()
            {
                let m = cfg.spatial_merge;
                let merge_dim = cfg.n_embd * m * m;
                let mut unfold = vec![0.0f32; n_merged * merge_dim];
                for ty in 0..grid_h {
                    for tx in 0..grid_w {
                        let out_t = ty * grid_w + tx;
                        let dst_tok = &mut unfold[out_t * merge_dim..(out_t + 1) * merge_dim];
                        for c in 0..cfg.n_embd {
                            let c_off = c * m * m;
                            for dy in 0..m {
                                for dx in 0..m {
                                    let src_t = (ty * m + dy) * nx + (tx * m + dx);
                                    dst_tok[c_off + dy * m + dx] = ln_buf[src_t * cfg.n_embd + c];
                                }
                            }
                        }
                    }
                }
                let pm_w = BundleWeight::load(
                    &self.mmproj_bundle,
                    "mm.patch_merger.weight",
                    cfg.n_embd,
                    merge_dim,
                    opts.resident_weights,
                )?;
                let mut pm_out = vec![0.0f32; n_merged * cfg.n_embd];
                pm_w.forward_batch(
                    &unfold,
                    n_merged,
                    &mut pm_out,
                    arena_opt,
                    &mut scratch,
                    pool,
                    core_weights,
                )?;
                pm_out
            } else {
                std::mem::take(&mut ln_buf)
            };

            let mm1_loc = self
                .mmproj_bundle
                .tensor("mm.1.weight")
                .ok_or_else(|| OutOfCoreError::MissingTensor("mm.1.weight".into()))?;
            let mm1_cols = mm1_loc.dims.first().copied().unwrap_or(0) as usize;
            let mm1_rows = mm1_loc.dims.get(1).copied().unwrap_or(0) as usize;
            let mm1_w = BundleWeight::load(
                &self.mmproj_bundle,
                "mm.1.weight",
                mm1_rows,
                mm1_cols,
                opts.resident_weights,
            )?;
            let mm1_b = read_optional_f32_vector(&self.mmproj_bundle, "mm.1.bias", mm1_rows)?;
            let mut mm1_out = vec![0.0f32; n_merged * mm1_rows];
            mm1_w.forward_batch(
                &merger_inp,
                n_merged,
                &mut mm1_out,
                arena_opt,
                &mut scratch,
                pool,
                core_weights,
            )?;
            if let Some(ref b) = mm1_b {
                add_row_bias_inplace(&mut mm1_out, n_merged, mm1_rows, b);
            }
            gelu_inplace(&mut mm1_out, true);

            let mm2_w = BundleWeight::load(
                &self.mmproj_bundle,
                "mm.2.weight",
                cfg.projection_dim,
                mm1_rows,
                opts.resident_weights,
            )?;
            let mm2_b =
                read_optional_f32_vector(&self.mmproj_bundle, "mm.2.bias", cfg.projection_dim)?;
            let mut proj_embd = vec![0.0f32; n_merged * cfg.projection_dim];
            mm2_w.forward_batch(
                &mm1_out,
                n_merged,
                &mut proj_embd,
                arena_opt,
                &mut scratch,
                pool,
                core_weights,
            )?;
            if let Some(ref b) = mm2_b {
                add_row_bias_inplace(&mut proj_embd, n_merged, cfg.projection_dim, b);
            }

            let (out_embd, out_tokens) = if self
                .mmproj_bundle
                .tensor("v.token_embd.img_break")
                .is_some()
                && grid_h > 0
            {
                let img_break = read_f32_tensor_from_bundle(
                    &self.mmproj_bundle,
                    "v.token_embd.img_break",
                    cfg.projection_dim,
                )?;
                let n_toks = n_merged + grid_h - 1;
                let mut interleaved = Vec::with_capacity(n_toks * cfg.projection_dim);
                for ty in 0..grid_h {
                    let row_start = ty * grid_w * cfg.projection_dim;
                    let row_end = row_start + grid_w * cfg.projection_dim;
                    interleaved.extend_from_slice(&proj_embd[row_start..row_end]);
                    if ty + 1 < grid_h {
                        interleaved.extend_from_slice(&img_break);
                    }
                }
                (interleaved, n_toks)
            } else {
                (proj_embd, n_merged)
            };

            return Ok(EncodedImageTokens {
                grid_w,
                grid_h,
                n_tokens: out_tokens,
                embed_dim: cfg.projection_dim,
                embeddings: out_embd,
            });
        }

        // 3b. Qwen3-VL: `v.post_ln` + spatial merge projection `mm.0 -> gelu -> mm.2`.
        let post_w = read_optional_f32_vector(&self.mmproj_bundle, "v.post_ln.weight", cfg.n_embd)?;
        let post_b = read_optional_f32_vector(&self.mmproj_bundle, "v.post_ln.bias", cfg.n_embd)?;
        for t in 0..n_pos {
            let src = &hidden[t * cfg.n_embd..(t + 1) * cfg.n_embd];
            let dst = &mut ln_buf[t * cfg.n_embd..(t + 1) * cfg.n_embd];
            layernorm_into(src, post_w.as_deref(), post_b.as_deref(), cfg.eps, dst)
                .map_err(|e| kernel_err("v.post_ln", e))?;
        }

        let merge_dim = cfg.n_embd * cfg.spatial_merge * cfg.spatial_merge;
        let mm0_w = BundleWeight::load(
            &self.mmproj_bundle,
            "mm.0.weight",
            merge_dim,
            merge_dim,
            opts.resident_weights,
        )?;
        let mm0_b = read_optional_f32_vector(&self.mmproj_bundle, "mm.0.bias", merge_dim)?;
        let mut merged_h = vec![0.0f32; n_merged * merge_dim];
        mm0_w.forward_batch(
            &ln_buf,
            n_merged,
            &mut merged_h,
            arena_opt,
            &mut scratch,
            pool,
            core_weights,
        )?;
        if let Some(ref b) = mm0_b {
            add_row_bias_inplace(&mut merged_h, n_merged, merge_dim, b);
        }
        gelu_inplace(&mut merged_h, cfg.use_gelu);

        let mm2_w = BundleWeight::load(
            &self.mmproj_bundle,
            "mm.2.weight",
            cfg.projection_dim,
            merge_dim,
            opts.resident_weights,
        )?;
        let mm2_b = read_optional_f32_vector(&self.mmproj_bundle, "mm.2.bias", cfg.projection_dim)?;
        let mut out_embd = vec![0.0f32; n_merged * cfg.projection_dim];
        mm2_w.forward_batch(
            &merged_h,
            n_merged,
            &mut out_embd,
            arena_opt,
            &mut scratch,
            pool,
            core_weights,
        )?;
        if let Some(ref b) = mm2_b {
            add_row_bias_inplace(&mut out_embd, n_merged, cfg.projection_dim, b);
        }

        Ok(EncodedImageTokens {
            grid_w,
            grid_h,
            n_tokens: n_merged,
            embed_dim: cfg.projection_dim,
            embeddings: out_embd,
        })
    }

    fn compute_patch_and_position_embeddings(
        &self,
        planar_rgb: &[f32],
        target_w: usize,
        nx: usize,
        ny: usize,
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
    ) -> Result<Vec<f32>, OutOfCoreError> {
        let cfg = &self.config;
        let is_pixtral = cfg.is_pixtral();
        let p = cfg.patch_size;
        let d = cfg.n_embd;
        let n_pos = nx * ny;
        let kernel_per_oc = 3 * p * p;

        let mut kernel_eff = read_f32_tensor_from_bundle(
            &self.mmproj_bundle,
            "v.patch_embd.weight",
            d * kernel_per_oc,
        )?;
        if self.mmproj_bundle.tensor("v.patch_embd.weight.1").is_some() {
            let k1 = read_f32_tensor_from_bundle(
                &self.mmproj_bundle,
                "v.patch_embd.weight.1",
                d * kernel_per_oc,
            )?;
            for (dst, &v1) in kernel_eff.iter_mut().zip(k1.iter()) {
                *dst += v1;
            }
        }
        let patch_bias = read_optional_f32_vector(&self.mmproj_bundle, "v.patch_embd.bias", d)?;

        let mut base_pos_opt: Option<(usize, Vec<f32>)> = None;
        if let Some(pos_loc) = self.mmproj_bundle.tensor("v.position_embd.weight") {
            if pos_loc.dims.len() != 2 || pos_loc.dims[0] as usize != d {
                return Err(OutOfCoreError::InvalidShape(format!(
                    "v.position_embd.weight unexpected dims {:?}",
                    pos_loc.dims
                )));
            }
            let n_base_pos = pos_loc.dims[1] as usize;
            let n_per_side = (n_base_pos as f64).sqrt().round() as usize;
            if n_per_side == 0 || n_per_side * n_per_side != n_base_pos {
                return Err(OutOfCoreError::InvalidShape(format!(
                    "v.position_embd.weight positions ({n_base_pos}) must be a square grid"
                )));
            }
            let base_pos = read_f32_tensor_from_bundle(
                &self.mmproj_bundle,
                "v.position_embd.weight",
                n_base_pos * d,
            )?;
            base_pos_opt = Some((n_per_side, base_pos));
        }

        let img_plane = planar_rgb.len() / 3;
        let m = cfg.spatial_merge;
        let gx = nx / m;
        let gy = ny / m;

        let mut patch_mat = vec![0.0f32; n_pos * kernel_per_oc];
        let mut hidden = vec![0.0f32; n_pos * d];
        let mut tok_coords = Vec::with_capacity(n_pos);

        if is_pixtral {
            for py in 0..ny {
                for px in 0..nx {
                    tok_coords.push((px, py));
                }
            }
        } else {
            for ty in 0..gy {
                for tx in 0..gx {
                    for dy in 0..m {
                        for dx in 0..m {
                            tok_coords.push((tx * m + dx, ty * m + dy));
                        }
                    }
                }
            }
        }

        for (tok_idx, &(px, py)) in tok_coords.iter().enumerate() {
            let patch_vec = &mut patch_mat[tok_idx * kernel_per_oc..(tok_idx + 1) * kernel_per_oc];
            for c in 0..3 {
                let c_base = c * img_plane;
                for ky in 0..p {
                    let src_row = c_base + (py * p + ky) * target_w + px * p;
                    let dst_row = (c * p + ky) * p;
                    patch_vec[dst_row..dst_row + p]
                        .copy_from_slice(&planar_rgb[src_row..src_row + p]);
                }
            }
        }

        let kernel_bytes = unsafe {
            std::slice::from_raw_parts(
                kernel_eff.as_ptr() as *const u8,
                std::mem::size_of_val(kernel_eff.as_slice()),
            )
        };
        let mut scratch = ActivationScratch::default();
        let mut fused = [FusedProjection {
            quant: QuantType::F32,
            weights_raw: kernel_bytes,
            packed_payload: None,
            packed_stride: 0,
            rows: d,
            out_m: &mut hidden,
        }];
        quantized_gemm_batch_shared(
            &patch_mat,
            kernel_per_oc,
            n_pos,
            &mut fused,
            &mut scratch,
            pool,
            core_weights,
        )
        .map_err(|e| kernel_err("vit.patch_conv", e))?;

        if let Some(ref b) = patch_bias {
            add_row_bias_inplace(&mut hidden, n_pos, d, b);
        }

        if let Some((n_per_side, base_pos)) = base_pos_opt {
            for (tok_idx, &(px, py)) in tok_coords.iter().enumerate() {
                let (src_x, src_y) = (
                    if nx > 1 {
                        (px as f32) * ((n_per_side - 1) as f32) / ((nx - 1) as f32)
                    } else {
                        0.0
                    },
                    if ny > 1 {
                        (py as f32) * ((n_per_side - 1) as f32) / ((ny - 1) as f32)
                    } else {
                        0.0
                    },
                );
                let x0 = (src_x.floor() as usize).min(n_per_side - 1);
                let y0 = (src_y.floor() as usize).min(n_per_side - 1);
                let x1 = (x0 + 1).min(n_per_side - 1);
                let y1 = (y0 + 1).min(n_per_side - 1);
                let fx = src_x - (x0 as f32);
                let fy = src_y - (y0 as f32);
                let w00 = (1.0 - fx) * (1.0 - fy);
                let w01 = fx * (1.0 - fy);
                let w10 = (1.0 - fx) * fy;
                let w11 = fx * fy;
                let p00 = &base_pos[(y0 * n_per_side + x0) * d..][..d];
                let p01 = &base_pos[(y0 * n_per_side + x1) * d..][..d];
                let p10 = &base_pos[(y1 * n_per_side + x0) * d..][..d];
                let p11 = &base_pos[(y1 * n_per_side + x1) * d..][..d];
                let dst = &mut hidden[tok_idx * d..(tok_idx + 1) * d];
                for oc in 0..d {
                    dst[oc] += w00 * p00[oc] + w01 * p01[oc] + w10 * p10[oc] + w11 * p11[oc];
                }
            }
        }

        if let Some(pre_w) = read_optional_f32_vector(&self.mmproj_bundle, "v.pre_ln.weight", d)? {
            let pre_b = read_optional_f32_vector(&self.mmproj_bundle, "v.pre_ln.bias", d)?;
            let mut norm_row = vec![0.0f32; d];
            for t in 0..n_pos {
                let row = &mut hidden[t * d..(t + 1) * d];
                if is_pixtral && pre_b.is_none() {
                    rmsnorm_into(row, &pre_w, cfg.eps, &mut norm_row)
                        .map_err(|e| kernel_err("vit.pre_ln", e))?;
                } else {
                    layernorm_into(row, Some(&pre_w), pre_b.as_deref(), cfg.eps, &mut norm_row)
                        .map_err(|e| kernel_err("vit.pre_ln", e))?;
                }
                row.copy_from_slice(&norm_row);
            }
        }

        Ok(hidden)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_vit_layer(
        &self,
        il: usize,
        n_pos: usize,
        resident: bool,
        is_pixtral: bool,
        positions_4d: &[[usize; 4]],
        pos_h: &[usize],
        pos_w: &[usize],
        hidden: &mut [f32],
        ln_buf: &mut [f32],
        qkv_buf: &mut [f32],
        q_buf: &mut [f32],
        k_buf: &mut [f32],
        v_buf: &mut [f32],
        attn_acc: &mut [f32],
        proj_buf: &mut [f32],
        ffn_h: &mut [f32],
        ffn_gate_buf: &mut Vec<f32>,
        arena: Option<&LayerStagingArena>,
        scratch: &mut ActivationScratch,
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
    ) -> Result<(), OutOfCoreError> {
        let cfg = &self.config;
        let d = cfg.n_embd;
        let hd = cfg.head_dim;
        let nh = cfg.n_heads;

        // 1. Pre-attention norm (RMSNorm for Pixtral, LayerNorm otherwise).
        let ln1_w =
            read_optional_f32_vector(&self.mmproj_bundle, &format!("v.blk.{il}.ln1.weight"), d)?;
        let ln1_b =
            read_optional_f32_vector(&self.mmproj_bundle, &format!("v.blk.{il}.ln1.bias"), d)?;
        for t in 0..n_pos {
            let src = &hidden[t * d..(t + 1) * d];
            let dst = &mut ln_buf[t * d..(t + 1) * d];
            if is_pixtral && ln1_b.is_none() {
                if let Some(ref w) = ln1_w {
                    rmsnorm_into(src, w, cfg.eps, dst).map_err(|e| kernel_err("vit.ln1", e))?;
                    continue;
                }
            }
            layernorm_into(src, ln1_w.as_deref(), ln1_b.as_deref(), cfg.eps, dst)
                .map_err(|e| kernel_err("vit.ln1", e))?;
        }

        if self
            .mmproj_bundle
            .tensor(&format!("v.blk.{il}.attn_qkv.weight"))
            .is_some()
        {
            let w_qkv = BundleWeight::load(
                &self.mmproj_bundle,
                &format!("v.blk.{il}.attn_qkv.weight"),
                3 * d,
                d,
                resident,
            )?;
            let b_qkv = read_optional_f32_vector(
                &self.mmproj_bundle,
                &format!("v.blk.{il}.attn_qkv.bias"),
                3 * d,
            )?;
            w_qkv.forward_batch(ln_buf, n_pos, qkv_buf, arena, scratch, pool, core_weights)?;
            if let Some(ref b) = b_qkv {
                add_row_bias_inplace(qkv_buf, n_pos, 3 * d, b);
            }
            for t in 0..n_pos {
                let row = &qkv_buf[t * 3 * d..(t + 1) * 3 * d];
                q_buf[t * d..(t + 1) * d].copy_from_slice(&row[0..d]);
                k_buf[t * d..(t + 1) * d].copy_from_slice(&row[d..2 * d]);
                v_buf[t * d..(t + 1) * d].copy_from_slice(&row[2 * d..3 * d]);
            }
        } else {
            let w_q = BundleWeight::load(
                &self.mmproj_bundle,
                &format!("v.blk.{il}.attn_q.weight"),
                d,
                d,
                resident,
            )?;
            let w_k = BundleWeight::load(
                &self.mmproj_bundle,
                &format!("v.blk.{il}.attn_k.weight"),
                d,
                d,
                resident,
            )?;
            let w_v = BundleWeight::load(
                &self.mmproj_bundle,
                &format!("v.blk.{il}.attn_v.weight"),
                d,
                d,
                resident,
            )?;
            let b_q = read_optional_f32_vector(
                &self.mmproj_bundle,
                &format!("v.blk.{il}.attn_q.bias"),
                d,
            )?;
            let b_k = read_optional_f32_vector(
                &self.mmproj_bundle,
                &format!("v.blk.{il}.attn_k.bias"),
                d,
            )?;
            let b_v = read_optional_f32_vector(
                &self.mmproj_bundle,
                &format!("v.blk.{il}.attn_v.bias"),
                d,
            )?;
            w_q.forward_batch(ln_buf, n_pos, q_buf, arena, scratch, pool, core_weights)?;
            w_k.forward_batch(ln_buf, n_pos, k_buf, arena, scratch, pool, core_weights)?;
            w_v.forward_batch(ln_buf, n_pos, v_buf, arena, scratch, pool, core_weights)?;
            if let Some(ref b) = b_q {
                add_row_bias_inplace(q_buf, n_pos, d, b);
            }
            if let Some(ref b) = b_k {
                add_row_bias_inplace(k_buf, n_pos, d, b);
            }
            if let Some(ref b) = b_v {
                add_row_bias_inplace(v_buf, n_pos, d, b);
            }
        }

        if is_pixtral {
            rope_pixtral_2d_apply_batch(
                q_buf,
                n_pos,
                nh,
                hd,
                pos_h,
                pos_w,
                DEFAULT_VISION_ROPE_FREQ_BASE,
                true,
            )
            .map_err(|e| kernel_err("vit.rope2d_q", e))?;
            rope_pixtral_2d_apply_batch(
                k_buf,
                n_pos,
                nh,
                hd,
                pos_h,
                pos_w,
                DEFAULT_VISION_ROPE_FREQ_BASE,
                true,
            )
            .map_err(|e| kernel_err("vit.rope2d_k", e))?;
        } else {
            rope_vision_2d_apply_batch(
                q_buf,
                n_pos,
                nh,
                hd,
                positions_4d,
                DEFAULT_VISION_ROPE_FREQ_BASE,
            )
            .map_err(|e| kernel_err("vit.rope_q", e))?;
            rope_vision_2d_apply_batch(
                k_buf,
                n_pos,
                nh,
                hd,
                positions_4d,
                DEFAULT_VISION_ROPE_FREQ_BASE,
            )
            .map_err(|e| kernel_err("vit.rope_k", e))?;
        }

        // Full bidirectional MHA across `n_pos` patch tokens (parallelized across heads).
        let scale = 1.0f32 / (hd as f32).sqrt();
        attn_acc.fill(0.0);
        let q_ro: &[f32] = q_buf;
        let k_ro: &[f32] = k_buf;
        let v_ro: &[f32] = v_buf;
        let acc_ptr = attn_acc.as_mut_ptr() as usize;
        let run_heads = |head_range: std::ops::Range<usize>| {
            let mut scores = vec![0.0f32; n_pos];
            for h in head_range {
                for qt in 0..n_pos {
                    let q_vec = &q_ro[qt * d + h * hd..][..hd];
                    for (kt, sc) in scores.iter_mut().enumerate() {
                        let k_vec = &k_ro[kt * d + h * hd..][..hd];
                        *sc = crate::bench::f32_dot_row(q_vec, k_vec) * scale;
                    }
                    softmax_inplace(&mut scores);
                    let out_head = unsafe {
                        std::slice::from_raw_parts_mut(
                            (acc_ptr as *mut f32).add(qt * d + h * hd),
                            hd,
                        )
                    };
                    for (kt, &prob) in scores.iter().enumerate() {
                        let v_vec = &v_ro[kt * d + h * hd..][..hd];
                        for (dst, &vv) in out_head.iter_mut().zip(v_vec.iter()) {
                            *dst += prob * vv;
                        }
                    }
                }
            }
        };
        if let Some(p) = pool {
            let uniform = [100u32; 64];
            let w = core_weights.unwrap_or(&uniform[..p.worker_count().min(64)]);
            p.execute_weighted(nh, w, |_idx, range| run_heads(range));
        } else {
            run_heads(0..nh);
        }

        let w_out = BundleWeight::load(
            &self.mmproj_bundle,
            &format!("v.blk.{il}.attn_out.weight"),
            d,
            d,
            resident,
        )?;
        let b_out =
            read_optional_f32_vector(&self.mmproj_bundle, &format!("v.blk.{il}.attn_out.bias"), d)?;
        w_out.forward_batch(
            attn_acc,
            n_pos,
            proj_buf,
            arena,
            scratch,
            pool,
            core_weights,
        )?;
        if let Some(ref b) = b_out {
            add_row_bias_inplace(proj_buf, n_pos, d, b);
        }
        for (h, &p) in hidden.iter_mut().zip(proj_buf.iter()) {
            *h += p;
        }

        // 2. Post-attention norm + ViT FFN (SwiGLU when `ffn_gate.weight` exists, else GELU/SiLU MLP).
        let ln2_w =
            read_optional_f32_vector(&self.mmproj_bundle, &format!("v.blk.{il}.ln2.weight"), d)?;
        let ln2_b =
            read_optional_f32_vector(&self.mmproj_bundle, &format!("v.blk.{il}.ln2.bias"), d)?;
        for t in 0..n_pos {
            let src = &hidden[t * d..(t + 1) * d];
            let dst = &mut ln_buf[t * d..(t + 1) * d];
            if is_pixtral && ln2_b.is_none() {
                if let Some(ref w) = ln2_w {
                    rmsnorm_into(src, w, cfg.eps, dst).map_err(|e| kernel_err("vit.ln2", e))?;
                    continue;
                }
            }
            layernorm_into(src, ln2_w.as_deref(), ln2_b.as_deref(), cfg.eps, dst)
                .map_err(|e| kernel_err("vit.ln2", e))?;
        }

        let has_gate = self
            .mmproj_bundle
            .tensor(&format!("v.blk.{il}.ffn_gate.weight"))
            .is_some();
        let w_up = BundleWeight::load(
            &self.mmproj_bundle,
            &format!("v.blk.{il}.ffn_up.weight"),
            cfg.ffn_dim,
            d,
            resident,
        )?;
        let b_up = read_optional_f32_vector(
            &self.mmproj_bundle,
            &format!("v.blk.{il}.ffn_up.bias"),
            cfg.ffn_dim,
        )?;
        w_up.forward_batch(ln_buf, n_pos, ffn_h, arena, scratch, pool, core_weights)?;
        if let Some(ref b) = b_up {
            add_row_bias_inplace(ffn_h, n_pos, cfg.ffn_dim, b);
        }

        let down_inp: &[f32] = if has_gate {
            ffn_gate_buf.resize(n_pos * cfg.ffn_dim, 0.0);
            let w_gate = BundleWeight::load(
                &self.mmproj_bundle,
                &format!("v.blk.{il}.ffn_gate.weight"),
                cfg.ffn_dim,
                d,
                resident,
            )?;
            let b_gate = read_optional_f32_vector(
                &self.mmproj_bundle,
                &format!("v.blk.{il}.ffn_gate.bias"),
                cfg.ffn_dim,
            )?;
            w_gate.forward_batch(
                ln_buf,
                n_pos,
                ffn_gate_buf,
                arena,
                scratch,
                pool,
                core_weights,
            )?;
            if let Some(ref b) = b_gate {
                add_row_bias_inplace(ffn_gate_buf, n_pos, cfg.ffn_dim, b);
            }
            if cfg.use_silu || !is_pixtral && !cfg.use_gelu {
                silu_mul_inplace(ffn_gate_buf, ffn_h).map_err(|e| kernel_err("vit.swiglu", e))?;
            } else {
                gelu_inplace(ffn_gate_buf, cfg.use_gelu);
                for (g, &u) in ffn_gate_buf.iter_mut().zip(ffn_h.iter()) {
                    *g *= u;
                }
            }
            ffn_gate_buf.as_slice()
        } else {
            if cfg.use_silu {
                for x in ffn_h.iter_mut() {
                    let v = *x;
                    *x = v / (1.0 + (-v).exp());
                }
            } else {
                gelu_inplace(ffn_h, cfg.use_gelu);
            }
            ffn_h
        };

        let w_down = BundleWeight::load(
            &self.mmproj_bundle,
            &format!("v.blk.{il}.ffn_down.weight"),
            d,
            cfg.ffn_dim,
            resident,
        )?;
        let b_down =
            read_optional_f32_vector(&self.mmproj_bundle, &format!("v.blk.{il}.ffn_down.bias"), d)?;
        w_down.forward_batch(
            down_inp,
            n_pos,
            proj_buf,
            arena,
            scratch,
            pool,
            core_weights,
        )?;
        if let Some(ref b) = b_down {
            add_row_bias_inplace(proj_buf, n_pos, d, b);
        }
        for (h, &p) in hidden.iter_mut().zip(proj_buf.iter()) {
            *h += p;
        }
        Ok(())
    }
}

/// Phased helper: encode all requested images if `mmproj` is present, then drop `Qwen3VlVisionEncoder`
/// completely before any LLM decode allocates/streams weights. When `allow_text_fallback = true` and
/// `mmproj` is absent, gracefully returns empty visual outputs instead of failing.
pub fn encode_images_and_unload(
    bundle: &ModelBundle,
    llm_embed_dim: usize,
    images: &[RgbImageInput],
    opts: VisionEncodeOptions,
    allow_text_fallback: bool,
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
) -> Result<Vec<EncodedImageTokens>, OutOfCoreError> {
    if images.is_empty() {
        return Ok(Vec::new());
    }
    if bundle.mmproj().is_none() {
        if allow_text_fallback {
            return Ok(Vec::new());
        }
        return Err(OutOfCoreError::Bundle(BundleError::IncompatibleComponent {
            component: bundle.primary().source_id.clone(),
            reason: "image inputs were supplied without an mmproj component".into(),
        }));
    }
    let encoder =
        Qwen3VlVisionEncoder::open_from_bundle(bundle, llm_embed_dim, opts.staging_arena_bytes)?;
    let mut out = Vec::with_capacity(images.len());
    for img in images {
        out.push(encoder.encode_image(img, opts, pool, core_weights)?);
    }
    drop(encoder);
    Ok(out)
}

/// Assemble continuous token IDs, blended text+image embeddings `[total_tokens, embed_dim]`, and
/// 4D M-RoPE coordinates (`[p_t, p_y, p_x, 0]` for image grids, `[p, p, p, p]` for text) ready
/// for `HybridMoeModel::forward_tokens_with_hc_tail`.
pub fn prepare_multimodal_prompt(
    segments: &[MultimodalPromptSegment<'_>],
    start_pos: usize,
    embed_dim: usize,
    mut lookup_text_embedding: impl FnMut(usize, &mut [f32]) -> Result<(), OutOfCoreError>,
) -> Result<PreparedMultimodalPrompt, OutOfCoreError> {
    let mut token_ids = Vec::new();
    let mut input_embeddings = Vec::new();
    let mut pos_ids_4d = Vec::new();
    let mut cur_pos = start_pos;

    for seg in segments {
        match seg {
            MultimodalPromptSegment::Text(tids) => {
                for &tid in *tids {
                    let base = input_embeddings.len();
                    input_embeddings.resize(base + embed_dim, 0.0);
                    lookup_text_embedding(tid, &mut input_embeddings[base..base + embed_dim])?;
                    token_ids.push(tid);
                    pos_ids_4d.push([cur_pos, cur_pos, cur_pos, cur_pos]);
                    cur_pos += 1;
                }
            }
            MultimodalPromptSegment::Image {
                image_token_id,
                encoded,
            } => {
                if encoded.embed_dim != embed_dim
                    || encoded.embeddings.len() != encoded.n_tokens * embed_dim
                {
                    return Err(OutOfCoreError::InvalidShape(
                        "encoded visual embeddings geometry mismatch".into(),
                    ));
                }
                if encoded.grid_w * encoded.grid_h == encoded.n_tokens {
                    for iy in 0..encoded.grid_h {
                        for ix in 0..encoded.grid_w {
                            let idx = iy * encoded.grid_w + ix;
                            token_ids.push(*image_token_id);
                            pos_ids_4d.push([cur_pos, cur_pos + iy, cur_pos + ix, 0]);
                            input_embeddings.extend_from_slice(
                                &encoded.embeddings[idx * embed_dim..(idx + 1) * embed_dim],
                            );
                        }
                    }
                    cur_pos += encoded.grid_w.max(encoded.grid_h).max(1);
                } else {
                    for idx in 0..encoded.n_tokens {
                        token_ids.push(*image_token_id);
                        pos_ids_4d.push([cur_pos, cur_pos, cur_pos, cur_pos]);
                        input_embeddings.extend_from_slice(
                            &encoded.embeddings[idx * embed_dim..(idx + 1) * embed_dim],
                        );
                        cur_pos += 1;
                    }
                }
            }
        }
    }

    Ok(PreparedMultimodalPrompt {
        token_ids,
        input_embeddings,
        pos_ids_4d,
        next_pos_cursor: cur_pos,
    })
}

/// Aspect-preserving smart resize matching Qwen3-VL / `mtmd-image.cpp` (aligned to `factor = patch * merge`).
pub fn smart_resize_dims(
    width: usize,
    height: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), OutOfCoreError> {
    if width == 0 || height == 0 || factor == 0 {
        return Err(OutOfCoreError::InvalidShape(
            "smart_resize_dims requires non-zero width, height, and factor".into(),
        ));
    }
    let ratio = (width as f64) / (height as f64);
    if ratio > 200.0 || ratio < 0.005 {
        return Err(OutOfCoreError::InvalidShape(format!(
            "extreme aspect ratio ({width}x{height}) rejected by vision preprocessor"
        )));
    }
    let f = factor as f64;
    let round_mul = |v: f64| -> usize { ((v / f).round() as usize).max(1) * factor };
    let mut h_bar = round_mul(height as f64);
    let mut w_bar = round_mul(width as f64);

    if h_bar * w_bar > max_pixels {
        let beta = (((height * width) as f64) / (max_pixels as f64)).sqrt();
        h_bar = (((height as f64) / beta / f).floor() as usize).max(1) * factor;
        w_bar = (((width as f64) / beta / f).floor() as usize).max(1) * factor;
    } else if h_bar * w_bar < min_pixels {
        let beta = ((min_pixels as f64) / ((height * width) as f64)).sqrt();
        h_bar = (((height as f64) * beta / f).ceil() as usize).max(1) * factor;
        w_bar = (((width as f64) * beta / f).ceil() as usize).max(1) * factor;
    }
    Ok((w_bar, h_bar))
}

fn resize_and_normalize_rgb(
    img: &RgbImageInput,
    target_w: usize,
    target_h: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    let plane = target_w * target_h;
    let mut out = vec![0.0f32; 3 * plane];
    let sx = if target_w > 1 {
        ((img.width - 1) as f32) / ((target_w - 1) as f32)
    } else {
        0.0
    };
    let sy = if target_h > 1 {
        ((img.height - 1) as f32) / ((target_h - 1) as f32)
    } else {
        0.0
    };
    for y in 0..target_h {
        let fy_abs = (y as f32) * sy;
        let y0 = (fy_abs.floor() as usize).min(img.height - 1);
        let y1 = (y0 + 1).min(img.height - 1);
        let wy = fy_abs - (y0 as f32);
        for x in 0..target_w {
            let fx_abs = (x as f32) * sx;
            let x0 = (fx_abs.floor() as usize).min(img.width - 1);
            let x1 = (x0 + 1).min(img.width - 1);
            let wx = fx_abs - (x0 as f32);
            let p00 = (y0 * img.width + x0) * 3;
            let p01 = (y0 * img.width + x1) * 3;
            let p10 = (y1 * img.width + x0) * 3;
            let p11 = (y1 * img.width + x1) * 3;
            for c in 0..3 {
                let top =
                    (img.pixels[p00 + c] as f32) * (1.0 - wx) + (img.pixels[p01 + c] as f32) * wx;
                let bot =
                    (img.pixels[p10 + c] as f32) * (1.0 - wx) + (img.pixels[p11 + c] as f32) * wx;
                let val = (top * (1.0 - wy) + bot * wy) / 255.0;
                out[c * plane + y * target_w + x] = (val - mean[c]) / std[c];
            }
        }
    }
    out
}

fn read_optional_f32_vector(
    bundle: &ModelBundle,
    name: &str,
    len: usize,
) -> Result<Option<Vec<f32>>, OutOfCoreError> {
    if bundle.tensor(name).is_none() {
        return Ok(None);
    }
    Ok(Some(read_f32_tensor_from_bundle(bundle, name, len)?))
}

fn add_row_bias_inplace(buf: &mut [f32], rows: usize, cols: usize, bias: &[f32]) {
    for r in 0..rows {
        let row = &mut buf[r * cols..(r + 1) * cols];
        for (dst, &b) in row.iter_mut().zip(bias.iter()) {
            *dst += b;
        }
    }
}

fn kernel_err(stage: &str, err: KernelError) -> OutOfCoreError {
    OutOfCoreError::InvalidShape(format!("{stage}: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::BundleInputSpec;
    use crate::gguf::GGUF_MAGIC;
    use crate::hybrid_moe::{HybridMoeModel, OutOfCoreMemoryMode};
    use crate::memory::KvCacheDtype;
    use crate::tensor_store::ExpertCacheConfig;
    use std::path::Path;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn encode_f32_arr(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + vals.len() * 4);
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn encode_bool_arr(vals: &[bool]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + vals.len());
        out.extend_from_slice(&7u32.to_le_bytes());
        out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            out.push(u8::from(v));
        }
        out
    }

    struct RawTensor {
        name: String,
        dims: Vec<u64>,
        qtype: u32,
        bytes: Vec<u8>,
    }

    fn write_test_gguf(
        path: &Path,
        kv: &[(&str, u32, Vec<u8>)],
        tensors: &[RawTensor],
    ) -> std::io::Result<()> {
        let align = 32usize;
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kv.len() as u64).to_le_bytes());
        for (k, vtype, vbytes) in kv {
            push_str(&mut out, k);
            out.extend_from_slice(&vtype.to_le_bytes());
            out.extend_from_slice(vbytes);
        }
        let mut rel_off = 0u64;
        for t in tensors {
            push_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.qtype.to_le_bytes());
            out.extend_from_slice(&rel_off.to_le_bytes());
            let padded = t.bytes.len().div_ceil(align) * align;
            rel_off += padded as u64;
        }
        while !out.len().is_multiple_of(align) {
            out.push(0);
        }
        for t in tensors {
            out.extend_from_slice(&t.bytes);
            while !out.len().is_multiple_of(align) {
                out.push(0);
            }
        }
        std::fs::write(path, out)
    }

    fn mk_vec(len: usize, scale: f32, seed: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i.wrapping_mul(29) + seed.wrapping_mul(17)) % 97) as f32 - 48.0;
                x * (scale / 48.0)
            })
            .collect()
    }

    fn to_f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn build_synthetic_mmproj(
        path: &Path,
        proj_type: &str,
        proj_dim: usize,
        embd: usize,
        n_heads: usize,
        ffn: usize,
        n_layers: usize,
        patch_size: usize,
        merge: usize,
        base_image_size: usize,
    ) {
        let mut tensors = Vec::new();
        let patch_per_oc = 3 * patch_size * patch_size;
        tensors.push(RawTensor {
            name: "v.patch_embd.weight".into(),
            dims: vec![patch_size as u64, patch_size as u64, 3, embd as u64],
            qtype: 0,
            bytes: to_f32_bytes(&mk_vec(embd * patch_per_oc, 0.25, 1)),
        });
        tensors.push(RawTensor {
            name: "v.patch_embd.weight.1".into(),
            dims: vec![patch_size as u64, patch_size as u64, 3, embd as u64],
            qtype: 0,
            bytes: to_f32_bytes(&mk_vec(embd * patch_per_oc, 0.2, 2)),
        });
        tensors.push(RawTensor {
            name: "v.patch_embd.bias".into(),
            dims: vec![embd as u64],
            qtype: 0,
            bytes: to_f32_bytes(&mk_vec(embd, 0.05, 3)),
        });

        let n_side = base_image_size / patch_size;
        let n_base_pos = n_side * n_side;
        tensors.push(RawTensor {
            name: "v.position_embd.weight".into(),
            dims: vec![embd as u64, n_base_pos as u64],
            qtype: 0,
            bytes: to_f32_bytes(&mk_vec(embd * n_base_pos, 0.1, 4)),
        });

        for il in 0..n_layers {
            for (suffix, dims, seed) in [
                ("ln1.weight", vec![embd as u64], 10 + il),
                ("ln1.bias", vec![embd as u64], 11 + il),
                (
                    "attn_qkv.weight",
                    vec![embd as u64, (3 * embd) as u64],
                    12 + il,
                ),
                ("attn_qkv.bias", vec![(3 * embd) as u64], 13 + il),
                ("attn_out.weight", vec![embd as u64, embd as u64], 14 + il),
                ("attn_out.bias", vec![embd as u64], 15 + il),
                ("ln2.weight", vec![embd as u64], 16 + il),
                ("ln2.bias", vec![embd as u64], 17 + il),
                ("ffn_up.weight", vec![embd as u64, ffn as u64], 18 + il),
                ("ffn_up.bias", vec![ffn as u64], 19 + il),
                ("ffn_down.weight", vec![ffn as u64, embd as u64], 20 + il),
                ("ffn_down.bias", vec![embd as u64], 21 + il),
            ] {
                let len: usize = dims.iter().map(|&d| d as usize).product();
                let data = if suffix.ends_with(".weight") && dims.len() == 1 {
                    vec![1.0f32; len]
                } else {
                    mk_vec(len, 0.25, seed)
                };
                tensors.push(RawTensor {
                    name: format!("v.blk.{il}.{suffix}"),
                    dims,
                    qtype: 0,
                    bytes: to_f32_bytes(&data),
                });
            }
        }

        let merge_dim = embd * merge * merge;
        tensors.push(RawTensor {
            name: "v.post_ln.weight".into(),
            dims: vec![embd as u64],
            qtype: 0,
            bytes: to_f32_bytes(&vec![1.0f32; embd]),
        });
        tensors.push(RawTensor {
            name: "v.post_ln.bias".into(),
            dims: vec![embd as u64],
            qtype: 0,
            bytes: to_f32_bytes(&mk_vec(embd, 0.05, 50)),
        });
        tensors.push(RawTensor {
            name: "mm.0.weight".into(),
            dims: vec![merge_dim as u64, merge_dim as u64],
            qtype: 0,
            bytes: to_f32_bytes(&mk_vec(merge_dim * merge_dim, 0.2, 51)),
        });
        tensors.push(RawTensor {
            name: "mm.0.bias".into(),
            dims: vec![merge_dim as u64],
            qtype: 0,
            bytes: to_f32_bytes(&mk_vec(merge_dim, 0.05, 52)),
        });
        tensors.push(RawTensor {
            name: "mm.2.weight".into(),
            dims: vec![merge_dim as u64, proj_dim as u64],
            qtype: 0,
            bytes: to_f32_bytes(&mk_vec(merge_dim * proj_dim, 0.2, 53)),
        });
        tensors.push(RawTensor {
            name: "mm.2.bias".into(),
            dims: vec![proj_dim as u64],
            qtype: 0,
            bytes: to_f32_bytes(&mk_vec(proj_dim, 0.05, 54)),
        });

        let kv_str = |s: &str| {
            let mut v = Vec::new();
            push_str(&mut v, s);
            v
        };
        let deepstack = vec![false; n_layers];
        let kv = vec![
            ("general.architecture", 8, kv_str("clip")),
            ("general.type", 8, kv_str("mmproj")),
            ("clip.has_vision_encoder", 7, vec![1]),
            ("clip.projector_type", 8, kv_str(proj_type)),
            ("clip.use_gelu", 7, vec![1]),
            (
                "clip.vision.projection_dim",
                4,
                (proj_dim as u32).to_le_bytes().to_vec(),
            ),
            (
                "clip.vision.embedding_length",
                4,
                (embd as u32).to_le_bytes().to_vec(),
            ),
            (
                "clip.vision.attention.head_count",
                4,
                (n_heads as u32).to_le_bytes().to_vec(),
            ),
            (
                "clip.vision.feed_forward_length",
                4,
                (ffn as u32).to_le_bytes().to_vec(),
            ),
            (
                "clip.vision.block_count",
                4,
                (n_layers as u32).to_le_bytes().to_vec(),
            ),
            (
                "clip.vision.patch_size",
                4,
                (patch_size as u32).to_le_bytes().to_vec(),
            ),
            (
                "clip.vision.spatial_merge_size",
                4,
                (merge as u32).to_le_bytes().to_vec(),
            ),
            (
                "clip.vision.image_size",
                4,
                (base_image_size as u32).to_le_bytes().to_vec(),
            ),
            (
                "clip.vision.image_mean",
                9,
                encode_f32_arr(&[0.5, 0.5, 0.5]),
            ),
            ("clip.vision.image_std", 9, encode_f32_arr(&[0.5, 0.5, 0.5])),
            (
                "clip.vision.attention.layer_norm_epsilon",
                6,
                1e-6f32.to_le_bytes().to_vec(),
            ),
            (
                "clip.vision.is_deepstack_layers",
                9,
                encode_bool_arr(&deepstack),
            ),
        ];
        write_test_gguf(path, &kv, &tensors).unwrap();
    }

    fn build_minimal_qwen4_primary(path: &Path, n_embd: usize, vocab: usize) {
        let hc = 2usize;
        let hc_dim = hc * n_embd;
        let n_heads = 2usize;
        let head_dim = 8usize;
        let n_kv_heads = 1usize;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let exp_ffn = 16usize;
        let n_experts = 2usize;
        let low_rank = 8usize;

        let tensors = vec![
            RawTensor {
                name: "token_embd.weight".into(),
                dims: vec![n_embd as u64, vocab as u64],
                qtype: 0,
                bytes: to_f32_bytes(&mk_vec(vocab * n_embd, 0.3, 100)),
            },
            RawTensor {
                name: "output_hc_norm.weight".into(),
                dims: vec![hc_dim as u64],
                qtype: 0,
                bytes: to_f32_bytes(&vec![1.0f32; hc_dim]),
            },
            RawTensor {
                name: "output_hc_down.weight".into(),
                dims: vec![hc_dim as u64, low_rank as u64],
                qtype: 0,
                bytes: to_f32_bytes(&mk_vec(hc_dim * low_rank, 0.2, 101)),
            },
            RawTensor {
                name: "output_hc_up.weight".into(),
                dims: vec![low_rank as u64, hc_dim as u64],
                qtype: 0,
                bytes: to_f32_bytes(&mk_vec(low_rank * hc_dim, 0.2, 102)),
            },
            RawTensor {
                name: "output.weight".into(),
                dims: vec![n_embd as u64, vocab as u64],
                qtype: 0,
                bytes: to_f32_bytes(&mk_vec(vocab * n_embd, 0.3, 103)),
            },
            // Layer 0 full attention + MoE
            RawTensor {
                name: "blk.0.hc_attn_norm.weight".into(),
                dims: vec![hc_dim as u64],
                qtype: 0,
                bytes: to_f32_bytes(&vec![1.0f32; hc_dim]),
            },
            RawTensor {
                name: "blk.0.hc_attn_down_inject.weight".into(),
                dims: vec![hc_dim as u64, (low_rank + hc) as u64],
                qtype: 0,
                bytes: to_f32_bytes(&mk_vec(hc_dim * (low_rank + hc), 0.2, 104)),
            },
            RawTensor {
                name: "blk.0.hc_attn_up.weight".into(),
                dims: vec![low_rank as u64, hc_dim as u64],
                qtype: 0,
                bytes: to_f32_bytes(&mk_vec(low_rank * hc_dim, 0.2, 105)),
            },
            RawTensor {
                name: "blk.0.attn_q.weight".into(),
                dims: vec![n_embd as u64, (q_dim * 2) as u64],
                qtype: 0,
                bytes: to_f32_bytes(&mk_vec(q_dim * 2 * n_embd, 0.2, 106)),
            },
            RawTensor {
                name: "blk.0.attn_k.weight".into(),
                dims: vec![n_embd as u64, kv_dim as u64],
                qtype: 0,
                bytes: to_f32_bytes(&mk_vec(kv_dim * n_embd, 0.2, 107)),
            },
            RawTensor {
                name: "blk.0.attn_v.weight".into(),
                dims: vec![n_embd as u64, kv_dim as u64],
                qtype: 0,
                bytes: to_f32_bytes(&mk_vec(kv_dim * n_embd, 0.2, 108)),
            },
            RawTensor {
                name: "blk.0.attn_output.weight".into(),
                dims: vec![q_dim as u64, n_embd as u64],
                qtype: 0,
                bytes: to_f32_bytes(&mk_vec(n_embd * q_dim, 0.2, 109)),
            },
            RawTensor {
                name: "blk.0.attn_q_norm.weight".into(),
                dims: vec![head_dim as u64],
                qtype: 0,
                bytes: to_f32_bytes(&vec![1.0f32; head_dim]),
            },
            RawTensor {
                name: "blk.0.attn_k_norm.weight".into(),
                dims: vec![head_dim as u64],
                qtype: 0,
                bytes: to_f32_bytes(&vec![1.0f32; head_dim]),
            },
            RawTensor {
                name: "blk.0.hc_ffn_norm.weight".into(),
                dims: vec![hc_dim as u64],
                qtype: 0,
                bytes: to_f32_bytes(&vec![1.0f32; hc_dim]),
            },
            RawTensor {
                name: "blk.0.hc_ffn_down_inject.weight".into(),
                dims: vec![hc_dim as u64, (low_rank + hc) as u64],
                qtype: 0,
                bytes: to_f32_bytes(&mk_vec(hc_dim * (low_rank + hc), 0.2, 110)),
            },
            RawTensor {
                name: "blk.0.hc_ffn_up.weight".into(),
                dims: vec![low_rank as u64, hc_dim as u64],
                qtype: 0,
                bytes: to_f32_bytes(&mk_vec(low_rank * hc_dim, 0.2, 111)),
            },
            RawTensor {
                name: "blk.0.ffn_gate_inp.weight".into(),
                dims: vec![n_embd as u64, n_experts as u64],
                qtype: 0,
                bytes: to_f32_bytes(&mk_vec(n_experts * n_embd, 0.2, 112)),
            },
            RawTensor {
                name: "blk.0.ffn_gate_exps.weight".into(),
                dims: vec![n_embd as u64, exp_ffn as u64, n_experts as u64],
                qtype: 0,
                bytes: to_f32_bytes(&mk_vec(n_experts * exp_ffn * n_embd, 0.2, 113)),
            },
            RawTensor {
                name: "blk.0.ffn_up_exps.weight".into(),
                dims: vec![n_embd as u64, exp_ffn as u64, n_experts as u64],
                qtype: 0,
                bytes: to_f32_bytes(&mk_vec(n_experts * exp_ffn * n_embd, 0.2, 114)),
            },
            RawTensor {
                name: "blk.0.ffn_down_exps.weight".into(),
                dims: vec![exp_ffn as u64, n_embd as u64, n_experts as u64],
                qtype: 0,
                bytes: to_f32_bytes(&mk_vec(n_experts * n_embd * exp_ffn, 0.2, 115)),
            },
        ];

        let kv_str = |s: &str| {
            let mut v = Vec::new();
            push_str(&mut v, s);
            v
        };
        let encode_i32_arr = |vals: &[i32]| -> Vec<u8> {
            let mut v = Vec::with_capacity(12 + vals.len() * 4);
            v.extend_from_slice(&5u32.to_le_bytes());
            v.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &x in vals {
                v.extend_from_slice(&x.to_le_bytes());
            }
            v
        };
        let kv = vec![
            ("general.architecture", 8, kv_str("qwen4exp")),
            ("qwen4exp.block_count", 4, 1u32.to_le_bytes().to_vec()),
            (
                "qwen4exp.embedding_length",
                4,
                (n_embd as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.head_count",
                4,
                (n_heads as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.head_count_kv",
                4,
                (n_kv_heads as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.key_length",
                4,
                (head_dim as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.layer_norm_rms_epsilon",
                6,
                1e-6f32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.rope.dimension_count",
                4,
                8u32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.rope.freq_base",
                6,
                10000.0f32.to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.rope.dimension_sections",
                9,
                encode_i32_arr(&[2, 1, 1, 0]),
            ),
            ("qwen4exp.expert_count", 4, 2u32.to_le_bytes().to_vec()),
            ("qwen4exp.expert_used_count", 4, 1u32.to_le_bytes().to_vec()),
            (
                "qwen4exp.expert_feed_forward_length",
                4,
                (exp_ffn as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.hyper_connection.count",
                4,
                (hc as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.hyper_connection.low_rank",
                4,
                (low_rank as u32).to_le_bytes().to_vec(),
            ),
            (
                "qwen4exp.attention.recurrent_layers",
                9,
                encode_bool_arr(&[false]),
            ),
            (
                "qwen4exp.vocab_size",
                4,
                (vocab as u32).to_le_bytes().to_vec(),
            ),
            ("qwen4exp.context_length", 4, 64u32.to_le_bytes().to_vec()),
        ];
        write_test_gguf(path, &kv, &tensors).unwrap();
    }

    #[test]
    fn phased_vision_encoder_matches_scalar_reference_and_integrates_with_hybrid_moe() {
        let dir = std::env::temp_dir().join("pnpu_vision_vlm_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let primary_path = dir.join("model.gguf");
        let mmproj_path = dir.join("mmproj-F32.gguf");
        let llm_embd = 24usize;
        let vocab = 32usize;
        build_minimal_qwen4_primary(&primary_path, llm_embd, vocab);
        // base grid = 8x8 -> 4x4 patches; feed a non-square 12x8 RGB image -> 6x4 patches -> 3x2 tokens
        build_synthetic_mmproj(
            &mmproj_path,
            "qwen3vl_merger",
            llm_embd,
            16,
            2,
            24,
            2,
            2,
            2,
            8,
        );

        let bundle = Arc::new(
            ModelBundle::discover_and_validate(&BundleInputSpec {
                model_inputs: vec![primary_path.to_string_lossy().into_owned()],
                discover_siblings: true,
                ..Default::default()
            })
            .unwrap(),
        );

        // 12x8 gradient image (forces align_corners bilinear position resize 4x4 -> 6x4 patches).
        let img_w = 12usize;
        let img_h = 8usize;
        let mut pixels = Vec::with_capacity(img_w * img_h * 3);
        for y in 0..img_h {
            for x in 0..img_w {
                pixels.push(((x * 20 + y * 13) % 256) as u8);
                pixels.push(((y * 29 + x * 7) % 256) as u8);
                pixels.push(((x * 11 + y * 17 + 40) % 256) as u8);
            }
        }
        let img = RgbImageInput::new(img_w, img_h, pixels).unwrap();
        let opts = VisionEncodeOptions {
            min_pixels: 4 * 4,
            max_pixels: 64 * 64,
            staging_arena_bytes: 2 * 1024 * 1024,
            resident_weights: false,
        };
        let encoded_list = encode_images_and_unload(
            &bundle,
            llm_embd,
            std::slice::from_ref(&img),
            opts,
            false,
            None,
            None,
        )
        .unwrap();
        assert_eq!(encoded_list.len(), 1);
        let encoded = &encoded_list[0];
        assert_eq!(encoded.grid_w, 3);
        assert_eq!(encoded.grid_h, 2);
        assert_eq!(encoded.n_tokens, 6);
        assert_eq!(encoded.embeddings.len(), 6 * llm_embd);

        // Build scalar reference over mmproj and verify strict cosine/abs parity.
        let encoder =
            Qwen3VlVisionEncoder::open_from_bundle(&bundle, llm_embd, 2 * 1024 * 1024).unwrap();
        let scalar = scalar_reference_vit(&encoder.mmproj_bundle, &encoder.config, &img).unwrap();
        let mut dot = 0.0f64;
        let mut n1 = 0.0f64;
        let mut n2 = 0.0f64;
        let mut max_err = 0.0f32;
        for (&a, &b) in scalar.iter().zip(encoded.embeddings.iter()) {
            dot += (a as f64) * (b as f64);
            n1 += (a as f64) * (a as f64);
            n2 += (b as f64) * (b as f64);
            max_err = max_err.max((a - b).abs());
        }
        let cos = dot / (n1.sqrt() * n2.sqrt() + 1e-12);
        assert!(
            cos > 0.99999 && max_err < 1e-4,
            "vision encoder mismatch cos={cos} max_err={max_err}"
        );
        drop(encoder);

        // Inject image tokens into HybridMoeModel and confirm end-to-end multimodal forward works.
        let model = HybridMoeModel::load_from_bundle(
            Arc::clone(&bundle),
            ExpertCacheConfig::default(),
            None,
            OutOfCoreMemoryMode::FullOutOfCore,
        )
        .unwrap();
        let mut row_scratch = Vec::new();
        let prepared = prepare_multimodal_prompt(
            &[
                MultimodalPromptSegment::Text(&[2, 5]),
                MultimodalPromptSegment::Image {
                    image_token_id: 30,
                    encoded,
                },
                MultimodalPromptSegment::Text(&[7]),
            ],
            0,
            llm_embd,
            |tid, dst| {
                crate::bundle_weights::lookup_row_from_bundle(
                    &bundle,
                    "token_embd.weight",
                    vocab,
                    llm_embd,
                    tid,
                    dst,
                    &mut row_scratch,
                )
            },
        )
        .unwrap();
        assert_eq!(prepared.token_ids.len(), 2 + 6 + 1);
        assert_eq!(prepared.pos_ids_4d[2], [2, 2, 2, 0]);
        assert_eq!(prepared.pos_ids_4d[7], [2, 3, 4, 0]);
        assert_eq!(prepared.pos_ids_4d[8], [5, 5, 5, 5]); // max(grid_w=3, grid_h=2)=3 -> 2+3=5
        assert_eq!(prepared.next_pos_cursor, 6);

        let mut st = model.new_state(64, KvCacheDtype::F16).unwrap();
        let mut logits = vec![0.0f32; vocab];
        assert!(model
            .forward_tokens_with_hc_tail(
                &prepared.token_ids,
                Some(&prepared.input_embeddings),
                Some(&prepared.pos_ids_4d),
                &mut st,
                &mut logits,
                None,
                None,
                None,
                || false,
            )
            .unwrap());
        assert!(logits.iter().all(|v| v.is_finite()));

        // Projection dim mismatch must fail fast.
        let bad_mmproj = dir.join("bad_proj.gguf");
        build_synthetic_mmproj(
            &bad_mmproj,
            "qwen3vl_merger",
            llm_embd + 8,
            16,
            2,
            24,
            1,
            2,
            2,
            8,
        );
        assert!(ModelBundle::discover_and_validate(&BundleInputSpec {
            model_inputs: vec![primary_path.to_string_lossy().into_owned()],
            mmproj_input: Some(bad_mmproj.to_string_lossy().into_owned()),
            discover_siblings: false,
            ..Default::default()
        })
        .is_err());

        // Unsupported projector type must fail fast inside MmprojConfig.
        let unsupported_mmproj = dir.join("unsupported_mmproj.gguf");
        build_synthetic_mmproj(
            &unsupported_mmproj,
            "llava",
            llm_embd,
            16,
            2,
            24,
            1,
            2,
            2,
            8,
        );
        let b_unsup = ModelBundle::discover_and_validate(&BundleInputSpec {
            model_inputs: vec![primary_path.to_string_lossy().into_owned()],
            mmproj_input: Some(unsupported_mmproj.to_string_lossy().into_owned()),
            discover_siblings: false,
            ..Default::default()
        })
        .unwrap();
        assert!(matches!(
            encode_images_and_unload(
                &b_unsup,
                llm_embd,
                std::slice::from_ref(&img),
                opts,
                false,
                None,
                None
            ),
            Err(OutOfCoreError::Bundle(
                BundleError::IncompatibleComponent { .. }
            ))
        ));

        // Text-only fallback succeeds gracefully when mmproj is absent.
        let primary_only = ModelBundle::discover_and_validate(&BundleInputSpec {
            model_inputs: vec![primary_path.to_string_lossy().into_owned()],
            discover_siblings: false,
            ..Default::default()
        })
        .unwrap();
        let fallback =
            encode_images_and_unload(&primary_only, llm_embd, &[img], opts, true, None, None)
                .unwrap();
        assert!(fallback.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn real_qwen4_mmproj_header_validates_against_2048_embd() {
        let Some(path) = std::env::var_os("POCKETNPU_TEST_MMPROJ") else {
            return;
        };
        let p = Path::new(&path);
        let provider: Arc<dyn crate::storage_provider::StorageProvider> =
            Arc::new(crate::storage_provider::LocalFileStorageProvider::open(p).unwrap());
        let meta = crate::gguf::read_gguf_meta(p.to_str().unwrap()).unwrap();
        let comp = crate::bundle::BundleComponent {
            role: crate::bundle::BundleComponentRole::MultimodalProjector,
            source_id: p.to_string_lossy().into_owned(),
            provider,
            meta,
            is_lazy_optional: true,
            discovery_note: "test".into(),
        };
        let mm_view = ModelBundle::from_single_component(comp).unwrap();
        let cfg = MmprojConfig::from_bundle(&mm_view, 2048).unwrap();
        assert_eq!(cfg.projector_type, "qwen3vl_merger");
        assert_eq!(cfg.n_layers, 27);
        assert_eq!(cfg.n_embd, 1152);
        assert_eq!(cfg.n_heads, 16);
        assert_eq!(cfg.head_dim, 72);
        assert_eq!(cfg.ffn_dim, 4304);
        assert_eq!(cfg.patch_size, 16);
        assert_eq!(cfg.spatial_merge, 2);
        assert_eq!(cfg.projection_dim, 2048);
        assert!(cfg.use_gelu);
    }

    #[test]
    #[ignore = "requires POCKETNPU_TEST_MMPROJ pointing to a real Qwen projector"]
    fn real_qwen_projector_encodes_two_distinct_inputs() {
        use crate::bundle::{BundleComponent, BundleComponentRole};
        use crate::storage_provider::LocalFileStorageProvider;
        let path = std::env::var("POCKETNPU_TEST_MMPROJ").expect("provide the projector GGUF");
        let component = BundleComponent {
            role: BundleComponentRole::MultimodalProjector,
            source_id: path.clone(),
            provider: Arc::new(LocalFileStorageProvider::open(Path::new(&path)).unwrap()),
            meta: crate::gguf::read_gguf_meta(&path).unwrap(),
            is_lazy_optional: true,
            discovery_note: "projector test".into(),
        };
        let view = ModelBundle::from_single_component(component).unwrap();
        let opts = VisionEncodeOptions {
            min_pixels: 4096,
            max_pixels: 4096,
            staging_arena_bytes: 32 << 20,
            resident_weights: false,
        };
        let encoder =
            Qwen3VlVisionEncoder::open_component_bundle(view, 2048, opts.staging_arena_bytes)
                .unwrap();
        let encode = |offset: u8| {
            let pixels = (0..64 * 64 * 3)
                .map(|i| (i as u8).wrapping_add(offset))
                .collect();
            let image = RgbImageInput::new(64, 64, pixels).unwrap();
            let encoded = encoder.encode_image(&image, opts, None, None).unwrap();
            assert_eq!((encoded.n_tokens, encoded.embed_dim), (4, 2048));
            assert_eq!(encoded.embeddings.len(), 4 * 2048);
            assert!(encoded.embeddings.iter().all(|v| v.is_finite()));
            encoded.embeddings
        };
        let first = encode(0);
        let second = encode(127);
        let delta: f32 = first.iter().zip(second).map(|(a, b)| (a - b).abs()).sum();
        assert!(delta > 0.01, "projector ignored input changes");
        eprintln!("Two RGB inputs produced four 2048-wide tokens each, L1 distance {delta}");
    }

    fn scalar_reference_vit(
        bundle: &ModelBundle,
        cfg: &MmprojConfig,
        img: &RgbImageInput,
    ) -> Result<Vec<f32>, OutOfCoreError> {
        use crate::ops::gelu_erf_f32;
        let factor = cfg.patch_size * cfg.spatial_merge;
        let (tw, th) = smart_resize_dims(img.width, img.height, factor, 16, 4096)?;
        let planar = resize_and_normalize_rgb(img, tw, th, cfg.mean, cfg.std);
        let nx = tw / cfg.patch_size;
        let ny = th / cfg.patch_size;
        let gx = nx / cfg.spatial_merge;
        let gy = ny / cfg.spatial_merge;
        let n_pos = nx * ny;
        let d = cfg.n_embd;

        let p = cfg.patch_size;
        let k_len = 3 * p * p;
        let k0 = read_f32_tensor_from_bundle(bundle, "v.patch_embd.weight", d * k_len)?;
        let k1 = read_f32_tensor_from_bundle(bundle, "v.patch_embd.weight.1", d * k_len)?;
        let pb = read_f32_tensor_from_bundle(bundle, "v.patch_embd.bias", d)?;
        let n_side = cfg.image_size / p;
        let pos_tab =
            read_f32_tensor_from_bundle(bundle, "v.position_embd.weight", n_side * n_side * d)?;

        let mut hidden = vec![0.0f32; n_pos * d];
        let mut pos_4d = Vec::new();
        let plane = tw * th;
        let mut t = 0usize;
        for ty in 0..gy {
            for tx in 0..gx {
                for dy in 0..cfg.spatial_merge {
                    for dx in 0..cfg.spatial_merge {
                        let py = ty * cfg.spatial_merge + dy;
                        let px = tx * cfg.spatial_merge + dx;
                        pos_4d.push([py, px, py, px]);
                        let sx = (px as f32) * ((n_side - 1) as f32) / ((nx - 1).max(1) as f32);
                        let sy = (py as f32) * ((n_side - 1) as f32) / ((ny - 1).max(1) as f32);
                        let x0 = (sx.floor() as usize).min(n_side - 1);
                        let y0 = (sy.floor() as usize).min(n_side - 1);
                        let x1 = (x0 + 1).min(n_side - 1);
                        let y1 = (y0 + 1).min(n_side - 1);
                        let fx = sx - x0 as f32;
                        let fy = sy - y0 as f32;
                        for oc in 0..d {
                            let mut sum = pb[oc];
                            for c in 0..3 {
                                for ky in 0..p {
                                    for kx in 0..p {
                                        let pv =
                                            planar[c * plane + (py * p + ky) * tw + px * p + kx];
                                        let ki = oc * k_len + (c * p + ky) * p + kx;
                                        sum += pv * (k0[ki] + k1[ki]);
                                    }
                                }
                            }
                            let pval =
                                (1.0 - fx) * (1.0 - fy) * pos_tab[(y0 * n_side + x0) * d + oc]
                                    + fx * (1.0 - fy) * pos_tab[(y0 * n_side + x1) * d + oc]
                                    + (1.0 - fx) * fy * pos_tab[(y1 * n_side + x0) * d + oc]
                                    + fx * fy * pos_tab[(y1 * n_side + x1) * d + oc];
                            hidden[t * d + oc] = sum + pval;
                        }
                        t += 1;
                    }
                }
            }
        }

        let matmul =
            |w: &[f32], b: &[f32], x: &[f32], rows: usize, out_cols: usize, in_cols: usize| {
                let mut out = vec![0.0f32; rows * out_cols];
                for r in 0..rows {
                    for oc in 0..out_cols {
                        let mut s = b[oc];
                        for ic in 0..in_cols {
                            s += w[oc * in_cols + ic] * x[r * in_cols + ic];
                        }
                        out[r * out_cols + oc] = s;
                    }
                }
                out
            };

        for il in 0..cfg.n_layers {
            let ln1w = read_f32_tensor_from_bundle(bundle, &format!("v.blk.{il}.ln1.weight"), d)?;
            let ln1b = read_f32_tensor_from_bundle(bundle, &format!("v.blk.{il}.ln1.bias"), d)?;
            let mut ln1 = vec![0.0f32; n_pos * d];
            for ti in 0..n_pos {
                layernorm_into(
                    &hidden[ti * d..(ti + 1) * d],
                    Some(&ln1w),
                    Some(&ln1b),
                    cfg.eps,
                    &mut ln1[ti * d..(ti + 1) * d],
                )
                .unwrap();
            }
            let w_qkv = read_f32_tensor_from_bundle(
                bundle,
                &format!("v.blk.{il}.attn_qkv.weight"),
                3 * d * d,
            )?;
            let b_qkv =
                read_f32_tensor_from_bundle(bundle, &format!("v.blk.{il}.attn_qkv.bias"), 3 * d)?;
            let qkv = matmul(&w_qkv, &b_qkv, &ln1, n_pos, 3 * d, d);
            let mut q = vec![0.0f32; n_pos * d];
            let mut k = vec![0.0f32; n_pos * d];
            let mut v = vec![0.0f32; n_pos * d];
            for ti in 0..n_pos {
                q[ti * d..(ti + 1) * d].copy_from_slice(&qkv[ti * 3 * d..ti * 3 * d + d]);
                k[ti * d..(ti + 1) * d].copy_from_slice(&qkv[ti * 3 * d + d..ti * 3 * d + 2 * d]);
                v[ti * d..(ti + 1) * d]
                    .copy_from_slice(&qkv[ti * 3 * d + 2 * d..ti * 3 * d + 3 * d]);
            }
            rope_vision_2d_apply_batch(&mut q, n_pos, cfg.n_heads, cfg.head_dim, &pos_4d, 10000.0)
                .unwrap();
            rope_vision_2d_apply_batch(&mut k, n_pos, cfg.n_heads, cfg.head_dim, &pos_4d, 10000.0)
                .unwrap();
            let mut attn = vec![0.0f32; n_pos * d];
            let scale = 1.0 / (cfg.head_dim as f32).sqrt();
            for h in 0..cfg.n_heads {
                for qt in 0..n_pos {
                    let mut sc = vec![0.0f32; n_pos];
                    for kt in 0..n_pos {
                        let mut dot = 0.0f32;
                        for j in 0..cfg.head_dim {
                            dot +=
                                q[qt * d + h * cfg.head_dim + j] * k[kt * d + h * cfg.head_dim + j];
                        }
                        sc[kt] = dot * scale;
                    }
                    softmax_inplace(&mut sc);
                    for kt in 0..n_pos {
                        for j in 0..cfg.head_dim {
                            attn[qt * d + h * cfg.head_dim + j] +=
                                sc[kt] * v[kt * d + h * cfg.head_dim + j];
                        }
                    }
                }
            }
            let w_o =
                read_f32_tensor_from_bundle(bundle, &format!("v.blk.{il}.attn_out.weight"), d * d)?;
            let b_o = read_f32_tensor_from_bundle(bundle, &format!("v.blk.{il}.attn_out.bias"), d)?;
            let proj = matmul(&w_o, &b_o, &attn, n_pos, d, d);
            for (hv, pv) in hidden.iter_mut().zip(proj.iter()) {
                *hv += *pv;
            }

            let ln2w = read_f32_tensor_from_bundle(bundle, &format!("v.blk.{il}.ln2.weight"), d)?;
            let ln2b = read_f32_tensor_from_bundle(bundle, &format!("v.blk.{il}.ln2.bias"), d)?;
            let mut ln2 = vec![0.0f32; n_pos * d];
            for ti in 0..n_pos {
                layernorm_into(
                    &hidden[ti * d..(ti + 1) * d],
                    Some(&ln2w),
                    Some(&ln2b),
                    cfg.eps,
                    &mut ln2[ti * d..(ti + 1) * d],
                )
                .unwrap();
            }
            let w_u = read_f32_tensor_from_bundle(
                bundle,
                &format!("v.blk.{il}.ffn_up.weight"),
                cfg.ffn_dim * d,
            )?;
            let b_u = read_f32_tensor_from_bundle(
                bundle,
                &format!("v.blk.{il}.ffn_up.bias"),
                cfg.ffn_dim,
            )?;
            let mut fh = matmul(&w_u, &b_u, &ln2, n_pos, cfg.ffn_dim, d);
            for x in &mut fh {
                *x = gelu_erf_f32(*x);
            }
            let w_d = read_f32_tensor_from_bundle(
                bundle,
                &format!("v.blk.{il}.ffn_down.weight"),
                d * cfg.ffn_dim,
            )?;
            let b_d = read_f32_tensor_from_bundle(bundle, &format!("v.blk.{il}.ffn_down.bias"), d)?;
            let fo = matmul(&w_d, &b_d, &fh, n_pos, d, cfg.ffn_dim);
            for (hv, fv) in hidden.iter_mut().zip(fo.iter()) {
                *hv += *fv;
            }
        }

        let pw = read_f32_tensor_from_bundle(bundle, "v.post_ln.weight", d)?;
        let pb_post = read_f32_tensor_from_bundle(bundle, "v.post_ln.bias", d)?;
        let mut post = vec![0.0f32; n_pos * d];
        for ti in 0..n_pos {
            layernorm_into(
                &hidden[ti * d..(ti + 1) * d],
                Some(&pw),
                Some(&pb_post),
                cfg.eps,
                &mut post[ti * d..(ti + 1) * d],
            )
            .unwrap();
        }
        let mdim = d * cfg.spatial_merge * cfg.spatial_merge;
        let n_merged = n_pos / (cfg.spatial_merge * cfg.spatial_merge);
        let mm0w = read_f32_tensor_from_bundle(bundle, "mm.0.weight", mdim * mdim)?;
        let mm0b = read_f32_tensor_from_bundle(bundle, "mm.0.bias", mdim)?;
        let mut h_m = matmul(&mm0w, &mm0b, &post, n_merged, mdim, mdim);
        for x in &mut h_m {
            *x = gelu_erf_f32(*x);
        }
        let mm2w = read_f32_tensor_from_bundle(bundle, "mm.2.weight", cfg.projection_dim * mdim)?;
        let mm2b = read_f32_tensor_from_bundle(bundle, "mm.2.bias", cfg.projection_dim)?;
        Ok(matmul(
            &mm2w,
            &mm2b,
            &h_m,
            n_merged,
            cfg.projection_dim,
            mdim,
        ))
    }

    #[test]
    fn pixtral_vit_merger_and_img_break_match_scalar_reference() {
        use crate::ops::{
            gelu_erf_f32, rmsnorm_into, rope_pixtral_2d_apply_batch, silu_mul_inplace,
        };

        let dir = std::env::temp_dir().join("pnpu_pixtral_vlm_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mm_path = dir.join("mmproj-pixtral.gguf");

        let proj_dim = 16usize;
        let embd = 8usize;
        let heads = 2usize;
        let ffn = 16usize;
        let p = 2usize;
        let merge = 2usize;
        let inter_dim = 12usize;
        let merge_dim = embd * merge * merge;

        let mut tensors = Vec::new();
        tensors.push(RawTensor {
            name: "v.patch_embd.weight".into(),
            dims: vec![p as u64, p as u64, 3, embd as u64],
            qtype: 0,
            bytes: to_f32_bytes(&mk_vec(embd * 3 * p * p, 0.25, 11)),
        });
        tensors.push(RawTensor {
            name: "v.pre_ln.weight".into(),
            dims: vec![embd as u64],
            qtype: 0,
            bytes: to_f32_bytes(&vec![1.05f32; embd]),
        });
        for (suffix, dims, seed, unit) in [
            ("ln1.weight", vec![embd as u64], 20, true),
            ("attn_q.weight", vec![embd as u64, embd as u64], 21, false),
            ("attn_k.weight", vec![embd as u64, embd as u64], 22, false),
            ("attn_v.weight", vec![embd as u64, embd as u64], 23, false),
            ("attn_out.weight", vec![embd as u64, embd as u64], 24, false),
            ("ln2.weight", vec![embd as u64], 25, true),
            ("ffn_gate.weight", vec![embd as u64, ffn as u64], 26, false),
            ("ffn_up.weight", vec![embd as u64, ffn as u64], 27, false),
            ("ffn_down.weight", vec![ffn as u64, embd as u64], 28, false),
        ] {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let v = if unit {
                vec![1.0f32; n]
            } else {
                mk_vec(n, 0.2, seed)
            };
            tensors.push(RawTensor {
                name: format!("v.blk.0.{suffix}"),
                dims,
                qtype: 0,
                bytes: to_f32_bytes(&v),
            });
        }
        tensors.push(RawTensor {
            name: "mm.input_norm.weight".into(),
            dims: vec![embd as u64],
            qtype: 0,
            bytes: to_f32_bytes(&vec![0.95f32; embd]),
        });
        tensors.push(RawTensor {
            name: "mm.patch_merger.weight".into(),
            dims: vec![merge_dim as u64, embd as u64],
            qtype: 0,
            bytes: to_f32_bytes(&mk_vec(embd * merge_dim, 0.2, 30)),
        });
        tensors.push(RawTensor {
            name: "mm.1.weight".into(),
            dims: vec![embd as u64, inter_dim as u64],
            qtype: 0,
            bytes: to_f32_bytes(&mk_vec(inter_dim * embd, 0.2, 31)),
        });
        tensors.push(RawTensor {
            name: "mm.2.weight".into(),
            dims: vec![inter_dim as u64, proj_dim as u64],
            qtype: 0,
            bytes: to_f32_bytes(&mk_vec(proj_dim * inter_dim, 0.2, 32)),
        });
        let img_break_vec = mk_vec(proj_dim, 0.3, 33);
        tensors.push(RawTensor {
            name: "v.token_embd.img_break".into(),
            dims: vec![proj_dim as u64],
            qtype: 0,
            bytes: to_f32_bytes(&img_break_vec),
        });

        let kv_str = |s: &str| {
            let mut v = Vec::new();
            push_str(&mut v, s);
            v
        };
        let kv = vec![
            ("general.architecture", 8, kv_str("clip")),
            ("general.type", 8, kv_str("mmproj")),
            ("clip.has_vision_encoder", 7, vec![1]),
            ("clip.projector_type", 8, kv_str("pixtral")),
            ("clip.use_silu", 7, vec![1]),
            (
                "clip.vision.projection_dim",
                4,
                (proj_dim as u32).to_le_bytes().to_vec(),
            ),
            (
                "clip.vision.embedding_length",
                4,
                (embd as u32).to_le_bytes().to_vec(),
            ),
            (
                "clip.vision.attention.head_count",
                4,
                (heads as u32).to_le_bytes().to_vec(),
            ),
            (
                "clip.vision.feed_forward_length",
                4,
                (ffn as u32).to_le_bytes().to_vec(),
            ),
            ("clip.vision.block_count", 4, 1u32.to_le_bytes().to_vec()),
            (
                "clip.vision.patch_size",
                4,
                (p as u32).to_le_bytes().to_vec(),
            ),
            (
                "clip.vision.spatial_merge_size",
                4,
                (merge as u32).to_le_bytes().to_vec(),
            ),
            ("clip.vision.image_size", 4, 16u32.to_le_bytes().to_vec()),
            (
                "clip.vision.image_mean",
                9,
                encode_f32_arr(&[0.5, 0.5, 0.5]),
            ),
            ("clip.vision.image_std", 9, encode_f32_arr(&[0.5, 0.5, 0.5])),
        ];
        write_test_gguf(&mm_path, &kv, &tensors).unwrap();

        let provider: Arc<dyn crate::storage_provider::StorageProvider> =
            Arc::new(crate::storage_provider::LocalFileStorageProvider::open(&mm_path).unwrap());
        let meta = crate::gguf::read_gguf_meta(mm_path.to_str().unwrap()).unwrap();
        let comp = crate::bundle::BundleComponent {
            role: crate::bundle::BundleComponentRole::MultimodalProjector,
            source_id: mm_path.to_string_lossy().into_owned(),
            provider,
            meta,
            is_lazy_optional: true,
            discovery_note: "test".into(),
        };
        let mm_bundle = ModelBundle::from_single_component(comp).unwrap();
        let enc = Qwen3VlVisionEncoder::open_component_bundle(
            mm_bundle.clone(),
            proj_dim,
            2 * 1024 * 1024,
        )
        .expect("open pixtral mmproj");
        assert!(enc.config.is_pixtral());

        // 12x8 RGB image -> nx=6, ny=4 -> grid_w=3, grid_h=2 -> n_merged=6 + 1 img_break = 7 tokens!
        let (w, h) = (12usize, 8usize);
        let mut pixels = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                pixels.push(((x * 19 + y * 11) % 256) as u8);
                pixels.push(((y * 23 + x * 7) % 256) as u8);
                pixels.push(((x * 13 + y * 17 + 30) % 256) as u8);
            }
        }
        let img = RgbImageInput::new(w, h, pixels).unwrap();
        let opts = VisionEncodeOptions {
            min_pixels: 4 * 4,
            max_pixels: 64 * 64,
            staging_arena_bytes: 2 * 1024 * 1024,
            resident_weights: false,
        };
        let out = enc.encode_image(&img, opts, None, None).unwrap();
        assert_eq!(out.grid_w, 3);
        assert_eq!(out.grid_h, 2);
        assert_eq!(out.n_tokens, 7); // 3*2 + (2 - 1) img_break tokens

        // Scalar reference check
        let mm_ref = |w_name: &str, inp: &[f32], rows: usize, cols: usize, m_rows: usize| {
            let wm = read_f32_tensor_from_bundle(&mm_bundle, w_name, rows * cols).unwrap();
            let mut o = vec![0.0f32; m_rows * rows];
            for mr in 0..m_rows {
                for r in 0..rows {
                    let mut acc = 0.0f32;
                    for c in 0..cols {
                        acc += wm[r * cols + c] * inp[mr * cols + c];
                    }
                    o[mr * rows + r] = acc;
                }
            }
            o
        };
        let planar = resize_and_normalize_rgb(&img, w, h, enc.config.mean, enc.config.std);
        let k_w = read_f32_tensor_from_bundle(&mm_bundle, "v.patch_embd.weight", embd * 3 * p * p)
            .unwrap();
        let pre_w = read_f32_tensor_from_bundle(&mm_bundle, "v.pre_ln.weight", embd).unwrap();
        let nx = w / p;
        let ny = h / p;
        let n_pos = nx * ny;
        let mut ref_h = vec![0.0f32; n_pos * embd];
        let mut pos_h = Vec::with_capacity(n_pos);
        let mut pos_w = Vec::with_capacity(n_pos);
        for py in 0..ny {
            for px in 0..nx {
                let ti = py * nx + px;
                pos_h.push(py);
                pos_w.push(px);
                let mut pv = vec![0.0f32; 3 * p * p];
                for c in 0..3 {
                    for ky in 0..p {
                        for kx in 0..p {
                            pv[(c * p + ky) * p + kx] =
                                planar[c * (w * h) + (py * p + ky) * w + px * p + kx];
                        }
                    }
                }
                let mut tmp = vec![0.0f32; embd];
                for oc in 0..embd {
                    tmp[oc] = k_w[oc * 3 * p * p..(oc + 1) * 3 * p * p]
                        .iter()
                        .zip(&pv)
                        .map(|(&a, &b)| a * b)
                        .sum();
                }
                rmsnorm_into(
                    &tmp,
                    &pre_w,
                    enc.config.eps,
                    &mut ref_h[ti * embd..(ti + 1) * embd],
                )
                .unwrap();
            }
        }
        let ln1w = read_f32_tensor_from_bundle(&mm_bundle, "v.blk.0.ln1.weight", embd).unwrap();
        let mut ln1 = vec![0.0f32; n_pos * embd];
        for ti in 0..n_pos {
            rmsnorm_into(
                &ref_h[ti * embd..(ti + 1) * embd],
                &ln1w,
                enc.config.eps,
                &mut ln1[ti * embd..(ti + 1) * embd],
            )
            .unwrap();
        }
        let mut q = mm_ref("v.blk.0.attn_q.weight", &ln1, embd, embd, n_pos);
        let mut k = mm_ref("v.blk.0.attn_k.weight", &ln1, embd, embd, n_pos);
        let v = mm_ref("v.blk.0.attn_v.weight", &ln1, embd, embd, n_pos);
        let hd = embd / heads;
        rope_pixtral_2d_apply_batch(&mut q, n_pos, heads, hd, &pos_h, &pos_w, 10000.0, true)
            .unwrap();
        rope_pixtral_2d_apply_batch(&mut k, n_pos, heads, hd, &pos_h, &pos_w, 10000.0, true)
            .unwrap();
        let mut attn = vec![0.0f32; n_pos * embd];
        let scale = 1.0 / (hd as f32).sqrt();
        for h_i in 0..heads {
            for qt in 0..n_pos {
                let mut sc: Vec<f32> = (0..n_pos)
                    .map(|kt| {
                        q[qt * embd + h_i * hd..][..hd]
                            .iter()
                            .zip(&k[kt * embd + h_i * hd..][..hd])
                            .map(|(&a, &b)| a * b)
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                softmax_inplace(&mut sc);
                for kt in 0..n_pos {
                    for j in 0..hd {
                        attn[qt * embd + h_i * hd + j] += sc[kt] * v[kt * embd + h_i * hd + j];
                    }
                }
            }
        }
        let ao = mm_ref("v.blk.0.attn_out.weight", &attn, embd, embd, n_pos);
        for (x, y) in ref_h.iter_mut().zip(&ao) {
            *x += y;
        }
        let ln2w = read_f32_tensor_from_bundle(&mm_bundle, "v.blk.0.ln2.weight", embd).unwrap();
        let mut ln2 = vec![0.0f32; n_pos * embd];
        for ti in 0..n_pos {
            rmsnorm_into(
                &ref_h[ti * embd..(ti + 1) * embd],
                &ln2w,
                enc.config.eps,
                &mut ln2[ti * embd..(ti + 1) * embd],
            )
            .unwrap();
        }
        let mut gate = mm_ref("v.blk.0.ffn_gate.weight", &ln2, ffn, embd, n_pos);
        let up = mm_ref("v.blk.0.ffn_up.weight", &ln2, ffn, embd, n_pos);
        silu_mul_inplace(&mut gate, &up).unwrap();
        let fo = mm_ref("v.blk.0.ffn_down.weight", &gate, embd, ffn, n_pos);
        for (x, y) in ref_h.iter_mut().zip(&fo) {
            *x += y;
        }
        let inw = read_f32_tensor_from_bundle(&mm_bundle, "mm.input_norm.weight", embd).unwrap();
        let mut post = vec![0.0f32; n_pos * embd];
        for ti in 0..n_pos {
            rmsnorm_into(
                &ref_h[ti * embd..(ti + 1) * embd],
                &inw,
                enc.config.eps,
                &mut post[ti * embd..(ti + 1) * embd],
            )
            .unwrap();
        }
        let n_m = (nx / merge) * (ny / merge);
        let mut unf = vec![0.0f32; n_m * merge_dim];
        for ty in 0..(ny / merge) {
            for tx in 0..(nx / merge) {
                let ot = ty * (nx / merge) + tx;
                for c in 0..embd {
                    for dy in 0..merge {
                        for dx in 0..merge {
                            unf[ot * merge_dim + c * merge * merge + dy * merge + dx] =
                                post[((ty * merge + dy) * nx + tx * merge + dx) * embd + c];
                        }
                    }
                }
            }
        }
        let pm = mm_ref("mm.patch_merger.weight", &unf, embd, merge_dim, n_m);
        let mut m1 = mm_ref("mm.1.weight", &pm, inter_dim, embd, n_m);
        for v in &mut m1 {
            *v = gelu_erf_f32(*v);
        }
        let m2 = mm_ref("mm.2.weight", &m1, proj_dim, inter_dim, n_m);
        let mut ref_out = Vec::new();
        for ty in 0..(ny / merge) {
            let gw = nx / merge;
            ref_out.extend_from_slice(&m2[ty * gw * proj_dim..(ty + 1) * gw * proj_dim]);
            if ty + 1 < ny / merge {
                ref_out.extend_from_slice(&img_break_vec);
            }
        }
        assert_eq!(out.embeddings.len(), ref_out.len());
        let dot: f64 = out
            .embeddings
            .iter()
            .zip(&ref_out)
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let n1: f64 = out
            .embeddings
            .iter()
            .map(|&a| (a as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let n2: f64 = ref_out
            .iter()
            .map(|&b| (b as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let cos = dot / (n1 * n2).max(1e-12);
        assert!(cos > 0.9999, "Pixtral ViT parity cos={cos} < 0.9999");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
