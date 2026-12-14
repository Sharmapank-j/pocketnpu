//! GGUF v1/v2/v3 header, metadata KV, and full tensor-descriptor reader.
//!
//! Tracks exact byte offsets via `CountingReader` without requiring `Seek`, so both
//! sequential files and Android SAF file descriptors compute aligned `data_offset`
//! cleanly before zero-copy `mmap` weight views are constructed.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read};

use serde::Serialize;

use crate::quant::QuantType;

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian
const DEFAULT_GGUF_ALIGNMENT: u64 = 32;
const MAX_GGUF_STR_BYTES: usize = 16 * 1024 * 1024;
const MAX_GGUF_ARRAY_LEN: u64 = 16_000_000;
const MAX_ARRAY_DEPTH: u8 = 8;

/// Single tensor descriptor parsed from a GGUF file's tensor-info table.
#[derive(Debug, Clone, Serialize)]
pub struct GgufTensorDesc {
    pub name: String,
    pub dims: Vec<u64>,
    pub numel: u64,
    pub quant_type: QuantType,
    pub byte_size: Option<u64>,
    /// Offset relative to `GgufModelMeta::data_offset` in the GGUF file.
    pub relative_offset: u64,
}

/// Rotary positional embedding rotation pairing style across supported LLM families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum RopeStyle {
    /// Interleaved adjacent element pairs `(x[2*i], x[2*i + 1])` (Llama, SmolLM, Mistral).
    LlamaInterleaved,
    /// Split-half NeoX pairs `(x[i], x[i + rope_dim / 2])` (Qwen2, Qwen2.5, GPT-NeoX).
    QwenNeoXHalf,
}

impl RopeStyle {
    /// Resolve default RoPE rotation convention from the GGUF `general.architecture` string.
    pub fn from_arch(arch: &str) -> Self {
        match arch.trim().to_ascii_lowercase().as_str() {
            "qwen2" | "qwen2moe" | "qwen3" | "phi3" | "gemma" | "gemma2" | "stablelm"
            | "gptneox" => Self::QwenNeoXHalf,
            _ => Self::LlamaInterleaved,
        }
    }
}

/// YaRN / linear RoPE scaling parameters resolved from GGUF metadata.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct RopeYarnParams {
    pub freq_scale: f32,
    pub ext_factor: f32,
    pub attn_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub orig_ctx_len: usize,
}

/// Complete Transformer hyperparameters resolved from GGUF metadata and tensor dimensions.
#[derive(Debug, Clone, Serialize)]
pub struct TransformerConfig {
    pub arch: String,
    pub rope_style: RopeStyle,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub embed_dim: usize,
    pub ffn_dim: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: f32,
    pub rope_freq_base: f32,
    pub rope_dim: usize,
    pub tie_word_embeddings: bool,
    pub rope_yarn: Option<RopeYarnParams>,
    pub attention_temp_scale: f32,
    pub attention_temp_floor_scale: usize,
}

/// Vocabulary, merge/score tables, and special-token IDs extracted from GGUF tokenizer KV metadata.
#[derive(Debug, Clone, Serialize)]
pub struct GgufTokenizerData {
    pub model: String,
    pub pre_tokenizer: Option<String>,
    pub tokens: Vec<String>,
    pub scores: Vec<f32>,
    pub merges: Vec<String>,
    pub token_types: Vec<i32>,
    pub bos_token_id: Option<usize>,
    pub eos_token_id: Option<usize>,
    pub unk_token_id: Option<usize>,
    pub add_bos_token: Option<bool>,
    pub add_eos_token: Option<bool>,
    pub chat_template: Option<String>,
}

/// Classification of a parsed GGUF file across standalone LLMs, split shards, and auxiliary artifacts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum GgufComponentKind {
    StandardModel,
    SplitShard,
    MultimodalProjector,
    Adapter,
    EngramPleTable,
    ExternalMtpHead,
    Unknown,
}

impl GgufComponentKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::StandardModel => "model",
            Self::SplitShard => "split_shard",
            Self::MultimodalProjector => "mmproj",
            Self::Adapter => "adapter",
            Self::EngramPleTable => "ple_engram_table",
            Self::ExternalMtpHead => "mtp_head",
            Self::Unknown => "unknown",
        }
    }
}

/// Model architecture, tensor table, and quantization summary parsed from a GGUF file header.
#[derive(Debug, Clone, Serialize)]
pub struct GgufModelMeta {
    pub arch: String,
    pub general_type: Option<String>,
    pub model_name: Option<String>,
    pub basename: Option<String>,
    pub size_label: Option<String>,
    pub finetune: Option<String>,
    pub split_no: Option<u32>,
    pub split_count: Option<u32>,
    pub split_tensors_count: Option<u32>,
    pub has_vision_encoder: bool,
    pub has_audio_encoder: bool,
    pub clip_projector_type: Option<String>,
    pub clip_projection_dim: Option<usize>,
    pub clip_image_size: Option<usize>,
    pub clip_patch_size: Option<usize>,
    pub clip_spatial_merge_size: Option<usize>,
    pub clip_image_mean: Vec<f32>,
    pub clip_image_std: Vec<f32>,
    pub clip_use_gelu: bool,
    pub clip_use_silu: bool,
    pub clip_vision_ffn_dim: Option<usize>,
    pub clip_preproc_image_size: Option<usize>,
    pub clip_image_min_pixels: Option<usize>,
    pub clip_image_max_pixels: Option<usize>,
    pub clip_is_deepstack_layers: Vec<bool>,
    pub gguf_version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub n_layers: usize,
    pub n_heads: Option<usize>,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub embed_dim: Option<usize>,
    pub ffn_dim: Option<usize>,
    pub vocab_size: Option<usize>,
    pub context_length: Option<usize>,
    pub rms_norm_eps: Option<f32>,
    pub rope_freq_base: Option<f32>,
    pub rope_dim: Option<usize>,
    pub rope_scaling_type: Option<String>,
    pub rope_scaling_factor: Option<f32>,
    pub rope_orig_ctx_len: Option<usize>,
    pub rope_attn_factor: Option<f32>,
    pub yarn_ext_factor: Option<f32>,
    pub yarn_attn_factor: Option<f32>,
    pub yarn_beta_fast: Option<f32>,
    pub yarn_beta_slow: Option<f32>,
    pub yarn_log_multiplier: Option<f32>,
    pub attention_scale: Option<f32>,
    pub attention_temperature_scale: Option<f32>,
    pub tie_word_embeddings: bool,
    pub expert_count: Option<usize>,
    pub expert_used_count: Option<usize>,
    pub expert_ffn_dim: Option<usize>,
    pub shared_expert_ffn_dim: Option<usize>,
    pub expert_weights_scale: Option<f32>,
    pub nextn_predict_layers: Option<usize>,
    pub ssm_inner_size: Option<usize>,
    pub ssm_state_size: Option<usize>,
    pub ssm_group_count: Option<usize>,
    pub ssm_conv_kernel: Option<usize>,
    pub ssm_time_step_rank: Option<usize>,
    pub ssm_norm_eps: Option<f32>,
    pub full_attention_interval: Option<usize>,
    pub recurrent_layers: Vec<bool>,
    pub attention_compress_ratios: Vec<i32>,
    pub hyper_connection_count: Option<usize>,
    pub hyper_connection_low_rank: Option<usize>,
    pub indexer_head_count: Option<usize>,
    pub indexer_key_length: Option<usize>,
    pub indexer_top_k: Option<usize>,
    pub indexer_block_size: Option<usize>,
    pub rope_dimension_sections: Vec<i32>,
    pub ple_layers: Vec<i32>,
    pub ple_embed_dim: Option<usize>,
    pub ple_ngram_size: Option<usize>,
    pub ple_heads_per_ngram: Option<usize>,
    pub ple_conv_kernel: Option<usize>,
    pub ple_eos_token_id: Option<u64>,
    pub ple_image_token_id: Option<u64>,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub total_params: u64,
    pub quant_type: QuantType,
    /// Exact summed packed weight bytes across all tensors when every `ggml_type` is known.
    pub exact_weights_bytes: Option<u64>,
    pub tensors: Vec<GgufTensorDesc>,
}

impl GgufModelMeta {
    /// Look up a tensor descriptor by exact GGUF name (e.g. `"blk.0.attn_q.weight"`).
    pub fn tensor(&self, name: &str) -> Option<&GgufTensorDesc> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Classify what logical role this GGUF plays inside a model bundle.
    pub fn component_kind(&self) -> GgufComponentKind {
        let arch_lc = self.arch.trim().to_ascii_lowercase();
        let gtype_lc = self
            .general_type
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase());

        if gtype_lc.as_deref() == Some("mmproj")
            || arch_lc == "clip"
            || self.has_vision_encoder
            || self.has_audio_encoder
            || self.clip_projector_type.is_some()
            || (self
                .tensors
                .iter()
                .any(|t| t.name.starts_with("v.") || t.name.starts_with("mm."))
                && self.tensor("token_embd.weight").is_none())
        {
            return GgufComponentKind::MultimodalProjector;
        }
        if gtype_lc.as_deref() == Some("adapter") {
            return GgufComponentKind::Adapter;
        }
        if self.tensors.len() == 1 && self.tensors[0].name == "per_layer_token_embd.weight" {
            return GgufComponentKind::EngramPleTable;
        }
        let has_blk_zero = self.tensors.iter().any(|t| t.name.starts_with("blk.0."));
        let has_nextn = self.tensors.iter().any(|t| t.name.contains(".nextn."));
        if arch_lc == "dflash"
            || arch_lc == "nextn"
            || (has_nextn && !has_blk_zero)
            || (self.nextn_predict_layers.is_some_and(|n| n > 0)
                && self.n_layers <= 4
                && self.tensor("token_embd.weight").is_none()
                && !self.tensors.iter().any(|t| t.name.starts_with("blk.4.")))
        {
            return GgufComponentKind::ExternalMtpHead;
        }
        if self.split_count.is_some_and(|c| c > 1) {
            return GgufComponentKind::SplitShard;
        }
        if arch_lc.is_empty() {
            return GgufComponentKind::Unknown;
        }
        GgufComponentKind::StandardModel
    }

    /// Returns `true` when GGUF metadata describes a hybrid MoE / out-of-core architecture
    /// (exposing sparse MoE combined with recurrent SSM, Hyper-Connections, or PLE/indexer capabilities,
    /// or compatible hybrid-MoE GGUF architecture tags).
    pub fn is_hybrid_moe_arch(&self) -> bool {
        let has_hybrid_caps = self.expert_count.is_some_and(|e| e > 1)
            && (self.ssm_inner_size.is_some()
                || self.hyper_connection_count.is_some()
                || !self.ple_layers.is_empty()
                || !self.recurrent_layers.is_empty());
        if has_hybrid_caps {
            return true;
        }
        let arch_lc = self.arch.trim().to_ascii_lowercase();
        matches!(arch_lc.as_str(), "qwen4exp" | "qwen4moe")
    }

    /// Validate that this GGUF is a runnable standalone dense LLM (`validate_llm_support`) OR
    /// a primary shard of a bundle-streamed hybrid MoE architecture.
    pub fn validate_bundle_llm_support(&self) -> Result<(), GgufError> {
        if self.is_hybrid_moe_arch() {
            match self.component_kind() {
                GgufComponentKind::StandardModel => return Ok(()),
                GgufComponentKind::SplitShard
                    if self.split_no.unwrap_or(0) == 0
                        && self.tensor("token_embd.weight").is_some() =>
                {
                    return Ok(());
                }
                _ => {}
            }
        }
        self.validate_llm_support()
    }

    /// Validate that this GGUF represents an executable standalone LLM architecture currently
    /// implemented by PocketNPU (`llama`, `qwen2`, `qwen3`), rejecting mmproj/clip, adapters,
    /// incomplete split shards, and unimplemented architectures fast before inference.
    pub fn validate_llm_support(&self) -> Result<(), GgufError> {
        let kind = self.component_kind();
        match kind {
            GgufComponentKind::MultimodalProjector => {
                return Err(GgufError::UnsupportedComponent {
                    kind: kind.as_str().to_string(),
                    reason: "GGUF is a multimodal projector (clip/mmproj), not a standalone text LLM; pass it alongside the main model via --mmproj".to_string(),
                });
            }
            GgufComponentKind::Adapter => {
                return Err(GgufError::UnsupportedComponent {
                    kind: kind.as_str().to_string(),
                    reason: "GGUF is an adapter/LoRA weight file and cannot execute standalone"
                        .to_string(),
                });
            }
            GgufComponentKind::EngramPleTable => {
                return Err(GgufError::UnsupportedComponent {
                    kind: kind.as_str().to_string(),
                    reason: "GGUF contains only the external PLE/Engram lookup table shard (per_layer_token_embd.weight); load it together with the primary model shards".to_string(),
                });
            }
            GgufComponentKind::ExternalMtpHead => {
                return Err(GgufError::UnsupportedComponent {
                    kind: kind.as_str().to_string(),
                    reason: "GGUF is an external Multi-Token Prediction (MTP) head, not a standalone text LLM".to_string(),
                });
            }
            GgufComponentKind::SplitShard => {
                if self.split_no.unwrap_or(0) > 0 || self.tensor("token_embd.weight").is_none() {
                    return Err(GgufError::UnsupportedComponent {
                        kind: kind.as_str().to_string(),
                        reason: format!(
                            "GGUF is split shard {}/{} and cannot execute standalone without all shards",
                            self.split_no.unwrap_or(0) + 1,
                            self.split_count.unwrap_or(0)
                        ),
                    });
                }
            }
            GgufComponentKind::Unknown => {
                return Err(GgufError::UnsupportedComponent {
                    kind: kind.as_str().to_string(),
                    reason: "unable to determine GGUF component role".to_string(),
                });
            }
            GgufComponentKind::StandardModel => {}
        }

        let arch_lc = self.arch.trim().to_ascii_lowercase();
        if !matches!(arch_lc.as_str(), "llama" | "qwen2" | "qwen3" | "mistral3") {
            return Err(GgufError::UnsupportedArchitecture {
                arch: self.arch.clone(),
                reason: format!(
                    "architecture '{}' is not yet implemented in PocketNPU's active Transformer runtime (supported: llama, qwen2, qwen3, mistral3)",
                    self.arch
                ),
            });
        }
        if self.expert_count.is_some_and(|e| e > 1) || self.ssm_inner_size.is_some() {
            return Err(GgufError::UnsupportedArchitecture {
                arch: self.arch.clone(),
                reason: format!(
                    "architecture '{}' declares MoE ({:?} experts) or SSM state not supported by dense TransformerModel",
                    self.arch, self.expert_count
                ),
            });
        }
        if !self.ple_layers.is_empty() {
            return Err(GgufError::UnsupportedArchitecture {
                arch: self.arch.clone(),
                reason: format!(
                    "architecture '{}' requires PLE/Engram tables not supported by dense TransformerModel",
                    self.arch
                ),
            });
        }
        Ok(())
    }

    /// Resolve validated Llama/Qwen2-compatible Transformer hyperparameters from parsed GGUF metadata
    /// and fallback tensor dimensions.
    pub fn transformer_config(&self) -> Result<TransformerConfig, GgufError> {
        self.validate_llm_support()?;
        let embed_dim = self
            .embed_dim
            .or_else(|| {
                self.tensor("token_embd.weight")
                    .and_then(|t| t.dims.first().copied())
                    .map(|v| v as usize)
            })
            .or_else(|| {
                self.tensor("blk.0.attn_norm.weight")
                    .and_then(|t| t.dims.first().copied())
                    .map(|v| v as usize)
            })
            .filter(|&v| v > 0)
            .ok_or(GgufError::MissingKey("*.embedding_length"))?;

        let n_heads = self
            .n_heads
            .or_else(|| {
                self.tensor("blk.0.attn_q.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|rows| (rows as usize) / self.head_dim.max(1))
            })
            .or_else(|| {
                if self.head_dim > 0 && embed_dim.is_multiple_of(self.head_dim) {
                    Some(embed_dim / self.head_dim)
                } else {
                    None
                }
            })
            .filter(|&v| v > 0)
            .ok_or(GgufError::MissingKey("*.attention.head_count"))?;

        let ffn_dim = self
            .ffn_dim
            .or_else(|| {
                self.tensor("blk.0.ffn_gate.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|v| v as usize)
            })
            .or_else(|| {
                self.tensor("blk.0.ffn_up.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|v| v as usize)
            })
            .filter(|&v| v > 0)
            .ok_or(GgufError::MissingKey("*.feed_forward_length"))?;

        let vocab_size = self
            .vocab_size
            .or_else(|| {
                self.tensor("token_embd.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|v| v as usize)
            })
            .or_else(|| {
                self.tensor("output.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|v| v as usize)
            })
            .filter(|&v| v > 0)
            .ok_or(GgufError::MissingKey("*.vocab_size"))?;

        if self.n_layers == 0 || self.kv_heads == 0 || self.head_dim == 0 {
            return Err(GgufError::InvalidData(
                "n_layers, kv_heads, and head_dim must all be non-zero".to_string(),
            ));
        }
        if !n_heads.is_multiple_of(self.kv_heads) {
            return Err(GgufError::InvalidData(format!(
                "n_heads ({n_heads}) must be divisible by kv_heads ({})",
                self.kv_heads
            )));
        }

        let rope_style = RopeStyle::from_arch(&self.arch);
        let default_eps = match rope_style {
            RopeStyle::QwenNeoXHalf => 1e-6,
            RopeStyle::LlamaInterleaved => 1e-5,
        };
        let default_rope_base = match self.arch.trim().to_ascii_lowercase().as_str() {
            "qwen2" | "qwen2moe" | "qwen3" => 1_000_000.0,
            _ => 10_000.0,
        };
        let rope_dim = self
            .rope_dim
            .unwrap_or(self.head_dim)
            .min(self.head_dim)
            .max(2);

        let rope_scaling_is_yarn = self
            .rope_scaling_type
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case("yarn"));
        let rope_scaling_is_linear = self
            .rope_scaling_type
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case("linear"));
        let rope_yarn = if rope_scaling_is_yarn || rope_scaling_is_linear {
            let factor = self
                .rope_scaling_factor
                .filter(|&v| v > 0.0 && v.is_finite())
                .unwrap_or(1.0);
            let freq_scale = 1.0 / factor;
            let ext_factor = if rope_scaling_is_yarn {
                self.yarn_ext_factor.filter(|&v| v >= 0.0).unwrap_or(1.0)
            } else {
                0.0
            };
            let base_rope_attn = self.rope_attn_factor.unwrap_or(1.0);
            let attn_factor = if ext_factor == 0.0 {
                self.yarn_attn_factor.unwrap_or(1.0) * base_rope_attn
            } else {
                let get_mscale = |sc: f32, m: f32| {
                    if sc <= 1.0 {
                        1.0
                    } else {
                        0.1 * m * sc.ln() + 1.0
                    }
                };
                let inv_scale = 1.0 / freq_scale;
                let mut yarn = if let Some(log_mul) = self
                    .yarn_log_multiplier
                    .filter(|&v| v != 0.0 && v.is_finite())
                {
                    get_mscale(inv_scale, 1.0) / get_mscale(inv_scale, log_mul)
                } else {
                    get_mscale(inv_scale, 1.0)
                };
                if inv_scale > 1.0 {
                    yarn /= 1.0 + 0.1 * inv_scale.ln();
                }
                yarn * base_rope_attn
            };
            Some(RopeYarnParams {
                freq_scale,
                ext_factor,
                attn_factor,
                beta_fast: self.yarn_beta_fast.unwrap_or(32.0),
                beta_slow: self.yarn_beta_slow.unwrap_or(1.0),
                orig_ctx_len: self
                    .rope_orig_ctx_len
                    .or(self.context_length)
                    .unwrap_or(4096)
                    .max(1),
            })
        } else {
            None
        };
        let attention_temp_scale = self
            .attention_temperature_scale
            .filter(|&v| v.is_finite())
            .unwrap_or(0.0);
        let attention_temp_floor_scale = self
            .rope_orig_ctx_len
            .or(self.context_length)
            .unwrap_or(16384)
            .max(1);

        Ok(TransformerConfig {
            arch: self.arch.clone(),
            rope_style,
            n_layers: self.n_layers,
            n_heads,
            n_kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            embed_dim,
            ffn_dim,
            vocab_size,
            max_seq_len: self.context_length.unwrap_or(4096),
            rms_norm_eps: self.rms_norm_eps.unwrap_or(default_eps),
            rope_freq_base: self.rope_freq_base.unwrap_or(default_rope_base),
            rope_dim,
            tie_word_embeddings: self.tie_word_embeddings,
            rope_yarn,
            attention_temp_scale,
            attention_temp_floor_scale,
        })
    }
}

#[derive(Debug)]
pub enum GgufError {
    Io(io::Error),
    BadMagic(u32),
    UnsupportedVersion(u32),
    MissingKey(&'static str),
    InvalidData(String),
    UnsupportedComponent { kind: String, reason: String },
    UnsupportedArchitecture { arch: String, reason: String },
}

impl From<io::Error> for GgufError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl std::fmt::Display for GgufError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::BadMagic(m) => write!(f, "invalid GGUF magic 0x{m:08x}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported GGUF version {v}"),
            Self::MissingKey(k) => write!(f, "missing required GGUF metadata key '{k}'"),
            Self::InvalidData(msg) => write!(f, "invalid GGUF data: {msg}"),
            Self::UnsupportedComponent { kind, reason } => {
                write!(f, "unsupported GGUF component '{kind}': {reason}")
            }
            Self::UnsupportedArchitecture { arch, reason } => {
                write!(f, "unsupported model architecture '{arch}': {reason}")
            }
        }
    }
}

struct CountingReader<'a, R: Read> {
    inner: &'a mut R,
    bytes_read: u64,
}

impl<R: Read> Read for CountingReader<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.bytes_read = self.bytes_read.saturating_add(n as u64);
        Ok(n)
    }
}

fn align_up(value: u64, alignment: u64) -> u64 {
    let a = alignment.max(1);
    let rem = value % a;
    if rem == 0 {
        value
    } else {
        value.saturating_add(a - rem)
    }
}

/// Read GGUF metadata and tensor descriptors from a file path.
pub fn read_gguf_meta(path: &str) -> Result<GgufModelMeta, GgufError> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    parse_gguf_reader(&mut reader)
}

#[cfg(unix)]
fn borrow_fd_at_start(
    raw_fd: std::os::unix::io::RawFd,
) -> io::Result<std::mem::ManuallyDrop<File>> {
    use std::io::{Seek, SeekFrom};
    use std::mem::ManuallyDrop;
    use std::os::unix::io::FromRawFd;

    let mut borrowed = ManuallyDrop::new(unsafe { File::from_raw_fd(raw_fd) });
    borrowed.seek(SeekFrom::Start(0))?;
    Ok(borrowed)
}

/// Read GGUF metadata from an already-open Unix file descriptor (such as an Android
/// `ParcelFileDescriptor`) without closing `raw_fd`.
#[cfg(unix)]
pub fn read_gguf_meta_fd(raw_fd: std::os::unix::io::RawFd) -> Result<GgufModelMeta, GgufError> {
    let borrowed = borrow_fd_at_start(raw_fd)?;
    let mut reader = BufReader::new(&*borrowed);
    parse_gguf_reader(&mut reader)
}

/// Read GGUF vocabulary, BPE merges/scores, and special-token metadata from a file path.
pub fn read_gguf_tokenizer(path: &str) -> Result<GgufTokenizerData, GgufError> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    parse_gguf_tokenizer_reader(&mut reader)
}

/// Read GGUF tokenizer metadata from an already-open Unix file descriptor without closing `raw_fd`.
#[cfg(unix)]
pub fn read_gguf_tokenizer_fd(
    raw_fd: std::os::unix::io::RawFd,
) -> Result<GgufTokenizerData, GgufError> {
    let borrowed = borrow_fd_at_start(raw_fd)?;
    let mut reader = BufReader::new(&*borrowed);
    parse_gguf_tokenizer_reader(&mut reader)
}

fn read_gguf_header_counts<R: Read>(r: &mut R) -> Result<(u32, u64, u64), GgufError> {
    let magic = read_u32(r)?;
    if magic != GGUF_MAGIC {
        return Err(GgufError::BadMagic(magic));
    }
    let version = read_u32(r)?;
    if !(1..=3).contains(&version) {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let tensor_count = if version == 1 {
        read_u32(r)? as u64
    } else {
        read_u64(r)?
    };
    let kv_count = if version == 1 {
        read_u32(r)? as u64
    } else {
        read_u64(r)?
    };
    Ok((version, tensor_count, kv_count))
}

/// Parse GGUF tokenizer KV entries from any `Read` stream (stops before tensor descriptors).
pub fn parse_gguf_tokenizer_reader<R: Read>(raw: &mut R) -> Result<GgufTokenizerData, GgufError> {
    let mut r = CountingReader {
        inner: raw,
        bytes_read: 0,
    };
    let (_version, _tensor_count, kv_count) = read_gguf_header_counts(&mut r)?;

    let mut model: Option<String> = None;
    let mut pre_tokenizer: Option<String> = None;
    let mut tokens: Option<Vec<String>> = None;
    let mut scores: Vec<f32> = Vec::new();
    let mut merges: Vec<String> = Vec::new();
    let mut token_types: Vec<i32> = Vec::new();
    let mut bos_token_id: Option<usize> = None;
    let mut eos_token_id: Option<usize> = None;
    let mut unk_token_id: Option<usize> = None;
    let mut add_bos_token: Option<bool> = None;
    let mut add_eos_token: Option<bool> = None;
    let mut chat_template: Option<String> = None;

    for _ in 0..kv_count {
        let key = read_gguf_string(&mut r)?;
        let vtype = read_u32(&mut r)?;
        match key.as_str() {
            "tokenizer.ggml.model" if vtype == 8 => {
                model = Some(read_gguf_string(&mut r)?);
            }
            "tokenizer.ggml.pre" if vtype == 8 => {
                pre_tokenizer = Some(read_gguf_string(&mut r)?);
            }
            "tokenizer.ggml.tokens" if vtype == 9 => {
                tokens = Some(read_gguf_string_array(&mut r)?);
            }
            "tokenizer.ggml.merges" if vtype == 9 => {
                merges = read_gguf_string_array(&mut r)?;
            }
            "tokenizer.ggml.scores" if vtype == 9 => {
                scores = read_gguf_f32_array(&mut r)?;
            }
            "tokenizer.ggml.token_type" if vtype == 9 => {
                token_types = read_gguf_i32_array(&mut r)?;
            }
            "tokenizer.ggml.bos_token_id" => {
                bos_token_id = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            "tokenizer.ggml.eos_token_id" => {
                eos_token_id = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            "tokenizer.ggml.unknown_token_id" => {
                unk_token_id = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            "tokenizer.ggml.add_bos_token" => {
                add_bos_token = Some(read_int_as_u64(&mut r, vtype)? != 0);
            }
            "tokenizer.ggml.add_eos_token" => {
                add_eos_token = Some(read_int_as_u64(&mut r, vtype)? != 0);
            }
            "tokenizer.chat_template" if vtype == 8 => {
                chat_template = Some(read_gguf_string(&mut r)?);
            }
            _ => {
                skip_gguf_value(&mut r, vtype, 0)?;
            }
        }
    }

    let tokens = tokens.ok_or(GgufError::MissingKey("tokenizer.ggml.tokens"))?;
    let inferred_model = model.unwrap_or_else(|| {
        if merges.is_empty() {
            "llama".to_string()
        } else {
            "gpt2".to_string()
        }
    });

    Ok(GgufTokenizerData {
        model: inferred_model,
        pre_tokenizer,
        tokens,
        scores,
        merges,
        token_types,
        bos_token_id,
        eos_token_id,
        unk_token_id,
        add_bos_token,
        add_eos_token,
        chat_template,
    })
}

/// Parse GGUF header metadata + full tensor table from any `Read` stream.
pub fn parse_gguf_reader<R: Read>(raw: &mut R) -> Result<GgufModelMeta, GgufError> {
    let mut r = CountingReader {
        inner: raw,
        bytes_read: 0,
    };

    let (version, tensor_count, kv_count) = read_gguf_header_counts(&mut r)?;

    let mut arch: Option<String> = None;
    let mut general_type: Option<String> = None;
    let mut model_name: Option<String> = None;
    let mut basename: Option<String> = None;
    let mut size_label: Option<String> = None;
    let mut finetune: Option<String> = None;
    let mut split_no: Option<u32> = None;
    let mut split_count: Option<u32> = None;
    let mut split_tensors_count: Option<u32> = None;
    let mut has_vision_encoder = false;
    let mut has_audio_encoder = false;
    let mut clip_projector_type: Option<String> = None;
    let mut clip_projection_dim: Option<usize> = None;
    let mut clip_image_size: Option<usize> = None;
    let mut clip_patch_size: Option<usize> = None;
    let mut clip_spatial_merge_size: Option<usize> = None;
    let mut clip_image_mean: Vec<f32> = Vec::new();
    let mut clip_image_std: Vec<f32> = Vec::new();
    let mut clip_vision_layers: Option<usize> = None;
    let mut clip_vision_embd: Option<usize> = None;
    let mut clip_vision_heads: Option<usize> = None;
    let mut clip_use_gelu: bool = false;
    let mut clip_use_silu: bool = false;
    let mut clip_vision_ffn_dim: Option<usize> = None;
    let mut clip_preproc_image_size: Option<usize> = None;
    let mut clip_image_min_pixels: Option<usize> = None;
    let mut clip_image_max_pixels: Option<usize> = None;
    let mut clip_is_deepstack_layers: Vec<bool> = Vec::new();
    let mut alignment: u64 = DEFAULT_GGUF_ALIGNMENT;
    let mut n_layers: Option<usize> = None;
    let mut kv_heads: Option<usize> = None;
    let mut attn_heads: Option<usize> = None;
    let mut embd_dim: Option<usize> = None;
    let mut key_len: Option<usize> = None;
    let mut file_type: Option<u32> = None;
    let mut ffn_dim: Option<usize> = None;
    let mut vocab_size: Option<usize> = None;
    let mut context_length: Option<usize> = None;
    let mut rms_norm_eps: Option<f32> = None;
    let mut rope_freq_base: Option<f32> = None;
    let mut rope_dim: Option<usize> = None;
    let mut rope_scaling_type: Option<String> = None;
    let mut rope_scaling_factor: Option<f32> = None;
    let mut rope_orig_ctx_len: Option<usize> = None;
    let mut rope_attn_factor: Option<f32> = None;
    let mut yarn_ext_factor: Option<f32> = None;
    let mut yarn_attn_factor: Option<f32> = None;
    let mut yarn_beta_fast: Option<f32> = None;
    let mut yarn_beta_slow: Option<f32> = None;
    let mut yarn_log_multiplier: Option<f32> = None;
    let mut meta_tie_embeddings: Option<bool> = None;
    let mut tokenizer_vocab_len: Option<usize> = None;
    let mut expert_count: Option<usize> = None;
    let mut expert_used_count: Option<usize> = None;
    let mut expert_ffn_dim: Option<usize> = None;
    let mut shared_expert_ffn_dim: Option<usize> = None;
    let mut nextn_predict_layers: Option<usize> = None;
    let mut ssm_inner_size: Option<usize> = None;
    let mut ssm_state_size: Option<usize> = None;
    let mut ssm_group_count: Option<usize> = None;
    let mut ssm_conv_kernel: Option<usize> = None;
    let mut ssm_time_step_rank: Option<usize> = None;
    let mut ssm_norm_eps: Option<f32> = None;
    let mut attention_scale: Option<f32> = None;
    let mut attention_temperature_scale: Option<f32> = None;
    let mut expert_weights_scale: Option<f32> = None;
    let mut full_attention_interval: Option<usize> = None;
    let mut recurrent_layers: Vec<bool> = Vec::new();
    let mut attention_compress_ratios: Vec<i32> = Vec::new();
    let mut hyper_connection_count: Option<usize> = None;
    let mut hyper_connection_low_rank: Option<usize> = None;
    let mut indexer_head_count: Option<usize> = None;
    let mut indexer_key_length: Option<usize> = None;
    let mut indexer_top_k: Option<usize> = None;
    let mut indexer_block_size: Option<usize> = None;
    let mut rope_dimension_sections: Vec<i32> = Vec::new();
    let mut ple_layers: Vec<i32> = Vec::new();
    let mut ple_embed_dim: Option<usize> = None;
    let mut ple_ngram_size: Option<usize> = None;
    let mut ple_heads_per_ngram: Option<usize> = None;
    let mut ple_conv_kernel: Option<usize> = None;
    let mut ple_eos_token_id: Option<u64> = None;
    let mut ple_image_token_id: Option<u64> = None;
    let mut ple_layer_multipliers: Vec<u64> = Vec::new();
    let mut ple_head_offsets: Vec<u64> = Vec::new();
    let mut ple_head_vocab_sizes: Vec<u64> = Vec::new();

    for _ in 0..kv_count {
        let key = read_gguf_string(&mut r)?;
        let vtype = read_u32(&mut r)?;
        match key.as_str() {
            "general.architecture" if vtype == 8 => {
                arch = Some(read_gguf_string(&mut r)?);
            }
            "general.type" if vtype == 8 => {
                general_type = Some(read_gguf_string(&mut r)?);
            }
            "general.name" if vtype == 8 => {
                model_name = Some(read_gguf_string(&mut r)?);
            }
            "general.basename" if vtype == 8 => {
                basename = Some(read_gguf_string(&mut r)?);
            }
            "general.size_label" if vtype == 8 => {
                size_label = Some(read_gguf_string(&mut r)?);
            }
            "general.finetune" if vtype == 8 => {
                finetune = Some(read_gguf_string(&mut r)?);
            }
            "split.no" => {
                split_no = Some(read_int_as_u64(&mut r, vtype)? as u32);
            }
            "split.count" => {
                split_count = Some(read_int_as_u64(&mut r, vtype)? as u32);
            }
            "split.tensors.count" => {
                split_tensors_count = Some(read_int_as_u64(&mut r, vtype)? as u32);
            }
            "clip.has_vision_encoder" => {
                has_vision_encoder = read_int_as_u64(&mut r, vtype)? != 0;
            }
            "clip.has_audio_encoder" => {
                has_audio_encoder = read_int_as_u64(&mut r, vtype)? != 0;
            }
            "clip.projector_type" if vtype == 8 => {
                clip_projector_type = Some(read_gguf_string(&mut r)?);
            }
            "clip.vision.projection_dim" => {
                clip_projection_dim = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            "clip.vision.image_size" => {
                clip_image_size = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            "clip.vision.patch_size" => {
                clip_patch_size = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            "clip.vision.spatial_merge_size" => {
                clip_spatial_merge_size = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            "clip.vision.image_mean" if vtype == 9 => {
                clip_image_mean = read_gguf_f32_array(&mut r)?;
            }
            "clip.vision.image_std" if vtype == 9 => {
                clip_image_std = read_gguf_f32_array(&mut r)?;
            }
            "clip.vision.block_count" => {
                clip_vision_layers = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            "clip.vision.embedding_length" => {
                clip_vision_embd = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            "clip.vision.feed_forward_length" => {
                clip_vision_ffn_dim = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            "clip.vision.preproc_image_size" => {
                clip_preproc_image_size = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            "clip.vision.image_min_pixels" => {
                clip_image_min_pixels = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            "clip.vision.image_max_pixels" => {
                clip_image_max_pixels = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            "clip.vision.attention.head_count" => {
                clip_vision_heads = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            "clip.vision.attention.layer_norm_epsilon" => {
                if rms_norm_eps.is_none() {
                    rms_norm_eps = Some(read_float_as_f32(&mut r, vtype)?);
                } else {
                    let _ = read_float_as_f32(&mut r, vtype)?;
                }
            }
            "clip.use_gelu" => {
                clip_use_gelu = read_int_as_u64(&mut r, vtype)? != 0;
            }
            "clip.use_silu" => {
                clip_use_silu = read_int_as_u64(&mut r, vtype)? != 0;
            }
            "clip.vision.is_deepstack_layers" if vtype == 9 => {
                clip_is_deepstack_layers = read_gguf_bool_array(&mut r)?;
            }
            "general.alignment" => {
                let a = read_int_as_u64(&mut r, vtype)?;
                if a > 0 {
                    alignment = a;
                }
            }
            "general.file_type" => {
                file_type = Some(read_int_as_u64(&mut r, vtype)? as u32);
            }
            k if k.ends_with(".block_count") => {
                n_layers = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".attention.head_count_kv") => {
                kv_heads = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".attention.head_count") => {
                attn_heads = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".embedding_length") => {
                embd_dim = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".embedding_length_per_layer_input") => {
                ple_embed_dim = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".attention.key_length") && !k.contains("indexer") => {
                key_len = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".attention.indexer.head_count") => {
                indexer_head_count = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".attention.indexer.key_length") => {
                indexer_key_length = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".attention.indexer.top_k") => {
                indexer_top_k = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".attention.indexer.block_size") => {
                indexer_block_size = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".attention.recurrent_layers") && vtype == 9 => {
                recurrent_layers = read_gguf_bool_array(&mut r)?;
            }
            k if k.ends_with(".attention.compress_ratios") && vtype == 9 => {
                attention_compress_ratios = read_gguf_i32_array(&mut r)?;
            }
            k if k.ends_with(".hyper_connection.count") => {
                hyper_connection_count = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".hyper_connection.low_rank") => {
                hyper_connection_low_rank = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".feed_forward_length") && !k.contains("expert") => {
                ffn_dim = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".expert_count") => {
                expert_count = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".expert_used_count") => {
                expert_used_count = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".expert_feed_forward_length") => {
                expert_ffn_dim = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".expert_shared_feed_forward_length") => {
                shared_expert_ffn_dim = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".expert_weights_scale") => {
                expert_weights_scale = Some(read_float_as_f32(&mut r, vtype)?);
            }
            k if k.ends_with(".nextn_predict_layers") => {
                nextn_predict_layers = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".ssm.inner_size") => {
                ssm_inner_size = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".ssm.state_size") => {
                ssm_state_size = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".ssm.group_count") => {
                ssm_group_count = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".ssm.conv_kernel") => {
                ssm_conv_kernel = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".ssm.time_step_rank") => {
                ssm_time_step_rank = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".ssm.norm_epsilon") => {
                ssm_norm_eps = Some(read_float_as_f32(&mut r, vtype)?);
            }
            k if k.ends_with(".full_attention_interval") => {
                full_attention_interval = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".rope.dimension_sections") && vtype == 9 => {
                rope_dimension_sections = read_gguf_i32_array(&mut r)?;
            }
            k if k.ends_with(".ple.layers") && vtype == 9 => {
                ple_layers = read_gguf_i32_array(&mut r)?;
            }
            k if k.ends_with(".ple.ngram_size") => {
                ple_ngram_size = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".ple.heads_per_ngram") => {
                ple_heads_per_ngram = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".ple.conv_kernel") => {
                ple_conv_kernel = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".ple.eos_token_id") => {
                ple_eos_token_id = Some(read_int_as_u64(&mut r, vtype)?);
            }
            k if k.ends_with(".ple.image_token_id") => {
                ple_image_token_id = Some(read_int_as_u64(&mut r, vtype)?);
            }
            k if k.ends_with(".ple.layer_multipliers") && vtype == 9 => {
                ple_layer_multipliers = read_gguf_u64_array(&mut r)?;
            }
            k if k.ends_with(".ple.head_offsets") && vtype == 9 => {
                ple_head_offsets = read_gguf_u64_array(&mut r)?;
            }
            k if k.ends_with(".ple.head_vocab_sizes") && vtype == 9 => {
                ple_head_vocab_sizes = read_gguf_u64_array(&mut r)?;
            }
            k if k.ends_with(".context_length") => {
                context_length = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".vocab_size") => {
                vocab_size = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".attention.layer_norm_rms_epsilon") => {
                rms_norm_eps = Some(read_float_as_f32(&mut r, vtype)?);
            }
            k if k.ends_with(".attention.scale") => {
                attention_scale = Some(read_float_as_f32(&mut r, vtype)?);
            }
            k if k.ends_with(".attention.temperature_scale") => {
                attention_temperature_scale = Some(read_float_as_f32(&mut r, vtype)?);
            }
            k if k.ends_with(".rope.freq_base") => {
                rope_freq_base = Some(read_float_as_f32(&mut r, vtype)?);
            }
            k if k.ends_with(".rope.dimension_count") => {
                rope_dim = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".rope.scaling.type") && vtype == 8 => {
                rope_scaling_type = Some(read_gguf_string(&mut r)?);
            }
            k if (k.ends_with(".rope.scaling.factor") || k.ends_with(".rope.scale_linear")) => {
                rope_scaling_factor = Some(read_float_as_f32(&mut r, vtype)?);
            }
            k if k.ends_with(".rope.scaling.original_context_length") => {
                rope_orig_ctx_len = Some(read_int_as_u64(&mut r, vtype)? as usize);
            }
            k if k.ends_with(".rope.scaling.attn_factor") => {
                rope_attn_factor = Some(read_float_as_f32(&mut r, vtype)?);
            }
            k if k.ends_with(".rope.scaling.yarn_ext_factor") => {
                yarn_ext_factor = Some(read_float_as_f32(&mut r, vtype)?);
            }
            k if k.ends_with(".rope.scaling.yarn_attn_factor") => {
                yarn_attn_factor = Some(read_float_as_f32(&mut r, vtype)?);
            }
            k if k.ends_with(".rope.scaling.yarn_beta_fast") => {
                yarn_beta_fast = Some(read_float_as_f32(&mut r, vtype)?);
            }
            k if k.ends_with(".rope.scaling.yarn_beta_slow") => {
                yarn_beta_slow = Some(read_float_as_f32(&mut r, vtype)?);
            }
            k if k.ends_with(".rope.scaling.yarn_log_multiplier") => {
                yarn_log_multiplier = Some(read_float_as_f32(&mut r, vtype)?);
            }
            k if k.ends_with(".tie_word_embeddings") => {
                meta_tie_embeddings = Some(read_int_as_u64(&mut r, vtype)? != 0);
            }
            "tokenizer.ggml.tokens" if vtype == 9 => {
                let elem_type = read_u32(&mut r)?;
                let count = read_u64(&mut r)?;
                if count > MAX_GGUF_ARRAY_LEN {
                    return Err(GgufError::InvalidData(format!(
                        "GGUF array length {count} exceeds limit"
                    )));
                }
                tokenizer_vocab_len = Some(count as usize);
                for _ in 0..count {
                    skip_gguf_value(&mut r, elem_type, 1)?;
                }
            }
            _ => {
                skip_gguf_value(&mut r, vtype, 0)?;
            }
        }
    }

    let mut total_params: u64 = 0;
    let mut exact_bytes: Option<u64> = if tensor_count > 0 { Some(0) } else { None };
    let mut type_param_weights: BTreeMap<u32, u64> = BTreeMap::new();
    let mut first_tensor_type: Option<u32> = None;
    let mut tensors = Vec::with_capacity((tensor_count as usize).min(4096));

    for _ in 0..tensor_count {
        let name = read_gguf_string(&mut r)?;
        let ndims = read_u32(&mut r)?;
        if ndims > 16 {
            return Err(GgufError::InvalidData(format!(
                "unreasonable tensor ndims={ndims}"
            )));
        }
        let mut dims = Vec::with_capacity(ndims as usize);
        let mut elems: u64 = 1;
        for _ in 0..ndims {
            let dim = read_u64(&mut r)?;
            dims.push(dim);
            elems = elems.saturating_mul(dim);
        }
        let ggml_type = read_u32(&mut r)?;
        let relative_offset = read_u64(&mut r)?;

        if first_tensor_type.is_none() {
            first_tensor_type = Some(ggml_type);
        }
        let quant_type = QuantType::from_gguf_type(ggml_type);
        let byte_size = quant_type.tensor_nbytes(elems);

        total_params = total_params.saturating_add(elems);
        exact_bytes = exact_bytes.and_then(|acc| byte_size.map(|b| acc.saturating_add(b)));
        *type_param_weights.entry(ggml_type).or_insert(0) += elems;

        tensors.push(GgufTensorDesc {
            name,
            dims,
            numel: elems,
            quant_type,
            byte_size,
            relative_offset,
        });
    }

    let data_offset = align_up(r.bytes_read, alignment);

    let dominant_type = type_param_weights
        .iter()
        .filter(|(&tid, _)| tid != 0)
        .max_by_key(|(_, &count)| count)
        .map(|(&tid, _)| QuantType::from_gguf_type(tid))
        .or_else(|| file_type.and_then(map_file_type_fallback))
        .or_else(|| first_tensor_type.map(QuantType::from_gguf_type))
        .unwrap_or(QuantType::Unknown(0));

    let has_only_ple_table = tensors.len() == 1 && tensors[0].name == "per_layer_token_embd.weight";
    let is_secondary_shard = split_no.is_some_and(|n| n > 0)
        || has_only_ple_table
        || arch
            .as_deref()
            .is_some_and(|a| matches!(a.trim().to_ascii_lowercase().as_str(), "dflash" | "nextn"));
    let resolved_arch = match arch {
        Some(a) => a,
        None if is_secondary_shard => String::new(),
        None => return Err(GgufError::MissingKey("general.architecture")),
    };
    let arch_lc = resolved_arch.trim().to_ascii_lowercase();
    let is_mmproj = general_type
        .as_deref()
        .is_some_and(|t| t.trim().eq_ignore_ascii_case("mmproj"))
        || arch_lc == "clip"
        || has_vision_encoder
        || has_audio_encoder
        || clip_projector_type.is_some();
    let allow_missing_llm_keys = is_mmproj || is_secondary_shard;

    let resolved_embd = embd_dim.or(clip_vision_embd);
    let resolved_heads = attn_heads.or(clip_vision_heads);

    let head_dim = key_len
        .or_else(|| match (resolved_embd, resolved_heads) {
            (Some(e), Some(h)) if h > 0 => Some(e / h),
            _ => None,
        })
        .or_else(|| allow_missing_llm_keys.then_some(0))
        .ok_or(GgufError::MissingKey("*.attention.key_length"))?;

    let kv_heads = kv_heads
        .or(resolved_heads)
        .or_else(|| allow_missing_llm_keys.then_some(0))
        .ok_or(GgufError::MissingKey("*.attention.head_count_kv"))?;
    let n_layers = n_layers
        .or(clip_vision_layers)
        .or_else(|| allow_missing_llm_keys.then_some(0))
        .ok_or(GgufError::MissingKey("*.block_count"))?;

    let has_output_weight = tensors.iter().any(|t| t.name == "output.weight");
    let has_token_embd = tensors.iter().any(|t| t.name == "token_embd.weight");
    let tie_word_embeddings = meta_tie_embeddings.unwrap_or(!has_output_weight && has_token_embd);

    Ok(GgufModelMeta {
        arch: resolved_arch,
        general_type,
        model_name,
        basename,
        size_label,
        finetune,
        split_no,
        split_count,
        split_tensors_count,
        has_vision_encoder,
        has_audio_encoder,
        clip_projector_type,
        clip_projection_dim,
        clip_image_size,
        clip_patch_size,
        clip_spatial_merge_size,
        clip_image_mean,
        clip_image_std,
        clip_use_gelu,
        clip_use_silu,
        clip_vision_ffn_dim,
        clip_preproc_image_size,
        clip_image_min_pixels,
        clip_image_max_pixels,
        clip_is_deepstack_layers,
        gguf_version: version,
        alignment,
        data_offset,
        n_layers,
        n_heads: resolved_heads,
        kv_heads,
        head_dim,
        embed_dim: resolved_embd,
        ffn_dim,
        vocab_size: vocab_size.or(tokenizer_vocab_len),
        context_length,
        rms_norm_eps,
        rope_freq_base,
        rope_dim,
        rope_scaling_type,
        rope_scaling_factor,
        rope_orig_ctx_len,
        rope_attn_factor,
        yarn_ext_factor,
        yarn_attn_factor,
        yarn_beta_fast,
        yarn_beta_slow,
        yarn_log_multiplier,
        attention_scale,
        attention_temperature_scale,
        tie_word_embeddings,
        expert_count,
        expert_used_count,
        expert_ffn_dim,
        shared_expert_ffn_dim,
        expert_weights_scale,
        nextn_predict_layers,
        ssm_inner_size,
        ssm_state_size,
        ssm_group_count,
        ssm_conv_kernel,
        ssm_time_step_rank,
        ssm_norm_eps,
        full_attention_interval,
        recurrent_layers,
        attention_compress_ratios,
        hyper_connection_count,
        hyper_connection_low_rank,
        indexer_head_count,
        indexer_key_length,
        indexer_top_k,
        indexer_block_size,
        rope_dimension_sections,
        ple_layers,
        ple_embed_dim,
        ple_ngram_size,
        ple_heads_per_ngram,
        ple_conv_kernel,
        ple_eos_token_id,
        ple_image_token_id,
        ple_layer_multipliers,
        ple_head_offsets,
        ple_head_vocab_sizes,
        total_params,
        quant_type: dominant_type,
        exact_weights_bytes: exact_bytes,
        tensors,
    })
}

/// Validate that all mapped tensor byte ranges lie strictly within `file_len`.
pub fn validate_tensor_bounds(meta: &GgufModelMeta, file_len: u64) -> Result<(), GgufError> {
    if meta.data_offset > file_len {
        return Err(GgufError::InvalidData(format!(
            "GGUF data_offset {} exceeds file_len {}",
            meta.data_offset, file_len
        )));
    }
    for t in &meta.tensors {
        let Some(size) = t.byte_size else {
            return Err(GgufError::InvalidData(format!(
                "tensor '{}' has unknown block geometry {:?}",
                t.name, t.quant_type
            )));
        };
        let end = meta
            .data_offset
            .checked_add(t.relative_offset)
            .and_then(|s| s.checked_add(size))
            .ok_or_else(|| {
                GgufError::InvalidData(format!("offset overflow in tensor '{}'", t.name))
            })?;
        if end > file_len {
            return Err(GgufError::InvalidData(format!(
                "tensor '{}' end {} exceeds file_len {}",
                t.name, end, file_len
            )));
        }
    }
    Ok(())
}

/// Build a valid synthetic GGUF v3 file in memory with deterministic payload bytes for loader self-tests.
pub fn build_synthetic_gguf(payload_bytes: usize) -> (Vec<u8>, u64) {
    // Round payload to whole Q4_K superblocks (256 weights = 144 bytes).
    let blocks = payload_bytes.max(144).div_ceil(144);
    let numel = (blocks * 256) as u64;
    let tensor_bytes = blocks * 144;

    let mut buf = Vec::new();
    let push_s = |out: &mut Vec<u8>, s: &str| {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    };

    buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count = 1
    buf.extend_from_slice(&4u64.to_le_bytes()); // kv_count = 4

    push_s(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_s(&mut buf, "qwen2");

    push_s(&mut buf, "qwen2.block_count");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&28u32.to_le_bytes());

    push_s(&mut buf, "qwen2.attention.head_count_kv");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&2u32.to_le_bytes());

    push_s(&mut buf, "qwen2.attention.key_length");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&128u32.to_le_bytes());

    push_s(&mut buf, "blk.0.attn_q.weight");
    buf.extend_from_slice(&2u32.to_le_bytes());
    buf.extend_from_slice(&256u64.to_le_bytes());
    buf.extend_from_slice(&(blocks as u64).to_le_bytes());
    buf.extend_from_slice(&12u32.to_le_bytes()); // Q4_K
    buf.extend_from_slice(&0u64.to_le_bytes()); // offset 0 relative to data_offset

    let aligned_data = align_up(buf.len() as u64, DEFAULT_GGUF_ALIGNMENT) as usize;
    buf.resize(aligned_data, 0);

    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for i in 0..tensor_bytes {
        let byte = ((i.wrapping_mul(31).wrapping_add(7)) & 0xff) as u8;
        buf.push(byte);
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    let _ = numel;
    (buf, hash)
}

fn map_file_type_fallback(ft: u32) -> Option<QuantType> {
    match ft {
        0 => Some(QuantType::F32),
        1 => Some(QuantType::F16),
        2 => Some(QuantType::Q4_0),
        3 => Some(QuantType::Q4_1),
        7 => Some(QuantType::Q8_0),
        8 => Some(QuantType::Q5_0),
        9 => Some(QuantType::Q5_1),
        10 => Some(QuantType::Q2_K),
        11..=13 => Some(QuantType::Q3_K),
        14 | 15 => Some(QuantType::Q4_K),
        16 | 17 => Some(QuantType::Q5_K),
        18 => Some(QuantType::Q6_K),
        25 => Some(QuantType::IQ4_NL),
        30 => Some(QuantType::IQ4_XS),
        32 => Some(QuantType::BF16),
        _ => None,
    }
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string(r: &mut impl Read) -> Result<String, GgufError> {
    let len = read_u64(r)?;
    let len_usize = usize::try_from(len).map_err(|_| {
        GgufError::InvalidData(format!("string length {len} exceeds address space"))
    })?;
    if len_usize > MAX_GGUF_STR_BYTES {
        return Err(GgufError::InvalidData(format!(
            "string length {len} exceeds limit"
        )));
    }
    const CHUNK: usize = 65_536;
    if len_usize <= CHUNK {
        let mut bytes = vec![0u8; len_usize];
        r.read_exact(&mut bytes)?;
        return Ok(String::from_utf8_lossy(&bytes).into_owned());
    }
    let mut bytes = Vec::with_capacity(CHUNK);
    let mut scratch = [0u8; CHUNK];
    let mut rem = len_usize;
    while rem > 0 {
        let take = rem.min(CHUNK);
        r.read_exact(&mut scratch[..take])?;
        bytes.extend_from_slice(&scratch[..take]);
        rem -= take;
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn read_int_as_u64(r: &mut impl Read, vtype: u32) -> Result<u64, GgufError> {
    match vtype {
        0 | 7 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok(b[0] as u64)
        }
        1 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            let v = i8::from_le_bytes(b);
            u64::try_from(v).map_err(|_| GgufError::InvalidData(format!("negative int8 {v}")))
        }
        2 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(u16::from_le_bytes(b) as u64)
        }
        3 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            let v = i16::from_le_bytes(b);
            u64::try_from(v).map_err(|_| GgufError::InvalidData(format!("negative int16 {v}")))
        }
        4 => Ok(read_u32(r)? as u64),
        5 => {
            let v = read_u32(r)? as i32;
            u64::try_from(v).map_err(|_| GgufError::InvalidData(format!("negative int32 {v}")))
        }
        10 => Ok(read_u64(r)?),
        11 => {
            let v = read_u64(r)? as i64;
            u64::try_from(v).map_err(|_| GgufError::InvalidData(format!("negative int64 {v}")))
        }
        other => Err(GgufError::InvalidData(format!(
            "expected integer GGUF value type, got {other}"
        ))),
    }
}

fn read_float_as_f32(r: &mut impl Read, vtype: u32) -> Result<f32, GgufError> {
    match vtype {
        6 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(f32::from_le_bytes(b))
        }
        12 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(f64::from_le_bytes(b) as f32)
        }
        0..=5 | 7 | 10 | 11 => Ok(read_int_as_u64(r, vtype)? as f32),
        other => Err(GgufError::InvalidData(format!(
            "expected float GGUF value type, got {other}"
        ))),
    }
}

fn read_array_header(r: &mut impl Read) -> Result<(u32, usize), GgufError> {
    let elem_type = read_u32(r)?;
    let count = read_u64(r)?;
    if count > MAX_GGUF_ARRAY_LEN {
        return Err(GgufError::InvalidData(format!(
            "GGUF array length {count} exceeds limit"
        )));
    }
    Ok((elem_type, count as usize))
}

fn read_gguf_string_array(r: &mut impl Read) -> Result<Vec<String>, GgufError> {
    let (elem_type, count) = read_array_header(r)?;
    if elem_type != 8 {
        return Err(GgufError::InvalidData(format!(
            "expected GGUF string array elem_type 8, got {elem_type}"
        )));
    }
    let mut out = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        out.push(read_gguf_string(r)?);
    }
    Ok(out)
}

fn read_gguf_f32_array(r: &mut impl Read) -> Result<Vec<f32>, GgufError> {
    let (elem_type, count) = read_array_header(r)?;
    let mut out = Vec::with_capacity(count.min(16_384));
    for _ in 0..count {
        out.push(read_float_as_f32(r, elem_type)?);
    }
    Ok(out)
}

fn read_gguf_i32_array(r: &mut impl Read) -> Result<Vec<i32>, GgufError> {
    let (elem_type, count) = read_array_header(r)?;
    let mut out = Vec::with_capacity(count.min(16_384));
    for _ in 0..count {
        let v = match elem_type {
            5 => read_u32(r)? as i32,
            4 => read_u32(r)? as i32,
            1 => {
                let mut b = [0u8; 1];
                r.read_exact(&mut b)?;
                i8::from_le_bytes(b) as i32
            }
            0 | 7 => {
                let mut b = [0u8; 1];
                r.read_exact(&mut b)?;
                b[0] as i32
            }
            3 => {
                let mut b = [0u8; 2];
                r.read_exact(&mut b)?;
                i16::from_le_bytes(b) as i32
            }
            2 => {
                let mut b = [0u8; 2];
                r.read_exact(&mut b)?;
                u16::from_le_bytes(b) as i32
            }
            10 | 11 => read_u64(r)? as i64 as i32,
            other => {
                return Err(GgufError::InvalidData(format!(
                    "expected int array elem_type, got {other}"
                )));
            }
        };
        out.push(v);
    }
    Ok(out)
}

fn read_gguf_u64_array(r: &mut impl Read) -> Result<Vec<u64>, GgufError> {
    let (elem_type, count) = read_array_header(r)?;
    let mut out = Vec::with_capacity(count.min(16_384));
    for _ in 0..count {
        out.push(read_int_as_u64(r, elem_type)?);
    }
    Ok(out)
}

fn read_gguf_bool_array(r: &mut impl Read) -> Result<Vec<bool>, GgufError> {
    let (elem_type, count) = read_array_header(r)?;
    let mut out = Vec::with_capacity(count.min(16_384));
    for _ in 0..count {
        out.push(read_int_as_u64(r, elem_type)? != 0);
    }
    Ok(out)
}

fn skip_gguf_value(r: &mut impl Read, vtype: u32, depth: u8) -> Result<(), GgufError> {
    match vtype {
        0 | 1 | 7 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
        }
        2 | 3 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
        }
        4..=6 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
        }
        8 => {
            let _ = read_gguf_string(r)?;
        }
        9 => {
            if depth >= MAX_ARRAY_DEPTH {
                return Err(GgufError::InvalidData(
                    "GGUF nested array depth exceeded".to_string(),
                ));
            }
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            if count > MAX_GGUF_ARRAY_LEN {
                return Err(GgufError::InvalidData(format!(
                    "GGUF array length {count} exceeds limit"
                )));
            }
            for _ in 0..count {
                skip_gguf_value(r, elem_type, depth + 1)?;
            }
        }
        10..=12 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
        }
        _ => {
            return Err(GgufError::InvalidData(format!(
                "unknown GGUF value type {vtype}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn parses_synthetic_gguf_v3_header_and_tensor_descriptors() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&5u64.to_le_bytes());

        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "qwen2");

        push_str(&mut buf, "qwen2.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&28u32.to_le_bytes());

        push_str(&mut buf, "qwen2.attention.head_count_kv");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());

        push_str(&mut buf, "qwen2.attention.key_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&128u32.to_le_bytes());

        push_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        push_str(&mut buf, "<s>");
        push_str(&mut buf, "</s>");

        push_str(&mut buf, "blk.0.attn_norm.weight");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&1536u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        push_str(&mut buf, "blk.0.attn_q.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&1536u64.to_le_bytes());
        buf.extend_from_slice(&1536u64.to_le_bytes());
        buf.extend_from_slice(&12u32.to_le_bytes());
        buf.extend_from_slice(&8192u64.to_le_bytes());

        let meta = parse_gguf_reader(&mut Cursor::new(buf)).expect("valid synthetic GGUF");
        assert_eq!(meta.arch, "qwen2");
        assert_eq!(meta.alignment, 32);
        assert_eq!(meta.data_offset % 32, 0);
        assert_eq!(meta.tensors.len(), 2);
        assert_eq!(meta.tensors[1].name, "blk.0.attn_q.weight");
        assert_eq!(meta.tensors[1].byte_size, Some(1_327_104));
        assert_eq!(meta.exact_weights_bytes, Some(6144 + 1_327_104));
    }

    #[test]
    fn rejects_invalid_gguf_magic_and_negative_counts() {
        let bad = b"NOTG\x03\x00\x00\x00".to_vec();
        let err = parse_gguf_reader(&mut Cursor::new(bad)).unwrap_err();
        assert!(matches!(err, GgufError::BadMagic(_)));

        let mut neg = Vec::new();
        neg.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        neg.extend_from_slice(&3u32.to_le_bytes());
        neg.extend_from_slice(&0u64.to_le_bytes());
        neg.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut neg, "qwen2.block_count");
        neg.extend_from_slice(&5u32.to_le_bytes());
        neg.extend_from_slice(&(-1i32).to_le_bytes());
        let err = parse_gguf_reader(&mut Cursor::new(neg)).unwrap_err();
        assert!(matches!(err, GgufError::InvalidData(_)));
    }

    #[test]
    fn resolves_transformer_hyperparameters_and_tied_embeddings() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&9u64.to_le_bytes()); // kv_count

        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "qwen2");

        push_str(&mut buf, "qwen2.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&28u32.to_le_bytes());

        push_str(&mut buf, "qwen2.attention.head_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&12u32.to_le_bytes());

        push_str(&mut buf, "qwen2.attention.head_count_kv");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());

        push_str(&mut buf, "qwen2.attention.key_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&128u32.to_le_bytes());

        push_str(&mut buf, "qwen2.embedding_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&1536u32.to_le_bytes());

        push_str(&mut buf, "qwen2.feed_forward_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&8960u32.to_le_bytes());

        push_str(&mut buf, "qwen2.attention.layer_norm_rms_epsilon");
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&1e-6f32.to_le_bytes());

        push_str(&mut buf, "qwen2.rope.freq_base");
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&1_000_000.0f32.to_le_bytes());

        push_str(&mut buf, "token_embd.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&1536u64.to_le_bytes());
        buf.extend_from_slice(&151_936u64.to_le_bytes());
        buf.extend_from_slice(&14u32.to_le_bytes()); // Q6_K
        buf.extend_from_slice(&0u64.to_le_bytes());

        push_str(&mut buf, "blk.0.attn_q.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&1536u64.to_le_bytes());
        buf.extend_from_slice(&1536u64.to_le_bytes());
        buf.extend_from_slice(&13u32.to_le_bytes()); // Q5_K
        buf.extend_from_slice(&160_000_000u64.to_le_bytes());

        let meta = parse_gguf_reader(&mut Cursor::new(buf)).expect("parse GGUF");
        let cfg = meta.transformer_config().expect("transformer config");
        assert_eq!(cfg.rope_style, RopeStyle::QwenNeoXHalf);
        assert_eq!(cfg.n_layers, 28);
        assert_eq!(cfg.n_heads, 12);
        assert_eq!(cfg.n_kv_heads, 2);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.embed_dim, 1536);
        assert_eq!(cfg.ffn_dim, 8960);
        assert_eq!(cfg.vocab_size, 151_936);
        assert!((cfg.rms_norm_eps - 1e-6).abs() < 1e-9);
        assert!((cfg.rope_freq_base - 1_000_000.0).abs() < 1e-3);
        assert!(cfg.tie_word_embeddings);
        assert_eq!(RopeStyle::from_arch("llama"), RopeStyle::LlamaInterleaved);
    }

    #[test]
    fn rejects_mmproj_clip_and_unsupported_architectures_fail_fast() {
        let mut mmproj = Vec::new();
        mmproj.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        mmproj.extend_from_slice(&3u32.to_le_bytes());
        mmproj.extend_from_slice(&1u64.to_le_bytes());
        mmproj.extend_from_slice(&5u64.to_le_bytes());
        push_str(&mut mmproj, "general.architecture");
        mmproj.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut mmproj, "clip");
        push_str(&mut mmproj, "general.type");
        mmproj.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut mmproj, "mmproj");
        push_str(&mut mmproj, "clip.has_vision_encoder");
        mmproj.extend_from_slice(&7u32.to_le_bytes());
        mmproj.push(1);
        push_str(&mut mmproj, "clip.projector_type");
        mmproj.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut mmproj, "qwen3vl_merger");
        push_str(&mut mmproj, "clip.vision.block_count");
        mmproj.extend_from_slice(&4u32.to_le_bytes());
        mmproj.extend_from_slice(&27u32.to_le_bytes());
        push_str(&mut mmproj, "v.blk.0.attn_q.weight");
        mmproj.extend_from_slice(&2u32.to_le_bytes());
        mmproj.extend_from_slice(&16u64.to_le_bytes());
        mmproj.extend_from_slice(&16u64.to_le_bytes());
        mmproj.extend_from_slice(&0u32.to_le_bytes());
        mmproj.extend_from_slice(&0u64.to_le_bytes());

        let meta = parse_gguf_reader(&mut Cursor::new(mmproj)).expect("parse clip mmproj");
        assert_eq!(
            meta.component_kind(),
            GgufComponentKind::MultimodalProjector
        );
        assert_eq!(meta.clip_projector_type.as_deref(), Some("qwen3vl_merger"));
        assert!(matches!(
            meta.transformer_config(),
            Err(GgufError::UnsupportedComponent { .. })
        ));

        let mut bad_arch = Vec::new();
        bad_arch.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        bad_arch.extend_from_slice(&3u32.to_le_bytes());
        bad_arch.extend_from_slice(&0u64.to_le_bytes());
        bad_arch.extend_from_slice(&4u64.to_le_bytes());
        push_str(&mut bad_arch, "general.architecture");
        bad_arch.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut bad_arch, "unsupported_future_arch");
        push_str(&mut bad_arch, "unsupported_future_arch.block_count");
        bad_arch.extend_from_slice(&4u32.to_le_bytes());
        bad_arch.extend_from_slice(&24u32.to_le_bytes());
        push_str(
            &mut bad_arch,
            "unsupported_future_arch.attention.head_count_kv",
        );
        bad_arch.extend_from_slice(&4u32.to_le_bytes());
        bad_arch.extend_from_slice(&8u32.to_le_bytes());
        push_str(
            &mut bad_arch,
            "unsupported_future_arch.attention.key_length",
        );
        bad_arch.extend_from_slice(&4u32.to_le_bytes());
        bad_arch.extend_from_slice(&128u32.to_le_bytes());

        let meta_bad =
            parse_gguf_reader(&mut Cursor::new(bad_arch)).expect("parse unsupported arch header");
        assert!(matches!(
            meta_bad.transformer_config(),
            Err(GgufError::UnsupportedArchitecture { .. })
        ));

        // External MTP GGUF with full metadata block_count=41 & token_embd.weight but only blk.40.nextn.*
        let mut ext_mtp = Vec::new();
        ext_mtp.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        ext_mtp.extend_from_slice(&3u32.to_le_bytes());
        ext_mtp.extend_from_slice(&2u64.to_le_bytes());
        ext_mtp.extend_from_slice(&4u64.to_le_bytes());
        push_str(&mut ext_mtp, "general.architecture");
        ext_mtp.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut ext_mtp, "qwen4exp");
        push_str(&mut ext_mtp, "qwen4exp.block_count");
        ext_mtp.extend_from_slice(&4u32.to_le_bytes());
        ext_mtp.extend_from_slice(&41u32.to_le_bytes());
        push_str(&mut ext_mtp, "qwen4exp.attention.head_count_kv");
        ext_mtp.extend_from_slice(&4u32.to_le_bytes());
        ext_mtp.extend_from_slice(&2u32.to_le_bytes());
        push_str(&mut ext_mtp, "qwen4exp.attention.key_length");
        ext_mtp.extend_from_slice(&4u32.to_le_bytes());
        ext_mtp.extend_from_slice(&256u32.to_le_bytes());
        push_str(&mut ext_mtp, "token_embd.weight");
        ext_mtp.extend_from_slice(&2u32.to_le_bytes());
        ext_mtp.extend_from_slice(&16u64.to_le_bytes());
        ext_mtp.extend_from_slice(&16u64.to_le_bytes());
        ext_mtp.extend_from_slice(&8u32.to_le_bytes());
        ext_mtp.extend_from_slice(&0u64.to_le_bytes());
        push_str(&mut ext_mtp, "blk.40.nextn.eh_proj.weight");
        ext_mtp.extend_from_slice(&2u32.to_le_bytes());
        ext_mtp.extend_from_slice(&32u64.to_le_bytes());
        ext_mtp.extend_from_slice(&16u64.to_le_bytes());
        ext_mtp.extend_from_slice(&8u32.to_le_bytes());
        ext_mtp.extend_from_slice(&4096u64.to_le_bytes());

        let meta_mtp = parse_gguf_reader(&mut Cursor::new(ext_mtp)).expect("parse external MTP");
        assert_eq!(
            meta_mtp.component_kind(),
            GgufComponentKind::ExternalMtpHead
        );
        assert!(matches!(
            meta_mtp.transformer_config(),
            Err(GgufError::UnsupportedComponent { .. })
        ));
    }

    #[test]
    fn truncated_huge_array_and_string_headers_fail_without_oom() {
        // Claims 15,000,000 f32 elements in tokenizer.ggml.scores but stops immediately.
        let mut trunc_arr = Vec::new();
        trunc_arr.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        trunc_arr.extend_from_slice(&3u32.to_le_bytes());
        trunc_arr.extend_from_slice(&0u64.to_le_bytes());
        trunc_arr.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut trunc_arr, "tokenizer.ggml.scores");
        trunc_arr.extend_from_slice(&9u32.to_le_bytes());
        trunc_arr.extend_from_slice(&6u32.to_le_bytes()); // F32
        trunc_arr.extend_from_slice(&15_000_000u64.to_le_bytes());
        let err = parse_gguf_tokenizer_reader(&mut Cursor::new(trunc_arr)).unwrap_err();
        assert!(matches!(err, GgufError::Io(_)));

        // Claims a 15 MiB string length on an empty stream: fails without pre-allocating 15 MiB.
        let mut trunc_str = Vec::new();
        trunc_str.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        trunc_str.extend_from_slice(&3u32.to_le_bytes());
        trunc_str.extend_from_slice(&0u64.to_le_bytes());
        trunc_str.extend_from_slice(&1u64.to_le_bytes());
        trunc_str.extend_from_slice(&(15 * 1024 * 1024u64).to_le_bytes());
        let err = parse_gguf_reader(&mut Cursor::new(trunc_str)).unwrap_err();
        assert!(matches!(err, GgufError::Io(_)));
    }

    #[test]
    fn parses_mistral3_yarn_temperature_scale_and_clip_silu() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&14u64.to_le_bytes());

        let put_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            push_str(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_str(b, v);
        };
        let put_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            push_str(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        let put_f32 = |b: &mut Vec<u8>, k: &str, v: f32| {
            push_str(b, k);
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };

        put_str(&mut buf, "general.architecture", "mistral3");
        put_u32(&mut buf, "mistral3.block_count", 26);
        put_u32(&mut buf, "mistral3.attention.head_count", 32);
        put_u32(&mut buf, "mistral3.attention.head_count_kv", 8);
        put_u32(&mut buf, "mistral3.attention.key_length", 128);
        put_u32(&mut buf, "mistral3.embedding_length", 3072);
        put_u32(&mut buf, "mistral3.feed_forward_length", 9216);
        put_u32(&mut buf, "mistral3.context_length", 262144);
        put_f32(&mut buf, "mistral3.rope.freq_base", 1_000_000.0);
        put_str(&mut buf, "mistral3.rope.scaling.type", "yarn");
        put_f32(&mut buf, "mistral3.rope.scaling.factor", 16.0);
        put_u32(
            &mut buf,
            "mistral3.rope.scaling.original_context_length",
            16384,
        );
        put_f32(&mut buf, "mistral3.rope.scaling.yarn_log_multiplier", 1.0);
        put_f32(&mut buf, "mistral3.attention.temperature_scale", 0.1);

        push_str(&mut buf, "token_embd.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&3072u64.to_le_bytes());
        buf.extend_from_slice(&131072u64.to_le_bytes());
        buf.extend_from_slice(&14u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        let meta = parse_gguf_reader(&mut Cursor::new(buf)).expect("parse mistral3");
        let cfg = meta.transformer_config().expect("resolve mistral3 config");
        assert_eq!(cfg.rope_style, RopeStyle::LlamaInterleaved);
        assert_eq!(cfg.attention_temp_floor_scale, 16384);
        assert!((cfg.attention_temp_scale - 0.1).abs() < 1e-6);
        let yarn = cfg.rope_yarn.expect("expected YaRN params");
        assert!((yarn.freq_scale - 1.0 / 16.0).abs() < 1e-6);
        assert_eq!(yarn.orig_ctx_len, 16384);
    }
}
