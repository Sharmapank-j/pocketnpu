//! Lightweight Computational Graph IR & Execution Topology Planner.
//!
//! Captures explicit op graphs for Dense LLM, Hybrid Linear-Attn + QSA + 256-Expert MoE,
//! Phased ViT Encoders, and Embedding extraction without adding per-token allocation overhead.

use serde::Serialize;

use crate::backend::BackendKind;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphOpKind {
    EmbedLookup,
    RmsNorm,
    MatMulQuant,
    FullAttention,
    LinearGatedDeltaNet,
    HcMix,
    MoeRouteAndEval,
    EngramPleLookup,
    VisionVitBlock,
    MtpDraftVerify,
    LogitsHead,
    EmbeddingPool,
}

#[derive(Debug, Clone, Serialize)]
pub struct GraphNode {
    pub id: usize,
    pub layer_idx: Option<usize>,
    pub op: GraphOpKind,
    pub label: String,
    pub backend: BackendKind,
    pub streamed_out_of_core: bool,
    pub est_flops: u64,
    pub est_storage_read_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ComputeGraph {
    pub arch: String,
    pub n_layers: usize,
    pub out_of_core: bool,
    pub nodes: Vec<GraphNode>,
}

impl ComputeGraph {
    /// Construct an inspectable dense Transformer graph plan.
    pub fn plan_dense(
        arch: impl Into<String>,
        n_layers: usize,
        embed_dim: usize,
        ffn_dim: usize,
        primary_backend: BackendKind,
        prefill_backend: BackendKind,
    ) -> Self {
        let mut nodes = Vec::new();
        let mut id = 0usize;
        nodes.push(GraphNode {
            id,
            layer_idx: None,
            op: GraphOpKind::EmbedLookup,
            label: "token_embd".to_string(),
            backend: primary_backend,
            streamed_out_of_core: false,
            est_flops: embed_dim as u64,
            est_storage_read_bytes: 0,
        });
        id += 1;

        for l in 0..n_layers {
            nodes.push(GraphNode {
                id,
                layer_idx: Some(l),
                op: GraphOpKind::FullAttention,
                label: format!("blk.{l}.attn"),
                backend: prefill_backend,
                streamed_out_of_core: false,
                est_flops: (4 * embed_dim * embed_dim) as u64,
                est_storage_read_bytes: 0,
            });
            id += 1;
            nodes.push(GraphNode {
                id,
                layer_idx: Some(l),
                op: GraphOpKind::MatMulQuant,
                label: format!("blk.{l}.ffn"),
                backend: prefill_backend,
                streamed_out_of_core: false,
                est_flops: (3 * 2 * embed_dim * ffn_dim) as u64,
                est_storage_read_bytes: 0,
            });
            id += 1;
        }
        nodes.push(GraphNode {
            id,
            layer_idx: None,
            op: GraphOpKind::LogitsHead,
            label: "output.weight".to_string(),
            backend: primary_backend,
            streamed_out_of_core: false,
            est_flops: (embed_dim * 32_000) as u64,
            est_storage_read_bytes: 0,
        });
        Self {
            arch: arch.into(),
            n_layers,
            out_of_core: false,
            nodes,
        }
    }

    /// Construct an inspectable Hybrid Linear-Attention + Full-QSA + 256-Expert MoE graph plan.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_hybrid_moe(
        arch: impl Into<String>,
        n_layers: usize,
        embed_dim: usize,
        expert_ffn_dim: usize,
        n_expert_used: usize,
        recurrent_layers: &[bool],
        ple_layers: &[usize],
        cpu_backend: BackendKind,
    ) -> Self {
        let mut nodes = Vec::new();
        let mut id = 0usize;
        nodes.push(GraphNode {
            id,
            layer_idx: None,
            op: GraphOpKind::EmbedLookup,
            label: "token_embd (pread out-of-core)".to_string(),
            backend: cpu_backend,
            streamed_out_of_core: true,
            est_flops: embed_dim as u64,
            est_storage_read_bytes: (embed_dim * 2) as u64,
        });
        id += 1;

        for l in 0..n_layers {
            if ple_layers.contains(&l) {
                nodes.push(GraphNode {
                    id,
                    layer_idx: Some(l),
                    op: GraphOpKind::EngramPleLookup,
                    label: format!("blk.{l}.engram_ple"),
                    backend: cpu_backend,
                    streamed_out_of_core: true,
                    est_flops: (4 * embed_dim) as u64,
                    est_storage_read_bytes: 16 * 1024,
                });
                id += 1;
            }
            let is_rec = recurrent_layers.get(l).copied().unwrap_or(false);
            nodes.push(GraphNode {
                id,
                layer_idx: Some(l),
                op: if is_rec {
                    GraphOpKind::LinearGatedDeltaNet
                } else {
                    GraphOpKind::FullAttention
                },
                label: if is_rec {
                    format!("blk.{l}.linear_attn_ssm")
                } else {
                    format!("blk.{l}.full_qsa_attn")
                },
                backend: cpu_backend,
                streamed_out_of_core: false,
                est_flops: (4 * embed_dim * embed_dim) as u64,
                est_storage_read_bytes: 0,
            });
            id += 1;

            nodes.push(GraphNode {
                id,
                layer_idx: Some(l),
                op: GraphOpKind::MoeRouteAndEval,
                label: format!("blk.{l}.moe_top{n_expert_used}"),
                backend: cpu_backend,
                streamed_out_of_core: true,
                est_flops: (n_expert_used * 6 * embed_dim * expert_ffn_dim) as u64,
                est_storage_read_bytes: (n_expert_used * 3 * embed_dim * expert_ffn_dim / 2) as u64,
            });
            id += 1;
        }

        nodes.push(GraphNode {
            id,
            layer_idx: None,
            op: GraphOpKind::LogitsHead,
            label: "output.weight".to_string(),
            backend: cpu_backend,
            streamed_out_of_core: false,
            est_flops: (embed_dim * 248_320) as u64,
            est_storage_read_bytes: 0,
        });

        Self {
            arch: arch.into(),
            n_layers,
            out_of_core: true,
            nodes,
        }
    }

    pub fn streamed_node_count(&self) -> usize {
        self.nodes.iter().filter(|n| n.streamed_out_of_core).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_dense_and_hybrid_moe_execution_graphs() {
        let dense = ComputeGraph::plan_dense(
            "qwen2",
            2,
            896,
            4864,
            BackendKind::CpuX86Avx2,
            BackendKind::VulkanCompute,
        );
        assert_eq!(dense.nodes.len(), 6);
        assert_eq!(dense.streamed_node_count(), 0);

        let hybrid = ComputeGraph::plan_hybrid_moe(
            "qwen4exp",
            4,
            2048,
            512,
            8,
            &[true, true, true, false],
            &[2],
            BackendKind::CpuArmDotProd,
        );
        assert!(!hybrid.nodes.is_empty());
        assert_eq!(hybrid.streamed_node_count(), 6);
    }
}
