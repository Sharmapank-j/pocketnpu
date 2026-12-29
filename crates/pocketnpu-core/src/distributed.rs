//! Heterogeneous & Distributed Inference Execution Coordinator.
//!
//! Coordinates optional multi-device or accelerator workers (CPU+GPU, PipelineParallel,
//! ExpertParallel, LayerOffload) based on real link bandwidth, RTT latency, memory headroom,
//! and compute benefit — automatically falling back to `StandaloneLocal` whenever remote
//! synchronization cost would degrade token latency.

use serde::Serialize;

use crate::backend::{BackendKind, BackendRegistry};
use crate::storage_provider::StorageTier;

/// Storage-tier placement plan for hybrid VRAM + host RAM + internal flash 35B-class MoE execution.
#[derive(Debug, Clone, Serialize)]
pub struct HybridMoeTierPlan {
    pub vram_budget_mib: usize,
    pub vram_assigned_mib: usize,
    pub vram_pinned: Vec<String>,
    pub host_ram_cache_budget_mib: usize,
    pub host_ram_cache_assigned_mib: usize,
    pub cold_backing_tier: StorageTier,
    pub cold_store_mib: usize,
    pub ple_table_mib: usize,
    pub total_routed_experts_mib: usize,
    pub notes: String,
}

#[derive(Debug, Clone, Copy)]
pub struct HybridMoeTierRequest {
    pub vram_total_mib: usize,
    pub vram_free_mib: usize,
    pub host_ram_free_mib: usize,
    pub dense_trunk_mib: usize,
    pub attention_and_router_mib: usize,
    pub kv_cache_mib: usize,
    pub shared_experts_mib: usize,
    pub routed_experts_mib: usize,
    pub ple_table_mib: usize,
    pub cold_backing_tier: StorageTier,
}

/// Plans hybrid 35B-class MoE placement across VRAM (dense/attention/KV/router/shared <= 5.0 GiB on
/// 6 GB GPUs), host DDR5 (`ExpertCachePool` <= ~10 GiB), and internal flash (`PNPUEXP1` / PLE).
/// Strictly rejects `StorageTier::ExternalRemovable` (USB pendrives / SD cards) for live streaming.
pub fn plan_hybrid_moe_tiers(req: HybridMoeTierRequest) -> Result<HybridMoeTierPlan, String> {
    if req.cold_backing_tier == StorageTier::ExternalRemovable {
        return Err(
            "Live MoE expert or PLE streaming from ExternalRemovable storage (USB/SD) is forbidden; stage .pnpu-exp and PLE shards onto InternalFlash (NVMe/UFS)".to_string(),
        );
    }
    if req.cold_backing_tier != StorageTier::InternalFlash {
        return Err(format!(
            "Cold live streaming tier {:?} is unsupported; stage shards on InternalFlash",
            req.cold_backing_tier
        ));
    }

    // Reserve headroom for driver/OS on 6 GB laptop GPUs (target <= 5,120 MiB VRAM budget).
    let vram_ceiling = if req.vram_total_mib <= 6_144 {
        5_120
    } else {
        req.vram_total_mib.saturating_sub(1_024)
    };
    let vram_budget_mib = req.vram_free_mib.min(vram_ceiling);

    // Reserve ~4 GiB host RAM for OS + runtime working sets; cap ExpertCachePool at 10,240 MiB.
    let host_ram_cache_budget_mib = req.host_ram_free_mib.saturating_sub(2_048).min(10_240);

    let mut vram_assigned_mib = 0usize;
    let mut vram_pinned = Vec::new();
    let mut spilled_to_ram_mib = 0usize;

    for (label, mib) in [
        ("attention_and_router", req.attention_and_router_mib),
        ("kv_cache", req.kv_cache_mib),
        ("shared_experts", req.shared_experts_mib),
        ("dense_trunk", req.dense_trunk_mib),
    ] {
        if mib == 0 {
            continue;
        }
        if vram_assigned_mib.saturating_add(mib) <= vram_budget_mib {
            vram_assigned_mib += mib;
            vram_pinned.push(format!("{label} ({mib} MiB)"));
        } else {
            spilled_to_ram_mib = spilled_to_ram_mib.saturating_add(mib);
        }
    }

    let ram_for_experts = host_ram_cache_budget_mib.saturating_sub(spilled_to_ram_mib);
    let host_ram_cache_assigned_mib = req.routed_experts_mib.min(ram_for_experts);
    let cold_experts_mib = req
        .routed_experts_mib
        .saturating_sub(host_ram_cache_assigned_mib);
    let cold_store_mib = cold_experts_mib.saturating_add(req.ple_table_mib);

    let notes = if spilled_to_ram_mib > 0 {
        format!(
            "Spilled {spilled_to_ram_mib} MiB of dense/shared weights into host RAM; {cold_experts_mib} MiB cold experts + {} MiB PLE stream from InternalFlash",
            req.ple_table_mib
        )
    } else {
        format!(
            "Pinned {vram_assigned_mib}/{vram_budget_mib} MiB on VRAM; {host_ram_cache_assigned_mib}/{host_ram_cache_budget_mib} MiB warm experts in host RAM; {cold_experts_mib} MiB cold experts + {} MiB PLE on InternalFlash",
            req.ple_table_mib
        )
    };

    Ok(HybridMoeTierPlan {
        vram_budget_mib,
        vram_assigned_mib,
        vram_pinned,
        host_ram_cache_budget_mib,
        host_ram_cache_assigned_mib,
        cold_backing_tier: req.cold_backing_tier,
        cold_store_mib,
        ple_table_mib: req.ple_table_mib,
        total_routed_experts_mib: req.routed_experts_mib,
        notes,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PartitionStrategy {
    StandaloneLocal,
    CpuPlusAccelerator,
    PipelineParallel,
    ExpertParallel,
    LayerOffload,
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkerDescriptor {
    pub worker_id: String,
    pub endpoint: Option<String>,
    pub backend: BackendKind,
    pub free_ram_mb: usize,
    pub vram_mb: usize,
    pub est_compute_gops: f64,
    pub link_bandwidth_mb_s: f64,
    pub round_trip_ms: f64,
    pub available: bool,
    pub metered_cost_per_gb: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct LayerAssignment {
    pub worker_id: String,
    pub backend: BackendKind,
    pub layer_start: usize,
    pub layer_end: usize,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DistributedExecutionPlan {
    pub strategy: PartitionStrategy,
    pub distributed_enabled: bool,
    pub estimated_sync_overhead_ms_per_token: f64,
    pub assignments: Vec<LayerAssignment>,
    pub fallback_reason: Option<String>,
}

/// Evaluates whether multi-device / heterogeneous offloading provides genuine net benefit.
pub fn schedule_distributed_execution(
    total_layers: usize,
    activation_bytes_per_token: usize,
    local_free_ram_mb: usize,
    local_est_gops: f64,
    registry: &BackendRegistry,
    workers: &[WorkerDescriptor],
    max_metered_cost_per_gb: f64,
) -> DistributedExecutionPlan {
    let vk_active = registry
        .get(BackendKind::VulkanCompute)
        .is_some_and(|b| b.active_by_default);

    let eligible_remote: Vec<&WorkerDescriptor> = workers
        .iter()
        .filter(|w| {
            w.available
                && w.free_ram_mb >= 512
                && w.metered_cost_per_gb <= max_metered_cost_per_gb
                && w.link_bandwidth_mb_s >= 20.0
                && w.round_trip_ms <= 25.0
        })
        .collect();

    if eligible_remote.is_empty() {
        let strategy = if vk_active {
            PartitionStrategy::CpuPlusAccelerator
        } else {
            PartitionStrategy::StandaloneLocal
        };
        let reason = if workers.is_empty() {
            "No remote workers configured; running standalone on verified local compute".to_string()
        } else {
            "Remote workers excluded by bandwidth (<20 MB/s), RTT (>25 ms), or cost policy; fell back to local execution".to_string()
        };
        return DistributedExecutionPlan {
            strategy,
            distributed_enabled: false,
            estimated_sync_overhead_ms_per_token: 0.0,
            assignments: vec![LayerAssignment {
                worker_id: "local-host".to_string(),
                backend: registry.active_cpu_backend,
                layer_start: 0,
                layer_end: total_layers,
                reason: reason.clone(),
            }],
            fallback_reason: Some(reason),
        };
    }

    // Calculate transfer + RTT cost per pipeline hop across cluster boundary.
    let best_worker = eligible_remote
        .iter()
        .max_by(|a, b| a.est_compute_gops.total_cmp(&b.est_compute_gops))
        .unwrap();

    let xfer_ms = ((activation_bytes_per_token as f64)
        / (best_worker.link_bandwidth_mb_s * 1_000_000.0))
        * 1000.0;
    let sync_ms = best_worker.round_trip_ms + xfer_ms;

    // Require clear compute or memory justification (model spills RAM OR remote is >2x faster with low sync).
    let justify_distributed = (best_worker.est_compute_gops > local_est_gops * 2.0
        && sync_ms < 8.0)
        || (local_free_ram_mb < 1536 && best_worker.free_ram_mb >= 4096);

    if !justify_distributed {
        let reason = format!(
            "Disabled remote pipeline offload to '{}' (sync={:.2} ms/tok outweighs {:.1} -> {:.1} GOPS gain)",
            best_worker.worker_id, sync_ms, local_est_gops, best_worker.est_compute_gops
        );
        return DistributedExecutionPlan {
            strategy: PartitionStrategy::StandaloneLocal,
            distributed_enabled: false,
            estimated_sync_overhead_ms_per_token: sync_ms,
            assignments: vec![LayerAssignment {
                worker_id: "local-host".to_string(),
                backend: registry.active_cpu_backend,
                layer_start: 0,
                layer_end: total_layers,
                reason: reason.clone(),
            }],
            fallback_reason: Some(reason),
        };
    }

    let split_layer = (total_layers / 3).max(1).min(total_layers);
    DistributedExecutionPlan {
        strategy: PartitionStrategy::PipelineParallel,
        distributed_enabled: true,
        estimated_sync_overhead_ms_per_token: sync_ms,
        assignments: vec![
            LayerAssignment {
                worker_id: "local-host".to_string(),
                backend: registry.active_cpu_backend,
                layer_start: 0,
                layer_end: split_layer,
                reason: "Local trunk prefix".to_string(),
            },
            LayerAssignment {
                worker_id: best_worker.worker_id.clone(),
                backend: best_worker.backend,
                layer_start: split_layer,
                layer_end: total_layers,
                reason: format!(
                    "Pipeline offload ({:.0} MB/s link, {:.1} ms RTT)",
                    best_worker.link_bandwidth_mb_s, best_worker.round_trip_ms
                ),
            },
        ],
        fallback_reason: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pocketnpu_hw::HardwareProfile;

    #[test]
    fn falls_back_to_standalone_when_network_latency_outweighs_compute() {
        let hw = HardwareProfile::collect();
        let reg = BackendRegistry::discover(&hw);
        let slow_peer = WorkerDescriptor {
            worker_id: "wan-node".into(),
            endpoint: Some("http://10.0.0.5:8080".into()),
            backend: BackendKind::Distributed,
            free_ram_mb: 16384,
            vram_mb: 0,
            est_compute_gops: 120.0,
            link_bandwidth_mb_s: 15.0,
            round_trip_ms: 40.0,
            available: true,
            metered_cost_per_gb: 0.0,
        };
        let plan = schedule_distributed_execution(40, 8192, 3000, 40.0, &reg, &[slow_peer], 0.0);
        assert!(!plan.distributed_enabled);
        assert!(plan.fallback_reason.is_some());

        let fast_lan_peer = WorkerDescriptor {
            worker_id: "lan-workstation".into(),
            endpoint: Some("http://192.168.1.50:8080".into()),
            backend: BackendKind::Cuda,
            free_ram_mb: 32768,
            vram_mb: 24576,
            est_compute_gops: 8000.0,
            link_bandwidth_mb_s: 900.0,
            round_trip_ms: 1.5,
            available: true,
            metered_cost_per_gb: 0.0,
        };
        let lan_plan =
            schedule_distributed_execution(40, 8192, 3000, 40.0, &reg, &[fast_lan_peer], 0.0);
        assert!(lan_plan.distributed_enabled);
        assert_eq!(lan_plan.strategy, PartitionStrategy::PipelineParallel);
        assert_eq!(lan_plan.assignments.len(), 2);
    }

    #[test]
    fn hybrid_moe_tier_planner_pins_vram_ram_nvme_and_rejects_external_removable() {
        let ok = plan_hybrid_moe_tiers(HybridMoeTierRequest {
            vram_total_mib: 6_144,
            vram_free_mib: 5_600,
            host_ram_free_mib: 12_288,
            dense_trunk_mib: 2_100,
            attention_and_router_mib: 900,
            kv_cache_mib: 512,
            shared_experts_mib: 768,
            routed_experts_mib: 18_432,
            ple_table_mib: 11_264,
            cold_backing_tier: StorageTier::InternalFlash,
        })
        .unwrap();
        assert_eq!(ok.vram_budget_mib, 5_120);
        assert_eq!(ok.vram_assigned_mib, 4_280);
        assert!(ok.vram_assigned_mib <= 5_120);
        assert_eq!(ok.host_ram_cache_assigned_mib, 10_240);
        assert_eq!(ok.cold_backing_tier, StorageTier::InternalFlash);
        assert_eq!(ok.cold_store_mib, 8_192 + 11_264);

        let err = plan_hybrid_moe_tiers(HybridMoeTierRequest {
            vram_total_mib: 6_144,
            vram_free_mib: 5_600,
            host_ram_free_mib: 12_288,
            dense_trunk_mib: 2_100,
            attention_and_router_mib: 900,
            kv_cache_mib: 512,
            shared_experts_mib: 768,
            routed_experts_mib: 18_432,
            ple_table_mib: 11_264,
            cold_backing_tier: StorageTier::ExternalRemovable,
        })
        .unwrap_err();
        assert!(err.contains("ExternalRemovable"));
    }
}
