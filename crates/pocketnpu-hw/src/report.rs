//! Human-readable and validated JSON formatters for `HardwareProfile`.

use std::fmt::Write;

use crate::HardwareProfile;

/// Format a `HardwareProfile` as a readable diagnostic report.
pub fn format_text(p: &HardwareProfile) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "=== PocketNPU Hardware Intelligence Report ===");
    let _ = writeln!(
        out,
        "System: {} / {} | Kernel: {} | EUID: {} | SELinux: {}",
        p.system.os,
        p.system.arch,
        p.system.kernel_release.as_deref().unwrap_or("n/a"),
        p.system
            .euid
            .map(|u| u.to_string())
            .unwrap_or_else(|| "n/a".to_string()),
        p.system.selinux_mode.as_deref().unwrap_or("n/a"),
    );

    if p.system.device_model.is_some() || p.system.soc_model.is_some() {
        let _ = writeln!(
            out,
            "Device: model={} | soc={} | platform={} | Android {} (SDK {})",
            p.system.device_model.as_deref().unwrap_or("unknown"),
            p.system.soc_model.as_deref().unwrap_or("unknown"),
            p.system.board_platform.as_deref().unwrap_or("unknown"),
            p.system.android_release.as_deref().unwrap_or("?"),
            p.system.android_sdk.as_deref().unwrap_or("?"),
        );
    }

    let _ = writeln!(
        out,
        "\nCPU: {} logical cores across {} cluster(s){}",
        p.cpu.logical_cores,
        p.cpu.clusters.len(),
        p.cpu
            .brand
            .as_ref()
            .map(|b| format!(" ({b})"))
            .unwrap_or_default()
    );
    let _ = writeln!(
        out,
        "  ARM ISA : neon={} fp16={} dotprod={} i8mm={} bf16={} sve={} atomics={} rdm={}",
        p.cpu.isa.neon,
        p.cpu.isa.fp16,
        p.cpu.isa.dotprod,
        p.cpu.isa.i8mm,
        p.cpu.isa.bf16,
        p.cpu.isa.sve,
        p.cpu.isa.atomics,
        p.cpu.isa.rdm,
    );
    if p.cpu.arch == "x86_64" || p.cpu.arch == "x86" || p.cpu.x86.avx2 {
        let _ = writeln!(
            out,
            "  x86 ISA : sse42={} avx2={} fma={} f16c={} avx512f={} avx512vnni={}",
            p.cpu.x86.sse42,
            p.cpu.x86.avx2,
            p.cpu.x86.fma,
            p.cpu.x86.f16c,
            p.cpu.x86.avx512f,
            p.cpu.x86.avx512vnni,
        );
    }
    if p.cpu.arch.starts_with("riscv") || p.cpu.riscv.rvv {
        let _ = writeln!(
            out,
            "  RISC-V  : rvv={} zba={} zbb={}",
            p.cpu.riscv.rvv, p.cpu.riscv.zba, p.cpu.riscv.zbb,
        );
    }
    for c in &p.cpu.clusters {
        let _ = writeln!(
            out,
            "  Cluster {} [{}]: {} cores {:?} | cap={} | max_freq={} MHz",
            c.cluster_id,
            c.role.as_str(),
            c.microarch,
            c.core_ids,
            c.capacity_per_core
                .map(|v| v.to_string())
                .unwrap_or_else(|| "?".to_string()),
            c.max_freq_khz
                .map(|k| format!("{:.0}", k as f64 / 1000.0))
                .unwrap_or_else(|| "?".to_string()),
        );
    }

    let _ = writeln!(
        out,
        "\nMemory: total={:.2} GiB | available={:.2} GiB | cached={:.2} GiB | safe_model_budget={:.2} GiB",
        kib_to_gib(p.memory.total_kib),
        kib_to_gib(p.memory.available_kib),
        kib_to_gib(p.memory.cached_kib),
        kib_to_gib(p.memory.safe_model_budget_kib),
    );
    for s in &p.memory.swaps {
        let _ = writeln!(
            out,
            "  Swap: {} ({}) size={:.2} GiB used={:.2} GiB zram={}",
            s.path,
            s.kind,
            kib_to_gib(s.size_kib),
            kib_to_gib(s.used_kib),
            s.is_zram,
        );
    }

    if !p.storage.is_empty() {
        let _ = writeln!(out, "\nStorage:");
        for st in &p.storage {
            let _ = writeln!(
                out,
                "  {} -> mount={} fs={} avail={:.2} GiB / total={:.2} GiB removable={}",
                st.path,
                st.mount_point,
                st.filesystem,
                kib_to_gib(st.available_kib),
                kib_to_gib(st.total_kib),
                st.is_removable_hint,
            );
        }
    }
    if !p.usb_otg_mounts.is_empty() {
        let _ = writeln!(out, "  USB/OTG mounts: {:?}", p.usb_otg_mounts);
    }

    let _ = writeln!(
        out,
        "\nThermal: sysfs_accessible={} ({} zones) | ndk_status={} | ndk_headroom_10s={}",
        p.thermal.sysfs_accessible,
        p.thermal.zones.len(),
        p.thermal
            .ndk_thermal_status
            .as_ref()
            .map(|s| s.as_str())
            .unwrap_or("n/a"),
        p.thermal
            .ndk_headroom_10s
            .map(|h| format!("{:.2}", h))
            .unwrap_or_else(|| "n/a".to_string()),
    );
    for z in p.thermal.zones.iter().take(5) {
        let _ = writeln!(
            out,
            "  {} ({}) = {:.1} C",
            z.name,
            z.zone_type,
            z.temp_millicelsius as f64 / 1000.0
        );
    }

    let _ = writeln!(
        out,
        "\nAccelerators: vulkan={} (instance={}) | opencl={} ({}) | cuda={} | rocm={} | metal={} | openvino={} | dsp_rpc={} | qnn_dsp={} | qnn_htp={}",
        p.accel.vulkan_available,
        p.accel
            .vulkan_instance_api_version
            .as_deref()
            .unwrap_or("unavailable"),
        p.accel.opencl_available,
        p.accel
            .opencl_device_name
            .as_deref()
            .unwrap_or("unavailable"),
        p.accel.cuda_available,
        p.accel.rocm_available,
        p.accel.metal_available,
        p.accel.openvino_available,
        p.accel.dsp_rpc_loadable,
        p.accel.qnn_dsp_loadable,
        p.accel.qnn_htp_loadable,
    );
    if let Some(vk) = &p.accel.vulkan_device {
        let _ = writeln!(
            out,
            "  Vulkan device: {} | device_api={}.{}.{} | max_wg_invoc={} | subgroup={} | fp16_int8={} | compute_queue={} | prefill_capable={}",
            vk.device_name,
            vk.api_version.0,
            vk.api_version.1,
            vk.api_version.2,
            vk.max_compute_workgroup_invocations,
            vk.subgroup_size,
            vk.float16_int8_support,
            vk.compute_queue_family,
            vk.prefill_eligible,
        );
    }
    if let Some(cl_ver) = &p.accel.opencl_version {
        let _ = writeln!(
            out,
            "  OpenCL: {} | fp16={}",
            cl_ver, p.accel.opencl_fp16_support
        );
    }
    if let Some(hint) = &p.accel.hexagon_version_hint {
        let _ = writeln!(out, "  Hexagon hint: {}", hint);
    }
    for node in &p.accel.device_nodes {
        let _ = writeln!(
            out,
            "  node {}: exists={} r={} w={}",
            node.path, node.exists, node.readable, node.writable
        );
    }
    for lib in &p.accel.libraries {
        let _ = writeln!(
            out,
            "  lib {}: dlopen={} public_list={} detail={}",
            lib.name,
            lib.dlopen_ok,
            lib.in_public_libraries,
            lib.detail.as_deref().unwrap_or("-")
        );
    }

    out
}

/// Serialize a `HardwareProfile` to deterministic pretty-printed JSON.
pub fn to_json(p: &HardwareProfile) -> String {
    match serde_json::to_string_pretty(p) {
        Ok(mut s) => {
            s.push('\n');
            s
        }
        Err(e) => format!("{{\"error\": {:?}}}\n", e.to_string()),
    }
}

fn kib_to_gib(kib: u64) -> f64 {
    kib as f64 / (1024.0 * 1024.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_report_round_trips_and_includes_all_sections() {
        // NOTE: sensor and device-node values are empty on non-unix hosts.
        let profile = HardwareProfile::collect();
        let json_str = to_json(&profile);
        let parsed: serde_json::Value =
            serde_json::from_str(&json_str).expect("to_json must emit valid JSON");
        assert!(parsed.get("system").is_some());
        assert!(parsed.get("cpu").and_then(|c| c.get("cores")).is_some());
        assert!(parsed.get("memory").and_then(|m| m.get("swaps")).is_some());
        assert!(parsed.get("storage").is_some());
        assert!(parsed.get("usb_otg_mounts").is_some());
        assert!(parsed.get("thermal").is_some());
        assert!(parsed.get("accel").is_some());
    }
}
