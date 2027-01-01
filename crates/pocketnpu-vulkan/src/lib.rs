//! Phase 7 (`Post-v1.0`) Vulkan 1.1 GPU Compute Backend (`pocketnpu-vulkan`).
//!
//! Dynamically loads the platform Vulkan ICD (`libvulkan.so` on Android, `libvulkan.so.1` on
//! Linux, `vulkan-1.dll` on Windows), compiles zero-dependency SPIR-V compute shaders
//! (`gemm_f32`, `gemm_q8_0`, `rmsnorm`), executes live GPU kernels, verifies numerical parity
//! against `pocketnpu-core` CPU kernels, and calibrates per-subgraph CPU-vs-Vulkan crossover.

pub mod ffi;
pub mod offload;
pub mod opencl;

pub use offload::PrefillOffload;

use std::collections::HashMap;
use std::os::raw::{c_char, c_void};
use std::time::Instant;

use ffi::*;
use pocketnpu_core::bench::f32_dot_row;
use pocketnpu_core::kernels::{
    compute_parity_stats, quantize_row_to_gguf_q4_0, quantize_row_to_gguf_q4_k,
    quantize_row_to_gguf_q5_k, quantize_row_to_gguf_q6_k, quantize_row_to_gguf_q8_0,
    quantized_gemm,
};
use pocketnpu_core::ops::rmsnorm_into;
use pocketnpu_core::pool::ClusterPool;
use pocketnpu_core::quant::QuantType;
use pocketnpu_core::scheduler::ClusterExecutionPlan;
use pocketnpu_core::transformer::{GemmProjection, PrefillGemmBackend};
use pocketnpu_hw::HardwareProfile;
use serde::Serialize;

const SPIRV_GEMM_F32: &[u8] = include_bytes!("../shaders/gemm_f32.spv");
const SPIRV_GEMM_Q8_0: &[u8] = include_bytes!("../shaders/gemm_q8_0.spv");
const SPIRV_RMSNORM: &[u8] = include_bytes!("../shaders/rmsnorm.spv");
const SPIRV_GEMV_Q8_0_DP4A: &[u8] = include_bytes!("../shaders/gemv_q8_0_dp4a.spv");
const SPIRV_GEMM_Q4_0_DP4A: &[u8] = include_bytes!("../shaders/gemm_q4_0_dp4a.spv");
const SPIRV_GEMM_Q4_K_DP4A: &[u8] = include_bytes!("../shaders/gemm_q4_k_dp4a.spv");
const SPIRV_GEMM_Q5_K_DP4A: &[u8] = include_bytes!("../shaders/gemm_q5_k_dp4a.spv");
const SPIRV_GEMM_Q6_K_DP4A: &[u8] = include_bytes!("../shaders/gemm_q6_k_dp4a.spv");
const SPIRV_QUANT_A_Q8_K: &[u8] = include_bytes!("../shaders/quant_a_q8_k.spv");

const DP4A_TILE_M: u32 = 8;
const DP4A_TILE_N: u32 = 32;
const K_QUANT_TILE_M: u32 = 16;
const K_QUANT_AQ_UINTS_PER_BLOCK: usize = 76;
const PIPELINE_COUNT: usize = 9;
const MAX_GROUP_SLOTS: usize = 3;

/// GPU weight cache retention strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CachePolicy {
    /// Pin weights up to VRAM budget and stream overflow through one reusable buffer slot.
    /// Prevents 0%-hit cyclic thrashing on chunked prefill and multi-turn dense/hybrid runs.
    PinFirst,
    /// Evict least-recently-used individual tensors when budget is exceeded.
    Lru,
}

impl CachePolicy {
    pub fn from_env() -> Self {
        match std::env::var("POCKETNPU_VK_CACHE_POLICY")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("lru") => Self::Lru,
            _ => Self::PinFirst,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PinFirst => "pin",
            Self::Lru => "lru",
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmPushConstants {
    m: u32,
    n: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormPushConstants {
    m: u32,
    k: u32,
    eps: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PipelineKind {
    GemmF32,
    GemmQ8_0,
    RmsNorm,
    GemvQ8_0Dp4a,
    GemmQ4_0Dp4a,
    GemmQ4KDp4a,
    GemmQ5KDp4a,
    GemmQ6KDp4a,
    QuantAQ8K,
}

impl PipelineKind {
    const fn index(self) -> usize {
        match self {
            PipelineKind::GemmF32 => 0,
            PipelineKind::GemmQ8_0 => 1,
            PipelineKind::RmsNorm => 2,
            PipelineKind::GemvQ8_0Dp4a => 3,
            PipelineKind::GemmQ4_0Dp4a => 4,
            PipelineKind::GemmQ4KDp4a => 5,
            PipelineKind::GemmQ5KDp4a => 6,
            PipelineKind::GemmQ6KDp4a => 7,
            PipelineKind::QuantAQ8K => 8,
        }
    }

    const fn uses_prequant_q8_k(self) -> bool {
        matches!(
            self,
            PipelineKind::GemmQ4KDp4a | PipelineKind::GemmQ5KDp4a | PipelineKind::GemmQ6KDp4a
        )
    }
}

#[derive(Clone, Copy)]
enum ChainedPush {
    Gemm(GemmPushConstants),
    RmsNorm(RmsNormPushConstants),
}

struct ChainedDispatch {
    kind: PipelineKind,
    b0: VkBuffer,
    b1: VkBuffer,
    b2: VkBuffer,
    push: ChainedPush,
    groups: [u32; 3],
}

type WeightCacheKey = (usize, usize, u64);

struct CachedWeight<V> {
    value: V,
    byte_len: usize,
    last_used: u64,
}

/// Bounded LRU weight cache keyed by tensor slice pointer, length, and FNV-1a signature.
/// Evicts the least-recently-used single tensor instead of clearing the entire cache.
struct LruWeightCache<V> {
    entries: HashMap<WeightCacheKey, CachedWeight<V>>,
    total_bytes: usize,
    max_bytes: usize,
    max_entries: usize,
    clock: u64,
    evictions: usize,
    hits: usize,
    misses: usize,
}

impl<V> LruWeightCache<V> {
    fn new(max_bytes: usize, max_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            total_bytes: 0,
            max_bytes: max_bytes.max(1),
            max_entries: max_entries.max(1),
            clock: 0,
            evictions: 0,
            hits: 0,
            misses: 0,
        }
    }

    fn bump_clock(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn get(&mut self, key: &WeightCacheKey) -> Option<&V> {
        if !self.entries.contains_key(key) {
            return None;
        }
        let stamp = self.bump_clock();
        self.hits += 1;
        let entry = self.entries.get_mut(key).expect("checked contains_key");
        entry.last_used = stamp;
        Some(&entry.value)
    }

    fn fits_single(&self, byte_len: usize) -> bool {
        byte_len <= self.max_bytes
    }

    fn can_insert_without_eviction(&self, byte_len: usize, reserve_bytes: usize) -> bool {
        self.entries.len() < self.max_entries
            && self
                .total_bytes
                .saturating_add(byte_len)
                .saturating_add(reserve_bytes)
                <= self.max_bytes
    }

    fn evict_to_fit_reserve<F>(&mut self, reserve_bytes: usize, mut is_protected: F) -> Vec<V>
    where
        F: FnMut(&V) -> bool,
    {
        let mut evicted = Vec::new();
        while !self.entries.is_empty()
            && self.total_bytes.saturating_add(reserve_bytes) > self.max_bytes
        {
            // Drop the newest (tail) entry so the earliest pinned prefix stays resident.
            let Some((&victim_key, _)) = self
                .entries
                .iter()
                .filter(|(_, entry)| !is_protected(&entry.value))
                .max_by_key(|(_, entry)| entry.last_used)
            else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim_key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.byte_len);
                self.evictions += 1;
                evicted.push(removed.value);
            }
        }
        evicted
    }

    #[cfg(test)]
    fn set_limits(&mut self, max_bytes: usize, max_entries: usize) -> Vec<V> {
        self.max_bytes = max_bytes.max(1);
        self.max_entries = max_entries.max(1);
        self.evict_until_within(0, false)
    }

    fn evict_until_within(&mut self, incoming_bytes: usize, make_room_for_new: bool) -> Vec<V> {
        let mut evicted = Vec::new();
        let entry_limit = if make_room_for_new {
            self.max_entries.saturating_sub(1)
        } else {
            self.max_entries
        };
        while !self.entries.is_empty()
            && (self.entries.len() > entry_limit
                || self.total_bytes.saturating_add(incoming_bytes) > self.max_bytes)
        {
            let Some((&victim_key, _)) =
                self.entries.iter().min_by_key(|(_, entry)| entry.last_used)
            else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim_key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.byte_len);
                self.evictions += 1;
                evicted.push(removed.value);
            }
        }
        evicted
    }

    /// Insert `value` of size `byte_len`, returning any displaced or LRU-evicted values
    /// so callers can invalidate GPU descriptor bindings before dropping handles.
    fn insert(&mut self, key: WeightCacheKey, byte_len: usize, value: V) -> Vec<V> {
        self.misses += 1;
        let mut displaced = Vec::new();
        if let Some(old) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(old.byte_len);
            displaced.push(old.value);
        }
        displaced.extend(self.evict_until_within(byte_len, true));
        let stamp = self.bump_clock();
        self.total_bytes = self.total_bytes.saturating_add(byte_len);
        self.entries.insert(
            key,
            CachedWeight {
                value,
                byte_len,
                last_used: stamp,
            },
        );
        displaced
    }

    fn clear(&mut self) -> Vec<V> {
        self.total_bytes = 0;
        self.entries.drain().map(|(_, e)| e.value).collect()
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    fn contains(&self, key: &WeightCacheKey) -> bool {
        self.entries.contains_key(key)
    }
}

struct ComputePipeline {
    shader_module: VkShaderModule,
    set_layout: VkDescriptorSetLayout,
    pipeline_layout: VkPipelineLayout,
    pipeline: VkPipeline,
}

struct GpuBuffer {
    device: VkDevice,
    dev_fns: DeviceFns,
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    byte_len: usize,
    mapped_ptr: *mut c_void,
}

// SAFETY: GpuBuffer is exclusively owned by `&mut VulkanContext`.
unsafe impl Send for GpuBuffer {}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        unsafe {
            if !self.mapped_ptr.is_null() && self.memory != VK_NULL_HANDLE {
                (self.dev_fns.unmap_memory)(self.device, self.memory);
                self.mapped_ptr = std::ptr::null_mut();
            }
            if self.buffer != VK_NULL_HANDLE {
                (self.dev_fns.destroy_buffer)(self.device, self.buffer, std::ptr::null());
            }
            if self.memory != VK_NULL_HANDLE {
                (self.dev_fns.free_memory)(self.device, self.memory, std::ptr::null());
            }
        }
    }
}

impl GpuBuffer {
    fn upload_bytes(&self, data: &[u8]) -> Result<(), String> {
        if data.len() > self.byte_len {
            return Err(format!(
                "Upload {} bytes exceeds GpuBuffer capacity {}",
                data.len(),
                self.byte_len
            ));
        }
        let tail_end = (data.len() + 4).min(self.byte_len);
        if !self.mapped_ptr.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    self.mapped_ptr as *mut u8,
                    data.len(),
                );
                if tail_end > data.len() {
                    std::ptr::write_bytes(
                        (self.mapped_ptr as *mut u8).add(data.len()),
                        0,
                        tail_end - data.len(),
                    );
                }
            }
            return Ok(());
        }
        let mut mapped: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            (self.dev_fns.map_memory)(self.device, self.memory, 0, tail_end as u64, 0, &mut mapped)
        };
        if rc != VK_SUCCESS || mapped.is_null() {
            return Err(format!("vkMapMemory (upload) failed with VkResult {rc}"));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), mapped as *mut u8, data.len());
            if tail_end > data.len() {
                std::ptr::write_bytes(
                    (mapped as *mut u8).add(data.len()),
                    0,
                    tail_end - data.len(),
                );
            }
            (self.dev_fns.unmap_memory)(self.device, self.memory);
        }
        Ok(())
    }

    fn upload_f32(&self, data: &[f32]) -> Result<(), String> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        self.upload_bytes(bytes)
    }

    fn download_f32(&self, count: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; count];
        self.download_into(&mut out)?;
        Ok(out)
    }

    fn download_into(&self, out: &mut [f32]) -> Result<(), String> {
        self.download_from_offset(0, out)
    }

    fn download_from_offset(&self, offset_bytes: usize, out: &mut [f32]) -> Result<(), String> {
        let byte_size = std::mem::size_of_val(out);
        let end = offset_bytes
            .checked_add(byte_size)
            .ok_or_else(|| "Download offset overflow".to_string())?;
        if end > self.byte_len {
            return Err(format!(
                "Download [{offset_bytes}..{end}) exceeds GpuBuffer capacity {}",
                self.byte_len
            ));
        }
        if !self.mapped_ptr.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (self.mapped_ptr as *const u8).add(offset_bytes),
                    out.as_mut_ptr() as *mut u8,
                    byte_size,
                );
            }
            return Ok(());
        }
        let mut mapped: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            (self.dev_fns.map_memory)(self.device, self.memory, 0, end as u64, 0, &mut mapped)
        };
        if rc != VK_SUCCESS || mapped.is_null() {
            return Err(format!("vkMapMemory (download) failed with VkResult {rc}"));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                (mapped as *const u8).add(offset_bytes),
                out.as_mut_ptr() as *mut u8,
                byte_size,
            );
            (self.dev_fns.unmap_memory)(self.device, self.memory);
        }
        Ok(())
    }
}

type DescriptorBindingKey = (VkBuffer, u64, VkBuffer, VkBuffer, u64);

/// Live Vulkan 1.1 compute device context with precompiled SPIR-V pipelines.
pub struct VulkanContext {
    inst: VkInstance,
    inst_fns: InstanceFns,
    device: VkDevice,
    dev_fns: DeviceFns,
    queue: VkQueue,
    mem_props: VkPhysicalDeviceMemoryProperties,
    command_pool: VkCommandPool,
    command_buffer: VkCommandBuffer,
    descriptor_pool: VkDescriptorPool,
    fence: VkFence,
    pipe_gemm_f32: ComputePipeline,
    pipe_gemm_q8_0: ComputePipeline,
    pipe_rmsnorm: ComputePipeline,
    pipe_gemv_q8_0_dp4a: Option<ComputePipeline>,
    pipe_gemm_q4_0_dp4a: Option<ComputePipeline>,
    pipe_gemm_q4_k_dp4a: Option<ComputePipeline>,
    pipe_gemm_q5_k_dp4a: Option<ComputePipeline>,
    pipe_gemm_q6_k_dp4a: Option<ComputePipeline>,
    pipe_quant_a_q8_k: Option<ComputePipeline>,
    desc_sets: [[VkDescriptorSet; MAX_GROUP_SLOTS]; PIPELINE_COUNT],
    last_bound: [[DescriptorBindingKey; MAX_GROUP_SLOTS]; PIPELINE_COUNT],
    scratch_a: Option<GpuBuffer>,
    scratch_aq: Option<GpuBuffer>,
    scratch_c: Option<GpuBuffer>,
    staging_upload: Option<GpuBuffer>,
    stream_slot: Option<GpuBuffer>,
    weight_cache: LruWeightCache<GpuBuffer>,
    min_ssbo_align: usize,
    cache_policy: CachePolicy,
    stream_misses: usize,
    stream_allocs: usize,
    pub device_name: String,
    pub device_type: String,
    pub api_version: String,
    pub vendor_id: u32,
    pub dp4a_supported: bool,
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        // Drop GPU buffers before destroying VkDevice.
        self.scratch_a = None;
        self.scratch_aq = None;
        self.scratch_c = None;
        self.staging_upload = None;
        self.stream_slot = None;
        let _ = self.weight_cache.clear();
        self.last_bound = [[(0, 0, 0, 0, 0); MAX_GROUP_SLOTS]; PIPELINE_COUNT];
        unsafe {
            for p in [
                Some(&self.pipe_gemm_f32),
                Some(&self.pipe_gemm_q8_0),
                Some(&self.pipe_rmsnorm),
                self.pipe_gemv_q8_0_dp4a.as_ref(),
                self.pipe_gemm_q4_0_dp4a.as_ref(),
                self.pipe_gemm_q4_k_dp4a.as_ref(),
                self.pipe_gemm_q5_k_dp4a.as_ref(),
                self.pipe_gemm_q6_k_dp4a.as_ref(),
                self.pipe_quant_a_q8_k.as_ref(),
            ]
            .into_iter()
            .flatten()
            {
                (self.dev_fns.destroy_pipeline)(self.device, p.pipeline, std::ptr::null());
                (self.dev_fns.destroy_pipeline_layout)(
                    self.device,
                    p.pipeline_layout,
                    std::ptr::null(),
                );
                (self.dev_fns.destroy_descriptor_set_layout)(
                    self.device,
                    p.set_layout,
                    std::ptr::null(),
                );
                (self.dev_fns.destroy_shader_module)(
                    self.device,
                    p.shader_module,
                    std::ptr::null(),
                );
            }
            if self.fence != VK_NULL_HANDLE {
                (self.dev_fns.destroy_fence)(self.device, self.fence, std::ptr::null());
            }
            if self.descriptor_pool != VK_NULL_HANDLE {
                (self.dev_fns.destroy_descriptor_pool)(
                    self.device,
                    self.descriptor_pool,
                    std::ptr::null(),
                );
            }
            if self.command_pool != VK_NULL_HANDLE {
                (self.dev_fns.destroy_command_pool)(
                    self.device,
                    self.command_pool,
                    std::ptr::null(),
                );
            }
            if !self.device.is_null() {
                (self.dev_fns.destroy_device)(self.device, std::ptr::null());
            }
            if !self.inst.is_null() {
                (self.inst_fns.destroy_instance)(self.inst, std::ptr::null());
            }
        }
    }
}

fn device_type_label_and_score(dev_type: u32) -> (&'static str, i32) {
    match dev_type {
        VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => ("DISCRETE_GPU", 1000),
        VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => ("INTEGRATED_GPU", 500),
        VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => ("VIRTUAL_GPU", 250),
        VK_PHYSICAL_DEVICE_TYPE_CPU => ("CPU", 100),
        _ => ("OTHER", 50),
    }
}

impl VulkanContext {
    /// Initialize Vulkan instance, select best compute-capable GPU, and build SPIR-V pipelines.
    pub fn new() -> Result<Self, String> {
        let get_proc = load_vk_get_instance_proc_addr()?;
        let app_name = make_c_string("PocketNPU");
        let engine_name = make_c_string("PocketNPU-Vulkan");

        let (inst, inst_fns) = unsafe {
            InstanceFns::load_global_and_instance(get_proc, |create_inst| {
                let app_info = VkApplicationInfo {
                    s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
                    p_next: std::ptr::null(),
                    p_application_name: app_name.as_ptr(),
                    application_version: 1,
                    p_engine_name: engine_name.as_ptr(),
                    engine_version: 1,
                    api_version: VK_API_VERSION_1_1,
                };
                let inst_info = VkInstanceCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                    p_next: std::ptr::null(),
                    flags: 0,
                    p_application_info: &app_info,
                    enabled_layer_count: 0,
                    pp_enabled_layer_names: std::ptr::null(),
                    enabled_extension_count: 0,
                    pp_enabled_extension_names: std::ptr::null(),
                };
                let mut instance: VkInstance = std::ptr::null_mut();
                let rc = create_inst(&inst_info, std::ptr::null(), &mut instance);
                if rc != VK_SUCCESS || instance.is_null() {
                    return Err(format!("vkCreateInstance failed with VkResult {rc}"));
                }
                Ok(instance)
            })?
        };

        let init_res = (|| -> Result<Self, String> {
            let mut dev_count = 0u32;
            let rc = unsafe {
                (inst_fns.enumerate_physical_devices)(inst, &mut dev_count, std::ptr::null_mut())
            };
            if rc != VK_SUCCESS || dev_count == 0 {
                return Err(format!(
                    "vkEnumeratePhysicalDevices found no devices (rc={rc}, count={dev_count})"
                ));
            }
            let mut devs = vec![std::ptr::null_mut(); dev_count as usize];
            let rc = unsafe {
                (inst_fns.enumerate_physical_devices)(inst, &mut dev_count, devs.as_mut_ptr())
            };
            if rc != VK_SUCCESS || devs.is_empty() {
                return Err(format!("vkEnumeratePhysicalDevices list failed (rc={rc})"));
            }

            let filter_hint = std::env::var("POCKETNPU_VK_DEVICE")
                .ok()
                .map(|s| s.to_lowercase());

            let mut chosen: Option<(i32, VkPhysicalDevice, u32, VkPhysicalDeviceProperties)> = None;
            for &phys in &devs {
                let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
                unsafe { (inst_fns.get_physical_device_properties)(phys, &mut props) };

                let mut q_count = 0u32;
                unsafe {
                    (inst_fns.get_physical_device_queue_family_properties)(
                        phys,
                        &mut q_count,
                        std::ptr::null_mut(),
                    )
                };
                let mut q_props: Vec<VkQueueFamilyProperties> =
                    vec![unsafe { std::mem::zeroed() }; q_count as usize];
                unsafe {
                    (inst_fns.get_physical_device_queue_family_properties)(
                        phys,
                        &mut q_count,
                        q_props.as_mut_ptr(),
                    )
                };
                let Some(compute_qf) = q_props
                    .iter()
                    .position(|q| q.queue_count > 0 && (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)
                else {
                    continue;
                };

                let name = cstr_bytes(&props.device_name);
                let (_, mut score) = device_type_label_and_score(props.device_type);
                if let Some(ref hint) = filter_hint {
                    if name.to_lowercase().contains(hint) {
                        score += 10_000;
                    }
                }
                if chosen
                    .as_ref()
                    .is_none_or(|(best_score, _, _, _)| score > *best_score)
                {
                    chosen = Some((score, phys, compute_qf as u32, props));
                }
            }

            let (_, phys_dev, queue_family_index, props) = chosen
                .ok_or_else(|| "No compute-capable Vulkan physical device found".to_string())?;

            let mut mem_props: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
            unsafe { (inst_fns.get_physical_device_memory_properties)(phys_dev, &mut mem_props) };

            let (has_idp_ext, has_mem_budget_ext) = if let Some(enum_ext) =
                inst_fns.enumerate_device_extension_properties
            {
                let mut ext_count = 0u32;
                let rc = unsafe {
                    enum_ext(
                        phys_dev,
                        std::ptr::null(),
                        &mut ext_count,
                        std::ptr::null_mut(),
                    )
                };
                if rc == VK_SUCCESS && ext_count > 0 {
                    let mut exts = vec![
                        VkExtensionProperties {
                            extension_name: [0u8; 256],
                            spec_version: 0,
                        };
                        ext_count as usize
                    ];
                    let rc2 = unsafe {
                        enum_ext(
                            phys_dev,
                            std::ptr::null(),
                            &mut ext_count,
                            exts.as_mut_ptr(),
                        )
                    };
                    if rc2 == VK_SUCCESS {
                        let slice = &exts[..(ext_count as usize).min(exts.len())];
                        (
                            slice.iter().any(|e| {
                                cstr_bytes(&e.extension_name) == "VK_KHR_shader_integer_dot_product"
                            }),
                            slice
                                .iter()
                                .any(|e| cstr_bytes(&e.extension_name) == "VK_EXT_memory_budget"),
                        )
                    } else {
                        (false, false)
                    }
                } else {
                    (false, false)
                }
            } else {
                (false, false)
            };

            let free_device_local_bytes = if has_mem_budget_ext {
                if let Some(get_mem2) = inst_fns.get_physical_device_memory_properties2 {
                    let mut budget = VkPhysicalDeviceMemoryBudgetPropertiesEXT {
                        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
                        p_next: std::ptr::null_mut(),
                        heap_budget: [0; 16],
                        heap_usage: [0; 16],
                    };
                    let mut props2 = VkPhysicalDeviceMemoryProperties2 {
                        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                        p_next: (&mut budget as *mut VkPhysicalDeviceMemoryBudgetPropertiesEXT)
                            .cast(),
                        memory_properties: mem_props,
                    };
                    unsafe { get_mem2(phys_dev, &mut props2) };
                    const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: u32 = 0x0000_0001;
                    let hc = (props2.memory_properties.memory_heap_count as usize).min(16);
                    props2.memory_properties.memory_heaps[..hc]
                        .iter()
                        .enumerate()
                        .filter(|(_, h)| (h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0)
                        .map(|(i, _)| budget.heap_budget[i].saturating_sub(budget.heap_usage[i]))
                        .max()
                        .filter(|&v| v > 0)
                } else {
                    None
                }
            } else {
                None
            };

            let dp4a_feature_available = if let Some(get_feats2) =
                inst_fns.get_physical_device_features2
            {
                let mut idp = VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR {
                    s_type:
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR,
                    p_next: std::ptr::null_mut(),
                    shader_integer_dot_product: 0,
                };
                let mut feats2 = VkPhysicalDeviceFeatures2 {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                    p_next: (&mut idp as *mut VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR)
                        .cast(),
                    features: [0u32; 55],
                };
                unsafe { get_feats2(phys_dev, &mut feats2) };
                idp.shader_integer_dot_product != 0
            } else {
                false
            };

            let major_api = (props.api_version >> 22) & 0x7f;
            let minor_api = (props.api_version >> 12) & 0x3ff;
            let dp4a_supported = dp4a_feature_available
                && (has_idp_ext || (major_api == 1 && minor_api >= 3) || major_api > 1);
            let idp_ext_name = c"VK_KHR_shader_integer_dot_product";
            let enabled_exts: [*const c_char; 1] = [idp_ext_name.as_ptr()];
            let mut enable_idp = VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR {
                s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR,
                p_next: std::ptr::null_mut(),
                shader_integer_dot_product: 1,
            };

            let queue_priority = 1.0f32;
            let q_info = VkDeviceQueueCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                queue_family_index,
                queue_count: 1,
                p_queue_priorities: &queue_priority,
            };
            let dev_info = VkDeviceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                p_next: if dp4a_supported {
                    (&mut enable_idp as *mut VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR)
                        .cast()
                } else {
                    std::ptr::null()
                },
                flags: 0,
                queue_create_info_count: 1,
                p_queue_create_infos: &q_info,
                enabled_layer_count: 0,
                pp_enabled_layer_names: std::ptr::null(),
                enabled_extension_count: if dp4a_supported && has_idp_ext { 1 } else { 0 },
                pp_enabled_extension_names: if dp4a_supported && has_idp_ext {
                    enabled_exts.as_ptr()
                } else {
                    std::ptr::null()
                },
                p_enabled_features: std::ptr::null(),
            };
            let mut device: VkDevice = std::ptr::null_mut();
            let rc = unsafe {
                (inst_fns.create_device)(phys_dev, &dev_info, std::ptr::null(), &mut device)
            };
            if rc != VK_SUCCESS || device.is_null() {
                return Err(format!("vkCreateDevice failed with VkResult {rc}"));
            }
            let dev_fns = unsafe { DeviceFns::load(inst_fns.get_device_proc_addr, device)? };
            let mut queue: VkQueue = std::ptr::null_mut();
            unsafe { (dev_fns.get_device_queue)(device, queue_family_index, 0, &mut queue) };

            let cp_info = VkCommandPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queue_family_index,
            };
            let mut command_pool: VkCommandPool = VK_NULL_HANDLE;
            let rc = unsafe {
                (dev_fns.create_command_pool)(device, &cp_info, std::ptr::null(), &mut command_pool)
            };
            if rc != VK_SUCCESS {
                unsafe { (dev_fns.destroy_device)(device, std::ptr::null()) };
                return Err(format!("vkCreateCommandPool failed (rc={rc})"));
            }

            let cb_info = VkCommandBufferAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                p_next: std::ptr::null(),
                command_pool,
                level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                command_buffer_count: 1,
            };
            let mut command_buffer: VkCommandBuffer = std::ptr::null_mut();
            let rc = unsafe {
                (dev_fns.allocate_command_buffers)(device, &cb_info, &mut command_buffer)
            };
            if rc != VK_SUCCESS {
                unsafe {
                    (dev_fns.destroy_command_pool)(device, command_pool, std::ptr::null());
                    (dev_fns.destroy_device)(device, std::ptr::null());
                }
                return Err(format!("vkAllocateCommandBuffers failed (rc={rc})"));
            }

            let pool_size = VkDescriptorPoolSize {
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: (PIPELINE_COUNT * MAX_GROUP_SLOTS * 3) as u32,
            };
            let dp_info = VkDescriptorPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
                max_sets: (PIPELINE_COUNT * MAX_GROUP_SLOTS) as u32,
                pool_size_count: 1,
                p_pool_sizes: &pool_size,
            };
            let mut descriptor_pool: VkDescriptorPool = VK_NULL_HANDLE;
            let rc = unsafe {
                (dev_fns.create_descriptor_pool)(
                    device,
                    &dp_info,
                    std::ptr::null(),
                    &mut descriptor_pool,
                )
            };
            if rc != VK_SUCCESS {
                unsafe {
                    (dev_fns.destroy_command_pool)(device, command_pool, std::ptr::null());
                    (dev_fns.destroy_device)(device, std::ptr::null());
                }
                return Err(format!("vkCreateDescriptorPool failed (rc={rc})"));
            }

            let fence_info = VkFenceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                p_next: std::ptr::null(),
                flags: 0,
            };
            let mut fence: VkFence = VK_NULL_HANDLE;
            let rc = unsafe {
                (dev_fns.create_fence)(device, &fence_info, std::ptr::null(), &mut fence)
            };
            if rc != VK_SUCCESS {
                unsafe {
                    (dev_fns.destroy_descriptor_pool)(device, descriptor_pool, std::ptr::null());
                    (dev_fns.destroy_command_pool)(device, command_pool, std::ptr::null());
                    (dev_fns.destroy_device)(device, std::ptr::null());
                }
                return Err(format!("vkCreateFence failed (rc={rc})"));
            }

            let pipe_gemm_f32 = create_compute_pipeline(
                device,
                &dev_fns,
                SPIRV_GEMM_F32,
                3,
                std::mem::size_of::<GemmPushConstants>() as u32,
            )?;
            let pipe_gemm_q8_0 = create_compute_pipeline(
                device,
                &dev_fns,
                SPIRV_GEMM_Q8_0,
                3,
                std::mem::size_of::<GemmPushConstants>() as u32,
            )?;
            let pipe_rmsnorm = create_compute_pipeline(
                device,
                &dev_fns,
                SPIRV_RMSNORM,
                3,
                std::mem::size_of::<RmsNormPushConstants>() as u32,
            )?;

            let (
                pipe_gemv_q8_0_dp4a,
                pipe_gemm_q4_0_dp4a,
                pipe_gemm_q4_k_dp4a,
                pipe_gemm_q5_k_dp4a,
                pipe_gemm_q6_k_dp4a,
                pipe_quant_a_q8_k,
                dp4a_active,
            ) = if dp4a_supported {
                let q8 = create_compute_pipeline(
                    device,
                    &dev_fns,
                    SPIRV_GEMV_Q8_0_DP4A,
                    3,
                    std::mem::size_of::<GemmPushConstants>() as u32,
                );
                let q40 = create_compute_pipeline(
                    device,
                    &dev_fns,
                    SPIRV_GEMM_Q4_0_DP4A,
                    3,
                    std::mem::size_of::<GemmPushConstants>() as u32,
                );
                let q4 = create_compute_pipeline(
                    device,
                    &dev_fns,
                    SPIRV_GEMM_Q4_K_DP4A,
                    3,
                    std::mem::size_of::<GemmPushConstants>() as u32,
                );
                let q5 = create_compute_pipeline(
                    device,
                    &dev_fns,
                    SPIRV_GEMM_Q5_K_DP4A,
                    3,
                    std::mem::size_of::<GemmPushConstants>() as u32,
                );
                let q6 = create_compute_pipeline(
                    device,
                    &dev_fns,
                    SPIRV_GEMM_Q6_K_DP4A,
                    3,
                    std::mem::size_of::<GemmPushConstants>() as u32,
                );
                let qa = create_compute_pipeline(
                    device,
                    &dev_fns,
                    SPIRV_QUANT_A_Q8_K,
                    2,
                    std::mem::size_of::<GemmPushConstants>() as u32,
                );
                match (q8, q40, q4, q5, q6, qa) {
                    (Ok(p8), Ok(p40), Ok(p4), Ok(p5), Ok(p6), Ok(pa)) => (
                        Some(p8),
                        Some(p40),
                        Some(p4),
                        Some(p5),
                        Some(p6),
                        Some(pa),
                        true,
                    ),
                    (r8, r40, r4, r5, r6, ra) => {
                        unsafe {
                            for p in [r8.ok(), r40.ok(), r4.ok(), r5.ok(), r6.ok(), ra.ok()]
                                .into_iter()
                                .flatten()
                            {
                                (dev_fns.destroy_pipeline)(device, p.pipeline, std::ptr::null());
                                (dev_fns.destroy_pipeline_layout)(
                                    device,
                                    p.pipeline_layout,
                                    std::ptr::null(),
                                );
                                (dev_fns.destroy_descriptor_set_layout)(
                                    device,
                                    p.set_layout,
                                    std::ptr::null(),
                                );
                                (dev_fns.destroy_shader_module)(
                                    device,
                                    p.shader_module,
                                    std::ptr::null(),
                                );
                            }
                        }
                        (None, None, None, None, None, None, false)
                    }
                }
            } else {
                (None, None, None, None, None, None, false)
            };

            let mut pipe_layouts: Vec<(usize, VkDescriptorSetLayout)> = vec![
                (0, pipe_gemm_f32.set_layout),
                (1, pipe_gemm_q8_0.set_layout),
                (2, pipe_rmsnorm.set_layout),
            ];
            if dp4a_active {
                pipe_layouts.push((3, pipe_gemv_q8_0_dp4a.as_ref().unwrap().set_layout));
                pipe_layouts.push((4, pipe_gemm_q4_0_dp4a.as_ref().unwrap().set_layout));
                pipe_layouts.push((5, pipe_gemm_q4_k_dp4a.as_ref().unwrap().set_layout));
                pipe_layouts.push((6, pipe_gemm_q5_k_dp4a.as_ref().unwrap().set_layout));
                pipe_layouts.push((7, pipe_gemm_q6_k_dp4a.as_ref().unwrap().set_layout));
                pipe_layouts.push((8, pipe_quant_a_q8_k.as_ref().unwrap().set_layout));
            }
            let mut set_layouts = Vec::with_capacity(pipe_layouts.len() * MAX_GROUP_SLOTS);
            for &(_, layout) in &pipe_layouts {
                for _ in 0..MAX_GROUP_SLOTS {
                    set_layouts.push(layout);
                }
            }
            let mut flat_sets = vec![VK_NULL_HANDLE; set_layouts.len()];
            let alloc_info = VkDescriptorSetAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: std::ptr::null(),
                descriptor_pool,
                descriptor_set_count: set_layouts.len() as u32,
                p_set_layouts: set_layouts.as_ptr(),
            };
            let rc = unsafe {
                (dev_fns.allocate_descriptor_sets)(device, &alloc_info, flat_sets.as_mut_ptr())
            };
            if rc != VK_SUCCESS {
                unsafe {
                    for p in [
                        Some(&pipe_gemm_f32),
                        Some(&pipe_gemm_q8_0),
                        Some(&pipe_rmsnorm),
                        pipe_gemv_q8_0_dp4a.as_ref(),
                        pipe_gemm_q4_0_dp4a.as_ref(),
                        pipe_gemm_q4_k_dp4a.as_ref(),
                        pipe_gemm_q5_k_dp4a.as_ref(),
                        pipe_gemm_q6_k_dp4a.as_ref(),
                        pipe_quant_a_q8_k.as_ref(),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        (dev_fns.destroy_pipeline)(device, p.pipeline, std::ptr::null());
                        (dev_fns.destroy_pipeline_layout)(
                            device,
                            p.pipeline_layout,
                            std::ptr::null(),
                        );
                        (dev_fns.destroy_descriptor_set_layout)(
                            device,
                            p.set_layout,
                            std::ptr::null(),
                        );
                        (dev_fns.destroy_shader_module)(device, p.shader_module, std::ptr::null());
                    }
                    (dev_fns.destroy_fence)(device, fence, std::ptr::null());
                    (dev_fns.destroy_descriptor_pool)(device, descriptor_pool, std::ptr::null());
                    (dev_fns.destroy_command_pool)(device, command_pool, std::ptr::null());
                    (dev_fns.destroy_device)(device, std::ptr::null());
                }
                return Err(format!("vkAllocateDescriptorSets failed (rc={rc})"));
            }
            let mut desc_sets = [[VK_NULL_HANDLE; MAX_GROUP_SLOTS]; PIPELINE_COUNT];
            for (pos, &(pipe_idx, _)) in pipe_layouts.iter().enumerate() {
                for slot in 0..MAX_GROUP_SLOTS {
                    desc_sets[pipe_idx][slot] = flat_sets[pos * MAX_GROUP_SLOTS + slot];
                }
            }

            let (cache_max_bytes, cache_max_entries) =
                compute_weight_cache_limits(&props, &mem_props, free_device_local_bytes);
            let min_ssbo_align =
                (props.limits.min_storage_buffer_offset_alignment as usize).max(16);
            let cache_policy = CachePolicy::from_env();

            let major = (props.api_version >> 22) & 0x7f;
            let minor = (props.api_version >> 12) & 0x3ff;
            let patch = props.api_version & 0xfff;
            let (dt_label, _) = device_type_label_and_score(props.device_type);

            Ok(Self {
                inst,
                inst_fns,
                device,
                dev_fns,
                queue,
                mem_props,
                command_pool,
                command_buffer,
                descriptor_pool,
                fence,
                pipe_gemm_f32,
                pipe_gemm_q8_0,
                pipe_rmsnorm,
                pipe_gemv_q8_0_dp4a,
                pipe_gemm_q4_0_dp4a,
                pipe_gemm_q4_k_dp4a,
                pipe_gemm_q5_k_dp4a,
                pipe_gemm_q6_k_dp4a,
                pipe_quant_a_q8_k,
                desc_sets,
                last_bound: [[(0, 0, 0, 0, 0); MAX_GROUP_SLOTS]; PIPELINE_COUNT],
                scratch_a: None,
                scratch_aq: None,
                scratch_c: None,
                staging_upload: None,
                stream_slot: None,
                weight_cache: LruWeightCache::new(cache_max_bytes, cache_max_entries),
                min_ssbo_align,
                cache_policy,
                stream_misses: 0,
                stream_allocs: 0,
                device_name: cstr_bytes(&props.device_name),
                device_type: dt_label.to_string(),
                api_version: format!("{major}.{minor}.{patch}"),
                vendor_id: props.vendor_id,
                dp4a_supported: dp4a_active,
            })
        })();

        match init_res {
            Ok(ctx) => Ok(ctx),
            Err(e) => {
                unsafe { (inst_fns.destroy_instance)(inst, std::ptr::null()) };
                Err(e)
            }
        }
    }

    fn find_memory_type(&self, type_filter: u32, required_props: u32) -> Option<u32> {
        let count = self.mem_props.memory_type_count.min(32) as usize;
        for (idx, mem_ty) in self.mem_props.memory_types.iter().enumerate().take(count) {
            let matches_filter = (type_filter & (1u32 << idx)) != 0;
            let matches_props = (mem_ty.property_flags & required_props) == required_props;
            if matches_filter && matches_props {
                return Some(idx as u32);
            }
        }
        None
    }

    fn create_buffer_with_props(
        &self,
        requested_bytes: usize,
        usage: u32,
        mem_props_list: &[u32],
        persistent_map: bool,
    ) -> Result<GpuBuffer, String> {
        // +4 bytes tail safety padding for unaligned 32-bit word reads (`load_i8x4`).
        let byte_len = (requested_bytes + 4).max(16).next_multiple_of(4);
        let buf_info = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            size: byte_len as u64,
            usage,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: std::ptr::null(),
        };
        let mut buffer: VkBuffer = VK_NULL_HANDLE;
        let rc = unsafe {
            (self.dev_fns.create_buffer)(self.device, &buf_info, std::ptr::null(), &mut buffer)
        };
        if rc != VK_SUCCESS {
            return Err(format!("vkCreateBuffer failed (rc={rc})"));
        }

        let mut reqs: VkMemoryRequirements = unsafe { std::mem::zeroed() };
        unsafe { (self.dev_fns.get_buffer_memory_requirements)(self.device, buffer, &mut reqs) };

        let mut chosen = None;
        for &props in mem_props_list {
            let Some(mem_idx) = self.find_memory_type(reqs.memory_type_bits, props) else {
                continue;
            };
            let alloc_info = VkMemoryAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                p_next: std::ptr::null(),
                allocation_size: reqs.size,
                memory_type_index: mem_idx,
            };
            let mut mem: VkDeviceMemory = VK_NULL_HANDLE;
            let rc = unsafe {
                (self.dev_fns.allocate_memory)(self.device, &alloc_info, std::ptr::null(), &mut mem)
            };
            if rc == VK_SUCCESS {
                chosen = Some(mem);
                break;
            }
        }
        let Some(memory) = chosen else {
            unsafe { (self.dev_fns.destroy_buffer)(self.device, buffer, std::ptr::null()) };
            return Err(format!(
                "vkAllocateMemory failed for storage buffer ({byte_len} bytes)"
            ));
        };

        let rc = unsafe { (self.dev_fns.bind_buffer_memory)(self.device, buffer, memory, 0) };
        if rc != VK_SUCCESS {
            unsafe {
                (self.dev_fns.free_memory)(self.device, memory, std::ptr::null());
                (self.dev_fns.destroy_buffer)(self.device, buffer, std::ptr::null());
            }
            return Err(format!("vkBindBufferMemory failed (rc={rc})"));
        }

        let mut mapped_ptr: *mut c_void = std::ptr::null_mut();
        if persistent_map {
            let rc = unsafe {
                (self.dev_fns.map_memory)(
                    self.device,
                    memory,
                    0,
                    byte_len as u64,
                    0,
                    &mut mapped_ptr,
                )
            };
            if rc != VK_SUCCESS {
                mapped_ptr = std::ptr::null_mut();
            }
        }

        Ok(GpuBuffer {
            device: self.device,
            dev_fns: self.dev_fns,
            buffer,
            memory,
            byte_len,
            mapped_ptr,
        })
    }

    fn create_storage_buffer(&self, requested_bytes: usize) -> Result<GpuBuffer, String> {
        let host_coherent =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let preferred_uma = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host_coherent;
        self.create_buffer_with_props(
            requested_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            &[preferred_uma, host_coherent],
            false,
        )
    }

    fn create_mapped_scratch_buffer(&self, requested_bytes: usize) -> Result<GpuBuffer, String> {
        let host_coherent =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let preferred_uma = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host_coherent;
        self.create_buffer_with_props(
            requested_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            &[preferred_uma, host_coherent],
            true,
        )
    }

    fn create_mapped_readback_buffer(&self, requested_bytes: usize) -> Result<GpuBuffer, String> {
        let host_coherent =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let host_cached = host_coherent | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        let preferred_uma = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host_coherent;
        // Prefer HOST_CACHED system RAM for CPU readback: reading uncached WC BAR
        // (DEVICE_LOCAL|HOST_VISIBLE) on discrete GPUs stalls at ~30 MB/s.
        let order = if self.device_type == "DISCRETE_GPU" {
            [host_cached, host_coherent, preferred_uma]
        } else {
            [host_cached, preferred_uma, host_coherent]
        };
        self.create_buffer_with_props(
            requested_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            &order,
            true,
        )
    }

    fn create_device_local_scratch_buffer(
        &self,
        requested_bytes: usize,
    ) -> Result<GpuBuffer, String> {
        let host_coherent =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let preferred_uma = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host_coherent;
        let order = if self.device_type == "DISCRETE_GPU" {
            [
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                preferred_uma,
                host_coherent,
            ]
        } else {
            [
                preferred_uma,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                host_coherent,
            ]
        };
        self.create_buffer_with_props(
            requested_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            &order,
            false,
        )
    }

    fn ensure_staging_upload(&mut self, data_len: usize) -> Result<(), String> {
        let copy_len = (data_len + 4).max(16).next_multiple_of(4);
        if self
            .staging_upload
            .as_ref()
            .is_none_or(|b| b.byte_len < copy_len)
        {
            let host_coherent =
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            let stg = self.create_buffer_with_props(
                data_len,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                &[host_coherent],
                true,
            )?;
            self.staging_upload = Some(stg);
        }
        Ok(())
    }

    fn upload_into_stream_slot(
        &mut self,
        data: &[u8],
        protected: &[VkBuffer],
    ) -> Result<VkBuffer, String> {
        let copy_len = (data.len() + 4).max(16).next_multiple_of(4);
        let need_grow = self
            .stream_slot
            .as_ref()
            .is_none_or(|b| b.byte_len < copy_len);
        if need_grow {
            let displaced = self
                .weight_cache
                .evict_to_fit_reserve(copy_len, |buf| protected.contains(&buf.buffer));
            for gone in displaced {
                self.invalidate_buffer_handle(gone.buffer);
                drop(gone);
            }
            if let Some(old) = self.stream_slot.take() {
                self.invalidate_buffer_handle(old.buffer);
                drop(old);
            }
            let buf = if self.device_type == "DISCRETE_GPU" {
                self.create_buffer_with_props(
                    data.len(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    &[VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT],
                    false,
                )
                .or_else(|_| self.create_storage_buffer(data.len()))?
            } else {
                self.create_buffer_with_props(
                    data.len(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    &[
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                            | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    ],
                    true,
                )?
            };
            self.stream_allocs += 1;
            self.stream_slot = Some(buf);
        }

        let slot_mapped = self
            .stream_slot
            .as_ref()
            .is_some_and(|b| !b.mapped_ptr.is_null());
        if slot_mapped {
            let slot = self.stream_slot.as_ref().unwrap();
            slot.upload_bytes(data)?;
            return Ok(slot.buffer);
        }
        self.ensure_staging_upload(data.len())?;
        let stg_handle = {
            let stg = self.staging_upload.as_ref().unwrap();
            stg.upload_bytes(data)?;
            stg.buffer
        };
        let dst_handle = self.stream_slot.as_ref().unwrap().buffer;
        let dst_len = (data.len() + 4).max(16).next_multiple_of(4) as u64;
        self.copy_buffer_sync(stg_handle, dst_handle, dst_len)?;
        Ok(dst_handle)
    }

    fn create_cached_weight_buffer(&mut self, data: &[u8]) -> Result<GpuBuffer, String> {
        if self.device_type == "DISCRETE_GPU" && self.ensure_staging_upload(data.len()).is_ok() {
            if let Some(ref stg) = self.staging_upload {
                if let Ok(vram) = self.create_buffer_with_props(
                    data.len(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    &[VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT],
                    false,
                ) {
                    if stg.upload_bytes(data).is_ok()
                        && self
                            .copy_buffer_sync(stg.buffer, vram.buffer, vram.byte_len as u64)
                            .is_ok()
                    {
                        return Ok(vram);
                    }
                }
            }
        }
        let buf = self.create_storage_buffer(data.len())?;
        buf.upload_bytes(data)?;
        Ok(buf)
    }

    fn copy_buffer_sync(&mut self, src: VkBuffer, dst: VkBuffer, size: u64) -> Result<(), String> {
        let begin_info = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: std::ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: std::ptr::null(),
        };
        let region = VkBufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size,
        };
        let barrier = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: std::ptr::null(),
            src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
        };
        unsafe {
            let rc = (self.dev_fns.reset_command_buffer)(self.command_buffer, 0);
            if rc != VK_SUCCESS {
                return Err(format!("vkResetCommandBuffer (copy) failed (rc={rc})"));
            }
            let rc = (self.dev_fns.begin_command_buffer)(self.command_buffer, &begin_info);
            if rc != VK_SUCCESS {
                return Err(format!("vkBeginCommandBuffer (copy) failed (rc={rc})"));
            }
            (self.dev_fns.cmd_copy_buffer)(self.command_buffer, src, dst, 1, &region);
            (self.dev_fns.cmd_pipeline_barrier)(
                self.command_buffer,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &barrier,
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
            );
            let rc = (self.dev_fns.end_command_buffer)(self.command_buffer);
            if rc != VK_SUCCESS {
                return Err(format!("vkEndCommandBuffer (copy) failed (rc={rc})"));
            }
            let rc = (self.dev_fns.reset_fences)(self.device, 1, &self.fence);
            if rc != VK_SUCCESS {
                return Err(format!("vkResetFences (copy) failed (rc={rc})"));
            }
            let submit_info = VkSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                p_next: std::ptr::null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: std::ptr::null(),
                p_wait_dst_stage_mask: std::ptr::null(),
                command_buffer_count: 1,
                p_command_buffers: &self.command_buffer,
                signal_semaphore_count: 0,
                p_signal_semaphores: std::ptr::null(),
            };
            let rc = (self.dev_fns.queue_submit)(self.queue, 1, &submit_info, self.fence);
            if rc != VK_SUCCESS {
                return Err(format!("vkQueueSubmit (copy) failed (rc={rc})"));
            }
            let rc = (self.dev_fns.wait_for_fences)(self.device, 1, &self.fence, 1, u64::MAX);
            if rc != VK_SUCCESS {
                return Err(format!("vkWaitForFences (copy) failed (rc={rc})"));
            }
        }
        Ok(())
    }

    fn pipeline(&self, kind: PipelineKind) -> &ComputePipeline {
        match kind {
            PipelineKind::GemmF32 => &self.pipe_gemm_f32,
            PipelineKind::GemmQ8_0 => &self.pipe_gemm_q8_0,
            PipelineKind::RmsNorm => &self.pipe_rmsnorm,
            PipelineKind::GemvQ8_0Dp4a => self
                .pipe_gemv_q8_0_dp4a
                .as_ref()
                .expect("DP4A Q8_0 pipeline unavailable"),
            PipelineKind::GemmQ4_0Dp4a => self
                .pipe_gemm_q4_0_dp4a
                .as_ref()
                .expect("DP4A Q4_0 pipeline unavailable"),
            PipelineKind::GemmQ4KDp4a => self
                .pipe_gemm_q4_k_dp4a
                .as_ref()
                .expect("DP4A Q4_K pipeline unavailable"),
            PipelineKind::GemmQ5KDp4a => self
                .pipe_gemm_q5_k_dp4a
                .as_ref()
                .expect("DP4A Q5_K pipeline unavailable"),
            PipelineKind::GemmQ6KDp4a => self
                .pipe_gemm_q6_k_dp4a
                .as_ref()
                .expect("DP4A Q6_K pipeline unavailable"),
            PipelineKind::QuantAQ8K => self
                .pipe_quant_a_q8_k
                .as_ref()
                .expect("QuantAQ8K pipeline unavailable"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_slot(
        &mut self,
        kind: PipelineKind,
        slot: usize,
        b0: VkBuffer,
        b0_off: u64,
        b1: VkBuffer,
        b2: Option<(VkBuffer, u64)>,
    ) {
        let pipe_idx = kind.index();
        let set = self.desc_sets[pipe_idx][slot];
        let (b2_handle, b2_off) = b2.unwrap_or((0, 0));
        let key = (b0, b0_off, b1, b2_handle, b2_off);
        if self.last_bound[pipe_idx][slot] == key {
            return;
        }
        let buf_infos = [
            VkDescriptorBufferInfo {
                buffer: b0,
                offset: b0_off,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: b1,
                offset: 0,
                range: VK_WHOLE_SIZE,
            },
            VkDescriptorBufferInfo {
                buffer: b2_handle,
                offset: b2_off,
                range: VK_WHOLE_SIZE,
            },
        ];
        let count = if b2.is_some() { 3 } else { 2 };
        let writes: [VkWriteDescriptorSet; 3] = std::array::from_fn(|i| VkWriteDescriptorSet {
            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            p_next: std::ptr::null(),
            dst_set: set,
            dst_binding: i as u32,
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            p_image_info: std::ptr::null(),
            p_buffer_info: &buf_infos[i],
            p_texel_buffer_view: std::ptr::null(),
        });
        unsafe {
            (self.dev_fns.update_descriptor_sets)(
                self.device,
                count,
                writes.as_ptr(),
                0,
                std::ptr::null(),
            );
        }
        self.last_bound[pipe_idx][slot] = key;
    }

    fn dispatch_sequence(&mut self, ops: &[ChainedDispatch]) -> Result<(), String> {
        if ops.is_empty() {
            return Ok(());
        }
        for op in ops {
            self.bind_slot(op.kind, 0, op.b0, 0, op.b1, Some((op.b2, 0)));
        }

        let begin_info = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: std::ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: std::ptr::null(),
        };
        let gpu_barrier = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: std::ptr::null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
        };
        let host_barrier = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: std::ptr::null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_HOST_READ_BIT,
        };

        unsafe {
            let rc = (self.dev_fns.reset_command_buffer)(self.command_buffer, 0);
            if rc != VK_SUCCESS {
                return Err(format!("vkResetCommandBuffer failed (rc={rc})"));
            }
            let rc = (self.dev_fns.begin_command_buffer)(self.command_buffer, &begin_info);
            if rc != VK_SUCCESS {
                return Err(format!("vkBeginCommandBuffer failed (rc={rc})"));
            }
            for (idx, op) in ops.iter().enumerate() {
                if idx > 0 {
                    (self.dev_fns.cmd_pipeline_barrier)(
                        self.command_buffer,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0,
                        1,
                        &gpu_barrier,
                        0,
                        std::ptr::null(),
                        0,
                        std::ptr::null(),
                    );
                }
                let pipe = self.pipeline(op.kind);
                let set = self.desc_sets[op.kind.index()][0];
                (self.dev_fns.cmd_bind_pipeline)(
                    self.command_buffer,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipe.pipeline,
                );
                (self.dev_fns.cmd_bind_descriptor_sets)(
                    self.command_buffer,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipe.pipeline_layout,
                    0,
                    1,
                    &set,
                    0,
                    std::ptr::null(),
                );
                match &op.push {
                    ChainedPush::Gemm(p) => (self.dev_fns.cmd_push_constants)(
                        self.command_buffer,
                        pipe.pipeline_layout,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<GemmPushConstants>() as u32,
                        p as *const GemmPushConstants as *const c_void,
                    ),
                    ChainedPush::RmsNorm(p) => (self.dev_fns.cmd_push_constants)(
                        self.command_buffer,
                        pipe.pipeline_layout,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        0,
                        std::mem::size_of::<RmsNormPushConstants>() as u32,
                        p as *const RmsNormPushConstants as *const c_void,
                    ),
                }
                (self.dev_fns.cmd_dispatch)(
                    self.command_buffer,
                    op.groups[0],
                    op.groups[1],
                    op.groups[2],
                );
            }
            (self.dev_fns.cmd_pipeline_barrier)(
                self.command_buffer,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                1,
                &host_barrier,
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
            );
            let rc = (self.dev_fns.end_command_buffer)(self.command_buffer);
            if rc != VK_SUCCESS {
                return Err(format!("vkEndCommandBuffer failed (rc={rc})"));
            }
            let rc = (self.dev_fns.reset_fences)(self.device, 1, &self.fence);
            if rc != VK_SUCCESS {
                return Err(format!("vkResetFences failed (rc={rc})"));
            }
            let submit_info = VkSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                p_next: std::ptr::null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: std::ptr::null(),
                p_wait_dst_stage_mask: std::ptr::null(),
                command_buffer_count: 1,
                p_command_buffers: &self.command_buffer,
                signal_semaphore_count: 0,
                p_signal_semaphores: std::ptr::null(),
            };
            let rc = (self.dev_fns.queue_submit)(self.queue, 1, &submit_info, self.fence);
            if rc != VK_SUCCESS {
                return Err(format!("vkQueueSubmit failed (rc={rc})"));
            }
            let rc = (self.dev_fns.wait_for_fences)(self.device, 1, &self.fence, 1, u64::MAX);
            if rc != VK_SUCCESS {
                return Err(format!("vkWaitForFences failed (rc={rc})"));
            }
        }
        Ok(())
    }

    /// Record and submit `RMSNorm -> Q8_0 GEMM` in a single reusable `VkCommandBuffer`
    /// with a compute-to-compute memory barrier and one `vkQueueSubmit`.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_rmsnorm_then_q8_0(
        &mut self,
        x: &[f32],
        norm_w: &[f32],
        w_q8_0: &[u8],
        m: usize,
        n: usize,
        k: usize,
        eps: f32,
    ) -> Result<Vec<f32>, String> {
        if m == 0
            || n == 0
            || k == 0
            || !k.is_multiple_of(32)
            || x.len() != m * k
            || norm_w.len() != k
            || w_q8_0.len() != n * (k / 32) * 34
        {
            return Err("Invalid dispatch_rmsnorm_then_q8_0 dimensions".to_string());
        }
        let buf_x = self.create_storage_buffer(x.len() * 4)?;
        let buf_nw = self.create_storage_buffer(norm_w.len() * 4)?;
        let buf_mid = self.create_storage_buffer(x.len() * 4)?;
        let buf_wq = self.create_storage_buffer(w_q8_0.len())?;
        let buf_out = self.create_storage_buffer(m * n * 4)?;
        buf_x.upload_f32(x)?;
        buf_nw.upload_f32(norm_w)?;
        buf_wq.upload_bytes(w_q8_0)?;
        let (gemm_kind, gemm_groups) = if self.dp4a_supported {
            (
                PipelineKind::GemvQ8_0Dp4a,
                [
                    (n as u32).div_ceil(DP4A_TILE_N),
                    (m as u32).div_ceil(DP4A_TILE_M),
                    1,
                ],
            )
        } else {
            (
                PipelineKind::GemmQ8_0,
                [(n as u32).div_ceil(16), (m as u32).div_ceil(16), 1],
            )
        };
        let ops = [
            ChainedDispatch {
                kind: PipelineKind::RmsNorm,
                b0: buf_x.buffer,
                b1: buf_nw.buffer,
                b2: buf_mid.buffer,
                push: ChainedPush::RmsNorm(RmsNormPushConstants {
                    m: m as u32,
                    k: k as u32,
                    eps,
                }),
                groups: [m as u32, 1, 1],
            },
            ChainedDispatch {
                kind: gemm_kind,
                b0: buf_mid.buffer,
                b1: buf_wq.buffer,
                b2: buf_out.buffer,
                push: ChainedPush::Gemm(GemmPushConstants {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                }),
                groups: gemm_groups,
            },
        ];
        self.dispatch_sequence(&ops)?;
        buf_out.download_f32(m * n)
    }

    /// Execute a quantized DP4A compute shader (`Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, or `Q6_K`) against `f32` activations.
    pub fn dispatch_gemm_dp4a(
        &mut self,
        quant: QuantType,
        a: &[f32],
        b_raw: &[u8],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>, String> {
        if !self.dp4a_supported {
            return Err("Vulkan device does not support SPV_KHR_integer_dot_product".to_string());
        }
        let kind = match quant {
            QuantType::Q8_0 if k.is_multiple_of(32) => PipelineKind::GemvQ8_0Dp4a,
            QuantType::Q4_0 if k.is_multiple_of(32) => PipelineKind::GemmQ4_0Dp4a,
            QuantType::Q4_K if k.is_multiple_of(256) => PipelineKind::GemmQ4KDp4a,
            QuantType::Q5_K if k.is_multiple_of(256) => PipelineKind::GemmQ5KDp4a,
            QuantType::Q6_K if k.is_multiple_of(256) => PipelineKind::GemmQ6KDp4a,
            _ => return Err(format!("Unsupported DP4A quant/shape: {quant:?} k={k}")),
        };
        let buf_a = self.create_storage_buffer(a.len() * 4)?;
        let buf_b = self.create_storage_buffer(b_raw.len())?;
        let buf_c = self.create_storage_buffer(m * n * 4)?;
        buf_a.upload_f32(a)?;
        buf_b.upload_bytes(b_raw)?;
        let push = GemmPushConstants {
            m: m as u32,
            n: n as u32,
            k: k as u32,
        };
        if kind.uses_prequant_q8_k() {
            let aq_bytes = m * (k / 256) * K_QUANT_AQ_UINTS_PER_BLOCK * 4;
            let buf_aq = self.create_device_local_scratch_buffer(aq_bytes)?;
            let quant_groups = [(k / 256) as u32, m as u32, 1];
            let gemm_groups = [
                (n as u32).div_ceil(4),
                (m as u32).div_ceil(K_QUANT_TILE_M),
                1,
            ];
            self.dispatch_quant_and_gemms(
                Some((buf_a.buffer, buf_aq.buffer, quant_groups)),
                &[(
                    kind,
                    buf_aq.buffer,
                    buf_b.buffer,
                    buf_c.buffer,
                    0,
                    push,
                    gemm_groups,
                )],
            )?;
            return buf_c.download_f32(m * n);
        }
        let groups = [
            (n as u32).div_ceil(DP4A_TILE_N),
            (m as u32).div_ceil(DP4A_TILE_M),
            1,
        ];
        self.dispatch_3buf(kind, &buf_a, &buf_b, &buf_c, &push, groups)?;
        buf_c.download_f32(m * n)
    }

    /// Live runtime parity self-test verifying `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, and `Q6_K` DP4A
    /// `BM=8` tiled kernels against CPU (uses `M=10` to cover both full 8-row and partial tail tiles).
    pub fn verify_dp4a_self_test(&mut self) -> Result<Vec<VulkanParityCheck>, String> {
        if !self.dp4a_supported {
            return Ok(Vec::new());
        }
        let m = 10usize;
        let n = 32usize;
        let k = 512usize;
        let act = deterministic_vec(m * k, 13);
        let w_f32 = deterministic_vec(n * k, 29);
        let mut checks = Vec::with_capacity(5);
        type Enc = fn(&[f32]) -> Vec<u8>;
        for (name, qt, enc) in [
            (
                "gemv_q8_0_dp4a",
                QuantType::Q8_0,
                quantize_row_to_gguf_q8_0 as Enc,
            ),
            (
                "gemm_q4_0_dp4a",
                QuantType::Q4_0,
                quantize_row_to_gguf_q4_0 as Enc,
            ),
            (
                "gemm_q4_k_dp4a",
                QuantType::Q4_K,
                quantize_row_to_gguf_q4_k as Enc,
            ),
            (
                "gemm_q5_k_dp4a",
                QuantType::Q5_K,
                quantize_row_to_gguf_q5_k as Enc,
            ),
            (
                "gemm_q6_k_dp4a",
                QuantType::Q6_K,
                quantize_row_to_gguf_q6_k as Enc,
            ),
        ] {
            let mut w_raw = Vec::new();
            for r in 0..n {
                w_raw.extend_from_slice(&enc(&w_f32[r * k..(r + 1) * k]));
            }
            let mut cpu_out = vec![0.0f32; m * n];
            quantized_gemm(qt, &w_raw, n, k, &act, m, &mut cpu_out, None, None)
                .map_err(|e| format!("CPU ref {name} failed: {e}"))?;
            let gpu_out = self.dispatch_gemm_dp4a(qt, &act, &w_raw, m, n, k)?;
            let stats = compute_parity_stats(&cpu_out, &gpu_out);
            let passed = stats.cosine_similarity >= 0.9999 && stats.max_abs_err <= 5e-2;
            checks.push(VulkanParityCheck {
                kernel: name.to_string(),
                cosine_similarity: stats.cosine_similarity,
                max_abs_err: stats.max_abs_err,
                passed,
            });
        }
        Ok(checks)
    }

    fn dispatch_3buf<P: Copy>(
        &mut self,
        kind: PipelineKind,
        buf0: &GpuBuffer,
        buf1: &GpuBuffer,
        buf2: &GpuBuffer,
        push: &P,
        groups: [u32; 3],
    ) -> Result<(), String> {
        self.dispatch_3buf_handles(kind, buf0.buffer, buf1.buffer, buf2.buffer, push, groups)
    }

    /// Execute RMSNorm over `x[M, K]` and `weight[K]` on the Vulkan compute queue.
    pub fn dispatch_rmsnorm(
        &mut self,
        x: &[f32],
        weight: &[f32],
        m: usize,
        k: usize,
        eps: f32,
    ) -> Result<Vec<f32>, String> {
        if m == 0 || k == 0 || x.len() != m * k || weight.len() != k {
            return Err("Invalid dispatch_rmsnorm dimensions".to_string());
        }
        let buf_x = self.create_storage_buffer(x.len() * 4)?;
        let buf_w = self.create_storage_buffer(weight.len() * 4)?;
        let buf_out = self.create_storage_buffer(x.len() * 4)?;
        buf_x.upload_f32(x)?;
        buf_w.upload_f32(weight)?;
        let push = RmsNormPushConstants {
            m: m as u32,
            k: k as u32,
            eps,
        };
        self.dispatch_3buf(
            PipelineKind::RmsNorm,
            &buf_x,
            &buf_w,
            &buf_out,
            &push,
            [m as u32, 1, 1],
        )?;
        buf_out.download_f32(m * k)
    }

    /// Execute tiled `f32` GEMM `C[M, N] = A[M, K] * B^T[N, K]` on the Vulkan compute queue.
    pub fn dispatch_gemm_f32(
        &mut self,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>, String> {
        if m == 0 || n == 0 || k == 0 || a.len() != m * k || b.len() != n * k {
            return Err("Invalid dispatch_gemm_f32 dimensions".to_string());
        }
        let buf_a = self.create_storage_buffer(a.len() * 4)?;
        let buf_b = self.create_storage_buffer(b.len() * 4)?;
        let buf_c = self.create_storage_buffer(m * n * 4)?;
        buf_a.upload_f32(a)?;
        buf_b.upload_f32(b)?;
        let push = GemmPushConstants {
            m: m as u32,
            n: n as u32,
            k: k as u32,
        };
        self.dispatch_3buf(
            PipelineKind::GemmF32,
            &buf_a,
            &buf_b,
            &buf_c,
            &push,
            [(n as u32).div_ceil(16), (m as u32).div_ceil(16), 1],
        )?;
        buf_c.download_f32(m * n)
    }

    /// Execute GGUF `Q8_0` quantized GEMM `C[M, N] = A[M, K] * dequant_Q8_0(B)[N, K]` on Vulkan.
    pub fn dispatch_gemm_q8_0(
        &mut self,
        a: &[f32],
        b_q8: &[u8],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>, String> {
        if m == 0 || n == 0 || k == 0 || !k.is_multiple_of(32) || a.len() != m * k {
            return Err("Invalid dispatch_gemm_q8_0 dimensions".to_string());
        }
        let expected_bytes = n * (k / 32) * 34;
        if b_q8.len() != expected_bytes {
            return Err(format!(
                "Q8_0 weight buffer length {} != expected {expected_bytes}",
                b_q8.len()
            ));
        }
        let buf_a = self.create_storage_buffer(a.len() * 4)?;
        let buf_b = self.create_storage_buffer(b_q8.len())?;
        let buf_c = self.create_storage_buffer(m * n * 4)?;
        buf_a.upload_f32(a)?;
        buf_b.upload_bytes(b_q8)?;
        let push = GemmPushConstants {
            m: m as u32,
            n: n as u32,
            k: k as u32,
        };
        self.dispatch_3buf(
            PipelineKind::GemmQ8_0,
            &buf_a,
            &buf_b,
            &buf_c,
            &push,
            [(n as u32).div_ceil(16), (m as u32).div_ceil(16), 1],
        )?;
        buf_c.download_f32(m * n)
    }

    fn dispatch_resident_gemm(
        &mut self,
        kind: PipelineKind,
        a: &[f32],
        buf_b: &GpuBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; m * n];
        self.dispatch_resident_gemm_into(kind, a, buf_b.buffer, m, n, k, &mut out)
            .map(|_| ())?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_resident_gemm_into(
        &mut self,
        kind: PipelineKind,
        a: &[f32],
        buf_b_handle: VkBuffer,
        m: usize,
        n: usize,
        k: usize,
        out: &mut [f32],
    ) -> Result<(f64, f64, f64), String> {
        let mut outs = [&mut out[..m * n]];
        self.dispatch_group_resident_gemms_into(&[kind], a, &[buf_b_handle], m, &[n], k, &mut outs)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_group_resident_gemms_into(
        &mut self,
        kinds: &[PipelineKind],
        a: &[f32],
        buf_b_handles: &[VkBuffer],
        m: usize,
        n_list: &[usize],
        k: usize,
        outs: &mut [&mut [f32]],
    ) -> Result<(f64, f64, f64), String> {
        let count = kinds.len();
        if count == 0
            || count > MAX_GROUP_SLOTS
            || buf_b_handles.len() != count
            || n_list.len() != count
            || outs.len() != count
        {
            return Err("Invalid dispatch_group_resident_gemms_into group length".to_string());
        }

        let a_bytes = std::mem::size_of_val(a);
        let align = self.min_ssbo_align.max(16);
        let mut c_offsets = [0usize; MAX_GROUP_SLOTS];
        let mut c_total = 0usize;
        for (slot, &n) in n_list.iter().enumerate() {
            let aligned_off = c_total.next_multiple_of(align);
            c_offsets[slot] = aligned_off;
            c_total = aligned_off
                .checked_add(m * n * std::mem::size_of::<f32>())
                .ok_or_else(|| "scratch_c size overflow".to_string())?;
        }

        let needs_aq = kinds.iter().any(|kind| kind.uses_prequant_q8_k());
        if needs_aq && !k.is_multiple_of(256) {
            return Err(format!(
                "K={k} must be a multiple of 256 for Q8_K pre-quant"
            ));
        }

        if self
            .scratch_a
            .as_ref()
            .is_none_or(|b| b.byte_len < a_bytes + 4)
        {
            let next_a = self.create_mapped_scratch_buffer(a_bytes)?;
            if let Some(old) = self.scratch_a.replace(next_a) {
                self.invalidate_buffer_handle(old.buffer);
            }
        }
        if needs_aq {
            let aq_bytes = m * (k / 256) * K_QUANT_AQ_UINTS_PER_BLOCK * std::mem::size_of::<u32>();
            if self
                .scratch_aq
                .as_ref()
                .is_none_or(|b| b.byte_len < aq_bytes + 4)
            {
                let next_aq = self.create_device_local_scratch_buffer(aq_bytes)?;
                if let Some(old) = self.scratch_aq.replace(next_aq) {
                    self.invalidate_buffer_handle(old.buffer);
                }
            }
        }
        if self
            .scratch_c
            .as_ref()
            .is_none_or(|b| b.byte_len < c_total + 4)
        {
            let next_c = self.create_mapped_readback_buffer(c_total)?;
            if let Some(old) = self.scratch_c.replace(next_c) {
                self.invalidate_buffer_handle(old.buffer);
            }
        }

        let t0 = Instant::now();
        let buf_a_handle = {
            let buf_a = self.scratch_a.as_ref().unwrap();
            buf_a.upload_f32(a)?;
            buf_a.buffer
        };
        let buf_aq_handle = needs_aq.then(|| self.scratch_aq.as_ref().unwrap().buffer);
        let buf_c_handle = self.scratch_c.as_ref().unwrap().buffer;
        let t1 = Instant::now();

        let quant_op = buf_aq_handle.map(|aq| (buf_a_handle, aq, [(k / 256) as u32, m as u32, 1]));
        let mut gemms = Vec::with_capacity(count);
        for slot in 0..count {
            let kind = kinds[slot];
            let n = n_list[slot];
            let b0 = if kind.uses_prequant_q8_k() {
                buf_aq_handle.unwrap()
            } else {
                buf_a_handle
            };
            let push = GemmPushConstants {
                m: m as u32,
                n: n as u32,
                k: k as u32,
            };
            let groups = if kind.uses_prequant_q8_k() {
                [
                    (n as u32).div_ceil(4),
                    (m as u32).div_ceil(K_QUANT_TILE_M),
                    1,
                ]
            } else if matches!(
                kind,
                PipelineKind::GemvQ8_0Dp4a | PipelineKind::GemmQ4_0Dp4a
            ) {
                [
                    (n as u32).div_ceil(DP4A_TILE_N),
                    (m as u32).div_ceil(DP4A_TILE_M),
                    1,
                ]
            } else {
                [(n as u32).div_ceil(16), (m as u32).div_ceil(16), 1]
            };
            gemms.push((
                kind,
                b0,
                buf_b_handles[slot],
                buf_c_handle,
                c_offsets[slot] as u64,
                push,
                groups,
            ));
        }

        self.dispatch_quant_and_gemms(quant_op, &gemms)?;
        let t2 = Instant::now();
        let buf_c = self.scratch_c.as_ref().unwrap();
        for (slot, out) in outs.iter_mut().enumerate() {
            buf_c.download_from_offset(c_offsets[slot], &mut out[..m * n_list[slot]])?;
        }
        let t3 = Instant::now();
        Ok((
            (t1 - t0).as_secs_f64() * 1000.0,
            (t2 - t1).as_secs_f64() * 1000.0,
            (t3 - t2).as_secs_f64() * 1000.0,
        ))
    }

    #[allow(clippy::type_complexity)]
    fn dispatch_quant_and_gemms(
        &mut self,
        quant_op: Option<(VkBuffer, VkBuffer, [u32; 3])>,
        gemms: &[(
            PipelineKind,
            VkBuffer,
            VkBuffer,
            VkBuffer,
            u64,
            GemmPushConstants,
            [u32; 3],
        )],
    ) -> Result<(), String> {
        if let Some((buf_a, buf_aq, _)) = quant_op {
            self.bind_slot(PipelineKind::QuantAQ8K, 0, buf_a, 0, buf_aq, None);
        }
        for (slot, &(kind, b0, b1, b2, b2_off, _, _)) in gemms.iter().enumerate() {
            self.bind_slot(kind, slot, b0, 0, b1, Some((b2, b2_off)));
        }

        let begin_info = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: std::ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: std::ptr::null(),
        };
        let gpu_barrier = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: std::ptr::null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
        };
        let host_barrier = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: std::ptr::null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_HOST_READ_BIT,
        };

        unsafe {
            let rc = (self.dev_fns.reset_command_buffer)(self.command_buffer, 0);
            if rc != VK_SUCCESS {
                return Err(format!("vkResetCommandBuffer failed (rc={rc})"));
            }
            let rc = (self.dev_fns.begin_command_buffer)(self.command_buffer, &begin_info);
            if rc != VK_SUCCESS {
                return Err(format!("vkBeginCommandBuffer failed (rc={rc})"));
            }
            if let Some((_, _, q_groups)) = quant_op {
                let first = &gemms[0].5;
                let pipe = self.pipeline(PipelineKind::QuantAQ8K);
                let set = self.desc_sets[PipelineKind::QuantAQ8K.index()][0];
                let q_push = GemmPushConstants {
                    m: first.m,
                    n: 0,
                    k: first.k,
                };
                (self.dev_fns.cmd_bind_pipeline)(
                    self.command_buffer,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipe.pipeline,
                );
                (self.dev_fns.cmd_bind_descriptor_sets)(
                    self.command_buffer,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipe.pipeline_layout,
                    0,
                    1,
                    &set,
                    0,
                    std::ptr::null(),
                );
                (self.dev_fns.cmd_push_constants)(
                    self.command_buffer,
                    pipe.pipeline_layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<GemmPushConstants>() as u32,
                    &q_push as *const GemmPushConstants as *const c_void,
                );
                (self.dev_fns.cmd_dispatch)(
                    self.command_buffer,
                    q_groups[0],
                    q_groups[1],
                    q_groups[2],
                );
                (self.dev_fns.cmd_pipeline_barrier)(
                    self.command_buffer,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    &gpu_barrier,
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                );
            }
            // Sibling projections share read-only inputs and write disjoint scratch_c ranges,
            // so no barrier is needed between them (enables SM overlap across Q/K/V and Gate/Up).
            for (slot, &(kind, _, _, _, _, ref push, groups)) in gemms.iter().enumerate() {
                let pipe = self.pipeline(kind);
                let set = self.desc_sets[kind.index()][slot];
                (self.dev_fns.cmd_bind_pipeline)(
                    self.command_buffer,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipe.pipeline,
                );
                (self.dev_fns.cmd_bind_descriptor_sets)(
                    self.command_buffer,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipe.pipeline_layout,
                    0,
                    1,
                    &set,
                    0,
                    std::ptr::null(),
                );
                (self.dev_fns.cmd_push_constants)(
                    self.command_buffer,
                    pipe.pipeline_layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<GemmPushConstants>() as u32,
                    push as *const GemmPushConstants as *const c_void,
                );
                (self.dev_fns.cmd_dispatch)(self.command_buffer, groups[0], groups[1], groups[2]);
            }
            (self.dev_fns.cmd_pipeline_barrier)(
                self.command_buffer,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_HOST_BIT,
                0,
                1,
                &host_barrier,
                0,
                std::ptr::null(),
                0,
                std::ptr::null(),
            );
            let rc = (self.dev_fns.end_command_buffer)(self.command_buffer);
            if rc != VK_SUCCESS {
                return Err(format!("vkEndCommandBuffer failed (rc={rc})"));
            }
            let rc = (self.dev_fns.reset_fences)(self.device, 1, &self.fence);
            if rc != VK_SUCCESS {
                return Err(format!("vkResetFences failed (rc={rc})"));
            }
            let submit_info = VkSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                p_next: std::ptr::null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: std::ptr::null(),
                p_wait_dst_stage_mask: std::ptr::null(),
                command_buffer_count: 1,
                p_command_buffers: &self.command_buffer,
                signal_semaphore_count: 0,
                p_signal_semaphores: std::ptr::null(),
            };
            let rc = (self.dev_fns.queue_submit)(self.queue, 1, &submit_info, self.fence);
            if rc != VK_SUCCESS {
                return Err(format!("vkQueueSubmit failed (rc={rc})"));
            }
            let rc = (self.dev_fns.wait_for_fences)(self.device, 1, &self.fence, 1, u64::MAX);
            if rc != VK_SUCCESS {
                return Err(format!("vkWaitForFences failed (rc={rc})"));
            }
        }
        Ok(())
    }

    fn invalidate_buffer_handle(&mut self, handle: VkBuffer) {
        if handle == VK_NULL_HANDLE {
            return;
        }
        for row in &mut self.last_bound {
            for entry in row {
                if entry.0 == handle || entry.2 == handle || entry.3 == handle {
                    *entry = (0, 0, 0, 0, 0);
                }
            }
        }
    }

    fn dispatch_3buf_handles<P: Copy>(
        &mut self,
        kind: PipelineKind,
        b0: VkBuffer,
        b1: VkBuffer,
        b2: VkBuffer,
        push: &P,
        groups: [u32; 3],
    ) -> Result<(), String> {
        self.bind_slot(kind, 0, b0, 0, b1, Some((b2, 0)));
        let pipe = self.pipeline(kind);
        let pipe_handle = pipe.pipeline;
        let pipe_layout = pipe.pipeline_layout;
        let set = self.desc_sets[kind.index()][0];

        let begin_info = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: std::ptr::null(),
            flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            p_inheritance_info: std::ptr::null(),
        };
        let barrier = VkMemoryBarrier {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            p_next: std::ptr::null(),
            src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
            dst_access_mask: VK_ACCESS_HOST_READ_BIT,
        };

        let dispatch_res = (|| -> Result<(), String> {
            unsafe {
                let rc = (self.dev_fns.reset_command_buffer)(self.command_buffer, 0);
                if rc != VK_SUCCESS {
                    return Err(format!("vkResetCommandBuffer failed (rc={rc})"));
                }
                let rc = (self.dev_fns.begin_command_buffer)(self.command_buffer, &begin_info);
                if rc != VK_SUCCESS {
                    return Err(format!("vkBeginCommandBuffer failed (rc={rc})"));
                }
                (self.dev_fns.cmd_bind_pipeline)(
                    self.command_buffer,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipe_handle,
                );
                (self.dev_fns.cmd_bind_descriptor_sets)(
                    self.command_buffer,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipe_layout,
                    0,
                    1,
                    &set,
                    0,
                    std::ptr::null(),
                );
                (self.dev_fns.cmd_push_constants)(
                    self.command_buffer,
                    pipe_layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<P>() as u32,
                    push as *const P as *const c_void,
                );
                (self.dev_fns.cmd_dispatch)(self.command_buffer, groups[0], groups[1], groups[2]);
                (self.dev_fns.cmd_pipeline_barrier)(
                    self.command_buffer,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    0,
                    1,
                    &barrier,
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                );
                let rc = (self.dev_fns.end_command_buffer)(self.command_buffer);
                if rc != VK_SUCCESS {
                    return Err(format!("vkEndCommandBuffer failed (rc={rc})"));
                }
                let rc = (self.dev_fns.reset_fences)(self.device, 1, &self.fence);
                if rc != VK_SUCCESS {
                    return Err(format!("vkResetFences failed (rc={rc})"));
                }
                let submit_info = VkSubmitInfo {
                    s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    p_next: std::ptr::null(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: std::ptr::null(),
                    p_wait_dst_stage_mask: std::ptr::null(),
                    command_buffer_count: 1,
                    p_command_buffers: &self.command_buffer,
                    signal_semaphore_count: 0,
                    p_signal_semaphores: std::ptr::null(),
                };
                let rc = (self.dev_fns.queue_submit)(self.queue, 1, &submit_info, self.fence);
                if rc != VK_SUCCESS {
                    return Err(format!("vkQueueSubmit failed (rc={rc})"));
                }
                let rc = (self.dev_fns.wait_for_fences)(self.device, 1, &self.fence, 1, u64::MAX);
                if rc != VK_SUCCESS {
                    return Err(format!("vkWaitForFences failed (rc={rc})"));
                }
            }
            Ok(())
        })();

        dispatch_res
    }
}

fn compute_weight_cache_limits(
    props: &VkPhysicalDeviceProperties,
    mem_props: &VkPhysicalDeviceMemoryProperties,
    free_device_local_bytes: Option<u64>,
) -> (usize, usize) {
    let max_allocs = props.limits.max_memory_allocation_count as usize;
    let max_entries = if max_allocs > 0 {
        (max_allocs / 2).clamp(64, 1024)
    } else {
        512
    };

    const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: u32 = 0x0000_0001;
    let heap_count = (mem_props.memory_heap_count as usize).min(16);
    let device_local_heap_bytes = mem_props.memory_heaps[..heap_count]
        .iter()
        .filter(|h| (h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0)
        .map(|h| h.size)
        .max()
        .unwrap_or(0);
    let effective_heap_bytes = free_device_local_bytes.unwrap_or(device_local_heap_bytes);

    let default_mib = match props.device_type {
        VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => {
            ((effective_heap_bytes / 2) / (1024 * 1024)).clamp(512, 2048) as usize
        }
        VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => {
            ((effective_heap_bytes / 4) / (1024 * 1024)).clamp(128, 512) as usize
        }
        _ => 256usize,
    };
    let configured_mib = std::env::var("POCKETNPU_VK_CACHE_MIB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&m| m >= 16)
        .unwrap_or(default_mib);
    let mut max_bytes = configured_mib.saturating_mul(1024 * 1024);
    if effective_heap_bytes > 0 {
        let divisor = if props.device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU {
            2u64
        } else {
            4u64
        };
        let heap_cap = ((effective_heap_bytes / divisor) as usize).max(64 * 1024 * 1024);
        max_bytes = max_bytes.min(heap_cap);
    }
    (max_bytes, max_entries)
}

fn weight_signature(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let mix = |acc: &mut u64, slice: &[u8]| {
        for &b in slice {
            *acc ^= b as u64;
            *acc = acc.wrapping_mul(0x0100_0000_01b3);
        }
    };
    let head = &bytes[..bytes.len().min(32)];
    mix(&mut h, head);
    if bytes.len() > 64 {
        let mid = bytes.len() / 2;
        mix(&mut h, &bytes[mid - 16..mid + 16]);
        mix(&mut h, &bytes[bytes.len() - 32..]);
    }
    h
}

/// Transformer `PrefillGemmBackend` adapter backed by `VulkanContext` + persistent GPU weight cache.
pub struct VulkanPrefillBackend {
    pub ctx: VulkanContext,
    pub min_m: usize,
    pub dispatches: usize,
    pub batched_groups: usize,
    pub weight_upload_ms: f64,
    pub dispatch_ms: f64,
    pub a_upload_ms: f64,
    pub gpu_exec_ms: f64,
    pub c_download_ms: f64,
}

impl VulkanPrefillBackend {
    pub fn new(min_m: usize) -> Result<Self, String> {
        Ok(Self {
            ctx: VulkanContext::new()?,
            min_m: min_m.max(2),
            dispatches: 0,
            batched_groups: 0,
            weight_upload_ms: 0.0,
            dispatch_ms: 0.0,
            a_upload_ms: 0.0,
            gpu_exec_ms: 0.0,
            c_download_ms: 0.0,
        })
    }

    /// Returns `(cached_bytes, max_cache_bytes, evictions, hits, misses)`.
    pub fn cache_stats(&self) -> (usize, usize, usize, usize, usize) {
        let c = &self.ctx.weight_cache;
        (c.total_bytes, c.max_bytes, c.evictions, c.hits, c.misses)
    }

    /// Returns `(cache_policy, stream_misses, stream_allocs, batched_groups)`.
    pub fn offload_stats(&self) -> (CachePolicy, usize, usize, usize) {
        (
            self.ctx.cache_policy,
            self.ctx.stream_misses,
            self.ctx.stream_allocs,
            self.batched_groups,
        )
    }

    fn resolve_kind_and_bytes(
        &self,
        quant: QuantType,
        weights_raw: &[u8],
        rows: usize,
        cols: usize,
    ) -> Option<PipelineKind> {
        let kind = match quant {
            QuantType::Q8_0 if cols.is_multiple_of(32) && self.ctx.dp4a_supported => {
                PipelineKind::GemvQ8_0Dp4a
            }
            QuantType::Q8_0 if cols.is_multiple_of(32) => PipelineKind::GemmQ8_0,
            QuantType::Q4_0 if cols.is_multiple_of(32) && self.ctx.dp4a_supported => {
                PipelineKind::GemmQ4_0Dp4a
            }
            QuantType::Q4_K if cols.is_multiple_of(256) && self.ctx.dp4a_supported => {
                PipelineKind::GemmQ4KDp4a
            }
            QuantType::Q5_K if cols.is_multiple_of(256) && self.ctx.dp4a_supported => {
                PipelineKind::GemmQ5KDp4a
            }
            QuantType::Q6_K if cols.is_multiple_of(256) && self.ctx.dp4a_supported => {
                PipelineKind::GemmQ6KDp4a
            }
            QuantType::F32 => PipelineKind::GemmF32,
            _ => return None,
        };
        let expected_bytes = match kind {
            PipelineKind::GemmQ8_0 | PipelineKind::GemvQ8_0Dp4a => {
                rows.checked_mul(cols / 32)?.checked_mul(34)?
            }
            PipelineKind::GemmQ4_0Dp4a => rows.checked_mul(cols / 32)?.checked_mul(18)?,
            PipelineKind::GemmQ4KDp4a => rows.checked_mul(cols / 256)?.checked_mul(144)?,
            PipelineKind::GemmQ5KDp4a => rows.checked_mul(cols / 256)?.checked_mul(176)?,
            PipelineKind::GemmQ6KDp4a => rows.checked_mul(cols / 256)?.checked_mul(210)?,
            PipelineKind::GemmF32 => rows.checked_mul(cols)?.checked_mul(4)?,
            PipelineKind::RmsNorm | PipelineKind::QuantAQ8K => return None,
        };
        (weights_raw.len() == expected_bytes
            && self.ctx.weight_cache.fits_single(weights_raw.len()))
        .then_some(kind)
    }

    fn resolve_weight_buffer(
        &mut self,
        weights_raw: &[u8],
        allow_stream_slot: bool,
        protected: &[VkBuffer],
    ) -> Option<(VkBuffer, bool)> {
        let key = (
            weights_raw.as_ptr() as usize,
            weights_raw.len(),
            weight_signature(weights_raw),
        );
        if let Some(cached) = self.ctx.weight_cache.get(&key) {
            return Some((cached.buffer, false));
        }

        let stream_reserved = self.ctx.stream_slot.as_ref().map_or(0, |b| b.byte_len);
        let can_pin = match self.ctx.cache_policy {
            CachePolicy::Lru => true,
            CachePolicy::PinFirst => self
                .ctx
                .weight_cache
                .can_insert_without_eviction(weights_raw.len(), stream_reserved),
        };
        if can_pin {
            let t_up = Instant::now();
            let buf = self.ctx.create_cached_weight_buffer(weights_raw).ok()?;
            self.weight_upload_ms += t_up.elapsed().as_secs_f64() * 1000.0;
            let handle = buf.buffer;
            let evicted = self.ctx.weight_cache.insert(key, weights_raw.len(), buf);
            for gone in evicted {
                self.ctx.invalidate_buffer_handle(gone.buffer);
                drop(gone);
            }
            return Some((handle, false));
        }
        if !allow_stream_slot {
            return None;
        }
        let t_up = Instant::now();
        let handle = self
            .ctx
            .upload_into_stream_slot(weights_raw, protected)
            .ok()?;
        self.weight_upload_ms += t_up.elapsed().as_secs_f64() * 1000.0;
        self.ctx.weight_cache.misses += 1;
        self.ctx.stream_misses += 1;
        Some((handle, true))
    }
}

impl PrefillGemmBackend for VulkanPrefillBackend {
    fn try_gemm(
        &mut self,
        quant: QuantType,
        weights_raw: &[u8],
        rows: usize,
        cols: usize,
        act_f32_m: &[f32],
        m_rows: usize,
        out_m: &mut [f32],
    ) -> Option<()> {
        if m_rows < self.min_m || rows == 0 || cols == 0 {
            return None;
        }
        let kind = self.resolve_kind_and_bytes(quant, weights_raw, rows, cols)?;
        if act_f32_m.len() < m_rows.checked_mul(cols)? || out_m.len() < m_rows.checked_mul(rows)? {
            return None;
        }
        let (buf_b_handle, _) = self.resolve_weight_buffer(weights_raw, true, &[])?;
        let t_d = Instant::now();
        let (a_ms, g_ms, c_ms) = self
            .ctx
            .dispatch_resident_gemm_into(
                kind,
                &act_f32_m[..m_rows * cols],
                buf_b_handle,
                m_rows,
                rows,
                cols,
                out_m,
            )
            .ok()?;
        self.dispatch_ms += t_d.elapsed().as_secs_f64() * 1000.0;
        self.a_upload_ms += a_ms;
        self.gpu_exec_ms += g_ms;
        self.c_download_ms += c_ms;
        self.dispatches += 1;
        Some(())
    }

    fn try_gemm_group(
        &mut self,
        projections: &[GemmProjection<'_>],
        act_f32_m: &[f32],
        m_rows: usize,
        outs: &mut [&mut [f32]],
    ) -> Option<()> {
        let count = projections.len();
        if count == 0 || count > MAX_GROUP_SLOTS || count != outs.len() || m_rows < self.min_m {
            return None;
        }
        let cols = projections[0].cols;
        if cols == 0 || act_f32_m.len() < m_rows.checked_mul(cols)? {
            return None;
        }
        let mut kinds = [PipelineKind::GemmF32; MAX_GROUP_SLOTS];
        let mut n_list = [0usize; MAX_GROUP_SLOTS];
        for (i, p) in projections.iter().enumerate() {
            if p.rows == 0 || p.cols != cols || outs[i].len() < m_rows.checked_mul(p.rows)? {
                return None;
            }
            kinds[i] = self.resolve_kind_and_bytes(p.quant, p.weights_raw, p.rows, p.cols)?;
            n_list[i] = p.rows;
        }

        // Pin as many projections as fit; allow at most one stream-slot projection per batched
        // command buffer (if >= 2 miss and overflow pinned VRAM, execute sequentially instead).
        let mut handles = [VK_NULL_HANDLE; MAX_GROUP_SLOTS];
        let mut used_stream_slot = false;
        let mut resolved_count = 0usize;
        for (i, p) in projections.iter().enumerate() {
            let allow_stream = !used_stream_slot;
            if let Some((h, streamed)) =
                self.resolve_weight_buffer(p.weights_raw, allow_stream, &handles[..resolved_count])
            {
                handles[i] = h;
                if streamed {
                    used_stream_slot = true;
                }
                resolved_count += 1;
            } else {
                // Flush the already-resolved prefix (which holds the streamed matrix) so we never
                // upload it twice, then run the remaining overflow projection(s) sequentially.
                if resolved_count > 0 {
                    let t_d = Instant::now();
                    let (a_ms, g_ms, c_ms) = self
                        .ctx
                        .dispatch_group_resident_gemms_into(
                            &kinds[..resolved_count],
                            &act_f32_m[..m_rows * cols],
                            &handles[..resolved_count],
                            m_rows,
                            &n_list[..resolved_count],
                            cols,
                            &mut outs[..resolved_count],
                        )
                        .ok()?;
                    self.dispatch_ms += t_d.elapsed().as_secs_f64() * 1000.0;
                    self.a_upload_ms += a_ms;
                    self.gpu_exec_ms += g_ms;
                    self.c_download_ms += c_ms;
                    self.dispatches += resolved_count;
                    if resolved_count > 1 {
                        self.batched_groups += 1;
                    }
                }
                for j in resolved_count..count {
                    let pj = projections[j];
                    self.try_gemm(
                        pj.quant,
                        pj.weights_raw,
                        pj.rows,
                        pj.cols,
                        act_f32_m,
                        m_rows,
                        outs[j],
                    )?;
                }
                return Some(());
            }
        }

        let t_d = Instant::now();
        let (a_ms, g_ms, c_ms) = self
            .ctx
            .dispatch_group_resident_gemms_into(
                &kinds[..count],
                &act_f32_m[..m_rows * cols],
                &handles[..count],
                m_rows,
                &n_list[..count],
                cols,
                outs,
            )
            .ok()?;
        self.dispatch_ms += t_d.elapsed().as_secs_f64() * 1000.0;
        self.a_upload_ms += a_ms;
        self.gpu_exec_ms += g_ms;
        self.c_download_ms += c_ms;
        self.dispatches += count;
        if count > 1 {
            self.batched_groups += 1;
        }
        Some(())
    }
}

fn create_compute_pipeline(
    device: VkDevice,
    dev_fns: &DeviceFns,
    spv_bytes: &[u8],
    num_storage_buffers: u32,
    push_constant_size: u32,
) -> Result<ComputePipeline, String> {
    if !spv_bytes.len().is_multiple_of(4) || spv_bytes.is_empty() {
        return Err("Invalid SPIR-V byte alignment".to_string());
    }
    let words: Vec<u32> = spv_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();

    let sm_info = VkShaderModuleCreateInfo {
        s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        p_next: std::ptr::null(),
        flags: 0,
        code_size: spv_bytes.len(),
        p_code: words.as_ptr(),
    };
    let mut shader_module: VkShaderModule = VK_NULL_HANDLE;
    let rc = unsafe {
        (dev_fns.create_shader_module)(device, &sm_info, std::ptr::null(), &mut shader_module)
    };
    if rc != VK_SUCCESS {
        return Err(format!("vkCreateShaderModule failed (rc={rc})"));
    }

    let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..num_storage_buffers)
        .map(|i| VkDescriptorSetLayoutBinding {
            binding: i,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: std::ptr::null(),
        })
        .collect();
    let dsl_info = VkDescriptorSetLayoutCreateInfo {
        s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        p_next: std::ptr::null(),
        flags: 0,
        binding_count: bindings.len() as u32,
        p_bindings: bindings.as_ptr(),
    };
    let mut set_layout: VkDescriptorSetLayout = VK_NULL_HANDLE;
    let rc = unsafe {
        (dev_fns.create_descriptor_set_layout)(device, &dsl_info, std::ptr::null(), &mut set_layout)
    };
    if rc != VK_SUCCESS {
        unsafe { (dev_fns.destroy_shader_module)(device, shader_module, std::ptr::null()) };
        return Err(format!("vkCreateDescriptorSetLayout failed (rc={rc})"));
    }

    let push_range = VkPushConstantRange {
        stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
        offset: 0,
        size: push_constant_size,
    };
    let pl_info = VkPipelineLayoutCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        p_next: std::ptr::null(),
        flags: 0,
        set_layout_count: 1,
        p_set_layouts: &set_layout,
        push_constant_range_count: u32::from(push_constant_size > 0),
        p_push_constant_ranges: if push_constant_size > 0 {
            &push_range
        } else {
            std::ptr::null()
        },
    };
    let mut pipeline_layout: VkPipelineLayout = VK_NULL_HANDLE;
    let rc = unsafe {
        (dev_fns.create_pipeline_layout)(device, &pl_info, std::ptr::null(), &mut pipeline_layout)
    };
    if rc != VK_SUCCESS {
        unsafe {
            (dev_fns.destroy_descriptor_set_layout)(device, set_layout, std::ptr::null());
            (dev_fns.destroy_shader_module)(device, shader_module, std::ptr::null());
        }
        return Err(format!("vkCreatePipelineLayout failed (rc={rc})"));
    }

    let entry_main = b"main\0";
    let stage = VkPipelineShaderStageCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        p_next: std::ptr::null(),
        flags: 0,
        stage: VK_SHADER_STAGE_COMPUTE_BIT,
        module: shader_module,
        p_name: entry_main.as_ptr() as *const c_char,
        p_specialization_info: std::ptr::null(),
    };
    let cp_info = VkComputePipelineCreateInfo {
        s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        p_next: std::ptr::null(),
        flags: 0,
        stage,
        layout: pipeline_layout,
        base_pipeline_handle: VK_NULL_HANDLE,
        base_pipeline_index: -1,
    };
    let mut pipeline: VkPipeline = VK_NULL_HANDLE;
    let rc = unsafe {
        (dev_fns.create_compute_pipelines)(
            device,
            VK_NULL_HANDLE,
            1,
            &cp_info,
            std::ptr::null(),
            &mut pipeline,
        )
    };
    if rc != VK_SUCCESS {
        unsafe {
            (dev_fns.destroy_pipeline_layout)(device, pipeline_layout, std::ptr::null());
            (dev_fns.destroy_descriptor_set_layout)(device, set_layout, std::ptr::null());
            (dev_fns.destroy_shader_module)(device, shader_module, std::ptr::null());
        }
        return Err(format!("vkCreateComputePipelines failed (rc={rc})"));
    }

    Ok(ComputePipeline {
        shader_module,
        set_layout,
        pipeline_layout,
        pipeline,
    })
}

/// Numerical parity verification record comparing Vulkan compute output against CPU reference.
#[derive(Debug, Clone, Serialize)]
pub struct VulkanParityCheck {
    pub kernel: String,
    pub cosine_similarity: f64,
    pub max_abs_err: f32,
    pub passed: bool,
}

/// Measured CPU-vs-Vulkan execution row for a concrete `(M, N, K)` GEMM batch size.
#[derive(Debug, Clone, Serialize)]
pub struct VulkanSweepRow {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub cpu_q8_ms: f64,
    pub vulkan_q8_ms: f64,
    pub vulkan_f32_ms: f64,
    pub vulkan_gflops_q8: f64,
    pub vulkan_faster_than_cpu: bool,
}

/// Complete Phase 7 Vulkan hardware verification and CPU/GPU crossover calibration report.
#[derive(Debug, Clone, Serialize)]
pub struct VulkanBenchReport {
    pub available: bool,
    pub unavailable_reason: Option<String>,
    pub device_name: Option<String>,
    pub device_type: Option<String>,
    pub api_version: Option<String>,
    pub parity_checks: Vec<VulkanParityCheck>,
    pub crossover_m: Option<usize>,
    pub sweep: Vec<VulkanSweepRow>,
    pub recommendation: String,
}

fn deterministic_vec(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 17 + seed * 31) % 257) as f32 - 128.0) / 128.0)
        .collect()
}

fn verify_vulkan_parity(ctx: &mut VulkanContext) -> Result<Vec<VulkanParityCheck>, String> {
    let mut checks = Vec::new();
    let m = 4usize;
    let n = 64usize;
    let k = 128usize;

    // 1. RMSNorm parity
    let x = deterministic_vec(m * k, 1);
    let w = deterministic_vec(k, 2)
        .into_iter()
        .map(|v| v + 1.0)
        .collect::<Vec<_>>();
    let mut cpu_rms = vec![0.0f32; m * k];
    for row in 0..m {
        rmsnorm_into(
            &x[row * k..(row + 1) * k],
            &w,
            1e-5,
            &mut cpu_rms[row * k..(row + 1) * k],
        )
        .map_err(|e| format!("CPU rmsnorm failed: {e:?}"))?;
    }
    let vk_rms = ctx.dispatch_rmsnorm(&x, &w, m, k, 1e-5)?;
    let stats_rms = compute_parity_stats(&cpu_rms, &vk_rms);
    checks.push(VulkanParityCheck {
        kernel: "rmsnorm".to_string(),
        cosine_similarity: stats_rms.cosine_similarity,
        max_abs_err: stats_rms.max_abs_err,
        passed: stats_rms.cosine_similarity >= 0.99999 && stats_rms.max_abs_err <= 1e-4,
    });

    // 2. GEMM f32 parity
    let b_f32 = deterministic_vec(n * k, 3);
    let mut cpu_gemm = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            cpu_gemm[row * n + col] =
                f32_dot_row(&b_f32[col * k..(col + 1) * k], &x[row * k..(row + 1) * k]);
        }
    }
    let vk_gemm = ctx.dispatch_gemm_f32(&x, &b_f32, m, n, k)?;
    let stats_f32 = compute_parity_stats(&cpu_gemm, &vk_gemm);
    checks.push(VulkanParityCheck {
        kernel: "gemm_f32".to_string(),
        cosine_similarity: stats_f32.cosine_similarity,
        max_abs_err: stats_f32.max_abs_err,
        passed: stats_f32.cosine_similarity >= 0.99999 && stats_f32.max_abs_err <= 1e-3,
    });

    // 3. GEMM Q8_0 parity
    let mut b_q8 = Vec::with_capacity(n * (k / 32) * 34);
    for col in 0..n {
        b_q8.extend_from_slice(&quantize_row_to_gguf_q8_0(&b_f32[col * k..(col + 1) * k]));
    }
    let mut cpu_q8 = vec![0.0f32; m * n];
    quantized_gemm(QuantType::Q8_0, &b_q8, n, k, &x, m, &mut cpu_q8, None, None)
        .map_err(|e| format!("CPU Q8_0 parity ref failed: {e:?}"))?;
    let vk_q8 = ctx.dispatch_gemm_q8_0(&x, &b_q8, m, n, k)?;
    let stats_q8 = compute_parity_stats(&cpu_q8, &vk_q8);
    checks.push(VulkanParityCheck {
        kernel: "gemm_q8_0".to_string(),
        cosine_similarity: stats_q8.cosine_similarity,
        max_abs_err: stats_q8.max_abs_err,
        passed: stats_q8.cosine_similarity >= 0.9999 && stats_q8.max_abs_err <= 0.05,
    });

    Ok(checks)
}

/// Run live Vulkan parity checks and sweep `M = 1, 8, 16, 32, 64` against CPU `ClusterPool`
/// prefill to calibrate whether Vulkan GPU offload beats CPU DotProd/NEON on this hardware.
pub fn run_vulkan_benchmarks_and_calibrate() -> VulkanBenchReport {
    let mut ctx = match VulkanContext::new() {
        Ok(c) => c,
        Err(reason) => {
            return VulkanBenchReport {
                available: false,
                unavailable_reason: Some(reason),
                device_name: None,
                device_type: None,
                api_version: None,
                parity_checks: Vec::new(),
                crossover_m: None,
                sweep: Vec::new(),
                recommendation: "Vulkan unavailable; keep CPU asymmetric big+LITTLE prefill."
                    .to_string(),
            };
        }
    };

    let parity_checks = match verify_vulkan_parity(&mut ctx) {
        Ok(p) => p,
        Err(err) => {
            return VulkanBenchReport {
                available: false,
                unavailable_reason: Some(format!("Vulkan parity check failed: {err}")),
                device_name: Some(ctx.device_name.clone()),
                device_type: Some(ctx.device_type.clone()),
                api_version: Some(ctx.api_version.clone()),
                parity_checks: Vec::new(),
                crossover_m: None,
                sweep: Vec::new(),
                recommendation: "Vulkan compute validation failed; fall back to CPU.".to_string(),
            };
        }
    };

    let hw = HardwareProfile::collect();
    let plan = ClusterExecutionPlan::from_hardware(&hw);
    let prefill_cores: Vec<usize> = plan
        .prefill_shares
        .iter()
        .filter(|s| s.weight_permille > 0)
        .map(|s| s.core_id)
        .collect();
    let prefill_weights: Vec<u32> = plan
        .prefill_shares
        .iter()
        .filter(|s| s.weight_permille > 0)
        .map(|s| s.weight_permille)
        .collect();
    let pool = (!prefill_cores.is_empty()).then(|| ClusterPool::new(&prefill_cores));

    let n = 1024usize;
    let k = 1024usize;
    let b_f32 = deterministic_vec(n * k, 11);
    let mut b_q8 = Vec::with_capacity(n * (k / 32) * 34);
    for col in 0..n {
        b_q8.extend_from_slice(&quantize_row_to_gguf_q8_0(&b_f32[col * k..(col + 1) * k]));
    }

    let resident_setup = (|| -> Result<Vec<VulkanSweepRow>, String> {
        let buf_b_q8 = ctx.create_storage_buffer(b_q8.len())?;
        buf_b_q8.upload_bytes(&b_q8)?;
        let buf_b_f32 = ctx.create_storage_buffer(b_f32.len() * 4)?;
        buf_b_f32.upload_f32(&b_f32)?;

        let mut rows = Vec::new();
        for m in [1usize, 8, 16, 32, 64, 128, 256] {
            let a = deterministic_vec(m * k, 20 + m);
            let mut cpu_out = vec![0.0f32; m * n];
            let iters = if m <= 8 { 3 } else { 2 };

            // Warmup CPU
            let _ = quantized_gemm(
                QuantType::Q8_0,
                &b_q8,
                n,
                k,
                &a,
                m,
                &mut cpu_out,
                pool.as_ref(),
                Some(prefill_weights.as_slice()),
            );
            let t_cpu = Instant::now();
            for _ in 0..iters {
                let _ = quantized_gemm(
                    QuantType::Q8_0,
                    &b_q8,
                    n,
                    k,
                    &a,
                    m,
                    &mut cpu_out,
                    pool.as_ref(),
                    Some(prefill_weights.as_slice()),
                );
            }
            let cpu_q8_ms = t_cpu.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            // Warmup Vulkan Q8_0 & f32 (with weights resident on GPU, measuring activation I/O + dispatch)
            let _ = ctx.dispatch_resident_gemm(PipelineKind::GemmQ8_0, &a, &buf_b_q8, m, n, k)?;
            let t_vk_q8 = Instant::now();
            for _ in 0..iters {
                let _ =
                    ctx.dispatch_resident_gemm(PipelineKind::GemmQ8_0, &a, &buf_b_q8, m, n, k)?;
            }
            let vulkan_q8_ms = t_vk_q8.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let _ = ctx.dispatch_resident_gemm(PipelineKind::GemmF32, &a, &buf_b_f32, m, n, k)?;
            let t_vk_f32 = Instant::now();
            for _ in 0..iters {
                let _ =
                    ctx.dispatch_resident_gemm(PipelineKind::GemmF32, &a, &buf_b_f32, m, n, k)?;
            }
            let vulkan_f32_ms = t_vk_f32.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let flops = 2.0 * m as f64 * n as f64 * k as f64;
            let vulkan_gflops_q8 = if vulkan_q8_ms > 0.0 {
                flops / (vulkan_q8_ms * 1e6)
            } else {
                0.0
            };

            rows.push(VulkanSweepRow {
                m,
                n,
                k,
                cpu_q8_ms,
                vulkan_q8_ms,
                vulkan_f32_ms,
                vulkan_gflops_q8,
                vulkan_faster_than_cpu: vulkan_q8_ms < cpu_q8_ms,
            });
        }
        Ok(rows)
    })();

    let sweep = match resident_setup {
        Ok(s) => s,
        Err(err) => {
            return VulkanBenchReport {
                available: false,
                unavailable_reason: Some(format!("Vulkan benchmark sweep failed: {err}")),
                device_name: Some(ctx.device_name.clone()),
                device_type: Some(ctx.device_type.clone()),
                api_version: Some(ctx.api_version.clone()),
                parity_checks,
                crossover_m: None,
                sweep: Vec::new(),
                recommendation: "Vulkan sweep failed; fall back to CPU.".to_string(),
            };
        }
    };

    let crossover_m = sweep
        .iter()
        .find(|r| r.m >= 8 && r.vulkan_faster_than_cpu)
        .map(|r| r.m);
    let recommendation = match crossover_m {
        Some(m) => format!(
            "Offload prefill GEMM to Vulkan ({}) for prompt batch M >= {m}; keep decode (M=1) on CPU.",
            ctx.device_name
        ),
        None => format!(
            "CPU prefill outpaced Vulkan ({}) across M=8..256 for 1024x1024 Q8_0; keep decode & prefill on CPU (pass --vulkan-prefill to force).",
            ctx.device_name
        ),
    };

    VulkanBenchReport {
        available: true,
        unavailable_reason: None,
        device_name: Some(ctx.device_name.clone()),
        device_type: Some(ctx.device_type.clone()),
        api_version: Some(ctx.api_version.clone()),
        parity_checks,
        crossover_m,
        sweep,
        recommendation,
    }
}

/// Format human-readable Phase 7 Vulkan report for CLI & Android UI.
pub fn format_vulkan_report(r: &VulkanBenchReport) -> String {
    let mut out = String::from("=== PocketNPU Phase 7 Vulkan Compute ===\n");
    if !r.available {
        out.push_str(&format!(
            "Status         : Unavailable ({})\n",
            r.unavailable_reason.as_deref().unwrap_or("unknown")
        ));
        out.push_str(&format!("Recommendation : {}\n", r.recommendation));
        return out;
    }
    out.push_str(&format!(
        "Device         : {} [{}] (Vulkan {})\n",
        r.device_name.as_deref().unwrap_or("unknown"),
        r.device_type.as_deref().unwrap_or("unknown"),
        r.api_version.as_deref().unwrap_or("1.1")
    ));
    out.push_str("Parity Checks  :\n");
    for p in &r.parity_checks {
        out.push_str(&format!(
            "  - {:10} cos={:.6}, max_err={:.2e} -> {}\n",
            p.kernel,
            p.cosine_similarity,
            p.max_abs_err,
            if p.passed { "PASS" } else { "FAIL" }
        ));
    }
    out.push_str("CPU vs Vulkan Sweep (N=1024, K=1024, Q8_0 weights resident on GPU):\n");
    for row in &r.sweep {
        out.push_str(&format!(
            "  M={:<2} | CPU_Q8={:6.2} ms | VK_Q8={:6.2} ms ({:6.1} GFLOP/s) | VK_F32={:6.2} ms | winner={}\n",
            row.m,
            row.cpu_q8_ms,
            row.vulkan_q8_ms,
            row.vulkan_gflops_q8,
            row.vulkan_f32_ms,
            if row.vulkan_faster_than_cpu {
                "VULKAN"
            } else {
                "CPU"
            }
        ));
    }
    out.push_str(&format!(
        "Crossover M    : {}\n",
        r.crossover_m
            .map(|m| m.to_string())
            .unwrap_or_else(|| "none (CPU faster up to M=256)".to_string())
    ));
    out.push_str(&format!("Recommendation : {}\n", r.recommendation));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spirv_shaders_embed_and_align() {
        for (name, bytes) in [
            ("gemm_f32", SPIRV_GEMM_F32),
            ("gemm_q8_0", SPIRV_GEMM_Q8_0),
            ("rmsnorm", SPIRV_RMSNORM),
            ("gemv_q8_0_dp4a", SPIRV_GEMV_Q8_0_DP4A),
            ("gemm_q4_0_dp4a", SPIRV_GEMM_Q4_0_DP4A),
            ("gemm_q4_k_dp4a", SPIRV_GEMM_Q4_K_DP4A),
            ("gemm_q5_k_dp4a", SPIRV_GEMM_Q5_K_DP4A),
            ("gemm_q6_k_dp4a", SPIRV_GEMM_Q6_K_DP4A),
        ] {
            assert!(!bytes.is_empty(), "{name} SPIR-V empty");
            assert_eq!(bytes.len() % 4, 0, "{name} SPIR-V length not multiple of 4");
            let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            assert_eq!(magic, 0x0723_0203, "{name} invalid SPIR-V magic");
        }
    }

    #[test]
    fn vulkan_dp4a_self_test_and_single_cmdbuf_sequence_parity() {
        let Ok(mut ctx) = VulkanContext::new() else {
            return;
        };
        if ctx.dp4a_supported {
            let checks = ctx.verify_dp4a_self_test().unwrap();
            assert_eq!(checks.len(), 5);
            for c in &checks {
                eprintln!(
                    "DP4A parity {}: cos={:.6} max_err={:.6} pass={}",
                    c.kernel, c.cosine_similarity, c.max_abs_err, c.passed
                );
                assert!(
                    c.passed,
                    "DP4A {} failed: cos={} max_err={}",
                    c.kernel, c.cosine_similarity, c.max_abs_err
                );
            }
            let hw = HardwareProfile::collect();
            let mut reg = pocketnpu_core::backend::BackendRegistry::discover(&hw);
            assert!(reg.promote_verified_vulkan(
                &ctx.device_name,
                checks.iter().all(|c| c.passed),
                ctx.dp4a_supported,
                "q8_0/q4_k/q5_k DP4A verified",
                false
            ));
            assert_eq!(
                reg.get(pocketnpu_core::backend::BackendKind::VulkanCompute)
                    .unwrap()
                    .support,
                pocketnpu_core::backend::BackendSupportLevel::VerifiedExecution
            );
        }

        // Single-command-buffer RMSNorm -> Q8_0 GEMM sequence matches CPU reference.
        let (m, n, k) = (2usize, 32usize, 128usize);
        let x = deterministic_vec(m * k, 5);
        let nw = deterministic_vec(k, 7)
            .into_iter()
            .map(|v| v.abs() + 0.1)
            .collect::<Vec<_>>();
        let w_f32 = deterministic_vec(n * k, 11);
        let mut w_q8 = Vec::with_capacity(n * (k / 32) * 34);
        for r in 0..n {
            w_q8.extend_from_slice(&quantize_row_to_gguf_q8_0(&w_f32[r * k..(r + 1) * k]));
        }
        let mut norm_cpu = vec![0.0f32; m * k];
        for r in 0..m {
            rmsnorm_into(
                &x[r * k..(r + 1) * k],
                &nw,
                1e-5,
                &mut norm_cpu[r * k..(r + 1) * k],
            )
            .unwrap();
        }
        let mut cpu_out = vec![0.0f32; m * n];
        quantized_gemm(
            QuantType::Q8_0,
            &w_q8,
            n,
            k,
            &norm_cpu,
            m,
            &mut cpu_out,
            None,
            None,
        )
        .unwrap();
        let gpu_out = ctx
            .dispatch_rmsnorm_then_q8_0(&x, &nw, &w_q8, m, n, k, 1e-5)
            .unwrap();
        let stats = compute_parity_stats(&cpu_out, &gpu_out);
        assert!(
            stats.cosine_similarity >= 0.9999 && stats.max_abs_err <= 5e-2,
            "Single-cmdbuf RMSNorm->Q8_0 parity failed: {stats:?}"
        );
    }

    #[test]
    fn vulkan_live_parity_and_crossover_calibration() {
        let report = run_vulkan_benchmarks_and_calibrate();
        eprintln!("{}", format_vulkan_report(&report));
        if report.available {
            assert_eq!(report.parity_checks.len(), 3);
            for check in &report.parity_checks {
                assert!(
                    check.passed,
                    "Vulkan kernel {} failed parity: cos={}, max_err={}",
                    check.kernel, check.cosine_similarity, check.max_abs_err
                );
            }
            assert_eq!(report.sweep.len(), 7);
        }
    }

    #[test]
    fn vulkan_prefill_backend_executes_q8_0_and_f32_with_cpu_parity() {
        let Ok(mut backend) = VulkanPrefillBackend::new(8) else {
            return;
        };
        let m = 8usize;
        let n = 64usize;
        let k = 128usize;
        let act = deterministic_vec(m * k, 7);
        let b_f32 = deterministic_vec(n * k, 9);
        let mut b_q8 = Vec::with_capacity(n * (k / 32) * 34);
        for col in 0..n {
            b_q8.extend_from_slice(&quantize_row_to_gguf_q8_0(&b_f32[col * k..(col + 1) * k]));
        }

        let mut cpu_out = vec![0.0f32; m * n];
        let mut gpu_out = vec![0.0f32; m * n];
        quantized_gemm(
            QuantType::Q8_0,
            &b_q8,
            n,
            k,
            &act,
            m,
            &mut cpu_out,
            None,
            None,
        )
        .unwrap();
        assert!(backend
            .try_gemm(QuantType::Q8_0, &b_q8, n, k, &act, m, &mut gpu_out)
            .is_some());
        assert_eq!(backend.dispatches, 1);
        let stats = compute_parity_stats(&cpu_out, &gpu_out);
        assert!(
            stats.cosine_similarity >= 0.9999,
            "VulkanPrefillBackend Q8_0 parity failed: {stats:?}"
        );
        // M=1 must cleanly decline offload and stay on CPU.
        assert!(backend
            .try_gemm(
                QuantType::Q8_0,
                &b_q8,
                n,
                k,
                &act[..k],
                1,
                &mut gpu_out[..n]
            )
            .is_none());
    }

    #[test]
    fn lru_weight_cache_respects_entry_and_byte_budgets() {
        let mut cache = LruWeightCache::new(100, 3);
        let k0 = (1usize, 40usize, 100u64);
        let k1 = (2usize, 40usize, 101u64);
        let k2 = (3usize, 40usize, 102u64);
        let k3 = (4usize, 30usize, 103u64);

        assert!(cache.fits_single(100));
        assert!(!cache.fits_single(101));

        assert!(cache.insert(k0, 40, "w0").is_empty());
        assert!(cache.insert(k1, 40, "w1").is_empty());
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.total_bytes, 80);

        // Touch k0 so k1 becomes least recently used.
        assert_eq!(cache.get(&k0).copied(), Some("w0"));
        assert_eq!(cache.hits, 1);

        // Inserting k2 (40B) pushes total to 120B > 100B, evicting only k1.
        let evicted = cache.insert(k2, 40, "w2");
        assert_eq!(evicted, vec!["w1"]);
        assert!(cache.contains(&k0));
        assert!(!cache.contains(&k1));
        assert!(cache.contains(&k2));
        assert_eq!(cache.total_bytes, 80);
        assert_eq!(cache.evictions, 1);

        // Inserting k3 (30B) pushes total to 110B > 100B, evicting k0 (older than k2).
        let evicted2 = cache.insert(k3, 30, "w3");
        assert_eq!(evicted2, vec!["w0"]);
        assert!(!cache.contains(&k0));
        assert!(cache.contains(&k2));
        assert!(cache.contains(&k3));
        assert_eq!(cache.total_bytes, 70);

        // Replacing existing key k2 must not double-count bytes.
        let replaced = cache.insert(k2, 40, "w2-new");
        assert_eq!(replaced, vec!["w2"]);
        assert_eq!(cache.total_bytes, 70);
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn vulkan_prefill_backend_lru_cache_handles_many_matrices() {
        let Ok(mut backend) = VulkanPrefillBackend::new(4) else {
            return;
        };
        let m = 4usize;
        let n = 16usize;
        let k = 32usize;
        let act = deterministic_vec(m * k, 13);
        let b_f32 = deterministic_vec(n * k, 17);
        let mut weights = Vec::new();
        for idx in 0..72usize {
            let mut row_scaled = Vec::with_capacity(n * k);
            for (j, &v) in b_f32.iter().enumerate() {
                row_scaled.push(v * (1.0 + ((idx + j) % 5) as f32 * 0.05));
            }
            let mut q8 = Vec::with_capacity(n * 34);
            for col in 0..n {
                q8.extend_from_slice(&quantize_row_to_gguf_q8_0(
                    &row_scaled[col * k..(col + 1) * k],
                ));
            }
            weights.push(q8);
        }

        // More than 64 distinct weight matrices stay resident without wiping the cache at 64.
        let mut out = vec![0.0f32; m * n];
        for w in &weights {
            assert!(backend
                .try_gemm(QuantType::Q8_0, w, n, k, &act, m, &mut out)
                .is_some());
        }
        assert_eq!(backend.ctx.weight_cache.len(), 72);
        assert_eq!(backend.ctx.weight_cache.evictions, 0);

        // Shrink budget to force single-buffer LRU eviction & descriptor invalidation on live GPU buffers.
        let displaced = backend.ctx.weight_cache.set_limits(4096, 4);
        for gone in displaced {
            backend.ctx.invalidate_buffer_handle(gone.buffer);
            drop(gone);
        }
        assert!(backend.ctx.weight_cache.len() <= 4);

        let mut cpu_ref = vec![0.0f32; m * n];
        quantized_gemm(
            QuantType::Q8_0,
            &weights[0],
            n,
            k,
            &act,
            m,
            &mut cpu_ref,
            None,
            None,
        )
        .unwrap();
        assert!(backend
            .try_gemm(QuantType::Q8_0, &weights[0], n, k, &act, m, &mut out)
            .is_some());
        let stats = compute_parity_stats(&cpu_ref, &out);
        assert!(
            stats.cosine_similarity >= 0.9999,
            "LRU re-upload Q8_0 parity failed: {stats:?}"
        );
    }

    #[test]
    fn pin_first_cache_preserves_prefix_under_cyclic_overflow() {
        let mut cache = LruWeightCache::new(100, 10);
        assert!(cache.can_insert_without_eviction(40, 0));
        assert!(cache.insert((1, 40, 1), 40, "l0").is_empty());
        assert!(cache.insert((2, 40, 2), 40, "l1").is_empty());
        assert!(!cache.can_insert_without_eviction(40, 0));
        let evicted = cache.evict_to_fit_reserve(30, |&v| v == "l0");
        assert_eq!(evicted, vec!["l1"]);
        assert!(cache.contains(&(1, 40, 1)));
        assert_eq!(cache.total_bytes, 40);
    }

    #[test]
    fn vulkan_batched_group_dp4a_and_pin_stream_slot_match_cpu() {
        let Ok(mut backend) = VulkanPrefillBackend::new(8) else {
            return;
        };
        if !backend.ctx.dp4a_supported {
            return;
        }
        let m = 18usize;
        let k = 256usize;
        let n_list = [32usize, 16, 48];
        let act = deterministic_vec(m * k, 41);
        let q4_w: Vec<u8> = (0..n_list[0])
            .flat_map(|r| quantize_row_to_gguf_q4_k(&deterministic_vec(k, 100 + r)))
            .collect();
        let q5_w: Vec<u8> = (0..n_list[1])
            .flat_map(|r| quantize_row_to_gguf_q5_k(&deterministic_vec(k, 200 + r)))
            .collect();
        let q6_w: Vec<u8> = (0..n_list[2])
            .flat_map(|r| quantize_row_to_gguf_q6_k(&deterministic_vec(k, 300 + r)))
            .collect();
        let projs = [
            GemmProjection {
                quant: QuantType::Q4_K,
                weights_raw: &q4_w,
                rows: n_list[0],
                cols: k,
            },
            GemmProjection {
                quant: QuantType::Q5_K,
                weights_raw: &q5_w,
                rows: n_list[1],
                cols: k,
            },
            GemmProjection {
                quant: QuantType::Q6_K,
                weights_raw: &q6_w,
                rows: n_list[2],
                cols: k,
            },
        ];
        let mut o0 = vec![0.0f32; m * n_list[0]];
        let mut o1 = vec![0.0f32; m * n_list[1]];
        let mut o2 = vec![0.0f32; m * n_list[2]];
        assert!(backend
            .try_gemm_group(&projs, &act, m, &mut [&mut o0, &mut o1, &mut o2])
            .is_some());
        assert_eq!(backend.batched_groups, 1);
        assert_eq!(backend.dispatches, 3);

        for (p, gpu_out) in projs.iter().zip([&o0, &o1, &o2]) {
            let mut cpu_ref = vec![0.0f32; m * p.rows];
            quantized_gemm(
                p.quant,
                p.weights_raw,
                p.rows,
                p.cols,
                &act,
                m,
                &mut cpu_ref,
                None,
                None,
            )
            .unwrap();
            let stats = compute_parity_stats(&cpu_ref, gpu_out);
            assert!(
                stats.cosine_similarity >= 0.9999 && stats.max_abs_err <= 5e-2,
                "Batched group {:?} parity failed: {stats:?}",
                p.quant
            );
        }

        // Force PinFirst overflow so q6_w streams via stream_slot while q4_w stays pinned.
        backend.ctx.cache_policy = CachePolicy::PinFirst;
        backend.ctx.weight_cache.max_bytes = q4_w.len() + q6_w.len() + 128;
        let _ = backend.ctx.weight_cache.clear();
        backend.ctx.stream_slot = None;
        backend.ctx.stream_misses = 0;
        backend.ctx.stream_allocs = 0;
        assert!(backend
            .try_gemm(QuantType::Q4_K, &q4_w, n_list[0], k, &act, m, &mut o0)
            .is_some());
        assert!(backend
            .try_gemm(QuantType::Q5_K, &q5_w, n_list[1], k, &act, m, &mut o1)
            .is_some());
        assert!(backend
            .try_gemm(QuantType::Q6_K, &q6_w, n_list[2], k, &act, m, &mut o2)
            .is_some());
        // Calling Q6_K again must reuse stream_slot (zero extra allocations), while Q4_K hits pinned cache.
        let hits_before = backend.ctx.weight_cache.hits;
        let allocs_after_first_stream = backend.ctx.stream_allocs;
        assert!(backend
            .try_gemm(QuantType::Q4_K, &q4_w, n_list[0], k, &act, m, &mut o0)
            .is_some());
        assert!(backend
            .try_gemm(QuantType::Q6_K, &q6_w, n_list[2], k, &act, m, &mut o2)
            .is_some());
        assert!(backend.ctx.weight_cache.hits > hits_before);
        assert_eq!(backend.ctx.stream_allocs, allocs_after_first_stream);
        assert!(backend.ctx.stream_misses >= 2);
    }
}
