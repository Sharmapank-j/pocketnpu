//! Zero-dependency Vulkan 1.1 dynamic loader (`vulkan-1.dll` on Windows, `libvulkan.so` on Android/Linux)
//! and `#[repr(C)]` FFI bindings targeting compute shader dispatch.

#![allow(non_camel_case_types, dead_code)]

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};

pub type VkResult = i32;
pub type VkInstance = *mut c_void;
pub type VkPhysicalDevice = *mut c_void;
pub type VkDevice = *mut c_void;
pub type VkQueue = *mut c_void;
pub type VkCommandBuffer = *mut c_void;

pub type VkCommandPool = u64;
pub type VkFence = u64;
pub type VkBuffer = u64;
pub type VkDeviceMemory = u64;
pub type VkShaderModule = u64;
pub type VkDescriptorSetLayout = u64;
pub type VkPipelineLayout = u64;
pub type VkPipeline = u64;
pub type VkDescriptorPool = u64;
pub type VkDescriptorSet = u64;

pub const VK_SUCCESS: VkResult = 0;
pub const VK_NULL_HANDLE: u64 = 0;
pub const VK_WHOLE_SIZE: u64 = u64::MAX;
pub const VK_API_VERSION_1_1: u32 = (1 << 22) | (1 << 12);

pub const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
pub const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
pub const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
pub const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
pub const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
pub const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
pub const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
pub const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
pub const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
pub const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
pub const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
pub const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
pub const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1_000_059_000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2: u32 = 1_000_059_006;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT: u32 = 1_000_237_000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR: u32 =
    1_000_280_000;

pub const VK_PHYSICAL_DEVICE_TYPE_OTHER: u32 = 0;
pub const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
pub const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
pub const VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: u32 = 3;
pub const VK_PHYSICAL_DEVICE_TYPE_CPU: u32 = 4;

pub const VK_QUEUE_COMPUTE_BIT: u32 = 0x0000_0002;
pub const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: u32 = 0x0000_0001;
pub const VK_BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 0x0000_0002;
pub const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x0000_0020;
pub const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;

pub const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x0000_0001;
pub const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x0000_0002;
pub const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x0000_0004;
pub const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: u32 = 0x0000_0008;

pub const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x0000_0020;
pub const VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT: u32 = 0x0000_0001;
pub const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 0x0000_0002;
pub const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 0x0000_0001;
pub const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;

pub const VK_ACCESS_SHADER_READ_BIT: u32 = 0x0000_0020;
pub const VK_ACCESS_SHADER_WRITE_BIT: u32 = 0x0000_0040;
pub const VK_ACCESS_TRANSFER_READ_BIT: u32 = 0x0000_0800;
pub const VK_ACCESS_TRANSFER_WRITE_BIT: u32 = 0x0000_1000;
pub const VK_ACCESS_HOST_READ_BIT: u32 = 0x0000_2000;
pub const VK_ACCESS_HOST_WRITE_BIT: u32 = 0x0000_4000;
pub const VK_PIPELINE_STAGE_TRANSFER_BIT: u32 = 0x0000_1000;
pub const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: u32 = 0x0000_0800;
pub const VK_PIPELINE_STAGE_HOST_BIT: u32 = 0x0000_4000;

#[repr(C)]
pub struct VkApplicationInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub p_application_name: *const c_char,
    pub application_version: u32,
    pub p_engine_name: *const c_char,
    pub engine_version: u32,
    pub api_version: u32,
}

#[repr(C)]
pub struct VkInstanceCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub p_application_info: *const VkApplicationInfo,
    pub enabled_layer_count: u32,
    pub pp_enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkExtent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkQueueFamilyProperties {
    pub queue_flags: u32,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
    pub min_image_transfer_granularity: VkExtent3D,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMemoryType {
    pub property_flags: u32,
    pub heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMemoryHeap {
    pub size: u64,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceMemoryProperties {
    pub memory_type_count: u32,
    pub memory_types: [VkMemoryType; 32],
    pub memory_heap_count: u32,
    pub memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceLimits {
    pub max_image_dimension_1d: u32,
    pub max_image_dimension_2d: u32,
    pub max_image_dimension_3d: u32,
    pub max_image_dimension_cube: u32,
    pub max_image_array_layers: u32,
    pub max_texel_buffer_elements: u32,
    pub max_uniform_buffer_range: u32,
    pub max_storage_buffer_range: u32,
    pub max_push_constants_size: u32,
    pub max_memory_allocation_count: u32,
    pub max_sampler_allocation_count: u32,
    pub buffer_image_granularity: u64,
    pub sparse_address_space_size: u64,
    pub max_bound_descriptor_sets: u32,
    pub max_per_stage_descriptor_samplers: u32,
    pub max_per_stage_descriptor_uniform_buffers: u32,
    pub max_per_stage_descriptor_storage_buffers: u32,
    pub max_per_stage_descriptor_sampled_images: u32,
    pub max_per_stage_descriptor_storage_images: u32,
    pub max_per_stage_descriptor_input_attachments: u32,
    pub max_per_stage_resources: u32,
    pub max_descriptor_set_samplers: u32,
    pub max_descriptor_set_uniform_buffers: u32,
    pub max_descriptor_set_uniform_buffers_dynamic: u32,
    pub max_descriptor_set_storage_buffers: u32,
    pub max_descriptor_set_storage_buffers_dynamic: u32,
    pub max_descriptor_set_sampled_images: u32,
    pub max_descriptor_set_storage_images: u32,
    pub max_descriptor_set_input_attachments: u32,
    pub max_vertex_input_attributes: u32,
    pub max_vertex_input_bindings: u32,
    pub max_vertex_input_attribute_offset: u32,
    pub max_vertex_input_binding_stride: u32,
    pub max_vertex_output_components: u32,
    pub max_tessellation_generation_level: u32,
    pub max_tessellation_patch_size: u32,
    pub max_tessellation_control_per_vertex_input_components: u32,
    pub max_tessellation_control_per_vertex_output_components: u32,
    pub max_tessellation_control_per_patch_output_components: u32,
    pub max_tessellation_control_total_output_components: u32,
    pub max_tessellation_evaluation_input_components: u32,
    pub max_tessellation_evaluation_output_components: u32,
    pub max_geometry_shader_invocations: u32,
    pub max_geometry_input_components: u32,
    pub max_geometry_output_components: u32,
    pub max_geometry_output_vertices: u32,
    pub max_geometry_total_output_components: u32,
    pub max_fragment_input_components: u32,
    pub max_fragment_output_attachments: u32,
    pub max_fragment_dual_src_attachments: u32,
    pub max_fragment_combined_output_resources: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_compute_work_group_count: [u32; 3],
    pub max_compute_work_group_invocations: u32,
    pub max_compute_work_group_size: [u32; 3],
    pub sub_pixel_precision_bits: u32,
    pub sub_texel_precision_bits: u32,
    pub mipmap_precision_bits: u32,
    pub max_draw_indexed_index_value: u32,
    pub max_draw_indirect_count: u32,
    pub max_sampler_lod_bias: f32,
    pub max_sampler_anisotropy: f32,
    pub max_viewports: u32,
    pub max_viewport_dimensions: [u32; 2],
    pub viewport_bounds_range: [f32; 2],
    pub viewport_sub_pixel_bits: u32,
    pub min_memory_map_alignment: usize,
    pub min_texel_buffer_offset_alignment: u64,
    pub min_uniform_buffer_offset_alignment: u64,
    pub min_storage_buffer_offset_alignment: u64,
    pub min_texel_offset: i32,
    pub max_texel_offset: u32,
    pub min_texel_gather_offset: i32,
    pub max_texel_gather_offset: u32,
    pub min_interpolation_offset: f32,
    pub max_interpolation_offset: f32,
    pub sub_pixel_interpolation_offset_bits: u32,
    pub max_framebuffer_width: u32,
    pub max_framebuffer_height: u32,
    pub max_framebuffer_layers: u32,
    pub framebuffer_color_sample_counts: u32,
    pub framebuffer_depth_sample_counts: u32,
    pub framebuffer_stencil_sample_counts: u32,
    pub framebuffer_no_attachments_sample_counts: u32,
    pub max_color_attachments: u32,
    pub sampled_image_color_sample_counts: u32,
    pub sampled_image_integer_sample_counts: u32,
    pub sampled_image_depth_sample_counts: u32,
    pub sampled_image_stencil_sample_counts: u32,
    pub storage_image_sample_counts: u32,
    pub max_sample_mask_words: u32,
    pub timestamp_compute_and_graphics: u32,
    pub timestamp_period: f32,
    pub max_clip_distances: u32,
    pub max_cull_distances: u32,
    pub max_combined_clip_and_cull_distances: u32,
    pub discrete_queue_priorities: u32,
    pub point_size_range: [f32; 2],
    pub line_width_range: [f32; 2],
    pub point_size_granularity: f32,
    pub line_width_granularity: f32,
    pub strict_lines: u32,
    pub standard_sample_locations: u32,
    pub optimal_buffer_copy_offset_alignment: u64,
    pub optimal_buffer_copy_row_pitch_alignment: u64,
    pub non_coherent_atom_size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceSparseProperties {
    pub residency_standard_2d_block_shape: u32,
    pub residency_standard_2d_multisample_block_shape: u32,
    pub residency_standard_3d_block_shape: u32,
    pub residency_aligned_mip_size: u32,
    pub residency_non_resident_strict: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkExtensionProperties {
    pub extension_name: [u8; 256],
    pub spec_version: u32,
}

#[repr(C)]
pub struct VkPhysicalDeviceFeatures2 {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub features: [u32; 55],
}

#[repr(C)]
pub struct VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub shader_integer_dot_product: u32,
}

#[repr(C)]
pub struct VkPhysicalDeviceMemoryProperties2 {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub memory_properties: VkPhysicalDeviceMemoryProperties,
}

#[repr(C)]
pub struct VkPhysicalDeviceMemoryBudgetPropertiesEXT {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub heap_budget: [u64; 16],
    pub heap_usage: [u64; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkBufferCopy {
    pub src_offset: u64,
    pub dst_offset: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceProperties {
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: u32,
    pub device_name: [u8; 256],
    pub pipeline_cache_uuid: [u8; 16],
    pub limits: VkPhysicalDeviceLimits,
    pub sparse_properties: VkPhysicalDeviceSparseProperties,
}

#[repr(C)]
pub struct VkDeviceQueueCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub queue_family_index: u32,
    pub queue_count: u32,
    pub p_queue_priorities: *const f32,
}

#[repr(C)]
pub struct VkDeviceCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub queue_create_info_count: u32,
    pub p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    pub enabled_layer_count: u32,
    pub pp_enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub pp_enabled_extension_names: *const *const c_char,
    pub p_enabled_features: *const c_void,
}

#[repr(C)]
pub struct VkBufferCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub size: u64,
    pub usage: u32,
    pub sharing_mode: u32,
    pub queue_family_index_count: u32,
    pub p_queue_family_indices: *const u32,
}

#[repr(C)]
pub struct VkMemoryRequirements {
    pub size: u64,
    pub alignment: u64,
    pub memory_type_bits: u32,
}

#[repr(C)]
pub struct VkMemoryAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub allocation_size: u64,
    pub memory_type_index: u32,
}

#[repr(C)]
pub struct VkShaderModuleCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub code_size: usize,
    pub p_code: *const u32,
}

#[repr(C)]
pub struct VkDescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptor_type: u32,
    pub descriptor_count: u32,
    pub stage_flags: u32,
    pub p_immutable_samplers: *const c_void,
}

#[repr(C)]
pub struct VkDescriptorSetLayoutCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub binding_count: u32,
    pub p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
pub struct VkPushConstantRange {
    pub stage_flags: u32,
    pub offset: u32,
    pub size: u32,
}

#[repr(C)]
pub struct VkPipelineLayoutCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub set_layout_count: u32,
    pub p_set_layouts: *const VkDescriptorSetLayout,
    pub push_constant_range_count: u32,
    pub p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
pub struct VkPipelineShaderStageCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub stage: u32,
    pub module: VkShaderModule,
    pub p_name: *const c_char,
    pub p_specialization_info: *const c_void,
}

#[repr(C)]
pub struct VkComputePipelineCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub stage: VkPipelineShaderStageCreateInfo,
    pub layout: VkPipelineLayout,
    pub base_pipeline_handle: VkPipeline,
    pub base_pipeline_index: i32,
}

#[repr(C)]
pub struct VkDescriptorPoolSize {
    pub descriptor_type: u32,
    pub descriptor_count: u32,
}

#[repr(C)]
pub struct VkDescriptorPoolCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub max_sets: u32,
    pub pool_size_count: u32,
    pub p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
pub struct VkDescriptorSetAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub descriptor_pool: VkDescriptorPool,
    pub descriptor_set_count: u32,
    pub p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
pub struct VkDescriptorBufferInfo {
    pub buffer: VkBuffer,
    pub offset: u64,
    pub range: u64,
}

#[repr(C)]
pub struct VkWriteDescriptorSet {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub dst_set: VkDescriptorSet,
    pub dst_binding: u32,
    pub dst_array_element: u32,
    pub descriptor_count: u32,
    pub descriptor_type: u32,
    pub p_image_info: *const c_void,
    pub p_buffer_info: *const VkDescriptorBufferInfo,
    pub p_texel_buffer_view: *const u64,
}

#[repr(C)]
pub struct VkCommandPoolCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub queue_family_index: u32,
}

#[repr(C)]
pub struct VkCommandBufferAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub command_pool: VkCommandPool,
    pub level: u32,
    pub command_buffer_count: u32,
}

#[repr(C)]
pub struct VkCommandBufferBeginInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub p_inheritance_info: *const c_void,
}

#[repr(C)]
pub struct VkMemoryBarrier {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub src_access_mask: u32,
    pub dst_access_mask: u32,
}

#[repr(C)]
pub struct VkSubmitInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub wait_semaphore_count: u32,
    pub p_wait_semaphores: *const u64,
    pub p_wait_dst_stage_mask: *const u32,
    pub command_buffer_count: u32,
    pub p_command_buffers: *const VkCommandBuffer,
    pub signal_semaphore_count: u32,
    pub p_signal_semaphores: *const u64,
}

#[repr(C)]
pub struct VkFenceCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: u32,
}

pub type PfnGetInstanceProcAddr =
    unsafe extern "system" fn(VkInstance, *const c_char) -> *mut c_void;
pub type PfnGetDeviceProcAddr = unsafe extern "system" fn(VkDevice, *const c_char) -> *mut c_void;

pub type PfnCreateInstance = unsafe extern "system" fn(
    *const VkInstanceCreateInfo,
    *const c_void,
    *mut VkInstance,
) -> VkResult;
pub type PfnDestroyInstance = unsafe extern "system" fn(VkInstance, *const c_void);
pub type PfnEnumeratePhysicalDevices =
    unsafe extern "system" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
pub type PfnGetPhysicalDeviceProperties =
    unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties);
pub type PfnGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "system" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
pub type PfnGetPhysicalDeviceMemoryProperties =
    unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
pub type PfnGetPhysicalDeviceMemoryProperties2 =
    unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties2);
pub type PfnEnumerateDeviceExtensionProperties = unsafe extern "system" fn(
    VkPhysicalDevice,
    *const c_char,
    *mut u32,
    *mut VkExtensionProperties,
) -> VkResult;
pub type PfnGetPhysicalDeviceFeatures2 =
    unsafe extern "system" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2);
pub type PfnCreateDevice = unsafe extern "system" fn(
    VkPhysicalDevice,
    *const VkDeviceCreateInfo,
    *const c_void,
    *mut VkDevice,
) -> VkResult;

pub type PfnDestroyDevice = unsafe extern "system" fn(VkDevice, *const c_void);
pub type PfnGetDeviceQueue = unsafe extern "system" fn(VkDevice, u32, u32, *mut VkQueue);
pub type PfnCreateBuffer = unsafe extern "system" fn(
    VkDevice,
    *const VkBufferCreateInfo,
    *const c_void,
    *mut VkBuffer,
) -> VkResult;
pub type PfnDestroyBuffer = unsafe extern "system" fn(VkDevice, VkBuffer, *const c_void);
pub type PfnGetBufferMemoryRequirements =
    unsafe extern "system" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
pub type PfnAllocateMemory = unsafe extern "system" fn(
    VkDevice,
    *const VkMemoryAllocateInfo,
    *const c_void,
    *mut VkDeviceMemory,
) -> VkResult;
pub type PfnFreeMemory = unsafe extern "system" fn(VkDevice, VkDeviceMemory, *const c_void);
pub type PfnBindBufferMemory =
    unsafe extern "system" fn(VkDevice, VkBuffer, VkDeviceMemory, u64) -> VkResult;
pub type PfnMapMemory = unsafe extern "system" fn(
    VkDevice,
    VkDeviceMemory,
    u64,
    u64,
    u32,
    *mut *mut c_void,
) -> VkResult;
pub type PfnUnmapMemory = unsafe extern "system" fn(VkDevice, VkDeviceMemory);
pub type PfnCreateShaderModule = unsafe extern "system" fn(
    VkDevice,
    *const VkShaderModuleCreateInfo,
    *const c_void,
    *mut VkShaderModule,
) -> VkResult;
pub type PfnDestroyShaderModule =
    unsafe extern "system" fn(VkDevice, VkShaderModule, *const c_void);
pub type PfnCreateDescriptorSetLayout = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut VkDescriptorSetLayout,
) -> VkResult;
pub type PfnDestroyDescriptorSetLayout =
    unsafe extern "system" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
pub type PfnCreatePipelineLayout = unsafe extern "system" fn(
    VkDevice,
    *const VkPipelineLayoutCreateInfo,
    *const c_void,
    *mut VkPipelineLayout,
) -> VkResult;
pub type PfnDestroyPipelineLayout =
    unsafe extern "system" fn(VkDevice, VkPipelineLayout, *const c_void);
pub type PfnCreateComputePipelines = unsafe extern "system" fn(
    VkDevice,
    u64,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut VkPipeline,
) -> VkResult;
pub type PfnDestroyPipeline = unsafe extern "system" fn(VkDevice, VkPipeline, *const c_void);
pub type PfnCreateDescriptorPool = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorPoolCreateInfo,
    *const c_void,
    *mut VkDescriptorPool,
) -> VkResult;
pub type PfnDestroyDescriptorPool =
    unsafe extern "system" fn(VkDevice, VkDescriptorPool, *const c_void);
pub type PfnAllocateDescriptorSets = unsafe extern "system" fn(
    VkDevice,
    *const VkDescriptorSetAllocateInfo,
    *mut VkDescriptorSet,
) -> VkResult;
pub type PfnFreeDescriptorSets =
    unsafe extern "system" fn(VkDevice, VkDescriptorPool, u32, *const VkDescriptorSet) -> VkResult;
pub type PfnUpdateDescriptorSets =
    unsafe extern "system" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
pub type PfnCreateCommandPool = unsafe extern "system" fn(
    VkDevice,
    *const VkCommandPoolCreateInfo,
    *const c_void,
    *mut VkCommandPool,
) -> VkResult;
pub type PfnDestroyCommandPool = unsafe extern "system" fn(VkDevice, VkCommandPool, *const c_void);
pub type PfnAllocateCommandBuffers = unsafe extern "system" fn(
    VkDevice,
    *const VkCommandBufferAllocateInfo,
    *mut VkCommandBuffer,
) -> VkResult;
pub type PfnBeginCommandBuffer =
    unsafe extern "system" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
pub type PfnEndCommandBuffer = unsafe extern "system" fn(VkCommandBuffer) -> VkResult;
pub type PfnResetCommandBuffer = unsafe extern "system" fn(VkCommandBuffer, u32) -> VkResult;
pub type PfnCmdBindPipeline = unsafe extern "system" fn(VkCommandBuffer, u32, VkPipeline);
pub type PfnCmdBindDescriptorSets = unsafe extern "system" fn(
    VkCommandBuffer,
    u32,
    VkPipelineLayout,
    u32,
    u32,
    *const VkDescriptorSet,
    u32,
    *const u32,
);
pub type PfnCmdPushConstants =
    unsafe extern "system" fn(VkCommandBuffer, VkPipelineLayout, u32, u32, u32, *const c_void);
pub type PfnCmdDispatch = unsafe extern "system" fn(VkCommandBuffer, u32, u32, u32);
pub type PfnCmdCopyBuffer =
    unsafe extern "system" fn(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy);
pub type PfnCmdPipelineBarrier = unsafe extern "system" fn(
    VkCommandBuffer,
    u32,
    u32,
    u32,
    u32,
    *const VkMemoryBarrier,
    u32,
    *const c_void,
    u32,
    *const c_void,
);
pub type PfnQueueSubmit =
    unsafe extern "system" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
pub type PfnCreateFence = unsafe extern "system" fn(
    VkDevice,
    *const VkFenceCreateInfo,
    *const c_void,
    *mut VkFence,
) -> VkResult;
pub type PfnDestroyFence = unsafe extern "system" fn(VkDevice, VkFence, *const c_void);
pub type PfnWaitForFences =
    unsafe extern "system" fn(VkDevice, u32, *const VkFence, u32, u64) -> VkResult;
pub type PfnResetFences = unsafe extern "system" fn(VkDevice, u32, *const VkFence) -> VkResult;

#[derive(Clone, Copy)]
pub struct InstanceFns {
    pub get_instance_proc_addr: PfnGetInstanceProcAddr,
    pub create_instance: PfnCreateInstance,
    pub destroy_instance: PfnDestroyInstance,
    pub enumerate_physical_devices: PfnEnumeratePhysicalDevices,
    pub get_physical_device_properties: PfnGetPhysicalDeviceProperties,
    pub get_physical_device_queue_family_properties: PfnGetPhysicalDeviceQueueFamilyProperties,
    pub get_physical_device_memory_properties: PfnGetPhysicalDeviceMemoryProperties,
    pub get_physical_device_memory_properties2: Option<PfnGetPhysicalDeviceMemoryProperties2>,
    pub enumerate_device_extension_properties: Option<PfnEnumerateDeviceExtensionProperties>,
    pub get_physical_device_features2: Option<PfnGetPhysicalDeviceFeatures2>,
    pub create_device: PfnCreateDevice,
    pub get_device_proc_addr: PfnGetDeviceProcAddr,
}

#[derive(Clone, Copy)]
pub struct DeviceFns {
    pub destroy_device: PfnDestroyDevice,
    pub get_device_queue: PfnGetDeviceQueue,
    pub create_buffer: PfnCreateBuffer,
    pub destroy_buffer: PfnDestroyBuffer,
    pub get_buffer_memory_requirements: PfnGetBufferMemoryRequirements,
    pub allocate_memory: PfnAllocateMemory,
    pub free_memory: PfnFreeMemory,
    pub bind_buffer_memory: PfnBindBufferMemory,
    pub map_memory: PfnMapMemory,
    pub unmap_memory: PfnUnmapMemory,
    pub create_shader_module: PfnCreateShaderModule,
    pub destroy_shader_module: PfnDestroyShaderModule,
    pub create_descriptor_set_layout: PfnCreateDescriptorSetLayout,
    pub destroy_descriptor_set_layout: PfnDestroyDescriptorSetLayout,
    pub create_pipeline_layout: PfnCreatePipelineLayout,
    pub destroy_pipeline_layout: PfnDestroyPipelineLayout,
    pub create_compute_pipelines: PfnCreateComputePipelines,
    pub destroy_pipeline: PfnDestroyPipeline,
    pub create_descriptor_pool: PfnCreateDescriptorPool,
    pub destroy_descriptor_pool: PfnDestroyDescriptorPool,
    pub allocate_descriptor_sets: PfnAllocateDescriptorSets,
    pub free_descriptor_sets: PfnFreeDescriptorSets,
    pub update_descriptor_sets: PfnUpdateDescriptorSets,
    pub create_command_pool: PfnCreateCommandPool,
    pub destroy_command_pool: PfnDestroyCommandPool,
    pub allocate_command_buffers: PfnAllocateCommandBuffers,
    pub begin_command_buffer: PfnBeginCommandBuffer,
    pub end_command_buffer: PfnEndCommandBuffer,
    pub reset_command_buffer: PfnResetCommandBuffer,
    pub cmd_bind_pipeline: PfnCmdBindPipeline,
    pub cmd_bind_descriptor_sets: PfnCmdBindDescriptorSets,
    pub cmd_push_constants: PfnCmdPushConstants,
    pub cmd_dispatch: PfnCmdDispatch,
    pub cmd_copy_buffer: PfnCmdCopyBuffer,
    pub cmd_pipeline_barrier: PfnCmdPipelineBarrier,
    pub queue_submit: PfnQueueSubmit,
    pub create_fence: PfnCreateFence,
    pub destroy_fence: PfnDestroyFence,
    pub wait_for_fences: PfnWaitForFences,
    pub reset_fences: PfnResetFences,
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
}

/// Load the platform Vulkan ICD loader and resolve `vkGetInstanceProcAddr`.
pub fn load_vk_get_instance_proc_addr() -> Result<PfnGetInstanceProcAddr, String> {
    #[cfg(windows)]
    {
        let lib = unsafe { LoadLibraryA(c"vulkan-1.dll".as_ptr()) };
        if lib.is_null() {
            return Err("LoadLibraryA(\"vulkan-1.dll\") returned null".to_string());
        }
        let ptr = unsafe { GetProcAddress(lib, c"vkGetInstanceProcAddr".as_ptr()) };
        if ptr.is_null() {
            return Err("vkGetInstanceProcAddr not exported by vulkan-1.dll".to_string());
        }
        Ok(unsafe { std::mem::transmute::<*mut c_void, PfnGetInstanceProcAddr>(ptr) })
    }
    #[cfg(unix)]
    {
        let candidates: &[&CStr] = if cfg!(target_os = "android") {
            &[c"libvulkan.so"]
        } else if cfg!(target_os = "macos") {
            &[
                c"libMoltenVK.dylib",
                c"libvulkan.1.dylib",
                c"libvulkan.dylib",
            ]
        } else {
            &[c"libvulkan.so.1", c"libvulkan.so"]
        };
        for name in candidates {
            let handle = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !handle.is_null() {
                let ptr = unsafe { libc::dlsym(handle, c"vkGetInstanceProcAddr".as_ptr()) };
                if !ptr.is_null() {
                    return Ok(unsafe {
                        std::mem::transmute::<*mut c_void, PfnGetInstanceProcAddr>(ptr)
                    });
                }
            }
        }
        Err("Failed to dlopen libvulkan.so / vkGetInstanceProcAddr".to_string())
    }
    #[cfg(not(any(windows, unix)))]
    {
        Err("Vulkan dynamic loading is not supported on this OS".to_string())
    }
}

fn check_vk_sym(ptr: *mut c_void, name: &CStr, kind: &str) -> Result<*mut c_void, String> {
    if ptr.is_null() {
        return Err(format!(
            "Missing Vulkan {kind} symbol: {}",
            name.to_string_lossy()
        ));
    }
    Ok(ptr)
}

impl InstanceFns {
    /// Load `vkCreateInstance`, invoke `create_fn`, and resolve instance-level Vulkan symbols.
    ///
    /// # Safety
    /// `get_proc` must be a valid `vkGetInstanceProcAddr` function pointer from the Vulkan loader.
    pub unsafe fn load_global_and_instance(
        get_proc: PfnGetInstanceProcAddr,
        create_fn: impl FnOnce(PfnCreateInstance) -> Result<VkInstance, String>,
    ) -> Result<(VkInstance, Self), String> {
        let create_ptr = check_vk_sym(
            get_proc(std::ptr::null_mut(), c"vkCreateInstance".as_ptr()),
            c"vkCreateInstance",
            "global",
        )?;
        let create_instance: PfnCreateInstance = std::mem::transmute(create_ptr);
        let inst = create_fn(create_instance)?;

        macro_rules! inst_sym {
            ($name:literal, $ty:ty) => {
                std::mem::transmute::<*mut c_void, $ty>(check_vk_sym(
                    get_proc(inst, $name.as_ptr()),
                    $name,
                    "instance",
                )?)
            };
        }

        let fns = Self {
            get_instance_proc_addr: get_proc,
            create_instance,
            destroy_instance: inst_sym!(c"vkDestroyInstance", PfnDestroyInstance),
            enumerate_physical_devices: inst_sym!(
                c"vkEnumeratePhysicalDevices",
                PfnEnumeratePhysicalDevices
            ),
            get_physical_device_properties: inst_sym!(
                c"vkGetPhysicalDeviceProperties",
                PfnGetPhysicalDeviceProperties
            ),
            get_physical_device_queue_family_properties: inst_sym!(
                c"vkGetPhysicalDeviceQueueFamilyProperties",
                PfnGetPhysicalDeviceQueueFamilyProperties
            ),
            get_physical_device_memory_properties: inst_sym!(
                c"vkGetPhysicalDeviceMemoryProperties",
                PfnGetPhysicalDeviceMemoryProperties
            ),
            get_physical_device_memory_properties2: {
                let p = get_proc(inst, c"vkGetPhysicalDeviceMemoryProperties2".as_ptr());
                if p.is_null() {
                    None
                } else {
                    Some(std::mem::transmute::<
                        *mut c_void,
                        PfnGetPhysicalDeviceMemoryProperties2,
                    >(p))
                }
            },
            enumerate_device_extension_properties: {
                let p = get_proc(inst, c"vkEnumerateDeviceExtensionProperties".as_ptr());
                if p.is_null() {
                    None
                } else {
                    Some(std::mem::transmute::<
                        *mut c_void,
                        PfnEnumerateDeviceExtensionProperties,
                    >(p))
                }
            },
            get_physical_device_features2: {
                let p = get_proc(inst, c"vkGetPhysicalDeviceFeatures2".as_ptr());
                if p.is_null() {
                    None
                } else {
                    Some(std::mem::transmute::<
                        *mut c_void,
                        PfnGetPhysicalDeviceFeatures2,
                    >(p))
                }
            },
            create_device: inst_sym!(c"vkCreateDevice", PfnCreateDevice),
            get_device_proc_addr: inst_sym!(c"vkGetDeviceProcAddr", PfnGetDeviceProcAddr),
        };
        Ok((inst, fns))
    }
}

impl DeviceFns {
    /// Load compute and memory Vulkan device function pointers via `vkGetDeviceProcAddr`.
    ///
    /// # Safety
    /// `get_dev_proc` and `dev` must be valid Vulkan loader/device handles.
    pub unsafe fn load(get_dev_proc: PfnGetDeviceProcAddr, dev: VkDevice) -> Result<Self, String> {
        macro_rules! dev_sym {
            ($name:literal, $ty:ty) => {
                std::mem::transmute::<*mut c_void, $ty>(check_vk_sym(
                    get_dev_proc(dev, $name.as_ptr()),
                    $name,
                    "device",
                )?)
            };
        }

        Ok(Self {
            destroy_device: dev_sym!(c"vkDestroyDevice", PfnDestroyDevice),
            get_device_queue: dev_sym!(c"vkGetDeviceQueue", PfnGetDeviceQueue),
            create_buffer: dev_sym!(c"vkCreateBuffer", PfnCreateBuffer),
            destroy_buffer: dev_sym!(c"vkDestroyBuffer", PfnDestroyBuffer),
            get_buffer_memory_requirements: dev_sym!(
                c"vkGetBufferMemoryRequirements",
                PfnGetBufferMemoryRequirements
            ),
            allocate_memory: dev_sym!(c"vkAllocateMemory", PfnAllocateMemory),
            free_memory: dev_sym!(c"vkFreeMemory", PfnFreeMemory),
            bind_buffer_memory: dev_sym!(c"vkBindBufferMemory", PfnBindBufferMemory),
            map_memory: dev_sym!(c"vkMapMemory", PfnMapMemory),
            unmap_memory: dev_sym!(c"vkUnmapMemory", PfnUnmapMemory),
            create_shader_module: dev_sym!(c"vkCreateShaderModule", PfnCreateShaderModule),
            destroy_shader_module: dev_sym!(c"vkDestroyShaderModule", PfnDestroyShaderModule),
            create_descriptor_set_layout: dev_sym!(
                c"vkCreateDescriptorSetLayout",
                PfnCreateDescriptorSetLayout
            ),
            destroy_descriptor_set_layout: dev_sym!(
                c"vkDestroyDescriptorSetLayout",
                PfnDestroyDescriptorSetLayout
            ),
            create_pipeline_layout: dev_sym!(c"vkCreatePipelineLayout", PfnCreatePipelineLayout),
            destroy_pipeline_layout: dev_sym!(c"vkDestroyPipelineLayout", PfnDestroyPipelineLayout),
            create_compute_pipelines: dev_sym!(
                c"vkCreateComputePipelines",
                PfnCreateComputePipelines
            ),
            destroy_pipeline: dev_sym!(c"vkDestroyPipeline", PfnDestroyPipeline),
            create_descriptor_pool: dev_sym!(c"vkCreateDescriptorPool", PfnCreateDescriptorPool),
            destroy_descriptor_pool: dev_sym!(c"vkDestroyDescriptorPool", PfnDestroyDescriptorPool),
            allocate_descriptor_sets: dev_sym!(
                c"vkAllocateDescriptorSets",
                PfnAllocateDescriptorSets
            ),
            free_descriptor_sets: dev_sym!(c"vkFreeDescriptorSets", PfnFreeDescriptorSets),
            update_descriptor_sets: dev_sym!(c"vkUpdateDescriptorSets", PfnUpdateDescriptorSets),
            create_command_pool: dev_sym!(c"vkCreateCommandPool", PfnCreateCommandPool),
            destroy_command_pool: dev_sym!(c"vkDestroyCommandPool", PfnDestroyCommandPool),
            allocate_command_buffers: dev_sym!(
                c"vkAllocateCommandBuffers",
                PfnAllocateCommandBuffers
            ),
            begin_command_buffer: dev_sym!(c"vkBeginCommandBuffer", PfnBeginCommandBuffer),
            end_command_buffer: dev_sym!(c"vkEndCommandBuffer", PfnEndCommandBuffer),
            reset_command_buffer: dev_sym!(c"vkResetCommandBuffer", PfnResetCommandBuffer),
            cmd_bind_pipeline: dev_sym!(c"vkCmdBindPipeline", PfnCmdBindPipeline),
            cmd_bind_descriptor_sets: dev_sym!(
                c"vkCmdBindDescriptorSets",
                PfnCmdBindDescriptorSets
            ),
            cmd_push_constants: dev_sym!(c"vkCmdPushConstants", PfnCmdPushConstants),
            cmd_dispatch: dev_sym!(c"vkCmdDispatch", PfnCmdDispatch),
            cmd_copy_buffer: dev_sym!(c"vkCmdCopyBuffer", PfnCmdCopyBuffer),
            cmd_pipeline_barrier: dev_sym!(c"vkCmdPipelineBarrier", PfnCmdPipelineBarrier),
            queue_submit: dev_sym!(c"vkQueueSubmit", PfnQueueSubmit),
            create_fence: dev_sym!(c"vkCreateFence", PfnCreateFence),
            destroy_fence: dev_sym!(c"vkDestroyFence", PfnDestroyFence),
            wait_for_fences: dev_sym!(c"vkWaitForFences", PfnWaitForFences),
            reset_fences: dev_sym!(c"vkResetFences", PfnResetFences),
        })
    }
}

pub fn cstr_bytes(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).trim().to_string()
}

pub fn make_c_string(s: &str) -> CString {
    CString::new(s).unwrap_or_else(|_| CString::new("pocketnpu").unwrap())
}
