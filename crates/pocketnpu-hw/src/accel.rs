//! GPU and DSP/NPU device-node and dynamic-library accessibility checks.
//!
//! Distinguishes silicon presence from software accessibility: checks Linux
//! character device permissions (`access()`), Android linker whitelist entries
//! (`public.libraries.txt`), actual `dlopen` loading, and Vulkan/OpenCL device queries.

use std::fs;

use serde::Serialize;

/// Accessibility state of a kernel character device node (e.g., `/dev/kgsl-3d0`).
#[derive(Debug, Clone, Serialize)]
pub struct NodeAccess {
    pub path: String,
    pub exists: bool,
    pub readable: bool,
    pub writable: bool,
}

/// Probe result for a shared accelerator runtime library.
#[derive(Debug, Clone, Serialize)]
pub struct LibraryProbe {
    pub name: String,
    pub in_public_libraries: bool,
    pub dlopen_ok: bool,
    pub detail: Option<String>,
}

/// Capabilities queried from the primary Vulkan physical device.
#[derive(Debug, Clone, Serialize)]
pub struct VulkanDeviceInfo {
    pub device_name: String,
    pub api_version: (u8, u8, u16),
    pub compute_queue_family: u32,
    pub prefill_eligible: bool,
    pub driver_version: u32,
    pub max_compute_workgroup_invocations: u32,
    pub subgroup_size: u32,
    pub float16_int8_support: bool,
    pub device_local_bytes: u64,
    pub device_type: Option<String>,
}

/// Combined GPU/DSP/NPU runtime discovery profile.
#[derive(Debug, Clone, Serialize)]
pub struct AcceleratorProfile {
    pub device_nodes: Vec<NodeAccess>,
    pub public_libraries: Vec<String>,
    pub vulkan_available: bool,
    pub vulkan_instance_api_version: Option<String>,
    pub vulkan_device: Option<VulkanDeviceInfo>,
    pub opencl_available: bool,
    pub opencl_device_name: Option<String>,
    pub opencl_version: Option<String>,
    pub opencl_fp16_support: bool,
    pub cuda_available: bool,
    pub rocm_available: bool,
    pub metal_available: bool,
    pub openvino_available: bool,
    pub dsp_rpc_loadable: bool,
    pub qnn_dsp_loadable: bool,
    pub qnn_htp_loadable: bool,
    pub hexagon_version_hint: Option<String>,
    pub libraries: Vec<LibraryProbe>,
}

/// Probe GPU, OpenCL, Vulkan, CUDA, ROCm, Metal, OpenVINO, and Qualcomm DSP/QNN runtime accessibility.
pub fn probe_accelerators() -> AcceleratorProfile {
    let device_nodes = [
        "/dev/kgsl-3d0",
        "/dev/dri/renderD128",
        "/dev/adsprpc-smd",
        "/dev/cdsprpc-smd",
        "/dev/fastrpc-cdsp",
    ]
    .iter()
    .map(|p| check_node_access(p))
    .collect();

    let public_libraries = read_public_libraries();
    let (vulkan_probe, vulkan_instance_api_version, vulkan_device) =
        probe_vulkan(&public_libraries);
    let (opencl_probe, opencl_device_name, opencl_version, opencl_fp16_support) =
        probe_opencl(&public_libraries);
    let cuda_probe = probe_shared_lib(
        if cfg!(windows) {
            "nvcuda.dll"
        } else {
            "libcuda.so.1"
        },
        &public_libraries,
    );
    let rocm_probe = probe_shared_lib(
        if cfg!(windows) {
            "amdhip64.dll"
        } else {
            "libamdhip64.so"
        },
        &public_libraries,
    );
    let openvino_probe = probe_shared_lib(
        if cfg!(windows) {
            "openvino_c.dll"
        } else if cfg!(target_os = "macos") {
            "libopenvino_c.dylib"
        } else {
            "libopenvino_c.so"
        },
        &public_libraries,
    );
    let metal_available = cfg!(target_os = "macos")
        && std::path::Path::new("/System/Library/Frameworks/Metal.framework").exists();
    let cdsprpc_probe = probe_shared_lib("libcdsprpc.so", &public_libraries);
    let adsprpc_probe = probe_shared_lib("libadsprpc.so", &public_libraries);
    let qnn_dsp_probe = probe_shared_lib("libQnnDsp.so", &public_libraries);
    let qnn_htp_probe = probe_shared_lib("libQnnHtp.so", &public_libraries);

    let vulkan_available = vulkan_probe.dlopen_ok;
    let opencl_available = opencl_probe.dlopen_ok;
    let cuda_available = cuda_probe.dlopen_ok;
    let rocm_available = rocm_probe.dlopen_ok;
    let openvino_available = openvino_probe.dlopen_ok;
    let dsp_rpc_loadable = cdsprpc_probe.dlopen_ok || adsprpc_probe.dlopen_ok;
    let qnn_dsp_loadable = qnn_dsp_probe.dlopen_ok;
    let qnn_htp_loadable = qnn_htp_probe.dlopen_ok;

    let hexagon_version_hint =
        infer_hexagon_version_hint(qnn_htp_loadable, qnn_dsp_loadable, dsp_rpc_loadable);

    let libraries = vec![
        vulkan_probe,
        opencl_probe,
        cuda_probe,
        rocm_probe,
        openvino_probe,
        cdsprpc_probe,
        adsprpc_probe,
        qnn_dsp_probe,
        qnn_htp_probe,
    ];

    AcceleratorProfile {
        device_nodes,
        public_libraries,
        vulkan_available,
        vulkan_instance_api_version,
        vulkan_device,
        opencl_available,
        opencl_device_name,
        opencl_version,
        opencl_fp16_support,
        cuda_available,
        rocm_available,
        metal_available,
        openvino_available,
        dsp_rpc_loadable,
        qnn_dsp_loadable,
        qnn_htp_loadable,
        hexagon_version_hint,
        libraries,
    }
}

fn infer_hexagon_version_hint(
    qnn_htp_loadable: bool,
    qnn_dsp_loadable: bool,
    dsp_rpc_loadable: bool,
) -> Option<String> {
    if qnn_htp_loadable {
        Some("v68+ (QnnHtp)".to_string())
    } else if qnn_dsp_loadable {
        Some("v66_or_earlier (QnnDsp)".to_string())
    } else if dsp_rpc_loadable {
        Some("v66_or_earlier (FastRPC only, no QNN runtime bundled)".to_string())
    } else {
        None
    }
}

fn read_public_libraries() -> Vec<String> {
    let mut libs = Vec::new();
    for path in [
        "/vendor/etc/public.libraries.txt",
        "/system/etc/public.libraries.txt",
    ] {
        let Ok(content) = fs::read_to_string(path) else {
            continue;
        };
        for line in content.lines() {
            let trimmed = line.split_whitespace().next().unwrap_or("");
            if !trimmed.is_empty() && !trimmed.starts_with('#') {
                let s = trimmed.to_string();
                if !libs.contains(&s) {
                    libs.push(s);
                }
            }
        }
    }
    libs
}

#[cfg(unix)]
fn check_node_access(path: &str) -> NodeAccess {
    use std::ffi::CString;

    let Ok(c_path) = CString::new(path) else {
        return NodeAccess {
            path: path.to_string(),
            exists: false,
            readable: false,
            writable: false,
        };
    };

    unsafe {
        let exists = libc::access(c_path.as_ptr(), libc::F_OK) == 0;
        let readable = exists && libc::access(c_path.as_ptr(), libc::R_OK) == 0;
        let writable = exists && libc::access(c_path.as_ptr(), libc::W_OK) == 0;
        NodeAccess {
            path: path.to_string(),
            exists,
            readable,
            writable,
        }
    }
}

#[cfg(not(unix))]
fn check_node_access(path: &str) -> NodeAccess {
    NodeAccess {
        path: path.to_string(),
        exists: false,
        readable: false,
        writable: false,
    }
}

#[cfg(unix)]
fn cached_dlopen(name: &str) -> *mut std::os::raw::c_void {
    use std::collections::BTreeMap;
    use std::ffi::CString;
    use std::os::raw::c_void;
    use std::sync::{Mutex, OnceLock};

    // SAFETY: dlopen serialized via Mutex; re-entrant calls observe the cached handle.
    static CACHE: OnceLock<Mutex<BTreeMap<String, usize>>> = OnceLock::new();
    let mutex = CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    if let Ok(guard) = mutex.lock() {
        if let Some(&addr) = guard.get(name) {
            return addr as *mut c_void;
        }
    }

    let Ok(c_name) = CString::new(name) else {
        return std::ptr::null_mut();
    };
    let handle = unsafe { libc::dlopen(c_name.as_ptr(), libc::RTLD_NOW) };
    if !handle.is_null() {
        if let Ok(mut guard) = mutex.lock() {
            guard.insert(name.to_string(), handle as usize);
        }
    }
    handle
}

#[cfg(unix)]
fn probe_shared_lib(name: &str, public_libs: &[String]) -> LibraryProbe {
    let in_public = public_libs.iter().any(|l| l == name);
    let handle = cached_dlopen(name);

    LibraryProbe {
        name: name.to_string(),
        in_public_libraries: in_public,
        dlopen_ok: !handle.is_null(),
        detail: None,
    }
}

#[cfg(windows)]
fn cached_win_loadlibrary(name: &str) -> *mut std::os::raw::c_void {
    use std::collections::BTreeMap;
    use std::ffi::CString;
    use std::os::raw::{c_char, c_void};
    use std::sync::{Mutex, OnceLock};

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
    }

    static WIN_CACHE: OnceLock<Mutex<BTreeMap<String, usize>>> = OnceLock::new();
    let mutex = WIN_CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    if let Ok(guard) = mutex.lock() {
        if let Some(&addr) = guard.get(name) {
            return addr as *mut c_void;
        }
    }
    let Ok(c_name) = CString::new(name) else {
        return std::ptr::null_mut();
    };
    let handle = unsafe { LoadLibraryA(c_name.as_ptr()) };
    if !handle.is_null() {
        if let Ok(mut guard) = mutex.lock() {
            guard.insert(name.to_string(), handle as usize);
        }
    }
    handle
}

#[cfg(not(unix))]
fn probe_shared_lib(name: &str, public_libs: &[String]) -> LibraryProbe {
    #[cfg(windows)]
    let ok = !cached_win_loadlibrary(name).is_null();
    #[cfg(not(windows))]
    let ok = false;

    LibraryProbe {
        name: name.to_string(),
        in_public_libraries: public_libs.iter().any(|l| l == name),
        dlopen_ok: ok,
        detail: None,
    }
}

#[cfg(unix)]
fn probe_opencl(public_libs: &[String]) -> (LibraryProbe, Option<String>, Option<String>, bool) {
    use std::ffi::{CStr, CString};
    use std::os::raw::{c_char, c_int, c_void};

    let candidates: &[&str] = if cfg!(target_os = "macos") {
        &["/System/Library/Frameworks/OpenCL.framework/OpenCL"]
    } else if cfg!(target_os = "android") {
        &["libOpenCL.so", "/vendor/lib64/libOpenCL.so"]
    } else {
        &["libOpenCL.so", "libOpenCL.so.1"]
    };
    let mut lib_name = candidates[0];
    let mut handle = std::ptr::null_mut();
    for &cand in candidates {
        let h = cached_dlopen(cand);
        if !h.is_null() {
            lib_name = cand;
            handle = h;
            break;
        }
    }
    let in_public = public_libs.iter().any(|l| l == lib_name);

    if handle.is_null() {
        return (
            LibraryProbe {
                name: lib_name.to_string(),
                in_public_libraries: in_public,
                dlopen_ok: false,
                detail: None,
            },
            None,
            None,
            false,
        );
    }

    let sym = |name: &str| -> *mut c_void {
        let c = CString::new(name).unwrap();
        unsafe { libc::dlsym(handle, c.as_ptr()) }
    };

    type ClGetPlatformIdsFn = unsafe extern "C" fn(
        num_entries: u32,
        platforms: *mut *mut c_void,
        num_platforms: *mut u32,
    ) -> c_int;
    type ClGetDeviceIdsFn = unsafe extern "C" fn(
        platform: *mut c_void,
        device_type: u64,
        num_entries: u32,
        devices: *mut *mut c_void,
        num_devices: *mut u32,
    ) -> c_int;
    type ClGetDeviceInfoFn = unsafe extern "C" fn(
        device: *mut c_void,
        param_name: u32,
        param_value_size: usize,
        param_value: *mut c_void,
        param_value_size_ret: *mut usize,
    ) -> c_int;

    const CL_SUCCESS: c_int = 0;
    const CL_DEVICE_TYPE_GPU: u64 = 1 << 2;
    const CL_DEVICE_TYPE_ALL: u64 = 0xFFFF_FFFF;
    const CL_DEVICE_NAME: u32 = 0x102B;
    const CL_DEVICE_VERSION: u32 = 0x102F;
    const CL_DEVICE_HALF_FP_CONFIG: u32 = 0x1033;

    let p_platforms = sym("clGetPlatformIDs");
    let p_devices = sym("clGetDeviceIDs");
    let p_info = sym("clGetDeviceInfo");

    let (mut dev_name, mut dev_version, mut fp16_support) = (None, None, false);

    if !p_platforms.is_null() && !p_devices.is_null() && !p_info.is_null() {
        unsafe {
            let get_platforms: ClGetPlatformIdsFn = std::mem::transmute(p_platforms);
            let get_devices: ClGetDeviceIdsFn = std::mem::transmute(p_devices);
            let get_info: ClGetDeviceInfoFn = std::mem::transmute(p_info);

            let mut platform: *mut c_void = std::ptr::null_mut();
            let mut num_platforms: u32 = 0;
            if get_platforms(1, &mut platform, &mut num_platforms) == CL_SUCCESS
                && num_platforms > 0
                && !platform.is_null()
            {
                let mut device: *mut c_void = std::ptr::null_mut();
                let mut num_devices: u32 = 0;
                let mut rc = get_devices(
                    platform,
                    CL_DEVICE_TYPE_GPU,
                    1,
                    &mut device,
                    &mut num_devices,
                );
                if rc != CL_SUCCESS || num_devices == 0 {
                    rc = get_devices(
                        platform,
                        CL_DEVICE_TYPE_ALL,
                        1,
                        &mut device,
                        &mut num_devices,
                    );
                }

                if rc == CL_SUCCESS && num_devices > 0 && !device.is_null() {
                    let mut name_buf = [0u8; 256];
                    if get_info(
                        device,
                        CL_DEVICE_NAME,
                        name_buf.len(),
                        name_buf.as_mut_ptr().cast::<c_void>(),
                        std::ptr::null_mut(),
                    ) == CL_SUCCESS
                    {
                        if let Ok(s) = CStr::from_ptr(name_buf.as_ptr().cast::<c_char>()).to_str() {
                            let trimmed = s.trim();
                            if !trimmed.is_empty() {
                                dev_name = Some(trimmed.to_string());
                            }
                        }
                    }

                    let mut ver_buf = [0u8; 256];
                    if get_info(
                        device,
                        CL_DEVICE_VERSION,
                        ver_buf.len(),
                        ver_buf.as_mut_ptr().cast::<c_void>(),
                        std::ptr::null_mut(),
                    ) == CL_SUCCESS
                    {
                        if let Ok(s) = CStr::from_ptr(ver_buf.as_ptr().cast::<c_char>()).to_str() {
                            let trimmed = s.trim();
                            if !trimmed.is_empty() {
                                dev_version = Some(trimmed.to_string());
                            }
                        }
                    }

                    let mut fp16_cfg: u64 = 0;
                    if get_info(
                        device,
                        CL_DEVICE_HALF_FP_CONFIG,
                        std::mem::size_of::<u64>(),
                        (&mut fp16_cfg as *mut u64).cast::<c_void>(),
                        std::ptr::null_mut(),
                    ) == CL_SUCCESS
                    {
                        fp16_support = fp16_cfg != 0;
                    }
                }
            }
        }
    }

    let detail = match (&dev_name, &dev_version) {
        (Some(n), Some(v)) => Some(format!("{n} ({v})")),
        (Some(n), None) => Some(n.clone()),
        (None, Some(v)) => Some(v.clone()),
        (None, None) => None,
    };

    (
        LibraryProbe {
            name: lib_name.to_string(),
            in_public_libraries: in_public,
            dlopen_ok: true,
            detail,
        },
        dev_name,
        dev_version,
        fp16_support,
    )
}

#[cfg(not(unix))]
fn probe_opencl(_public_libs: &[String]) -> (LibraryProbe, Option<String>, Option<String>, bool) {
    #[cfg(windows)]
    {
        use std::ffi::{CStr, CString};
        use std::os::raw::{c_char, c_int, c_void};
        #[link(name = "kernel32")]
        extern "system" {
            fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        }
        let lib_name = "OpenCL.dll";
        let handle = cached_win_loadlibrary(lib_name);
        if handle.is_null() {
            return (
                LibraryProbe {
                    name: lib_name.to_string(),
                    in_public_libraries: false,
                    dlopen_ok: false,
                    detail: None,
                },
                None,
                None,
                false,
            );
        }
        let sym = |name: &str| -> *mut c_void {
            let c = CString::new(name).unwrap();
            unsafe { GetProcAddress(handle, c.as_ptr()) }
        };
        type ClGetPlatformIdsFn =
            unsafe extern "system" fn(u32, *mut *mut c_void, *mut u32) -> c_int;
        type ClGetDeviceIdsFn =
            unsafe extern "system" fn(*mut c_void, u64, u32, *mut *mut c_void, *mut u32) -> c_int;
        type ClGetDeviceInfoFn =
            unsafe extern "system" fn(*mut c_void, u32, usize, *mut c_void, *mut usize) -> c_int;
        let p_plat = sym("clGetPlatformIDs");
        let p_devs = sym("clGetDeviceIDs");
        let p_info = sym("clGetDeviceInfo");
        let mut dev_name = None;
        let mut dev_version = None;
        let mut fp16_support = false;
        if !p_plat.is_null() && !p_devs.is_null() && !p_info.is_null() {
            unsafe {
                let get_plats: ClGetPlatformIdsFn = std::mem::transmute(p_plat);
                let get_devs: ClGetDeviceIdsFn = std::mem::transmute(p_devs);
                let get_info: ClGetDeviceInfoFn = std::mem::transmute(p_info);
                let mut n_plat = 0u32;
                let mut plat: *mut c_void = std::ptr::null_mut();
                if get_plats(1, &mut plat, &mut n_plat) == 0 && n_plat > 0 && !plat.is_null() {
                    let mut n_dev = 0u32;
                    let mut dev: *mut c_void = std::ptr::null_mut();
                    if get_devs(plat, 0xFFFF_FFFF, 1, &mut dev, &mut n_dev) == 0
                        && n_dev > 0
                        && !dev.is_null()
                    {
                        let mut buf = [0u8; 256];
                        if get_info(
                            dev,
                            0x102B,
                            buf.len(),
                            buf.as_mut_ptr().cast(),
                            std::ptr::null_mut(),
                        ) == 0
                        {
                            dev_name = CStr::from_ptr(buf.as_ptr().cast::<c_char>())
                                .to_str()
                                .ok()
                                .map(|s| s.trim().to_string())
                                .filter(|s| !s.is_empty());
                        }
                        let mut vbuf = [0u8; 256];
                        if get_info(
                            dev,
                            0x102F,
                            vbuf.len(),
                            vbuf.as_mut_ptr().cast(),
                            std::ptr::null_mut(),
                        ) == 0
                        {
                            dev_version = CStr::from_ptr(vbuf.as_ptr().cast::<c_char>())
                                .to_str()
                                .ok()
                                .map(|s| s.trim().to_string())
                                .filter(|s| !s.is_empty());
                        }
                        let mut fp16_cfg = 0u64;
                        if get_info(
                            dev,
                            0x1033,
                            std::mem::size_of::<u64>(),
                            (&mut fp16_cfg as *mut u64).cast(),
                            std::ptr::null_mut(),
                        ) == 0
                        {
                            fp16_support = fp16_cfg != 0;
                        }
                    }
                }
            }
        }
        (
            LibraryProbe {
                name: lib_name.to_string(),
                in_public_libraries: false,
                dlopen_ok: true,
                detail: dev_name.clone(),
            },
            dev_name,
            dev_version,
            fp16_support,
        )
    }
    #[cfg(not(windows))]
    (
        LibraryProbe {
            name: "libOpenCL.so".to_string(),
            in_public_libraries: public_libs.iter().any(|l| l == "libOpenCL.so"),
            dlopen_ok: false,
            detail: None,
        },
        None,
        None,
        false,
    )
}

#[cfg(unix)]
fn probe_vulkan(
    public_libs: &[String],
) -> (LibraryProbe, Option<String>, Option<VulkanDeviceInfo>) {
    use std::ffi::CString;
    use std::os::raw::c_void;

    let candidates: &[&str] = if cfg!(target_os = "android") {
        &["libvulkan.so"]
    } else if cfg!(target_os = "macos") {
        &["libMoltenVK.dylib", "libvulkan.1.dylib", "libvulkan.dylib"]
    } else {
        &["libvulkan.so.1", "libvulkan.so"]
    };
    let mut lib_name = candidates[0];
    let mut handle = std::ptr::null_mut();
    for &cand in candidates {
        let h = cached_dlopen(cand);
        if !h.is_null() {
            lib_name = cand;
            handle = h;
            break;
        }
    }
    let in_public = cfg!(target_os = "android") || public_libs.iter().any(|l| l == lib_name);
    if handle.is_null() {
        return (
            LibraryProbe {
                name: lib_name.to_string(),
                in_public_libraries: in_public,
                dlopen_ok: false,
                detail: None,
            },
            None,
            None,
        );
    }

    let sym = |name: &str| -> *mut c_void {
        let c = CString::new(name).unwrap();
        unsafe { libc::dlsym(handle, c.as_ptr()) }
    };

    let mut raw_instance_ver: u32 = 1 << 22; // Vulkan 1.0 fallback
    let fn_enum_ver = sym("vkEnumerateInstanceVersion");
    let instance_version_str = if !fn_enum_ver.is_null() {
        type EnumVerFn = unsafe extern "C" fn(*mut u32) -> i32;
        let enum_ver: EnumVerFn = unsafe { std::mem::transmute(fn_enum_ver) };
        let mut raw_ver: u32 = 0;
        if unsafe { enum_ver(&mut raw_ver) } == 0 && raw_ver != 0 {
            raw_instance_ver = raw_ver;
            let (maj, min, pat) = unpack_vk_version(raw_ver);
            Some(format!("{maj}.{min}.{pat}"))
        } else {
            None
        }
    } else {
        Some("1.0.x".to_string())
    };

    let device_info = query_vulkan_physical_device(&sym, raw_instance_ver);
    let detail = match (&instance_version_str, &device_info) {
        (Some(v), Some(dev)) => Some(format!(
            "instance={v}, device={}.{}.{} ({})",
            dev.api_version.0, dev.api_version.1, dev.api_version.2, dev.device_name
        )),
        (Some(v), None) => Some(format!("instance={v}")),
        (None, Some(dev)) => Some(format!(
            "device={}.{}.{} ({})",
            dev.api_version.0, dev.api_version.1, dev.api_version.2, dev.device_name
        )),
        (None, None) => None,
    };

    (
        LibraryProbe {
            name: lib_name.to_string(),
            in_public_libraries: in_public,
            dlopen_ok: true,
            detail,
        },
        instance_version_str,
        device_info,
    )
}

#[cfg(any(unix, windows))]
fn unpack_vk_version(raw: u32) -> (u8, u8, u16) {
    let major = ((raw >> 22) & 0x7f) as u8;
    let minor = ((raw >> 12) & 0x3ff) as u8;
    let patch = (raw & 0xfff) as u16;
    (major, minor, patch)
}

#[cfg(any(unix, windows))]
fn query_vulkan_physical_device<F>(sym: &F, raw_instance_ver: u32) -> Option<VulkanDeviceInfo>
where
    F: Fn(&str) -> *mut std::os::raw::c_void,
{
    use std::ffi::CString;
    use std::os::raw::{c_char, c_int, c_void};

    // Exact #[repr(C)] definitions from Android NDK 27 vulkan_core.h
    #[repr(C)]
    struct VkApplicationInfo {
        s_type: u32,
        p_next: *const c_void,
        p_application_name: *const c_char,
        application_version: u32,
        p_engine_name: *const c_char,
        engine_version: u32,
        api_version: u32,
    }

    #[repr(C)]
    struct VkInstanceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        p_application_info: *const VkApplicationInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
    }

    #[repr(C)]
    struct VkPhysicalDeviceLimits {
        max_image_dimension_1d: u32,
        max_image_dimension_2d: u32,
        max_image_dimension_3d: u32,
        max_image_dimension_cube: u32,
        max_image_array_layers: u32,
        max_texel_buffer_elements: u32,
        max_uniform_buffer_range: u32,
        max_storage_buffer_range: u32,
        max_push_constants_size: u32,
        max_memory_allocation_count: u32,
        max_sampler_allocation_count: u32,
        buffer_image_granularity: u64,
        sparse_address_space_size: u64,
        max_bound_descriptor_sets: u32,
        max_per_stage_descriptor_samplers: u32,
        max_per_stage_descriptor_uniform_buffers: u32,
        max_per_stage_descriptor_storage_buffers: u32,
        max_per_stage_descriptor_sampled_images: u32,
        max_per_stage_descriptor_storage_images: u32,
        max_per_stage_descriptor_input_attachments: u32,
        max_per_stage_resources: u32,
        max_descriptor_set_samplers: u32,
        max_descriptor_set_uniform_buffers: u32,
        max_descriptor_set_uniform_buffers_dynamic: u32,
        max_descriptor_set_storage_buffers: u32,
        max_descriptor_set_storage_buffers_dynamic: u32,
        max_descriptor_set_sampled_images: u32,
        max_descriptor_set_storage_images: u32,
        max_descriptor_set_input_attachments: u32,
        max_vertex_input_attributes: u32,
        max_vertex_input_bindings: u32,
        max_vertex_input_attribute_offset: u32,
        max_vertex_input_binding_stride: u32,
        max_vertex_output_components: u32,
        max_tessellation_generation_level: u32,
        max_tessellation_patch_size: u32,
        max_tessellation_control_per_vertex_input_components: u32,
        max_tessellation_control_per_vertex_output_components: u32,
        max_tessellation_control_per_patch_output_components: u32,
        max_tessellation_control_total_output_components: u32,
        max_tessellation_evaluation_input_components: u32,
        max_tessellation_evaluation_output_components: u32,
        max_geometry_shader_invocations: u32,
        max_geometry_input_components: u32,
        max_geometry_output_components: u32,
        max_geometry_output_vertices: u32,
        max_geometry_total_output_components: u32,
        max_fragment_input_components: u32,
        max_fragment_output_attachments: u32,
        max_fragment_dual_src_attachments: u32,
        max_fragment_combined_output_resources: u32,
        max_compute_shared_memory_size: u32,
        max_compute_work_group_count: [u32; 3],
        max_compute_work_group_invocations: u32,
        max_compute_work_group_size: [u32; 3],
        sub_pixel_precision_bits: u32,
        sub_texel_precision_bits: u32,
        mipmap_precision_bits: u32,
        max_draw_indexed_index_value: u32,
        max_draw_indirect_count: u32,
        max_sampler_lod_bias: f32,
        max_sampler_anisotropy: f32,
        max_viewports: u32,
        max_viewport_dimensions: [u32; 2],
        viewport_bounds_range: [f32; 2],
        viewport_sub_pixel_bits: u32,
        min_memory_map_alignment: usize,
        min_texel_buffer_offset_alignment: u64,
        min_uniform_buffer_offset_alignment: u64,
        min_storage_buffer_offset_alignment: u64,
        min_texel_offset: i32,
        max_texel_offset: u32,
        min_texel_gather_offset: i32,
        max_texel_gather_offset: u32,
        min_interpolation_offset: f32,
        max_interpolation_offset: f32,
        sub_pixel_interpolation_offset_bits: u32,
        max_framebuffer_width: u32,
        max_framebuffer_height: u32,
        max_framebuffer_layers: u32,
        framebuffer_color_sample_counts: u32,
        framebuffer_depth_sample_counts: u32,
        framebuffer_stencil_sample_counts: u32,
        framebuffer_no_attachments_sample_counts: u32,
        max_color_attachments: u32,
        sampled_image_color_sample_counts: u32,
        sampled_image_integer_sample_counts: u32,
        sampled_image_depth_sample_counts: u32,
        sampled_image_stencil_sample_counts: u32,
        storage_image_sample_counts: u32,
        max_sample_mask_words: u32,
        timestamp_compute_and_graphics: u32,
        timestamp_period: f32,
        max_clip_distances: u32,
        max_cull_distances: u32,
        max_combined_clip_and_cull_distances: u32,
        discrete_queue_priorities: u32,
        point_size_range: [f32; 2],
        line_width_range: [f32; 2],
        point_size_granularity: f32,
        line_width_granularity: f32,
        strict_lines: u32,
        standard_sample_locations: u32,
        optimal_buffer_copy_offset_alignment: u64,
        optimal_buffer_copy_row_pitch_alignment: u64,
        non_coherent_atom_size: u64,
    }

    #[repr(C)]
    struct VkPhysicalDeviceSparseProperties {
        residency_standard_2d_block_shape: u32,
        residency_standard_2d_multisample_block_shape: u32,
        residency_standard_3d_block_shape: u32,
        residency_aligned_mip_size: u32,
        residency_non_resident_strict: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceProperties {
        api_version: u32,
        driver_version: u32,
        vendor_id: u32,
        device_id: u32,
        device_type: u32,
        device_name: [u8; 256],
        pipeline_cache_uuid: [u8; 16],
        limits: VkPhysicalDeviceLimits,
        sparse_properties: VkPhysicalDeviceSparseProperties,
    }

    #[repr(C)]
    struct VkPhysicalDeviceSubgroupProperties {
        s_type: u32,
        p_next: *mut c_void,
        subgroup_size: u32,
        supported_stages: u32,
        supported_operations: u32,
        quad_operations_in_all_stages: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceProperties2 {
        s_type: u32,
        p_next: *mut c_void,
        properties: VkPhysicalDeviceProperties,
    }

    #[repr(C)]
    struct VkPhysicalDeviceShaderFloat16Int8Features {
        s_type: u32,
        p_next: *mut c_void,
        shader_float16: u32,
        shader_int8: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceFeatures2 {
        s_type: u32,
        p_next: *mut c_void,
        // 55 VkBool32 fields in VkPhysicalDeviceFeatures
        features: [u32; 55],
    }

    const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
    const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: u32 = 1_000_094_000;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1_000_059_000;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1_000_059_001;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: u32 = 1_000_082_000;

    type CreateInstanceFn = unsafe extern "system" fn(
        *const VkInstanceCreateInfo,
        *const c_void,
        *mut *mut c_void,
    ) -> c_int;
    type DestroyInstanceFn = unsafe extern "system" fn(*mut c_void, *const c_void);
    type EnumDevicesFn =
        unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut c_void) -> c_int;
    type GetPropsFn = unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDeviceProperties);
    type GetProps2Fn = unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDeviceProperties2);
    type GetFeatures2Fn = unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDeviceFeatures2);

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct QueueFamily {
        flags: u32,
        count: u32,
        timestamp_bits: u32,
        transfer_granularity: [u32; 3],
    }
    type GetQueues = unsafe extern "system" fn(*mut c_void, *mut u32, *mut QueueFamily);
    let queues = sym("vkGetPhysicalDeviceQueueFamilyProperties");
    if queues.is_null() {
        return None;
    }
    let p_create = sym("vkCreateInstance");
    let p_destroy = sym("vkDestroyInstance");
    let p_enum = sym("vkEnumeratePhysicalDevices");
    let p_props = sym("vkGetPhysicalDeviceProperties");
    if p_create.is_null() || p_destroy.is_null() || p_enum.is_null() || p_props.is_null() {
        return None;
    }

    unsafe {
        let create_instance: CreateInstanceFn = std::mem::transmute(p_create);
        let destroy_instance: DestroyInstanceFn = std::mem::transmute(p_destroy);
        let enum_devices: EnumDevicesFn = std::mem::transmute(p_enum);
        let get_props: GetPropsFn = std::mem::transmute(p_props);

        let app_name = CString::new("pocketnpu").unwrap();
        let req_api = if raw_instance_ver >= ((1 << 22) | (1 << 12)) {
            (1 << 22) | (1 << 12)
        } else {
            1 << 22
        };

        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: std::ptr::null(),
            p_application_name: app_name.as_ptr(),
            application_version: 1,
            p_engine_name: app_name.as_ptr(),
            engine_version: 1,
            api_version: req_api,
        };
        let create_info = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: std::ptr::null(),
            flags: 0,
            p_application_info: &app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: std::ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: std::ptr::null(),
        };

        let mut instance: *mut c_void = std::ptr::null_mut();
        if create_instance(&create_info, std::ptr::null(), &mut instance) != 0 || instance.is_null()
        {
            return None;
        }

        let mut dev_count: u32 = 0;
        let rc = enum_devices(instance, &mut dev_count, std::ptr::null_mut());
        if rc != 0 || dev_count == 0 {
            destroy_instance(instance, std::ptr::null());
            return None;
        }

        if dev_count > 256 {
            destroy_instance(instance, std::ptr::null());
            return None;
        }
        let mut phys_devs = vec![std::ptr::null_mut(); dev_count as usize];
        let rc = enum_devices(instance, &mut dev_count, phys_devs.as_mut_ptr());
        if rc != 0 || dev_count == 0 {
            destroy_instance(instance, std::ptr::null());
            return None;
        }
        let get_queues: GetQueues = std::mem::transmute(queues);
        // Match the execution backend's device ordering and optional name hint.
        let hint = std::env::var("POCKETNPU_VK_DEVICE")
            .ok()
            .map(|s| s.to_lowercase());
        let mut best = None;
        let mut top_score = -1;
        for phys in phys_devs
            .into_iter()
            .take(dev_count as usize)
            .filter(|p| !p.is_null())
        {
            let mut count = 0;
            get_queues(phys, &mut count, std::ptr::null_mut());
            if count == 0 || count > 4096 {
                continue;
            }
            let mut families = vec![QueueFamily::default(); count as usize];
            get_queues(phys, &mut count, families.as_mut_ptr());
            let Some(index) = families
                .iter()
                .take(count as usize)
                .position(|q| q.count > 0 && q.flags & 2 != 0)
            else {
                continue;
            };
            let mut props: VkPhysicalDeviceProperties = std::mem::zeroed();
            get_props(phys, &mut props);
            let end = props
                .device_name
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(props.device_name.len());
            let name = String::from_utf8_lossy(&props.device_name[..end])
                .trim()
                .to_string();
            let mut score = match props.device_type {
                2 => 1000,
                1 => 500,
                3 => 250,
                4 => 100,
                _ => 50,
            };
            if hint
                .as_ref()
                .is_some_and(|h| name.to_lowercase().contains(h))
            {
                score += 10000;
            }
            if score > top_score {
                top_score = score;
                best = Some((phys, props, index as u32, name));
            }
        }
        let Some((phys, props, compute_queue_family, device_name)) = best else {
            destroy_instance(instance, std::ptr::null());
            return None;
        };
        let api_version = unpack_vk_version(props.api_version);
        let prefill_eligible = eligible_for_prefill(
            raw_instance_ver,
            props.api_version,
            props.device_type,
            props.limits.max_compute_work_group_invocations,
            props.limits.max_compute_work_group_size,
        );

        let mut subgroup_size = 0u32;
        let mut float16_int8_support = false;

        #[repr(C)]
        struct VkMemoryType {
            property_flags: u32,
            heap_index: u32,
        }
        #[repr(C)]
        struct VkMemoryHeap {
            size: u64,
            flags: u32,
        }
        #[repr(C)]
        struct VkPhysicalDeviceMemoryProperties {
            memory_type_count: u32,
            memory_types: [VkMemoryType; 32],
            memory_heap_count: u32,
            memory_heaps: [VkMemoryHeap; 16],
        }
        type GetMemPropsFn =
            unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDeviceMemoryProperties);
        let mut device_local_bytes = 0u64;
        let p_mem_props = sym("vkGetPhysicalDeviceMemoryProperties");
        if !p_mem_props.is_null() {
            let get_mem_props: GetMemPropsFn = std::mem::transmute(p_mem_props);
            let mut mem_props: VkPhysicalDeviceMemoryProperties = std::mem::zeroed();
            get_mem_props(phys, &mut mem_props);
            let hc = (mem_props.memory_heap_count as usize).min(16);
            device_local_bytes = mem_props.memory_heaps[..hc]
                .iter()
                .filter(|h| (h.flags & 0x1) != 0)
                .map(|h| h.size)
                .max()
                .unwrap_or(0);
        }
        let device_type = Some(
            match props.device_type {
                2 => "DISCRETE_GPU",
                1 => "INTEGRATED_GPU",
                3 => "VIRTUAL_GPU",
                4 => "CPU",
                _ => "OTHER",
            }
            .to_string(),
        );

        // Vulkan 1.1+ exposes subgroup properties and 16-bit/8-bit shader features via Properties2/Features2.
        if req_api >= ((1 << 22) | (1 << 12)) && (api_version.0, api_version.1) >= (1, 1) {
            let p_props2 = sym("vkGetPhysicalDeviceProperties2");
            if !p_props2.is_null() {
                let get_props2: GetProps2Fn = std::mem::transmute(p_props2);
                let mut subgroup = VkPhysicalDeviceSubgroupProperties {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                    p_next: std::ptr::null_mut(),
                    subgroup_size: 0,
                    supported_stages: 0,
                    supported_operations: 0,
                    quad_operations_in_all_stages: 0,
                };
                let mut props2: VkPhysicalDeviceProperties2 = std::mem::zeroed();
                props2.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                props2.p_next = (&mut subgroup as *mut VkPhysicalDeviceSubgroupProperties).cast();
                get_props2(phys, &mut props2);
                subgroup_size = subgroup.subgroup_size;
            }

            let p_feats2 = sym("vkGetPhysicalDeviceFeatures2");
            if !p_feats2.is_null() {
                let get_feats2: GetFeatures2Fn = std::mem::transmute(p_feats2);
                let mut f16i8 = VkPhysicalDeviceShaderFloat16Int8Features {
                    s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
                    p_next: std::ptr::null_mut(),
                    shader_float16: 0,
                    shader_int8: 0,
                };
                let mut feats2: VkPhysicalDeviceFeatures2 = std::mem::zeroed();
                feats2.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                feats2.p_next =
                    (&mut f16i8 as *mut VkPhysicalDeviceShaderFloat16Int8Features).cast();
                get_feats2(phys, &mut feats2);
                float16_int8_support = f16i8.shader_float16 != 0 && f16i8.shader_int8 != 0;
            }
        }

        destroy_instance(instance, std::ptr::null());

        Some(VulkanDeviceInfo {
            device_name,
            api_version,
            compute_queue_family,
            prefill_eligible,
            driver_version: props.driver_version,
            max_compute_workgroup_invocations: props.limits.max_compute_work_group_invocations,
            subgroup_size,
            float16_int8_support,
            device_local_bytes,
            device_type,
        })
    }
}

#[cfg(not(unix))]
fn probe_vulkan(
    _public_libs: &[String],
) -> (LibraryProbe, Option<String>, Option<VulkanDeviceInfo>) {
    #[cfg(windows)]
    {
        use std::ffi::CString;
        use std::os::raw::{c_char, c_void};
        #[link(name = "kernel32")]
        extern "system" {
            fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        }
        let lib_name = "vulkan-1.dll";
        let handle = cached_win_loadlibrary(lib_name);
        if handle.is_null() {
            return (
                LibraryProbe {
                    name: lib_name.to_string(),
                    in_public_libraries: false,
                    dlopen_ok: false,
                    detail: None,
                },
                None,
                None,
            );
        }
        let sym = |name: &str| -> *mut c_void {
            let c = CString::new(name).unwrap();
            unsafe { GetProcAddress(handle, c.as_ptr()) }
        };
        let mut raw_instance_ver = 1 << 22;
        let fn_enum_ver = sym("vkEnumerateInstanceVersion");
        let instance_ver = if !fn_enum_ver.is_null() {
            type EnumVerFn = unsafe extern "system" fn(*mut u32) -> i32;
            let enum_ver: EnumVerFn = unsafe { std::mem::transmute(fn_enum_ver) };
            let mut raw = 0u32;
            if unsafe { enum_ver(&mut raw) } == 0 && raw != 0 {
                raw_instance_ver = raw;
                let maj = (raw >> 22) & 0x7f;
                let min = (raw >> 12) & 0x3ff;
                let pat = raw & 0xfff;
                Some(format!("{maj}.{min}.{pat}"))
            } else {
                None
            }
        } else {
            Some("1.0.x".to_string())
        };
        (
            LibraryProbe {
                name: lib_name.to_string(),
                in_public_libraries: false,
                dlopen_ok: true,
                detail: instance_ver.as_ref().map(|v| format!("instance={v}")),
            },
            instance_ver,
            query_vulkan_physical_device(&sym, raw_instance_ver),
        )
    }
    #[cfg(not(windows))]
    (
        LibraryProbe {
            name: "vulkan".to_string(),
            in_public_libraries: false,
            dlopen_ok: false,
            detail: None,
        },
        None,
        None,
    )
}

// The backend builds both 16 x 16 matrix and 256 x 1 normalization pipelines.
// A software Vulkan device must not be advertised as a hardware GPU.
#[cfg(any(unix, windows))]
fn eligible_for_prefill(
    instance: u32,
    api: u32,
    kind: u32,
    invocations: u32,
    dims: [u32; 3],
) -> bool {
    const V11: u32 = (1 << 22) | (1 << 12);
    instance >= V11
        && api >= V11
        && matches!(kind, 1..=3)
        && invocations >= 256
        && dims[0] >= 256
        && dims[1] >= 16
        && dims[2] >= 1
}

#[cfg(all(test, any(unix, windows)))]
#[test]
fn vulkan_loader_alone_cannot_qualify_a_device() {
    let v = (1 << 22) | (3 << 12) | 300;
    assert_eq!(unpack_vk_version(v), (1, 3, 300));
    assert!(eligible_for_prefill(v, v, 2, 256, [256, 16, 1]));
    assert!(!eligible_for_prefill(v, v, 4, 256, [256, 16, 1]));
    assert!(!eligible_for_prefill(v, 1 << 22, 2, 256, [256, 16, 1]));
    assert!(!eligible_for_prefill(v, v, 2, 128, [256, 16, 1]));
    assert!(!eligible_for_prefill(v, v, 2, 512, [128, 128, 1]));
}
