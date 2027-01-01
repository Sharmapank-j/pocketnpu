//! Lightweight zero-dependency OpenCL platform & GPU/Adreno device capability probe.

use std::ffi::CStr;
#[cfg(windows)]
use std::os::raw::c_char;
use std::os::raw::{c_int, c_uint, c_void};

use serde::Serialize;

type ClInt = c_int;
type ClUint = c_uint;
type ClPlatformId = *mut c_void;
type ClDeviceId = *mut c_void;
type ClDeviceType = u64;

const CL_SUCCESS: ClInt = 0;
const CL_DEVICE_TYPE_ALL: ClDeviceType = 0xFFFF_FFFF;
const CL_PLATFORM_NAME: ClUint = 0x0902;
const CL_PLATFORM_VERSION: ClUint = 0x0901;
const CL_DEVICE_TYPE: ClUint = 0x1000;
const CL_DEVICE_MAX_COMPUTE_UNITS: ClUint = 0x1002;
const CL_DEVICE_MAX_WORK_GROUP_SIZE: ClUint = 0x1004;
const CL_DEVICE_MAX_CLOCK_FREQUENCY: ClUint = 0x100C;
const CL_DEVICE_GLOBAL_MEM_SIZE: ClUint = 0x101F;
const CL_DEVICE_NAME: ClUint = 0x102B;
const CL_DEVICE_VENDOR: ClUint = 0x102C;
const CL_DEVICE_VERSION: ClUint = 0x102F;
const CL_DEVICE_EXTENSIONS: ClUint = 0x1030;

type FnClGetPlatformIDs =
    unsafe extern "system" fn(ClUint, *mut ClPlatformId, *mut ClUint) -> ClInt;
type FnClGetPlatformInfo =
    unsafe extern "system" fn(ClPlatformId, ClUint, usize, *mut c_void, *mut usize) -> ClInt;
type FnClGetDeviceIDs = unsafe extern "system" fn(
    ClPlatformId,
    ClDeviceType,
    ClUint,
    *mut ClDeviceId,
    *mut ClUint,
) -> ClInt;
type FnClGetDeviceInfo =
    unsafe extern "system" fn(ClDeviceId, ClUint, usize, *mut c_void, *mut usize) -> ClInt;

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenClDevice {
    pub name: String,
    pub vendor: String,
    pub device_type: String,
    pub version: String,
    pub compute_units: u32,
    pub max_clock_mhz: u32,
    pub global_mem_mib: u64,
    pub max_work_group_size: usize,
    pub has_fp16: bool,
    pub has_qcom_dotprod_hint: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenClPlatform {
    pub name: String,
    pub version: String,
    pub devices: Vec<OpenClDevice>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OpenClReport {
    pub available: bool,
    pub unavailable_reason: Option<String>,
    pub platforms: Vec<OpenClPlatform>,
}

struct OpenClFns {
    get_platform_ids: FnClGetPlatformIDs,
    get_platform_info: FnClGetPlatformInfo,
    get_device_ids: FnClGetDeviceIDs,
    get_device_info: FnClGetDeviceInfo,
}

fn load_opencl_fns() -> Result<OpenClFns, String> {
    #[cfg(windows)]
    unsafe {
        let lib = LoadLibraryA(c"OpenCL.dll".as_ptr());
        if lib.is_null() {
            return Err("OpenCL.dll not present".to_string());
        }
        let sym = |name: &CStr| -> Result<*mut c_void, String> {
            let p = GetProcAddress(lib, name.as_ptr());
            if p.is_null() {
                Err(format!("Missing OpenCL symbol {}", name.to_string_lossy()))
            } else {
                Ok(p)
            }
        };
        Ok(OpenClFns {
            get_platform_ids: std::mem::transmute::<*mut c_void, FnClGetPlatformIDs>(sym(
                c"clGetPlatformIDs",
            )?),
            get_platform_info: std::mem::transmute::<*mut c_void, FnClGetPlatformInfo>(sym(
                c"clGetPlatformInfo",
            )?),
            get_device_ids: std::mem::transmute::<*mut c_void, FnClGetDeviceIDs>(sym(
                c"clGetDeviceIDs",
            )?),
            get_device_info: std::mem::transmute::<*mut c_void, FnClGetDeviceInfo>(sym(
                c"clGetDeviceInfo",
            )?),
        })
    }
    #[cfg(unix)]
    unsafe {
        let candidates: &[&CStr] = if cfg!(target_os = "android") {
            &[c"libOpenCL.so", c"/vendor/lib64/libOpenCL.so"]
        } else if cfg!(target_os = "macos") {
            &[c"/System/Library/Frameworks/OpenCL.framework/OpenCL"]
        } else {
            &[c"libOpenCL.so.1", c"libOpenCL.so"]
        };
        for cand in candidates {
            let lib = libc::dlopen(cand.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if lib.is_null() {
                continue;
            }
            let sym = |name: &CStr| -> Result<*mut c_void, String> {
                let p = libc::dlsym(lib, name.as_ptr());
                if p.is_null() {
                    Err(format!("Missing OpenCL symbol {}", name.to_string_lossy()))
                } else {
                    Ok(p)
                }
            };
            if let (Ok(p1), Ok(p2), Ok(p3), Ok(p4)) = (
                sym(c"clGetPlatformIDs"),
                sym(c"clGetPlatformInfo"),
                sym(c"clGetDeviceIDs"),
                sym(c"clGetDeviceInfo"),
            ) {
                return Ok(OpenClFns {
                    get_platform_ids: std::mem::transmute::<*mut c_void, FnClGetPlatformIDs>(p1),
                    get_platform_info: std::mem::transmute::<*mut c_void, FnClGetPlatformInfo>(p2),
                    get_device_ids: std::mem::transmute::<*mut c_void, FnClGetDeviceIDs>(p3),
                    get_device_info: std::mem::transmute::<*mut c_void, FnClGetDeviceInfo>(p4),
                });
            }
        }
        Err("Failed to dlopen libOpenCL.so".to_string())
    }
    #[cfg(not(any(windows, unix)))]
    {
        Err("OpenCL probe unsupported on this OS".to_string())
    }
}

fn query_string(query: impl Fn(*mut c_void, usize, *mut usize) -> ClInt) -> String {
    let mut len = 0usize;
    if query(std::ptr::null_mut(), 0, &mut len) != CL_SUCCESS || len == 0 {
        return String::new();
    }
    let mut buf = vec![0u8; len.min(4096)];
    if query(
        buf.as_mut_ptr() as *mut c_void,
        buf.len(),
        std::ptr::null_mut(),
    ) != CL_SUCCESS
    {
        return String::new();
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).trim().to_string()
}

pub fn probe_opencl() -> OpenClReport {
    let fns = match load_opencl_fns() {
        Ok(f) => f,
        Err(reason) => {
            return OpenClReport {
                available: false,
                unavailable_reason: Some(reason),
                platforms: Vec::new(),
            };
        }
    };

    let mut num_plat: ClUint = 0;
    let rc = unsafe { (fns.get_platform_ids)(0, std::ptr::null_mut(), &mut num_plat) };
    if rc != CL_SUCCESS || num_plat == 0 {
        return OpenClReport {
            available: false,
            unavailable_reason: Some(format!("clGetPlatformIDs found 0 platforms (rc={rc})")),
            platforms: Vec::new(),
        };
    }

    let mut plat_ids = vec![std::ptr::null_mut(); num_plat as usize];
    let rc =
        unsafe { (fns.get_platform_ids)(num_plat, plat_ids.as_mut_ptr(), std::ptr::null_mut()) };
    if rc != CL_SUCCESS {
        return OpenClReport {
            available: false,
            unavailable_reason: Some(format!("clGetPlatformIDs list failed (rc={rc})")),
            platforms: Vec::new(),
        };
    }

    let mut platforms = Vec::new();
    for &pid in &plat_ids {
        let plat_name = query_string(|p, sz, out| unsafe {
            (fns.get_platform_info)(pid, CL_PLATFORM_NAME, sz, p, out)
        });
        let plat_ver = query_string(|p, sz, out| unsafe {
            (fns.get_platform_info)(pid, CL_PLATFORM_VERSION, sz, p, out)
        });

        let mut num_devs: ClUint = 0;
        let rc = unsafe {
            (fns.get_device_ids)(
                pid,
                CL_DEVICE_TYPE_ALL,
                0,
                std::ptr::null_mut(),
                &mut num_devs,
            )
        };
        let mut devices = Vec::new();
        if rc == CL_SUCCESS && num_devs > 0 {
            let mut dev_ids = vec![std::ptr::null_mut(); num_devs as usize];
            if unsafe {
                (fns.get_device_ids)(
                    pid,
                    CL_DEVICE_TYPE_ALL,
                    num_devs,
                    dev_ids.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            } == CL_SUCCESS
            {
                for &did in &dev_ids {
                    let name = query_string(|p, sz, out| unsafe {
                        (fns.get_device_info)(did, CL_DEVICE_NAME, sz, p, out)
                    });
                    let vendor = query_string(|p, sz, out| unsafe {
                        (fns.get_device_info)(did, CL_DEVICE_VENDOR, sz, p, out)
                    });
                    let version = query_string(|p, sz, out| unsafe {
                        (fns.get_device_info)(did, CL_DEVICE_VERSION, sz, p, out)
                    });
                    let exts = query_string(|p, sz, out| unsafe {
                        (fns.get_device_info)(did, CL_DEVICE_EXTENSIONS, sz, p, out)
                    });
                    let mut dtype: ClDeviceType = 0;
                    let mut cu: u32 = 0;
                    let mut clk: u32 = 0;
                    let mut gmem: u64 = 0;
                    let mut wgs: usize = 0;
                    unsafe {
                        (fns.get_device_info)(
                            did,
                            CL_DEVICE_TYPE,
                            std::mem::size_of::<ClDeviceType>(),
                            &mut dtype as *mut _ as *mut c_void,
                            std::ptr::null_mut(),
                        );
                        (fns.get_device_info)(
                            did,
                            CL_DEVICE_MAX_COMPUTE_UNITS,
                            std::mem::size_of::<u32>(),
                            &mut cu as *mut _ as *mut c_void,
                            std::ptr::null_mut(),
                        );
                        (fns.get_device_info)(
                            did,
                            CL_DEVICE_MAX_CLOCK_FREQUENCY,
                            std::mem::size_of::<u32>(),
                            &mut clk as *mut _ as *mut c_void,
                            std::ptr::null_mut(),
                        );
                        (fns.get_device_info)(
                            did,
                            CL_DEVICE_GLOBAL_MEM_SIZE,
                            std::mem::size_of::<u64>(),
                            &mut gmem as *mut _ as *mut c_void,
                            std::ptr::null_mut(),
                        );
                        (fns.get_device_info)(
                            did,
                            CL_DEVICE_MAX_WORK_GROUP_SIZE,
                            std::mem::size_of::<usize>(),
                            &mut wgs as *mut _ as *mut c_void,
                            std::ptr::null_mut(),
                        );
                    }
                    let type_str = match dtype {
                        2 => "CPU",
                        4 => "GPU",
                        8 => "ACCELERATOR",
                        _ => "OTHER",
                    };
                    devices.push(OpenClDevice {
                        name,
                        vendor,
                        device_type: type_str.to_string(),
                        version,
                        compute_units: cu,
                        max_clock_mhz: clk,
                        global_mem_mib: gmem / (1024 * 1024),
                        max_work_group_size: wgs,
                        has_fp16: exts.contains("cl_khr_fp16"),
                        has_qcom_dotprod_hint: exts.contains("cl_arm_integer_dot_product")
                            || exts.contains("cl_qcom_"),
                    });
                }
            }
        }
        platforms.push(OpenClPlatform {
            name: plat_name,
            version: plat_ver,
            devices,
        });
    }

    OpenClReport {
        available: !platforms.is_empty(),
        unavailable_reason: None,
        platforms,
    }
}

pub fn format_opencl_report(r: &OpenClReport) -> String {
    let mut out = String::from("=== PocketNPU OpenCL Capability Probe ===\n");
    if !r.available {
        out.push_str(&format!(
            "Status : Unavailable ({})\n",
            r.unavailable_reason.as_deref().unwrap_or("unknown")
        ));
        return out;
    }
    for plat in &r.platforms {
        out.push_str(&format!("Platform: {} ({})\n", plat.name, plat.version));
        for dev in &plat.devices {
            out.push_str(&format!(
                "  - {} [{}] | {} | CUs={} @ {} MHz | VRAM={} MiB | max_wg={} | fp16={} qcom/dot={}\n",
                dev.name,
                dev.device_type,
                dev.version,
                dev.compute_units,
                dev.max_clock_mhz,
                dev.global_mem_mib,
                dev.max_work_group_size,
                dev.has_fp16,
                dev.has_qcom_dotprod_hint
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opencl_probe_does_not_panic() {
        let rep = probe_opencl();
        let text = format_opencl_report(&rep);
        assert!(text.contains("PocketNPU OpenCL"));
    }
}
