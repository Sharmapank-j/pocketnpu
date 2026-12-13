//! Dual-tier thermal discovery: graceful sysfs zones + Android NDK `AThermalManager`.

use std::fs;
use std::path::Path;

use serde::Serialize;

/// Thermal zone reading from Linux/Android `/sys/class/thermal/thermal_zone*`.
#[derive(Debug, Clone, Serialize)]
pub struct ThermalZone {
    pub name: String,
    pub zone_type: String,
    pub temp_millicelsius: i64,
}

/// Thermal status severity reported by Android NDK `AThermalManager`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum AndroidThermalStatus {
    None,
    Light,
    Moderate,
    Severe,
    Critical,
    Emergency,
    Shutdown,
    Unknown(i32),
}

impl AndroidThermalStatus {
    pub fn from_raw(code: i32) -> Self {
        match code {
            0 => Self::None,
            1 => Self::Light,
            2 => Self::Moderate,
            3 => Self::Severe,
            4 => Self::Critical,
            5 => Self::Emergency,
            6 => Self::Shutdown,
            other => Self::Unknown(other),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::Light => "LIGHT",
            Self::Moderate => "MODERATE",
            Self::Severe => "SEVERE",
            Self::Critical => "CRITICAL",
            Self::Emergency => "EMERGENCY",
            Self::Shutdown => "SHUTDOWN",
            Self::Unknown(_) => "UNKNOWN",
        }
    }
}

/// Dual-tier thermal report.
#[derive(Debug, Clone, Serialize)]
pub struct ThermalProfile {
    pub sysfs_accessible: bool,
    pub zones: Vec<ThermalZone>,
    pub ndk_thermal_status: Option<AndroidThermalStatus>,
    pub ndk_headroom_10s: Option<f32>,
}

/// Collect available thermal information without assuming sysfs permissions.
pub fn probe_thermal() -> ThermalProfile {
    let (sysfs_accessible, zones) = read_sysfs_thermal_zones();
    let (ndk_thermal_status, ndk_headroom_10s) = probe_android_ndk_thermal(10);
    ThermalProfile {
        sysfs_accessible,
        zones,
        ndk_thermal_status,
        ndk_headroom_10s,
    }
}

fn read_sysfs_thermal_zones() -> (bool, Vec<ThermalZone>) {
    let root = Path::new("/sys/class/thermal");
    let Ok(entries) = fs::read_dir(root) else {
        return (false, Vec::new());
    };

    let mut zones = Vec::new();
    let mut any_readable = false;

    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with("thermal_zone") {
            continue;
        }
        let path = entry.path();
        let Ok(zone_type) = fs::read_to_string(path.join("type")) else {
            continue;
        };
        let Ok(temp_raw) = fs::read_to_string(path.join("temp")) else {
            continue;
        };
        if let Ok(temp_mc) = temp_raw.trim().parse::<i64>() {
            any_readable = true;
            zones.push(ThermalZone {
                name,
                zone_type: zone_type.trim().to_string(),
                temp_millicelsius: temp_mc,
            });
        }
    }

    zones.sort_by(|a, b| a.name.cmp(&b.name));
    (any_readable, zones)
}

#[cfg(target_os = "android")]
fn android_lib_handle() -> Option<*mut libc::c_void> {
    use std::ffi::CString;
    use std::sync::OnceLock;

    // Android NDK docs warn against dlclose() on system libraries like libandroid.so;
    // hold one process-lifetime handle in a OnceLock instead of reopening per probe.
    static LIBANDROID: OnceLock<usize> = OnceLock::new();

    let ptr = *LIBANDROID.get_or_init(|| {
        let name = CString::new("libandroid.so").unwrap();
        let h = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD) };
        let h = if h.is_null() {
            unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW) }
        } else {
            h
        };
        h as usize
    });

    if ptr == 0 {
        None
    } else {
        Some(ptr as *mut libc::c_void)
    }
}

#[cfg(target_os = "android")]
fn probe_android_ndk_thermal(forecast_seconds: i32) -> (Option<AndroidThermalStatus>, Option<f32>) {
    use std::ffi::CString;
    use std::os::raw::{c_int, c_void};

    let Some(handle) = android_lib_handle() else {
        return (None, None);
    };

    let sym = |name: &str| -> *mut c_void {
        let c = CString::new(name).unwrap();
        unsafe { libc::dlsym(handle, c.as_ptr()) }
    };

    let acquire_ptr = sym("AThermal_acquireManager");
    let release_ptr = sym("AThermal_releaseManager");
    let status_ptr = sym("AThermal_getCurrentThermalStatus");
    let headroom_ptr = sym("AThermal_getThermalHeadroom");

    if acquire_ptr.is_null() || release_ptr.is_null() || status_ptr.is_null() {
        return (None, None);
    }

    type AcquireFn = unsafe extern "C" fn() -> *mut c_void;
    type ReleaseFn = unsafe extern "C" fn(*mut c_void);
    type StatusFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type HeadroomFn = unsafe extern "C" fn(*mut c_void, c_int) -> f32;

    unsafe {
        let acquire: AcquireFn = std::mem::transmute(acquire_ptr);
        let release: ReleaseFn = std::mem::transmute(release_ptr);
        let get_status: StatusFn = std::mem::transmute(status_ptr);

        let mgr = acquire();
        if mgr.is_null() {
            return (None, None);
        }

        let status = AndroidThermalStatus::from_raw(get_status(mgr));
        let headroom = if !headroom_ptr.is_null() {
            let get_headroom: HeadroomFn = std::mem::transmute(headroom_ptr);
            let h = get_headroom(mgr, forecast_seconds as c_int);
            if h.is_nan() {
                None
            } else {
                Some(h)
            }
        } else {
            None
        };

        release(mgr);
        (Some(status), headroom)
    }
}

#[cfg(not(target_os = "android"))]
fn probe_android_ndk_thermal(
    _forecast_seconds: i32,
) -> (Option<AndroidThermalStatus>, Option<f32>) {
    (None, None)
}
