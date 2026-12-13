//! Storage capacity and external/OTG mount point discovery via `statfs(2)`.

use std::fs;
use std::path::Path;

use serde::Serialize;

/// Capacity snapshot for a probed storage path.
#[derive(Debug, Clone, Serialize)]
pub struct StorageTarget {
    pub path: String,
    pub filesystem: String,
    pub total_kib: u64,
    pub available_kib: u64,
    pub mount_point: String,
    pub is_removable_hint: bool,
}

/// Probe primary internal storage paths and any mounted external/OTG volumes.
pub fn probe_default_storage() -> Vec<StorageTarget> {
    probe_storage_with_extra_paths(&[])
}

/// Probe primary internal storage paths, mounted external/OTG volumes, plus caller-provided paths
/// (such as an Android app's sandbox `filesDir` when `/data/local/tmp` is inaccessible).
pub fn probe_storage_with_extra_paths(extra_paths: &[&str]) -> Vec<StorageTarget> {
    let mut targets = Vec::new();
    let mut candidate_paths: Vec<String> = Vec::new();

    for extra in extra_paths {
        let trimmed = extra.trim();
        if !trimmed.is_empty()
            && Path::new(trimmed).exists()
            && !candidate_paths.iter().any(|p| p == trimmed)
        {
            candidate_paths.push(trimmed.to_string());
        }
    }

    if cfg!(target_os = "android") {
        for p in ["/data/local/tmp", "/storage/emulated/0", "/data"] {
            if Path::new(p).exists() && !candidate_paths.iter().any(|c| c == p) {
                candidate_paths.push(p.to_string());
            }
        }
    } else if cfg!(windows) {
        if let Ok(sys_drive) = std::env::var("SystemDrive") {
            let root = format!("{sys_drive}\\");
            if Path::new(&root).exists() && !candidate_paths.iter().any(|c| c == &root) {
                candidate_paths.push(root);
            }
        } else if !candidate_paths.iter().any(|c| c == "C:\\") {
            candidate_paths.push("C:\\".to_string());
        }
        for drive in enumerate_windows_drives() {
            if !candidate_paths.iter().any(|c| c == &drive) {
                candidate_paths.push(drive);
            }
        }
    } else if cfg!(unix) {
        candidate_paths.push("/".to_string());
    }

    let mounts = fs::read_to_string("/proc/mounts").unwrap_or_default();
    for mount in parse_external_mounts(&mounts) {
        if !candidate_paths.contains(&mount) {
            candidate_paths.push(mount);
        }
    }

    let mut seen_mounts: Vec<String> = Vec::new();
    for path in candidate_paths {
        if let Some(target) = probe_statfs_path(&path, &mounts) {
            if !seen_mounts.contains(&target.mount_point) {
                seen_mounts.push(target.mount_point.clone());
                targets.push(target);
            }
        }
    }
    targets
}

#[cfg(windows)]
fn enumerate_windows_drives() -> Vec<String> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalDrives() -> u32;
    }
    let mask = unsafe { GetLogicalDrives() };
    let mut out = Vec::new();
    for i in 0..26u8 {
        if (mask & (1u32 << i)) != 0 {
            let letter = (b'A' + i) as char;
            out.push(format!("{letter}:\\"));
        }
    }
    out
}

#[cfg(not(windows))]
fn enumerate_windows_drives() -> Vec<String> {
    Vec::new()
}

#[cfg(unix)]
fn probe_statfs_path(path: &str, mounts_text: &str) -> Option<StorageTarget> {
    use std::ffi::CString;
    use std::mem::MaybeUninit;

    let c_path = CString::new(path).ok()?;
    let mut stat: libc::statfs = unsafe { MaybeUninit::zeroed().assume_init() };
    let rc = unsafe { libc::statfs(c_path.as_ptr(), &mut stat) };
    if rc != 0 {
        return None;
    }

    #[allow(clippy::unnecessary_cast)]
    let (block_size, blocks_u64, avail_u64) = (
        (stat.f_bsize as u64).max(1),
        stat.f_blocks as u64,
        stat.f_bavail as u64,
    );
    let total_kib = blocks_u64.saturating_mul(block_size) / 1024;
    let available_kib = avail_u64.saturating_mul(block_size) / 1024;

    let (mount_point, filesystem) = resolve_mount_info(path, mounts_text)
        .unwrap_or_else(|| (path.to_string(), "unknown".to_string()));
    let is_removable_hint = is_removable_mount(&mount_point) || is_removable_mount(path);

    Some(StorageTarget {
        path: path.to_string(),
        filesystem,
        total_kib,
        available_kib,
        mount_point,
        is_removable_hint,
    })
}

#[cfg(windows)]
fn probe_statfs_path(path: &str, _mounts_text: &str) -> Option<StorageTarget> {
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(
            lp_directory_name: *const u16,
            lp_free_bytes_available_to_caller: *mut u64,
            lp_total_number_of_bytes: *mut u64,
            lp_total_number_of_free_bytes: *mut u64,
        ) -> i32;
        fn GetDriveTypeW(lp_root_path_name: *const u16) -> u32;
    }
    const DRIVE_REMOVABLE: u32 = 2;
    const DRIVE_REMOTE: u32 = 4;
    const DRIVE_CDROM: u32 = 5;

    let normalized = if path.len() >= 2 && path.as_bytes()[1] == b':' {
        format!("{}:\\", path.chars().next().unwrap())
    } else {
        path.to_string()
    };
    let wide: Vec<u16> = std::ffi::OsStr::new(&normalized)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut avail_bytes = 0u64;
    let mut total_bytes = 0u64;
    let mut free_bytes = 0u64;
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut avail_bytes,
            &mut total_bytes,
            &mut free_bytes,
        )
    } != 0;
    if !ok || total_bytes == 0 {
        return None;
    }
    let dtype = unsafe { GetDriveTypeW(wide.as_ptr()) };
    let (fs_label, removable) = match dtype {
        DRIVE_REMOVABLE => ("removable", true),
        DRIVE_REMOTE => ("smb/network", true),
        DRIVE_CDROM => ("optical", true),
        _ => ("ntfs/fixed", false),
    };
    Some(StorageTarget {
        path: path.to_string(),
        filesystem: fs_label.to_string(),
        total_kib: total_bytes / 1024,
        available_kib: avail_bytes / 1024,
        mount_point: normalized,
        is_removable_hint: removable,
    })
}

#[cfg(not(any(unix, windows)))]
fn probe_statfs_path(_path: &str, _mounts_text: &str) -> Option<StorageTarget> {
    None
}

#[cfg_attr(not(any(unix, test)), allow(dead_code))]
fn is_removable_mount(mount: &str) -> bool {
    mount.starts_with("/mnt/media_rw")
        || mount.starts_with("/mnt/usb")
        || mount.starts_with("/media/")
        || (mount.starts_with("/storage/") && !mount.contains("emulated"))
}

/// Match a queried filesystem path to its deepest mount point and source device in `/proc/mounts`.
pub fn resolve_mount_info(query_path: &str, mounts_text: &str) -> Option<(String, String)> {
    let mut best: Option<(&str, &str)> = None;
    for line in mounts_text.lines() {
        let mut cols = line.split_whitespace();
        let Some(device) = cols.next() else { continue };
        let Some(mount_point) = cols.next() else {
            continue;
        };
        let Some(fs_type) = cols.next() else { continue };

        let matches = query_path == mount_point
            || mount_point == "/"
            || query_path
                .strip_prefix(mount_point)
                .is_some_and(|rest| rest.starts_with('/'));
        if !matches {
            continue;
        }
        let replace = match best {
            None => true,
            Some((prev_mp, _)) => mount_point.len() >= prev_mp.len(),
        };
        if replace {
            let label = if device == "/dev/fuse" || device.starts_with('/') {
                device
            } else {
                fs_type
            };
            best = Some((mount_point, label));
        }
    }
    best.map(|(mp, fs)| (mp.to_string(), fs.to_string()))
}

/// Identify likely external SD or USB OTG mount points from `/proc/mounts`.
pub fn parse_external_mounts(mounts_text: &str) -> Vec<String> {
    let mut found = Vec::new();
    for line in mounts_text.lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 3 {
            continue;
        }
        let mount_point = cols[1];
        let fs_type = cols[2];
        let looks_external = mount_point.starts_with("/mnt/media_rw/")
            || mount_point.starts_with("/media/")
            || mount_point.starts_with("/mnt/usb");
        let removable_fs = matches!(fs_type, "vfat" | "exfat" | "fuseblk" | "ntfs");
        if looks_external || (removable_fs && mount_point.starts_with("/storage/")) {
            found.push(mount_point.to_string());
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_deepest_mount_and_external_otg_paths() {
        let mounts = "\
/dev/block/dm-0 / ext4 ro 0 0
/dev/block/dm-5 /data f2fs rw 0 0
/dev/fuse /storage/emulated fuse rw 0 0
/dev/block/sda1 /mnt/media_rw/1234-5678 exfat rw 0 0
";
        let (mp, fs) = resolve_mount_info("/data/local/tmp", mounts).unwrap();
        assert_eq!(mp, "/data");
        assert_eq!(fs, "/dev/block/dm-5");

        let external = parse_external_mounts(mounts);
        assert_eq!(external, vec!["/mnt/media_rw/1234-5678"]);
        assert!(is_removable_mount(&external[0]));
    }
}
