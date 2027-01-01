//! Phase 3 Memory & Storage Engine: zero-copy `mmap(2)` GGUF loader, fixed `TensorArena`,
//! OOM-safe budget gating, sequential `madvise`, and `mincore(2)`/`smaps_rollup` residency checks.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
#[cfg(any(unix, not(any(unix, windows))))]
use std::io::{self, BufReader, Seek, SeekFrom, Write};
#[cfg(windows)]
use std::io::{self, BufReader, Write};
use std::path::{Path, PathBuf};

use pocketnpu_hw::memory::MemoryProfile;
use serde::Serialize;

use crate::gguf::{
    build_synthetic_gguf, parse_gguf_reader, validate_tensor_bounds, GgufError, GgufModelMeta,
    GgufTensorDesc,
};
use crate::quant::QuantType;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryGatePolicy {
    /// Enforce both `safe_model_budget_kib` (LMKD reserve) and 90% of `available_kib`.
    Safe,
    /// Skip budget gate (for explicit unit tests or offline metadata inspection only).
    Unchecked,
}

#[derive(Debug)]
pub enum LoaderError {
    Io(io::Error),
    Gguf(GgufError),
    EmptyFile,
    MmapFailed(io::Error),
    ExceedsMemoryBudget {
        requested_kib: u64,
        safe_budget_kib: u64,
        available_cap_90pct_kib: u64,
    },
    TensorNotFound(String),
    TensorGeometryUnknown(String),
    ArenaOutOfSpace {
        requested_bytes: usize,
        remaining_bytes: usize,
    },
    AlignmentOverflow,
}

impl From<io::Error> for LoaderError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<GgufError> for LoaderError {
    fn from(e: GgufError) -> Self {
        Self::Gguf(e)
    }
}

impl fmt::Display for LoaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "loader I/O error: {e}"),
            Self::Gguf(e) => write!(f, "GGUF error: {e}"),
            Self::EmptyFile => write!(f, "cannot map empty GGUF file"),
            Self::MmapFailed(e) => write!(f, "mmap(2) failed: {e}"),
            Self::ExceedsMemoryBudget {
                requested_kib,
                safe_budget_kib,
                available_cap_90pct_kib,
            } => write!(
                f,
                "refused load: requested {requested_kib} KiB exceeds limits (safe_budget={safe_budget_kib} KiB, 90%_avail={available_cap_90pct_kib} KiB)"
            ),
            Self::TensorNotFound(name) => write!(f, "tensor '{name}' not found in GGUF"),
            Self::TensorGeometryUnknown(name) => {
                write!(f, "tensor '{name}' uses unrecognized quant geometry")
            }
            Self::ArenaOutOfSpace {
                requested_bytes,
                remaining_bytes,
            } => write!(
                f,
                "TensorArena exhausted: needed {requested_bytes} B with {remaining_bytes} B left"
            ),
            Self::AlignmentOverflow => write!(f, "TensorArena alignment overflow"),
        }
    }
}

/// Zero-copy read-only byte view over one tensor inside `MappedGgufFile`.
#[derive(Debug, Clone, Copy)]
pub struct WeightView<'a> {
    pub bytes: &'a [u8],
    pub numel: u64,
    pub quant_type: QuantType,
}

impl<'a> WeightView<'a> {
    /// Deterministic FNV-1a 64-bit checksum over the mapped tensor payload.
    pub fn fnv1a_64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in self.bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }
}

/// Demand-paging residency and process memory snapshot via `mincore(2)` and procfs.
#[derive(Debug, Clone, Serialize)]
pub struct ResidencySnapshot {
    pub backing_kind: &'static str,
    pub mapped_bytes: usize,
    pub page_size: usize,
    pub total_pages: usize,
    pub mincore_supported: bool,
    pub resident_pages: usize,
    pub residency_ratio: f64,
    pub proc_rss_kib: Option<u64>,
    pub proc_vm_size_kib: Option<u64>,
    pub smaps_rss_kib: Option<u64>,
}

pub(crate) enum MappingBacking {
    #[cfg(unix)]
    Mmap { ptr: *mut libc::c_void, len: usize },
    #[cfg(windows)]
    WinMmap(WinMmapBacking),
    #[cfg(not(any(unix, windows)))]
    Owned(Vec<u8>),
}

// SAFETY: `Mmap` holds a read-only (`PROT_READ`) shared/private mapping valid until `munmap` in Drop.
unsafe impl Send for MappingBacking {}
unsafe impl Sync for MappingBacking {}

impl Drop for MappingBacking {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            let Self::Mmap { ptr, len } = *self;
            if !ptr.is_null() && len > 0 {
                unsafe {
                    libc::munmap(ptr, len);
                }
            }
        }
    }
}

impl MappingBacking {
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            #[cfg(unix)]
            Self::Mmap { ptr, len } => unsafe {
                std::slice::from_raw_parts((*ptr).cast::<u8>(), *len)
            },
            #[cfg(windows)]
            Self::WinMmap(m) => m.as_slice(),
            #[cfg(not(any(unix, windows)))]
            Self::Owned(v) => v.as_slice(),
        }
    }

    pub(crate) fn kind_label(&self) -> &'static str {
        match self {
            #[cfg(unix)]
            Self::Mmap { .. } => "mmap(PROT_READ|MAP_PRIVATE)",
            #[cfg(windows)]
            Self::WinMmap(_) => "MapViewOfFile(FILE_MAP_READ)",
            #[cfg(not(any(unix, windows)))]
            Self::Owned(_) => "host_owned_fallback",
        }
    }

    pub(crate) fn advise_sequential(&self) -> bool {
        #[cfg(unix)]
        {
            let Self::Mmap { ptr, len } = *self;
            unsafe { libc::madvise(ptr, len, libc::MADV_SEQUENTIAL) == 0 }
        }
        #[cfg(not(unix))]
        false
    }

    pub(crate) fn advise_hugepage(&self) -> bool {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            let Self::Mmap { ptr, len } = *self;
            if len >= 2 * 1024 * 1024 {
                return unsafe { libc::madvise(ptr, len, libc::MADV_HUGEPAGE) == 0 };
            }
        }
        false
    }

    #[cfg(unix)]
    pub(crate) fn advise_willneed_all(&self) {
        let Self::Mmap { ptr, len } = *self;
        if len > 0 {
            unsafe {
                libc::madvise(ptr, len, libc::MADV_WILLNEED);
            }
        }
    }

    pub(crate) fn evict_range(&self, start: usize, len: usize) -> bool {
        let total = self.as_slice().len();
        if len == 0 || start >= total {
            return false;
        }
        let ps = page_size_bytes();
        // Align inward so boundary pages shared with adjacent tensors stay resident.
        let page_start = start.div_ceil(ps).saturating_mul(ps);
        let page_end = (start.saturating_add(len).min(total) / ps).saturating_mul(ps);
        if page_end <= page_start {
            return false;
        }
        let page_len = page_end - page_start;
        #[cfg(unix)]
        {
            let Self::Mmap { ptr, .. } = *self;
            let target = unsafe { ptr.cast::<u8>().add(page_start).cast::<libc::c_void>() };
            unsafe { libc::madvise(target, page_len, libc::MADV_DONTNEED) == 0 }
        }
        #[cfg(windows)]
        {
            let Self::WinMmap(ref w) = *self;
            let target = unsafe { w.ptr.add(page_start).cast::<core::ffi::c_void>() };
            // Microsoft documents that VirtualUnlock on unlocked pages removes them
            // from the current process working set (returning 0 with ERROR_NOT_LOCKED=158).
            let rc = unsafe { win_mem::VirtualUnlock(target, page_len) };
            rc != 0 || unsafe { win_mem::GetLastError() } == win_mem::ERROR_NOT_LOCKED
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = page_len;
            false
        }
    }
}

/// Identifies a live mapping without scanning its weights. The token survives
/// the mapping if a caller keeps a session, so its address cannot be recycled.
#[derive(Clone)]
pub(crate) struct MappingKey(std::sync::Arc<()>);

impl PartialEq for MappingKey {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
}

/// OOM-gated, zero-copy memory-mapped GGUF model file.
pub struct MappedGgufFile {
    pub(crate) session_key: MappingKey,
    fingerprint: std::sync::OnceLock<u64>,
    model_sha256: std::sync::OnceLock<[u8; 32]>,
    fast_guard_sha256: std::sync::OnceLock<[u8; 32]>,
    meta: GgufModelMeta,
    tensor_index: BTreeMap<String, usize>,
    backing: MappingBacking,
    #[cfg(any(target_os = "linux", target_os = "android"))]
    advise_file: Option<File>,
    evict_pages: bool,
}

impl MappedGgufFile {
    /// Enforce budget policy before creating VMAs or arenas.
    pub fn check_budget(
        requested_bytes: u64,
        mem: &MemoryProfile,
        policy: MemoryGatePolicy,
    ) -> Result<(), LoaderError> {
        if policy == MemoryGatePolicy::Unchecked {
            return Ok(());
        }
        let requested_kib = requested_bytes.div_ceil(1024);
        let available_cap_90pct_kib = (mem.available_kib.saturating_mul(90)) / 100;
        let exceeds_safe = requested_kib > mem.safe_model_budget_kib;
        let exceeds_90 = requested_kib > available_cap_90pct_kib;
        if exceeds_safe || exceeds_90 {
            return Err(LoaderError::ExceedsMemoryBudget {
                requested_kib,
                safe_budget_kib: mem.safe_model_budget_kib,
                available_cap_90pct_kib,
            });
        }
        Ok(())
    }

    /// Open a GGUF file on disk, verify OOM gates and tensor bounds, and `mmap` read-only.
    pub fn open(
        path: &str,
        mem: &MemoryProfile,
        policy: MemoryGatePolicy,
    ) -> Result<Self, LoaderError> {
        Self::open_selected(path, mem, policy, false, false)
            .map(|m| m.expect("all architectures allowed"))
    }

    /// Open a GGUF file on disk with optional streaming eviction (skips eager pre-faulting and
    /// enables per-layer `MADV_DONTNEED` / `POSIX_FADV_DONTNEED` / `VirtualUnlock` release).
    pub fn open_streaming(
        path: &str,
        mem: &MemoryProfile,
        policy: MemoryGatePolicy,
        evict_pages: bool,
    ) -> Result<Self, LoaderError> {
        Self::open_selected(path, mem, policy, false, evict_pages)
            .map(|m| m.expect("all architectures allowed"))
    }

    /// Inspect and open a single dense file in one pass. Hybrid models
    /// return None before the memory gate so bundle streaming can handle them.
    pub fn open_dense(
        path: &str,
        mem: &MemoryProfile,
        policy: MemoryGatePolicy,
    ) -> Result<Option<Self>, LoaderError> {
        Self::open_selected(path, mem, policy, true, false)
    }

    fn open_selected(
        path: &str,
        mem: &MemoryProfile,
        policy: MemoryGatePolicy,
        dense: bool,
        evict_pages: bool,
    ) -> Result<Option<Self>, LoaderError> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len == 0 {
            return Err(LoaderError::EmptyFile);
        }

        let meta = {
            let mut reader = BufReader::new(&file);
            parse_gguf_reader(&mut reader)?
        };
        if dense {
            if meta.is_hybrid_moe_arch() {
                return Ok(None);
            }
            meta.validate_llm_support()?;
        }
        validate_tensor_bounds(&meta, file_len)?;

        let gated_bytes = meta.exact_weights_bytes.unwrap_or(file_len);
        Self::check_budget(gated_bytes, mem, policy)?;

        let backing = map_file_backing(&mut file, file_len as usize)?;
        if evict_pages {
            let _ = backing.advise_sequential();
        } else {
            let _ = backing.advise_hugepage();
            // Dense inference reads all the projection weights. Fault pages in
            // sequentially during load rather than blocking all GEMM workers on
            // scattered first touches. Keep metadata probes and large models lazy.
            #[cfg(windows)]
            if dense && file_len.div_ceil(1024) <= mem.safe_model_budget_kib / 2 {
                for page in backing.as_slice().chunks(4096) {
                    std::hint::black_box(page[0]);
                }
            }
            #[cfg(unix)]
            if (file_len / 1024) <= (mem.safe_model_budget_kib / 4).max(1) {
                backing.advise_willneed_all();
            }
        }
        let mut mapped = Self::from_parts(meta, backing);
        mapped.evict_pages = evict_pages;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        if evict_pages {
            mapped.advise_file = Some(file);
        }
        Ok(Some(mapped))
    }

    /// Memory-map an already-open Unix/Android file descriptor without closing `raw_fd`.
    #[cfg(unix)]
    pub fn from_fd(
        raw_fd: std::os::unix::io::RawFd,
        mem: &MemoryProfile,
        policy: MemoryGatePolicy,
    ) -> Result<Self, LoaderError> {
        use std::mem::ManuallyDrop;
        use std::os::unix::io::FromRawFd;

        let mut borrowed = ManuallyDrop::new(unsafe { File::from_raw_fd(raw_fd) });
        let file_len = borrowed.metadata()?.len();
        if file_len == 0 {
            return Err(LoaderError::EmptyFile);
        }
        borrowed.seek(SeekFrom::Start(0))?;
        let meta = {
            let mut reader = BufReader::new(&*borrowed);
            parse_gguf_reader(&mut reader)?
        };
        validate_tensor_bounds(&meta, file_len)?;

        let gated_bytes = meta.exact_weights_bytes.unwrap_or(file_len);
        Self::check_budget(gated_bytes, mem, policy)?;

        let backing = map_fd_unix(raw_fd, file_len as usize)?;
        let _ = backing.advise_hugepage();
        Ok(Self::from_parts(meta, backing))
    }

    fn from_parts(meta: GgufModelMeta, backing: MappingBacking) -> Self {
        let mut tensor_index = BTreeMap::new();
        for (idx, t) in meta.tensors.iter().enumerate() {
            tensor_index.insert(t.name.clone(), idx);
        }
        Self {
            meta,
            tensor_index,
            session_key: MappingKey(std::sync::Arc::new(())),
            fingerprint: Default::default(),
            model_sha256: Default::default(),
            fast_guard_sha256: Default::default(),
            backing,
            #[cfg(any(target_os = "linux", target_os = "android"))]
            advise_file: None,
            evict_pages: false,
        }
    }

    pub fn evict_pages_enabled(&self) -> bool {
        self.evict_pages
    }

    pub fn set_evict_pages(&mut self, evict: bool) {
        self.evict_pages = evict;
        if evict {
            let _ = self.backing.advise_sequential();
        }
    }

    /// Release resident OS pages strictly inside `slice` when `slice` belongs to this mapping.
    /// Aligns inward to page boundaries so neighboring tensors sharing a page are undisturbed.
    pub fn evict_slice(&self, slice: &[u8]) -> bool {
        if slice.is_empty() {
            return false;
        }
        let all = self.backing.as_slice();
        let base = all.as_ptr() as usize;
        let ptr = slice.as_ptr() as usize;
        let Some(rel_start) = ptr.checked_sub(base) else {
            return false;
        };
        if rel_start
            .checked_add(slice.len())
            .is_none_or(|e| e > all.len())
        {
            return false;
        }
        let evicted = self.backing.evict_range(rel_start, slice.len());
        #[cfg(any(target_os = "linux", target_os = "android"))]
        if let Some(ref f) = self.advise_file {
            use std::os::unix::io::AsRawFd;
            let ps = page_size_bytes();
            let page_start = rel_start.div_ceil(ps).saturating_mul(ps);
            let page_end =
                (rel_start.saturating_add(slice.len()).min(all.len()) / ps).saturating_mul(ps);
            if page_end > page_start {
                unsafe {
                    libc::posix_fadvise(
                        f.as_raw_fd(),
                        page_start as libc::off_t,
                        (page_end - page_start) as libc::off_t,
                        libc::POSIX_FADV_DONTNEED,
                    );
                }
            }
        }
        evicted
    }

    /// Release all clean mapped pages of this GGUF file from the process working set / RSS.
    pub fn evict_all_pages(&self) -> bool {
        let all = self.backing.as_slice();
        self.evict_slice(all)
    }

    /// Hash the complete immutable GGUF once when a sidecar needs it.
    pub fn content_fingerprint(&self) -> u64 {
        *self
            .fingerprint
            .get_or_init(|| crate::pack::fnv1a_64(self.backing.as_slice()))
    }

    /// Fast (< 2 ms) cryptographic digest covering file length, GGUF metadata header,
    /// full tensor index descriptors, and distributed 64-byte payload samples.
    pub fn fast_guard_sha256(&self) -> [u8; 32] {
        *self.fast_guard_sha256.get_or_init(|| {
            let bytes = self.backing.as_slice();
            let mut h = Sha256::new();
            h.update(b"PNPUFASTV3");
            h.update(&(bytes.len() as u64).to_le_bytes());
            let hdr_end = (self.meta.data_offset as usize)
                .min(bytes.len())
                .min(128 * 1024);
            h.update(&bytes[..hdr_end]);
            h.update(&(self.meta.tensors.len() as u64).to_le_bytes());
            for t in &self.meta.tensors {
                h.update(&(t.name.len() as u32).to_le_bytes());
                h.update(t.name.as_bytes());
                h.update(t.quant_type.as_str().as_bytes());
                h.update(&(t.dims.len() as u32).to_le_bytes());
                for &d in &t.dims {
                    h.update(&d.to_le_bytes());
                }
                h.update(&t.relative_offset.to_le_bytes());
                h.update(&t.byte_size.unwrap_or(0).to_le_bytes());
            }
            let data_start = (self.meta.data_offset as usize).min(bytes.len());
            let data_len = bytes.len().saturating_sub(data_start);
            if data_len > 0 {
                let sample_count = 24usize;
                for i in 0..sample_count {
                    let rel = if i + 1 == sample_count {
                        data_len.saturating_sub(64)
                    } else {
                        (data_len.saturating_mul(i)) / sample_count
                    };
                    let start = data_start + rel;
                    let end = (start + 64).min(bytes.len());
                    h.update(&(start as u64).to_le_bytes());
                    h.update(&bytes[start..end]);
                }
            }
            h.finalize()
        })
    }

    /// Full FIPS 180-4 SHA-256 digest of the entire GGUF payload.
    pub fn sha256(&self) -> [u8; 32] {
        *self
            .model_sha256
            .get_or_init(|| Sha256::digest(self.backing.as_slice()))
    }

    /// Read the tokenizer from the same mapping as the transformer weights.
    pub fn tokenizer_data(&self) -> Result<crate::gguf::GgufTokenizerData, LoaderError> {
        Ok(crate::gguf::parse_gguf_tokenizer_reader(
            &mut self.backing.as_slice(),
        )?)
    }

    pub fn meta(&self) -> &GgufModelMeta {
        &self.meta
    }

    pub fn file_len(&self) -> usize {
        self.backing.as_slice().len()
    }

    pub fn backing_kind(&self) -> &'static str {
        self.backing.kind_label()
    }

    /// Return zero-copy slice over a named GGUF tensor.
    pub fn weight_view(&self, name: &str) -> Result<WeightView<'_>, LoaderError> {
        let &idx = self
            .tensor_index
            .get(name)
            .ok_or_else(|| LoaderError::TensorNotFound(name.to_string()))?;
        self.view_by_desc(&self.meta.tensors[idx])
    }

    /// Return the first tensor descriptor and its zero-copy `WeightView`, if any exist.
    pub fn first_tensor_view(&self) -> Option<(&GgufTensorDesc, WeightView<'_>)> {
        let desc = self.meta.tensors.first()?;
        let view = self.view_by_desc(desc).ok()?;
        Some((desc, view))
    }

    fn view_by_desc(&self, desc: &GgufTensorDesc) -> Result<WeightView<'_>, LoaderError> {
        let size = desc
            .byte_size
            .ok_or_else(|| LoaderError::TensorGeometryUnknown(desc.name.clone()))?
            as usize;
        let start = (self.meta.data_offset + desc.relative_offset) as usize;
        let end = start + size;
        let all = self.backing.as_slice();
        Ok(WeightView {
            bytes: &all[start..end],
            numel: desc.numel,
            quant_type: desc.quant_type,
        })
    }

    /// Hint the kernel to stream the mapped weights sequentially (`MADV_SEQUENTIAL`).
    pub fn advise_sequential(&self) -> bool {
        self.backing.advise_sequential()
    }

    /// Prefetch page range backing a named tensor via `MADV_WILLNEED`.
    pub fn prefetch_tensor(&self, name: &str) -> bool {
        let Some(&idx) = self.tensor_index.get(name) else {
            return false;
        };
        let desc = &self.meta.tensors[idx];
        let Some(size) = desc.byte_size else {
            return false;
        };
        #[cfg(unix)]
        {
            let MappingBacking::Mmap { ptr, len } = self.backing;
            let ps = page_size_bytes();
            let raw_start = (self.meta.data_offset + desc.relative_offset) as usize;
            let page_start = (raw_start / ps) * ps;
            let raw_end = raw_start.saturating_add(size as usize).min(len);
            if raw_end > page_start {
                let target_ptr =
                    unsafe { (ptr.cast::<u8>()).add(page_start).cast::<libc::c_void>() };
                return unsafe {
                    libc::madvise(target_ptr, raw_end - page_start, libc::MADV_WILLNEED) == 0
                };
            }
            false
        }
        #[cfg(not(unix))]
        {
            let _ = size;
            false
        }
    }

    /// Probe actual OS page residency via `mincore(2)` and procfs RSS counters.
    pub fn residency_snapshot(&self) -> ResidencySnapshot {
        let mapped_bytes = self.file_len();
        let page_size = page_size_bytes();
        let total_pages = if mapped_bytes == 0 {
            0
        } else {
            mapped_bytes.div_ceil(page_size)
        };

        let (mincore_supported, resident_pages) = match &self.backing {
            #[cfg(unix)]
            MappingBacking::Mmap { ptr, len } => probe_mincore_pages(*ptr, *len, page_size),
            #[cfg(windows)]
            MappingBacking::WinMmap(_) => (false, total_pages),
            #[cfg(not(any(unix, windows)))]
            MappingBacking::Owned(_) => (false, total_pages),
        };

        let residency_ratio = if total_pages == 0 {
            0.0
        } else {
            resident_pages as f64 / total_pages as f64
        };

        let (proc_rss_kib, proc_vm_size_kib) = read_proc_self_status_kib();
        let smaps_rss_kib = read_proc_self_smaps_rollup_rss_kib();

        ResidencySnapshot {
            backing_kind: self.backing.kind_label(),
            mapped_bytes,
            page_size,
            total_pages,
            mincore_supported,
            resident_pages,
            residency_ratio,
            proc_rss_kib,
            proc_vm_size_kib,
            smaps_rss_kib,
        }
    }
}

/// Fixed-capacity, 64-byte cache-line-aligned runtime buffer that never reallocates mid-inference.
pub struct TensorArena {
    storage: Vec<u8>,
    base_offset: usize,
    capacity: usize,
    cursor: usize,
    peak: usize,
}

impl TensorArena {
    /// Allocate a fixed buffer gated by `MemoryProfile` safe headroom rules.
    pub fn new(
        capacity_bytes: usize,
        mem: &MemoryProfile,
        policy: MemoryGatePolicy,
    ) -> Result<Self, LoaderError> {
        MappedGgufFile::check_budget(capacity_bytes as u64, mem, policy)?;
        let cap = capacity_bytes.max(64);
        let storage = vec![0u8; cap + 64];
        let raw_addr = storage.as_ptr() as usize;
        let rem = raw_addr % 64;
        let base_offset = if rem == 0 { 0 } else { 64 - rem };
        Ok(Self {
            storage,
            base_offset,
            capacity: cap,
            cursor: 0,
            peak: 0,
        })
    }

    pub fn capacity_bytes(&self) -> usize {
        self.capacity
    }

    pub fn used_bytes(&self) -> usize {
        self.cursor
    }

    pub fn peak_bytes(&self) -> usize {
        self.peak
    }

    pub fn base_ptr_aligned(&self) -> bool {
        (unsafe { self.storage.as_ptr().add(self.base_offset) } as usize).is_multiple_of(64)
    }

    pub fn checkpoint(&self) -> usize {
        self.cursor
    }

    pub fn restore(&mut self, mark: usize) {
        self.cursor = mark.min(self.capacity);
    }

    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    /// Sub-allocate an `align`-aligned byte slice without ever reallocating the backing buffer.
    pub fn alloc_bytes(&mut self, len: usize, align: usize) -> Result<&mut [u8], LoaderError> {
        let a = align.max(1);
        let rem = self.cursor % a;
        let start = if rem == 0 {
            self.cursor
        } else {
            self.cursor
                .checked_add(a - rem)
                .ok_or(LoaderError::AlignmentOverflow)?
        };
        let end = start
            .checked_add(len)
            .ok_or(LoaderError::AlignmentOverflow)?;
        if end > self.capacity {
            return Err(LoaderError::ArenaOutOfSpace {
                requested_bytes: len,
                remaining_bytes: self.capacity.saturating_sub(self.cursor),
            });
        }
        self.cursor = end;
        self.peak = self.peak.max(end);
        let slice = &mut self.storage[self.base_offset + start..self.base_offset + end];
        slice.fill(0);
        Ok(slice)
    }

    /// Sub-allocate a 16-byte-aligned `f32` tensor buffer for NEON operations.
    pub fn alloc_f32(&mut self, count: usize) -> Result<&mut [f32], LoaderError> {
        let bytes = count.checked_mul(4).ok_or(LoaderError::AlignmentOverflow)?;
        let slice = self.alloc_bytes(bytes, 16)?;
        Ok(unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<f32>(), count) })
    }

    /// Sub-allocate a 16-byte-aligned `i8` buffer for Int8 DotProd activations.
    pub fn alloc_i8(&mut self, count: usize) -> Result<&mut [i8], LoaderError> {
        let slice = self.alloc_bytes(count, 16)?;
        Ok(unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<i8>(), count) })
    }
}

/// Phase 3 loader stability report (checksum parity + residency + 5 sequential load cycles).
#[derive(Debug, Clone, Serialize)]
pub struct LoaderVerificationReport {
    pub file_len: usize,
    pub tensor_count: usize,
    pub first_tensor_name: String,
    pub first_tensor_bytes: usize,
    pub first_tensor_fnv1a_64: u64,
    pub checksums_match_across_5_loads: bool,
    pub advise_sequential_ok: bool,
    pub prefetch_first_ok: bool,
    pub initial_residency: ResidencySnapshot,
    pub after_touch_residency: ResidencySnapshot,
    pub rss_before_5_loads_kib: Option<u64>,
    pub rss_after_5_loads_kib: Option<u64>,
    pub arena_capacity_bytes: usize,
    pub arena_aligned_64: bool,
    pub arena_peak_bytes: usize,
}

fn opt_kib(v: Option<u64>) -> String {
    v.map(|k| format!("{k} KiB"))
        .unwrap_or_else(|| "unavailable".to_string())
}

/// Format a human-readable Phase 3 loader & residency verification report.
pub fn format_loader_text(source: &str, r: &LoaderVerificationReport) -> String {
    let mut out = String::new();
    out.push_str("=== PocketNPU Phase 3 Loader & Residency Report ===\n");
    out.push_str(&format!("Source         : {source}\n"));
    out.push_str(&format!(
        "Backing        : {}\n",
        r.after_touch_residency.backing_kind
    ));
    out.push_str(&format!(
        "File / Tensors : {:.2} MiB ({} bytes), {} tensor(s)\n",
        r.file_len as f64 / (1024.0 * 1024.0),
        r.file_len,
        r.tensor_count
    ));
    out.push_str(&format!(
        "First Tensor   : {} ({} bytes), FNV1a-64 = {:#018x}\n",
        r.first_tensor_name, r.first_tensor_bytes, r.first_tensor_fnv1a_64
    ));
    out.push_str(&format!(
        "5-Load Parity  : {}\n",
        if r.checksums_match_across_5_loads {
            "PASS (identical checksums)"
        } else {
            "FAIL (checksum mismatch)"
        }
    ));
    out.push_str(&format!(
        "madvise Hints  : sequential={}, prefetch_first={}\n",
        r.advise_sequential_ok, r.prefetch_first_ok
    ));
    out.push_str(&format!(
        "Residency Init : {}/{} pages ({:.1}%, mincore={}), RSS={}, smaps={}\n",
        r.initial_residency.resident_pages,
        r.initial_residency.total_pages,
        r.initial_residency.residency_ratio * 100.0,
        r.initial_residency.mincore_supported,
        opt_kib(r.initial_residency.proc_rss_kib),
        opt_kib(r.initial_residency.smaps_rss_kib)
    ));
    out.push_str(&format!(
        "Residency Post : {}/{} pages ({:.1}%, mincore={}), RSS={}, smaps={}\n",
        r.after_touch_residency.resident_pages,
        r.after_touch_residency.total_pages,
        r.after_touch_residency.residency_ratio * 100.0,
        r.after_touch_residency.mincore_supported,
        opt_kib(r.after_touch_residency.proc_rss_kib),
        opt_kib(r.after_touch_residency.smaps_rss_kib)
    ));
    out.push_str(&format!(
        "Process RSS 5x : {} -> {}\n",
        opt_kib(r.rss_before_5_loads_kib),
        opt_kib(r.rss_after_5_loads_kib)
    ));
    out.push_str(&format!(
        "TensorArena    : {} KiB fixed, 64B+16B aligned={}, peak={} bytes\n",
        r.arena_capacity_bytes / 1024,
        r.arena_aligned_64,
        r.arena_peak_bytes
    ));
    out
}

/// Run the Phase 3 acceptance checks against a GGUF path:
/// 1) 5 sequential zero-copy loads confirming identical tensor checksums and bounded RSS,
/// 2) `madvise` sequential/willneed + `mincore(2)`/`smaps_rollup` residency comparison,
/// 3) fixed `TensorArena` alignment + checkpoint/reset allocation test.
pub fn verify_loader_on_path(
    path: &str,
    mem: &MemoryProfile,
    expected_checksum: Option<u64>,
) -> Result<LoaderVerificationReport, LoaderError> {
    verify_loader_with(expected_checksum, mem, || {
        MappedGgufFile::open(path, mem, MemoryGatePolicy::Safe)
    })
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn default_writable_temp_dir() -> PathBuf {
    #[cfg(target_os = "android")]
    if std::env::var_os("TMPDIR").is_none() {
        let local_tmp = PathBuf::from("/data/local/tmp");
        if local_tmp.is_dir() {
            return local_tmp;
        }
    }
    std::env::temp_dir()
}

/// Clean-room FIPS 180-4 SHA-256 hasher (zero external crate dependencies).
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const H0: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    pub fn new() -> Self {
        Self {
            state: Self::H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    pub fn digest(data: &[u8]) -> [u8; 32] {
        let mut h = Self::new();
        h.update(data);
        h.finalize()
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) << 3);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            self.compress(block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);
        let mut out = [0u8; 32];
        for (i, w) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..(i + 1) * 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for (&constant, &word) in Self::K.iter().zip(&w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(constant)
                .wrapping_add(word);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(windows)]
mod win_mem {
    use core::ffi::c_void;

    pub(super) const PAGE_READONLY: u32 = 0x02;
    pub(super) const PAGE_READWRITE: u32 = 0x04;
    pub(super) const FILE_MAP_READ: u32 = 0x0004;
    pub(super) const MEM_COMMIT: u32 = 0x1000;
    pub(super) const MEM_RESERVE: u32 = 0x2000;
    pub(super) const MEM_RELEASE: u32 = 0x8000;
    pub(super) const MEM_LARGE_PAGES: u32 = 0x2000_0000;
    pub(super) const ERROR_NOT_LOCKED: u32 = 158;

    #[link(name = "kernel32")]
    extern "system" {
        pub(super) fn CreateFileMappingW(
            hFile: isize,
            lpAttributes: *const c_void,
            flProtect: u32,
            dwMaximumSizeHigh: u32,
            dwMaximumSizeLow: u32,
            lpName: *const u16,
        ) -> isize;
        pub(super) fn MapViewOfFile(
            hFileMappingObject: isize,
            dwDesiredAccess: u32,
            dwFileOffsetHigh: u32,
            dwFileOffsetLow: u32,
            dwNumberOfBytesToMap: usize,
        ) -> *const c_void;
        pub(super) fn UnmapViewOfFile(lpBaseAddress: *const c_void) -> i32;
        pub(super) fn CloseHandle(hObject: isize) -> i32;
        pub(super) fn VirtualAlloc(
            lpAddress: *mut c_void,
            dwSize: usize,
            flAllocationType: u32,
            flProtect: u32,
        ) -> *mut c_void;
        pub(super) fn VirtualFree(lpAddress: *mut c_void, dwSize: usize, dwFreeType: u32) -> i32;
        pub(super) fn VirtualUnlock(lpAddress: *const c_void, dwSize: usize) -> i32;
        pub(super) fn GetLastError() -> u32;
        pub(super) fn GetLargePageMinimum() -> usize;
    }
}

#[cfg(windows)]
pub(crate) struct WinMmapBacking {
    ptr: *const u8,
    len: usize,
    mapping_handle: isize,
}

#[cfg(windows)]
unsafe impl Send for WinMmapBacking {}
#[cfg(windows)]
unsafe impl Sync for WinMmapBacking {}

#[cfg(windows)]
impl WinMmapBacking {
    fn map_file(file: &File, len: usize) -> Result<Self, LoaderError> {
        use std::os::windows::io::AsRawHandle;
        if len == 0 {
            return Ok(Self {
                ptr: core::ptr::NonNull::<u8>::dangling().as_ptr(),
                len: 0,
                mapping_handle: 0,
            });
        }
        let handle = unsafe {
            win_mem::CreateFileMappingW(
                file.as_raw_handle() as isize,
                core::ptr::null(),
                win_mem::PAGE_READONLY,
                0,
                0,
                core::ptr::null(),
            )
        };
        if handle == 0 {
            return Err(LoaderError::Io(io::Error::last_os_error()));
        }
        let view = unsafe { win_mem::MapViewOfFile(handle, win_mem::FILE_MAP_READ, 0, 0, len) };
        if view.is_null() {
            let err = io::Error::last_os_error();
            unsafe {
                win_mem::CloseHandle(handle);
            }
            return Err(LoaderError::Io(err));
        }
        Ok(Self {
            ptr: view.cast::<u8>(),
            len,
            mapping_handle: handle,
        })
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[cfg(windows)]
impl Drop for WinMmapBacking {
    fn drop(&mut self) {
        if self.len > 0 && !self.ptr.is_null() {
            unsafe {
                win_mem::UnmapViewOfFile(self.ptr.cast());
            }
        }
        if self.mapping_handle != 0 {
            unsafe {
                win_mem::CloseHandle(self.mapping_handle);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HugePageArenaBacking {
    UnixMmapHugePage,
    UnixMmapAnon,
    WindowsLargePages,
    WindowsVirtualAlloc,
    StandardHeapFallback,
}

/// Resident weight/scratch arena that requests huge pages (`MADV_HUGEPAGE` on Linux/Android,
/// opt-in `MEM_LARGE_PAGES` on Windows) and cleanly falls back to standard virtual/heap pages.
pub struct HugePageArena {
    ptr: *mut u8,
    capacity_bytes: usize,
    alloc_bytes: usize,
    page_size_bytes: usize,
    huge_pages_active: bool,
    backing_kind: HugePageArenaBacking,
    _fallback_vec: Option<Vec<u8>>,
}

unsafe impl Send for HugePageArena {}
unsafe impl Sync for HugePageArena {}

impl HugePageArena {
    pub fn allocate(requested_bytes: usize, prefer_huge_pages: bool) -> Result<Self, LoaderError> {
        let env_force = std::env::var("POCKETNPU_LARGE_PAGES").ok();
        let want_huge = match env_force.as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => prefer_huge_pages,
        };
        let cap = requested_bytes.max(1);

        #[cfg(unix)]
        {
            let alloc_len = cap
                .checked_add(4095)
                .ok_or(LoaderError::AlignmentOverflow)?
                & !4095usize;
            let raw = unsafe {
                libc::mmap(
                    core::ptr::null_mut(),
                    alloc_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if raw != libc::MAP_FAILED && !raw.is_null() {
                #[cfg(any(target_os = "linux", target_os = "android"))]
                let huge_ok = if want_huge && alloc_len >= 2 * 1024 * 1024 {
                    unsafe { libc::madvise(raw, alloc_len, libc::MADV_HUGEPAGE) == 0 }
                } else {
                    false
                };
                #[cfg(not(any(target_os = "linux", target_os = "android")))]
                let huge_ok = {
                    let _ = want_huge;
                    false
                };
                return Ok(Self {
                    ptr: raw.cast::<u8>(),
                    capacity_bytes: cap,
                    alloc_bytes: alloc_len,
                    page_size_bytes: if huge_ok { 2 * 1024 * 1024 } else { 4096 },
                    huge_pages_active: huge_ok,
                    backing_kind: if huge_ok {
                        HugePageArenaBacking::UnixMmapHugePage
                    } else {
                        HugePageArenaBacking::UnixMmapAnon
                    },
                    _fallback_vec: None,
                });
            }
        }

        #[cfg(windows)]
        {
            if want_huge {
                let min_lp = unsafe { win_mem::GetLargePageMinimum() };
                if min_lp > 0 {
                    let lp_rem = cap % min_lp;
                    if let Some(lp_len) = if lp_rem == 0 {
                        Some(cap)
                    } else {
                        cap.checked_add(min_lp - lp_rem)
                    } {
                        let ptr = unsafe {
                            win_mem::VirtualAlloc(
                                core::ptr::null_mut(),
                                lp_len,
                                win_mem::MEM_COMMIT
                                    | win_mem::MEM_RESERVE
                                    | win_mem::MEM_LARGE_PAGES,
                                win_mem::PAGE_READWRITE,
                            )
                        };
                        if !ptr.is_null() {
                            return Ok(Self {
                                ptr: ptr.cast::<u8>(),
                                capacity_bytes: cap,
                                alloc_bytes: lp_len,
                                page_size_bytes: min_lp,
                                huge_pages_active: true,
                                backing_kind: HugePageArenaBacking::WindowsLargePages,
                                _fallback_vec: None,
                            });
                        }
                    }
                }
            }
            let std_len = cap
                .checked_add(4095)
                .ok_or(LoaderError::AlignmentOverflow)?
                & !4095usize;
            let ptr = unsafe {
                win_mem::VirtualAlloc(
                    core::ptr::null_mut(),
                    std_len,
                    win_mem::MEM_COMMIT | win_mem::MEM_RESERVE,
                    win_mem::PAGE_READWRITE,
                )
            };
            if !ptr.is_null() {
                return Ok(Self {
                    ptr: ptr.cast::<u8>(),
                    capacity_bytes: cap,
                    alloc_bytes: std_len,
                    page_size_bytes: 4096,
                    huge_pages_active: false,
                    backing_kind: HugePageArenaBacking::WindowsVirtualAlloc,
                    _fallback_vec: None,
                });
            }
        }

        let _ = want_huge;
        let padded = cap.checked_add(64).ok_or(LoaderError::AlignmentOverflow)?;
        let mut vec = vec![0u8; padded];
        let addr = vec.as_ptr() as usize;
        let rem = addr % 64;
        let offset = if rem == 0 { 0 } else { 64 - rem };
        let ptr = unsafe { vec.as_mut_ptr().add(offset) };
        Ok(Self {
            ptr,
            capacity_bytes: cap,
            alloc_bytes: padded,
            page_size_bytes: 4096,
            huge_pages_active: false,
            backing_kind: HugePageArenaBacking::StandardHeapFallback,
            _fallback_vec: Some(vec),
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity_bytes
    }

    pub fn alloc_bytes(&self) -> usize {
        self.alloc_bytes
    }

    pub fn huge_pages_active(&self) -> bool {
        self.huge_pages_active
    }

    pub fn page_size_bytes(&self) -> usize {
        self.page_size_bytes
    }

    pub fn backing_kind(&self) -> HugePageArenaBacking {
        self.backing_kind
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.capacity_bytes) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.capacity_bytes) }
    }
}

impl Drop for HugePageArena {
    fn drop(&mut self) {
        #[cfg(unix)]
        if matches!(
            self.backing_kind,
            HugePageArenaBacking::UnixMmapHugePage | HugePageArenaBacking::UnixMmapAnon
        ) && !self.ptr.is_null()
            && self.alloc_bytes > 0
        {
            unsafe {
                libc::munmap(self.ptr.cast(), self.alloc_bytes);
            }
        }
        #[cfg(windows)]
        if matches!(
            self.backing_kind,
            HugePageArenaBacking::WindowsLargePages | HugePageArenaBacking::WindowsVirtualAlloc
        ) && !self.ptr.is_null()
        {
            unsafe {
                win_mem::VirtualFree(self.ptr.cast(), 0, win_mem::MEM_RELEASE);
            }
        }
    }
}

#[cfg(test)]
mod phase2_tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        let empty = Sha256::digest(b"");
        assert_eq!(
            empty,
            [
                0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99, 0x6f,
                0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b,
                0x78, 0x52, 0xb8, 0x55
            ]
        );
        let abc = Sha256::digest(b"abc");
        assert_eq!(
            abc,
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
                0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
                0xf2, 0x00, 0x15, 0xad
            ]
        );
    }

    #[test]
    fn huge_page_arena_allocates_and_falls_back_cleanly() {
        let mut small = HugePageArena::allocate(64 * 1024, false).expect("small arena");
        assert_eq!(small.capacity(), 64 * 1024);
        assert_eq!((small.as_slice().as_ptr() as usize) % 64, 0);
        small.as_mut_slice()[0] = 0xAA;
        small.as_mut_slice()[65535] = 0x55;
        assert_eq!(small.as_slice()[0], 0xAA);
        assert_eq!(small.as_slice()[65535], 0x55);

        let mut large = HugePageArena::allocate(2 * 1024 * 1024, true).expect("large arena");
        assert_eq!(large.capacity(), 2 * 1024 * 1024);
        assert!(large.page_size_bytes() >= 4096);
        assert_eq!((large.as_slice().as_ptr() as usize) % 64, 0);
        large.as_mut_slice()[2 * 1024 * 1024 - 1] = 0x7E;
        assert_eq!(large.as_slice()[2 * 1024 * 1024 - 1], 0x7E);
    }

    #[test]
    fn mapped_gguf_uses_real_os_mmap_and_detects_mutation() {
        let mem = pocketnpu_hw::HardwareProfile::collect().memory;
        let (mut bytes, _) = build_synthetic_gguf(4096);
        let dir = default_writable_temp_dir();
        let path = dir.join(format!("pnpu_winmmap_test_{}.gguf", std::process::id()));
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&bytes).unwrap();
            f.sync_all().unwrap();
        }
        let _guard = TempFileGuard(path.clone());
        let mapped =
            MappedGgufFile::open(path.to_str().unwrap(), &mem, MemoryGatePolicy::Safe).unwrap();
        #[cfg(windows)]
        assert_eq!(mapped.backing_kind(), "MapViewOfFile(FILE_MAP_READ)");
        #[cfg(unix)]
        assert_eq!(mapped.backing_kind(), "mmap(PROT_READ|MAP_PRIVATE)");
        let fg1 = mapped.fast_guard_sha256();
        let full1 = mapped.sha256();
        drop(mapped);

        // Mutate the last byte inside tensor payload and reopen.
        let last = bytes.len() - 1;
        bytes[last] ^= 0x5A;
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&bytes).unwrap();
            f.sync_all().unwrap();
        }
        let mapped2 =
            MappedGgufFile::open(path.to_str().unwrap(), &mem, MemoryGatePolicy::Safe).unwrap();
        assert_ne!(mapped2.fast_guard_sha256(), fg1);
        assert_ne!(mapped2.sha256(), full1);
    }
}

/// Write a temporary synthetic GGUF file of `payload_bytes`, verify zero-copy loader stability
/// + checksum + residency + arena invariants on it, and remove the file on return.
pub fn verify_loader_synthetic(
    temp_dir: Option<&Path>,
    mem: &MemoryProfile,
    payload_bytes: usize,
) -> Result<LoaderVerificationReport, LoaderError> {
    let dir = temp_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_writable_temp_dir);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path = dir.join(format!(
        "pocketnpu_loader_selftest_{}_{}.gguf",
        std::process::id(),
        nanos
    ));
    let (bytes, expected_hash) = build_synthetic_gguf(payload_bytes);
    {
        let mut f = File::create(&path)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
    }
    let _guard = TempFileGuard(path.clone());
    let path_str = path.to_string_lossy();
    verify_loader_on_path(&path_str, mem, Some(expected_hash))
}

/// Same verification pass over a caller-owned Unix/Android SAF file descriptor.
#[cfg(unix)]
pub fn verify_loader_on_fd(
    raw_fd: std::os::unix::io::RawFd,
    mem: &MemoryProfile,
) -> Result<LoaderVerificationReport, LoaderError> {
    verify_loader_with(None, mem, || {
        MappedGgufFile::from_fd(raw_fd, mem, MemoryGatePolicy::Safe)
    })
}

fn verify_loader_with<F>(
    expected_checksum: Option<u64>,
    mem: &MemoryProfile,
    mut open_fn: F,
) -> Result<LoaderVerificationReport, LoaderError>
where
    F: FnMut() -> Result<MappedGgufFile, LoaderError>,
{
    let (rss_before, _) = read_proc_self_status_kib();
    let mut first_checksum: Option<u64> = expected_checksum;
    let mut all_match = true;
    let mut summary: Option<(usize, usize, String, usize)> = None;
    let mut advise_ok = false;
    let mut prefetch_ok = false;
    let mut init_res = None;
    let mut touch_res = None;

    for cycle in 0..5 {
        let mapped = open_fn()?;
        if cycle == 0 {
            advise_ok = mapped.advise_sequential();
            init_res = Some(mapped.residency_snapshot());
        }
        let (desc, view) = mapped
            .first_tensor_view()
            .ok_or_else(|| LoaderError::TensorNotFound("<first tensor>".to_string()))?;
        if cycle == 0 {
            prefetch_ok = mapped.prefetch_tensor(&desc.name);
        }
        let hash = view.fnv1a_64();
        match first_checksum {
            Some(prev) if prev != hash => all_match = false,
            None => first_checksum = Some(hash),
            _ => {}
        }
        if cycle == 0 {
            touch_res = Some(mapped.residency_snapshot());
            summary = Some((
                mapped.file_len(),
                mapped.meta().tensors.len(),
                desc.name.clone(),
                view.bytes.len(),
            ));
        }
    }

    let (rss_after, _) = read_proc_self_status_kib();

    let mut arena = TensorArena::new(256 * 1024, mem, MemoryGatePolicy::Safe)?;
    let mark = arena.checkpoint();
    let f32_aligned = {
        let buf_f32 = arena.alloc_f32(1024)?;
        buf_f32[0] = 1.0;
        (buf_f32.as_ptr() as usize).is_multiple_of(16)
    };
    let _buf_i8 = arena.alloc_i8(2048)?;
    let peak = arena.peak_bytes();
    arena.restore(mark);
    let arena_aligned_64 = arena.base_ptr_aligned() && f32_aligned && arena.used_bytes() == 0;

    let (file_len, tensor_count, first_tensor_name, first_tensor_bytes) =
        summary.ok_or(LoaderError::EmptyFile)?;

    Ok(LoaderVerificationReport {
        file_len,
        tensor_count,
        first_tensor_name,
        first_tensor_bytes,
        first_tensor_fnv1a_64: first_checksum.unwrap_or(0),
        checksums_match_across_5_loads: all_match,
        advise_sequential_ok: advise_ok,
        prefetch_first_ok: prefetch_ok,
        initial_residency: init_res.unwrap(),
        after_touch_residency: touch_res.unwrap(),
        rss_before_5_loads_kib: rss_before,
        rss_after_5_loads_kib: rss_after,
        arena_capacity_bytes: arena.capacity_bytes(),
        arena_aligned_64,
        arena_peak_bytes: peak,
    })
}

pub(crate) fn map_path_checked(
    path: &str,
    mem: &MemoryProfile,
    policy: MemoryGatePolicy,
) -> Result<MappingBacking, LoaderError> {
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len == 0 {
        return Err(LoaderError::EmptyFile);
    }
    MappedGgufFile::check_budget(file_len, mem, policy)?;
    map_file_backing(&mut file, file_len as usize)
}

#[cfg(unix)]
fn map_file_backing(file: &mut File, len: usize) -> Result<MappingBacking, LoaderError> {
    use std::os::unix::io::AsRawFd;
    map_fd_unix(file.as_raw_fd(), len)
}

#[cfg(windows)]
fn map_file_backing(file: &mut File, len: usize) -> Result<MappingBacking, LoaderError> {
    Ok(MappingBacking::WinMmap(WinMmapBacking::map_file(
        file, len,
    )?))
}

#[cfg(not(any(unix, windows)))]
fn map_file_backing(file: &mut File, len: usize) -> Result<MappingBacking, LoaderError> {
    use std::io::Read;
    file.seek(SeekFrom::Start(0))?;
    let mut buf = Vec::with_capacity(len);
    file.read_to_end(&mut buf)?;
    Ok(MappingBacking::Owned(buf))
}

#[cfg(unix)]
fn map_fd_unix(
    raw_fd: std::os::unix::io::RawFd,
    len: usize,
) -> Result<MappingBacking, LoaderError> {
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            raw_fd,
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        return Err(LoaderError::MmapFailed(io::Error::last_os_error()));
    }
    Ok(MappingBacking::Mmap { ptr, len })
}

fn page_size_bytes() -> usize {
    #[cfg(unix)]
    {
        let p = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if p > 0 {
            return p as usize;
        }
    }
    4096
}

#[cfg(unix)]
fn probe_mincore_pages(ptr: *mut libc::c_void, len: usize, page_size: usize) -> (bool, usize) {
    if ptr.is_null() || len == 0 {
        return (true, 0);
    }
    const CHUNK_PAGES: usize = 65536;
    let total_pages = len.div_ceil(page_size);
    let mut vec = vec![0u8; total_pages.min(CHUNK_PAGES)];
    let mut resident = 0usize;
    let mut page_offset = 0usize;

    while page_offset < total_pages {
        let pages_in_chunk = (total_pages - page_offset).min(CHUNK_PAGES);
        let byte_offset = page_offset * page_size;
        let chunk_bytes = (len - byte_offset).min(pages_in_chunk * page_size);
        let chunk_ptr = unsafe { ptr.cast::<u8>().add(byte_offset).cast::<libc::c_void>() };
        #[cfg(any(
            target_vendor = "apple",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "dragonfly"
        ))]
        let vec_ptr = vec.as_mut_ptr().cast::<libc::c_char>();
        #[cfg(not(any(
            target_vendor = "apple",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "dragonfly"
        )))]
        let vec_ptr = vec.as_mut_ptr();
        let rc = unsafe { libc::mincore(chunk_ptr, chunk_bytes, vec_ptr) };
        if rc != 0 {
            return (false, 0);
        }
        for &entry in &vec[..pages_in_chunk] {
            if (entry & 1) != 0 {
                resident += 1;
            }
        }
        page_offset += pages_in_chunk;
    }

    (true, resident)
}

fn read_proc_self_status_kib() -> (Option<u64>, Option<u64>) {
    let Ok(text) = fs::read_to_string("/proc/self/status") else {
        return (None, None);
    };
    let mut rss = None;
    let mut vm_size = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        } else if let Some(rest) = line.strip_prefix("VmSize:") {
            vm_size = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        }
    }
    (rss, vm_size)
}

fn read_proc_self_smaps_rollup_rss_kib() -> Option<u64> {
    let text = fs::read_to_string("/proc/self/smaps_rollup").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("Rss:") {
            return rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::build_synthetic_gguf;

    fn sample_mem(available_kib: u64, safe_budget_kib: u64) -> MemoryProfile {
        MemoryProfile {
            total_kib: 5_567_608,
            free_kib: available_kib / 2,
            available_kib,
            buffers_kib: 3_852,
            cached_kib: available_kib / 2,
            mlocked_kib: 0,
            swap_total_kib: 6_291_452,
            swap_free_kib: 5_068_028,
            swaps: Vec::new(),
            safe_model_budget_kib: safe_budget_kib,
        }
    }

    #[test]
    fn enforces_oom_safe_budget_and_90_percent_gate() {
        let tight = sample_mem(10_000, 6_000);
        assert!(matches!(
            MappedGgufFile::check_budget(7 * 1024 * 1024, &tight, MemoryGatePolicy::Safe),
            Err(LoaderError::ExceedsMemoryBudget { .. })
        ));
        let narrow = sample_mem(10_000, 9_500);
        assert!(matches!(
            MappedGgufFile::check_budget(9_200 * 1024, &narrow, MemoryGatePolicy::Safe),
            Err(LoaderError::ExceedsMemoryBudget { .. })
        ));
        assert!(
            MappedGgufFile::check_budget(5 * 1024 * 1024, &tight, MemoryGatePolicy::Safe).is_ok()
        );
    }

    #[test]
    fn tensor_arena_never_reallocates_and_aligns_slices() {
        let mem = sample_mem(3_000_000, 2_000_000);
        let mut arena = TensorArena::new(4096, &mem, MemoryGatePolicy::Safe).unwrap();
        assert!(arena.base_ptr_aligned());
        let mark = arena.checkpoint();
        {
            let floats = arena.alloc_f32(256).unwrap();
            assert_eq!(floats.as_ptr() as usize % 16, 0);
            floats[0] = 42.0;
        }
        assert_eq!(arena.used_bytes(), 1024);
        assert!(matches!(
            arena.alloc_bytes(4000, 16),
            Err(LoaderError::ArenaOutOfSpace { .. })
        ));
        arena.restore(mark);
        assert_eq!(arena.used_bytes(), 0);
        assert_eq!(arena.peak_bytes(), 1024);
    }

    #[test]
    fn mapped_gguf_verifies_checksum_and_5_sequential_loads() {
        let (bytes, expected_hash) = build_synthetic_gguf(64 * 1024);
        let dir = std::env::temp_dir();
        let path = dir.join(format!("pocketnpu_loader_test_{}.gguf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let path_str = path.to_str().unwrap();
        let mem = sample_mem(3_000_000, 2_000_000);

        let report = verify_loader_on_path(path_str, &mem, Some(expected_hash))
            .expect("verify_loader_on_path should succeed");
        let _ = std::fs::remove_file(&path);

        assert_eq!(report.first_tensor_fnv1a_64, expected_hash);
        assert!(report.checksums_match_across_5_loads);
        assert!(report.arena_aligned_64);
    }

    #[test]
    fn evict_slice_validates_bounds_and_releases_pages() {
        let (bytes, _) = build_synthetic_gguf(64 * 1024);
        let dir = default_writable_temp_dir();
        let path = dir.join(format!("pnpu_evict_test_{}.gguf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let _guard = TempFileGuard(path.clone());
        let mem = sample_mem(3_000_000, 2_000_000);
        let mapped = MappedGgufFile::open_streaming(
            path.to_str().unwrap(),
            &mem,
            MemoryGatePolicy::Safe,
            true,
        )
        .unwrap();
        assert!(mapped.evict_pages_enabled());
        let (_, view) = mapped.first_tensor_view().unwrap();
        let foreign = [0u8; 8192];
        assert!(!mapped.evict_slice(&foreign));
        assert!(!mapped.evict_slice(&[]));
        let sum_before: u64 = view.bytes.iter().map(|&b| b as u64).sum();
        assert!(mapped.evict_slice(view.bytes));
        let sum_after: u64 = view.bytes.iter().map(|&b| b as u64).sum();
        assert_eq!(sum_before, sum_after);
        #[cfg(unix)]
        {
            let snap = mapped.residency_snapshot();
            assert!(snap.mincore_supported);
            assert!(mapped.evict_all_pages());
            let after = mapped.residency_snapshot();
            assert!(after.resident_pages <= snap.resident_pages);
        }
    }
}

#[test]
fn exhausted_memory_reserve_never_means_unlimited() {
    let mut mem = pocketnpu_hw::memory::parse_meminfo("MemAvailable: 262144 kB");
    assert!(MappedGgufFile::check_budget(1, &mem, MemoryGatePolicy::Safe).is_err());
    mem.safe_model_budget_kib = 1024;
    mem.available_kib = 0;
    assert!(MappedGgufFile::check_budget(1, &mem, MemoryGatePolicy::Safe).is_err());
}
