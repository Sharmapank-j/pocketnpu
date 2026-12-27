//! Phase 3 Memory & Storage Engine: zero-copy `mmap(2)` GGUF loader, fixed `TensorArena`,
//! OOM-safe budget gating, sequential `madvise`, and `mincore(2)`/`smaps_rollup` residency checks.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufReader, Seek, SeekFrom, Write};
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
    #[cfg(not(unix))]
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
            #[cfg(not(unix))]
            Self::Owned(v) => v.as_slice(),
        }
    }

    pub(crate) fn kind_label(&self) -> &'static str {
        match self {
            #[cfg(unix)]
            Self::Mmap { .. } => "mmap(PROT_READ|MAP_PRIVATE)",
            #[cfg(not(unix))]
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

    #[cfg(target_os = "linux")]
    pub(crate) fn advise_willneed_all(&self) {
        let Self::Mmap { ptr, len } = *self;
        if len > 0 {
            unsafe {
                libc::madvise(ptr, len, libc::MADV_WILLNEED);
            }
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
    meta: GgufModelMeta,
    tensor_index: BTreeMap<String, usize>,
    backing: MappingBacking,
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
        let exceeds_safe =
            mem.safe_model_budget_kib > 0 && requested_kib > mem.safe_model_budget_kib;
        let exceeds_90 = mem.available_kib > 0 && requested_kib > available_cap_90pct_kib;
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
        Self::open_selected(path, mem, policy, false).map(|m| m.expect("all architectures allowed"))
    }

    /// Inspect and open a single dense file in one pass. Hybrid models
    /// return None before the memory gate so bundle streaming can handle them.
    pub fn open_dense(
        path: &str,
        mem: &MemoryProfile,
        policy: MemoryGatePolicy,
    ) -> Result<Option<Self>, LoaderError> {
        Self::open_selected(path, mem, policy, true)
    }

    fn open_selected(
        path: &str,
        mem: &MemoryProfile,
        policy: MemoryGatePolicy,
        dense: bool,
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
        #[cfg(target_os = "linux")]
        if (file_len / 1024) <= (mem.safe_model_budget_kib / 2).max(1) {
            backing.advise_willneed_all();
        }
        Ok(Some(Self::from_parts(meta, backing)))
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
            backing,
        }
    }

    /// Hash the complete immutable GGUF once when a sidecar needs it.
    pub fn content_fingerprint(&self) -> u64 {
        *self
            .fingerprint
            .get_or_init(|| crate::pack::fnv1a_64(self.backing.as_slice()))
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
            #[cfg(not(unix))]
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

#[cfg(not(unix))]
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
        let rc = unsafe { libc::mincore(chunk_ptr, chunk_bytes, vec.as_mut_ptr()) };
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
}
