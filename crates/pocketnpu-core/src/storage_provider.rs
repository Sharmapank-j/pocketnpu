//! Modular Storage Provider Interface and persistent block cache for out-of-core inference.
//!
//! Unifies positional random-access reads (`pread(2)` on Unix/Android, `seek_read` on Windows,
//! Android SAF file descriptors, removable media, and HTTP/cloud byte-range endpoints) behind
//! a single thread-safe `StorageProvider` abstraction without requiring whole-model RAM copies.

use std::collections::{HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use pocketnpu_hw::storage::{probe_storage_with_extra_paths, StorageTarget};
use serde::Serialize;

const CACHE_IDX_MAGIC: &[u8; 8] = b"PNPBCAC1";

/// Storage tier classification used to rank weight placement and disallow unsafe live streaming.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum StorageTier {
    /// Internal flash/NVMe/SSD (e.g. Android `/data` `f2fs`/`ext4` or host local SSD).
    InternalFlash,
    /// Android Storage Access Framework (`ParcelFileDescriptor`) positioned `pread(2)` backing.
    AndroidSafFd,
    /// Removable SD card, FAT32/exFAT/NTFS mount, or USB OTG drive (high random latency).
    ExternalRemovable,
    /// HTTP/1.1 or LAN NAS byte-range endpoint (`Range: bytes=start-end`).
    HttpRange,
    /// Authenticated cloud object store / Google Drive API backed by persistent local cache.
    CloudObject,
    /// Deterministic in-memory buffer (synthetic self-tests / unit tests).
    InMemory,
}

impl StorageTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::InternalFlash => "internal_flash",
            Self::AndroidSafFd => "android_saf_fd",
            Self::ExternalRemovable => "external_removable",
            Self::HttpRange => "http_range",
            Self::CloudObject => "cloud_object",
            Self::InMemory => "in_memory",
        }
    }
}

/// Bandwidth, latency, energy, and live-streaming suitability metadata for a storage backing.
#[derive(Debug, Clone, Serialize)]
pub struct StorageCapabilities {
    pub kind: StorageTier,
    pub total_bytes: u64,
    pub est_seq_mb_s: f64,
    pub est_rand_latency_us: f64,
    pub est_rand_iops: f64,
    /// 1 = lowest energy (on-device flash), 5 = highest (network/cloud).
    pub energy_cost_score: u8,
    /// Whether live random-access MoE expert streaming should run directly on this backing.
    pub suitable_for_live_weights: bool,
    pub supports_range_reads: bool,
    pub is_remote: bool,
    pub filesystem: Option<String>,
}

/// Telemetry counters collected per storage provider instance.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct StorageIoStats {
    pub read_ops: u64,
    pub bytes_read: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

/// Thread-safe positional byte reader across local files, Android FDs, removable drives, and remote ranges.
pub trait StorageProvider: Send + Sync {
    fn source_id(&self) -> &str;
    fn capabilities(&self) -> &StorageCapabilities;
    fn len(&self) -> u64;
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()>;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn stats(&self) -> StorageIoStats {
        StorageIoStats::default()
    }
}

/// Sequential `Read + Seek` view over any `StorageProvider`, for streaming GGUF/tokenizer parsers.
pub struct ProviderReader {
    provider: Arc<dyn StorageProvider>,
    pos: u64,
}

impl ProviderReader {
    pub fn new(provider: Arc<dyn StorageProvider>, start_offset: u64) -> Self {
        Self {
            provider,
            pos: start_offset,
        }
    }
}

impl Read for ProviderReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let total = self.provider.len();
        if self.pos >= total || buf.is_empty() {
            return Ok(0);
        }
        let avail = (total - self.pos).min(buf.len() as u64) as usize;
        self.provider.read_at(self.pos, &mut buf[..avail])?;
        self.pos += avail as u64;
        Ok(avail)
    }
}

impl Seek for ProviderReader {
    fn seek(&mut self, style: SeekFrom) -> io::Result<u64> {
        let len = self.provider.len() as i128;
        let next = match style {
            SeekFrom::Start(p) => p as i128,
            SeekFrom::End(delta) => len + delta as i128,
            SeekFrom::Current(delta) => self.pos as i128 + delta as i128,
        };
        if next < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "seek before start of storage object",
            ));
        }
        self.pos = next as u64;
        Ok(self.pos)
    }
}

/// Positional local filesystem reader (`pread(2)` on Unix/Android, `seek_read` on Windows).
pub struct LocalFileStorageProvider {
    source_id: String,
    path: PathBuf,
    file: File,
    len: u64,
    caps: StorageCapabilities,
    read_ops: AtomicU64,
    bytes_read: AtomicU64,
}

impl LocalFileStorageProvider {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)?;
        let len = file.metadata()?.len();
        let source_id = path_ref.to_string_lossy().into_owned();
        let caps = classify_local_path(&source_id, len);
        Ok(Self {
            source_id,
            path: path_ref.to_path_buf(),
            file,
            len,
            caps,
            read_ops: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl StorageProvider for LocalFileStorageProvider {
    fn source_id(&self) -> &str {
        &self.source_id
    }

    fn capabilities(&self) -> &StorageCapabilities {
        &self.caps
    }

    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        read_file_exact_at(&self.file, self.len, offset, dst)?;
        self.read_ops.fetch_add(1, Ordering::Relaxed);
        self.bytes_read
            .fetch_add(dst.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn stats(&self) -> StorageIoStats {
        StorageIoStats {
            read_ops: self.read_ops.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            cache_hits: 0,
            cache_misses: 0,
        }
    }
}

/// Thread-safe positional reader over a duplicated Unix/Android `RawFd` (`ParcelFileDescriptor`).
#[cfg(unix)]
pub struct UnixFdStorageProvider {
    source_id: String,
    file: File,
    len: u64,
    caps: StorageCapabilities,
    read_ops: AtomicU64,
    bytes_read: AtomicU64,
}

#[cfg(unix)]
impl UnixFdStorageProvider {
    /// Duplicate `raw_fd` cleanly (`F_DUPFD_CLOEXEC`) so Java/Kotlin PFD closure cannot invalidate reads.
    pub fn from_raw_fd(
        label: impl Into<String>,
        raw_fd: std::os::unix::io::RawFd,
    ) -> io::Result<Self> {
        use std::os::unix::io::FromRawFd;

        if raw_fd < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid raw_fd {raw_fd}"),
            ));
        }
        let dup_fd = unsafe { libc::fcntl(raw_fd, libc::F_DUPFD_CLOEXEC, 0) };
        if dup_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let file = unsafe { File::from_raw_fd(dup_fd) };
        let len = file.metadata()?.len();
        let source_id = label.into();
        let caps = StorageCapabilities {
            kind: StorageTier::AndroidSafFd,
            total_bytes: len,
            est_seq_mb_s: 350.0,
            est_rand_latency_us: 250.0,
            est_rand_iops: 12_000.0,
            energy_cost_score: 2,
            suitable_for_live_weights: true,
            supports_range_reads: true,
            is_remote: false,
            filesystem: Some("saf_fd".to_string()),
        };
        Ok(Self {
            source_id,
            file,
            len,
            caps,
            read_ops: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
        })
    }
}

#[cfg(unix)]
impl StorageProvider for UnixFdStorageProvider {
    fn source_id(&self) -> &str {
        &self.source_id
    }

    fn capabilities(&self) -> &StorageCapabilities {
        &self.caps
    }

    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        read_file_exact_at(&self.file, self.len, offset, dst)?;
        self.read_ops.fetch_add(1, Ordering::Relaxed);
        self.bytes_read
            .fetch_add(dst.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn stats(&self) -> StorageIoStats {
        StorageIoStats {
            read_ops: self.read_ops.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            cache_hits: 0,
            cache_misses: 0,
        }
    }
}

/// Deterministic in-memory byte buffer implementing `StorageProvider` for unit and parity tests.
pub struct InMemoryStorageProvider {
    source_id: String,
    bytes: Vec<u8>,
    caps: StorageCapabilities,
    read_ops: AtomicU64,
    bytes_read: AtomicU64,
}

impl InMemoryStorageProvider {
    pub fn new(source_id: impl Into<String>, bytes: Vec<u8>) -> Self {
        let len = bytes.len() as u64;
        Self {
            source_id: source_id.into(),
            bytes,
            caps: StorageCapabilities {
                kind: StorageTier::InMemory,
                total_bytes: len,
                est_seq_mb_s: 20_000.0,
                est_rand_latency_us: 1.0,
                est_rand_iops: 5_000_000.0,
                energy_cost_score: 1,
                suitable_for_live_weights: true,
                supports_range_reads: true,
                is_remote: false,
                filesystem: Some("ram".to_string()),
            },
            read_ops: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
        }
    }
}

impl StorageProvider for InMemoryStorageProvider {
    fn source_id(&self) -> &str {
        &self.source_id
    }

    fn capabilities(&self) -> &StorageCapabilities {
        &self.caps
    }

    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        let start = usize::try_from(offset)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "offset overflow"))?;
        let end = start
            .checked_add(dst.len())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "range overflow"))?;
        if end > self.bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("read [{start}..{end}) exceeds len {}", self.bytes.len()),
            ));
        }
        dst.copy_from_slice(&self.bytes[start..end]);
        self.read_ops.fetch_add(1, Ordering::Relaxed);
        self.bytes_read
            .fetch_add(dst.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn stats(&self) -> StorageIoStats {
        StorageIoStats {
            read_ops: self.read_ops.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            cache_hits: 0,
            cache_misses: 0,
        }
    }
}

/// Optional TLS/authenticated transport hook for HTTPS, Google Drive, or cloud object stores.
pub trait RemoteRangeTransport: Send + Sync {
    fn probe_length(&self, url: &str, bearer_token: Option<&str>) -> io::Result<u64>;
    fn fetch_range(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        offset: u64,
        dst: &mut [u8],
    ) -> io::Result<()>;
}

/// Configuration for HTTP/HTTPS/cloud range endpoints (never sends prompts or logs bearer tokens).
#[derive(Clone, Default)]
pub struct RemoteProviderConfig {
    pub bearer_token: Option<String>,
    pub max_network_bytes: Option<u64>,
    pub connect_timeout: Option<Duration>,
    pub read_timeout: Option<Duration>,
    pub max_retries: usize,
}

impl std::fmt::Debug for RemoteProviderConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteProviderConfig")
            .field("has_bearer_token", &self.bearer_token.is_some())
            .field("max_network_bytes", &self.max_network_bytes)
            .field("max_retries", &self.max_retries)
            .finish()
    }
}

/// HTTP/1.1 byte-range provider (`std::net::TcpStream` for `http://`, or pluggable `RemoteRangeTransport`
/// for encrypted `https://` / Google Drive / pre-signed object URLs).
pub struct HttpRangeStorageProvider {
    url: String,
    redacted_id: String,
    config: RemoteProviderConfig,
    len: u64,
    caps: StorageCapabilities,
    custom_transport: Option<Arc<dyn RemoteRangeTransport>>,
    read_ops: AtomicU64,
    bytes_read: AtomicU64,
}

impl HttpRangeStorageProvider {
    pub fn connect(url: impl Into<String>, config: RemoteProviderConfig) -> io::Result<Self> {
        Self::connect_with_transport(url, config, None)
    }

    pub fn connect_with_transport(
        url: impl Into<String>,
        config: RemoteProviderConfig,
        transport: Option<Arc<dyn RemoteRangeTransport>>,
    ) -> io::Result<Self> {
        let url_str = url.into();
        let redacted_id = redact_url(&url_str);
        let is_cloud = url_str.starts_with("https://") || url_str.contains("googleapis.com");
        let len = if let Some(ref t) = transport {
            t.probe_length(&url_str, config.bearer_token.as_deref())?
        } else if url_str.starts_with("http://") {
            http_plain_probe_length(&url_str, &config)?
        } else if url_str.starts_with("https://") {
            probe_https_with_curl_if_available(&url_str, config.bearer_token.as_deref())?
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unsupported remote URL scheme in '{redacted_id}'"),
            ));
        };

        let caps = StorageCapabilities {
            kind: if is_cloud {
                StorageTier::CloudObject
            } else {
                StorageTier::HttpRange
            },
            total_bytes: len,
            est_seq_mb_s: if is_cloud { 5.0 } else { 40.0 },
            est_rand_latency_us: if is_cloud { 45_000.0 } else { 2_000.0 },
            est_rand_iops: if is_cloud { 30.0 } else { 400.0 },
            energy_cost_score: if is_cloud { 5 } else { 4 },
            suitable_for_live_weights: false,
            supports_range_reads: true,
            is_remote: true,
            filesystem: Some(if is_cloud { "https" } else { "http" }.to_string()),
        };

        Ok(Self {
            url: url_str,
            redacted_id,
            config,
            len,
            caps,
            custom_transport: transport,
            read_ops: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
        })
    }
}

impl StorageProvider for HttpRangeStorageProvider {
    fn source_id(&self) -> &str {
        &self.redacted_id
    }

    fn capabilities(&self) -> &StorageCapabilities {
        &self.caps
    }

    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "range overflow"))?;
        if end > self.len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("remote read [{offset}..{end}) exceeds len {}", self.len),
            ));
        }
        if let Some(limit) = self.config.max_network_bytes {
            let cur = self.bytes_read.load(Ordering::Relaxed);
            if cur.saturating_add(dst.len() as u64) > limit {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "network budget limit ({limit} B) exceeded by request for {} B",
                        dst.len()
                    ),
                ));
            }
        }

        let retries = self.config.max_retries.clamp(1, 5);
        let mut last_err = None;
        for attempt in 0..retries {
            let res = if let Some(ref t) = self.custom_transport {
                t.fetch_range(&self.url, self.config.bearer_token.as_deref(), offset, dst)
            } else if self.url.starts_with("http://") {
                http_plain_fetch_range(&self.url, &self.config, offset, dst)
            } else {
                fetch_https_with_curl_if_available(
                    &self.url,
                    self.config.bearer_token.as_deref(),
                    offset,
                    dst,
                )
            };
            match res {
                Ok(()) => {
                    self.read_ops.fetch_add(1, Ordering::Relaxed);
                    self.bytes_read
                        .fetch_add(dst.len() as u64, Ordering::Relaxed);
                    return Ok(());
                }
                Err(e) => {
                    if e.kind() == io::ErrorKind::PermissionDenied
                        || e.kind() == io::ErrorKind::NotFound
                    {
                        return Err(e);
                    }
                    last_err = Some(e);
                    if attempt + 1 < retries {
                        std::thread::sleep(Duration::from_millis(100u64 << attempt));
                    }
                }
            }
        }
        Err(last_err.unwrap_or_else(|| io::Error::other("remote range read failed")))
    }

    fn stats(&self) -> StorageIoStats {
        StorageIoStats {
            read_ops: self.read_ops.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            cache_hits: 0,
            cache_misses: 0,
        }
    }
}

struct BlockCacheState {
    block_to_slot: HashMap<u64, usize>,
    lru: VecDeque<u64>,
    free_slots: Vec<usize>,
    idx_file: File,
    data_file: File,
}

/// Persistent local block cache wrapping any slow or remote `StorageProvider` (HTTP, Cloud, SD/USB).
pub struct CachedRangeStorageProvider {
    source_id: String,
    backing: Option<Arc<dyn StorageProvider>>,
    caps: StorageCapabilities,
    block_size: usize,
    max_slots: usize,
    state: Mutex<BlockCacheState>,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    bytes_served: AtomicU64,
}

impl CachedRangeStorageProvider {
    pub fn open(
        backing: Arc<dyn StorageProvider>,
        cache_dir: impl AsRef<Path>,
        cache_key: &str,
        block_size: usize,
        max_cache_bytes: u64,
        offline_only: bool,
    ) -> io::Result<Self> {
        Self::open_inner(
            Some(backing),
            cache_dir.as_ref(),
            cache_key,
            block_size,
            max_cache_bytes,
            offline_only,
        )
    }

    /// Reopen an existing cache without constructing or probing a network transport.
    pub(crate) fn open_offline(
        cache_dir: &Path,
        cache_key: &str,
        block_size: usize,
        max_cache_bytes: u64,
    ) -> io::Result<Self> {
        Self::open_inner(
            None,
            cache_dir,
            cache_key,
            block_size,
            max_cache_bytes,
            true,
        )
    }

    fn open_inner(
        backing: Option<Arc<dyn StorageProvider>>,
        cache_dir: &Path,
        cache_key: &str,
        block_size: usize,
        max_cache_bytes: u64,
        offline_only: bool,
    ) -> io::Result<Self> {
        let block_size = block_size.max(4096);
        let slots = max_cache_bytes / block_size as u64;
        // Header fields are u32. Keep index allocation within 64 MiB. Never round a small budget up beyond its limit.
        if !(1..=u32::MAX as u64).contains(&slots)
            || block_size > u32::MAX as usize
            || slots > (64 * 1024 * 1024) / 8
            || max_cache_bytes > usize::MAX as u64
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "unsupported block cache geometry",
            ));
        }
        let max_slots = slots as usize;
        if !offline_only {
            fs::create_dir_all(cache_dir)?;
        }
        let sanitized: String = cache_key
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let data_path = cache_dir.join(format!("{sanitized}.bin"));
        let idx_path = cache_dir.join(format!("{sanitized}.idx"));

        let mut options = OpenOptions::new();
        options
            .create(!offline_only)
            .read(true)
            .write(!offline_only)
            .truncate(false);
        let data_file = options.open(&data_path)?;
        let mut idx_file = options.open(&idx_path)?;
        let mut source_len = backing.as_ref().map_or(0, |p| p.len());
        let expected_idx_len = max_slots
            .checked_mul(8)
            .and_then(|len| len.checked_add(24))
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "cache index size overflow")
            })?;
        let idx_len = idx_file.metadata()?.len();
        let mut block_to_slot = HashMap::new();
        let mut lru = VecDeque::new();
        let mut free_slots = Vec::new();
        let mut loaded_valid = false;

        if idx_len == expected_idx_len as u64 {
            let mut raw_idx = vec![0u8; expected_idx_len];
            idx_file.seek(SeekFrom::Start(0))?;
            idx_file.read_exact(&mut raw_idx)?;
            let magic_ok = &raw_idx[0..8] == CACHE_IDX_MAGIC;
            let bsize = u32::from_le_bytes(raw_idx[8..12].try_into().unwrap()) as usize;
            let slots = u32::from_le_bytes(raw_idx[12..16].try_into().unwrap()) as usize;
            let total_len = u64::from_le_bytes(raw_idx[16..24].try_into().unwrap());
            if magic_ok
                && bsize == block_size
                && slots == max_slots
                && total_len != 0
                && backing.as_ref().is_none_or(|p| total_len == p.len())
            {
                source_len = total_len;
                loaded_valid = true;
                for (slot, chunk) in raw_idx[24..].as_chunks::<8>().0.iter().enumerate() {
                    let b = u64::from_le_bytes(*chunk);
                    if b == u64::MAX {
                        free_slots.push(slot);
                    } else if let std::collections::hash_map::Entry::Vacant(e) =
                        block_to_slot.entry(b)
                    {
                        e.insert(slot);
                        lru.push_back(b);
                    } else {
                        free_slots.push(slot);
                    }
                }
            }
        }

        if !loaded_valid {
            if offline_only {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "offline cache index is incompatible or corrupt",
                ));
            }
            idx_file.set_len(expected_idx_len as u64)?;
            let mut hdr = Vec::with_capacity(expected_idx_len);
            hdr.extend_from_slice(CACHE_IDX_MAGIC);
            hdr.extend_from_slice(&(block_size as u32).to_le_bytes());
            hdr.extend_from_slice(&(max_slots as u32).to_le_bytes());
            hdr.extend_from_slice(&source_len.to_le_bytes());
            for s in 0..max_slots {
                hdr.extend_from_slice(&u64::MAX.to_le_bytes());
                free_slots.push(max_slots - 1 - s);
            }
            idx_file.seek(SeekFrom::Start(0))?;
            idx_file.write_all(&hdr)?;
            idx_file.flush()?;
        }

        let mut caps = classify_local_path(&data_path.to_string_lossy(), source_len);
        caps.total_bytes = source_len;
        caps.is_remote =
            !offline_only && backing.as_ref().is_some_and(|p| p.capabilities().is_remote);
        let source_id = format!(
            "cached:{}",
            backing
                .as_ref()
                .map_or(sanitized.as_str(), |p| p.source_id())
        );
        Ok(Self {
            source_id,
            backing: if offline_only { None } else { backing },
            caps,
            block_size,
            max_slots,
            state: Mutex::new(BlockCacheState {
                block_to_slot,
                lru,
                free_slots,
                idx_file,
                data_file,
            }),
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
            bytes_served: AtomicU64::new(0),
        })
    }

    fn read_or_fill_block(
        &self,
        block_idx: u64,
        in_block: usize,
        dst: &mut [u8],
    ) -> io::Result<()> {
        let block_start = block_idx * self.block_size as u64;
        if block_start >= self.caps.total_bytes {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "block index past end of backing",
            ));
        }
        let valid_len = ((self.caps.total_bytes - block_start) as usize).min(self.block_size);

        {
            let mut guard = self
                .state
                .lock()
                .map_err(|_| io::Error::other("cache mutex poisoned"))?;
            if let Some(&slot) = guard.block_to_slot.get(&block_idx) {
                read_file_exact_at(
                    &guard.data_file,
                    ((self.max_slots) * self.block_size) as u64,
                    (slot * self.block_size + in_block) as u64,
                    dst,
                )?;
                touch_lru(&mut guard.lru, block_idx);
                self.cache_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
        }

        self.cache_misses.fetch_add(1, Ordering::Relaxed);
        let Some(backing) = &self.backing else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "offline fallback: block {block_idx} (offset {block_start}) is not cached locally"
                ),
            ));
        };

        let mut fetched = vec![0u8; valid_len];
        backing.read_at(block_start, &mut fetched)?;
        dst.copy_from_slice(&fetched[in_block..in_block + dst.len()]);

        let mut guard = self
            .state
            .lock()
            .map_err(|_| io::Error::other("cache mutex poisoned"))?;
        if let Some(&slot) = guard.block_to_slot.get(&block_idx) {
            touch_lru(&mut guard.lru, block_idx);
            let _ = slot;
            return Ok(());
        }

        let slot = if let Some(s) = guard.free_slots.pop() {
            s
        } else if let Some(victim_block) = guard.lru.pop_front() {
            guard.block_to_slot.remove(&victim_block).unwrap_or(0)
        } else {
            0
        };

        let slot_off = (slot * self.block_size) as u64;
        guard.data_file.seek(SeekFrom::Start(slot_off))?;
        guard.data_file.write_all(&fetched)?;
        if valid_len < self.block_size {
            let pad = vec![0u8; self.block_size - valid_len];
            guard.data_file.write_all(&pad)?;
        }

        guard.block_to_slot.insert(block_idx, slot);
        guard.lru.push_back(block_idx);

        let idx_slot_off = 24 + (slot as u64) * 8;
        guard.idx_file.seek(SeekFrom::Start(idx_slot_off))?;
        guard.idx_file.write_all(&block_idx.to_le_bytes())?;
        Ok(())
    }
}

impl StorageProvider for CachedRangeStorageProvider {
    fn source_id(&self) -> &str {
        &self.source_id
    }

    fn capabilities(&self) -> &StorageCapabilities {
        &self.caps
    }

    fn len(&self) -> u64 {
        self.caps.total_bytes
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "range overflow"))?;
        if end > self.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("cached read [{offset}..{end}) exceeds len {}", self.len()),
            ));
        }

        let mut cursor = offset;
        let mut written = 0usize;
        let bsz = self.block_size as u64;
        while written < dst.len() {
            let block_idx = cursor / bsz;
            let in_block = (cursor % bsz) as usize;
            let take = (self.block_size - in_block).min(dst.len() - written);
            self.read_or_fill_block(block_idx, in_block, &mut dst[written..written + take])?;
            written += take;
            cursor += take as u64;
        }
        self.bytes_served
            .fetch_add(dst.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    fn stats(&self) -> StorageIoStats {
        let hits = self.cache_hits.load(Ordering::Relaxed);
        let misses = self.cache_misses.load(Ordering::Relaxed);
        StorageIoStats {
            read_ops: hits + misses,
            bytes_read: self.bytes_served.load(Ordering::Relaxed),
            cache_hits: hits,
            cache_misses: misses,
        }
    }
}

/// Rank storage candidates by live-weight suitability, latency, and throughput.
pub fn rank_storage_targets(targets: &[StorageTarget]) -> Vec<StorageTarget> {
    let mut ranked = targets.to_vec();
    ranked.sort_by(|a, b| {
        let a_ok = is_live_friendly_target(a);
        let b_ok = is_live_friendly_target(b);
        b_ok.cmp(&a_ok)
            .then_with(|| a.is_removable_hint.cmp(&b.is_removable_hint))
            .then_with(|| b.available_kib.cmp(&a.available_kib))
    });
    ranked
}

fn is_live_friendly_target(t: &StorageTarget) -> bool {
    let fs = t.filesystem.to_ascii_lowercase();
    !t.is_removable_hint && !matches!(fs.as_str(), "vfat" | "exfat" | "fuse" | "fuseblk" | "msdos")
}

fn touch_lru(lru: &mut VecDeque<u64>, key: u64) {
    if let Some(pos) = lru.iter().position(|&k| k == key) {
        lru.remove(pos);
    }
    lru.push_back(key);
}

fn read_file_exact_at(file: &File, file_len: u64, offset: u64, dst: &mut [u8]) -> io::Result<()> {
    let end = offset
        .checked_add(dst.len() as u64)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "read offset overflow"))?;
    if end > file_len {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("read [{offset}..{end}) exceeds len {file_len}"),
        ));
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(dst, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < dst.len() {
            let n = file.seek_read(&mut dst[done..], offset + done as u64)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "unexpected EOF during Windows seek_read",
                ));
            }
            done += n;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, offset, dst);
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "positional file reads require Unix or Windows",
        ))
    }
}

fn normalize_mount_path(path: &str, case_insensitive: bool) -> String {
    let stripped = path.strip_prefix(r"\\?\").unwrap_or(path);
    let mut s = stripped.replace('\\', "/");
    if case_insensitive {
        s.make_ascii_lowercase();
    }
    s
}

fn best_matching_storage_target(
    path_str: &str,
    targets: Vec<pocketnpu_hw::storage::StorageTarget>,
    case_insensitive: bool,
) -> Option<pocketnpu_hw::storage::StorageTarget> {
    let norm_path = normalize_mount_path(path_str, case_insensitive);
    targets
        .into_iter()
        .filter_map(|t| {
            let norm_mount = normalize_mount_path(&t.mount_point, case_insensitive);
            if norm_mount.is_empty() {
                return None;
            }
            let matches = if norm_path == norm_mount {
                true
            } else if norm_mount.ends_with('/') {
                norm_path.starts_with(&norm_mount)
            } else {
                norm_path.starts_with(&norm_mount)
                    && norm_path.as_bytes().get(norm_mount.len()) == Some(&b'/')
            };
            matches.then_some((norm_mount.len(), t))
        })
        .max_by_key(|(len, _)| *len)
        .map(|(_, t)| t)
}

fn classify_local_path(path_str: &str, total_bytes: u64) -> StorageCapabilities {
    let targets = probe_storage_with_extra_paths(&[path_str]);
    let best = best_matching_storage_target(path_str, targets, cfg!(windows));

    if let Some(t) = best {
        let fs_lc = t.filesystem.to_ascii_lowercase();
        let fuse_or_vfat = matches!(
            fs_lc.as_str(),
            "vfat" | "exfat" | "msdos" | "fuse" | "fuseblk"
        );
        if t.is_removable_hint || (cfg!(target_os = "android") && fuse_or_vfat) {
            return StorageCapabilities {
                kind: StorageTier::ExternalRemovable,
                total_bytes,
                est_seq_mb_s: 45.0,
                est_rand_latency_us: 3_500.0,
                est_rand_iops: 600.0,
                energy_cost_score: 3,
                suitable_for_live_weights: false,
                supports_range_reads: true,
                is_remote: false,
                filesystem: Some(t.filesystem),
            };
        }
        return StorageCapabilities {
            kind: StorageTier::InternalFlash,
            total_bytes,
            est_seq_mb_s: if cfg!(target_os = "android") {
                480.0
            } else {
                2_500.0
            },
            est_rand_latency_us: if cfg!(target_os = "android") {
                180.0
            } else {
                40.0
            },
            est_rand_iops: if cfg!(target_os = "android") {
                18_000.0
            } else {
                150_000.0
            },
            energy_cost_score: 1,
            suitable_for_live_weights: true,
            supports_range_reads: true,
            is_remote: false,
            filesystem: Some(t.filesystem),
        };
    }

    StorageCapabilities {
        kind: StorageTier::InternalFlash,
        total_bytes,
        est_seq_mb_s: 500.0,
        est_rand_latency_us: 150.0,
        est_rand_iops: 20_000.0,
        energy_cost_score: 1,
        suitable_for_live_weights: true,
        supports_range_reads: true,
        is_remote: false,
        filesystem: None,
    }
}

fn redact_url(url: &str) -> String {
    match url.split_once('?') {
        Some((prefix, _)) => format!("{prefix}?<redacted>"),
        None => url.to_string(),
    }
}

struct ParsedHttpUrl {
    host_header: String,
    socket_addr: String,
    path_and_query: String,
}

fn parse_http_url(url: &str) -> io::Result<ParsedHttpUrl> {
    let rest = url.strip_prefix("http://").ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "only plain http:// uses built-in TCP client",
        )
    })?;
    let (authority, path_and_query) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if authority.is_empty() || authority.contains('@') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid HTTP authority",
        ));
    }
    let socket_addr = if authority.contains(':') {
        authority.to_string()
    } else {
        format!("{authority}:80")
    };
    Ok(ParsedHttpUrl {
        host_header: authority.to_string(),
        socket_addr,
        path_and_query: path_and_query.to_string(),
    })
}

fn connect_http_stream(
    parsed: &ParsedHttpUrl,
    config: &RemoteProviderConfig,
) -> io::Result<TcpStream> {
    let addr = parsed
        .socket_addr
        .to_socket_addrs()?
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "could not resolve HTTP host"))?;
    let timeout = config.connect_timeout.unwrap_or(Duration::from_secs(10));
    let stream = TcpStream::connect_timeout(&addr, timeout)?;
    stream.set_read_timeout(Some(config.read_timeout.unwrap_or(Duration::from_secs(20))))?;
    stream.set_write_timeout(Some(Duration::from_secs(10)))?;
    Ok(stream)
}

fn read_http_response(
    stream: &mut TcpStream,
) -> io::Result<(u16, HashMap<String, String>, Vec<u8>)> {
    let mut raw = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end;
    loop {
        let n = stream.read(&mut tmp)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "connection closed before HTTP headers completed",
            ));
        }
        raw.extend_from_slice(&tmp[..n]);
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
        if raw.len() > 64 * 1024 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "HTTP response headers exceeded 64 KiB",
            ));
        }
    }

    let hdr_str = String::from_utf8_lossy(&raw[..header_end]);
    let mut lines = hdr_str.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid HTTP status line"))?;

    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    let body_prefix = raw[header_end..].to_vec();
    Ok((status_code, headers, body_prefix))
}

fn send_http_request(
    parsed: &ParsedHttpUrl,
    method: &str,
    range: Option<(u64, u64)>,
    config: &RemoteProviderConfig,
) -> io::Result<(u16, HashMap<String, String>, Vec<u8>)> {
    let mut stream = connect_http_stream(parsed, config)?;
    let mut req = format!(
        "{method} {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nAccept-Encoding: identity\r\n",
        parsed.path_and_query, parsed.host_header
    );
    if let Some((start, end_incl)) = range {
        req.push_str(&format!("Range: bytes={start}-{end_incl}\r\n"));
    }
    if let Some(ref tok) = config.bearer_token {
        req.push_str(&format!("Authorization: Bearer {tok}\r\n"));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes())?;
    stream.flush()?;

    let (status, headers, mut body) = read_http_response(&mut stream)?;
    if method != "HEAD" {
        if let Some(cl) = headers
            .get("content-length")
            .and_then(|v| v.parse::<usize>().ok())
        {
            while body.len() < cl {
                let mut buf = vec![0u8; (cl - body.len()).min(65_536)];
                let n = stream.read(&mut buf)?;
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "truncated HTTP response body",
                    ));
                }
                body.extend_from_slice(&buf[..n]);
            }
            body.truncate(cl);
        } else {
            stream.read_to_end(&mut body)?;
        }
    }
    Ok((status, headers, body))
}

fn map_http_status_error(status: u16) -> io::Error {
    match status {
        401 | 403 => io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("HTTP {status} unauthorized"),
        ),
        404 => io::Error::new(io::ErrorKind::NotFound, "HTTP 404 resource not found"),
        other => io::Error::other(format!("HTTP error status {other}")),
    }
}

fn http_plain_probe_length(url: &str, config: &RemoteProviderConfig) -> io::Result<u64> {
    let parsed = parse_http_url(url)?;
    let (status, headers, _) = send_http_request(&parsed, "HEAD", None, config)?;
    if (200..300).contains(&status) {
        if let Some(len) = headers
            .get("content-length")
            .and_then(|s| s.parse::<u64>().ok())
        {
            return Ok(len);
        }
    }
    let (status2, headers2, _) = send_http_request(&parsed, "GET", Some((0, 0)), config)?;
    if status2 == 206 {
        if let Some(cr) = headers2.get("content-range") {
            if let Some((_, total)) = cr.split_once('/') {
                if let Ok(len) = total.trim().parse::<u64>() {
                    return Ok(len);
                }
            }
        }
    }
    Err(map_http_status_error(status2))
}

fn http_plain_fetch_range(
    url: &str,
    config: &RemoteProviderConfig,
    offset: u64,
    dst: &mut [u8],
) -> io::Result<()> {
    let parsed = parse_http_url(url)?;
    let end_incl = offset + (dst.len() as u64) - 1;
    let (status, _headers, body) =
        send_http_request(&parsed, "GET", Some((offset, end_incl)), config)?;
    if status != 206 {
        if status == 200 && offset == 0 && body.len() >= dst.len() {
            dst.copy_from_slice(&body[..dst.len()]);
            return Ok(());
        }
        return Err(map_http_status_error(status));
    }
    if body.len() != dst.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("HTTP 206 returned {} B, expected {}", body.len(), dst.len()),
        ));
    }
    dst.copy_from_slice(&body);
    Ok(())
}

fn probe_https_with_curl_if_available(url: &str, bearer: Option<&str>) -> io::Result<u64> {
    use std::process::{Command, Stdio};
    let mut cmd = Command::new("curl");
    cmd.args([
        "-sSLI",
        "-f",
        "--connect-timeout",
        "10",
        "--config",
        "-",
        url,
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| {
        io::Error::new(
            io::ErrorKind::Unsupported,
            format!("HTTPS requires either a RemoteRangeTransport implementation or curl: {e}"),
        )
    })?;
    if let (Some(tok), Some(mut stdin)) = (bearer, child.stdin.take()) {
        // Write bearer header via stdin config so token never appears in process argv.
        writeln!(stdin, "header = \"Authorization: Bearer {tok}\"")?;
    }
    let out = child.wait_with_output()?;
    if !out.status.success() {
        return Err(io::Error::other(format!(
            "HTTPS HEAD probe failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut last_cl = None;
    for line in text.lines() {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                if let Ok(n) = v.trim().parse::<u64>() {
                    last_cl = Some(n);
                }
            }
        }
    }
    last_cl.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "remote HTTPS server did not return Content-Length",
        )
    })
}

fn fetch_https_with_curl_if_available(
    url: &str,
    bearer: Option<&str>,
    offset: u64,
    dst: &mut [u8],
) -> io::Result<()> {
    use std::process::{Command, Stdio};
    let end_incl = offset + (dst.len() as u64) - 1;
    let range_spec = format!("{offset}-{end_incl}");
    let mut cmd = Command::new("curl");
    cmd.args([
        "-sSL",
        "-f",
        "--connect-timeout",
        "10",
        "--range",
        &range_spec,
        "--config",
        "-",
        url,
    ])
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| {
        io::Error::new(
            io::ErrorKind::Unsupported,
            format!("HTTPS requires a RemoteRangeTransport implementation or curl: {e}"),
        )
    })?;
    if let (Some(tok), Some(mut stdin)) = (bearer, child.stdin.take()) {
        writeln!(stdin, "header = \"Authorization: Bearer {tok}\"")?;
    }
    let out = child.wait_with_output()?;
    if !out.status.success() {
        return Err(io::Error::other(format!(
            "HTTPS range GET failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )));
    }
    if out.stdout.len() != dst.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!(
                "HTTPS range read returned {} B, expected {}",
                out.stdout.len(),
                dst.len()
            ),
        ));
    }
    dst.copy_from_slice(&out.stdout);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    // The fixture must receive a complete HEAD or range request before
    // replying. TCP reads can split even the four-byte header terminator.
    fn read_fixture_header(mut reader: impl Read) -> io::Result<String> {
        let mut buf = Vec::with_capacity(1024);
        let mut tmp = [0u8; 1024];
        const MAX: usize = 8192;
        loop {
            let limit = tmp.len().min(MAX - buf.len());
            let n = match reader.read(&mut tmp[..limit]) {
                Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            let start = buf.len().saturating_sub(3);
            buf.extend_from_slice(&tmp[..n]);
            if let Some(end) = buf[start..].windows(4).position(|w| w == b"\r\n\r\n") {
                buf.truncate(start + end + 4);
                return String::from_utf8(buf).map_err(|_| io::ErrorKind::InvalidData.into());
            }
            if buf.len() == MAX {
                return Err(io::ErrorKind::InvalidData.into());
            }
        }
    }

    #[test]
    fn range_fixture_accepts_split_headers_and_rejects_partial_requests() {
        let get = "GET /model HTTP/1.1\r\nHost: localhost\r\nRange: bytes=0-4095\r\n\r\n";
        for req in ["HEAD /model HTTP/1.1\r\nHost: localhost\r\n\r\n", get] {
            for i in 1..req.len() {
                let (a, b) = req.as_bytes().split_at(i);
                assert_eq!(read_fixture_header(a.chain(b)).unwrap(), req);
            }
            assert_eq!(
                read_fixture_header(&req.as_bytes()[..req.len() - 1])
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::UnexpectedEof
            );
        }
        assert_eq!(
            read_fixture_header(&[b'x'; 8192][..]).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn http_range_provider_and_persistent_block_cache_resume_cleanly() {
        let payload: Vec<u8> = (0..16_384).map(|i| ((i * 13 + 7) & 0xff) as u8).collect();
        let payload_arc = Arc::new(payload.clone());

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_srv = stop.clone();

        let server_thread = std::thread::spawn(move || {
            listener
                .set_nonblocking(true)
                .expect("configure test listener");
            while !stop_srv.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut sock, _)) => {
                        // Windows can inherit the listener's nonblocking mode.
                        sock.set_nonblocking(false).expect("blocking test client");
                        sock.set_read_timeout(Some(Duration::from_secs(2)))
                            .expect("request timeout");
                        let data = payload_arc.clone();
                        let req = read_fixture_header(&mut sock).expect("complete test request");
                        let first_line = req.lines().next().unwrap_or("");
                        let is_head = first_line.starts_with("HEAD ");
                        let range_hdr = req.lines().find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.trim()
                                .eq_ignore_ascii_case("range")
                                .then(|| v.trim().to_string())
                        });
                        if let Some(r) =
                            range_hdr.and_then(|s| s.strip_prefix("bytes=").map(str::to_string))
                        {
                            let (a, b) = r.split_once('-').unwrap();
                            let start: usize = a.parse().unwrap();
                            let end: usize = b.parse().unwrap();
                            let slice = &data[start..=end];
                            let hdr = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                data.len(),
                                slice.len()
                            );
                            let _ = sock.write_all(hdr.as_bytes());
                            if !is_head {
                                let _ = sock.write_all(slice);
                            }
                        } else {
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                                data.len()
                            );
                            let _ = sock.write_all(hdr.as_bytes());
                            if !is_head {
                                let _ = sock.write_all(&data);
                            }
                        }
                    }
                    Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => panic!("accept range request: {e}"),
                }
            }
        });

        let url = format!("http://127.0.0.1:{port}/model.gguf");
        let http = Arc::new(
            HttpRangeStorageProvider::connect(
                &url,
                RemoteProviderConfig {
                    max_retries: 2,
                    ..Default::default()
                },
            )
            .expect("connect HTTP provider"),
        );
        assert_eq!(http.len(), payload.len() as u64);

        let cache_dir =
            std::env::temp_dir().join(format!("pnpu_cache_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&cache_dir);
        {
            let cached = CachedRangeStorageProvider::open(
                http.clone(),
                &cache_dir,
                "test_model",
                4096,
                16_384,
                false,
            )
            .expect("open cache");
            let mut slice = vec![0u8; 512];
            cached.read_at(3900, &mut slice).unwrap();
            assert_eq!(slice, &payload[3900..4412]);
            let st = cached.stats();
            assert_eq!(st.cache_misses, 2); // spanned blocks 0 and 1
        }

        // Reopen with offline_only = true: cached blocks 0 & 1 serve offline with 0 network reads!
        stop.store(true, Ordering::Relaxed);
        server_thread.join().expect("range fixture failed");

        let offline = CachedRangeStorageProvider::open(
            http.clone(),
            &cache_dir,
            "test_model",
            4096,
            16_384,
            true,
        )
        .expect("reopen offline cache");
        let mut again = vec![0u8; 512];
        offline.read_at(3900, &mut again).unwrap();
        assert_eq!(again, &payload[3900..4412]);
        assert_eq!(offline.stats().cache_hits, 2);

        // A cold process with no backing provider can serve arbitrary subranges.
        let cold = CachedRangeStorageProvider::open_offline(&cache_dir, "test_model", 4096, 16_384)
            .unwrap();
        let mut slice = [0; 15];
        cold.read_at(4090, &mut slice).unwrap();
        assert_eq!(slice, payload[4090..4105]);
        assert!(cold.read_at(12000, &mut slice).is_err());
        assert!(
            CachedRangeStorageProvider::open_offline(&cache_dir, "test_model", 4096, 8192).is_err()
        );
        drop(cold);
        let mut uncached = vec![0u8; 64];
        assert!(offline.read_at(12_000, &mut uncached).is_err());

        let _ = fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn provider_reader_streams_and_seeks_across_in_memory_provider() {
        let data: Vec<u8> = (0..1024u32).map(|i| (i % 251) as u8).collect();
        let mem: Arc<dyn StorageProvider> =
            Arc::new(InMemoryStorageProvider::new("mem", data.clone()));
        let mut r = ProviderReader::new(mem, 0);
        let mut head = [0u8; 16];
        r.read_exact(&mut head).unwrap();
        assert_eq!(&head, &data[0..16]);
        assert_eq!(r.seek(SeekFrom::Start(500)).unwrap(), 500);
        let mut mid = [0u8; 32];
        r.read_exact(&mut mid).unwrap();
        assert_eq!(&mid, &data[500..532]);
    }

    #[test]
    fn matches_exact_drive_and_mount_prefix_not_first_equal_length() {
        use pocketnpu_hw::storage::StorageTarget;
        let targets = vec![
            StorageTarget {
                path: "C:\\".into(),
                filesystem: "ntfs/fixed".into(),
                total_kib: 100,
                available_kib: 50,
                mount_point: "C:\\".into(),
                is_removable_hint: false,
            },
            StorageTarget {
                path: "D:\\".into(),
                filesystem: "removable".into(),
                total_kib: 100,
                available_kib: 50,
                mount_point: "D:\\".into(),
                is_removable_hint: true,
            },
        ];
        let hit = best_matching_storage_target(r"\\?\d:\QWEN 4\model.gguf", targets.clone(), true)
            .expect("must match D:\\");
        assert_eq!(hit.mount_point, "D:\\");
        assert!(hit.is_removable_hint);

        let unix_targets = vec![
            StorageTarget {
                path: "/".into(),
                filesystem: "ext4".into(),
                total_kib: 100,
                available_kib: 50,
                mount_point: "/".into(),
                is_removable_hint: false,
            },
            StorageTarget {
                path: "/mnt/media_rw/usb".into(),
                filesystem: "exfat".into(),
                total_kib: 100,
                available_kib: 50,
                mount_point: "/mnt/media_rw/usb".into(),
                is_removable_hint: true,
            },
        ];
        let u = best_matching_storage_target(
            "/mnt/media_rw/usb/qwen4.gguf",
            unix_targets.clone(),
            false,
        )
        .expect("must match usb mount");
        assert_eq!(u.mount_point, "/mnt/media_rw/usb");
        let no_false_prefix =
            best_matching_storage_target("/mnt/media_rw/usb2/qwen4.gguf", unix_targets, false)
                .expect("must fall back to /");
        assert_eq!(no_false_prefix.mount_point, "/");
    }
}
