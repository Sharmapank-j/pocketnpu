//! Multi-Component GGUF Bundle Manager and Model Compatibility Validator.
//!
//! Replaces single-file-only model discovery with metadata-driven classification,
//! shard assembly, cross-component compatibility checks, and storage-tier auditing
//! across local filesystems, Android SAF file descriptors, removable media, and HTTP ranges.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::{self, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Serialize;

use crate::gguf::{
    parse_gguf_reader, parse_gguf_tokenizer_reader, validate_tensor_bounds, GgufComponentKind,
    GgufError, GgufModelMeta, GgufTokenizerData,
};
use crate::quant::QuantType;
use crate::storage_provider::{
    CachedRangeStorageProvider, HttpRangeStorageProvider, LocalFileStorageProvider, ProviderReader,
    RemoteProviderConfig, RemoteRangeTransport, StorageCapabilities, StorageProvider,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum BundleComponentRole {
    MainPrimary,
    SplitShard { shard_no: u32, shard_count: u32 },
    EngramPleTable,
    MultimodalProjector,
    ExternalMtpHead,
    Adapter,
}

impl BundleComponentRole {
    pub fn label(&self) -> String {
        match self {
            Self::MainPrimary => "main_primary".to_string(),
            Self::SplitShard {
                shard_no,
                shard_count,
            } => format!("split_shard_{}_of_{}", shard_no + 1, shard_count),
            Self::EngramPleTable => "engram_ple_table".to_string(),
            Self::MultimodalProjector => "mmproj".to_string(),
            Self::ExternalMtpHead => "mtp_head".to_string(),
            Self::Adapter => "adapter".to_string(),
        }
    }
}

#[derive(Debug)]
pub enum BundleError {
    Io(io::Error),
    Gguf(GgufError),
    MissingPrimaryModel(String),
    IncompleteSplitShards {
        expected: u32,
        missing: Vec<u32>,
    },
    IncompatibleComponent {
        component: String,
        reason: String,
    },
    TensorNotFound(String),
    InvalidTensorBuffer {
        tensor: String,
        expected: usize,
        actual: usize,
    },
}

impl From<io::Error> for BundleError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<GgufError> for BundleError {
    fn from(e: GgufError) -> Self {
        Self::Gguf(e)
    }
}

impl fmt::Display for BundleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "bundle I/O error: {e}"),
            Self::Gguf(e) => write!(f, "bundle GGUF error: {e}"),
            Self::MissingPrimaryModel(msg) => write!(f, "missing primary LLM component: {msg}"),
            Self::IncompleteSplitShards { expected, missing } => write!(
                f,
                "incomplete {expected}-shard GGUF model: missing 0-based shards {missing:?}"
            ),
            Self::IncompatibleComponent { component, reason } => {
                write!(f, "incompatible component '{component}': {reason}")
            }
            Self::TensorNotFound(name) => write!(f, "tensor '{name}' not found in bundle"),
            Self::InvalidTensorBuffer {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "tensor '{tensor}' buffer size mismatch: expected {expected} B, got {actual} B"
            ),
        }
    }
}

impl std::error::Error for BundleError {}

/// Single validated file/FD/remote object inside a discovered model bundle.
#[derive(Clone)]
pub struct BundleComponent {
    pub role: BundleComponentRole,
    pub source_id: String,
    pub provider: Arc<dyn StorageProvider>,
    pub meta: GgufModelMeta,
    pub is_lazy_optional: bool,
    pub discovery_note: String,
}

/// Exact cross-shard byte offset locator for any weight tensor in the bundle.
#[derive(Clone)]
pub struct TensorLocation {
    pub component_idx: usize,
    pub provider: Arc<dyn StorageProvider>,
    pub abs_offset: u64,
    pub byte_size: u64,
    pub quant_type: QuantType,
    pub dims: Vec<u64>,
    pub numel: u64,
}

/// Caller inputs describing local files, directories, split shards, Android FDs, or URLs.
#[derive(Clone)]
pub struct BundleInputSpec {
    pub model_inputs: Vec<String>,
    pub mmproj_input: Option<String>,
    pub mtp_input: Option<String>,
    pub ple_input: Option<String>,
    pub extra_search_dirs: Vec<String>,
    pub extra_providers: Vec<Arc<dyn StorageProvider>>,
    #[cfg(unix)]
    pub unix_fds: Vec<(String, std::os::unix::io::RawFd)>,
    pub discover_siblings: bool,
    pub allow_missing_ple_shard: bool,
    pub remote_config: RemoteProviderConfig,
    pub cache_dir: Option<PathBuf>,
    pub cache_budget_bytes: u64,
    pub offline_only: bool,
    pub remote_transport: Option<Arc<dyn RemoteRangeTransport>>,
}

impl Default for BundleInputSpec {
    fn default() -> Self {
        Self {
            model_inputs: Vec::new(),
            mmproj_input: None,
            mtp_input: None,
            ple_input: None,
            extra_search_dirs: Vec::new(),
            extra_providers: Vec::new(),
            #[cfg(unix)]
            unix_fds: Vec::new(),
            discover_siblings: true,
            allow_missing_ple_shard: true,
            remote_config: RemoteProviderConfig::default(),
            cache_dir: None,
            cache_budget_bytes: 512 * 1024 * 1024,
            offline_only: false,
            remote_transport: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BundleComponentSummary {
    pub role: String,
    pub source_id: String,
    pub arch: String,
    pub component_kind: String,
    pub tensor_count: usize,
    pub file_bytes: u64,
    pub exact_weights_bytes: Option<u64>,
    pub storage: StorageCapabilities,
    pub is_lazy_optional: bool,
    pub discovery_note: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct BundleReport {
    pub primary_arch: String,
    pub model_name: Option<String>,
    pub total_tensors_indexed: usize,
    pub total_weight_bytes: u64,
    pub is_sharded: bool,
    pub split_count: u32,
    pub has_ple_table: bool,
    pub has_mmproj: bool,
    pub has_embedded_mtp: bool,
    pub has_external_mtp: bool,
    pub redundant_external_mtp: bool,
    pub live_streaming_warnings: Vec<String>,
    pub components: Vec<BundleComponentSummary>,
}

/// Complete validated multi-component GGUF bundle with unified cross-shard tensor index.
pub struct ModelBundle {
    pub components: Vec<BundleComponent>,
    pub primary_idx: usize,
    pub shard_indices: Vec<usize>,
    pub ple_idx: Option<usize>,
    pub mmproj_idx: Option<usize>,
    pub mtp_idx: Option<usize>,
    pub has_embedded_mtp: bool,
    pub redundant_external_mtp: bool,
    pub warnings: Vec<String>,
    tensor_index: BTreeMap<String, TensorLocation>,
}

struct ParsedCandidate {
    source_id: String,
    provider: Arc<dyn StorageProvider>,
    meta: GgufModelMeta,
    explicit_hint: Option<BundleComponentRole>,
    note: String,
}

impl ModelBundle {
    /// Discover, classify, pair, and strictly validate all GGUF components for `spec`.
    pub fn discover_and_validate(spec: &BundleInputSpec) -> Result<Self, BundleError> {
        let mut seen_ids = BTreeSet::new();
        let mut candidates: Vec<ParsedCandidate> = Vec::new();
        let mut search_dirs: Vec<PathBuf> =
            spec.extra_search_dirs.iter().map(PathBuf::from).collect();

        for input in &spec.model_inputs {
            let p = Path::new(input);
            if p.is_dir() {
                if !search_dirs.contains(&p.to_path_buf()) {
                    search_dirs.push(p.to_path_buf());
                }
                for found in scan_gguf_paths_in_dir(p) {
                    push_local_candidate(&found, None, "dir_scan", &mut seen_ids, &mut candidates)?;
                }
                continue;
            }
            if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
                if !search_dirs.contains(&parent.to_path_buf()) {
                    search_dirs.push(parent.to_path_buf());
                }
            }
            let prov = open_provider_for_spec(input, spec)?;
            parse_and_push_candidate(prov, None, "explicit_model", &mut seen_ids, &mut candidates)?;
        }

        #[cfg(unix)]
        for (label, raw_fd) in &spec.unix_fds {
            let prov: Arc<dyn StorageProvider> = Arc::new(
                crate::storage_provider::UnixFdStorageProvider::from_raw_fd(label, *raw_fd)?,
            );
            parse_and_push_candidate(prov, None, "android_saf_fd", &mut seen_ids, &mut candidates)?;
        }

        for extra_prov in &spec.extra_providers {
            if spec.offline_only && extra_prov.capabilities().is_remote {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "offline mode cannot use a live remote provider",
                )
                .into());
            }
            parse_and_push_candidate(
                extra_prov.clone(),
                None,
                "explicit_provider",
                &mut seen_ids,
                &mut candidates,
            )?;
        }

        if let Some(ref mm) = spec.mmproj_input {
            let prov = open_provider_for_spec(mm, spec)?;
            parse_and_push_candidate(
                prov,
                Some(BundleComponentRole::MultimodalProjector),
                "explicit_mmproj",
                &mut seen_ids,
                &mut candidates,
            )?;
        }
        if let Some(ref mtp) = spec.mtp_input {
            let prov = open_provider_for_spec(mtp, spec)?;
            parse_and_push_candidate(
                prov,
                Some(BundleComponentRole::ExternalMtpHead),
                "explicit_mtp",
                &mut seen_ids,
                &mut candidates,
            )?;
        }
        if let Some(ref ple) = spec.ple_input {
            let prov = open_provider_for_spec(ple, spec)?;
            parse_and_push_candidate(
                prov,
                Some(BundleComponentRole::EngramPleTable),
                "explicit_ple",
                &mut seen_ids,
                &mut candidates,
            )?;
        }

        if spec.discover_siblings {
            for dir in &search_dirs {
                for found in scan_gguf_paths_in_dir(dir) {
                    let id = found.to_string_lossy().into_owned();
                    if seen_ids.contains(&id) {
                        continue;
                    }
                    // Header-only classification: ignore malformed/unrelated sibling files quietly.
                    if let Ok(prov) = LocalFileStorageProvider::open(&found) {
                        let prov: Arc<dyn StorageProvider> = Arc::new(prov);
                        if let Ok(meta) = parse_provider_gguf(&prov) {
                            let kind = meta.component_kind();
                            let matches_known = !candidates.is_empty()
                                && candidates
                                    .iter()
                                    .any(|c| headers_belong_together(&c.meta, &meta, kind));
                            if matches_known {
                                seen_ids.insert(id.clone());
                                candidates.push(ParsedCandidate {
                                    source_id: id,
                                    provider: prov,
                                    meta,
                                    explicit_hint: None,
                                    note: "auto_discovered".to_string(),
                                });
                            }
                        }
                    }
                }
            }
        }

        assemble_and_validate(candidates, spec)
    }

    /// Look up a tensor anywhere across the main model shards and PLE table.
    pub fn tensor(&self, name: &str) -> Option<&TensorLocation> {
        self.tensor_index.get(name)
    }

    pub fn tensor_count(&self) -> usize {
        self.tensor_index.len()
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensor_index.keys().map(String::as_str)
    }

    pub fn primary(&self) -> &BundleComponent {
        &self.components[self.primary_idx]
    }

    pub fn mmproj(&self) -> Option<&BundleComponent> {
        self.mmproj_idx.map(|i| &self.components[i])
    }

    pub fn mtp(&self) -> Option<&BundleComponent> {
        self.mtp_idx.map(|i| &self.components[i])
    }

    pub fn ple(&self) -> Option<&BundleComponent> {
        self.ple_idx.map(|i| &self.components[i])
    }

    /// Build a standalone single-component bundle view indexing every tensor in `comp_idx`.
    /// Used to stream auxiliary components (`mmproj`, external `mtp`) via the shared
    /// `BundleWeight` / `ExpertCachePool` paths without colliding with trunk tensor names.
    pub fn component_bundle_view(&self, comp_idx: usize) -> Result<Arc<ModelBundle>, BundleError> {
        let comp =
            self.components
                .get(comp_idx)
                .ok_or_else(|| BundleError::IncompatibleComponent {
                    component: format!("component[{comp_idx}]"),
                    reason: "component index out of bounds".into(),
                })?;
        Self::from_single_component(comp.clone())
    }

    /// Wrap a single `BundleComponent` into a standalone `ModelBundle` indexing all of its tensors.
    pub fn from_single_component(comp: BundleComponent) -> Result<Arc<ModelBundle>, BundleError> {
        let mut tensor_index = BTreeMap::new();
        insert_component_tensors(&comp, 0, &mut tensor_index)?;
        Ok(Arc::new(ModelBundle {
            components: vec![comp],
            primary_idx: 0,
            shard_indices: vec![0],
            ple_idx: None,
            mmproj_idx: None,
            mtp_idx: None,
            has_embedded_mtp: false,
            redundant_external_mtp: false,
            warnings: Vec::new(),
            tensor_index,
        }))
    }

    /// Read an entire tensor directly from its backing shard/PLE file via `StorageProvider::read_at`.
    pub fn read_tensor_bytes(&self, name: &str, dst: &mut [u8]) -> Result<(), BundleError> {
        let loc = self
            .tensor(name)
            .ok_or_else(|| BundleError::TensorNotFound(name.to_string()))?;
        let expected =
            usize::try_from(loc.byte_size).map_err(|_| BundleError::IncompatibleComponent {
                component: name.to_string(),
                reason: "tensor byte size exceeds host address space".into(),
            })?;
        if dst.len() != expected {
            return Err(BundleError::InvalidTensorBuffer {
                tensor: name.to_string(),
                expected,
                actual: dst.len(),
            });
        }
        loc.provider.read_at(loc.abs_offset, dst)?;
        Ok(())
    }

    /// Allocate and read one tensor by name from the unified cross-shard index.
    pub fn read_tensor_alloc(&self, name: &str) -> Result<Vec<u8>, BundleError> {
        let loc = self
            .tensor(name)
            .ok_or_else(|| BundleError::TensorNotFound(name.to_string()))?;
        let expected =
            usize::try_from(loc.byte_size).map_err(|_| BundleError::IncompatibleComponent {
                component: name.to_string(),
                reason: "tensor byte size exceeds host address space".into(),
            })?;
        let mut out = vec![0u8; expected];
        loc.provider.read_at(loc.abs_offset, &mut out)?;
        Ok(out)
    }

    /// Read one exact byte subslice `[rel_byte_offset..rel_byte_offset + dst.len()]` inside a tensor
    /// (enables row-level `per_layer_token_embd` or single-expert streaming without full-tensor alloc).
    pub fn read_tensor_slice(
        &self,
        name: &str,
        rel_byte_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), BundleError> {
        let loc = self
            .tensor(name)
            .ok_or_else(|| BundleError::TensorNotFound(name.to_string()))?;
        let end = rel_byte_offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| BundleError::IncompatibleComponent {
                component: name.to_string(),
                reason: "subslice offset overflow".into(),
            })?;
        if end > loc.byte_size {
            return Err(BundleError::IncompatibleComponent {
                component: name.to_string(),
                reason: format!("subslice end {end} exceeds tensor size {}", loc.byte_size),
            });
        }
        loc.provider
            .read_at(loc.abs_offset.saturating_add(rel_byte_offset), dst)?;
        Ok(())
    }

    /// Stream tokenizer KV metadata directly from the primary shard without `mmap`.
    pub fn tokenizer_data(&self) -> Result<GgufTokenizerData, BundleError> {
        let mut br = BufReader::with_capacity(
            128 * 1024,
            ProviderReader::new(self.primary().provider.clone(), 0),
        );
        Ok(parse_gguf_tokenizer_reader(&mut br)?)
    }

    pub fn summary_report(&self) -> BundleReport {
        let primary = self.primary();
        let total_weight_bytes: u64 = self.tensor_index.values().map(|l| l.byte_size).sum();
        let split_count = primary.meta.split_count.unwrap_or(1);
        let components = self
            .components
            .iter()
            .map(|c| BundleComponentSummary {
                role: c.role.label(),
                source_id: c.source_id.clone(),
                arch: c.meta.arch.clone(),
                component_kind: c.meta.component_kind().as_str().to_string(),
                tensor_count: c.meta.tensors.len(),
                file_bytes: c.provider.len(),
                exact_weights_bytes: c.meta.exact_weights_bytes,
                storage: c.provider.capabilities().clone(),
                is_lazy_optional: c.is_lazy_optional,
                discovery_note: c.discovery_note.clone(),
            })
            .collect();

        BundleReport {
            primary_arch: primary.meta.arch.clone(),
            model_name: primary.meta.model_name.clone(),
            total_tensors_indexed: self.tensor_index.len(),
            total_weight_bytes,
            is_sharded: self.shard_indices.len() > 1 || split_count > 1,
            split_count,
            has_ple_table: self.ple_idx.is_some()
                || self
                    .tensor_index
                    .contains_key("per_layer_token_embd.weight"),
            has_mmproj: self.mmproj_idx.is_some(),
            has_embedded_mtp: self.has_embedded_mtp,
            has_external_mtp: self.mtp_idx.is_some(),
            redundant_external_mtp: self.redundant_external_mtp,
            live_streaming_warnings: self.warnings.clone(),
            components,
        }
    }
}

fn open_provider_for_spec(
    input: &str,
    spec: &BundleInputSpec,
) -> Result<Arc<dyn StorageProvider>, BundleError> {
    if input.starts_with("http://") || input.starts_with("https://") {
        let key = format!("remote_{:016x}", crate::pack::fnv1a_64(input.as_bytes()));
        if spec.offline_only {
            let cache_dir = spec.cache_dir.as_ref().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    "offline remote model requires a local block cache",
                )
            })?;
            return Ok(Arc::new(CachedRangeStorageProvider::open_offline(
                cache_dir,
                &key,
                1024 * 1024,
                spec.cache_budget_bytes,
            )?));
        }
        let remote: Arc<dyn StorageProvider> =
            Arc::new(HttpRangeStorageProvider::connect_with_transport(
                input,
                spec.remote_config.clone(),
                spec.remote_transport.clone(),
            )?);
        if let Some(ref cache_dir) = spec.cache_dir {
            let cached = CachedRangeStorageProvider::open(
                remote,
                cache_dir,
                &key,
                1024 * 1024,
                spec.cache_budget_bytes,
                spec.offline_only,
            )?;
            return Ok(Arc::new(cached));
        }
        return Ok(remote);
    }

    let local = Arc::new(LocalFileStorageProvider::open(input)?);
    if !local.capabilities().suitable_for_live_weights {
        if let Some(ref cache_dir) = spec.cache_dir {
            let key = format!("ext_{:016x}", crate::pack::fnv1a_64(input.as_bytes()));
            let cached = CachedRangeStorageProvider::open(
                local,
                cache_dir,
                &key,
                256 * 1024,
                spec.cache_budget_bytes,
                false,
            )?;
            return Ok(Arc::new(cached));
        }
    }
    Ok(local)
}

fn scan_gguf_paths_in_dir(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let dirs_to_scan = [dir.to_path_buf(), dir.join("engram")];
    for d in &dirs_to_scan {
        if let Ok(rd) = fs::read_dir(d) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_file() {
                    let ext = p
                        .extension()
                        .and_then(|e| e.to_str())
                        .map(|s| s.to_ascii_lowercase());
                    if matches!(ext.as_deref(), Some("gguf") | Some("gguf_file")) {
                        found.push(p);
                    }
                }
            }
        }
    }
    found.sort();
    found
}

fn parse_provider_gguf(prov: &Arc<dyn StorageProvider>) -> Result<GgufModelMeta, BundleError> {
    let cap = if prov.capabilities().is_remote {
        1024 * 1024
    } else {
        64 * 1024
    };
    let mut br = BufReader::with_capacity(cap, ProviderReader::new(prov.clone(), 0));
    let meta = parse_gguf_reader(&mut br)?;
    validate_tensor_bounds(&meta, prov.len())?;
    Ok(meta)
}

fn push_local_candidate(
    path: &Path,
    hint: Option<BundleComponentRole>,
    note: &str,
    seen_ids: &mut BTreeSet<String>,
    out: &mut Vec<ParsedCandidate>,
) -> Result<(), BundleError> {
    let prov: Arc<dyn StorageProvider> = Arc::new(LocalFileStorageProvider::open(path)?);
    parse_and_push_candidate(prov, hint, note, seen_ids, out)
}

fn parse_and_push_candidate(
    provider: Arc<dyn StorageProvider>,
    explicit_hint: Option<BundleComponentRole>,
    note: &str,
    seen_ids: &mut BTreeSet<String>,
    out: &mut Vec<ParsedCandidate>,
) -> Result<(), BundleError> {
    let id = provider.source_id().to_string();
    if !seen_ids.insert(id.clone()) {
        return Ok(());
    }
    let meta = parse_provider_gguf(&provider)?;
    out.push(ParsedCandidate {
        source_id: id,
        provider,
        meta,
        explicit_hint,
        note: note.to_string(),
    });
    Ok(())
}

fn headers_belong_together(
    base: &GgufModelMeta,
    other: &GgufModelMeta,
    kind: GgufComponentKind,
) -> bool {
    match kind {
        GgufComponentKind::MultimodalProjector => match (base.embed_dim, other.clip_projection_dim)
        {
            (Some(e), Some(p)) => e == p,
            _ => match (&base.model_name, &other.model_name) {
                (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
                _ => true,
            },
        },
        GgufComponentKind::EngramPleTable => {
            if let Some(pe) = other.tensors.first() {
                if pe.dims.len() >= 2 {
                    if let Some(dim) = base.ple_embed_dim {
                        if pe.dims[0] as usize != dim {
                            return false;
                        }
                    }
                    if !base.ple_head_vocab_sizes.is_empty() {
                        let sum: u64 = base.ple_head_vocab_sizes.iter().sum();
                        if pe.dims[1] < sum {
                            return false;
                        }
                    }
                }
            }
            other.arch.is_empty()
                || other.arch.eq_ignore_ascii_case(&base.arch)
                || other.arch.eq_ignore_ascii_case("engram")
        }
        GgufComponentKind::ExternalMtpHead => {
            other.arch.eq_ignore_ascii_case(&base.arch) && other.embed_dim == base.embed_dim
        }
        GgufComponentKind::SplitShard => {
            (other.arch.is_empty() || other.arch.eq_ignore_ascii_case(&base.arch))
                && other.split_count == base.split_count
        }
        GgufComponentKind::StandardModel
        | GgufComponentKind::Adapter
        | GgufComponentKind::Unknown => false,
    }
}

fn assemble_and_validate(
    candidates: Vec<ParsedCandidate>,
    spec: &BundleInputSpec,
) -> Result<ModelBundle, BundleError> {
    if candidates.is_empty() {
        return Err(BundleError::MissingPrimaryModel(
            "no GGUF files or providers specified".into(),
        ));
    }

    let mut primary_pos: Option<usize> = None;
    let mut shard_positions: Vec<(u32, usize)> = Vec::new();
    let mut ple_pos: Option<usize> = None;
    let mut mmproj_pos: Option<usize> = None;
    let mut mtp_pos: Option<usize> = None;
    let mut components: Vec<BundleComponent> = Vec::with_capacity(candidates.len());

    for (idx, c) in candidates.into_iter().enumerate() {
        let detected = c.meta.component_kind();
        let role = match (c.explicit_hint, detected) {
            (
                Some(BundleComponentRole::MultimodalProjector),
                GgufComponentKind::MultimodalProjector,
            ) => BundleComponentRole::MultimodalProjector,
            (Some(BundleComponentRole::MultimodalProjector), other) => {
                return Err(BundleError::IncompatibleComponent {
                    component: c.source_id,
                    reason: format!(
                        "passed via --mmproj but GGUF classified as '{}'",
                        other.as_str()
                    ),
                });
            }
            (Some(BundleComponentRole::ExternalMtpHead), GgufComponentKind::ExternalMtpHead) => {
                BundleComponentRole::ExternalMtpHead
            }
            (Some(BundleComponentRole::ExternalMtpHead), other) => {
                return Err(BundleError::IncompatibleComponent {
                    component: c.source_id,
                    reason: format!(
                        "passed via --mtp but GGUF classified as '{}'",
                        other.as_str()
                    ),
                });
            }
            (Some(BundleComponentRole::EngramPleTable), GgufComponentKind::EngramPleTable) => {
                BundleComponentRole::EngramPleTable
            }
            (Some(BundleComponentRole::EngramPleTable), other) => {
                return Err(BundleError::IncompatibleComponent {
                    component: c.source_id,
                    reason: format!(
                        "passed via --ple but GGUF is '{}' instead of per_layer_token_embd",
                        other.as_str()
                    ),
                });
            }
            (_, GgufComponentKind::MultimodalProjector) => BundleComponentRole::MultimodalProjector,
            (_, GgufComponentKind::ExternalMtpHead) => BundleComponentRole::ExternalMtpHead,
            (_, GgufComponentKind::EngramPleTable) => BundleComponentRole::EngramPleTable,
            (_, GgufComponentKind::Adapter) => BundleComponentRole::Adapter,
            (_, GgufComponentKind::SplitShard) => {
                let s_no = c.meta.split_no.unwrap_or(0);
                let s_cnt = c.meta.split_count.unwrap_or(1);
                if s_no == 0 {
                    BundleComponentRole::MainPrimary
                } else {
                    BundleComponentRole::SplitShard {
                        shard_no: s_no,
                        shard_count: s_cnt,
                    }
                }
            }
            (_, GgufComponentKind::StandardModel) => BundleComponentRole::MainPrimary,
            (_, GgufComponentKind::Unknown) => {
                return Err(BundleError::IncompatibleComponent {
                    component: c.source_id,
                    reason: "unknown GGUF component classification".into(),
                });
            }
        };

        let is_lazy_optional = matches!(
            role,
            BundleComponentRole::MultimodalProjector | BundleComponentRole::ExternalMtpHead
        );

        match role {
            BundleComponentRole::MainPrimary => {
                if primary_pos.is_some() {
                    return Err(BundleError::IncompatibleComponent {
                        component: c.source_id,
                        reason: "multiple primary LLM models found in same bundle".into(),
                    });
                }
                primary_pos = Some(idx);
                if c.meta.split_count.is_some_and(|n| n > 1) {
                    shard_positions.push((c.meta.split_no.unwrap_or(0), idx));
                }
            }
            BundleComponentRole::SplitShard { shard_no, .. } => {
                shard_positions.push((shard_no, idx));
            }
            BundleComponentRole::EngramPleTable => {
                ple_pos = Some(idx);
                if c.meta.split_count.is_some_and(|n| n > 1) {
                    if let Some(s_no) = c.meta.split_no {
                        shard_positions.push((s_no, idx));
                    }
                }
            }
            BundleComponentRole::MultimodalProjector => {
                mmproj_pos = Some(idx);
            }
            BundleComponentRole::ExternalMtpHead => {
                mtp_pos = Some(idx);
            }
            BundleComponentRole::Adapter => {}
        }

        components.push(BundleComponent {
            role,
            source_id: c.source_id,
            provider: c.provider,
            meta: c.meta,
            is_lazy_optional,
            discovery_note: c.note,
        });
    }

    let primary_idx = primary_pos.ok_or_else(|| {
        BundleError::MissingPrimaryModel(
            "bundle contains only auxiliary/secondary components (mmproj/mtp/ple/shard>0) and no primary LLM shard".into(),
        )
    })?;

    let primary_meta = &components[primary_idx].meta;
    let mut warnings = Vec::new();
    let mut active_shards = vec![primary_idx];

    if let Some(expected_count) = primary_meta.split_count.filter(|&n| n > 1) {
        shard_positions.sort_by_key(|&(no, _)| no);
        let mut by_no: BTreeMap<u32, usize> = BTreeMap::new();
        for (no, idx) in shard_positions {
            if components[idx].meta.split_count != Some(expected_count) {
                return Err(BundleError::IncompatibleComponent {
                    component: components[idx].source_id.clone(),
                    reason: format!(
                        "split.count mismatch (expected {expected_count}, got {:?})",
                        components[idx].meta.split_count
                    ),
                });
            }
            if !components[idx].meta.arch.is_empty()
                && !components[idx]
                    .meta
                    .arch
                    .eq_ignore_ascii_case(&primary_meta.arch)
            {
                return Err(BundleError::IncompatibleComponent {
                    component: components[idx].source_id.clone(),
                    reason: format!(
                        "shard arch '{}' disagrees with primary '{}'",
                        components[idx].meta.arch, primary_meta.arch
                    ),
                });
            }
            if by_no.insert(no, idx).is_some() {
                return Err(BundleError::IncompatibleComponent {
                    component: components[idx].source_id.clone(),
                    reason: format!("duplicate split shard index {no}"),
                });
            }
        }

        active_shards.clear();
        let mut missing = Vec::new();
        for no in 0..expected_count {
            if let Some(&idx) = by_no.get(&no) {
                active_shards.push(idx);
            } else {
                missing.push(no);
            }
        }
        // Split Engram/PLE shard rule: final shard may hold only `per_layer_token_embd.weight`;
        // an external `--ple` fills it cleanly, or if allow_missing_ple_shard=true with PLE architecture, warn clearly.
        if !missing.is_empty() {
            let supports_ple =
                !primary_meta.ple_layers.is_empty() || primary_meta.ple_embed_dim.is_some();
            let can_tolerate_last_ple = missing.len() == 1
                && missing[0] + 1 == expected_count
                && supports_ple
                && (ple_pos.is_some() || spec.allow_missing_ple_shard);
            if can_tolerate_last_ple {
                if ple_pos.is_none() {
                    warnings.push(format!(
                        "split shard {}/{expected_count} (external PLE/Engram table) is missing; PLE lookup disabled",
                        missing[0] + 1
                    ));
                }
            } else {
                return Err(BundleError::IncompleteSplitShards {
                    expected: expected_count,
                    missing,
                });
            }
        }
    }

    if let Some(mm_idx) = mmproj_pos {
        let mm = &components[mm_idx];
        if let (Some(llm_dim), Some(proj_dim)) =
            (primary_meta.embed_dim, mm.meta.clip_projection_dim)
        {
            if llm_dim != proj_dim {
                return Err(BundleError::IncompatibleComponent {
                    component: mm.source_id.clone(),
                    reason: format!(
                        "mmproj projection_dim ({proj_dim}) != primary embed_dim ({llm_dim})"
                    ),
                });
            }
        }
    }

    if let Some(ple_i) = ple_pos {
        let ple_comp = &components[ple_i];
        let pt = ple_comp
            .meta
            .tensor("per_layer_token_embd.weight")
            .ok_or_else(|| BundleError::IncompatibleComponent {
                component: ple_comp.source_id.clone(),
                reason: "PLE table GGUF is missing 'per_layer_token_embd.weight'".into(),
            })?;
        if let Some(expected_dim) = primary_meta.ple_embed_dim {
            if pt.dims.first().copied() != Some(expected_dim as u64) {
                return Err(BundleError::IncompatibleComponent {
                    component: ple_comp.source_id.clone(),
                    reason: format!(
                        "PLE table dim[0] ({:?}) != model embedding_length_per_layer_input ({expected_dim})",
                        pt.dims.first()
                    ),
                });
            }
        }
        if !primary_meta.ple_head_vocab_sizes.is_empty() {
            let sum: u64 = primary_meta.ple_head_vocab_sizes.iter().sum();
            if pt.dims.get(1).copied().is_none_or(|rows| rows < sum) {
                return Err(BundleError::IncompatibleComponent {
                    component: ple_comp.source_id.clone(),
                    reason: format!(
                        "PLE table rows ({:?}) < sum(ple.head_vocab_sizes) ({sum})",
                        pt.dims.get(1)
                    ),
                });
            }
        }
    }

    let has_embedded_mtp = primary_meta.nextn_predict_layers.unwrap_or(0) > 0
        && active_shards.iter().any(|&idx| {
            components[idx]
                .meta
                .tensors
                .iter()
                .any(|t| t.name.contains(".nextn."))
        });
    let mut redundant_external_mtp = false;

    if let Some(mtp_i) = mtp_pos {
        let mtp = &components[mtp_i];
        if !mtp.meta.arch.eq_ignore_ascii_case(&primary_meta.arch) {
            return Err(BundleError::IncompatibleComponent {
                component: mtp.source_id.clone(),
                reason: format!(
                    "MTP arch '{}' does not match primary arch '{}'",
                    mtp.meta.arch, primary_meta.arch
                ),
            });
        }
        if mtp.meta.embed_dim != primary_meta.embed_dim {
            return Err(BundleError::IncompatibleComponent {
                component: mtp.source_id.clone(),
                reason: format!(
                    "MTP embed_dim ({:?}) != primary embed_dim ({:?})",
                    mtp.meta.embed_dim, primary_meta.embed_dim
                ),
            });
        }
        if let (Some(v1), Some(v2)) = (primary_meta.vocab_size, mtp.meta.vocab_size) {
            if v1 != v2 {
                return Err(BundleError::IncompatibleComponent {
                    component: mtp.source_id.clone(),
                    reason: format!("MTP vocab_size ({v2}) != primary vocab_size ({v1})"),
                });
            }
        }
        if has_embedded_mtp {
            redundant_external_mtp = true;
            warnings.push(
                "Primary model already contains embedded MTP layer weights; external MTP file will stay unloaded to save RAM".into(),
            );
        }
    }

    let mut tensor_index = BTreeMap::new();
    for &idx in &active_shards {
        insert_component_tensors(&components[idx], idx, &mut tensor_index)?;
    }
    if let Some(ple_i) = ple_pos {
        if !active_shards.contains(&ple_i) {
            insert_component_tensors(&components[ple_i], ple_i, &mut tensor_index)?;
        }
    }

    for comp in &components {
        let caps = comp.provider.capabilities();
        if !caps.suitable_for_live_weights && !comp.is_lazy_optional {
            warnings.push(format!(
                "Component '{}' lives on {} storage (suitable_for_live_weights=false); stage to internal flash or enable local cache for streaming",
                comp.source_id,
                caps.kind.as_str()
            ));
        }
    }

    Ok(ModelBundle {
        components,
        primary_idx,
        shard_indices: active_shards,
        ple_idx: ple_pos,
        mmproj_idx: mmproj_pos,
        mtp_idx: mtp_pos,
        has_embedded_mtp,
        redundant_external_mtp,
        warnings,
        tensor_index,
    })
}

fn insert_component_tensors(
    comp: &BundleComponent,
    comp_idx: usize,
    tensor_index: &mut BTreeMap<String, TensorLocation>,
) -> Result<(), BundleError> {
    for t in &comp.meta.tensors {
        let Some(byte_size) = t.byte_size else {
            return Err(BundleError::IncompatibleComponent {
                component: comp.source_id.clone(),
                reason: format!("tensor '{}' has unknown quant size", t.name),
            });
        };
        let abs_offset = comp
            .meta
            .data_offset
            .checked_add(t.relative_offset)
            .ok_or_else(|| BundleError::IncompatibleComponent {
                component: comp.source_id.clone(),
                reason: format!("offset overflow on tensor '{}'", t.name),
            })?;
        if tensor_index.contains_key(&t.name) {
            return Err(BundleError::IncompatibleComponent {
                component: comp.source_id.clone(),
                reason: format!("duplicate tensor '{}' across bundle shards", t.name),
            });
        }
        tensor_index.insert(
            t.name.clone(),
            TensorLocation {
                component_idx: comp_idx,
                provider: comp.provider.clone(),
                abs_offset,
                byte_size,
                quant_type: t.quant_type,
                dims: t.dims.clone(),
                numel: t.numel,
            },
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_remote_requires_cache_before_connecting() {
        struct NoNetwork;
        impl RemoteRangeTransport for NoNetwork {
            fn probe_length(&self, _: &str, _: Option<&str>) -> io::Result<u64> {
                panic!("offline discovery probed the server")
            }
            fn fetch_range(
                &self,
                _: &str,
                _: Option<&str>,
                _: u64,
                _: &mut [u8],
            ) -> io::Result<()> {
                panic!("offline discovery fetched a remote block")
            }
        }
        let spec = BundleInputSpec {
            remote_transport: Some(Arc::new(NoNetwork)),
            offline_only: true,
            ..Default::default()
        };
        let err = open_provider_for_spec("https://example.invalid/model.gguf", &spec)
            .err()
            .unwrap();
        assert!(err.to_string().contains("requires a local block cache"));
        let spec = BundleInputSpec {
            cache_dir: Some(
                std::env::temp_dir().join(format!("pnpu-missing-{}", std::process::id())),
            ),
            ..spec
        };
        assert!(
            matches!(open_provider_for_spec("https://example.invalid/model.gguf",&spec),Err(BundleError::Io(e)) if e.kind()==io::ErrorKind::NotFound)
        );
    }
    use crate::storage_provider::InMemoryStorageProvider;

    fn push_s(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_gguf_blob(
        kvs: Vec<(&str, u32, Vec<u8>)>,
        tensors: Vec<(&str, Vec<u64>, u32, usize)>,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, vt, val) in kvs {
            push_s(&mut buf, k);
            buf.extend_from_slice(&vt.to_le_bytes());
            buf.extend_from_slice(&val);
        }
        let mut rel = 0u64;
        let mut payloads = Vec::new();
        for (name, dims, gt, byte_len) in tensors {
            push_s(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&gt.to_le_bytes());
            buf.extend_from_slice(&rel.to_le_bytes());
            let mut p = vec![0u8; byte_len];
            for (i, b) in p.iter_mut().enumerate() {
                *b = ((i + byte_len) & 0xff) as u8;
            }
            payloads.push(p);
            rel += byte_len as u64;
        }
        let rem = buf.len() % 32;
        if rem != 0 {
            buf.resize(buf.len() + 32 - rem, 0);
        }
        for p in payloads {
            buf.extend_from_slice(&p);
        }
        buf
    }

    fn kv_str(s: &str) -> Vec<u8> {
        let mut v = Vec::new();
        push_s(&mut v, s);
        v
    }

    #[test]
    fn bundle_pairs_sharded_ple_mmproj_and_rejects_mismatches() {
        let s1 = build_gguf_blob(
            vec![
                ("general.architecture", 8, kv_str("qwen4exp")),
                ("general.type", 8, kv_str("model")),
                ("general.name", 8, kv_str("Hybrid-PLE-Test")),
                ("split.no", 4, 0u32.to_le_bytes().to_vec()),
                ("split.count", 4, 2u32.to_le_bytes().to_vec()),
                ("qwen4exp.block_count", 4, 2u32.to_le_bytes().to_vec()),
                ("qwen4exp.embedding_length", 4, 64u32.to_le_bytes().to_vec()),
                (
                    "qwen4exp.attention.head_count_kv",
                    4,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.attention.key_length",
                    4,
                    32u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.embedding_length_per_layer_input",
                    4,
                    32u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.nextn_predict_layers",
                    4,
                    1u32.to_le_bytes().to_vec(),
                ),
            ],
            vec![
                ("token_embd.weight", vec![64, 16], 0, 64 * 16 * 4),
                ("blk.0.attn_norm.weight", vec![64], 0, 64 * 4),
                ("blk.1.nextn.enorm.weight", vec![64], 0, 64 * 4),
            ],
        );
        let s2 = build_gguf_blob(
            vec![
                ("general.architecture", 8, kv_str("qwen4exp")),
                ("split.no", 4, 1u32.to_le_bytes().to_vec()),
                ("split.count", 4, 2u32.to_le_bytes().to_vec()),
            ],
            vec![("per_layer_token_embd.weight", vec![32, 8], 0, 32 * 8 * 4)],
        );
        let mm_ok = build_gguf_blob(
            vec![
                ("general.architecture", 8, kv_str("clip")),
                ("general.type", 8, kv_str("mmproj")),
                ("clip.has_vision_encoder", 7, vec![1]),
                ("clip.projector_type", 8, kv_str("qwen3vl_merger")),
                (
                    "clip.vision.projection_dim",
                    4,
                    64u32.to_le_bytes().to_vec(),
                ),
                ("clip.vision.block_count", 4, 1u32.to_le_bytes().to_vec()),
            ],
            vec![("v.blk.0.ln1.weight", vec![32], 0, 32 * 4)],
        );
        let ext_mtp = build_gguf_blob(
            vec![
                ("general.architecture", 8, kv_str("qwen4exp")),
                ("qwen4exp.block_count", 4, 2u32.to_le_bytes().to_vec()),
                ("qwen4exp.embedding_length", 4, 64u32.to_le_bytes().to_vec()),
                (
                    "qwen4exp.attention.head_count_kv",
                    4,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.attention.key_length",
                    4,
                    32u32.to_le_bytes().to_vec(),
                ),
            ],
            vec![
                ("token_embd.weight", vec![64, 16], 0, 64 * 16 * 4),
                ("blk.1.nextn.enorm.weight", vec![64], 0, 64 * 4),
            ],
        );

        let spec = BundleInputSpec {
            extra_providers: vec![
                Arc::new(InMemoryStorageProvider::new("s1.gguf", s1.clone())),
                Arc::new(InMemoryStorageProvider::new("s2_ple.gguf", s2.clone())),
                Arc::new(InMemoryStorageProvider::new("mmproj.gguf", mm_ok)),
                Arc::new(InMemoryStorageProvider::new("mtp.gguf", ext_mtp)),
            ],
            discover_siblings: false,
            ..Default::default()
        };
        let bundle =
            ModelBundle::discover_and_validate(&spec).expect("valid multi-component bundle");
        let rep = bundle.summary_report();
        assert_eq!(rep.primary_arch, "qwen4exp");
        assert!(rep.has_ple_table);
        assert!(rep.has_mmproj);
        assert!(rep.has_embedded_mtp);
        assert!(rep.redundant_external_mtp);
        assert_eq!(rep.total_tensors_indexed, 4);
        assert!(bundle.tensor("per_layer_token_embd.weight").is_some());

        // Stream row 3 directly out of PLE shard without reading whole tensor.
        let mut row3 = vec![0u8; 32 * 4];
        bundle
            .read_tensor_slice("per_layer_token_embd.weight", 3 * 32 * 4, &mut row3)
            .unwrap();
        assert_eq!(row3.len(), 128);

        // Incompatible mmproj projection_dim (128 != 64) must fail fast.
        let mm_bad = build_gguf_blob(
            vec![
                ("general.architecture", 8, kv_str("clip")),
                ("general.type", 8, kv_str("mmproj")),
                ("clip.has_vision_encoder", 7, vec![1]),
                (
                    "clip.vision.projection_dim",
                    4,
                    128u32.to_le_bytes().to_vec(),
                ),
                ("clip.vision.block_count", 4, 1u32.to_le_bytes().to_vec()),
            ],
            vec![("v.blk.0.ln1.weight", vec![32], 0, 32 * 4)],
        );
        let err = ModelBundle::discover_and_validate(&BundleInputSpec {
            extra_providers: vec![
                Arc::new(InMemoryStorageProvider::new("s1.gguf", s1)),
                Arc::new(InMemoryStorageProvider::new("mm_bad.gguf", mm_bad)),
            ],
            discover_siblings: false,
            ..Default::default()
        })
        .err()
        .expect("mismatched mmproj should fail");
        assert!(matches!(err, BundleError::IncompatibleComponent { .. }));
    }

    #[test]
    fn split_ple_shard_without_arch_and_512_padded_rows_pairs() {
        let mut hv_bytes = Vec::new();
        hv_bytes.extend_from_slice(&4u32.to_le_bytes()); // U32 elem
        hv_bytes.extend_from_slice(&2u64.to_le_bytes());
        hv_bytes.extend_from_slice(&100u32.to_le_bytes());
        hv_bytes.extend_from_slice(&100u32.to_le_bytes()); // sum = 200, real shard may pad up to 512

        let s1 = build_gguf_blob(
            vec![
                ("general.architecture", 8, kv_str("qwen4exp")),
                ("general.name", 8, kv_str("Qwen4-35B-A3B")),
                ("split.no", 4, 0u32.to_le_bytes().to_vec()),
                ("split.count", 4, 2u32.to_le_bytes().to_vec()),
                ("qwen4exp.block_count", 4, 2u32.to_le_bytes().to_vec()),
                ("qwen4exp.embedding_length", 4, 64u32.to_le_bytes().to_vec()),
                (
                    "qwen4exp.attention.head_count_kv",
                    4,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.attention.key_length",
                    4,
                    32u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen4exp.embedding_length_per_layer_input",
                    4,
                    32u32.to_le_bytes().to_vec(),
                ),
                ("qwen4exp.ple.head_vocab_sizes", 9, hv_bytes),
            ],
            vec![("token_embd.weight", vec![64, 16], 0, 64 * 16 * 4)],
        );
        // Secondary shard formatted like HuggingFace `llama-gguf-split` shard 00002:
        // NO `general.architecture`, only split metadata + 512-padded `per_layer_token_embd.weight`.
        let s2 = build_gguf_blob(
            vec![
                ("split.no", 4, 1u32.to_le_bytes().to_vec()),
                ("split.count", 4, 2u32.to_le_bytes().to_vec()),
                ("split.tensors.count", 4, 2u32.to_le_bytes().to_vec()),
            ],
            vec![(
                "per_layer_token_embd.weight",
                vec![32, 512],
                0,
                32 * 512 * 4,
            )],
        );
        let bundle = ModelBundle::discover_and_validate(&BundleInputSpec {
            extra_providers: vec![
                Arc::new(InMemoryStorageProvider::new("shard1.gguf", s1)),
                Arc::new(InMemoryStorageProvider::new("shard2.gguf", s2)),
            ],
            discover_siblings: false,
            ..Default::default()
        })
        .expect("archless secondary PLE shard with padded rows must validate");
        assert_eq!(bundle.shard_indices.len(), 2);
        assert!(bundle.tensor("per_layer_token_embd.weight").is_some());
    }

    #[test]
    fn mmproj_pairs_by_projection_dim_even_when_general_names_differ() {
        let primary = build_gguf_blob(
            vec![
                ("general.architecture", 8, kv_str("mistral3")),
                ("general.name", 8, kv_str("Ministral-3-3B-Instruct-2512")),
                ("mistral3.block_count", 4, 2u32.to_le_bytes().to_vec()),
                ("mistral3.embedding_length", 4, 64u32.to_le_bytes().to_vec()),
                (
                    "mistral3.attention.head_count",
                    4,
                    4u32.to_le_bytes().to_vec(),
                ),
                (
                    "mistral3.attention.head_count_kv",
                    4,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "mistral3.attention.key_length",
                    4,
                    16u32.to_le_bytes().to_vec(),
                ),
            ],
            vec![("token_embd.weight", vec![64, 16], 0, 64 * 16 * 4)],
        );
        let mm_diff_name = build_gguf_blob(
            vec![
                ("general.architecture", 8, kv_str("clip")),
                ("general.type", 8, kv_str("mmproj")),
                ("general.name", 8, kv_str("pixtral-vision-projector-v2")),
                ("clip.has_vision_encoder", 7, vec![1]),
                ("clip.projector_type", 8, kv_str("pixtral")),
                (
                    "clip.vision.projection_dim",
                    4,
                    64u32.to_le_bytes().to_vec(),
                ),
                ("clip.vision.block_count", 4, 1u32.to_le_bytes().to_vec()),
            ],
            vec![("v.blk.0.ln1.weight", vec![32], 0, 32 * 4)],
        );
        let bundle = ModelBundle::discover_and_validate(&BundleInputSpec {
            extra_providers: vec![
                Arc::new(InMemoryStorageProvider::new("model.gguf", primary)),
                Arc::new(InMemoryStorageProvider::new("mmproj.gguf", mm_diff_name)),
            ],
            discover_siblings: false,
            ..Default::default()
        })
        .expect("mmproj with matching projection_dim should pair despite differing general.name");
        assert!(bundle.mmproj().is_some());
    }
}
