//! Contiguous `[gate | up | down]` MoE Expert Store (`.pnpu-exp`) builder and random-access reader.
//!
//! Coalesces the three scattered GGUF expert projection tensors (`ffn_gate_exps`, `ffn_up_exps`,
//! `ffn_down_exps`) for every `(layer, expert)` pair into a single 4 KiB-aligned contiguous record
//! so cache misses execute one sequential `pread(2)` syscall on UFS 2.2 flash instead of three.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;

use serde::Serialize;

use crate::bundle::{BundleError, ModelBundle, TensorLocation};
use crate::pack::fnv1a_64;
use crate::quant::QuantType;
use crate::storage_provider::{LocalFileStorageProvider, StorageCapabilities, StorageProvider};

const EXPERT_STORE_MAGIC: &[u8; 8] = b"PNPUEXP1";
const EXPERT_STORE_VERSION: u32 = 1;
const EXPERT_ALIGN: u64 = 4096;

#[derive(Debug)]
pub enum ExpertStoreError {
    Io(io::Error),
    Bundle(BundleError),
    BadMagic,
    UnsupportedVersion(u32),
    CorruptHeader(String),
    MissingExpert { layer: usize, expert: usize },
    ChecksumMismatch { layer: usize, expert: usize },
}

impl From<io::Error> for ExpertStoreError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<BundleError> for ExpertStoreError {
    fn from(e: BundleError) -> Self {
        Self::Bundle(e)
    }
}

impl fmt::Display for ExpertStoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "expert store I/O error: {e}"),
            Self::Bundle(e) => write!(f, "{e}"),
            Self::BadMagic => write!(f, "invalid .pnpu-exp magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported .pnpu-exp version {v}"),
            Self::CorruptHeader(m) => write!(f, "corrupt .pnpu-exp header: {m}"),
            Self::MissingExpert { layer, expert } => {
                write!(f, "expert ({layer}, {expert}) not present in expert store")
            }
            Self::ChecksumMismatch { layer, expert } => {
                write!(f, "checksum mismatch reading expert ({layer}, {expert})")
            }
        }
    }
}

impl std::error::Error for ExpertStoreError {}

#[derive(Debug, Clone, Serialize)]
pub struct LayerExpertGeometry {
    pub layer: usize,
    pub n_experts: usize,
    pub gate_quant: QuantType,
    pub up_quant: QuantType,
    pub down_quant: QuantType,
    pub gate_in: usize,
    pub gate_out: usize,
    pub down_in: usize,
    pub down_out: usize,
    pub gate_bytes: usize,
    pub up_bytes: usize,
    pub down_bytes: usize,
}

impl LayerExpertGeometry {
    pub fn total_bytes(&self) -> usize {
        self.gate_bytes + self.up_bytes + self.down_bytes
    }
}

#[derive(Debug, Clone, Copy)]
struct ExpertRecordEntry {
    file_offset: u64,
    byte_len: u64,
    fnv1a_64: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExpertStoreBuildReport {
    pub out_path: String,
    pub bundle_fingerprint: u64,
    pub layers_packed: usize,
    pub experts_per_layer: usize,
    pub total_experts: usize,
    pub max_expert_bytes: usize,
    pub file_bytes: u64,
}

/// Byte offsets within one contiguous `[gate | up | down]` buffer returned for `(layer, expert)`.
#[derive(Debug, Clone, Copy)]
pub struct ExpertSliceLayout {
    pub total_bytes: usize,
    pub gate_range: (usize, usize),
    pub up_range: (usize, usize),
    pub down_range: (usize, usize),
    pub gate_quant: QuantType,
    pub up_quant: QuantType,
    pub down_quant: QuantType,
}

impl ExpertSliceLayout {
    pub fn from_geom(g: &LayerExpertGeometry) -> Self {
        let g0 = 0;
        let g1 = g.gate_bytes;
        let u1 = g1 + g.up_bytes;
        let d1 = u1 + g.down_bytes;
        Self {
            total_bytes: d1,
            gate_range: (g0, g1),
            up_range: (g1, u1),
            down_range: (u1, d1),
            gate_quant: g.gate_quant,
            up_quant: g.up_quant,
            down_quant: g.down_quant,
        }
    }
}

/// Random-access contiguous `[gate | up | down]` expert store backed by `StorageProvider::read_at`.
pub struct ExpertStoreReader {
    provider: Arc<dyn StorageProvider>,
    bundle_fingerprint: u64,
    layers: BTreeMap<usize, LayerExpertGeometry>,
    records: BTreeMap<(usize, usize), ExpertRecordEntry>,
    max_expert_bytes: usize,
}

impl ExpertStoreReader {
    pub fn open_path(path: impl AsRef<Path>) -> Result<Self, ExpertStoreError> {
        let prov: Arc<dyn StorageProvider> = Arc::new(LocalFileStorageProvider::open(path)?);
        Self::open_provider(prov)
    }

    pub fn open_provider(provider: Arc<dyn StorageProvider>) -> Result<Self, ExpertStoreError> {
        let total_len = provider.len();
        if total_len < 36 {
            return Err(ExpertStoreError::CorruptHeader("file too small".into()));
        }
        let mut hdr = [0u8; 36];
        provider.read_at(0, &mut hdr)?;
        if &hdr[0..8] != EXPERT_STORE_MAGIC {
            return Err(ExpertStoreError::BadMagic);
        }
        let version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        if version != EXPERT_STORE_VERSION {
            return Err(ExpertStoreError::UnsupportedVersion(version));
        }
        let layer_count = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        let record_count = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
        let bundle_fingerprint = u64::from_le_bytes(hdr[20..28].try_into().unwrap());
        let table_bytes = u64::from_le_bytes(hdr[28..36].try_into().unwrap()) as usize;

        if table_bytes > 64 * 1024 * 1024 || 36 + table_bytes as u64 > total_len {
            return Err(ExpertStoreError::CorruptHeader(
                "directory table size invalid or truncated".into(),
            ));
        }
        let expected_table = layer_count
            .checked_mul(44)
            .and_then(|a| a.checked_add(record_count.checked_mul(32)?))
            .ok_or_else(|| ExpertStoreError::CorruptHeader("table size overflow".into()))?;
        if expected_table != table_bytes {
            return Err(ExpertStoreError::CorruptHeader(format!(
                "table bytes mismatch: header {table_bytes}, expected {expected_table}"
            )));
        }

        let mut raw_table = vec![0u8; table_bytes];
        provider.read_at(36, &mut raw_table)?;

        let mut layers = BTreeMap::new();
        let mut max_expert_bytes = 0usize;
        let mut off = 0usize;

        for _ in 0..layer_count {
            let layer = read_u32(&raw_table, &mut off) as usize;
            let n_experts = read_u32(&raw_table, &mut off) as usize;
            let gate_quant = QuantType::from_gguf_type(read_u32(&raw_table, &mut off));
            let up_quant = QuantType::from_gguf_type(read_u32(&raw_table, &mut off));
            let down_quant = QuantType::from_gguf_type(read_u32(&raw_table, &mut off));
            let gate_in = read_u32(&raw_table, &mut off) as usize;
            let gate_out = read_u32(&raw_table, &mut off) as usize;
            let down_in = read_u32(&raw_table, &mut off) as usize;
            let down_out = read_u32(&raw_table, &mut off) as usize;
            let gate_bytes = gate_quant
                .tensor_nbytes((gate_in as u64).saturating_mul(gate_out as u64))
                .ok_or_else(|| ExpertStoreError::CorruptHeader("bad gate quant geometry".into()))?
                as usize;
            let up_bytes = up_quant
                .tensor_nbytes((gate_in as u64).saturating_mul(gate_out as u64))
                .ok_or_else(|| ExpertStoreError::CorruptHeader("bad up quant geometry".into()))?
                as usize;
            let down_bytes = down_quant
                .tensor_nbytes((down_in as u64).saturating_mul(down_out as u64))
                .ok_or_else(|| ExpertStoreError::CorruptHeader("bad down quant geometry".into()))?
                as usize;
            let geom = LayerExpertGeometry {
                layer,
                n_experts,
                gate_quant,
                up_quant,
                down_quant,
                gate_in,
                gate_out,
                down_in,
                down_out,
                gate_bytes,
                up_bytes,
                down_bytes,
            };
            max_expert_bytes = max_expert_bytes.max(geom.total_bytes());
            layers.insert(layer, geom);
            // Skip reserved padding word (8 bytes in 44B layer descriptor: 9*4=36 + 8=44 -> reserved u64).
            let _stored_total = read_u64(&raw_table, &mut off);
        }

        let mut records = BTreeMap::new();
        for _ in 0..record_count {
            let layer = read_u32(&raw_table, &mut off) as usize;
            let expert = read_u32(&raw_table, &mut off) as usize;
            let file_offset = read_u64(&raw_table, &mut off);
            let byte_len = read_u64(&raw_table, &mut off);
            let checksum = read_u64(&raw_table, &mut off);
            let end = file_offset
                .checked_add(byte_len)
                .ok_or_else(|| ExpertStoreError::CorruptHeader("record offset overflow".into()))?;
            if end > total_len {
                return Err(ExpertStoreError::CorruptHeader(format!(
                    "expert ({layer},{expert}) out of bounds"
                )));
            }
            records.insert(
                (layer, expert),
                ExpertRecordEntry {
                    file_offset,
                    byte_len,
                    fnv1a_64: checksum,
                },
            );
        }

        Ok(Self {
            provider,
            bundle_fingerprint,
            layers,
            records,
            max_expert_bytes,
        })
    }

    pub fn capabilities(&self) -> &StorageCapabilities {
        self.provider.capabilities()
    }

    pub fn bundle_fingerprint(&self) -> u64 {
        self.bundle_fingerprint
    }

    pub(crate) fn expert_count(&self) -> usize {
        self.records.len()
    }

    pub fn max_expert_bytes(&self) -> usize {
        self.max_expert_bytes
    }

    pub fn layer_geometry(&self, layer: usize) -> Option<&LayerExpertGeometry> {
        self.layers.get(&layer)
    }

    /// Read one `(layer, expert)` record into `dst` with a single sequential `pread`.
    pub fn read_expert_into(
        &self,
        layer: usize,
        expert: usize,
        dst: &mut [u8],
        verify_checksum: bool,
    ) -> Result<ExpertSliceLayout, ExpertStoreError> {
        let geom = self
            .layers
            .get(&layer)
            .ok_or(ExpertStoreError::MissingExpert { layer, expert })?;
        let rec = self
            .records
            .get(&(layer, expert))
            .ok_or(ExpertStoreError::MissingExpert { layer, expert })?;
        let need = rec.byte_len as usize;
        if dst.len() < need {
            return Err(ExpertStoreError::CorruptHeader(format!(
                "destination slice {} < record bytes {need}",
                dst.len()
            )));
        }
        self.provider.read_at(rec.file_offset, &mut dst[..need])?;
        if verify_checksum && fnv1a_64(&dst[..need]) != rec.fnv1a_64 {
            return Err(ExpertStoreError::ChecksumMismatch { layer, expert });
        }
        Ok(ExpertSliceLayout::from_geom(geom))
    }
}

/// Resolve per-layer `[gate|up|down]` expert geometries across a `ModelBundle`.
///
/// Scans tensor names matching `blk.<layer>.ffn_gate_exps.weight` (sorted ascending) so both
/// trunk layers and auxiliary layers such as embedded or standalone external MTP (`blk.40.*`)
/// are discovered regardless of whether `meta.n_layers` reflects trunk-only count.
pub fn discover_bundle_expert_geometry(
    bundle: &ModelBundle,
) -> Result<Vec<LayerExpertGeometry>, ExpertStoreError> {
    let mut layer_ids: Vec<usize> = bundle
        .tensor_names()
        .filter_map(|name| {
            let rest = name.strip_prefix("blk.")?;
            let idx_str = rest.strip_suffix(".ffn_gate_exps.weight")?;
            idx_str.parse::<usize>().ok()
        })
        .collect();
    layer_ids.sort_unstable();
    layer_ids.dedup();

    let mut layers = Vec::with_capacity(layer_ids.len());
    for l in layer_ids {
        let g_name = format!("blk.{l}.ffn_gate_exps.weight");
        let u_name = format!("blk.{l}.ffn_up_exps.weight");
        let d_name = format!("blk.{l}.ffn_down_exps.weight");
        let (Some(g), Some(u), Some(d)) = (
            bundle.tensor(&g_name),
            bundle.tensor(&u_name),
            bundle.tensor(&d_name),
        ) else {
            continue;
        };
        if g.dims.len() != 3 || u.dims.len() != 3 || d.dims.len() != 3 {
            return Err(ExpertStoreError::CorruptHeader(format!(
                "layer {l} MoE tensor is not 3D ([in, out, n_experts])"
            )));
        }
        let n_experts = g.dims[2] as usize;
        if u.dims[2] as usize != n_experts || d.dims[2] as usize != n_experts {
            return Err(ExpertStoreError::CorruptHeader(format!(
                "layer {l} expert count mismatch across gate/up/down"
            )));
        }
        let geom = single_layer_geometry(l, g, u, d)?;
        layers.push(geom);
    }
    Ok(layers)
}

fn single_layer_geometry(
    layer: usize,
    g: &TensorLocation,
    u: &TensorLocation,
    d: &TensorLocation,
) -> Result<LayerExpertGeometry, ExpertStoreError> {
    let n_experts = g.dims[2] as usize;
    let gate_in = g.dims[0] as usize;
    let gate_out = g.dims[1] as usize;
    let down_in = d.dims[0] as usize;
    let down_out = d.dims[1] as usize;
    let gate_bytes = g
        .quant_type
        .tensor_nbytes((gate_in as u64).saturating_mul(gate_out as u64))
        .ok_or_else(|| ExpertStoreError::CorruptHeader("bad gate quant".into()))?
        as usize;
    let up_bytes = u
        .quant_type
        .tensor_nbytes((u.dims[0]).saturating_mul(u.dims[1]))
        .ok_or_else(|| ExpertStoreError::CorruptHeader("bad up quant".into()))?
        as usize;
    let down_bytes = d
        .quant_type
        .tensor_nbytes((down_in as u64).saturating_mul(down_out as u64))
        .ok_or_else(|| ExpertStoreError::CorruptHeader("bad down quant".into()))?
        as usize;

    Ok(LayerExpertGeometry {
        layer,
        n_experts,
        gate_quant: g.quant_type,
        up_quant: u.quant_type,
        down_quant: d.quant_type,
        gate_in,
        gate_out,
        down_in,
        down_out,
        gate_bytes,
        up_bytes,
        down_bytes,
    })
}

/// Read one `(layer, expert)` directly from the raw GGUF bundle shards (`3` range reads) when
/// no `.pnpu-exp` sidecar has been created.
pub fn read_expert_from_bundle_into(
    bundle: &ModelBundle,
    geom: &LayerExpertGeometry,
    expert: usize,
    dst: &mut [u8],
) -> Result<ExpertSliceLayout, ExpertStoreError> {
    if expert >= geom.n_experts {
        return Err(ExpertStoreError::MissingExpert {
            layer: geom.layer,
            expert,
        });
    }
    let layout = ExpertSliceLayout::from_geom(geom);
    if dst.len() < layout.total_bytes {
        return Err(ExpertStoreError::CorruptHeader(format!(
            "destination slice {} < expert bytes {}",
            dst.len(),
            layout.total_bytes
        )));
    }

    let g_name = format!("blk.{}.ffn_gate_exps.weight", geom.layer);
    let u_name = format!("blk.{}.ffn_up_exps.weight", geom.layer);
    let d_name = format!("blk.{}.ffn_down_exps.weight", geom.layer);

    bundle.read_tensor_slice(
        &g_name,
        (expert * geom.gate_bytes) as u64,
        &mut dst[layout.gate_range.0..layout.gate_range.1],
    )?;
    bundle.read_tensor_slice(
        &u_name,
        (expert * geom.up_bytes) as u64,
        &mut dst[layout.up_range.0..layout.up_range.1],
    )?;
    bundle.read_tensor_slice(
        &d_name,
        (expert * geom.down_bytes) as u64,
        &mut dst[layout.down_range.0..layout.down_range.1],
    )?;
    Ok(layout)
}

/// Build a 4 KiB-aligned `.pnpu-exp` contiguous expert store streaming ONE expert at a time
/// (`~2 MiB` peak heap RAM even for 35B+ MoE models).
pub fn build_expert_store_sidecar(
    bundle: &ModelBundle,
    out_path: &Path,
) -> Result<ExpertStoreBuildReport, ExpertStoreError> {
    let layers = discover_bundle_expert_geometry(bundle)?;
    if layers.is_empty() {
        return Err(ExpertStoreError::CorruptHeader(
            "bundle contains no 3D MoE expert tensors (blk.*.ffn_*_exps.weight)".into(),
        ));
    }

    let bundle_fp = compute_bundle_header_fingerprint(bundle);
    let record_count: usize = layers.iter().map(|g| g.n_experts).sum();
    let table_bytes = layers.len() * 44 + record_count * 32;
    let header_and_table = 36u64 + table_bytes as u64;

    let mut cursor = align_up(header_and_table, EXPERT_ALIGN);
    let mut max_expert_bytes = 0usize;
    struct PlannedRec {
        layer: usize,
        expert: usize,
        file_offset: u64,
        byte_len: usize,
        checksum_file_pos: u64,
    }
    let mut recs = Vec::with_capacity(record_count);
    let mut table_cursor = 36u64 + (layers.len() * 44) as u64;

    for g in &layers {
        let rec_len = g.total_bytes();
        max_expert_bytes = max_expert_bytes.max(rec_len);
        for e in 0..g.n_experts {
            recs.push(PlannedRec {
                layer: g.layer,
                expert: e,
                file_offset: cursor,
                byte_len: rec_len,
                checksum_file_pos: table_cursor + 24,
            });
            table_cursor += 32;
            cursor = align_up(cursor + rec_len as u64, EXPERT_ALIGN);
        }
    }

    let tmp_path = out_path.with_extension("pnpu-exp.tmp");
    let mut checksums = Vec::with_capacity(recs.len());
    {
        let file = File::create(&tmp_path)?;
        let mut w = BufWriter::with_capacity(256 * 1024, file);
        w.write_all(EXPERT_STORE_MAGIC)?;
        w.write_all(&EXPERT_STORE_VERSION.to_le_bytes())?;
        w.write_all(&(layers.len() as u32).to_le_bytes())?;
        w.write_all(&(recs.len() as u32).to_le_bytes())?;
        w.write_all(&bundle_fp.to_le_bytes())?;
        w.write_all(&(table_bytes as u64).to_le_bytes())?;

        for g in &layers {
            w.write_all(&(g.layer as u32).to_le_bytes())?;
            w.write_all(&(g.n_experts as u32).to_le_bytes())?;
            w.write_all(&quant_id(g.gate_quant).to_le_bytes())?;
            w.write_all(&quant_id(g.up_quant).to_le_bytes())?;
            w.write_all(&quant_id(g.down_quant).to_le_bytes())?;
            w.write_all(&(g.gate_in as u32).to_le_bytes())?;
            w.write_all(&(g.gate_out as u32).to_le_bytes())?;
            w.write_all(&(g.down_in as u32).to_le_bytes())?;
            w.write_all(&(g.down_out as u32).to_le_bytes())?;
            w.write_all(&(g.total_bytes() as u64).to_le_bytes())?;
        }

        for r in &recs {
            w.write_all(&(r.layer as u32).to_le_bytes())?;
            w.write_all(&(r.expert as u32).to_le_bytes())?;
            w.write_all(&r.file_offset.to_le_bytes())?;
            w.write_all(&(r.byte_len as u64).to_le_bytes())?;
            w.write_all(&0u64.to_le_bytes())?; // patched after payload stream
        }

        let mut written = header_and_table;
        let zero_pad = [0u8; EXPERT_ALIGN as usize];
        let mut expert_buf = vec![0u8; max_expert_bytes];
        let layer_map: BTreeMap<usize, &LayerExpertGeometry> =
            layers.iter().map(|g| (g.layer, g)).collect();

        for r in &recs {
            let mut pad = r.file_offset - written;
            while pad > 0 {
                let n = (pad as usize).min(zero_pad.len());
                w.write_all(&zero_pad[..n])?;
                written += n as u64;
                pad -= n as u64;
            }
            let geom = layer_map[&r.layer];
            let layout = read_expert_from_bundle_into(
                bundle,
                geom,
                r.expert,
                &mut expert_buf[..r.byte_len],
            )?;
            let slice = &expert_buf[..layout.total_bytes];
            checksums.push((r.checksum_file_pos, fnv1a_64(slice)));
            w.write_all(slice)?;
            written += layout.total_bytes as u64;
        }
        let final_pad = cursor - written;
        if final_pad > 0 {
            w.write_all(&zero_pad[..(final_pad as usize)])?;
        }

        let mut inner = w.into_inner().map_err(io::Error::from)?;
        for (pos, hash) in checksums {
            inner.seek(SeekFrom::Start(pos))?;
            inner.write_all(&hash.to_le_bytes())?;
        }
        inner.flush()?;
    }
    fs::rename(&tmp_path, out_path)?;

    Ok(ExpertStoreBuildReport {
        out_path: out_path.to_string_lossy().into_owned(),
        bundle_fingerprint: bundle_fp,
        layers_packed: layers.len(),
        experts_per_layer: layers.first().map(|g| g.n_experts).unwrap_or(0),
        total_experts: recs.len(),
        max_expert_bytes,
        file_bytes: cursor,
    })
}

/// Fast O(1)-I/O bundle fingerprint computed from header bytes + shard lengths (avoids full-file hash).
pub fn compute_bundle_header_fingerprint(bundle: &ModelBundle) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for comp in &bundle.components {
        h ^= comp.provider.len();
        h = h.wrapping_mul(0x0100_0000_01b3);
        let mut head = [0u8; 4096];
        let take = (comp.provider.len() as usize).min(head.len());
        if comp.provider.read_at(0, &mut head[..take]).is_ok() {
            crate::pack::fnv1a_64_update(&mut h, &head[..take]);
        }
    }
    h
}

fn align_up(v: u64, align: u64) -> u64 {
    let rem = v % align;
    if rem == 0 {
        v
    } else {
        v + (align - rem)
    }
}

fn read_u32(slice: &[u8], off: &mut usize) -> u32 {
    let v = u32::from_le_bytes(slice[*off..*off + 4].try_into().unwrap());
    *off += 4;
    v
}

fn read_u64(slice: &[u8], off: &mut usize) -> u64 {
    let v = u64::from_le_bytes(slice[*off..*off + 8].try_into().unwrap());
    *off += 8;
    v
}

fn quant_id(q: QuantType) -> u32 {
    match q {
        QuantType::F32 => 0,
        QuantType::F16 => 1,
        QuantType::Q4_0 => 2,
        QuantType::Q4_1 => 3,
        QuantType::Q5_0 => 6,
        QuantType::Q5_1 => 7,
        QuantType::Q8_0 => 8,
        QuantType::Q2_K => 10,
        QuantType::Q3_K => 11,
        QuantType::Q4_K => 12,
        QuantType::Q5_K => 13,
        QuantType::Q6_K => 14,
        QuantType::Q8_K => 15,
        QuantType::IQ2_XXS => 16,
        QuantType::IQ2_XS => 17,
        QuantType::IQ3_XXS => 18,
        QuantType::IQ1_S => 19,
        QuantType::IQ4_NL => 20,
        QuantType::IQ3_S => 21,
        QuantType::IQ2_S => 22,
        QuantType::IQ4_XS => 23,
        QuantType::IQ1_M => 29,
        QuantType::BF16 => 30,
        QuantType::Unknown(id) => id,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::{BundleInputSpec, ModelBundle};
    use crate::storage_provider::InMemoryStorageProvider;

    fn push_s(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn builds_and_reads_4k_aligned_contiguous_expert_store() {
        let n_experts = 4u64;
        let hidden = 32u64;
        let inter = 16u64;
        // Use Q8_0 (gtype=8): 32 elems/blk = 34 B
        let g_exp_bytes = (inter * (hidden / 32 * 34)) as usize; // 16 * 34 = 544
        let d_exp_bytes = (hidden * (inter.max(32) / 32 * 34)) as usize; // 32 * 34 = 1088 (let's use inter=32 so both exact!)
        let _ = d_exp_bytes;
        let inter = 32u64;
        let exp_bytes = (inter * 34) as usize; // 1088 B per projection per expert
        let total_3d = exp_bytes * (n_experts as usize);

        let mut buf = Vec::new();
        buf.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());

        let kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            push_s(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_s(b, v);
        };
        let kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            push_s(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        kv_str(&mut buf, "general.architecture", "qwen4exp");
        kv_u32(&mut buf, "qwen4exp.block_count", 1);
        kv_u32(&mut buf, "qwen4exp.attention.head_count_kv", 1);
        kv_u32(&mut buf, "qwen4exp.attention.key_length", 32);

        let mut rel = 0u64;
        let names = [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ];
        for n in &names {
            push_s(&mut buf, n);
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&hidden.to_le_bytes());
            buf.extend_from_slice(&inter.to_le_bytes());
            buf.extend_from_slice(&n_experts.to_le_bytes());
            buf.extend_from_slice(&8u32.to_le_bytes()); // Q8_0
            buf.extend_from_slice(&rel.to_le_bytes());
            rel += total_3d as u64;
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }

        let mut gate_raw = Vec::with_capacity(total_3d);
        let mut up_raw = Vec::with_capacity(total_3d);
        let mut down_raw = Vec::with_capacity(total_3d);
        for e in 0..n_experts as usize {
            for i in 0..exp_bytes {
                gate_raw.push(((e * 17 + i) & 0xff) as u8);
                up_raw.push(((e * 31 + i) & 0xff) as u8);
                down_raw.push(((e * 53 + i) & 0xff) as u8);
            }
        }
        buf.extend_from_slice(&gate_raw);
        buf.extend_from_slice(&up_raw);
        buf.extend_from_slice(&down_raw);

        let bundle = ModelBundle::discover_and_validate(&BundleInputSpec {
            extra_providers: vec![Arc::new(InMemoryStorageProvider::new("moe.gguf", buf))],
            discover_siblings: false,
            ..Default::default()
        })
        .unwrap();

        let exp_path =
            std::env::temp_dir().join(format!("pnpu_exp_test_{}.pnpu-exp", std::process::id()));
        let rep = build_expert_store_sidecar(&bundle, &exp_path).expect("build expert store");
        assert_eq!(rep.layers_packed, 1);
        assert_eq!(rep.total_experts, 4);
        assert_eq!(rep.file_bytes % 4096, 0);

        let reader = ExpertStoreReader::open_path(&exp_path).expect("open expert store");
        let mut scratch = vec![0u8; reader.max_expert_bytes()];
        let layout = reader
            .read_expert_into(0, 2, &mut scratch, true)
            .expect("read expert 2 verified");
        assert_eq!(
            &scratch[layout.gate_range.0..layout.gate_range.1],
            &gate_raw[2 * exp_bytes..3 * exp_bytes]
        );
        assert_eq!(
            &scratch[layout.up_range.0..layout.up_range.1],
            &up_raw[2 * exp_bytes..3 * exp_bytes]
        );
        assert_eq!(
            &scratch[layout.down_range.0..layout.down_range.1],
            &down_raw[2 * exp_bytes..3 * exp_bytes]
        );

        let _ = fs::remove_file(exp_path);
        let _ = g_exp_bytes;
    }
}
