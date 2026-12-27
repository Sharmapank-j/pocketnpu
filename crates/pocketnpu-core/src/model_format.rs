//! Extensible Model Format Registry supporting GGUF, SafeTensors, ONNX header discovery,
//! and PocketNPU binary stores with zero extra crate dependencies.

use std::io::{self, Read};
use std::path::Path;

use serde::Serialize;

use crate::gguf::parse_gguf_reader;
use crate::storage_provider::{LocalFileStorageProvider, StorageProvider};

const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;
const ONNX_PROBE_BYTES: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFormat {
    Gguf,
    SafeTensors,
    Onnx,
    PocketPack,
    ExpertStore,
    Unknown,
}

impl ModelFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gguf => "gguf",
            Self::SafeTensors => "safetensors",
            Self::Onnx => "onnx",
            Self::PocketPack => "pnpu_pack",
            Self::ExpertStore => "pnpu_exp",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelFormatTensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub byte_offset: u64,
    pub byte_len: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelFormatInspection {
    pub format: ModelFormat,
    pub executable_in_runtime: bool,
    pub total_file_bytes: u64,
    pub tensor_count: usize,
    pub metadata_entries: usize,
    pub arch_hint: Option<String>,
    pub sample_tensors: Vec<ModelFormatTensor>,
    pub note: String,
}

struct ProviderSeqReader<'a> {
    provider: &'a dyn StorageProvider,
    pos: u64,
}

impl<'a> Read for ProviderSeqReader<'a> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let len = self.provider.len();
        if self.pos >= len || buf.is_empty() {
            return Ok(0);
        }
        let avail = ((len - self.pos) as usize).min(buf.len());
        self.provider.read_at(self.pos, &mut buf[..avail])?;
        self.pos += avail as u64;
        Ok(avail)
    }
}

/// Sniff binary header magic & file structure from any `StorageProvider` (positional reads only).
pub fn sniff_provider_format(
    provider: &dyn StorageProvider,
    path_hint: Option<&str>,
) -> ModelFormat {
    let mut magic = [0u8; 8];
    if provider.len() >= 4 && provider.read_at(0, &mut magic[..4]).is_ok() {
        if &magic[..4] == b"GGUF" {
            return ModelFormat::Gguf;
        }
        if &magic[..4] == b"PNPU" {
            return ModelFormat::PocketPack;
        }
    }
    if provider.len() >= 8 && provider.read_at(0, &mut magic).is_ok() {
        if &magic == b"PNPUEXP1" {
            return ModelFormat::ExpertStore;
        }
        let header_len = u64::from_le_bytes(magic);
        if (2..=MAX_SAFETENSORS_HEADER_BYTES).contains(&header_len)
            && 8u64.saturating_add(header_len) <= provider.len()
        {
            let mut first = [0u8; 1];
            if provider.read_at(8, &mut first).is_ok() && first[0] == b'{' {
                return ModelFormat::SafeTensors;
            }
        }
    }
    if path_hint.is_some_and(|p| p.to_ascii_lowercase().ends_with(".onnx"))
        || looks_like_onnx_protobuf(provider)
    {
        return ModelFormat::Onnx;
    }
    ModelFormat::Unknown
}

fn looks_like_onnx_protobuf(provider: &dyn StorageProvider) -> bool {
    let take = (provider.len() as usize).min(ONNX_PROBE_BYTES);
    if take < 8 {
        return false;
    }
    let mut buf = vec![0u8; take];
    if provider.read_at(0, &mut buf).is_err() {
        return false;
    }
    buf[0] == 0x08
        && (buf.windows(7).any(|w| w == b"ai.onnx") || buf.windows(4).any(|w| w == b"onnx"))
}

struct JsonCursor<'a> {
    src: &'a [u8],
    i: usize,
}

impl<'a> JsonCursor<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.src.len() && self.src[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.i).copied()
    }

    fn expect(&mut self, ch: u8) -> io::Result<()> {
        self.skip_ws();
        if self.src.get(self.i).copied() == Some(ch) {
            self.i += 1;
            Ok(())
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("SafeTensors JSON expected '{}'", ch as char),
            ))
        }
    }

    fn read_str(&mut self) -> io::Result<String> {
        self.expect(b'"')?;
        let mut out = String::new();
        while self.i < self.src.len() {
            let b = self.src[self.i];
            self.i += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self.src.get(self.i).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "unterminated escape")
                    })?;
                    self.i += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b't' => out.push('\t'),
                        _ => out.push(esc as char),
                    }
                }
                c => out.push(c as char),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unterminated SafeTensors JSON string",
        ))
    }

    fn read_u64(&mut self) -> io::Result<u64> {
        self.skip_ws();
        let start = self.i;
        while self.i < self.src.len() && self.src[self.i].is_ascii_digit() {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.src[start..self.i])
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid utf8 int"))?;
        s.parse::<u64>()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid SafeTensors u64"))
    }

    fn read_u64_array(&mut self) -> io::Result<Vec<u64>> {
        self.expect(b'[')?;
        let mut vals = Vec::new();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(vals);
        }
        loop {
            vals.push(self.read_u64()?);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    break;
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "malformed SafeTensors u64 array",
                    ))
                }
            }
        }
        Ok(vals)
    }

    fn skip_any(&mut self) -> io::Result<()> {
        match self.peek() {
            Some(b'"') => {
                let _ = self.read_str()?;
                Ok(())
            }
            Some(b'{') => {
                self.i += 1;
                if self.peek() == Some(b'}') {
                    self.i += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.read_str()?;
                    self.expect(b':')?;
                    self.skip_any()?;
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(());
                        }
                        _ => {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "malformed JSON object",
                            ))
                        }
                    }
                }
            }
            Some(b'[') => {
                self.i += 1;
                if self.peek() == Some(b']') {
                    self.i += 1;
                    return Ok(());
                }
                loop {
                    self.skip_any()?;
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(());
                        }
                        _ => {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "malformed JSON array",
                            ))
                        }
                    }
                }
            }
            Some(_) => {
                while self.i < self.src.len()
                    && !matches!(self.src[self.i], b',' | b'}' | b']')
                    && !self.src[self.i].is_ascii_whitespace()
                {
                    self.i += 1;
                }
                Ok(())
            }
            None => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected EOF in SafeTensors JSON",
            )),
        }
    }
}

/// Parse SafeTensors JSON header + validate every `[start, end)` payload slice against file len.
pub fn inspect_safetensors_provider(
    provider: &dyn StorageProvider,
) -> io::Result<ModelFormatInspection> {
    if provider.len() < 10 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "SafeTensors file too short (<10 B)",
        ));
    }
    let mut len_bytes = [0u8; 8];
    provider.read_at(0, &mut len_bytes)?;
    let header_len = u64::from_le_bytes(len_bytes);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("SafeTensors header length {header_len} exceeds safe limit"),
        ));
    }
    let data_base = 8u64
        .checked_add(header_len)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "header offset overflow"))?;
    if data_base > provider.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "SafeTensors header extends past EOF",
        ));
    }

    let mut hdr_buf = vec![0u8; header_len as usize];
    provider.read_at(8, &mut hdr_buf)?;
    let mut c = JsonCursor {
        src: &hdr_buf,
        i: 0,
    };
    c.expect(b'{')?;

    let mut metadata_entries = 0usize;
    let mut arch_hint = None;
    let mut tensor_count = 0usize;
    let mut sample_tensors = Vec::new();

    if c.peek() != Some(b'}') {
        loop {
            let key = c.read_str()?;
            c.expect(b':')?;
            if key == "__metadata__" {
                c.expect(b'{')?;
                if c.peek() != Some(b'}') {
                    loop {
                        let mk = c.read_str()?;
                        c.expect(b':')?;
                        metadata_entries += 1;
                        if mk == "arch" || mk == "model_type" {
                            if c.peek() == Some(b'"') {
                                arch_hint = Some(c.read_str()?);
                            } else {
                                c.skip_any()?;
                            }
                        } else {
                            c.skip_any()?;
                        }
                        match c.peek() {
                            Some(b',') => c.i += 1,
                            Some(b'}') => {
                                c.i += 1;
                                break;
                            }
                            _ => {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "malformed __metadata__",
                                ))
                            }
                        }
                    }
                } else {
                    c.i += 1;
                }
            } else {
                c.expect(b'{')?;
                let mut dtype = String::new();
                let mut shape = Vec::new();
                let mut offsets: Option<[u64; 2]> = None;
                if c.peek() != Some(b'}') {
                    loop {
                        let fk = c.read_str()?;
                        c.expect(b':')?;
                        match fk.as_str() {
                            "dtype" => dtype = c.read_str()?,
                            "shape" => shape = c.read_u64_array()?,
                            "data_offsets" => {
                                let arr = c.read_u64_array()?;
                                if arr.len() != 2 {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        format!("SafeTensors '{key}' expected 2 data_offsets"),
                                    ));
                                }
                                offsets = Some([arr[0], arr[1]]);
                            }
                            _ => c.skip_any()?,
                        }
                        match c.peek() {
                            Some(b',') => c.i += 1,
                            Some(b'}') => {
                                c.i += 1;
                                break;
                            }
                            _ => {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    format!("malformed tensor entry '{key}'"),
                                ))
                            }
                        }
                    }
                } else {
                    c.i += 1;
                }
                let [rel_start, rel_end] = offsets.ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("SafeTensors tensor '{key}' missing data_offsets"),
                    )
                })?;
                if rel_end < rel_start {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("SafeTensors negative span for '{key}'"),
                    ));
                }
                let abs_end = data_base.checked_add(rel_end).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "SafeTensors span overflow")
                })?;
                if abs_end > provider.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("SafeTensors tensor '{key}' exceeds file length"),
                    ));
                }
                tensor_count += 1;
                if sample_tensors.len() < 16 {
                    sample_tensors.push(ModelFormatTensor {
                        name: key,
                        dtype,
                        shape,
                        byte_offset: data_base + rel_start,
                        byte_len: rel_end - rel_start,
                    });
                }
            }
            match c.peek() {
                Some(b',') => c.i += 1,
                Some(b'}') => {
                    break;
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "malformed SafeTensors root object",
                    ))
                }
            }
        }
    }

    Ok(ModelFormatInspection {
        format: ModelFormat::SafeTensors,
        executable_in_runtime: false,
        total_file_bytes: provider.len(),
        tensor_count,
        metadata_entries,
        arch_hint,
        sample_tensors,
        note: "SafeTensors index verified (bounds-checked); native execution runs GGUF quantized runtime tensors".to_string(),
    })
}

/// Inspect any local file using PocketNPU's extensible Model Format Registry (`GGUF`, `SafeTensors`, `ONNX`).
pub fn inspect_model_format_path(path: impl AsRef<Path>) -> Result<ModelFormatInspection, String> {
    let prov = LocalFileStorageProvider::open(path.as_ref()).map_err(|e| e.to_string())?;
    let path_str = path.as_ref().to_string_lossy();
    inspect_model_format_provider(&prov, Some(&path_str))
}

pub fn inspect_model_format_provider(
    provider: &dyn StorageProvider,
    path_hint: Option<&str>,
) -> Result<ModelFormatInspection, String> {
    match sniff_provider_format(provider, path_hint) {
        ModelFormat::Gguf => {
            let mut reader = ProviderSeqReader { provider, pos: 0 };
            let meta = parse_gguf_reader(&mut reader).map_err(|e| e.to_string())?;
            let sample_tensors = meta
                .tensors
                .iter()
                .take(16)
                .map(|t| ModelFormatTensor {
                    name: t.name.clone(),
                    dtype: t.quant_type.as_str().to_string(),
                    shape: t.dims.clone(),
                    byte_offset: meta.data_offset.saturating_add(t.relative_offset),
                    byte_len: t.byte_size.unwrap_or(0),
                })
                .collect();
            Ok(ModelFormatInspection {
                format: ModelFormat::Gguf,
                executable_in_runtime: meta.transformer_config().is_ok()
                    || meta.arch.eq_ignore_ascii_case("qwen4exp")
                    || meta.has_vision_encoder,
                total_file_bytes: provider.len(),
                tensor_count: meta.tensors.len(),
                metadata_entries: meta.tensors.len(),
                arch_hint: (!meta.arch.is_empty()).then_some(meta.arch.clone()),
                sample_tensors,
                note: "GGUF primary execution format".to_string(),
            })
        }
        ModelFormat::SafeTensors => inspect_safetensors_provider(provider).map_err(|e| e.to_string()),
        ModelFormat::Onnx => Ok(ModelFormatInspection {
            format: ModelFormat::Onnx,
            executable_in_runtime: false,
            total_file_bytes: provider.len(),
            tensor_count: 0,
            metadata_entries: 0,
            arch_hint: None,
            sample_tensors: Vec::new(),
            note: "ONNX protobuf header identified; graph execution currently supports GGUF runtime architectures".to_string(),
        }),
        ModelFormat::PocketPack => {
            let mut hdr = [0u8; 128];
            let read_len = hdr.len().min(provider.len() as usize);
            provider.read_at(0, &mut hdr[..read_len]).map_err(|e| e.to_string())?;
            if read_len >= 12 && &hdr[0..8] == b"PNPUPACK" {
                let ver = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
                let schema = if read_len >= 16 {
                    u32::from_le_bytes(hdr[12..16].try_into().unwrap())
                } else {
                    0
                };
                let isa_flags = if read_len >= 32 && ver >= 3 {
                    u64::from_le_bytes(hdr[24..32].try_into().unwrap())
                } else {
                    0
                };
                let tensor_count = if read_len >= 60 && ver >= 3 {
                    u32::from_le_bytes(hdr[56..60].try_into().unwrap()) as usize
                } else {
                    0
                };
                return Ok(ModelFormatInspection {
                    format: ModelFormat::PocketPack,
                    executable_in_runtime: false,
                    total_file_bytes: provider.len(),
                    tensor_count,
                    metadata_entries: 0,
                    arch_hint: Some(format!("pnpu_pack_v{ver}_s{schema}_isa{isa_flags:#x}")),
                    sample_tensors: Vec::new(),
                    note: format!("PocketNPU persistent SIMD sidecar v{ver} (schema {schema})"),
                });
            }
            Err(format!("invalid PocketPack header ({read_len} bytes)"))
        }
        other => Err(format!(
            "unsupported or unrecognized model format '{}' ({} bytes)",
            other.as_str(),
            provider.len()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage_provider::InMemoryStorageProvider;

    #[test]
    fn inspects_valid_safetensors_and_rejects_out_of_bounds_spans() {
        let header = br#"{"__metadata__":{"model_type":"llama"},"blk.0.weight":{"dtype":"F16","shape":[4,4],"data_offsets":[0,32]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0u8; 32]);

        let prov = InMemoryStorageProvider::new("model.safetensors", bytes);
        let rep = inspect_model_format_provider(&prov, Some("model.safetensors")).expect("inspect");
        assert_eq!(rep.format, ModelFormat::SafeTensors);
        assert_eq!(rep.tensor_count, 1);
        assert_eq!(rep.arch_hint.as_deref(), Some("llama"));
        assert!(!rep.executable_in_runtime);

        let mut bad = Vec::new();
        bad.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bad.extend_from_slice(header);
        let bad_prov = InMemoryStorageProvider::new("bad.safetensors", bad);
        assert!(inspect_model_format_provider(&bad_prov, None).is_err());
    }

    #[test]
    fn sniffs_onnx_protobuf_magic_safely() {
        let mut bytes = vec![0x08, 0x09, 0x12, 0x07];
        bytes.extend_from_slice(b"ai.onnx");
        bytes.resize(64, 0);
        let prov = InMemoryStorageProvider::new("model.onnx", bytes);
        let rep = inspect_model_format_provider(&prov, Some("model.onnx")).expect("onnx sniff");
        assert_eq!(rep.format, ModelFormat::Onnx);
        assert!(!rep.executable_in_runtime);
    }
}
