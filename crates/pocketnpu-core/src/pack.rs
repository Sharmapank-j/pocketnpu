//! Phase 4 Optional SIMD-Repacked Sidecar Format (`.pnpu-pack`).
//!
//! Eliminates unaligned `2B` `f16` block headers and interleaved 6-bit scale unpacking inside
//! `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, and `Q6_K` hot matmul loops by pre-decoding `f32` scales into
//! 16/64-byte aligned contiguous stripes, stored on disk and mapped zero-copy via `loader::map_path_checked`.

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use pocketnpu_hw::cpu::ArmIsaFeatures;
use pocketnpu_hw::memory::MemoryProfile;
use serde::Serialize;

use crate::kernels::{
    f16_to_f32, get_scale_min_k4, quantize_row_q8_0_into, quantize_row_q8_k_into, KernelError,
    Q8_0ActivationBlock, Q8_KActivationBlock,
};
use crate::loader::{
    map_path_checked, LoaderError, MappedGgufFile, MappingBacking, MemoryGatePolicy,
};
use crate::pool::ClusterPool;
use crate::quant::QuantType;

const PNPU_PACK_MAGIC: &[u8; 8] = b"PNPUPACK";
const PNPU_PACK_VERSION: u32 = 3;
pub const PNPU_PACK_SCHEMA_VERSION: u32 = 1;
pub const PNPU_PACK_HEADER_BYTES: usize = 128;
const PACK_PAYLOAD_ALIGN: usize = 4096;
pub const PNPU_PACK_FULL_SHA_THRESHOLD_BYTES: usize = 16 * 1024 * 1024;

pub const ISA_ARCH_SHIFT: u32 = 56;
pub const ISA_ARCH_GENERIC: u64 = 0;
pub const ISA_ARCH_AARCH64: u64 = 1;
pub const ISA_ARCH_X86_64: u64 = 2;

pub const ISA_ARM64_NEON: u64 = 1 << 0;
pub const ISA_ARM64_DOTPROD: u64 = 1 << 1;
pub const ISA_ARM64_I8MM: u64 = 1 << 2;
pub const ISA_ARM64_FP16: u64 = 1 << 3;
pub const ISA_ARM64_SVE: u64 = 1 << 4;
pub const ISA_ARM64_STRIPES_V1: u64 = 1 << 8;

pub const ISA_X86_AVX2: u64 = 1 << 0;
pub const ISA_X86_FMA: u64 = 1 << 1;
pub const ISA_X86_AVX_VNNI: u64 = 1 << 2;
pub const ISA_X86_AVX512: u64 = 1 << 3;
pub const ISA_X86_F16C: u64 = 1 << 4;
pub const ISA_X86_BMI2: u64 = 1 << 5;

#[derive(Debug)]
pub enum PackError {
    Io(io::Error),
    Loader(LoaderError),
    Kernel(KernelError),
    BadMagic,
    UnsupportedVersion(u32),
    IncompatibleSchema { found: u32, expected: u32 },
    IsaMismatch { pack_isa: u64, expected_isa: u64 },
    ModelMismatch(String),
    Cancelled,
    CorruptTable(String),
    TensorNotFound(String),
}

impl From<io::Error> for PackError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<LoaderError> for PackError {
    fn from(e: LoaderError) -> Self {
        Self::Loader(e)
    }
}

impl From<KernelError> for PackError {
    fn from(e: KernelError) -> Self {
        Self::Kernel(e)
    }
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "pack I/O error: {e}"),
            Self::Loader(e) => write!(f, "{e}"),
            Self::Kernel(e) => write!(f, "{e}"),
            Self::BadMagic => write!(f, "invalid .pnpu-pack magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported .pnpu-pack version {v}"),
            Self::IncompatibleSchema { found, expected } => write!(
                f,
                "incompatible .pnpu-pack schema version {found} (expected {expected})"
            ),
            Self::IsaMismatch {
                pack_isa,
                expected_isa,
            } => write!(
                f,
                ".pnpu-pack target ISA {pack_isa:#x} incompatible with host {expected_isa:#x}"
            ),
            Self::ModelMismatch(msg) => write!(f, ".pnpu-pack model mismatch: {msg}"),
            Self::Cancelled => write!(f, ".pnpu-pack build cancelled"),
            Self::CorruptTable(msg) => write!(f, "corrupt .pnpu-pack directory: {msg}"),
            Self::TensorNotFound(name) => write!(f, "packed tensor '{name}' not found"),
        }
    }
}

impl std::error::Error for PackError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PackLayoutKind {
    Contiguous = 0,
    Arm64StripeQ5 = 1,
    Arm64StripeQ6 = 2,
}

impl PackLayoutKind {
    fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Contiguous),
            1 => Some(Self::Arm64StripeQ5),
            2 => Some(Self::Arm64StripeQ6),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PackedTensorDesc {
    pub name: String,
    pub layout: PackLayoutKind,
    pub quant_type: QuantType,
    pub rows: usize,
    pub cols: usize,
    pub offset: usize,
    pub byte_len: usize,
    pub row_stride: usize,
    pub fnv1a_64: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PackBuildReport {
    pub out_path: String,
    pub pack_version: u32,
    pub pack_schema_version: u32,
    pub target_isa_flags: u64,
    pub cpu_tag: u64,
    pub gguf_fingerprint: u64,
    pub model_file_len: u64,
    pub model_sha256_hex: String,
    pub fast_guard_sha256_hex: String,
    pub total_gguf_tensors: usize,
    pub packed_tensors: usize,
    pub arm64_stripe_tensors: usize,
    pub skipped_fallback_tensors: usize,
    pub file_bytes: usize,
}

/// Zero-copy `mmap`-backed `.pnpu-pack` v3 reader.
pub struct MappedPnpuPack {
    pack_schema_version: u32,
    flags: u32,
    target_isa_flags: u64,
    cpu_tag: u64,
    model_file_len: u64,
    gguf_fingerprint: u64,
    model_sha256: [u8; 32],
    fast_guard_sha256: [u8; 32],
    tensors: Vec<PackedTensorDesc>,
    index: BTreeMap<String, usize>,
    backing: MappingBacking,
}

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    let rem = v % align;
    if rem == 0 {
        v
    } else {
        v + (align - rem)
    }
}

const PNPU_PACK_STREAM_CHUNK_BYTES: usize = 4 * 1024 * 1024;
const PACK_FLAG_LITTLE_ENDIAN: u32 = 1 << 0;
const PACK_FLAG_HAS_ARM64_STRIPES: u32 = 1 << 1;
const PACK_FLAG_HAS_CONTIGUOUS: u32 = 1 << 2;

pub const PNPU_Q5_STRIPE_BYTES: usize = 704;
pub const PNPU_Q6_STRIPE_BYTES: usize = 848;

pub fn hex_encode_32(digest: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

#[inline]
pub(crate) fn fnv1a_64_update(h: &mut u64, bytes: &[u8]) {
    let mut acc = *h;
    for &b in bytes {
        acc ^= b as u64;
        acc = acc.wrapping_mul(0x0100_0000_01b3);
    }
    *h = acc;
}

#[inline]
pub(crate) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_64_update(&mut h, bytes);
    h
}

pub fn isa_cpu_tag(isa: &ArmIsaFeatures) -> u64 {
    (isa.neon as u64)
        | ((isa.dotprod as u64) << 1)
        | ((isa.fp16 as u64) << 2)
        | ((isa.i8mm as u64) << 3)
        | ((isa.sve as u64) << 4)
}

pub fn arm64_isa_flags(isa: &ArmIsaFeatures) -> u64 {
    let mut bits = ISA_ARCH_AARCH64 << ISA_ARCH_SHIFT;
    if isa.neon {
        bits |= ISA_ARM64_NEON;
    }
    if isa.dotprod {
        bits |= ISA_ARM64_DOTPROD;
    }
    if isa.i8mm {
        bits |= ISA_ARM64_I8MM;
    }
    if isa.fp16 {
        bits |= ISA_ARM64_FP16;
    }
    if isa.sve {
        bits |= ISA_ARM64_SVE;
    }
    if isa.neon && isa.dotprod {
        bits |= ISA_ARM64_STRIPES_V1;
    }
    bits
}

#[cfg(target_arch = "x86_64")]
fn x86_host_isa_flags() -> u64 {
    let mut bits = ISA_ARCH_X86_64 << ISA_ARCH_SHIFT;
    if std::arch::is_x86_feature_detected!("avx2") {
        bits |= ISA_X86_AVX2;
    }
    if std::arch::is_x86_feature_detected!("fma") {
        bits |= ISA_X86_FMA;
    }
    if std::arch::is_x86_feature_detected!("avxvnni") {
        bits |= ISA_X86_AVX_VNNI;
    }
    if std::arch::is_x86_feature_detected!("avx512f") {
        bits |= ISA_X86_AVX512;
    }
    if std::arch::is_x86_feature_detected!("f16c") {
        bits |= ISA_X86_F16C;
    }
    if std::arch::is_x86_feature_detected!("bmi2") {
        bits |= ISA_X86_BMI2;
    }
    bits
}

/// Canonical `target_isa_flags` key for the active build host / caller `ArmIsaFeatures`.
pub fn host_isa_flags(isa: &ArmIsaFeatures) -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        arm64_isa_flags(isa)
    }
    #[cfg(target_arch = "x86_64")]
    {
        let _ = isa;
        x86_host_isa_flags()
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = isa;
        ISA_ARCH_GENERIC << ISA_ARCH_SHIFT
    }
}

/// Runtime-probed `target_isa_flags` without external `HardwareProfile` input.
pub fn runtime_host_isa_flags() -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        let mut bits = ISA_ARCH_AARCH64 << ISA_ARCH_SHIFT;
        let neon = std::arch::is_aarch64_feature_detected!("neon");
        let dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
        if neon {
            bits |= ISA_ARM64_NEON;
        }
        if dotprod {
            bits |= ISA_ARM64_DOTPROD;
        }
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            bits |= ISA_ARM64_I8MM;
        }
        if std::arch::is_aarch64_feature_detected!("fp16") {
            bits |= ISA_ARM64_FP16;
        }
        if std::arch::is_aarch64_feature_detected!("sve") {
            bits |= ISA_ARM64_SVE;
        }
        if neon && dotprod {
            bits |= ISA_ARM64_STRIPES_V1;
        }
        bits
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86_host_isa_flags()
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        ISA_ARCH_GENERIC << ISA_ARCH_SHIFT
    }
}

#[inline]
pub fn is_isa_flags_compatible(pack_isa: u64, host_isa: u64) -> bool {
    let pack_arch = pack_isa >> ISA_ARCH_SHIFT;
    let host_arch = host_isa >> ISA_ARCH_SHIFT;
    if pack_arch != host_arch {
        return false;
    }
    let mask = (1u64 << ISA_ARCH_SHIFT) - 1;
    let required = pack_isa & mask;
    let supported = host_isa & mask;
    (required & !supported) == 0
}

/// Exact row stride (bytes, multiple of 16) for a packed tensor row.
pub fn packed_row_stride(quant: QuantType, cols: usize) -> Option<usize> {
    match quant {
        QuantType::Q8_0 => {
            let nb = cols.div_ceil(32);
            align_up(nb * 4, 16).checked_add(nb.checked_mul(32)?)
        }
        QuantType::Q4_0 => {
            let nb = cols.div_ceil(32);
            align_up(nb * 4, 16).checked_add(nb.checked_mul(16)?)
        }
        QuantType::Q4_K => {
            let nb = cols.div_ceil(256);
            // d_scales ([f32; 8*nb]) + dmin_ms ([f32; 8*nb]) + qs ([u8; 128*nb])
            Some(nb * 32 + nb * 32 + nb * 128)
        }
        QuantType::Q5_K => {
            let nb = cols.div_ceil(256);
            // d_scales ([f32; 8*nb]) + dmin_ms ([f32; 8*nb]) + qh ([u8; 32*nb]) + qs ([u8; 128*nb])
            Some(nb * 32 + nb * 32 + nb * 32 + nb * 128)
        }
        QuantType::Q6_K => {
            let nb = cols.div_ceil(256);
            // d_scales ([f32; 16*nb]) + ql ([u8; 128*nb]) + qh ([u8; 64*nb])
            Some(nb * 64 + nb * 128 + nb * 64)
        }
        _ => None,
    }
}

/// Repack a slice of raw GGUF rows (`[rows, cols]`) into caller-provided `dst` (`rows * stride` bytes).
pub fn repack_rows_slice_into(
    quant: QuantType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    stride: usize,
    dst_all: &mut [u8],
) -> Result<(), PackError> {
    let raw_row_bytes = quant
        .tensor_nbytes(cols as u64)
        .ok_or(KernelError::UnsupportedQuant(quant))? as usize;
    let needed_raw = rows.checked_mul(raw_row_bytes).ok_or_else(|| {
        PackError::CorruptTable("raw slice byte size overflows address space".into())
    })?;
    if raw.len() < needed_raw {
        return Err(PackError::Kernel(KernelError::InvalidRowGeometry {
            quant,
            cols,
            expected_min_bytes: needed_raw,
            actual_bytes: raw.len(),
        }));
    }
    let needed_dst = rows.checked_mul(stride).ok_or_else(|| {
        PackError::CorruptTable("packed slice byte size overflows address space".into())
    })?;
    if dst_all.len() < needed_dst {
        return Err(PackError::CorruptTable(
            "destination buffer too small for packed row slice".into(),
        ));
    }

    match quant {
        QuantType::Q8_0 => {
            let nb = cols.div_ceil(32);
            let scales_bytes = align_up(nb * 4, 16);
            for r in 0..rows {
                let src = &raw[r * raw_row_bytes..(r + 1) * raw_row_bytes];
                let dst = &mut dst_all[r * stride..(r + 1) * stride];
                for b in 0..nb {
                    let sblk = &src[b * 34..(b + 1) * 34];
                    let d = f16_to_f32(u16::from_le_bytes([sblk[0], sblk[1]]));
                    dst[b * 4..(b + 1) * 4].copy_from_slice(&d.to_le_bytes());
                    dst[scales_bytes + b * 32..scales_bytes + (b + 1) * 32]
                        .copy_from_slice(&sblk[2..34]);
                }
            }
        }
        QuantType::Q4_0 => {
            let nb = cols.div_ceil(32);
            let scales_bytes = align_up(nb * 4, 16);
            for r in 0..rows {
                let src = &raw[r * raw_row_bytes..(r + 1) * raw_row_bytes];
                let dst = &mut dst_all[r * stride..(r + 1) * stride];
                for b in 0..nb {
                    let sblk = &src[b * 18..(b + 1) * 18];
                    let d = f16_to_f32(u16::from_le_bytes([sblk[0], sblk[1]]));
                    dst[b * 4..(b + 1) * 4].copy_from_slice(&d.to_le_bytes());
                    dst[scales_bytes + b * 16..scales_bytes + (b + 1) * 16]
                        .copy_from_slice(&sblk[2..18]);
                }
            }
        }
        QuantType::Q4_K => {
            let nb = cols.div_ceil(256);
            let d_bytes = nb * 32;
            let m_bytes = nb * 32;
            for r in 0..rows {
                let src = &raw[r * raw_row_bytes..(r + 1) * raw_row_bytes];
                let dst = &mut dst_all[r * stride..(r + 1) * stride];
                for b in 0..nb {
                    let sblk = &src[b * 144..(b + 1) * 144];
                    pack_k_scales_mins(dst, b, d_bytes, sblk);
                    dst[d_bytes + m_bytes + b * 128..d_bytes + m_bytes + (b + 1) * 128]
                        .copy_from_slice(&sblk[16..144]);
                }
            }
        }
        QuantType::Q5_K => {
            let nb = cols.div_ceil(256);
            let d_bytes = nb * 32;
            let m_bytes = nb * 32;
            let qh_bytes = nb * 32;
            for r in 0..rows {
                let src = &raw[r * raw_row_bytes..(r + 1) * raw_row_bytes];
                let dst = &mut dst_all[r * stride..(r + 1) * stride];
                for b in 0..nb {
                    let sblk = &src[b * 176..(b + 1) * 176];
                    pack_k_scales_mins(dst, b, d_bytes, sblk);
                    dst[d_bytes + m_bytes + b * 32..d_bytes + m_bytes + (b + 1) * 32]
                        .copy_from_slice(&sblk[16..48]);
                    dst[d_bytes + m_bytes + qh_bytes + b * 128
                        ..d_bytes + m_bytes + qh_bytes + (b + 1) * 128]
                        .copy_from_slice(&sblk[48..176]);
                }
            }
        }
        QuantType::Q6_K => {
            let nb = cols.div_ceil(256);
            let d_bytes = nb * 64;
            let ql_bytes = nb * 128;
            for r in 0..rows {
                let src = &raw[r * raw_row_bytes..(r + 1) * raw_row_bytes];
                let dst = &mut dst_all[r * stride..(r + 1) * stride];
                for b in 0..nb {
                    let sblk = &src[b * 210..(b + 1) * 210];
                    let d = f16_to_f32(u16::from_le_bytes([sblk[208], sblk[209]]));
                    for j in 0..16 {
                        let ds = d * (sblk[192 + j] as i8 as f32);
                        let soff = (b * 16 + j) * 4;
                        dst[soff..soff + 4].copy_from_slice(&ds.to_le_bytes());
                    }
                    dst[d_bytes + b * 128..d_bytes + (b + 1) * 128].copy_from_slice(&sblk[0..128]);
                    dst[d_bytes + ql_bytes + b * 64..d_bytes + ql_bytes + (b + 1) * 64]
                        .copy_from_slice(&sblk[128..192]);
                }
            }
        }
        other => return Err(PackError::Kernel(KernelError::UnsupportedQuant(other))),
    }
    Ok(())
}

/// Repack a single raw GGUF matrix (`[rows, cols]`) into SIMD-aligned `.pnpu-pack` bytes.
pub fn repack_matrix_bytes(
    quant: QuantType,
    raw: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, usize), PackError> {
    let stride = packed_row_stride(quant, cols).ok_or(KernelError::UnsupportedQuant(quant))?;
    let total = rows.checked_mul(stride).ok_or_else(|| {
        PackError::CorruptTable("packed matrix byte size overflows address space".into())
    })?;
    let mut out = vec![0u8; total];
    repack_rows_slice_into(quant, raw, rows, cols, stride, &mut out)?;
    Ok((out, stride))
}

fn pack_k_scales_mins(dst: &mut [u8], b: usize, d_bytes: usize, sblk: &[u8]) {
    let d = f16_to_f32(u16::from_le_bytes([sblk[0], sblk[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([sblk[2], sblk[3]]));
    let scales = &sblk[4..16];
    for j in 0..8 {
        let (sc, m) = get_scale_min_k4(j, scales);
        let ds = d * (sc as f32);
        let dm = dmin * (m as f32);
        let soff = (b * 8 + j) * 4;
        dst[soff..soff + 4].copy_from_slice(&ds.to_le_bytes());
        dst[d_bytes + soff..d_bytes + soff + 4].copy_from_slice(&dm.to_le_bytes());
    }
}

fn gguf_type_id(q: QuantType) -> u32 {
    match q {
        QuantType::Q4_0 => 2,
        QuantType::Q8_0 => 8,
        QuantType::Q4_K => 12,
        QuantType::Q5_K => 13,
        QuantType::Q6_K => 14,
        _ => u32::MAX,
    }
}

struct PackTmpGuard(Option<PathBuf>);

impl Drop for PackTmpGuard {
    fn drop(&mut self) {
        if let Some(ref path) = self.0 {
            let _ = fs::remove_file(path);
        }
    }
}

fn pack_q5_stripe_4rows_any(rows: [&[u8]; 4], dst: &mut [u8; PNPU_Q5_STRIPE_BYTES]) {
    #[cfg(target_arch = "aarch64")]
    {
        crate::kernels::stripes::stripe_q5_4rows(rows, dst);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        dst.fill(0);
        for (lane, row) in rows.iter().enumerate() {
            dst[lane * 2..lane * 2 + 2].copy_from_slice(&row[..2]);
            dst[8 + lane * 2..10 + lane * 2].copy_from_slice(&row[2..4]);
            let read = |pos: usize| u32::from_le_bytes(row[pos..pos + 4].try_into().unwrap());
            for group in 0..8 {
                let (sc, mn) = get_scale_min_k4(group, &row[4..16]);
                dst[16 + group * 4 + lane] |= sc;
                if group < 4 {
                    dst[48 + group * 4 + lane] |= mn;
                } else {
                    for pair in 0..3 {
                        dst[16 + pair * 16 + (group - 4) * 4 + lane] |=
                            ((mn >> (pair * 2)) & 3) << 6;
                    }
                }
                let value = |word: usize| {
                    let q = read(48 + (group / 2) * 32 + word * 4);
                    let high = read(16 + word * 4);
                    ((q >> (4 * (group % 2))) & 0x0f0f_0f0f)
                        | (((high >> group) & 0x0101_0101) << 4)
                };
                let base = 64 + group * 80 + lane * 4;
                let mut hi = 0u32;
                for j in 0..4 {
                    let upper = value(j + 4);
                    let bits = value(j) | ((upper & 0x0707_0707) << 5);
                    hi |= ((upper >> 3) & 0x0303_0303) << (2 * j);
                    dst[base + 16 * j..base + 16 * j + 4].copy_from_slice(&bits.to_le_bytes());
                }
                dst[base + 64..base + 68].copy_from_slice(&hi.to_le_bytes());
            }
        }
    }
}

fn pack_q6_stripe_4rows_any(rows: [&[u8]; 4], dst: &mut [u8; PNPU_Q6_STRIPE_BYTES]) {
    #[cfg(target_arch = "aarch64")]
    {
        crate::kernels::stripes::stripe_q6_4rows(rows, dst);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (lane, row) in rows.iter().enumerate() {
            let d = f16_to_f32(u16::from_le_bytes([row[208], row[209]]));
            dst[lane * 4..lane * 4 + 4].copy_from_slice(&d.to_le_bytes());
        }
        for g in 0..16 {
            let part = (g % 8) / 2;
            let offset = 16 * (g % 2);
            let low = (g / 8) * 64 + (part % 2) * 32 + offset;
            let high = 128 + (g / 8) * 32 + offset;
            let out_base = 80 + g * 48;
            for (lane, row) in rows.iter().enumerate() {
                dst[16 + 4 * g + lane] = row[192 + g];
                let mut codes = [0u8; 16];
                for k in 0..16 {
                    let q_byte = row[low + k];
                    let lo4 = if part < 2 { q_byte & 0x0f } else { q_byte >> 4 };
                    let hi2 = (row[high + k] >> (part * 2)) & 0x03;
                    codes[k] = lo4 | (hi2 << 4);
                }
                for k in 0..4 {
                    let out = out_base + lane * 4 + k;
                    dst[out] = ((codes[k] << 2) | (codes[8 + k] >> 4)) ^ 0x82;
                    dst[out + 16] = ((codes[4 + k] << 2) | (codes[12 + k] >> 4)) ^ 0x82;
                    dst[out + 32] = (codes[12 + k] & 0x0f) | ((codes[8 + k] & 0x0f) << 4);
                }
            }
        }
    }
}

fn expected_payload_geometry(
    layout: PackLayoutKind,
    quant: QuantType,
    rows: usize,
    cols: usize,
    row_stride: usize,
) -> Option<usize> {
    if rows == 0 || cols == 0 {
        return None;
    }
    match layout {
        PackLayoutKind::Contiguous => {
            if packed_row_stride(quant, cols) != Some(row_stride) {
                return None;
            }
            rows.checked_mul(row_stride)
        }
        PackLayoutKind::Arm64StripeQ5 => {
            if quant != QuantType::Q5_K
                || !rows.is_multiple_of(4)
                || !cols.is_multiple_of(256)
                || row_stride != PNPU_Q5_STRIPE_BYTES
            {
                return None;
            }
            (rows / 4)
                .checked_mul(cols / 256)?
                .checked_mul(PNPU_Q5_STRIPE_BYTES)
        }
        PackLayoutKind::Arm64StripeQ6 => {
            if quant != QuantType::Q6_K
                || !rows.is_multiple_of(4)
                || !cols.is_multiple_of(256)
                || row_stride != PNPU_Q6_STRIPE_BYTES
            {
                return None;
            }
            (rows / 4)
                .checked_mul(cols / 256)?
                .checked_mul(PNPU_Q6_STRIPE_BYTES)
        }
    }
}

/// Generate a persistent `.pnpu-pack` v3 sidecar via bounded-memory row streaming (max ~4 MiB scratch).
pub fn build_pnpu_pack_sidecar(
    mapped: &MappedGgufFile,
    out_path: &Path,
    isa: &ArmIsaFeatures,
    mem: &MemoryProfile,
    policy: MemoryGatePolicy,
) -> Result<PackBuildReport, PackError> {
    build_pnpu_pack_sidecar_for_target(
        mapped,
        out_path,
        host_isa_flags(isa),
        isa_cpu_tag(isa),
        mem,
        policy,
        || false,
    )
}

/// Cancellation-aware `.pnpu-pack` v3 sidecar builder using atomic temp-write + cleanup.
pub fn build_pnpu_pack_sidecar_cancellable<F>(
    mapped: &MappedGgufFile,
    out_path: &Path,
    isa: &ArmIsaFeatures,
    mem: &MemoryProfile,
    policy: MemoryGatePolicy,
    should_cancel: F,
) -> Result<PackBuildReport, PackError>
where
    F: FnMut() -> bool,
{
    build_pnpu_pack_sidecar_for_target(
        mapped,
        out_path,
        host_isa_flags(isa),
        isa_cpu_tag(isa),
        mem,
        policy,
        should_cancel,
    )
}

/// Target-ISA-explicit `.pnpu-pack` v3 sidecar builder with bounded memory & cancellation cleanup.
pub fn build_pnpu_pack_sidecar_for_target<F>(
    mapped: &MappedGgufFile,
    out_path: &Path,
    target_isa_flags: u64,
    cpu_tag: u64,
    mem: &MemoryProfile,
    policy: MemoryGatePolicy,
    mut should_cancel: F,
) -> Result<PackBuildReport, PackError>
where
    F: FnMut() -> bool,
{
    let model_file_len = mapped.file_len() as u64;
    let fast_guard_sha256 = mapped.fast_guard_sha256();
    let model_sha256 = mapped.sha256();
    let fp = mapped.content_fingerprint();
    let wants_arm64_stripes = (target_isa_flags >> ISA_ARCH_SHIFT) == ISA_ARCH_AARCH64
        && (target_isa_flags & ISA_ARM64_STRIPES_V1) != 0;

    struct PlannedTensor<'a> {
        name: &'a str,
        layout: PackLayoutKind,
        quant: QuantType,
        rows: usize,
        cols: usize,
        stride: usize,
        raw_row_bytes: usize,
        payload_len: usize,
    }

    let mut planned = Vec::new();
    let mut skipped = 0usize;
    let mut arm64_stripe_tensors = 0usize;
    let mut contiguous_tensors = 0usize;
    let mut max_unit_bytes = 0usize;
    let mut max_payload = 0usize;

    for desc in &mapped.meta().tensors {
        if should_cancel() {
            return Err(PackError::Cancelled);
        }
        let supported = matches!(
            desc.quant_type,
            QuantType::Q4_0 | QuantType::Q8_0 | QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K
        );
        if !supported || desc.dims.len() < 2 {
            skipped += 1;
            continue;
        }
        let cols = desc.dims[0] as usize;
        let rows = (desc.numel / (cols.max(1) as u64)) as usize;
        if cols == 0 || rows == 0 {
            skipped += 1;
            continue;
        }
        let (layout, stride, payload_len, unit_bytes) = if wants_arm64_stripes
            && desc.quant_type == QuantType::Q5_K
            && rows >= 4
            && rows.is_multiple_of(4)
            && cols >= 256
            && cols.is_multiple_of(256)
        {
            let blocks = cols / 256;
            let len = (rows / 4)
                .checked_mul(blocks)
                .and_then(|t| t.checked_mul(PNPU_Q5_STRIPE_BYTES))
                .ok_or_else(|| {
                    PackError::CorruptTable(format!("stripe size overflow for '{}'", desc.name))
                })?;
            arm64_stripe_tensors += 1;
            (
                PackLayoutKind::Arm64StripeQ5,
                PNPU_Q5_STRIPE_BYTES,
                len,
                blocks * PNPU_Q5_STRIPE_BYTES,
            )
        } else if wants_arm64_stripes
            && desc.quant_type == QuantType::Q6_K
            && rows >= 4
            && rows.is_multiple_of(4)
            && cols >= 256
            && cols.is_multiple_of(256)
        {
            let blocks = cols / 256;
            let len = (rows / 4)
                .checked_mul(blocks)
                .and_then(|t| t.checked_mul(PNPU_Q6_STRIPE_BYTES))
                .ok_or_else(|| {
                    PackError::CorruptTable(format!("stripe size overflow for '{}'", desc.name))
                })?;
            arm64_stripe_tensors += 1;
            (
                PackLayoutKind::Arm64StripeQ6,
                PNPU_Q6_STRIPE_BYTES,
                len,
                blocks * PNPU_Q6_STRIPE_BYTES,
            )
        } else {
            let s = packed_row_stride(desc.quant_type, cols)
                .ok_or(KernelError::UnsupportedQuant(desc.quant_type))?;
            let len = rows.checked_mul(s).ok_or_else(|| {
                PackError::CorruptTable(format!("packed size overflow for '{}'", desc.name))
            })?;
            contiguous_tensors += 1;
            (PackLayoutKind::Contiguous, s, len, s)
        };

        let raw_row_bytes =
            desc.quant_type
                .tensor_nbytes(cols as u64)
                .ok_or(KernelError::UnsupportedQuant(desc.quant_type))? as usize;
        let raw_needed = rows.checked_mul(raw_row_bytes).ok_or_else(|| {
            PackError::CorruptTable(format!("raw size overflow for '{}'", desc.name))
        })?;
        let view = mapped.weight_view(&desc.name)?;
        if view.bytes.len() < raw_needed {
            return Err(PackError::Kernel(KernelError::InvalidRowGeometry {
                quant: desc.quant_type,
                cols,
                expected_min_bytes: raw_needed,
                actual_bytes: view.bytes.len(),
            }));
        }
        max_unit_bytes = max_unit_bytes.max(unit_bytes);
        max_payload = max_payload.max(payload_len);
        planned.push(PlannedTensor {
            name: &desc.name,
            layout,
            quant: desc.quant_type,
            rows,
            cols,
            stride,
            raw_row_bytes,
            payload_len,
        });
    }

    let dir_bytes: usize = PNPU_PACK_HEADER_BYTES
        + planned
            .iter()
            .map(|c| 4 + c.name.len() + 4 + 4 + 8 * 6)
            .sum::<usize>();
    let scratch_bytes = max_payload
        .min(PNPU_PACK_STREAM_CHUNK_BYTES)
        .max(max_unit_bytes);
    let peak_heap_estimate = dir_bytes.saturating_add(scratch_bytes) as u64;
    MappedGgufFile::check_budget(peak_heap_estimate, mem, policy)?;

    let mut cursor = align_up(dir_bytes, PACK_PAYLOAD_ALIGN);
    let mut offsets = Vec::with_capacity(planned.len());
    for c in &planned {
        offsets.push(cursor);
        cursor = align_up(cursor + c.payload_len, PACK_PAYLOAD_ALIGN);
    }

    let flags: u32 = PACK_FLAG_LITTLE_ENDIAN
        | if arm64_stripe_tensors > 0 {
            PACK_FLAG_HAS_ARM64_STRIPES
        } else {
            0
        }
        | if contiguous_tensors > 0 {
            PACK_FLAG_HAS_CONTIGUOUS
        } else {
            0
        };

    let tmp_path = out_path.with_extension(format!("pnpu-pack.{}.tmp", std::process::id()));
    let mut tmp_guard = PackTmpGuard(Some(tmp_path.clone()));
    let mut hash_positions: Vec<u64> = Vec::with_capacity(planned.len());
    let mut hashes: Vec<u64> = Vec::with_capacity(planned.len());

    {
        let file = File::create(&tmp_path)?;
        let mut w = BufWriter::with_capacity(256 * 1024, file);
        w.write_all(PNPU_PACK_MAGIC)?;
        w.write_all(&PNPU_PACK_VERSION.to_le_bytes())?;
        w.write_all(&PNPU_PACK_SCHEMA_VERSION.to_le_bytes())?;
        w.write_all(&flags.to_le_bytes())?;
        w.write_all(&(PNPU_PACK_HEADER_BYTES as u32).to_le_bytes())?;
        w.write_all(&target_isa_flags.to_le_bytes())?;
        w.write_all(&cpu_tag.to_le_bytes())?;
        w.write_all(&model_file_len.to_le_bytes())?;
        w.write_all(&fp.to_le_bytes())?;
        w.write_all(&(planned.len() as u32).to_le_bytes())?;
        w.write_all(&(PACK_PAYLOAD_ALIGN as u32).to_le_bytes())?;
        w.write_all(&model_sha256)?;
        w.write_all(&fast_guard_sha256)?;

        let mut written = PNPU_PACK_HEADER_BYTES;
        for (c, &off) in planned.iter().zip(offsets.iter()) {
            let nb = c.name.as_bytes();
            w.write_all(&(nb.len() as u32).to_le_bytes())?;
            w.write_all(nb)?;
            w.write_all(&gguf_type_id(c.quant).to_le_bytes())?;
            w.write_all(&(c.layout as u32).to_le_bytes())?;
            w.write_all(&(c.rows as u64).to_le_bytes())?;
            w.write_all(&(c.cols as u64).to_le_bytes())?;
            w.write_all(&(off as u64).to_le_bytes())?;
            w.write_all(&(c.payload_len as u64).to_le_bytes())?;
            w.write_all(&(c.stride as u64).to_le_bytes())?;
            let hash_pos = (written + 4 + nb.len() + 8 + 40) as u64;
            hash_positions.push(hash_pos);
            w.write_all(&0u64.to_le_bytes())?;
            written += 4 + nb.len() + 8 + 48;
        }

        let mut chunk_buf = vec![0u8; scratch_bytes];
        let zero_pad = [0u8; PACK_PAYLOAD_ALIGN];

        for (c, &off) in planned.iter().zip(offsets.iter()) {
            let mut pad = off - written;
            while pad > 0 {
                let n = pad.min(zero_pad.len());
                w.write_all(&zero_pad[..n])?;
                written += n;
                pad -= n;
            }
            let view = mapped.weight_view(c.name)?;
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;

            match c.layout {
                PackLayoutKind::Contiguous => {
                    let chunk_rows = (scratch_bytes / c.stride.max(1)).clamp(1, c.rows);
                    let mut r = 0usize;
                    while r < c.rows {
                        if should_cancel() {
                            return Err(PackError::Cancelled);
                        }
                        let take_rows = (c.rows - r).min(chunk_rows);
                        let raw_start = r * c.raw_row_bytes;
                        let raw_end = (r + take_rows) * c.raw_row_bytes;
                        let dst_len = take_rows * c.stride;
                        repack_rows_slice_into(
                            c.quant,
                            &view.bytes[raw_start..raw_end],
                            take_rows,
                            c.cols,
                            c.stride,
                            &mut chunk_buf[..dst_len],
                        )?;
                        fnv1a_64_update(&mut h, &chunk_buf[..dst_len]);
                        w.write_all(&chunk_buf[..dst_len])?;
                        written += dst_len;
                        r += take_rows;
                    }
                }
                PackLayoutKind::Arm64StripeQ5 => {
                    let blocks = c.cols / 256;
                    let strip_bytes = blocks * PNPU_Q5_STRIPE_BYTES;
                    let chunk_strips = (scratch_bytes / strip_bytes.max(1)).clamp(1, c.rows / 4);
                    let mut tile_idx = 0usize;
                    let total_strips = c.rows / 4;
                    while tile_idx < total_strips {
                        if should_cancel() {
                            return Err(PackError::Cancelled);
                        }
                        let take_strips = (total_strips - tile_idx).min(chunk_strips);
                        let dst_len = take_strips * strip_bytes;
                        for s in 0..take_strips {
                            let r_base = (tile_idx + s) * 4;
                            let r0 = &view.bytes
                                [r_base * c.raw_row_bytes..(r_base + 1) * c.raw_row_bytes];
                            let r1 = &view.bytes
                                [(r_base + 1) * c.raw_row_bytes..(r_base + 2) * c.raw_row_bytes];
                            let r2 = &view.bytes
                                [(r_base + 2) * c.raw_row_bytes..(r_base + 3) * c.raw_row_bytes];
                            let r3 = &view.bytes
                                [(r_base + 3) * c.raw_row_bytes..(r_base + 4) * c.raw_row_bytes];
                            for b in 0..blocks {
                                let out_off = s * strip_bytes + b * PNPU_Q5_STRIPE_BYTES;
                                let dst_tile: &mut [u8; PNPU_Q5_STRIPE_BYTES] = (&mut chunk_buf
                                    [out_off..out_off + PNPU_Q5_STRIPE_BYTES])
                                    .try_into()
                                    .unwrap();
                                pack_q5_stripe_4rows_any(
                                    [
                                        &r0[b * 176..(b + 1) * 176],
                                        &r1[b * 176..(b + 1) * 176],
                                        &r2[b * 176..(b + 1) * 176],
                                        &r3[b * 176..(b + 1) * 176],
                                    ],
                                    dst_tile,
                                );
                            }
                        }
                        fnv1a_64_update(&mut h, &chunk_buf[..dst_len]);
                        w.write_all(&chunk_buf[..dst_len])?;
                        written += dst_len;
                        tile_idx += take_strips;
                    }
                }
                PackLayoutKind::Arm64StripeQ6 => {
                    let blocks = c.cols / 256;
                    let strip_bytes = blocks * PNPU_Q6_STRIPE_BYTES;
                    let chunk_strips = (scratch_bytes / strip_bytes.max(1)).clamp(1, c.rows / 4);
                    let mut tile_idx = 0usize;
                    let total_strips = c.rows / 4;
                    while tile_idx < total_strips {
                        if should_cancel() {
                            return Err(PackError::Cancelled);
                        }
                        let take_strips = (total_strips - tile_idx).min(chunk_strips);
                        let dst_len = take_strips * strip_bytes;
                        for s in 0..take_strips {
                            let r_base = (tile_idx + s) * 4;
                            let r0 = &view.bytes
                                [r_base * c.raw_row_bytes..(r_base + 1) * c.raw_row_bytes];
                            let r1 = &view.bytes
                                [(r_base + 1) * c.raw_row_bytes..(r_base + 2) * c.raw_row_bytes];
                            let r2 = &view.bytes
                                [(r_base + 2) * c.raw_row_bytes..(r_base + 3) * c.raw_row_bytes];
                            let r3 = &view.bytes
                                [(r_base + 3) * c.raw_row_bytes..(r_base + 4) * c.raw_row_bytes];
                            for b in 0..blocks {
                                let out_off = s * strip_bytes + b * PNPU_Q6_STRIPE_BYTES;
                                let dst_tile: &mut [u8; PNPU_Q6_STRIPE_BYTES] = (&mut chunk_buf
                                    [out_off..out_off + PNPU_Q6_STRIPE_BYTES])
                                    .try_into()
                                    .unwrap();
                                pack_q6_stripe_4rows_any(
                                    [
                                        &r0[b * 210..(b + 1) * 210],
                                        &r1[b * 210..(b + 1) * 210],
                                        &r2[b * 210..(b + 1) * 210],
                                        &r3[b * 210..(b + 1) * 210],
                                    ],
                                    dst_tile,
                                );
                            }
                        }
                        fnv1a_64_update(&mut h, &chunk_buf[..dst_len]);
                        w.write_all(&chunk_buf[..dst_len])?;
                        written += dst_len;
                        tile_idx += take_strips;
                    }
                }
            }
            hashes.push(h);
        }

        if should_cancel() {
            return Err(PackError::Cancelled);
        }
        let mut file = w.into_inner().map_err(io::Error::from)?;
        for (&pos, &h) in hash_positions.iter().zip(hashes.iter()) {
            file.seek(SeekFrom::Start(pos))?;
            file.write_all(&h.to_le_bytes())?;
        }
        file.sync_all()?;
    }
    if should_cancel() {
        return Err(PackError::Cancelled);
    }
    fs::rename(&tmp_path, out_path)?;
    tmp_guard.0 = None;

    Ok(PackBuildReport {
        out_path: out_path.to_string_lossy().into_owned(),
        pack_version: PNPU_PACK_VERSION,
        pack_schema_version: PNPU_PACK_SCHEMA_VERSION,
        target_isa_flags,
        cpu_tag,
        gguf_fingerprint: fp,
        model_file_len,
        model_sha256_hex: hex_encode_32(&model_sha256),
        fast_guard_sha256_hex: hex_encode_32(&fast_guard_sha256),
        total_gguf_tensors: mapped.meta().tensors.len(),
        packed_tensors: planned.len(),
        arm64_stripe_tensors,
        skipped_fallback_tensors: skipped,
        file_bytes: cursor,
    })
}

fn read_u32_at(slice: &[u8], off: &mut usize) -> Result<u32, PackError> {
    if *off + 4 > slice.len() {
        return Err(PackError::CorruptTable("truncated u32".into()));
    }
    let v = u32::from_le_bytes(slice[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(v)
}

fn read_u64_at(slice: &[u8], off: &mut usize) -> Result<u64, PackError> {
    if *off + 8 > slice.len() {
        return Err(PackError::CorruptTable("truncated u64".into()));
    }
    let v = u64::from_le_bytes(slice[*off..*off + 8].try_into().unwrap());
    *off += 8;
    Ok(v)
}

impl MappedPnpuPack {
    /// Open and zero-copy `mmap` an existing `.pnpu-pack` v3 sidecar with strict header/bounds validation.
    pub fn open(
        path: &str,
        mem: &MemoryProfile,
        policy: MemoryGatePolicy,
    ) -> Result<Self, PackError> {
        let backing = map_path_checked(path, mem, policy)?;
        let _ = backing.advise_sequential();
        let _ = backing.advise_hugepage();
        let data = backing.as_slice();
        if data.len() < PNPU_PACK_HEADER_BYTES || &data[0..8] != PNPU_PACK_MAGIC {
            return Err(PackError::BadMagic);
        }
        let mut off = 8usize;
        let version = read_u32_at(data, &mut off)?;
        if version != PNPU_PACK_VERSION {
            return Err(PackError::UnsupportedVersion(version));
        }
        let pack_schema_version = read_u32_at(data, &mut off)?;
        if pack_schema_version != PNPU_PACK_SCHEMA_VERSION {
            return Err(PackError::IncompatibleSchema {
                found: pack_schema_version,
                expected: PNPU_PACK_SCHEMA_VERSION,
            });
        }
        let flags = read_u32_at(data, &mut off)?;
        if (flags & PACK_FLAG_LITTLE_ENDIAN) == 0 {
            return Err(PackError::CorruptTable("missing little-endian flag".into()));
        }
        let header_bytes = read_u32_at(data, &mut off)?;
        if header_bytes as usize != PNPU_PACK_HEADER_BYTES {
            return Err(PackError::CorruptTable(format!(
                "invalid header size {header_bytes}"
            )));
        }
        let target_isa_flags = read_u64_at(data, &mut off)?;
        let cpu_tag = read_u64_at(data, &mut off)?;
        let model_file_len = read_u64_at(data, &mut off)?;
        let gguf_fingerprint = read_u64_at(data, &mut off)?;
        let tensor_count = read_u32_at(data, &mut off)? as usize;
        let payload_align = read_u32_at(data, &mut off)? as usize;
        if payload_align < 64 || !payload_align.is_power_of_two() {
            return Err(PackError::CorruptTable(format!(
                "invalid payload alignment {payload_align}"
            )));
        }
        let model_sha256: [u8; 32] = data[off..off + 32].try_into().unwrap();
        off += 32;
        let fast_guard_sha256: [u8; 32] = data[off..off + 32].try_into().unwrap();
        off += 32;

        // Each v3 directory entry has at least 61 bytes (60 fixed + >= 1 byte name).
        if tensor_count > (data.len() - off) / 61 {
            return Err(PackError::CorruptTable(
                "tensor count exceeds file size".into(),
            ));
        }
        let mut tensors = Vec::with_capacity(tensor_count);
        let mut index = BTreeMap::new();
        for idx in 0..tensor_count {
            let name_len = read_u32_at(data, &mut off)? as usize;
            if name_len == 0 || name_len > 1024 || name_len > data.len() - off {
                return Err(PackError::CorruptTable("invalid tensor name length".into()));
            }
            let name = std::str::from_utf8(&data[off..off + name_len])
                .map_err(|_| PackError::CorruptTable("non-UTF8 tensor name".into()))?
                .to_owned();
            off += name_len;
            let qid = read_u32_at(data, &mut off)?;
            let quant_type = QuantType::from_gguf_type(qid);
            if matches!(quant_type, QuantType::Unknown(_)) {
                return Err(PackError::CorruptTable(format!(
                    "unknown quant id {qid} for '{name}'"
                )));
            }
            let layout_raw = read_u32_at(data, &mut off)?;
            let layout = PackLayoutKind::from_u32(layout_raw).ok_or_else(|| {
                PackError::CorruptTable(format!("unknown layout {layout_raw} for '{name}'"))
            })?;
            let read_size = |off: &mut usize| {
                usize::try_from(read_u64_at(data, off)?)
                    .map_err(|_| PackError::CorruptTable("value exceeds address space".into()))
            };
            let rows = read_size(&mut off)?;
            let cols = read_size(&mut off)?;
            let offset = read_size(&mut off)?;
            let byte_len = read_size(&mut off)?;
            let row_stride = read_size(&mut off)?;
            let hash = read_u64_at(data, &mut off)?;
            if expected_payload_geometry(layout, quant_type, rows, cols, row_stride)
                != Some(byte_len)
                || !offset.is_multiple_of(payload_align)
                || offset
                    .checked_add(byte_len)
                    .is_none_or(|end| end > data.len())
            {
                return Err(PackError::CorruptTable(format!(
                    "invalid geometry or alignment for '{name}'"
                )));
            }
            if index.insert(name.clone(), idx).is_some() {
                return Err(PackError::CorruptTable(format!(
                    "duplicate tensor '{name}'"
                )));
            }
            tensors.push(PackedTensorDesc {
                name,
                layout,
                quant_type,
                rows,
                cols,
                offset,
                byte_len,
                row_stride,
                fnv1a_64: hash,
            });
        }

        let dir_aligned_min = align_up(off, payload_align);
        let mut ranges: Vec<_> = tensors
            .iter()
            .map(|t| (t.offset, t.offset + t.byte_len))
            .collect();
        ranges.sort_unstable();
        if ranges
            .first()
            .is_some_and(|range| range.0 < dir_aligned_min)
            || ranges.windows(2).any(|pair| pair[0].1 > pair[1].0)
        {
            return Err(PackError::CorruptTable(
                "overlapping or unaligned payload ranges".into(),
            ));
        }

        // Verify full payload checksums automatically for small sidecars (<= 16 MiB) without
        // penalizing cold launch latency on 100+ MiB sidecars (call `verify_payload_checksums` explicitly).
        let pack = Self {
            pack_schema_version,
            flags,
            target_isa_flags,
            cpu_tag,
            model_file_len,
            gguf_fingerprint,
            model_sha256,
            fast_guard_sha256,
            tensors,
            index,
            backing,
        };
        if pack.backing.as_slice().len() <= PNPU_PACK_FULL_SHA_THRESHOLD_BYTES {
            pack.verify_payload_checksums()?;
        }
        Ok(pack)
    }

    /// Explicitly verify every tensor's FNV1a-64 payload checksum across the mapped sidecar.
    pub fn verify_payload_checksums(&self) -> Result<(), PackError> {
        let data = self.backing.as_slice();
        for tensor in &self.tensors {
            if fnv1a_64(&data[tensor.offset..tensor.offset + tensor.byte_len]) != tensor.fnv1a_64 {
                return Err(PackError::CorruptTable(format!(
                    "payload checksum mismatch for '{}'",
                    tensor.name
                )));
            }
        }
        Ok(())
    }

    pub fn pack_schema_version(&self) -> u32 {
        self.pack_schema_version
    }

    pub fn flags(&self) -> u32 {
        self.flags
    }

    pub fn target_isa_flags(&self) -> u64 {
        self.target_isa_flags
    }

    pub fn model_file_len(&self) -> u64 {
        self.model_file_len
    }

    pub fn model_sha256(&self) -> [u8; 32] {
        self.model_sha256
    }

    pub fn fast_guard_sha256(&self) -> [u8; 32] {
        self.fast_guard_sha256
    }

    /// Fast binding gate validating `(model_sha256/fast_guard, target_isa_flags, pack_schema_version)`.
    /// Always checks full 256-bit `model_sha256` when `file_len <= 16 MiB` or `force_full_sha256`.
    pub fn verify_binding(
        &self,
        gguf: &MappedGgufFile,
        expected_isa_flags: u64,
        force_full_sha256: bool,
    ) -> Result<(), PackError> {
        if self.pack_schema_version != PNPU_PACK_SCHEMA_VERSION {
            return Err(PackError::IncompatibleSchema {
                found: self.pack_schema_version,
                expected: PNPU_PACK_SCHEMA_VERSION,
            });
        }
        if !is_isa_flags_compatible(self.target_isa_flags, expected_isa_flags) {
            return Err(PackError::IsaMismatch {
                pack_isa: self.target_isa_flags,
                expected_isa: expected_isa_flags,
            });
        }
        if self.model_file_len != gguf.file_len() as u64 {
            return Err(PackError::ModelMismatch(format!(
                "file length {} != {}",
                self.model_file_len,
                gguf.file_len()
            )));
        }
        if self.fast_guard_sha256 != gguf.fast_guard_sha256() {
            return Err(PackError::ModelMismatch(
                "fast_guard_sha256 mismatch".into(),
            ));
        }
        if force_full_sha256 || gguf.file_len() <= PNPU_PACK_FULL_SHA_THRESHOLD_BYTES {
            self.verify_full_model_sha256(gguf)?;
        }
        Ok(())
    }

    /// Explicit full-file FIPS 180-4 SHA-256 verification against `gguf`.
    pub fn verify_full_model_sha256(&self, gguf: &MappedGgufFile) -> Result<(), PackError> {
        if self.model_sha256 != gguf.sha256() {
            return Err(PackError::ModelMismatch("model_sha256 mismatch".into()));
        }
        Ok(())
    }

    pub fn cpu_tag(&self) -> u64 {
        self.cpu_tag
    }

    pub fn gguf_fingerprint(&self) -> u64 {
        self.gguf_fingerprint
    }

    pub fn backing_kind(&self) -> &'static str {
        self.backing.kind_label()
    }

    pub fn tensors(&self) -> &[PackedTensorDesc] {
        &self.tensors
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&PackedTensorDesc, &[u8]), PackError> {
        let &idx = self
            .index
            .get(name)
            .ok_or_else(|| PackError::TensorNotFound(name.to_string()))?;
        let d = &self.tensors[idx];
        let slice = &self.backing.as_slice()[d.offset..d.offset + d.byte_len];
        Ok((d, slice))
    }

    /// Execute `GEMV` directly against the `mmap`ped packed tensor payload.
    pub fn gemv(
        &self,
        name: &str,
        act_f32: &[f32],
        out: &mut [f32],
        pool: Option<&ClusterPool>,
        core_weights: Option<&[u32]>,
    ) -> Result<(), PackError> {
        let (desc, payload) = self.tensor_bytes(name)?;
        match desc.layout {
            PackLayoutKind::Contiguous => {
                packed_gemv(
                    desc.quant_type,
                    payload,
                    desc.rows,
                    desc.cols,
                    desc.row_stride,
                    act_f32,
                    out,
                    pool,
                    core_weights,
                )?;
            }
            PackLayoutKind::Arm64StripeQ5 | PackLayoutKind::Arm64StripeQ6 => {
                gemv_arm64_stripe(
                    desc.layout,
                    desc.quant_type,
                    payload,
                    desc.rows,
                    desc.cols,
                    act_f32,
                    out,
                    pool,
                )?;
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn gemv_arm64_stripe(
    layout: PackLayoutKind,
    quant: QuantType,
    payload: &[u8],
    rows: usize,
    cols: usize,
    act_f32: &[f32],
    out: &mut [f32],
    pool: Option<&ClusterPool>,
) -> Result<(), KernelError> {
    if act_f32.len() < cols {
        return Err(KernelError::LengthMismatch {
            expected: cols,
            actual: act_f32.len(),
        });
    }
    if out.len() < rows {
        return Err(KernelError::LengthMismatch {
            expected: rows,
            actual: out.len(),
        });
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            let sref = match layout {
                PackLayoutKind::Arm64StripeQ5 => {
                    crate::kernels::stripes::StripesRef::from_q5_bytes(payload, rows, cols)
                }
                PackLayoutKind::Arm64StripeQ6 => {
                    crate::kernels::stripes::StripesRef::from_q6_bytes(payload, rows, cols)
                }
                PackLayoutKind::Contiguous => None,
            };
            if let Some(mat) = sref {
                if crate::kernels::stripes::gemv_stripes_ref(mat, act_f32, out, pool) {
                    return Ok(());
                }
            }
        }
    }
    let _ = pool;
    let blocks = cols / 256;
    let mut a_blocks = vec![Q8_KActivationBlock::default(); blocks];
    quantize_row_q8_k_into(&act_f32[..blocks * 256], &mut a_blocks);
    match (layout, quant) {
        (PackLayoutKind::Arm64StripeQ5, QuantType::Q5_K) => {
            for tile in 0..(rows / 4) {
                let mut sums = [0.0f32; 4];
                for (b, a) in a_blocks.iter().enumerate() {
                    let w_off = (tile * blocks + b) * PNPU_Q5_STRIPE_BYTES;
                    let w = &payload[w_off..w_off + PNPU_Q5_STRIPE_BYTES];
                    for lane in 0..4 {
                        let d = f16_to_f32(u16::from_le_bytes([w[lane * 2], w[lane * 2 + 1]]));
                        let dmin =
                            f16_to_f32(u16::from_le_bytes([w[8 + lane * 2], w[8 + lane * 2 + 1]]));
                        for group in 0..8 {
                            let sc = (w[16 + group * 4 + lane] & 63) as i32;
                            let mn = if group < 4 {
                                (w[48 + group * 4 + lane] & 63) as i32
                            } else {
                                let g4 = group - 4;
                                ((w[16 + g4 * 4 + lane] >> 6) & 3) as i32
                                    | ((((w[32 + g4 * 4 + lane] >> 6) & 3) as i32) << 2)
                                    | ((((w[48 + g4 * 4 + lane] >> 6) & 3) as i32) << 4)
                            };
                            let qbase = 64 + group * 80 + lane * 4;
                            let hi = u32::from_le_bytes(
                                w[64 + group * 80 + 64 + lane * 4..][..4]
                                    .try_into()
                                    .unwrap(),
                            );
                            let mut acc = 0i32;
                            for j in 0..4 {
                                let word = u32::from_le_bytes(
                                    w[qbase + 16 * j..][..4].try_into().unwrap(),
                                );
                                let hi_j = (hi >> (2 * j)) & 0x0303_0303;
                                for k in 0..4 {
                                    let bval = ((word >> (8 * k)) & 0xff) as u8;
                                    let hb = ((hi_j >> (8 * k)) & 3) as u8;
                                    let q_lo = (bval & 31) as i32;
                                    let q_hi = ((bval >> 5) | (hb << 3)) as i32;
                                    acc += q_lo * (a.qs[32 * group + 4 * j + k] as i32);
                                    acc += q_hi * (a.qs[32 * group + 16 + 4 * j + k] as i32);
                                }
                            }
                            sums[lane] += d * a.d * ((acc * sc) as f32)
                                - dmin
                                    * a.d
                                    * ((mn * (a.bsums[2 * group] + a.bsums[2 * group + 1])) as f32);
                        }
                    }
                }
                for lane in 0..4 {
                    out[tile * 4 + lane] = sums[lane];
                }
            }
            Ok(())
        }
        (PackLayoutKind::Arm64StripeQ6, QuantType::Q6_K) => {
            for tile in 0..(rows / 4) {
                let mut sums = [0.0f32; 4];
                for (b, a) in a_blocks.iter().enumerate() {
                    let w_off = (tile * blocks + b) * PNPU_Q6_STRIPE_BYTES;
                    let w = &payload[w_off..w_off + PNPU_Q6_STRIPE_BYTES];
                    for lane in 0..4 {
                        let d = f32::from_le_bytes(w[lane * 4..lane * 4 + 4].try_into().unwrap());
                        let mut block_sum = 0i32;
                        for g in 0..16 {
                            let sc = w[16 + 4 * g + lane] as i8 as i32;
                            let p = 80 + g * 48 + lane * 4;
                            let mut acc = 0i32;
                            for k4 in 0..4 {
                                let a0 = w[p + k4];
                                let a1 = w[p + 16 + k4];
                                let h = w[p + 32 + k4];
                                let q0 = ((a0 as i8) >> 2) as i32;
                                let q1 = ((a1 as i8) >> 2) as i32;
                                let q2_raw = ((h >> 2) & 0x3f) | (a0 << 6);
                                let q3_raw = ((h << 2) & 0x3f) | (a1 << 6);
                                let q2 = ((q2_raw as i8) >> 2) as i32;
                                let q3 = ((q3_raw as i8) >> 2) as i32;
                                acc += q0 * (a.qs[16 * g + k4] as i32)
                                    + q1 * (a.qs[16 * g + 4 + k4] as i32)
                                    + q2 * (a.qs[16 * g + 8 + k4] as i32)
                                    + q3 * (a.qs[16 * g + 12 + k4] as i32);
                            }
                            block_sum += acc * sc;
                        }
                        sums[lane] += d * a.d * (block_sum as f32);
                    }
                }
                for lane in 0..4 {
                    out[tile * 4 + lane] = sums[lane];
                }
            }
            Ok(())
        }
        _ => Err(KernelError::UnsupportedQuant(quant)),
    }
}

#[cfg(test)]
mod phase2_v3_tests {
    use super::*;

    fn test_mem() -> MemoryProfile {
        pocketnpu_hw::HardwareProfile::collect().memory
    }

    fn test_tmp(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("pnpu_v3_{name}_{}.tmp", std::process::id()))
    }

    #[test]
    fn pnpu_pack_v3_validates_sha256_isa_schema_and_bounds() {
        let mem = test_mem();
        let isa = ArmIsaFeatures::default();
        let gguf_path = test_tmp("model.gguf");
        let pack_path = test_tmp("model.pnpu-pack");
        let _ = fs::remove_file(&gguf_path);
        let _ = fs::remove_file(&pack_path);

        let bytes = build_synthetic_multi_quant_gguf(16, 256);
        fs::write(&gguf_path, &bytes).unwrap();
        let mapped =
            MappedGgufFile::open(gguf_path.to_str().unwrap(), &mem, MemoryGatePolicy::Safe)
                .unwrap();
        let rep = build_pnpu_pack_sidecar(&mapped, &pack_path, &isa, &mem, MemoryGatePolicy::Safe)
            .unwrap();
        assert_eq!(rep.pack_version, 3);
        assert_eq!(rep.pack_schema_version, PNPU_PACK_SCHEMA_VERSION);
        assert_eq!(rep.model_file_len, bytes.len() as u64);

        let pack = MappedPnpuPack::open(pack_path.to_str().unwrap(), &mem, MemoryGatePolicy::Safe)
            .unwrap();
        assert!(pack
            .verify_binding(&mapped, host_isa_flags(&isa), true)
            .is_ok());

        for d in pack.tensors() {
            assert_eq!(d.offset % 4096, 0, "unaligned offset for {}", d.name);
        }

        let wrong_isa = (ISA_ARCH_GENERIC << ISA_ARCH_SHIFT) | 0xdead;
        assert!(matches!(
            pack.verify_binding(&mapped, wrong_isa, false),
            Err(PackError::IsaMismatch { .. })
        ));

        let mut raw_pack = fs::read(&pack_path).unwrap();
        let bad_schema = test_tmp("bad_schema.pnpu-pack");
        raw_pack[12..16].copy_from_slice(&99u32.to_le_bytes());
        fs::write(&bad_schema, &raw_pack).unwrap();
        assert!(matches!(
            MappedPnpuPack::open(bad_schema.to_str().unwrap(), &mem, MemoryGatePolicy::Safe),
            Err(PackError::IncompatibleSchema { found: 99, .. })
        ));
        raw_pack[12..16].copy_from_slice(&PNPU_PACK_SCHEMA_VERSION.to_le_bytes());

        raw_pack[8..12].copy_from_slice(&2u32.to_le_bytes());
        fs::write(&bad_schema, &raw_pack).unwrap();
        assert!(matches!(
            MappedPnpuPack::open(bad_schema.to_str().unwrap(), &mem, MemoryGatePolicy::Safe),
            Err(PackError::UnsupportedVersion(2))
        ));

        fs::write(&bad_schema, b"PNPUPACK\x03\x00\x00\x00").unwrap();
        assert!(matches!(
            MappedPnpuPack::open(bad_schema.to_str().unwrap(), &mem, MemoryGatePolicy::Safe),
            Err(PackError::BadMagic)
        ));

        let mut mutated = bytes.clone();
        let first =
            mapped.meta().tensors[0].relative_offset as usize + mapped.meta().data_offset as usize;
        mutated[first + 7] ^= 0xff;
        let gguf2_path = test_tmp("model_mut.gguf");
        fs::write(&gguf2_path, &mutated).unwrap();
        let mapped2 =
            MappedGgufFile::open(gguf2_path.to_str().unwrap(), &mem, MemoryGatePolicy::Safe)
                .unwrap();
        assert!(matches!(
            pack.verify_binding(&mapped2, host_isa_flags(&isa), false),
            Err(PackError::ModelMismatch(_))
        ));

        drop(pack);
        drop(mapped);
        drop(mapped2);
        let _ = fs::remove_file(&gguf_path);
        let _ = fs::remove_file(&gguf2_path);
        let _ = fs::remove_file(&pack_path);
        let _ = fs::remove_file(&bad_schema);
    }

    #[test]
    fn pnpu_pack_v3_cancel_leaves_existing_and_no_temp() {
        let mem = test_mem();
        let isa = ArmIsaFeatures::default();
        let gguf_path = test_tmp("cancel_src.gguf");
        let pack_path = test_tmp("cancel_dst.pnpu-pack");
        let _ = fs::remove_file(&gguf_path);
        let _ = fs::remove_file(&pack_path);

        let bytes = build_synthetic_multi_quant_gguf(16, 256);
        fs::write(&gguf_path, &bytes).unwrap();
        let mapped =
            MappedGgufFile::open(gguf_path.to_str().unwrap(), &mem, MemoryGatePolicy::Safe)
                .unwrap();

        let mut calls = 0usize;
        let res = build_pnpu_pack_sidecar_cancellable(
            &mapped,
            &pack_path,
            &isa,
            &mem,
            MemoryGatePolicy::Safe,
            || {
                calls += 1;
                calls >= 2
            },
        );
        assert!(matches!(res, Err(PackError::Cancelled)));
        assert!(!pack_path.exists());
        let expected_tmp =
            pack_path.with_extension(format!("pnpu-pack.{}.tmp", std::process::id()));
        assert!(!expected_tmp.exists());

        drop(mapped);
        let _ = fs::remove_file(&gguf_path);
    }

    #[test]
    fn pnpu_pack_v3_arm64_stripe_q5_and_q6_match_raw_gemv() {
        let mem = test_mem();
        let gguf_path = test_tmp("arm64_stripe_src.gguf");
        let pack_path = test_tmp("arm64_stripe_dst.pnpu-pack");
        let _ = fs::remove_file(&gguf_path);
        let _ = fs::remove_file(&pack_path);

        let bytes = build_synthetic_multi_quant_gguf(16, 256);
        fs::write(&gguf_path, &bytes).unwrap();
        let mapped =
            MappedGgufFile::open(gguf_path.to_str().unwrap(), &mem, MemoryGatePolicy::Safe)
                .unwrap();

        let arm64_target = (ISA_ARCH_AARCH64 << ISA_ARCH_SHIFT)
            | ISA_ARM64_NEON
            | ISA_ARM64_DOTPROD
            | ISA_ARM64_STRIPES_V1;
        let rep = build_pnpu_pack_sidecar_for_target(
            &mapped,
            &pack_path,
            arm64_target,
            0x3,
            &mem,
            MemoryGatePolicy::Safe,
            || false,
        )
        .unwrap();
        assert!(
            rep.packed_tensors >= 3,
            "expected multi-quant tensors packed, got {}",
            rep.packed_tensors
        );

        let pack = MappedPnpuPack::open(pack_path.to_str().unwrap(), &mem, MemoryGatePolicy::Safe)
            .unwrap();
        let act: Vec<f32> = (0..256)
            .map(|i| ((i * 29 % 71) as f32 - 35.0) / 19.0)
            .collect();

        // Also explicitly pack 8x256 synthetic Q5_K and Q6_K payloads via stripe builders and verify GEMV!
        let mut q5_raw = vec![0u8; 8 * 176];
        let mut q6_raw = vec![0u8; 8 * 210];
        for (i, b) in q5_raw.iter_mut().enumerate() {
            *b = ((i * 73 + 17) & 0xff) as u8;
        }
        for r in 0..8 {
            q5_raw[r * 176..r * 176 + 4].copy_from_slice(&[0x00, 0x38, 0x00, 0x34]);
            // fp16 d=0.5, dmin=0.25
        }
        for (i, b) in q6_raw.iter_mut().enumerate() {
            *b = ((i * 53 + 9) & 0xff) as u8;
        }
        for r in 0..8 {
            q6_raw[r * 210 + 208..r * 210 + 210].copy_from_slice(&[0x00, 0x38]);
            // fp16 d=0.5
        }

        let mut q5_striped = vec![0u8; 2 * PNPU_Q5_STRIPE_BYTES];
        let mut q6_striped = vec![0u8; 2 * PNPU_Q6_STRIPE_BYTES];
        for tile in 0..2 {
            let r0 = &q5_raw[(tile * 4) * 176..(tile * 4 + 1) * 176];
            let r1 = &q5_raw[(tile * 4 + 1) * 176..(tile * 4 + 2) * 176];
            let r2 = &q5_raw[(tile * 4 + 2) * 176..(tile * 4 + 3) * 176];
            let r3 = &q5_raw[(tile * 4 + 3) * 176..(tile * 4 + 4) * 176];
            let dst: &mut [u8; PNPU_Q5_STRIPE_BYTES] = (&mut q5_striped
                [tile * PNPU_Q5_STRIPE_BYTES..(tile + 1) * PNPU_Q5_STRIPE_BYTES])
                .try_into()
                .unwrap();
            pack_q5_stripe_4rows_any([r0, r1, r2, r3], dst);

            let s0 = &q6_raw[(tile * 4) * 210..(tile * 4 + 1) * 210];
            let s1 = &q6_raw[(tile * 4 + 1) * 210..(tile * 4 + 2) * 210];
            let s2 = &q6_raw[(tile * 4 + 2) * 210..(tile * 4 + 3) * 210];
            let s3 = &q6_raw[(tile * 4 + 3) * 210..(tile * 4 + 4) * 210];
            let dst6: &mut [u8; PNPU_Q6_STRIPE_BYTES] = (&mut q6_striped
                [tile * PNPU_Q6_STRIPE_BYTES..(tile + 1) * PNPU_Q6_STRIPE_BYTES])
                .try_into()
                .unwrap();
            pack_q6_stripe_4rows_any([s0, s1, s2, s3], dst6);
        }
        let mut raw_q5_out = vec![0.0f32; 8];
        let mut st_q5_out = vec![0.0f32; 8];
        crate::kernels::quantized_gemm(
            QuantType::Q5_K,
            &q5_raw,
            8,
            256,
            &act,
            1,
            &mut raw_q5_out,
            None,
            None,
        )
        .unwrap();
        gemv_arm64_stripe(
            PackLayoutKind::Arm64StripeQ5,
            QuantType::Q5_K,
            &q5_striped,
            8,
            256,
            &act,
            &mut st_q5_out,
            None,
        )
        .unwrap();
        for i in 0..8 {
            assert!(
                (raw_q5_out[i] - st_q5_out[i]).abs() <= 1e-2,
                "q5 row {i}: {} vs {}",
                raw_q5_out[i],
                st_q5_out[i]
            );
        }
        let mut raw_q6_out = vec![0.0f32; 8];
        let mut st_q6_out = vec![0.0f32; 8];
        crate::kernels::quantized_gemm(
            QuantType::Q6_K,
            &q6_raw,
            8,
            256,
            &act,
            1,
            &mut raw_q6_out,
            None,
            None,
        )
        .unwrap();
        gemv_arm64_stripe(
            PackLayoutKind::Arm64StripeQ6,
            QuantType::Q6_K,
            &q6_striped,
            8,
            256,
            &act,
            &mut st_q6_out,
            None,
        )
        .unwrap();
        for i in 0..8 {
            assert!(
                (raw_q6_out[i] - st_q6_out[i]).abs() <= 1e-2,
                "q6 row {i}: {} vs {}",
                raw_q6_out[i],
                st_q6_out[i]
            );
        }

        for desc in pack.tensors() {
            let raw = mapped.weight_view(&desc.name).unwrap();
            let mut raw_out = vec![0.0f32; desc.rows];
            crate::kernels::quantized_gemm(
                desc.quant_type,
                raw.bytes,
                desc.rows,
                desc.cols,
                &act,
                1,
                &mut raw_out,
                None,
                None,
            )
            .unwrap();
            let mut stripe_out = vec![0.0f32; desc.rows];
            pack.gemv(&desc.name, &act, &mut stripe_out, None, None)
                .unwrap();
            for (i, (&a, &b)) in raw_out.iter().zip(stripe_out.iter()).enumerate() {
                let diff = (a - b).abs();
                assert!(
                    diff <= 1e-2 + a.abs() * 1e-4,
                    "tensor {} row {i}: raw={a} stripe={b} diff={diff}",
                    desc.name
                );
            }
        }

        drop(pack);
        drop(mapped);
        let _ = fs::remove_file(&gguf_path);
        let _ = fs::remove_file(&pack_path);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn read_f32_ptr(p: *const u8) -> f32 {
    f32::from_le_bytes([*p, *p.add(1), *p.add(2), *p.add(3)])
}

/// Fast dot product on a packed `Q8_0` row (`scales_f32` + contiguous `qs` bytes).
pub fn vec_dot_packed_q8_0(row: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_packed_q8_0_dotprod(row, act, cols) };
        }
    }
    vec_dot_packed_q8_0_scalar(row, act, cols)
}

pub fn vec_dot_packed_q8_0_scalar(row: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    let nb = cols.div_ceil(32);
    let scales_bytes = align_up(nb * 4, 16);
    let q_base = &row[scales_bytes..];
    let mut sumf = 0.0f32;
    for (b, a) in act.iter().enumerate().take(nb) {
        let d = f32::from_le_bytes(row[b * 4..b * 4 + 4].try_into().unwrap());
        let qp = &q_base[b * 32..(b + 1) * 32];
        let mut sumi = 0i32;
        for j in 0..32 {
            sumi += (qp[j] as i8 as i32) * (a.qs[j] as i32);
        }
        sumf += d * a.d * (sumi as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_packed_q8_0_dotprod(row: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let scales_bytes = align_up(nb * 4, 16);
    let sp = row.as_ptr();
    let qp = sp.add(scales_bytes).cast::<i8>();
    let mut sumf = 0.0f32;
    let z = vdupq_n_s32(0);
    for (b, a) in act.iter().enumerate().take(nb) {
        let wb = qp.add(b * 32);
        if b + 4 < nb {
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) wb.add(128), options(nostack, readonly, preserves_flags));
        }
        let d = read_f32_ptr(sp.add(b * 4));
        let ap = a.qs.as_ptr();
        let acc = vdotq_s32(
            vdotq_s32(z, vld1q_s8(wb), vld1q_s8(ap)),
            vld1q_s8(wb.add(16)),
            vld1q_s8(ap.add(16)),
        );
        sumf += d * a.d * (vaddvq_s32(acc) as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot4_packed_q8_0_dotprod(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let scales_bytes = align_up(nb * 4, 16);
    let sp0 = r0.as_ptr();
    let sp1 = r1.as_ptr();
    let sp2 = r2.as_ptr();
    let sp3 = r3.as_ptr();
    let qp0 = sp0.add(scales_bytes).cast::<i8>();
    let qp1 = sp1.add(scales_bytes).cast::<i8>();
    let qp2 = sp2.add(scales_bytes).cast::<i8>();
    let qp3 = sp3.add(scales_bytes).cast::<i8>();
    let mut sum_v = vdupq_n_f32(0.0);
    let z = vdupq_n_s32(0);
    for (b, a) in act.iter().enumerate().take(nb) {
        let qoff = b * 32;
        let w0 = qp0.add(qoff);
        let w1 = qp1.add(qoff);
        let w2 = qp2.add(qoff);
        let w3 = qp3.add(qoff);
        if b + 4 < nb {
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) w0.add(128), options(nostack, readonly, preserves_flags));
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) w1.add(128), options(nostack, readonly, preserves_flags));
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) w2.add(128), options(nostack, readonly, preserves_flags));
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) w3.add(128), options(nostack, readonly, preserves_flags));
        }
        let ap = a.qs.as_ptr();
        let va0 = vld1q_s8(ap);
        let va1 = vld1q_s8(ap.add(16));
        let acc0 = vdotq_s32(vdotq_s32(z, vld1q_s8(w0), va0), vld1q_s8(w0.add(16)), va1);
        let acc1 = vdotq_s32(vdotq_s32(z, vld1q_s8(w1), va0), vld1q_s8(w1.add(16)), va1);
        let acc2 = vdotq_s32(vdotq_s32(z, vld1q_s8(w2), va0), vld1q_s8(w2.add(16)), va1);
        let acc3 = vdotq_s32(vdotq_s32(z, vld1q_s8(w3), va0), vld1q_s8(w3.add(16)), va1);
        let dots4 = vpaddq_s32(vpaddq_s32(acc0, acc1), vpaddq_s32(acc2, acc3));
        let soff = b * 4;
        let d_vec = vsetq_lane_f32::<3>(
            read_f32_ptr(sp3.add(soff)),
            vsetq_lane_f32::<2>(
                read_f32_ptr(sp2.add(soff)),
                vsetq_lane_f32::<1>(
                    read_f32_ptr(sp1.add(soff)),
                    vdupq_n_f32(read_f32_ptr(sp0.add(soff))),
                ),
            ),
        );
        let scale = vmulq_f32(d_vec, vdupq_n_f32(a.d));
        sum_v = vaddq_f32(sum_v, vmulq_f32(scale, vcvtq_f32_s32(dots4)));
    }
    let mut out = [0.0f32; 4];
    vst1q_f32(out.as_mut_ptr(), sum_v);
    out
}

pub fn vec_dot4_packed_q8_0(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot4_packed_q8_0_dotprod(r0, r1, r2, r3, act, cols) };
        }
    }
    [
        vec_dot_packed_q8_0(r0, act, cols),
        vec_dot_packed_q8_0(r1, act, cols),
        vec_dot_packed_q8_0(r2, act, cols),
        vec_dot_packed_q8_0(r3, act, cols),
    ]
}

/// Fast dot product on a packed `Q4_0` row (`scales_f32` + contiguous nibble blocks).
pub fn vec_dot_packed_q4_0(row: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_packed_q4_0_dotprod(row, act, cols) };
        }
    }
    vec_dot_packed_q4_0_scalar(row, act, cols)
}

pub fn vec_dot_packed_q4_0_scalar(row: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    let nb = cols.div_ceil(32);
    let scales_bytes = align_up(nb * 4, 16);
    let q_base = &row[scales_bytes..];
    let mut sumf = 0.0f32;
    for (b, a) in act.iter().enumerate().take(nb) {
        let d = f32::from_le_bytes(row[b * 4..b * 4 + 4].try_into().unwrap());
        let qp = &q_base[b * 16..(b + 1) * 16];
        let mut sumi = 0i32;
        for j in 0..16 {
            let v = qp[j];
            sumi += ((v & 0x0F) as i32 - 8) * (a.qs[j] as i32)
                + ((v >> 4) as i32 - 8) * (a.qs[j + 16] as i32);
        }
        sumf += d * a.d * (sumi as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_packed_q4_0_dotprod(row: &[u8], act: &[Q8_0ActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let scales_bytes = align_up(nb * 4, 16);
    let sp = row.as_ptr();
    let qp = sp.add(scales_bytes);
    let mask0f = vdupq_n_u8(0x0F);
    let z = vdupq_n_s32(0);
    let mut sumf = 0.0f32;
    for (b, a) in act.iter().enumerate().take(nb) {
        let qblk = qp.add(b * 16);
        if b + 8 < nb {
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) qblk.add(128), options(nostack, readonly, preserves_flags));
        }
        let d = read_f32_ptr(sp.add(b * 4));
        let raw = vld1q_u8(qblk);
        let ap = a.qs.as_ptr();
        let va0 = vld1q_s8(ap);
        let va1 = vld1q_s8(ap.add(16));
        let sum_a = vaddvq_s16(vaddq_s16(vpaddlq_s8(va0), vpaddlq_s8(va1))) as i32;
        let acc = vdotq_s32(
            vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(raw, mask0f)), va0),
            vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)),
            va1,
        );
        sumf += d * a.d * ((vaddvq_s32(acc) - (sum_a << 3)) as f32);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot4_packed_q4_0_dotprod(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(32);
    let scales_bytes = align_up(nb * 4, 16);
    let sp0 = r0.as_ptr();
    let sp1 = r1.as_ptr();
    let sp2 = r2.as_ptr();
    let sp3 = r3.as_ptr();
    let qp0 = sp0.add(scales_bytes);
    let qp1 = sp1.add(scales_bytes);
    let qp2 = sp2.add(scales_bytes);
    let qp3 = sp3.add(scales_bytes);
    let mask0f = vdupq_n_u8(0x0F);
    let z = vdupq_n_s32(0);
    let mut sum_v = vdupq_n_f32(0.0);
    for (b, a) in act.iter().enumerate().take(nb) {
        let qoff = b * 16;
        let w0 = qp0.add(qoff);
        let w1 = qp1.add(qoff);
        let w2 = qp2.add(qoff);
        let w3 = qp3.add(qoff);
        if b + 8 < nb {
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) w0.add(128), options(nostack, readonly, preserves_flags));
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) w1.add(128), options(nostack, readonly, preserves_flags));
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) w2.add(128), options(nostack, readonly, preserves_flags));
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) w3.add(128), options(nostack, readonly, preserves_flags));
        }
        let ap = a.qs.as_ptr();
        let va0 = vld1q_s8(ap);
        let va1 = vld1q_s8(ap.add(16));
        let sum_a = vaddvq_s16(vaddq_s16(vpaddlq_s8(va0), vpaddlq_s8(va1))) as i32;
        let bias_v = vdupq_n_s32(sum_a << 3);

        let raw0 = vld1q_u8(w0);
        let raw1 = vld1q_u8(w1);
        let raw2 = vld1q_u8(w2);
        let raw3 = vld1q_u8(w3);

        let acc0 = vdotq_s32(
            vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(raw0, mask0f)), va0),
            vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw0)),
            va1,
        );
        let acc1 = vdotq_s32(
            vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(raw1, mask0f)), va0),
            vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw1)),
            va1,
        );
        let acc2 = vdotq_s32(
            vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(raw2, mask0f)), va0),
            vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw2)),
            va1,
        );
        let acc3 = vdotq_s32(
            vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(raw3, mask0f)), va0),
            vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw3)),
            va1,
        );
        let dots4 = vsubq_s32(
            vpaddq_s32(vpaddq_s32(acc0, acc1), vpaddq_s32(acc2, acc3)),
            bias_v,
        );
        let soff = b * 4;
        let d_vec = vsetq_lane_f32::<3>(
            read_f32_ptr(sp3.add(soff)),
            vsetq_lane_f32::<2>(
                read_f32_ptr(sp2.add(soff)),
                vsetq_lane_f32::<1>(
                    read_f32_ptr(sp1.add(soff)),
                    vdupq_n_f32(read_f32_ptr(sp0.add(soff))),
                ),
            ),
        );
        let scale = vmulq_f32(d_vec, vdupq_n_f32(a.d));
        sum_v = vaddq_f32(sum_v, vmulq_f32(scale, vcvtq_f32_s32(dots4)));
    }
    let mut out = [0.0f32; 4];
    vst1q_f32(out.as_mut_ptr(), sum_v);
    out
}

pub fn vec_dot4_packed_q4_0(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    act: &[Q8_0ActivationBlock],
    cols: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot4_packed_q4_0_dotprod(r0, r1, r2, r3, act, cols) };
        }
    }
    [
        vec_dot_packed_q4_0(r0, act, cols),
        vec_dot_packed_q4_0(r1, act, cols),
        vec_dot_packed_q4_0(r2, act, cols),
        vec_dot_packed_q4_0(r3, act, cols),
    ]
}

/// Fast dot product on a packed `Q4_K` row (zero `f16` decoding & zero 6-bit scale unpacking).
pub fn vec_dot_packed_q4_k(row: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_packed_q4_k_dotprod(row, act, cols) };
        }
    }
    vec_dot_packed_q4_k_scalar(row, act, cols)
}

pub fn vec_dot_packed_q4_k_scalar(row: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    let nb = cols.div_ceil(256);
    let d_bytes = nb * 32;
    let m_bytes = nb * 32;
    let qs_base = &row[d_bytes + m_bytes..];
    let mut sumf = 0.0f32;
    for (b, a) in act.iter().enumerate().take(nb) {
        let qb = &qs_base[b * 128..(b + 1) * 128];
        let mut block_sum = 0.0f32;
        for chunk in 0..4 {
            let s0_off = (b * 8 + 2 * chunk) * 4;
            let s1_off = s0_off + 4;
            let ds0 = f32::from_le_bytes(row[s0_off..s0_off + 4].try_into().unwrap());
            let ds1 = f32::from_le_bytes(row[s1_off..s1_off + 4].try_into().unwrap());
            let dm0 = f32::from_le_bytes(
                row[d_bytes + s0_off..d_bytes + s0_off + 4]
                    .try_into()
                    .unwrap(),
            );
            let dm1 = f32::from_le_bytes(
                row[d_bytes + s1_off..d_bytes + s1_off + 4]
                    .try_into()
                    .unwrap(),
            );
            let q = &qb[chunk * 32..(chunk + 1) * 32];
            let a_off = chunk * 64;
            let mut dot0 = 0i32;
            let mut dot1 = 0i32;
            for l in 0..32 {
                let bq = q[l];
                dot0 += ((bq & 0x0F) as i32) * (a.qs[a_off + l] as i32);
                dot1 += ((bq >> 4) as i32) * (a.qs[a_off + 32 + l] as i32);
            }
            let bsum0 = (a.bsums[4 * chunk] + a.bsums[4 * chunk + 1]) as f32;
            let bsum1 = (a.bsums[4 * chunk + 2] + a.bsums[4 * chunk + 3]) as f32;
            block_sum += ds0 * (dot0 as f32) + ds1 * (dot1 as f32) - dm0 * bsum0 - dm1 * bsum1;
        }
        sumf += a.d * block_sum;
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_packed_q4_k_dotprod(row: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let d_bytes = nb * 32;
    let m_bytes = nb * 32;
    let dp = row.as_ptr();
    let mp = dp.add(d_bytes);
    let qp = dp.add(d_bytes + m_bytes);
    let mask0f = vdupq_n_u8(0x0F);
    let z = vdupq_n_s32(0);
    let mut sumf = 0.0f32;

    for (b, a) in act.iter().enumerate().take(nb) {
        let qblk = qp.add(b * 128);
        if b + 2 < nb {
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) qblk.add(256), options(nostack, readonly, preserves_flags));
        }
        let ap = a.qs.as_ptr();
        macro_rules! pk_q4k_ch {
            ($ch:literal) => {{
                let cq = qblk.add($ch * 32);
                let ca = ap.add($ch * 64);
                let q0 = vld1q_u8(cq);
                let q1 = vld1q_u8(cq.add(16));
                vpaddq_s32(
                    vdotq_s32(
                        vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(q0, mask0f)), vld1q_s8(ca)),
                        vreinterpretq_s8_u8(vandq_u8(q1, mask0f)),
                        vld1q_s8(ca.add(16)),
                    ),
                    vdotq_s32(
                        vdotq_s32(
                            z,
                            vreinterpretq_s8_u8(vshrq_n_u8::<4>(q0)),
                            vld1q_s8(ca.add(32)),
                        ),
                        vreinterpretq_s8_u8(vshrq_n_u8::<4>(q1)),
                        vld1q_s8(ca.add(48)),
                    ),
                )
            }};
        }
        let c0 = pk_q4k_ch!(0);
        let c1 = pk_q4k_ch!(1);
        let c2 = pk_q4k_ch!(2);
        let c3 = pk_q4k_ch!(3);
        let d03 = vcvtq_f32_s32(vpaddq_s32(c0, c1));
        let d47 = vcvtq_f32_s32(vpaddq_s32(c2, c3));

        let sp = a.bsums.as_ptr();
        let b03 = vcvtq_f32_s32(vpaddq_s32(vld1q_s32(sp), vld1q_s32(sp.add(4))));
        let b47 = vcvtq_f32_s32(vpaddq_s32(vld1q_s32(sp.add(8)), vld1q_s32(sp.add(12))));

        let sb = b * 32;
        let ds03 = vld1q_f32(dp.add(sb).cast());
        let ds47 = vld1q_f32(dp.add(sb + 16).cast());
        let dm03 = vld1q_f32(mp.add(sb).cast());
        let dm47 = vld1q_f32(mp.add(sb + 16).cast());

        let pos = vaddq_f32(vmulq_f32(ds03, d03), vmulq_f32(ds47, d47));
        let neg = vaddq_f32(vmulq_f32(dm03, b03), vmulq_f32(dm47, b47));
        sumf += a.d * vaddvq_f32(vsubq_f32(pos, neg));
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot4_packed_q4_k_dotprod(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let d_bytes = nb * 32;
    let m_bytes = nb * 32;
    let dp0 = r0.as_ptr();
    let dp1 = r1.as_ptr();
    let dp2 = r2.as_ptr();
    let dp3 = r3.as_ptr();
    let qp0 = dp0.add(d_bytes + m_bytes);
    let qp1 = dp1.add(d_bytes + m_bytes);
    let qp2 = dp2.add(d_bytes + m_bytes);
    let qp3 = dp3.add(d_bytes + m_bytes);
    let mask0f = vdupq_n_u8(0x0F);
    let z = vdupq_n_s32(0);
    let mut sum_v = vdupq_n_f32(0.0);

    for (b, a) in act.iter().enumerate().take(nb) {
        let qoff = b * 128;
        let q0p = qp0.add(qoff);
        let q1p = qp1.add(qoff);
        let q2p = qp2.add(qoff);
        let q3p = qp3.add(qoff);
        let soff = b * 32;
        if b + 2 < nb {
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) q0p.add(256), options(nostack, readonly, preserves_flags));
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) q1p.add(256), options(nostack, readonly, preserves_flags));
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) q2p.add(256), options(nostack, readonly, preserves_flags));
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) q3p.add(256), options(nostack, readonly, preserves_flags));
        }

        let ap = a.qs.as_ptr();

        macro_rules! pk4_row_ch {
            ($qp:expr, $ch:literal, $va0:expr, $va1:expr, $va2:expr, $va3:expr) => {{
                let cq = $qp.add($ch * 32);
                let q0 = vld1q_u8(cq);
                let q1 = vld1q_u8(cq.add(16));
                vpaddq_s32(
                    vdotq_s32(
                        vdotq_s32(z, vreinterpretq_s8_u8(vandq_u8(q0, mask0f)), $va0),
                        vreinterpretq_s8_u8(vandq_u8(q1, mask0f)),
                        $va1,
                    ),
                    vdotq_s32(
                        vdotq_s32(z, vreinterpretq_s8_u8(vshrq_n_u8::<4>(q0)), $va2),
                        vreinterpretq_s8_u8(vshrq_n_u8::<4>(q1)),
                        $va3,
                    ),
                )
            }};
        }

        let sp = a.bsums.as_ptr();
        // First 2 chunks (subblocks 0..3)
        let (c00, c10, c20, c30) = {
            let va0 = vld1q_s8(ap);
            let va1 = vld1q_s8(ap.add(16));
            let va2 = vld1q_s8(ap.add(32));
            let va3 = vld1q_s8(ap.add(48));
            (
                pk4_row_ch!(q0p, 0, va0, va1, va2, va3),
                pk4_row_ch!(q1p, 0, va0, va1, va2, va3),
                pk4_row_ch!(q2p, 0, va0, va1, va2, va3),
                pk4_row_ch!(q3p, 0, va0, va1, va2, va3),
            )
        };
        let (mut r_sum0, mut r_sum1, mut r_sum2, mut r_sum3) = {
            let ca = ap.add(64);
            let va0 = vld1q_s8(ca);
            let va1 = vld1q_s8(ca.add(16));
            let va2 = vld1q_s8(ca.add(32));
            let va3 = vld1q_s8(ca.add(48));
            let b03 = vcvtq_f32_s32(vpaddq_s32(vld1q_s32(sp), vld1q_s32(sp.add(4))));
            let d0 = vcvtq_f32_s32(vpaddq_s32(c00, pk4_row_ch!(q0p, 1, va0, va1, va2, va3)));
            let d1 = vcvtq_f32_s32(vpaddq_s32(c10, pk4_row_ch!(q1p, 1, va0, va1, va2, va3)));
            let d2 = vcvtq_f32_s32(vpaddq_s32(c20, pk4_row_ch!(q2p, 1, va0, va1, va2, va3)));
            let d3 = vcvtq_f32_s32(vpaddq_s32(c30, pk4_row_ch!(q3p, 1, va0, va1, va2, va3)));
            (
                vsubq_f32(
                    vmulq_f32(vld1q_f32(dp0.add(soff).cast()), d0),
                    vmulq_f32(vld1q_f32(dp0.add(d_bytes + soff).cast()), b03),
                ),
                vsubq_f32(
                    vmulq_f32(vld1q_f32(dp1.add(soff).cast()), d1),
                    vmulq_f32(vld1q_f32(dp1.add(d_bytes + soff).cast()), b03),
                ),
                vsubq_f32(
                    vmulq_f32(vld1q_f32(dp2.add(soff).cast()), d2),
                    vmulq_f32(vld1q_f32(dp2.add(d_bytes + soff).cast()), b03),
                ),
                vsubq_f32(
                    vmulq_f32(vld1q_f32(dp3.add(soff).cast()), d3),
                    vmulq_f32(vld1q_f32(dp3.add(d_bytes + soff).cast()), b03),
                ),
            )
        };

        // Next 2 chunks (subblocks 4..7)
        let (c02, c12, c22, c32) = {
            let ca = ap.add(128);
            let va0 = vld1q_s8(ca);
            let va1 = vld1q_s8(ca.add(16));
            let va2 = vld1q_s8(ca.add(32));
            let va3 = vld1q_s8(ca.add(48));
            (
                pk4_row_ch!(q0p, 2, va0, va1, va2, va3),
                pk4_row_ch!(q1p, 2, va0, va1, va2, va3),
                pk4_row_ch!(q2p, 2, va0, va1, va2, va3),
                pk4_row_ch!(q3p, 2, va0, va1, va2, va3),
            )
        };
        {
            let ca = ap.add(192);
            let va0 = vld1q_s8(ca);
            let va1 = vld1q_s8(ca.add(16));
            let va2 = vld1q_s8(ca.add(32));
            let va3 = vld1q_s8(ca.add(48));
            let b47 = vcvtq_f32_s32(vpaddq_s32(vld1q_s32(sp.add(8)), vld1q_s32(sp.add(12))));
            let d0 = vcvtq_f32_s32(vpaddq_s32(c02, pk4_row_ch!(q0p, 3, va0, va1, va2, va3)));
            let d1 = vcvtq_f32_s32(vpaddq_s32(c12, pk4_row_ch!(q1p, 3, va0, va1, va2, va3)));
            let d2 = vcvtq_f32_s32(vpaddq_s32(c22, pk4_row_ch!(q2p, 3, va0, va1, va2, va3)));
            let d3 = vcvtq_f32_s32(vpaddq_s32(c32, pk4_row_ch!(q3p, 3, va0, va1, va2, va3)));
            r_sum0 = vaddq_f32(
                r_sum0,
                vsubq_f32(
                    vmulq_f32(vld1q_f32(dp0.add(soff + 16).cast()), d0),
                    vmulq_f32(vld1q_f32(dp0.add(d_bytes + soff + 16).cast()), b47),
                ),
            );
            r_sum1 = vaddq_f32(
                r_sum1,
                vsubq_f32(
                    vmulq_f32(vld1q_f32(dp1.add(soff + 16).cast()), d1),
                    vmulq_f32(vld1q_f32(dp1.add(d_bytes + soff + 16).cast()), b47),
                ),
            );
            r_sum2 = vaddq_f32(
                r_sum2,
                vsubq_f32(
                    vmulq_f32(vld1q_f32(dp2.add(soff + 16).cast()), d2),
                    vmulq_f32(vld1q_f32(dp2.add(d_bytes + soff + 16).cast()), b47),
                ),
            );
            r_sum3 = vaddq_f32(
                r_sum3,
                vsubq_f32(
                    vmulq_f32(vld1q_f32(dp3.add(soff + 16).cast()), d3),
                    vmulq_f32(vld1q_f32(dp3.add(d_bytes + soff + 16).cast()), b47),
                ),
            );
        }

        let blk4 = vpaddq_f32(vpaddq_f32(r_sum0, r_sum1), vpaddq_f32(r_sum2, r_sum3));
        sum_v = vaddq_f32(sum_v, vmulq_f32(vdupq_n_f32(a.d), blk4));
    }
    let mut out = [0.0f32; 4];
    vst1q_f32(out.as_mut_ptr(), sum_v);
    out
}

pub fn vec_dot4_packed_q4_k(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot4_packed_q4_k_dotprod(r0, r1, r2, r3, act, cols) };
        }
    }
    [
        vec_dot_packed_q4_k(r0, act, cols),
        vec_dot_packed_q4_k(r1, act, cols),
        vec_dot_packed_q4_k(r2, act, cols),
        vec_dot_packed_q4_k(r3, act, cols),
    ]
}

/// Fast dot product on a packed `Q5_K` row (pre-decoded `f32` scales + contiguous `qh` and `qs`).
pub fn vec_dot_packed_q5_k(row: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_packed_q5_k_dotprod(row, act, cols) };
        }
    }
    vec_dot_packed_q5_k_scalar(row, act, cols)
}

pub fn vec_dot_packed_q5_k_scalar(row: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    let nb = cols.div_ceil(256);
    let d_bytes = nb * 32;
    let m_bytes = nb * 32;
    let qh_bytes = nb * 32;
    let mut sumf = 0.0f32;
    for (b, a) in act.iter().enumerate().take(nb) {
        let qh = &row[d_bytes + m_bytes + b * 32..d_bytes + m_bytes + (b + 1) * 32];
        let qs = &row
            [d_bytes + m_bytes + qh_bytes + b * 128..d_bytes + m_bytes + qh_bytes + (b + 1) * 128];
        let mut block_sum = 0.0f32;
        for chunk in 0..4 {
            let s0_off = (b * 8 + 2 * chunk) * 4;
            let s1_off = s0_off + 4;
            let ds0 = f32::from_le_bytes(row[s0_off..s0_off + 4].try_into().unwrap());
            let ds1 = f32::from_le_bytes(row[s1_off..s1_off + 4].try_into().unwrap());
            let dm0 = f32::from_le_bytes(
                row[d_bytes + s0_off..d_bytes + s0_off + 4]
                    .try_into()
                    .unwrap(),
            );
            let dm1 = f32::from_le_bytes(
                row[d_bytes + s1_off..d_bytes + s1_off + 4]
                    .try_into()
                    .unwrap(),
            );
            let u1 = 1u8 << (2 * chunk);
            let u2 = 2u8 << (2 * chunk);
            let mut sumi0 = 0i32;
            let mut sumi1 = 0i32;
            for l in 0..32 {
                let q = qs[chunk * 32 + l];
                let lo = (q & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                let hi = (q >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                sumi0 += (lo as i32) * (a.qs[chunk * 64 + l] as i32);
                sumi1 += (hi as i32) * (a.qs[chunk * 64 + 32 + l] as i32);
            }
            let bsum0 = (a.bsums[4 * chunk] + a.bsums[4 * chunk + 1]) as f32;
            let bsum1 = (a.bsums[4 * chunk + 2] + a.bsums[4 * chunk + 3]) as f32;
            block_sum += ds0 * (sumi0 as f32) + ds1 * (sumi1 as f32) - dm0 * bsum0 - dm1 * bsum1;
        }
        sumf += a.d * block_sum;
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_packed_q5_k_dotprod(row: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let d_bytes = nb * 32;
    let m_bytes = nb * 32;
    let qh_bytes = nb * 32;
    let dp = row.as_ptr();
    let mp = dp.add(d_bytes);
    let qhp = dp.add(d_bytes + m_bytes);
    let qp = dp.add(d_bytes + m_bytes + qh_bytes);
    let mask0f = vdupq_n_u8(0x0F);
    let v16 = vdupq_n_u8(16);
    let z = vdupq_n_s32(0);
    let mut sumf = 0.0f32;

    for (b, a) in act.iter().enumerate().take(nb) {
        let qblk = qp.add(b * 128);
        if b + 2 < nb {
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) qblk.add(256), options(nostack, readonly, preserves_flags));
        }
        let ap = a.qs.as_ptr();
        let qh0 = vld1q_u8(qhp.add(b * 32));
        let qh1 = vld1q_u8(qhp.add(b * 32 + 16));
        macro_rules! pk_q5k_ch {
            ($ch:literal, $hlo0:expr, $hup0:expr, $hlo1:expr, $hup1:expr) => {{
                let cq = qblk.add($ch * 32);
                let ca = ap.add($ch * 64);
                let q0 = vld1q_u8(cq);
                let q1 = vld1q_u8(cq.add(16));
                let lo0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q0, mask0f), $hlo0));
                let lo1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q1, mask0f), $hlo1));
                let hi0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(q0), $hup0));
                let hi1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(q1), $hup1));
                vpaddq_s32(
                    vdotq_s32(vdotq_s32(z, lo0, vld1q_s8(ca)), lo1, vld1q_s8(ca.add(16))),
                    vdotq_s32(
                        vdotq_s32(z, hi0, vld1q_s8(ca.add(32))),
                        hi1,
                        vld1q_s8(ca.add(48)),
                    ),
                )
            }};
        }
        let c0 = pk_q5k_ch!(
            0,
            vandq_u8(vshlq_n_u8::<4>(qh0), v16),
            vandq_u8(vshlq_n_u8::<3>(qh0), v16),
            vandq_u8(vshlq_n_u8::<4>(qh1), v16),
            vandq_u8(vshlq_n_u8::<3>(qh1), v16)
        );
        let c1 = pk_q5k_ch!(
            1,
            vandq_u8(vshlq_n_u8::<2>(qh0), v16),
            vandq_u8(vshlq_n_u8::<1>(qh0), v16),
            vandq_u8(vshlq_n_u8::<2>(qh1), v16),
            vandq_u8(vshlq_n_u8::<1>(qh1), v16)
        );
        let c2 = pk_q5k_ch!(
            2,
            vandq_u8(qh0, v16),
            vandq_u8(vshrq_n_u8::<1>(qh0), v16),
            vandq_u8(qh1, v16),
            vandq_u8(vshrq_n_u8::<1>(qh1), v16)
        );
        let c3 = pk_q5k_ch!(
            3,
            vandq_u8(vshrq_n_u8::<2>(qh0), v16),
            vandq_u8(vshrq_n_u8::<3>(qh0), v16),
            vandq_u8(vshrq_n_u8::<2>(qh1), v16),
            vandq_u8(vshrq_n_u8::<3>(qh1), v16)
        );
        let d03 = vcvtq_f32_s32(vpaddq_s32(c0, c1));
        let d47 = vcvtq_f32_s32(vpaddq_s32(c2, c3));
        let sp = a.bsums.as_ptr();
        let b03 = vcvtq_f32_s32(vpaddq_s32(vld1q_s32(sp), vld1q_s32(sp.add(4))));
        let b47 = vcvtq_f32_s32(vpaddq_s32(vld1q_s32(sp.add(8)), vld1q_s32(sp.add(12))));
        let sb = b * 32;
        let ds03 = vld1q_f32(dp.add(sb).cast());
        let ds47 = vld1q_f32(dp.add(sb + 16).cast());
        let dm03 = vld1q_f32(mp.add(sb).cast());
        let dm47 = vld1q_f32(mp.add(sb + 16).cast());
        let pos = vaddq_f32(vmulq_f32(ds03, d03), vmulq_f32(ds47, d47));
        let neg = vaddq_f32(vmulq_f32(dm03, b03), vmulq_f32(dm47, b47));
        sumf += a.d * vaddvq_f32(vsubq_f32(pos, neg));
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot4_packed_q5_k_dotprod(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let d_bytes = nb * 32;
    let m_bytes = nb * 32;
    let qh_off = d_bytes + m_bytes;
    let q_off = qh_off + nb * 32;
    let rp0 = r0.as_ptr();
    let rp1 = r1.as_ptr();
    let rp2 = r2.as_ptr();
    let rp3 = r3.as_ptr();
    let mask0f = vdupq_n_u8(0x0F);
    let v16 = vdupq_n_u8(16);
    let z = vdupq_n_s32(0);
    let mut sum_v = vdupq_n_f32(0.0);

    for (b, a) in act.iter().enumerate().take(nb) {
        let boff_q = q_off + b * 128;
        let boff_qh = qh_off + b * 32;
        let soff = b * 32;
        if b + 2 < nb {
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) rp0.add(boff_q + 256), options(nostack, readonly, preserves_flags));
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) rp1.add(boff_q + 256), options(nostack, readonly, preserves_flags));
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) rp2.add(boff_q + 256), options(nostack, readonly, preserves_flags));
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) rp3.add(boff_q + 256), options(nostack, readonly, preserves_flags));
        }

        macro_rules! pk_q5k_row_g {
            ($rp:expr, $ch:literal, $va0:expr, $va1:expr, $va2:expr, $va3:expr) => {{
                let qh0 = vld1q_u8($rp.add(boff_qh));
                let qh1 = vld1q_u8($rp.add(boff_qh + 16));
                let (hlo0, hup0, hlo1, hup1) = match $ch {
                    0 => (
                        vandq_u8(vshlq_n_u8::<4>(qh0), v16),
                        vandq_u8(vshlq_n_u8::<3>(qh0), v16),
                        vandq_u8(vshlq_n_u8::<4>(qh1), v16),
                        vandq_u8(vshlq_n_u8::<3>(qh1), v16),
                    ),
                    1 => (
                        vandq_u8(vshlq_n_u8::<2>(qh0), v16),
                        vandq_u8(vshlq_n_u8::<1>(qh0), v16),
                        vandq_u8(vshlq_n_u8::<2>(qh1), v16),
                        vandq_u8(vshlq_n_u8::<1>(qh1), v16),
                    ),
                    2 => (
                        vandq_u8(qh0, v16),
                        vandq_u8(vshrq_n_u8::<1>(qh0), v16),
                        vandq_u8(qh1, v16),
                        vandq_u8(vshrq_n_u8::<1>(qh1), v16),
                    ),
                    _ => (
                        vandq_u8(vshrq_n_u8::<2>(qh0), v16),
                        vandq_u8(vshrq_n_u8::<3>(qh0), v16),
                        vandq_u8(vshrq_n_u8::<2>(qh1), v16),
                        vandq_u8(vshrq_n_u8::<3>(qh1), v16),
                    ),
                };
                let cq = $rp.add(boff_q + $ch * 32);
                let q0 = vld1q_u8(cq);
                let q1 = vld1q_u8(cq.add(16));
                let lo0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q0, mask0f), hlo0));
                let lo1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q1, mask0f), hlo1));
                let hi0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(q0), hup0));
                let hi1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(q1), hup1));
                vpaddq_s32(
                    vdotq_s32(vdotq_s32(z, lo0, $va0), lo1, $va1),
                    vdotq_s32(vdotq_s32(z, hi0, $va2), hi1, $va3),
                )
            }};
        }

        let ap = a.qs.as_ptr();
        let sp = a.bsums.as_ptr();

        let (c00, c10, c20, c30) = {
            let va0 = vld1q_s8(ap);
            let va1 = vld1q_s8(ap.add(16));
            let va2 = vld1q_s8(ap.add(32));
            let va3 = vld1q_s8(ap.add(48));
            (
                pk_q5k_row_g!(rp0, 0, va0, va1, va2, va3),
                pk_q5k_row_g!(rp1, 0, va0, va1, va2, va3),
                pk_q5k_row_g!(rp2, 0, va0, va1, va2, va3),
                pk_q5k_row_g!(rp3, 0, va0, va1, va2, va3),
            )
        };
        let (mut r_sum0, mut r_sum1, mut r_sum2, mut r_sum3) = {
            let ca = ap.add(64);
            let va0 = vld1q_s8(ca);
            let va1 = vld1q_s8(ca.add(16));
            let va2 = vld1q_s8(ca.add(32));
            let va3 = vld1q_s8(ca.add(48));
            let b03 = vcvtq_f32_s32(vpaddq_s32(vld1q_s32(sp), vld1q_s32(sp.add(4))));
            let d0 = vcvtq_f32_s32(vpaddq_s32(c00, pk_q5k_row_g!(rp0, 1, va0, va1, va2, va3)));
            let d1 = vcvtq_f32_s32(vpaddq_s32(c10, pk_q5k_row_g!(rp1, 1, va0, va1, va2, va3)));
            let d2 = vcvtq_f32_s32(vpaddq_s32(c20, pk_q5k_row_g!(rp2, 1, va0, va1, va2, va3)));
            let d3 = vcvtq_f32_s32(vpaddq_s32(c30, pk_q5k_row_g!(rp3, 1, va0, va1, va2, va3)));
            (
                vsubq_f32(
                    vmulq_f32(vld1q_f32(rp0.add(soff).cast()), d0),
                    vmulq_f32(vld1q_f32(rp0.add(d_bytes + soff).cast()), b03),
                ),
                vsubq_f32(
                    vmulq_f32(vld1q_f32(rp1.add(soff).cast()), d1),
                    vmulq_f32(vld1q_f32(rp1.add(d_bytes + soff).cast()), b03),
                ),
                vsubq_f32(
                    vmulq_f32(vld1q_f32(rp2.add(soff).cast()), d2),
                    vmulq_f32(vld1q_f32(rp2.add(d_bytes + soff).cast()), b03),
                ),
                vsubq_f32(
                    vmulq_f32(vld1q_f32(rp3.add(soff).cast()), d3),
                    vmulq_f32(vld1q_f32(rp3.add(d_bytes + soff).cast()), b03),
                ),
            )
        };
        let (c02, c12, c22, c32) = {
            let ca = ap.add(128);
            let va0 = vld1q_s8(ca);
            let va1 = vld1q_s8(ca.add(16));
            let va2 = vld1q_s8(ca.add(32));
            let va3 = vld1q_s8(ca.add(48));
            (
                pk_q5k_row_g!(rp0, 2, va0, va1, va2, va3),
                pk_q5k_row_g!(rp1, 2, va0, va1, va2, va3),
                pk_q5k_row_g!(rp2, 2, va0, va1, va2, va3),
                pk_q5k_row_g!(rp3, 2, va0, va1, va2, va3),
            )
        };
        {
            let ca = ap.add(192);
            let va0 = vld1q_s8(ca);
            let va1 = vld1q_s8(ca.add(16));
            let va2 = vld1q_s8(ca.add(32));
            let va3 = vld1q_s8(ca.add(48));
            let b47 = vcvtq_f32_s32(vpaddq_s32(vld1q_s32(sp.add(8)), vld1q_s32(sp.add(12))));
            let d0 = vcvtq_f32_s32(vpaddq_s32(c02, pk_q5k_row_g!(rp0, 3, va0, va1, va2, va3)));
            let d1 = vcvtq_f32_s32(vpaddq_s32(c12, pk_q5k_row_g!(rp1, 3, va0, va1, va2, va3)));
            let d2 = vcvtq_f32_s32(vpaddq_s32(c22, pk_q5k_row_g!(rp2, 3, va0, va1, va2, va3)));
            let d3 = vcvtq_f32_s32(vpaddq_s32(c32, pk_q5k_row_g!(rp3, 3, va0, va1, va2, va3)));
            r_sum0 = vaddq_f32(
                r_sum0,
                vsubq_f32(
                    vmulq_f32(vld1q_f32(rp0.add(soff + 16).cast()), d0),
                    vmulq_f32(vld1q_f32(rp0.add(d_bytes + soff + 16).cast()), b47),
                ),
            );
            r_sum1 = vaddq_f32(
                r_sum1,
                vsubq_f32(
                    vmulq_f32(vld1q_f32(rp1.add(soff + 16).cast()), d1),
                    vmulq_f32(vld1q_f32(rp1.add(d_bytes + soff + 16).cast()), b47),
                ),
            );
            r_sum2 = vaddq_f32(
                r_sum2,
                vsubq_f32(
                    vmulq_f32(vld1q_f32(rp2.add(soff + 16).cast()), d2),
                    vmulq_f32(vld1q_f32(rp2.add(d_bytes + soff + 16).cast()), b47),
                ),
            );
            r_sum3 = vaddq_f32(
                r_sum3,
                vsubq_f32(
                    vmulq_f32(vld1q_f32(rp3.add(soff + 16).cast()), d3),
                    vmulq_f32(vld1q_f32(rp3.add(d_bytes + soff + 16).cast()), b47),
                ),
            );
        }
        let blk4 = vpaddq_f32(vpaddq_f32(r_sum0, r_sum1), vpaddq_f32(r_sum2, r_sum3));
        sum_v = vaddq_f32(sum_v, vmulq_f32(vdupq_n_f32(a.d), blk4));
    }
    let mut out = [0.0f32; 4];
    vst1q_f32(out.as_mut_ptr(), sum_v);
    out
}

pub fn vec_dot4_packed_q5_k(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot4_packed_q5_k_dotprod(r0, r1, r2, r3, act, cols) };
        }
    }
    [
        vec_dot_packed_q5_k(r0, act, cols),
        vec_dot_packed_q5_k(r1, act, cols),
        vec_dot_packed_q5_k(r2, act, cols),
        vec_dot_packed_q5_k(r3, act, cols),
    ]
}

/// Fast dot product on a packed `Q6_K` row (pre-decoded `f32` `d * sc[j]` + contiguous `ql`/`qh`).
pub fn vec_dot_packed_q6_k(row: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot_packed_q6_k_dotprod(row, act, cols) };
        }
    }
    vec_dot_packed_q6_k_scalar(row, act, cols)
}

pub fn vec_dot_packed_q6_k_scalar(row: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    let nb = cols.div_ceil(256);
    let d_bytes = nb * 64;
    let ql_bytes = nb * 128;
    let mut sumf = 0.0f32;
    for (b, a) in act.iter().enumerate().take(nb) {
        let ql = &row[d_bytes + b * 128..d_bytes + (b + 1) * 128];
        let qh = &row[d_bytes + ql_bytes + b * 64..d_bytes + ql_bytes + (b + 1) * 64];
        let mut block_sum = 0.0f32;
        for half in 0..2 {
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let a_h = &a.qs[half * 128..(half + 1) * 128];
            let sc_base = b * 16 + half * 8;
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql_h[l] & 0x0F) | ((qh_h[l] & 0x03) << 4)) as i8 - 32;
                let q2 = ((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 0x03) << 4)) as i8 - 32;
                let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i8 - 32;
                let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i8 - 32;
                let d0 = f32::from_le_bytes(
                    row[(sc_base + is) * 4..(sc_base + is + 1) * 4]
                        .try_into()
                        .unwrap(),
                );
                let d1 = f32::from_le_bytes(
                    row[(sc_base + is + 2) * 4..(sc_base + is + 3) * 4]
                        .try_into()
                        .unwrap(),
                );
                let d2 = f32::from_le_bytes(
                    row[(sc_base + is + 4) * 4..(sc_base + is + 5) * 4]
                        .try_into()
                        .unwrap(),
                );
                let d3 = f32::from_le_bytes(
                    row[(sc_base + is + 6) * 4..(sc_base + is + 7) * 4]
                        .try_into()
                        .unwrap(),
                );
                block_sum += d0 * ((q1 as i32) * (a_h[l] as i32)) as f32
                    + d1 * ((q2 as i32) * (a_h[l + 32] as i32)) as f32
                    + d2 * ((q3 as i32) * (a_h[l + 64] as i32)) as f32
                    + d3 * ((q4 as i32) * (a_h[l + 96] as i32)) as f32;
            }
        }
        sumf += a.d * block_sum;
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot_packed_q6_k_dotprod(row: &[u8], act: &[Q8_KActivationBlock], cols: usize) -> f32 {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let d_bytes = nb * 64;
    let ql_bytes = nb * 128;
    let dp = row.as_ptr();
    let qlp = dp.add(d_bytes);
    let qhp = dp.add(d_bytes + ql_bytes);
    let mask0f = vdupq_n_u8(0x0F);
    let mask03 = vdupq_n_u8(0x03);
    let bias32 = vdupq_n_s8(32);
    let z = vdupq_n_s32(0);
    let mut sumf = 0.0f32;

    for (b, a) in act.iter().enumerate().take(nb) {
        if b + 2 < nb {
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) qlp.add((b + 2) * 128), options(nostack, readonly, preserves_flags));
        }
        let mut block_sum_v = vdupq_n_f32(0.0);
        for half in 0..2 {
            let ql_h = qlp.add(b * 128 + half * 64);
            let qh_h = qhp.add(b * 64 + half * 32);
            let a_h = a.qs.as_ptr().add(half * 128);
            let d_pair = vld2q_f32(dp.add((b * 16 + half * 8) * 4).cast());

            for sub in 0..2 {
                let off = sub * 16;
                let ql0 = vld1q_u8(ql_h.add(off));
                let ql1 = vld1q_u8(ql_h.add(off + 32));
                let qhv = vld1q_u8(qh_h.add(off));

                let h0 = vshlq_n_u8(vandq_u8(qhv, mask03), 4);
                let h1 = vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), mask03), 4);
                let h2 = vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), mask03), 4);
                let h3 = vshlq_n_u8(vshrq_n_u8(qhv, 6), 4);

                let q1 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask0f), h0)),
                    bias32,
                );
                let q2 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask0f), h1)),
                    bias32,
                );
                let q3 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), h2)),
                    bias32,
                );
                let q4 = vsubq_s8(
                    vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), h3)),
                    bias32,
                );

                let s0 = vdotq_s32(z, q1, vld1q_s8(a_h.add(off)));
                let s1 = vdotq_s32(z, q2, vld1q_s8(a_h.add(off + 32)));
                let s2 = vdotq_s32(z, q3, vld1q_s8(a_h.add(off + 64)));
                let s3 = vdotq_s32(z, q4, vld1q_s8(a_h.add(off + 96)));
                let dots = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                let ds = if sub == 0 { d_pair.0 } else { d_pair.1 };
                block_sum_v = vaddq_f32(block_sum_v, vmulq_f32(ds, vcvtq_f32_s32(dots)));
            }
        }
        sumf += a.d * vaddvq_f32(block_sum_v);
    }
    sumf
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn vec_dot4_packed_q6_k_dotprod(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    let nb = cols.div_ceil(256);
    let d_bytes = nb * 64;
    let ql_bytes = nb * 128;
    let rp0 = r0.as_ptr();
    let rp1 = r1.as_ptr();
    let rp2 = r2.as_ptr();
    let rp3 = r3.as_ptr();
    let mask0f = vdupq_n_u8(0x0F);
    let mask03 = vdupq_n_u8(0x03);
    let bias32 = vdupq_n_s8(32);
    let z = vdupq_n_s32(0);
    let mut sum_v = vdupq_n_f32(0.0);

    for (b, a) in act.iter().enumerate().take(nb) {
        if b + 2 < nb {
            let p_off = d_bytes + (b + 2) * 128;
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) rp0.add(p_off), options(nostack, readonly, preserves_flags));
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) rp1.add(p_off), options(nostack, readonly, preserves_flags));
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) rp2.add(p_off), options(nostack, readonly, preserves_flags));
            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) rp3.add(p_off), options(nostack, readonly, preserves_flags));
        }
        let mut r_sum0 = vdupq_n_f32(0.0);
        let mut r_sum1 = vdupq_n_f32(0.0);
        let mut r_sum2 = vdupq_n_f32(0.0);
        let mut r_sum3 = vdupq_n_f32(0.0);

        for half in 0..2 {
            let ql_off = d_bytes + b * 128 + half * 64;
            let qh_off = d_bytes + ql_bytes + b * 64 + half * 32;
            let sc_off = (b * 16 + half * 8) * 4;
            let a_h = a.qs.as_ptr().add(half * 128);
            let dp0 = vld2q_f32(rp0.add(sc_off).cast());
            let dp1 = vld2q_f32(rp1.add(sc_off).cast());
            let dp2 = vld2q_f32(rp2.add(sc_off).cast());
            let dp3 = vld2q_f32(rp3.add(sc_off).cast());

            for sub in 0..2 {
                let off = sub * 16;
                let va0 = vld1q_s8(a_h.add(off));
                let va1 = vld1q_s8(a_h.add(off + 32));
                let va2 = vld1q_s8(a_h.add(off + 64));
                let va3 = vld1q_s8(a_h.add(off + 96));

                macro_rules! pk_q6k_row {
                    ($rp:expr, $dp:expr, $rsum:expr) => {{
                        let ql0 = vld1q_u8($rp.add(ql_off + off));
                        let ql1 = vld1q_u8($rp.add(ql_off + off + 32));
                        let qhv = vld1q_u8($rp.add(qh_off + off));
                        let h0 = vshlq_n_u8(vandq_u8(qhv, mask03), 4);
                        let h1 = vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), mask03), 4);
                        let h2 = vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), mask03), 4);
                        let h3 = vshlq_n_u8(vshrq_n_u8(qhv, 6), 4);
                        let q1 = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask0f), h0)),
                            bias32,
                        );
                        let q2 = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask0f), h1)),
                            bias32,
                        );
                        let q3 = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), h2)),
                            bias32,
                        );
                        let q4 = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), h3)),
                            bias32,
                        );
                        let dots = vpaddq_s32(
                            vpaddq_s32(vdotq_s32(z, q1, va0), vdotq_s32(z, q2, va1)),
                            vpaddq_s32(vdotq_s32(z, q3, va2), vdotq_s32(z, q4, va3)),
                        );
                        let ds = if sub == 0 { $dp.0 } else { $dp.1 };
                        $rsum = vaddq_f32($rsum, vmulq_f32(ds, vcvtq_f32_s32(dots)));
                    }};
                }
                pk_q6k_row!(rp0, dp0, r_sum0);
                pk_q6k_row!(rp1, dp1, r_sum1);
                pk_q6k_row!(rp2, dp2, r_sum2);
                pk_q6k_row!(rp3, dp3, r_sum3);
            }
        }
        let blk4 = vpaddq_f32(vpaddq_f32(r_sum0, r_sum1), vpaddq_f32(r_sum2, r_sum3));
        sum_v = vaddq_f32(sum_v, vmulq_f32(vdupq_n_f32(a.d), blk4));
    }
    let mut out = [0.0f32; 4];
    vst1q_f32(out.as_mut_ptr(), sum_v);
    out
}

pub fn vec_dot4_packed_q6_k(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    act: &[Q8_KActivationBlock],
    cols: usize,
) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { vec_dot4_packed_q6_k_dotprod(r0, r1, r2, r3, act, cols) };
        }
    }
    [
        vec_dot_packed_q6_k(r0, act, cols),
        vec_dot_packed_q6_k(r1, act, cols),
        vec_dot_packed_q6_k(r2, act, cols),
        vec_dot_packed_q6_k(r3, act, cols),
    ]
}

/// Matrix-vector multiply (`M=1`) over a `.pnpu-pack` packed tensor payload.
#[allow(clippy::too_many_arguments)]
pub fn packed_gemv(
    quant: QuantType,
    payload: &[u8],
    rows: usize,
    cols: usize,
    row_stride: usize,
    act_f32: &[f32],
    out: &mut [f32],
    pool: Option<&ClusterPool>,
    core_weights: Option<&[u32]>,
) -> Result<(), KernelError> {
    if act_f32.len() < cols {
        return Err(KernelError::LengthMismatch {
            expected: cols,
            actual: act_f32.len(),
        });
    }
    if out.len() < rows {
        return Err(KernelError::LengthMismatch {
            expected: rows,
            actual: out.len(),
        });
    }
    let needed = rows.saturating_mul(row_stride);
    if packed_row_stride(quant, cols) != Some(row_stride) || payload.len() < needed {
        return Err(KernelError::InvalidRowGeometry {
            quant,
            cols,
            expected_min_bytes: needed,
            actual_bytes: payload.len(),
        });
    }

    let out_addr = out.as_mut_ptr() as usize;
    match quant {
        QuantType::Q8_0 => {
            let mut a_blocks = vec![Q8_0ActivationBlock::default(); cols.div_ceil(32)];
            quantize_row_q8_0_into(&act_f32[..cols], &mut a_blocks);
            let run_range = |range: std::ops::Range<usize>| {
                let op = out_addr as *mut f32;
                for r in range {
                    let row = &payload[r * row_stride..(r + 1) * row_stride];
                    let val = vec_dot_packed_q8_0(row, &a_blocks, cols);
                    unsafe { *op.add(r) = val };
                }
            };
            if let Some(p) = pool {
                let uniform = vec![100u32; p.worker_count()];
                let w = core_weights.unwrap_or(&uniform);
                p.execute_weighted(rows, w, |_idx, range| run_range(range));
            } else {
                run_range(0..rows);
            }
        }
        QuantType::Q4_0 => {
            let mut a_blocks = vec![Q8_0ActivationBlock::default(); cols.div_ceil(32)];
            quantize_row_q8_0_into(&act_f32[..cols], &mut a_blocks);
            let run_range = |range: std::ops::Range<usize>| {
                let op = out_addr as *mut f32;
                let mut r = range.start;
                while r + 4 <= range.end {
                    let row0 = &payload[r * row_stride..(r + 1) * row_stride];
                    let row1 = &payload[(r + 1) * row_stride..(r + 2) * row_stride];
                    let row2 = &payload[(r + 2) * row_stride..(r + 3) * row_stride];
                    let row3 = &payload[(r + 3) * row_stride..(r + 4) * row_stride];
                    let vals = vec_dot4_packed_q4_0(row0, row1, row2, row3, &a_blocks, cols);
                    for (k, &v) in vals.iter().enumerate() {
                        unsafe { *op.add(r + k) = v };
                    }
                    r += 4;
                }
                while r < range.end {
                    let row = &payload[r * row_stride..(r + 1) * row_stride];
                    let val = vec_dot_packed_q4_0(row, &a_blocks, cols);
                    unsafe { *op.add(r) = val };
                    r += 1;
                }
            };
            if let Some(p) = pool {
                let uniform = vec![100u32; p.worker_count()];
                let w = core_weights.unwrap_or(&uniform);
                p.execute_weighted(rows, w, |_idx, range| run_range(range));
            } else {
                run_range(0..rows);
            }
        }
        QuantType::Q6_K => {
            let mut a_blocks = vec![Q8_KActivationBlock::default(); cols.div_ceil(256)];
            quantize_row_q8_k_into(&act_f32[..cols], &mut a_blocks);
            let run_range = |range: std::ops::Range<usize>| {
                let op = out_addr as *mut f32;
                for r in range {
                    let row = &payload[r * row_stride..(r + 1) * row_stride];
                    let val = vec_dot_packed_q6_k(row, &a_blocks, cols);
                    unsafe { *op.add(r) = val };
                }
            };
            if let Some(p) = pool {
                let uniform = vec![100u32; p.worker_count()];
                let w = core_weights.unwrap_or(&uniform);
                p.execute_weighted(rows, w, |_idx, range| run_range(range));
            } else {
                run_range(0..rows);
            }
        }
        QuantType::Q4_K | QuantType::Q5_K => {
            let mut a_blocks = vec![Q8_KActivationBlock::default(); cols.div_ceil(256)];
            quantize_row_q8_k_into(&act_f32[..cols], &mut a_blocks);
            let run_range = |range: std::ops::Range<usize>| {
                let op = out_addr as *mut f32;
                let mut r = range.start;
                while r + 4 <= range.end {
                    let row0 = &payload[r * row_stride..(r + 1) * row_stride];
                    let row1 = &payload[(r + 1) * row_stride..(r + 2) * row_stride];
                    let row2 = &payload[(r + 2) * row_stride..(r + 3) * row_stride];
                    let row3 = &payload[(r + 3) * row_stride..(r + 4) * row_stride];
                    let vals = match quant {
                        QuantType::Q4_K => {
                            vec_dot4_packed_q4_k(row0, row1, row2, row3, &a_blocks, cols)
                        }
                        QuantType::Q5_K => {
                            vec_dot4_packed_q5_k(row0, row1, row2, row3, &a_blocks, cols)
                        }
                        _ => unreachable!(),
                    };
                    for (k, &v) in vals.iter().enumerate() {
                        unsafe { *op.add(r + k) = v };
                    }
                    r += 4;
                }
                while r < range.end {
                    let row = &payload[r * row_stride..(r + 1) * row_stride];
                    let val = match quant {
                        QuantType::Q4_K => vec_dot_packed_q4_k(row, &a_blocks, cols),
                        QuantType::Q5_K => vec_dot_packed_q5_k(row, &a_blocks, cols),
                        _ => unreachable!(),
                    };
                    unsafe { *op.add(r) = val };
                    r += 1;
                }
            };
            if let Some(p) = pool {
                let uniform = vec![100u32; p.worker_count()];
                let w = core_weights.unwrap_or(&uniform);
                p.execute_weighted(rows, w, |_idx, range| run_range(range));
            } else {
                run_range(0..rows);
            }
        }
        other => return Err(KernelError::UnsupportedQuant(other)),
    }
    Ok(())
}

fn append_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn append_gguf_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    append_gguf_str(buf, k);
    buf.extend_from_slice(&8u32.to_le_bytes());
    append_gguf_str(buf, v);
}

fn append_gguf_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    append_gguf_str(buf, k);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

/// Build a synthetic GGUF v3 fixture containing `Q4_0`, `Q8_0`, and `Q4_K` 2D tensors (`[rows, cols]`).
pub fn build_synthetic_multi_quant_gguf(rows: usize, cols: usize) -> Vec<u8> {
    use crate::kernels::{
        quantize_row_to_gguf_q4_0, quantize_row_to_gguf_q4_k, quantize_row_to_gguf_q8_0,
    };
    let mut t_q4_0 = Vec::new();
    let mut t_q8_0 = Vec::new();
    let mut t_q4_k = Vec::new();
    for r in 0..rows {
        let row_f: Vec<f32> = (0..cols)
            .map(|c| (((r * 19 + c * 11) % 180) as f32 - 90.0) * 0.012)
            .collect();
        t_q4_0.extend_from_slice(&quantize_row_to_gguf_q4_0(&row_f));
        t_q8_0.extend_from_slice(&quantize_row_to_gguf_q8_0(&row_f));
        t_q4_k.extend_from_slice(&quantize_row_to_gguf_q4_k(&row_f));
    }
    let tensors = [
        ("blk.0.q4_0.weight", QuantType::Q4_0, t_q4_0),
        ("blk.0.q8_0.weight", QuantType::Q8_0, t_q8_0),
        ("blk.0.q4_k.weight", QuantType::Q4_K, t_q4_k),
    ];

    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&6u64.to_le_bytes());
    append_gguf_kv_str(&mut hdr, "general.architecture", "qwen2");
    append_gguf_kv_u32(&mut hdr, "general.alignment", 32);
    append_gguf_kv_u32(&mut hdr, "qwen2.block_count", 2);
    append_gguf_kv_u32(&mut hdr, "qwen2.attention.head_count_kv", 2);
    append_gguf_kv_u32(&mut hdr, "qwen2.attention.key_length", 128);
    append_gguf_kv_u32(&mut hdr, "general.file_type", 15);

    let mut offset = 0usize;
    for (name, qt, payload) in &tensors {
        append_gguf_str(&mut hdr, name);
        hdr.extend_from_slice(&2u32.to_le_bytes());
        hdr.extend_from_slice(&(cols as u64).to_le_bytes());
        hdr.extend_from_slice(&(rows as u64).to_le_bytes());
        hdr.extend_from_slice(&gguf_type_id(*qt).to_le_bytes());
        hdr.extend_from_slice(&(offset as u64).to_le_bytes());
        offset += align_up(payload.len(), 32);
    }

    let data_start = align_up(hdr.len(), 32);
    hdr.resize(data_start, 0);
    for (_, _, payload) in &tensors {
        hdr.extend_from_slice(payload);
        let pad = align_up(hdr.len(), 32) - hdr.len();
        hdr.resize(hdr.len() + pad, 0);
    }
    hdr
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{parse_gguf_reader, validate_tensor_bounds};
    use crate::kernels::{compute_parity_stats, quantized_gemv};
    use pocketnpu_hw::cpu::ArmIsaFeatures;
    use pocketnpu_hw::memory::MemoryProfile;

    #[test]
    fn pnpu_pack_sidecar_roundtrip_matches_raw_gguf_gemv() {
        let rows = 8usize;
        let cols = 512usize;
        let gguf_bytes = build_synthetic_multi_quant_gguf(rows, cols);
        {
            let mut cur = std::io::Cursor::new(&gguf_bytes);
            let meta = parse_gguf_reader(&mut cur).unwrap();
            validate_tensor_bounds(&meta, gguf_bytes.len() as u64).unwrap();
        }

        let pid = std::process::id();
        let gguf_path = std::env::temp_dir().join(format!("pnpu_pack_src_{pid}.gguf"));
        let pack_path = std::env::temp_dir().join(format!("pnpu_pack_dst_{pid}.pnpu-pack"));
        fs::write(&gguf_path, &gguf_bytes).unwrap();

        let mem = MemoryProfile {
            total_kib: 4 * 1024 * 1024,
            available_kib: 2 * 1024 * 1024,
            free_kib: 1024 * 1024,
            buffers_kib: 0,
            cached_kib: 0,
            mlocked_kib: 0,
            swap_total_kib: 0,
            swap_free_kib: 0,
            swaps: Vec::new(),
            safe_model_budget_kib: 1024 * 1024,
        };
        let isa = ArmIsaFeatures {
            neon: true,
            dotprod: true,
            fp16: true,
            ..Default::default()
        };

        let mapped_gguf =
            MappedGgufFile::open(gguf_path.to_str().unwrap(), &mem, MemoryGatePolicy::Safe)
                .expect("open synthetic quant GGUF");
        let build_rep =
            build_pnpu_pack_sidecar(&mapped_gguf, &pack_path, &isa, &mem, MemoryGatePolicy::Safe)
                .expect("build pnpu-pack sidecar");
        assert_eq!(build_rep.packed_tensors, 3);
        assert_eq!(build_rep.skipped_fallback_tensors, 0);

        let mapped_pack =
            MappedPnpuPack::open(pack_path.to_str().unwrap(), &mem, MemoryGatePolicy::Safe)
                .expect("open mmap pnpu-pack");
        assert_eq!(mapped_pack.tensors().len(), 3);
        assert_eq!(
            mapped_pack.gguf_fingerprint(),
            mapped_gguf.content_fingerprint()
        );

        let act: Vec<f32> = (0..cols)
            .map(|c| (((c * 23) % 100) as f32 - 50.0) * 0.03)
            .collect();

        for desc in &mapped_gguf.meta().tensors {
            let view = mapped_gguf.weight_view(&desc.name).unwrap();
            let mut raw_out = vec![0.0f32; rows];
            let mut pack_out = vec![0.0f32; rows];
            quantized_gemv(
                desc.quant_type,
                view.bytes,
                rows,
                cols,
                &act,
                &mut raw_out,
                None,
                None,
            )
            .unwrap();
            mapped_pack
                .gemv(&desc.name, &act, &mut pack_out, None, None)
                .unwrap();
            let parity = compute_parity_stats(&raw_out, &pack_out);
            assert!(
                parity.cosine_similarity >= 0.99999 && parity.max_abs_err <= 1e-4,
                "packed mismatch for {}: {:?}",
                desc.name,
                parity
            );
        }

        let offset = mapped_pack.tensors()[0].offset;
        drop(mapped_pack);
        let mut bytes = fs::read(&pack_path).unwrap();
        bytes[offset] ^= 1;
        fs::write(&pack_path, &bytes).unwrap();
        assert!(
            matches!(MappedPnpuPack::open(pack_path.to_str().unwrap(),&mem,MemoryGatePolicy::Safe), Err(PackError::CorruptTable(reason)) if reason.contains("checksum"))
        );
        bytes[offset] ^= 1;
        // Reopening with an inconsistent row stride must fail before handing weights to GEMV.
        // v3 has a sized header and an explicit layout after the quant ID.
        let mut entry = PNPU_PACK_HEADER_BYTES;
        let name_len = read_u32_at(&bytes, &mut entry).unwrap() as usize;
        let row_stride = entry + name_len + 2 * 4 + 4 * 8;
        assert_ne!(&bytes[row_stride..row_stride + 8], &[0; 8]);
        bytes[row_stride..row_stride + 8].copy_from_slice(&0u64.to_le_bytes());
        fs::write(&pack_path, bytes).unwrap();
        assert!(matches!(
            MappedPnpuPack::open(pack_path.to_str().unwrap(), &mem, MemoryGatePolicy::Safe),
            Err(PackError::CorruptTable(_))
        ));

        let _ = fs::remove_file(gguf_path);
        let _ = fs::remove_file(pack_path);
    }

    #[test]
    fn pnpu_pack_q5_k_and_q6_k_match_raw_gguf_gemv() {
        let rows = 8usize;
        let cols = 256usize;
        let act: Vec<f32> = (0..cols)
            .map(|c| (((c * 19) % 101) as f32 - 50.0) * 0.025)
            .collect();
        for (quant, blk_bytes) in [(QuantType::Q5_K, 176usize), (QuantType::Q6_K, 210usize)] {
            let mut raw = vec![0u8; rows * blk_bytes];
            for r in 0..rows {
                let blk = &mut raw[r * blk_bytes..(r + 1) * blk_bytes];
                if quant == QuantType::Q5_K {
                    blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
                    blk[2..4].copy_from_slice(&0x3400u16.to_le_bytes()); // dmin = 0.25
                    for (i, b) in blk[4..16].iter_mut().enumerate() {
                        *b = ((r + i * 3) & 0x3F) as u8;
                    }
                    for (i, b) in blk[16..blk_bytes].iter_mut().enumerate() {
                        *b = ((r * 13 + i * 7) & 0xFF) as u8;
                    }
                } else {
                    for (i, b) in blk[0..208].iter_mut().enumerate() {
                        *b = ((r * 17 + i * 5) & 0xFF) as u8;
                    }
                    blk[208..210].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
                }
            }
            let (packed, stride) = repack_matrix_bytes(quant, &raw, rows, cols).unwrap();
            let mut raw_out = vec![0.0f32; rows];
            let mut pack_out = vec![0.0f32; rows];
            quantized_gemv(quant, &raw, rows, cols, &act, &mut raw_out, None, None).unwrap();
            packed_gemv(
                quant,
                &packed,
                rows,
                cols,
                stride,
                &act,
                &mut pack_out,
                None,
                None,
            )
            .unwrap();
            let parity = compute_parity_stats(&raw_out, &pack_out);
            assert!(
                parity.cosine_similarity >= 0.99999 && parity.max_abs_err <= 1e-3,
                "packed {quant:?} mismatch: {parity:?}"
            );
        }
    }

    #[test]
    fn streaming_sidecar_pack_matches_in_memory_repack_hashes() {
        let rows = 8usize;
        let cols = 256usize;
        let blk_bytes = 144usize;
        let mut raw = vec![0u8; rows * blk_bytes];
        for r in 0..rows {
            let blk = &mut raw[r * blk_bytes..(r + 1) * blk_bytes];
            blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
            blk[2..4].copy_from_slice(&0x3400u16.to_le_bytes());
            for (i, b) in blk[4..16].iter_mut().enumerate() {
                *b = ((r + i * 5) & 0x3F) as u8;
            }
            for (i, b) in blk[16..144].iter_mut().enumerate() {
                *b = ((r * 7 + i * 11) & 0xFF) as u8;
            }
        }
        let (full, stride) = repack_matrix_bytes(QuantType::Q4_K, &raw, rows, cols).unwrap();
        let mut chunked = vec![0u8; full.len()];
        let raw_row_bytes = QuantType::Q4_K.tensor_nbytes(cols as u64).unwrap() as usize;
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for chunk_start in (0..rows).step_by(3) {
            let take = (rows - chunk_start).min(3);
            let dst = &mut chunked[chunk_start * stride..(chunk_start + take) * stride];
            repack_rows_slice_into(
                QuantType::Q4_K,
                &raw[chunk_start * raw_row_bytes..(chunk_start + take) * raw_row_bytes],
                take,
                cols,
                stride,
                dst,
            )
            .unwrap();
            fnv1a_64_update(&mut h, dst);
        }
        assert_eq!(chunked, full);
        assert_eq!(h, fnv1a_64(&full));
    }
}
