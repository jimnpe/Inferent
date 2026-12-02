//! Custom aligned binary weight format (`.infb`, magic `"INF1"`) zero-copy parser
//! and deterministic 64-byte / page-aligned writer.
//!
//! Layout (all multi-byte integers little-endian):
//! - **Header** (64 bytes, 64-byte aligned):
//!   - `[0..4]`: Magic `b"INF1"`
//!   - `[4..8]`: Version `u32` (`1`)
//!   - `[8..12]`: Tensor count `u32`
//!   - `[12..16]`: Flags `u32` (bit 0 = cache-aligned rows, bit 1 = 4096-byte page-aligned data section)
//!   - `[16..24]`: Data section start offset `u64`
//!   - `[24..32]`: Total expected file size `u64`
//!   - `[32..36]`: Model hidden dim `u32`
//!   - `[36..40]`: Layer count `u32`
//!   - `[40..44]`: LIF decay `beta` (`f32` bits)
//!   - `[44..48]`: LIF threshold `v_th` (`f32` bits)
//!   - `[48..64]`: Reserved zero bytes (16 bytes)
//! - **Tensor Directory** (`tensor_count` entries x 128 bytes):
//!   - `[0..64]`: UTF-8 NUL-padded tensor name
//!   - `[64..68]`: `dtype` tag `u32` (`0=Bit1_58, 1=F32, 2=F16, 3=I8, 4=U8`)
//!   - `[68..72]`: `rank` `u32` (`1..=4`)
//!   - `[72..104]`: `dims` `[u64; 4]`
//!   - `[104..112]`: `data_offset` `u64` (absolute offset >= `data_section_offset`, 64-byte aligned)
//!   - `[112..120]`: `byte_len` `u64`
//!   - `[120..124]`: `row_stride_bytes` `u32`
//!   - `[124..128]`: `scale` (`f32` bits)
//! - **Data Section**: Zero-copy mapped tensor payloads starting at `data_section_offset`.

use std::borrow::Cow;
use std::collections::HashSet;
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

use inferent_core::{
    align_up, is_aligned, DType, InferentError, LifConfig, ModelMetadata, Result, TensorDescriptor,
    TensorShape, TernaryWeight, CACHE_LINE_SIZE, INFB_HEADER_SIZE, INFB_MAGIC,
    INFB_TENSOR_ENTRY_SIZE, INFB_VERSION, MIN_PAGE_SIZE, WEIGHTS_PER_BYTE,
};

use crate::alignment::{checked_span, checked_u64_to_usize, validate_offset_alignment};

/// Flag bit 0: Every tensor's `row_stride_bytes` is a multiple of 64 bytes.
pub const INFB_FLAG_CACHE_ALIGNED_ROWS: u32 = 1 << 0;

/// Flag bit 1: The data section starts on a 4096-byte page boundary.
pub const INFB_FLAG_PAGE_ALIGNED_DATA: u32 = 1 << 1;

/// Maximum UTF-8 byte length of a tensor name in an `.infb` directory entry.
pub const INFB_TENSOR_NAME_MAX_BYTES: usize = 64;

const KNOWN_FLAGS_MASK: u32 = INFB_FLAG_CACHE_ALIGNED_ROWS | INFB_FLAG_PAGE_ALIGNED_DATA;

/// Parsed 64-byte `.infb` (`INF1`) binary header.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InfbHeader {
    /// Format version (`1`).
    pub version: u32,
    /// Number of tensor directory entries.
    pub tensor_count: u32,
    /// Bitfield flags (`INFB_FLAG_*`).
    pub flags: u32,
    /// Absolute byte offset where the tensor data section begins.
    pub data_section_offset: usize,
    /// Total expected file length in bytes.
    pub total_file_size: usize,
    /// Model hidden dimension.
    pub hidden_dim: u32,
    /// Number of SNN / BitLinear layers.
    pub layer_count: u32,
    /// Default LIF decay `beta`.
    pub lif_beta: f32,
    /// Default LIF threshold `v_th`.
    pub lif_threshold: f32,
}

impl InfbHeader {
    /// Returns `true` if the cache-aligned rows flag (bit 0) is set.
    #[inline]
    pub const fn has_cache_aligned_rows(&self) -> bool {
        (self.flags & INFB_FLAG_CACHE_ALIGNED_ROWS) != 0
    }

    /// Returns `true` if the page-aligned data section flag (bit 1) is set.
    #[inline]
    pub const fn has_page_aligned_data(&self) -> bool {
        (self.flags & INFB_FLAG_PAGE_ALIGNED_DATA) != 0
    }
}

/// Zero-copy parsed `.infb` archive header, metadata, and validated tensor descriptors.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedInfb {
    /// Parsed 64-byte file header.
    pub header: InfbHeader,
    /// High-level model metadata for runtime initialization.
    pub metadata: ModelMetadata,
    /// Validated tensor descriptors pointing into the mapped byte buffer.
    pub descriptors: Vec<TensorDescriptor>,
}

/// Computes the minimum unpadded row byte width for a tensor of shape `shape` and `dtype`.
///
/// For rank 1 (`[C]`) and rank 2 (`[R, C]`), a row contains `C` elements.
/// For rank 3+ (`[D0, D1, ...]`), each outer slice `0..D0` contains `D1 * ...` elements.
pub(crate) fn tensor_unpadded_row_bytes(dtype: DType, shape: TensorShape) -> Result<usize> {
    let row_elems = if shape.rank() <= 2 {
        shape.cols()
    } else {
        let mut elems = 1usize;
        for &d in &shape.dims()[1..] {
            elems = elems.checked_mul(d).ok_or_else(|| {
                InferentError::DimensionMismatch("tensor inner dimension overflow".into())
            })?;
        }
        elems
    };
    dtype
        .row_byte_len(row_elems)
        .ok_or_else(|| InferentError::DimensionMismatch("row byte length overflow".into()))
}

/// Verifies that no two tensor descriptors refer to overlapping byte intervals.
pub(crate) fn validate_non_overlapping_spans(descriptors: &[TensorDescriptor]) -> Result<()> {
    if descriptors.len() <= 1 {
        return Ok(());
    }
    let mut spans: Vec<(usize, usize, &str)> = descriptors
        .iter()
        .map(|d| (d.data_offset, d.data_offset + d.byte_len, d.name.as_str()))
        .collect();
    spans.sort_unstable_by_key(|&(start, end, _)| (start, end));

    for pair in spans.windows(2) {
        let (prev_start, prev_end, prev_name) = pair[0];
        let (next_start, next_end, next_name) = pair[1];
        if prev_end > next_start {
            return Err(InferentError::InvalidFormat(format!(
                "overlapping tensor spans: '{prev_name}' [{prev_start}..{prev_end}) overlaps '{next_name}' [{next_start}..{next_end})"
            )));
        }
    }
    Ok(())
}

/// Parses and validates an `.infb` (`INF1`) binary archive without copying tensor payloads.
///
/// Validates:
/// - Magic bytes (`b"INF1"`), format version (`1`), flags, and zeroed reserved bytes.
/// - Exact total file size match against `bytes.len()`.
/// - Header + directory bounds without integer overflow.
/// - Data section alignment (64-byte, or 4096-byte when bit 1 is set).
/// - Every tensor's name uniqueness, dtype, rank, dims, finite scale, 64-byte `data_offset`
///   alignment, row stride constraints, non-overflowing bounds, and non-overlapping spans.
pub fn parse_infb(bytes: &[u8]) -> Result<ParsedInfb> {
    if bytes.len() < 4 {
        return Err(InferentError::OutOfBounds {
            offset: 0,
            end: 4,
            available: bytes.len(),
        });
    }

    let magic: [u8; 4] = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if magic != INFB_MAGIC {
        return Err(InferentError::InvalidMagic {
            expected: "INF1",
            found: magic,
        });
    }

    if bytes.len() < INFB_HEADER_SIZE {
        return Err(InferentError::OutOfBounds {
            offset: 0,
            end: INFB_HEADER_SIZE,
            available: bytes.len(),
        });
    }

    let version = read_u32_le(bytes, 4);
    if version != INFB_VERSION {
        return Err(InferentError::UnsupportedVersion {
            format: "INF1",
            version,
        });
    }

    let tensor_count_u32 = read_u32_le(bytes, 8);
    let tensor_count = tensor_count_u32 as usize;
    let flags = read_u32_le(bytes, 12);
    if (flags & !KNOWN_FLAGS_MASK) != 0 {
        return Err(InferentError::InvalidFormat(format!(
            "unsupported INF1 header flags: {flags:#x}"
        )));
    }

    let data_section_offset = checked_u64_to_usize(read_u64_le(bytes, 16), "data_section_offset")?;
    let total_file_size = checked_u64_to_usize(read_u64_le(bytes, 24), "total_file_size")?;
    let hidden_dim = read_u32_le(bytes, 32);
    let layer_count = read_u32_le(bytes, 36);
    let lif_beta = f32::from_bits(read_u32_le(bytes, 40));
    let lif_threshold = f32::from_bits(read_u32_le(bytes, 44));

    if !lif_beta.is_finite() || !lif_threshold.is_finite() {
        return Err(InferentError::InvalidFormat(
            "INF1 header contains non-finite LIF parameters".into(),
        ));
    }

    if bytes[48..64].iter().any(|&b| b != 0) {
        return Err(InferentError::InvalidFormat(
            "INF1 header reserved bytes [48..64] must be zero".into(),
        ));
    }

    if total_file_size > bytes.len() {
        return Err(InferentError::OutOfBounds {
            offset: 0,
            end: total_file_size,
            available: bytes.len(),
        });
    }
    if total_file_size != bytes.len() {
        return Err(InferentError::InvalidFormat(format!(
            "INF1 total_file_size mismatch: header declares {total_file_size} bytes, mapped buffer has {} bytes",
            bytes.len()
        )));
    }

    let dir_bytes = tensor_count
        .checked_mul(INFB_TENSOR_ENTRY_SIZE)
        .ok_or_else(|| InferentError::InvalidFormat("INF1 directory byte size overflow".into()))?;
    let dir_span = checked_span(INFB_HEADER_SIZE, dir_bytes, bytes.len())?;

    if data_section_offset < dir_span.end {
        return Err(InferentError::InvalidFormat(format!(
            "INF1 data_section_offset ({data_section_offset}) overlaps header/directory end ({})",
            dir_span.end
        )));
    }
    if data_section_offset > bytes.len() {
        return Err(InferentError::OutOfBounds {
            offset: data_section_offset,
            end: data_section_offset,
            available: bytes.len(),
        });
    }

    let required_section_align = if (flags & INFB_FLAG_PAGE_ALIGNED_DATA) != 0 {
        MIN_PAGE_SIZE
    } else {
        CACHE_LINE_SIZE
    };
    validate_offset_alignment(data_section_offset, required_section_align)?;

    let cache_aligned_rows = (flags & INFB_FLAG_CACHE_ALIGNED_ROWS) != 0;
    let mut descriptors = Vec::with_capacity(tensor_count);
    let mut seen_names = HashSet::with_capacity(tensor_count);

    for idx in 0..tensor_count {
        let entry_offset = INFB_HEADER_SIZE + idx * INFB_TENSOR_ENTRY_SIZE;
        let entry = &bytes[entry_offset..entry_offset + INFB_TENSOR_ENTRY_SIZE];

        let name = parse_nul_padded_name(&entry[0..INFB_TENSOR_NAME_MAX_BYTES], idx)?;
        if !seen_names.insert(name.clone()) {
            return Err(InferentError::InvalidFormat(format!(
                "duplicate tensor name '{name}' in INF1 directory"
            )));
        }

        let dtype_tag = read_u32_le(entry, 64);
        let dtype = DType::from_tag(dtype_tag).ok_or_else(|| {
            InferentError::InvalidFormat(format!(
                "unknown dtype tag {dtype_tag} for tensor '{name}'"
            ))
        })?;

        let rank_u32 = read_u32_le(entry, 68);
        if !(1..=4).contains(&rank_u32) {
            return Err(InferentError::InvalidFormat(format!(
                "invalid rank {rank_u32} for tensor '{name}' (expected 1..=4)"
            )));
        }
        let rank = rank_u32 as usize;

        let mut dims = [0usize; 4];
        for (d_idx, slot) in dims.iter_mut().enumerate().take(rank) {
            let raw_dim = read_u64_le(entry, 72 + d_idx * 8);
            *slot = checked_u64_to_usize(raw_dim, "tensor dimension")?;
        }
        let shape = TensorShape::from_slice(&dims[..rank])?;

        let data_offset = checked_u64_to_usize(read_u64_le(entry, 104), "tensor data_offset")?;
        let byte_len = checked_u64_to_usize(read_u64_le(entry, 112), "tensor byte_len")?;
        let row_stride_bytes = read_u32_le(entry, 120) as usize;
        let scale = f32::from_bits(read_u32_le(entry, 124));

        if !scale.is_finite() {
            return Err(InferentError::InvalidFormat(format!(
                "non-finite scale factor for tensor '{name}'"
            )));
        }

        if data_offset < data_section_offset {
            return Err(InferentError::InvalidFormat(format!(
                "tensor '{name}' data_offset ({data_offset}) precedes data_section_offset ({data_section_offset})"
            )));
        }
        validate_offset_alignment(data_offset, CACHE_LINE_SIZE)?;

        let min_row_bytes = tensor_unpadded_row_bytes(dtype, shape)?;
        if row_stride_bytes < min_row_bytes {
            return Err(InferentError::InvalidFormat(format!(
                "tensor '{name}' row_stride_bytes ({row_stride_bytes}) smaller than minimum row width ({min_row_bytes})"
            )));
        }
        if cache_aligned_rows && !is_aligned(row_stride_bytes, CACHE_LINE_SIZE) {
            return Err(InferentError::MisalignedOffset {
                offset: row_stride_bytes,
                required: CACHE_LINE_SIZE,
            });
        }

        let required_bytes = shape
            .rows()
            .checked_mul(row_stride_bytes)
            .ok_or_else(|| {
                InferentError::DimensionMismatch(format!(
                    "tensor '{name}' byte length overflow (rows * row_stride_bytes)"
                ))
            })?;
        if byte_len < required_bytes {
            return Err(InferentError::InvalidFormat(format!(
                "tensor '{name}' declared byte_len ({byte_len}) smaller than required rows * stride ({required_bytes})"
            )));
        }

        checked_span(data_offset, byte_len, bytes.len())?;

        descriptors.push(TensorDescriptor {
            name,
            dtype,
            shape,
            data_offset,
            byte_len,
            row_stride_bytes,
            scale,
        });
    }

    validate_non_overlapping_spans(&descriptors)?;

    let header = InfbHeader {
        version,
        tensor_count: tensor_count_u32,
        flags,
        data_section_offset,
        total_file_size,
        hidden_dim,
        layer_count,
        lif_beta,
        lif_threshold,
    };

    let metadata = ModelMetadata {
        format: "INF1".to_owned(),
        version,
        hidden_dim: hidden_dim as usize,
        layer_count: layer_count as usize,
        lif_beta,
        lif_threshold,
        tensor_count,
        file_size_bytes: bytes.len(),
    };

    Ok(ParsedInfb {
        header,
        metadata,
        descriptors,
    })
}

fn parse_nul_padded_name(field: &[u8], entry_idx: usize) -> Result<String> {
    let nul_pos = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    if nul_pos == 0 {
        return Err(InferentError::InvalidFormat(format!(
            "INF1 directory entry {entry_idx} has an empty tensor name"
        )));
    }
    let name_str = core::str::from_utf8(&field[..nul_pos]).map_err(|err| {
        InferentError::InvalidFormat(format!(
            "INF1 directory entry {entry_idx} has invalid UTF-8 tensor name: {err}"
        ))
    })?;
    Ok(name_str.to_owned())
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[inline]
fn read_u64_le(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

/// Header configuration for creating deterministic `.infb` (`INF1`) weight files.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InfbModelConfig {
    /// Model hidden state width.
    pub hidden_dim: u32,
    /// Number of SNN / BitLinear layers.
    pub layer_count: u32,
    /// Default LIF membrane decay `beta`.
    pub lif_beta: f32,
    /// Default LIF firing threshold `v_th`.
    pub lif_threshold: f32,
    /// When `true`, sets `INFB_FLAG_CACHE_ALIGNED_ROWS` and enforces 64-byte aligned row strides.
    pub cache_aligned_rows: bool,
    /// When `true`, sets `INFB_FLAG_PAGE_ALIGNED_DATA` and aligns the data section to 4096 bytes.
    pub page_aligned_data: bool,
}

impl Default for InfbModelConfig {
    fn default() -> Self {
        let lif = LifConfig::default();
        Self {
            hidden_dim: 0,
            layer_count: 0,
            lif_beta: lif.beta,
            lif_threshold: lif.base_threshold,
            cache_aligned_rows: true,
            page_aligned_data: false,
        }
    }
}

/// Validated tensor specification staged for serialization into an `.infb` archive.
#[derive(Debug, Clone, PartialEq)]
pub struct InfbTensorInput<'a> {
    /// Unique UTF-8 tensor name (`1..=64` bytes, no embedded NULs).
    pub name: String,
    /// Storage element data type.
    pub dtype: DType,
    /// Logical tensor dimensions (`1..=4`D).
    pub shape: TensorShape,
    /// Raw tensor bytes (length `>= shape.rows() * row_stride_bytes`).
    pub data: Cow<'a, [u8]>,
    /// Stride in bytes between consecutive rows.
    pub row_stride_bytes: usize,
    /// Per-tensor absmean scale factor `gamma`.
    pub scale: f32,
}

/// Compatibility alias for [`InfbTensorInput`].
pub type InfbTensorSpec<'a> = InfbTensorInput<'a>;

impl<'a> InfbTensorInput<'a> {
    /// Creates a validated tensor specification from pre-formatted row bytes.
    pub fn new(
        name: impl Into<String>,
        dtype: DType,
        shape: TensorShape,
        data: impl Into<Cow<'a, [u8]>>,
        row_stride_bytes: usize,
        scale: f32,
    ) -> Result<Self> {
        let name = name.into();
        validate_tensor_name(&name)?;
        if !scale.is_finite() {
            return Err(InferentError::InvalidConfig(format!(
                "scale factor for tensor '{name}' must be finite"
            )));
        }
        let min_row_bytes = tensor_unpadded_row_bytes(dtype, shape)?;
        if row_stride_bytes < min_row_bytes {
            return Err(InferentError::InvalidConfig(format!(
                "row_stride_bytes ({row_stride_bytes}) smaller than minimum row width ({min_row_bytes})"
            )));
        }
        if u32::try_from(row_stride_bytes).is_err() {
            return Err(InferentError::InvalidConfig(format!(
                "row_stride_bytes ({row_stride_bytes}) exceeds u32::MAX"
            )));
        }
        let required_bytes = shape
            .rows()
            .checked_mul(row_stride_bytes)
            .ok_or_else(|| {
                InferentError::DimensionMismatch("tensor byte length overflow".into())
            })?;
        let data = data.into();
        if data.len() < required_bytes {
            return Err(InferentError::OutOfBounds {
                offset: 0,
                end: required_bytes,
                available: data.len(),
            });
        }
        Ok(Self {
            name,
            dtype,
            shape,
            data,
            row_stride_bytes,
            scale,
        })
    }

    /// Creates a tensor specification from tightly packed (unpadded) row bytes,
    /// optionally padding every row up to a 64-byte cache-line boundary.
    pub fn from_unpadded_rows(
        name: impl Into<String>,
        dtype: DType,
        shape: TensorShape,
        unpadded_data: &[u8],
        scale: f32,
        cache_align_rows: bool,
    ) -> Result<Self> {
        let rows = shape.rows();
        let unpadded_row = tensor_unpadded_row_bytes(dtype, shape)?;
        let expected_unpadded = rows.checked_mul(unpadded_row).ok_or_else(|| {
            InferentError::DimensionMismatch("unpadded tensor byte length overflow".into())
        })?;
        if unpadded_data.len() != expected_unpadded {
            return Err(InferentError::DimensionMismatch(format!(
                "expected {expected_unpadded} unpadded bytes, received {}",
                unpadded_data.len()
            )));
        }

        let row_stride = if cache_align_rows {
            align_up(unpadded_row, CACHE_LINE_SIZE).ok_or_else(|| {
                InferentError::DimensionMismatch("row stride alignment overflow".into())
            })?
        } else {
            unpadded_row
        };

        let total_bytes = rows.checked_mul(row_stride).ok_or_else(|| {
            InferentError::DimensionMismatch("padded tensor byte length overflow".into())
        })?;

        let mut padded = vec![0u8; total_bytes];
        for r in 0..rows {
            let src = &unpadded_data[r * unpadded_row..(r + 1) * unpadded_row];
            let dst = &mut padded[r * row_stride..r * row_stride + unpadded_row];
            dst.copy_from_slice(src);
        }

        Self::new(name, dtype, shape, Cow::Owned(padded), row_stride, scale)
    }

    /// Packs a row-major slice of [`TernaryWeight`] values (`rows * cols`) into 2-bit
    /// LSB-first 1.58-bit rows (4 weights/byte) with optional 64-byte row padding.
    pub fn from_ternary_weights(
        name: impl Into<String>,
        rows: usize,
        cols: usize,
        weights: &[TernaryWeight],
        scale: f32,
        cache_align_rows: bool,
    ) -> Result<Self> {
        let shape = TensorShape::matrix(rows, cols)?;
        let expected_elems = shape.num_elements()?;
        if weights.len() != expected_elems {
            return Err(InferentError::DimensionMismatch(format!(
                "expected {expected_elems} ternary weights for [{rows}, {cols}], got {}",
                weights.len()
            )));
        }

        let packed_row = DType::Bit1_58
            .row_byte_len(cols)
            .ok_or_else(|| InferentError::DimensionMismatch("packed row length overflow".into()))?;
        let row_stride = if cache_align_rows {
            align_up(packed_row, CACHE_LINE_SIZE).ok_or_else(|| {
                InferentError::DimensionMismatch("cache-aligned row stride overflow".into())
            })?
        } else {
            packed_row
        };
        let total_bytes = rows.checked_mul(row_stride).ok_or_else(|| {
            InferentError::DimensionMismatch("ternary tensor byte length overflow".into())
        })?;

        let mut buf = vec![0u8; total_bytes];
        for r in 0..rows {
            let row_weights = &weights[r * cols..(r + 1) * cols];
            let dst_row = &mut buf[r * row_stride..r * row_stride + packed_row];
            for (byte_idx, dst_byte) in dst_row.iter_mut().enumerate() {
                let base = byte_idx * WEIGHTS_PER_BYTE;
                let mut quad = [TernaryWeight::Zero; WEIGHTS_PER_BYTE];
                for lane in 0..WEIGHTS_PER_BYTE {
                    if base + lane < cols {
                        quad[lane] = row_weights[base + lane];
                    }
                }
                *dst_byte = TernaryWeight::pack4(quad);
            }
        }

        Self::new(
            name,
            DType::Bit1_58,
            shape,
            Cow::Owned(buf),
            row_stride,
            scale,
        )
    }

    /// Serializes a slice of `f32` values into little-endian bytes for an `.infb` tensor.
    pub fn from_f32_slice(
        name: impl Into<String>,
        shape: TensorShape,
        values: &[f32],
        cache_align_rows: bool,
    ) -> Result<Self> {
        let expected_elems = shape.num_elements()?;
        if values.len() != expected_elems {
            return Err(InferentError::DimensionMismatch(format!(
                "expected {expected_elems} f32 values for shape {:?}, got {}",
                shape.dims(),
                values.len()
            )));
        }
        let mut raw = Vec::with_capacity(values.len() * 4);
        for &v in values {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        Self::from_unpadded_rows(name, DType::F32, shape, &raw, 1.0, cache_align_rows)
    }
}

fn validate_tensor_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(InferentError::InvalidConfig(
            "tensor name must not be empty".into(),
        ));
    }
    if name.len() > INFB_TENSOR_NAME_MAX_BYTES {
        return Err(InferentError::InvalidConfig(format!(
            "tensor name '{}' ({} bytes) exceeds {INFB_TENSOR_NAME_MAX_BYTES}-byte INF1 limit",
            name,
            name.len()
        )));
    }
    if name.as_bytes().contains(&0) {
        return Err(InferentError::InvalidConfig(format!(
            "tensor name '{name}' must not contain embedded NUL bytes"
        )));
    }
    Ok(())
}

/// Deterministic writer for `.infb` (`INF1`) 64-byte and page-aligned weight archives.
#[derive(Debug, Clone)]
pub struct InfbWriter {
    config: InfbModelConfig,
    tensors: Vec<StagedTensor>,
    seen_names: HashSet<String>,
}

#[derive(Debug, Clone)]
struct StagedTensor {
    name: String,
    dtype: DType,
    shape: TensorShape,
    data: Vec<u8>,
    row_stride_bytes: usize,
    scale: f32,
}

impl InfbWriter {
    /// Creates a new `.infb` writer with the given model header configuration.
    pub fn new(config: InfbModelConfig) -> Self {
        Self {
            config,
            tensors: Vec::new(),
            seen_names: HashSet::new(),
        }
    }

    /// Returns the configured model metadata settings.
    #[inline]
    pub const fn config(&self) -> &InfbModelConfig {
        &self.config
    }

    /// Returns the number of tensors staged so far.
    #[inline]
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Stages a validated tensor specification for inclusion in the `.infb` archive.
    pub fn add_tensor(&mut self, input: InfbTensorInput<'_>) -> Result<&mut Self> {
        validate_tensor_name(&input.name)?;
        if !input.scale.is_finite() {
            return Err(InferentError::InvalidConfig(format!(
                "non-finite scale factor for tensor '{}'",
                input.name
            )));
        }
        if self.seen_names.contains(&input.name) {
            return Err(InferentError::InvalidConfig(format!(
                "duplicate tensor name '{}'",
                input.name
            )));
        }
        let min_row_bytes = tensor_unpadded_row_bytes(input.dtype, input.shape)?;
        if input.row_stride_bytes < min_row_bytes {
            return Err(InferentError::InvalidConfig(format!(
                "tensor '{}' row_stride_bytes ({}) smaller than minimum ({min_row_bytes})",
                input.name, input.row_stride_bytes
            )));
        }
        if self.config.cache_aligned_rows && !is_aligned(input.row_stride_bytes, CACHE_LINE_SIZE) {
            return Err(InferentError::MisalignedOffset {
                offset: input.row_stride_bytes,
                required: CACHE_LINE_SIZE,
            });
        }
        if u32::try_from(input.row_stride_bytes).is_err() {
            return Err(InferentError::InvalidConfig(format!(
                "tensor '{}' row_stride_bytes exceeds u32::MAX",
                input.name
            )));
        }
        let required_bytes = input
            .shape
            .rows()
            .checked_mul(input.row_stride_bytes)
            .ok_or_else(|| {
                InferentError::DimensionMismatch("tensor byte length overflow".into())
            })?;
        if input.data.len() < required_bytes {
            return Err(InferentError::OutOfBounds {
                offset: 0,
                end: required_bytes,
                available: input.data.len(),
            });
        }

        self.seen_names.insert(input.name.clone());
        self.tensors.push(StagedTensor {
            name: input.name,
            dtype: input.dtype,
            shape: input.shape,
            data: input.data.into_owned(),
            row_stride_bytes: input.row_stride_bytes,
            scale: input.scale,
        });
        Ok(self)
    }

    /// Serializes all staged tensors and headers into a deterministic `.infb` byte buffer.
    ///
    /// All padding bytes are deterministically zeroed. Every tensor payload begins on a
    /// 64-byte boundary, and the data section begins on a 4096-byte boundary when
    /// `config.page_aligned_data` is `true` (or 64-byte boundary otherwise).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        if !self.config.lif_beta.is_finite() || !self.config.lif_threshold.is_finite() {
            return Err(InferentError::InvalidConfig(
                "InfbModelConfig LIF parameters must be finite".into(),
            ));
        }

        let tensor_count_u32 = u32::try_from(self.tensors.len()).map_err(|_| {
            InferentError::InvalidConfig("tensor count exceeds u32::MAX".into())
        })?;

        let mut flags = 0u32;
        if self.config.cache_aligned_rows {
            flags |= INFB_FLAG_CACHE_ALIGNED_ROWS;
        }
        if self.config.page_aligned_data {
            flags |= INFB_FLAG_PAGE_ALIGNED_DATA;
        }

        let dir_bytes = self
            .tensors
            .len()
            .checked_mul(INFB_TENSOR_ENTRY_SIZE)
            .ok_or_else(|| InferentError::InvalidConfig("directory size overflow".into()))?;
        let dir_end = INFB_HEADER_SIZE
            .checked_add(dir_bytes)
            .ok_or_else(|| InferentError::InvalidConfig("header + directory overflow".into()))?;

        let section_align = if self.config.page_aligned_data {
            MIN_PAGE_SIZE
        } else {
            CACHE_LINE_SIZE
        };
        let data_section_offset = align_up(dir_end, section_align).ok_or_else(|| {
            InferentError::InvalidConfig("data section alignment overflow".into())
        })?;

        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut cursor = data_section_offset;
        for tensor in &self.tensors {
            let aligned_offset = align_up(cursor, CACHE_LINE_SIZE).ok_or_else(|| {
                InferentError::InvalidConfig("tensor offset alignment overflow".into())
            })?;
            offsets.push(aligned_offset);
            cursor = aligned_offset
                .checked_add(tensor.data.len())
                .ok_or_else(|| InferentError::InvalidConfig("file size overflow".into()))?;
        }
        let total_file_size = cursor;

        let mut out = vec![0u8; total_file_size];

        // Header [0..64]
        out[0..4].copy_from_slice(&INFB_MAGIC);
        out[4..8].copy_from_slice(&INFB_VERSION.to_le_bytes());
        out[8..12].copy_from_slice(&tensor_count_u32.to_le_bytes());
        out[12..16].copy_from_slice(&flags.to_le_bytes());
        out[16..24].copy_from_slice(&(data_section_offset as u64).to_le_bytes());
        out[24..32].copy_from_slice(&(total_file_size as u64).to_le_bytes());
        out[32..36].copy_from_slice(&self.config.hidden_dim.to_le_bytes());
        out[36..40].copy_from_slice(&self.config.layer_count.to_le_bytes());
        out[40..44].copy_from_slice(&self.config.lif_beta.to_bits().to_le_bytes());
        out[44..48].copy_from_slice(&self.config.lif_threshold.to_bits().to_le_bytes());
        // [48..64] already zeroed.

        // Tensor directory + payloads
        for (idx, (tensor, &data_offset)) in self.tensors.iter().zip(offsets.iter()).enumerate() {
            let entry_start = INFB_HEADER_SIZE + idx * INFB_TENSOR_ENTRY_SIZE;
            let entry = &mut out[entry_start..entry_start + INFB_TENSOR_ENTRY_SIZE];

            let name_bytes = tensor.name.as_bytes();
            entry[0..name_bytes.len()].copy_from_slice(name_bytes);
            entry[64..68].copy_from_slice(&(tensor.dtype as u32).to_le_bytes());
            entry[68..72].copy_from_slice(&(tensor.shape.rank() as u32).to_le_bytes());

            let mut dims_u64 = [0u64; 4];
            for (d_idx, &dim) in tensor.shape.dims().iter().enumerate() {
                dims_u64[d_idx] = dim as u64;
            }
            for (d_idx, &dim) in dims_u64.iter().enumerate() {
                let start = 72 + d_idx * 8;
                entry[start..start + 8].copy_from_slice(&dim.to_le_bytes());
            }

            entry[104..112].copy_from_slice(&(data_offset as u64).to_le_bytes());
            entry[112..120].copy_from_slice(&(tensor.data.len() as u64).to_le_bytes());
            entry[120..124].copy_from_slice(&(tensor.row_stride_bytes as u32).to_le_bytes());
            entry[124..128].copy_from_slice(&tensor.scale.to_bits().to_le_bytes());

            out[data_offset..data_offset + tensor.data.len()].copy_from_slice(&tensor.data);
        }

        Ok(out)
    }

    /// Writes the serialized `.infb` archive into `writer`, returning bytes written.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> Result<usize> {
        let bytes = self.to_bytes()?;
        writer.write_all(&bytes)?;
        Ok(bytes.len())
    }

    /// Creates or truncates `path` and writes the deterministic `.infb` archive to disk.
    pub fn write_to_path(&self, path: impl AsRef<Path>) -> Result<usize> {
        let bytes = self.to_bytes()?;
        let mut file = File::create(path)?;
        file.write_all(&bytes)?;
        file.flush()?;
        Ok(bytes.len())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamWriterState {
    Planning,
    WritingData,
    Finished,
}

#[derive(Debug, Clone)]
struct PlannedTensor {
    name: String,
    dtype: DType,
    shape: TensorShape,
    data_offset: usize,
    byte_len: usize,
    row_stride_bytes: usize,
    unpadded_row_bytes: usize,
    scale: f32,
    deferred_u8: bool,
}

/// Two-phase streaming writer for frozen `.infb` (`INF1` v1) archives with `O(1 tensor)` peak RAM.
///
/// Produces bytes 100% identical to [`InfbWriter::to_bytes`] across all alignment configurations:
/// - **Phase 1 (`Planning`)**: declare all tensors via [`Self::plan_tensor`],
///   [`Self::plan_tensor_with_stride`], [`Self::plan_u8_tensor`], and optional trailing
///   [`Self::plan_deferred_u8_tensor`].
/// - **Phase 2 (`WritingData`)**: call [`Self::begin_data_section`] to emit the 64-byte header,
///   128-byte tensor directory entries, and section alignment padding, then stream each tensor's
///   payload in exact planned order.
/// - **Phase 3 (`Finished`)**: call [`Self::finish`] (any `W: Write`) or
///   [`Self::finish_with_seek`] (when patching a deferred trailing `U8` tensor or post-quantization
///   tensor scales).
#[derive(Debug, Clone)]
pub struct InfbStreamWriter {
    config: InfbModelConfig,
    state: StreamWriterState,
    planned: Vec<PlannedTensor>,
    seen_names: HashSet<String>,
    data_section_offset: usize,
    total_file_size: usize,
    next_tensor_idx: usize,
    bytes_written: usize,
    needs_header_patch: bool,
}

impl InfbStreamWriter {
    /// Creates a new streaming `.infb` (`INF1` v1) writer in the planning phase.
    pub fn new(config: InfbModelConfig) -> Self {
        Self {
            config,
            state: StreamWriterState::Planning,
            planned: Vec::new(),
            seen_names: HashSet::new(),
            data_section_offset: 0,
            total_file_size: 0,
            next_tensor_idx: 0,
            bytes_written: 0,
            needs_header_patch: false,
        }
    }

    /// Returns the configured model header parameters.
    #[inline]
    pub const fn config(&self) -> &InfbModelConfig {
        &self.config
    }

    /// Number of tensors planned so far.
    #[inline]
    pub fn planned_count(&self) -> usize {
        self.planned.len()
    }

    /// Number of planned tensors whose payloads have been streamed so far.
    #[inline]
    pub fn written_count(&self) -> usize {
        self.next_tensor_idx
    }

    /// Total bytes emitted to the underlying output stream so far.
    #[inline]
    pub fn bytes_written(&self) -> usize {
        self.bytes_written
    }

    /// Expected total `.infb` archive byte size once [`Self::begin_data_section`] has run
    /// and no unwritten deferred `U8` tensor remains.
    pub fn expected_total_file_size(&self) -> Option<usize> {
        if self.state == StreamWriterState::Planning {
            return None;
        }
        let has_pending_deferred = self
            .planned
            .get(self.next_tensor_idx..)
            .is_some_and(|rem| rem.iter().any(|p| p.deferred_u8));
        if has_pending_deferred {
            None
        } else {
            Some(self.total_file_size)
        }
    }

    fn ensure_planning(&self) -> Result<()> {
        if self.state != StreamWriterState::Planning {
            return Err(InferentError::InvalidConfig(
                "cannot plan tensors after begin_data_section has been called".into(),
            ));
        }
        if self.planned.last().is_some_and(|p| p.deferred_u8) {
            return Err(InferentError::InvalidConfig(
                "cannot plan additional tensors after plan_deferred_u8_tensor (must be final entry)".into(),
            ));
        }
        Ok(())
    }

    /// Declares a tensor with automatic row stride calculation (64-byte aligned when
    /// `config.cache_aligned_rows` is `true`), returning its directory index.
    pub fn plan_tensor(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: TensorShape,
        scale: f32,
    ) -> Result<usize> {
        let unpadded = tensor_unpadded_row_bytes(dtype, shape)?;
        let row_stride = if self.config.cache_aligned_rows {
            align_up(unpadded, CACHE_LINE_SIZE).ok_or_else(|| {
                InferentError::DimensionMismatch("row stride alignment overflow".into())
            })?
        } else {
            unpadded
        };
        self.plan_tensor_with_stride(name, dtype, shape, row_stride, scale)
    }

    /// Declares a tensor with an explicit `row_stride_bytes`, returning its directory index.
    pub fn plan_tensor_with_stride(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: TensorShape,
        row_stride_bytes: usize,
        scale: f32,
    ) -> Result<usize> {
        self.ensure_planning()?;
        let name = name.into();
        validate_tensor_name(&name)?;
        if !scale.is_finite() {
            return Err(InferentError::InvalidConfig(format!(
                "non-finite scale factor for tensor '{name}'"
            )));
        }
        if self.seen_names.contains(&name) {
            return Err(InferentError::InvalidConfig(format!(
                "duplicate tensor name '{name}'"
            )));
        }
        let unpadded_row_bytes = tensor_unpadded_row_bytes(dtype, shape)?;
        if row_stride_bytes < unpadded_row_bytes {
            return Err(InferentError::InvalidConfig(format!(
                "tensor '{name}' row_stride_bytes ({row_stride_bytes}) smaller than minimum ({unpadded_row_bytes})"
            )));
        }
        if self.config.cache_aligned_rows && !is_aligned(row_stride_bytes, CACHE_LINE_SIZE) {
            return Err(InferentError::MisalignedOffset {
                offset: row_stride_bytes,
                required: CACHE_LINE_SIZE,
            });
        }
        if u32::try_from(row_stride_bytes).is_err() {
            return Err(InferentError::InvalidConfig(format!(
                "tensor '{name}' row_stride_bytes exceeds u32::MAX"
            )));
        }
        let byte_len = shape
            .rows()
            .checked_mul(row_stride_bytes)
            .ok_or_else(|| InferentError::DimensionMismatch("tensor byte length overflow".into()))?;

        let idx = self.planned.len();
        self.seen_names.insert(name.clone());
        self.planned.push(PlannedTensor {
            name,
            dtype,
            shape,
            data_offset: 0,
            byte_len,
            row_stride_bytes,
            unpadded_row_bytes,
            scale,
            deferred_u8: false,
        });
        Ok(idx)
    }

    /// Declares a 1D `DType::U8` metadata tensor of known non-zero `byte_len`.
    pub fn plan_u8_tensor(&mut self, name: impl Into<String>, byte_len: usize) -> Result<usize> {
        let shape = TensorShape::vector(byte_len)?;
        self.plan_tensor(name, DType::U8, shape, 1.0)
    }

    /// Reserves the final directory slot for a 1D `DType::U8` tensor whose length is determined
    /// at write time (e.g., `__inferent.conversion.json` serialized after streaming all weights).
    ///
    /// Requires finalizing the archive via [`Self::finish_with_seek`]. No tensors may be planned
    /// after this call.
    pub fn plan_deferred_u8_tensor(&mut self, name: impl Into<String>) -> Result<usize> {
        self.ensure_planning()?;
        let name = name.into();
        validate_tensor_name(&name)?;
        if self.seen_names.contains(&name) {
            return Err(InferentError::InvalidConfig(format!(
                "duplicate tensor name '{name}'"
            )));
        }
        let idx = self.planned.len();
        self.seen_names.insert(name.clone());
        self.planned.push(PlannedTensor {
            name,
            dtype: DType::U8,
            shape: TensorShape::vector(1)?,
            data_offset: 0,
            byte_len: 0,
            row_stride_bytes: 0,
            unpadded_row_bytes: 0,
            scale: 1.0,
            deferred_u8: true,
        });
        self.needs_header_patch = true;
        Ok(idx)
    }

    /// Updates the stored per-tensor `scale` for a planned tensor before finalization.
    ///
    /// If called after [`Self::begin_data_section`], marks the header/directory for patching
    /// via [`Self::finish_with_seek`].
    pub fn set_tensor_scale(&mut self, index: usize, scale: f32) -> Result<()> {
        if self.state == StreamWriterState::Finished {
            return Err(InferentError::InvalidConfig(
                "cannot modify tensor scale after stream writer is finished".into(),
            ));
        }
        if !scale.is_finite() {
            return Err(InferentError::InvalidConfig(format!(
                "tensor scale must be finite, got {scale}"
            )));
        }
        let available = self.planned.len();
        let entry = self.planned.get_mut(index).ok_or(InferentError::OutOfBounds {
            offset: index,
            end: index.saturating_add(1),
            available,
        })?;
        entry.scale = scale;
        if self.state == StreamWriterState::WritingData {
            self.needs_header_patch = true;
        }
        Ok(())
    }

    /// Finalizes the directory layout and writes the 64-byte `INF1` v1 header, tensor directory,
    /// and zero alignment padding up to `data_section_offset`.
    pub fn begin_data_section<W: Write>(&mut self, writer: &mut W) -> Result<usize> {
        if self.state != StreamWriterState::Planning {
            return Err(InferentError::InvalidConfig(
                "begin_data_section may only be called once in the Planning phase".into(),
            ));
        }
        if !self.config.lif_beta.is_finite() || !self.config.lif_threshold.is_finite() {
            return Err(InferentError::InvalidConfig(
                "InfbModelConfig LIF parameters must be finite".into(),
            ));
        }
        let _ = u32::try_from(self.planned.len())
            .map_err(|_| InferentError::InvalidConfig("tensor count exceeds u32::MAX".into()))?;

        let dir_bytes = self
            .planned
            .len()
            .checked_mul(INFB_TENSOR_ENTRY_SIZE)
            .ok_or_else(|| InferentError::InvalidConfig("directory size overflow".into()))?;
        let dir_end = INFB_HEADER_SIZE
            .checked_add(dir_bytes)
            .ok_or_else(|| InferentError::InvalidConfig("header + directory overflow".into()))?;

        let section_align = if self.config.page_aligned_data {
            MIN_PAGE_SIZE
        } else {
            CACHE_LINE_SIZE
        };
        let data_section_offset = align_up(dir_end, section_align).ok_or_else(|| {
            InferentError::InvalidConfig("data section alignment overflow".into())
        })?;

        let mut cursor = data_section_offset;
        for tensor in &mut self.planned {
            let aligned_offset = align_up(cursor, CACHE_LINE_SIZE).ok_or_else(|| {
                InferentError::InvalidConfig("tensor offset alignment overflow".into())
            })?;
            tensor.data_offset = aligned_offset;
            cursor = aligned_offset
                .checked_add(tensor.byte_len)
                .ok_or_else(|| InferentError::InvalidConfig("file size overflow".into()))?;
        }

        self.data_section_offset = data_section_offset;
        self.total_file_size = cursor;

        self.write_header_and_directory(writer)?;
        write_zeros(writer, data_section_offset - dir_end)?;

        self.bytes_written = data_section_offset;
        self.state = StreamWriterState::WritingData;
        Ok(data_section_offset)
    }

    fn write_header_and_directory<W: Write>(&self, writer: &mut W) -> Result<()> {
        let tensor_count_u32 = self.planned.len() as u32;
        let mut flags = 0u32;
        if self.config.cache_aligned_rows {
            flags |= INFB_FLAG_CACHE_ALIGNED_ROWS;
        }
        if self.config.page_aligned_data {
            flags |= INFB_FLAG_PAGE_ALIGNED_DATA;
        }

        let mut header = [0u8; INFB_HEADER_SIZE];
        header[0..4].copy_from_slice(&INFB_MAGIC);
        header[4..8].copy_from_slice(&INFB_VERSION.to_le_bytes());
        header[8..12].copy_from_slice(&tensor_count_u32.to_le_bytes());
        header[12..16].copy_from_slice(&flags.to_le_bytes());
        header[16..24].copy_from_slice(&(self.data_section_offset as u64).to_le_bytes());
        header[24..32].copy_from_slice(&(self.total_file_size as u64).to_le_bytes());
        header[32..36].copy_from_slice(&self.config.hidden_dim.to_le_bytes());
        header[36..40].copy_from_slice(&self.config.layer_count.to_le_bytes());
        header[40..44].copy_from_slice(&self.config.lif_beta.to_bits().to_le_bytes());
        header[44..48].copy_from_slice(&self.config.lif_threshold.to_bits().to_le_bytes());
        // header[48..64] strictly zeroed.
        writer.write_all(&header)?;

        let mut entry = [0u8; INFB_TENSOR_ENTRY_SIZE];
        for tensor in &self.planned {
            entry.fill(0);
            let name_bytes = tensor.name.as_bytes();
            entry[0..name_bytes.len()].copy_from_slice(name_bytes);
            entry[64..68].copy_from_slice(&(tensor.dtype as u32).to_le_bytes());
            entry[68..72].copy_from_slice(&(tensor.shape.rank() as u32).to_le_bytes());
            for (d_idx, &dim) in tensor.shape.dims().iter().enumerate() {
                let start = 72 + d_idx * 8;
                entry[start..start + 8].copy_from_slice(&(dim as u64).to_le_bytes());
            }
            entry[104..112].copy_from_slice(&(tensor.data_offset as u64).to_le_bytes());
            entry[112..120].copy_from_slice(&(tensor.byte_len as u64).to_le_bytes());
            entry[120..124].copy_from_slice(&(tensor.row_stride_bytes as u32).to_le_bytes());
            entry[124..128].copy_from_slice(&tensor.scale.to_bits().to_le_bytes());
            writer.write_all(&entry)?;
        }

        Ok(())
    }

    fn current_planned(&self) -> Result<&PlannedTensor> {
        if self.state != StreamWriterState::WritingData {
            return Err(InferentError::InvalidConfig(
                "stream writer is not in the WritingData phase".into(),
            ));
        }
        self.planned.get(self.next_tensor_idx).ok_or_else(|| {
            InferentError::InvalidConfig("all planned tensors have already been written".into())
        })
    }

    fn pad_to_offset<W: Write>(&mut self, writer: &mut W, target_offset: usize) -> Result<()> {
        if target_offset < self.bytes_written {
            return Err(InferentError::InvalidFormat(format!(
                "stream offset regression: target {target_offset} < bytes_written {}",
                self.bytes_written
            )));
        }
        let pad = target_offset - self.bytes_written;
        if pad > 0 {
            write_zeros(writer, pad)?;
            self.bytes_written += pad;
        }
        Ok(())
    }

    /// Streams pre-padded tensor bytes matching the next planned tensor's exact `byte_len`.
    pub fn write_tensor_bytes<W: Write>(
        &mut self,
        writer: &mut W,
        padded_bytes: &[u8],
    ) -> Result<()> {
        let (target_offset, expected_len, deferred) = {
            let cur = self.current_planned()?;
            (cur.data_offset, cur.byte_len, cur.deferred_u8)
        };
        if deferred {
            return Err(InferentError::InvalidConfig(
                "deferred U8 tensor must be written via write_u8_tensor".into(),
            ));
        }
        if padded_bytes.len() != expected_len {
            return Err(InferentError::DimensionMismatch(format!(
                "expected {expected_len} padded bytes for tensor '{}', received {}",
                self.planned[self.next_tensor_idx].name,
                padded_bytes.len()
            )));
        }

        self.pad_to_offset(writer, target_offset)?;
        writer.write_all(padded_bytes)?;
        self.bytes_written += padded_bytes.len();
        self.next_tensor_idx += 1;
        Ok(())
    }

    /// Streams tightly packed (unpadded) row bytes for the next planned tensor, inserting
    /// deterministic zero row padding with zero heap allocations.
    pub fn write_tensor_unpadded_rows<W: Write>(
        &mut self,
        writer: &mut W,
        unpadded_bytes: &[u8],
    ) -> Result<()> {
        let (target_offset, rows, unpadded_row, row_stride, deferred) = {
            let cur = self.current_planned()?;
            (
                cur.data_offset,
                cur.shape.rows(),
                cur.unpadded_row_bytes,
                cur.row_stride_bytes,
                cur.deferred_u8,
            )
        };
        if deferred {
            return Err(InferentError::InvalidConfig(
                "deferred U8 tensor must be written via write_u8_tensor".into(),
            ));
        }
        let expected_unpadded = rows.checked_mul(unpadded_row).ok_or_else(|| {
            InferentError::DimensionMismatch("unpadded tensor byte length overflow".into())
        })?;
        if unpadded_bytes.len() != expected_unpadded {
            return Err(InferentError::DimensionMismatch(format!(
                "expected {expected_unpadded} unpadded bytes for tensor '{}', received {}",
                self.planned[self.next_tensor_idx].name,
                unpadded_bytes.len()
            )));
        }

        self.pad_to_offset(writer, target_offset)?;
        let row_pad = row_stride - unpadded_row;
        if row_pad == 0 {
            writer.write_all(unpadded_bytes)?;
            self.bytes_written += unpadded_bytes.len();
        } else {
            for r in 0..rows {
                let row_slice = &unpadded_bytes[r * unpadded_row..(r + 1) * unpadded_row];
                writer.write_all(row_slice)?;
                write_zeros(writer, row_pad)?;
                self.bytes_written += row_stride;
            }
        }
        self.next_tensor_idx += 1;
        Ok(())
    }

    /// Streams a 1D `DType::U8` payload (such as UTF-8 JSON metadata), supporting both
    /// fixed-length [`Self::plan_u8_tensor`] and deferred [`Self::plan_deferred_u8_tensor`] slots.
    pub fn write_u8_tensor<W: Write>(&mut self, writer: &mut W, bytes: &[u8]) -> Result<()> {
        let (dtype, rank, deferred, target_offset) = {
            let cur = self.current_planned()?;
            (cur.dtype, cur.shape.rank(), cur.deferred_u8, cur.data_offset)
        };
        if dtype != DType::U8 {
            return Err(InferentError::DTypeMismatch {
                expected: DType::U8.name(),
                found: dtype.name(),
            });
        }
        if rank != 1 {
            return Err(InferentError::DimensionMismatch(format!(
                "write_u8_tensor requires rank-1 tensor, found rank {rank}"
            )));
        }

        if !deferred {
            return self.write_tensor_unpadded_rows(writer, bytes);
        }

        let shape = TensorShape::vector(bytes.len())?;
        let unpadded = bytes.len();
        let row_stride = if self.config.cache_aligned_rows {
            align_up(unpadded, CACHE_LINE_SIZE).ok_or_else(|| {
                InferentError::DimensionMismatch("deferred U8 row stride overflow".into())
            })?
        } else {
            unpadded
        };
        if u32::try_from(row_stride).is_err() {
            return Err(InferentError::InvalidConfig(
                "deferred U8 tensor row_stride_bytes exceeds u32::MAX".into(),
            ));
        }
        let new_total_size = target_offset.checked_add(row_stride).ok_or_else(|| {
            InferentError::InvalidConfig("deferred U8 tensor file size overflow".into())
        })?;

        self.pad_to_offset(writer, target_offset)?;
        writer.write_all(bytes)?;
        let pad = row_stride - unpadded;
        if pad > 0 {
            write_zeros(writer, pad)?;
        }

        let cur = &mut self.planned[self.next_tensor_idx];
        cur.shape = shape;
        cur.unpadded_row_bytes = unpadded;
        cur.row_stride_bytes = row_stride;
        cur.byte_len = row_stride;
        cur.deferred_u8 = false;

        self.total_file_size = new_total_size;
        self.bytes_written = new_total_size;
        self.next_tensor_idx += 1;
        Ok(())
    }

    /// Streams `f32` values into a planned `DType::F32` tensor using a fixed stack buffer
    /// (zero heap allocations) with deterministic row padding.
    pub fn write_f32_tensor<W: Write>(&mut self, writer: &mut W, values: &[f32]) -> Result<()> {
        let (dtype, shape, target_offset, unpadded_row, row_stride, name_idx) = {
            let cur = self.current_planned()?;
            (
                cur.dtype,
                cur.shape,
                cur.data_offset,
                cur.unpadded_row_bytes,
                cur.row_stride_bytes,
                self.next_tensor_idx,
            )
        };
        if dtype != DType::F32 {
            return Err(InferentError::DTypeMismatch {
                expected: DType::F32.name(),
                found: dtype.name(),
            });
        }
        let expected_elems = shape.num_elements()?;
        if values.len() != expected_elems {
            return Err(InferentError::DimensionMismatch(format!(
                "expected {expected_elems} f32 values for tensor '{}', got {}",
                self.planned[name_idx].name,
                values.len()
            )));
        }

        self.pad_to_offset(writer, target_offset)?;
        let rows = shape.rows();
        let row_elems = expected_elems / rows;
        let row_pad = row_stride - unpadded_row;
        let mut buf = [0u8; MIN_PAGE_SIZE];

        for r in 0..rows {
            let row_vals = &values[r * row_elems..(r + 1) * row_elems];
            for chunk in row_vals.chunks(MIN_PAGE_SIZE / 4) {
                let mut pos = 0usize;
                for &v in chunk {
                    buf[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
                    pos += 4;
                }
                writer.write_all(&buf[..pos])?;
            }
            if row_pad > 0 {
                write_zeros(writer, row_pad)?;
            }
            self.bytes_written += row_stride;
        }
        self.next_tensor_idx += 1;
        Ok(())
    }

    /// Encodes `f32` values to IEEE-754 `f16` (round-to-nearest-even) and streams them into a
    /// planned `DType::F16` tensor using a fixed stack buffer (zero heap allocations).
    pub fn write_f16_tensor<W: Write>(&mut self, writer: &mut W, values: &[f32]) -> Result<()> {
        let (dtype, shape, target_offset, unpadded_row, row_stride, name_idx) = {
            let cur = self.current_planned()?;
            (
                cur.dtype,
                cur.shape,
                cur.data_offset,
                cur.unpadded_row_bytes,
                cur.row_stride_bytes,
                self.next_tensor_idx,
            )
        };
        if dtype != DType::F16 {
            return Err(InferentError::DTypeMismatch {
                expected: DType::F16.name(),
                found: dtype.name(),
            });
        }
        let expected_elems = shape.num_elements()?;
        if values.len() != expected_elems {
            return Err(InferentError::DimensionMismatch(format!(
                "expected {expected_elems} f32 values for F16 tensor '{}', got {}",
                self.planned[name_idx].name,
                values.len()
            )));
        }

        self.pad_to_offset(writer, target_offset)?;
        let rows = shape.rows();
        let row_elems = expected_elems / rows;
        let row_pad = row_stride - unpadded_row;
        let mut buf = [0u8; MIN_PAGE_SIZE];

        for r in 0..rows {
            let row_vals = &values[r * row_elems..(r + 1) * row_elems];
            for chunk in row_vals.chunks(MIN_PAGE_SIZE / 2) {
                let mut pos = 0usize;
                for &v in chunk {
                    let bits = crate::dequant::f32_to_f16(v);
                    buf[pos..pos + 2].copy_from_slice(&bits.to_le_bytes());
                    pos += 2;
                }
                writer.write_all(&buf[..pos])?;
            }
            if row_pad > 0 {
                write_zeros(writer, row_pad)?;
            }
            self.bytes_written += row_stride;
        }
        self.next_tensor_idx += 1;
        Ok(())
    }

    /// Streams pre-encoded IEEE-754 `f16` `u16` bit patterns into a planned `DType::F16` tensor
    /// using a fixed stack buffer (zero heap allocations).
    pub fn write_f16_bits_tensor<W: Write>(&mut self, writer: &mut W, bits: &[u16]) -> Result<()> {
        let (dtype, shape, target_offset, unpadded_row, row_stride, name_idx) = {
            let cur = self.current_planned()?;
            (
                cur.dtype,
                cur.shape,
                cur.data_offset,
                cur.unpadded_row_bytes,
                cur.row_stride_bytes,
                self.next_tensor_idx,
            )
        };
        if dtype != DType::F16 {
            return Err(InferentError::DTypeMismatch {
                expected: DType::F16.name(),
                found: dtype.name(),
            });
        }
        let expected_elems = shape.num_elements()?;
        if bits.len() != expected_elems {
            return Err(InferentError::DimensionMismatch(format!(
                "expected {expected_elems} f16 elements for tensor '{}', got {}",
                self.planned[name_idx].name,
                bits.len()
            )));
        }

        self.pad_to_offset(writer, target_offset)?;
        let rows = shape.rows();
        let row_elems = expected_elems / rows;
        let row_pad = row_stride - unpadded_row;
        let mut buf = [0u8; MIN_PAGE_SIZE];

        for r in 0..rows {
            let row_bits = &bits[r * row_elems..(r + 1) * row_elems];
            for chunk in row_bits.chunks(MIN_PAGE_SIZE / 2) {
                let mut pos = 0usize;
                for &h in chunk {
                    buf[pos..pos + 2].copy_from_slice(&h.to_le_bytes());
                    pos += 2;
                }
                writer.write_all(&buf[..pos])?;
            }
            if row_pad > 0 {
                write_zeros(writer, row_pad)?;
            }
            self.bytes_written += row_stride;
        }
        self.next_tensor_idx += 1;
        Ok(())
    }

    /// Completes a non-seeking streaming `.infb` write and flushes `writer`.
    ///
    /// Fails with [`InferentError::InvalidConfig`] if a deferred `U8` tensor or post-header
    /// scale update requires header patching (use [`Self::finish_with_seek`] in that case).
    pub fn finish<W: Write>(&mut self, writer: &mut W) -> Result<usize> {
        if self.state != StreamWriterState::WritingData {
            return Err(InferentError::InvalidConfig(
                "finish may only be called once in the WritingData phase".into(),
            ));
        }
        if self.needs_header_patch {
            return Err(InferentError::InvalidConfig(
                "header/directory patch required for deferred U8 tensor or updated scales; call finish_with_seek instead".into(),
            ));
        }
        if self.next_tensor_idx != self.planned.len() {
            return Err(InferentError::InvalidConfig(format!(
                "incomplete stream write: wrote {} of {} planned tensors",
                self.next_tensor_idx,
                self.planned.len()
            )));
        }
        if self.bytes_written != self.total_file_size {
            return Err(InferentError::InvalidFormat(format!(
                "stream byte count mismatch: wrote {}, expected {}",
                self.bytes_written, self.total_file_size
            )));
        }
        writer.flush()?;
        self.state = StreamWriterState::Finished;
        Ok(self.total_file_size)
    }

    /// Completes a streaming `.infb` write, rewriting the 64-byte header and tensor directory
    /// at offset `0` if a deferred trailing `U8` tensor or updated tensor scale was recorded.
    pub fn finish_with_seek<W: Write + Seek>(&mut self, writer: &mut W) -> Result<usize> {
        if self.state != StreamWriterState::WritingData {
            return Err(InferentError::InvalidConfig(
                "finish_with_seek may only be called once in the WritingData phase".into(),
            ));
        }
        if self.next_tensor_idx != self.planned.len() {
            return Err(InferentError::InvalidConfig(format!(
                "incomplete stream write: wrote {} of {} planned tensors",
                self.next_tensor_idx,
                self.planned.len()
            )));
        }
        if self.bytes_written != self.total_file_size {
            return Err(InferentError::InvalidFormat(format!(
                "stream byte count mismatch: wrote {}, expected {}",
                self.bytes_written, self.total_file_size
            )));
        }
        if self.needs_header_patch {
            writer.seek(SeekFrom::Start(0))?;
            self.write_header_and_directory(writer)?;
            writer.seek(SeekFrom::Start(self.total_file_size as u64))?;
            self.needs_header_patch = false;
        }
        writer.flush()?;
        self.state = StreamWriterState::Finished;
        Ok(self.total_file_size)
    }
}

fn write_zeros<W: Write>(writer: &mut W, mut count: usize) -> Result<()> {
    static ZERO_BUF: [u8; MIN_PAGE_SIZE] = [0u8; MIN_PAGE_SIZE];
    while count > 0 {
        let chunk = count.min(ZERO_BUF.len());
        writer.write_all(&ZERO_BUF[..chunk])?;
        count -= chunk;
    }
    Ok(())
}
