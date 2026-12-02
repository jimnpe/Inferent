//! Zero-copy GGUF v2/v3 parser, full metadata extractor, and synthetic GGUF archive builder.
//!
//! Validates magic (`b"GGUF"`), version (`2` or `3`), metadata key-value sections
//! (including `general.alignment`, defaulting to 32 bytes, and model architecture hints),
//! tensor info directory, aligned `tensor_data_offset`, and non-overlapping payload spans
//! strictly within file bounds without copying any weight payloads.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};

use inferent_core::{
    align_up, DType, InferentError, LifConfig, ModelMetadata, Result, TensorDescriptor,
    TensorShape,
};

use crate::alignment::{
    checked_slice, checked_span, checked_u64_to_usize, validate_offset_alignment,
};
use crate::format::{tensor_unpadded_row_bytes, validate_non_overlapping_spans};

/// GGUF binary magic header (`"GGUF"`).
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";

/// Supported GGUF format version 2.
pub const GGUF_VERSION_2: u32 = 2;

/// Supported GGUF format version 3.
pub const GGUF_VERSION_3: u32 = 3;

/// Default GGUF tensor data alignment in bytes when `general.alignment` is omitted.
pub const GGUF_DEFAULT_ALIGNMENT: usize = 32;

const GGUF_HEADER_SIZE: usize = 24;

/// Maximum allowed GGUF metadata KV entries per archive.
pub const MAX_GGUF_KV_COUNT: usize = 65_536;
/// Maximum allowed GGUF tensors per archive.
pub const MAX_GGUF_TENSOR_COUNT: usize = 1_048_576;
/// Maximum allowed elements in any single GGUF metadata array (covers 512k+ vocab/merges).
pub const MAX_GGUF_ARRAY_LEN: usize = 4_194_304;
/// Maximum cumulative array elements retained across all KVs in [`parse_gguf_with_metadata`].
pub const MAX_GGUF_TOTAL_ARRAY_ELEMENTS: usize = 8_388_608;
/// Maximum allowed byte length of any single GGUF string (16 MiB).
pub const MAX_GGUF_STRING_LEN: usize = 16 * 1024 * 1024;
/// Maximum allowed nesting depth for nested `GGUF_TYPE_ARRAY` metadata values.
pub const MAX_GGUF_ARRAY_DEPTH: usize = 8;

// Standard GGUF metadata value type discriminants.
/// GGUF metadata type: `u8`.
pub const GGUF_TYPE_UINT8: u32 = 0;
/// GGUF metadata type: `i8`.
pub const GGUF_TYPE_INT8: u32 = 1;
/// GGUF metadata type: `u16`.
pub const GGUF_TYPE_UINT16: u32 = 2;
/// GGUF metadata type: `i16`.
pub const GGUF_TYPE_INT16: u32 = 3;
/// GGUF metadata type: `u32`.
pub const GGUF_TYPE_UINT32: u32 = 4;
/// GGUF metadata type: `i32`.
pub const GGUF_TYPE_INT32: u32 = 5;
/// GGUF metadata type: `f32`.
pub const GGUF_TYPE_FLOAT32: u32 = 6;
/// GGUF metadata type: `bool` (1 byte).
pub const GGUF_TYPE_BOOL: u32 = 7;
/// GGUF metadata type: length-prefixed string.
pub const GGUF_TYPE_STRING: u32 = 8;
/// GGUF metadata type: typed array (may be nested).
pub const GGUF_TYPE_ARRAY: u32 = 9;
/// GGUF metadata type: `u64`.
pub const GGUF_TYPE_UINT64: u32 = 10;
/// GGUF metadata type: `i64`.
pub const GGUF_TYPE_INT64: u32 = 11;
/// GGUF metadata type: `f64`.
pub const GGUF_TYPE_FLOAT64: u32 = 12;

/// Supported GGML tensor element/block quantization types inside GGUF archives (all 20 variants).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    /// IEEE-754 32-bit float (`GGML_TYPE_F32 = 0`).
    F32 = 0,
    /// IEEE-754 16-bit float (`GGML_TYPE_F16 = 1`).
    F16 = 1,
    /// 4-bit block quantization (`GGML_TYPE_Q4_0 = 2`, 32 elems / 18 bytes).
    Q4_0 = 2,
    /// 4-bit block quantization with min (`GGML_TYPE_Q4_1 = 3`, 32 elems / 20 bytes).
    Q4_1 = 3,
    /// 5-bit block quantization (`GGML_TYPE_Q5_0 = 6`, 32 elems / 22 bytes).
    Q5_0 = 6,
    /// 5-bit block quantization with min (`GGML_TYPE_Q5_1 = 7`, 32 elems / 24 bytes).
    Q5_1 = 7,
    /// 8-bit block quantization (`GGML_TYPE_Q8_0 = 8`, 32 elems / 34 bytes).
    Q8_0 = 8,
    /// 8-bit block quantization with sum helper (`GGML_TYPE_Q8_1 = 9`, 32 elems / 36 bytes).
    Q8_1 = 9,
    /// 2-bit K-quant (`GGML_TYPE_Q2_K = 10`, 256 elems / 84 bytes).
    Q2K = 10,
    /// 3-bit K-quant (`GGML_TYPE_Q3_K = 11`, 256 elems / 110 bytes).
    Q3K = 11,
    /// 4-bit K-quant (`GGML_TYPE_Q4_K = 12`, 256 elems / 144 bytes).
    Q4K = 12,
    /// 5-bit K-quant (`GGML_TYPE_Q5_K = 13`, 256 elems / 176 bytes).
    Q5K = 13,
    /// 6-bit K-quant (`GGML_TYPE_Q6_K = 14`, 256 elems / 210 bytes).
    Q6K = 14,
    /// 8-bit K-quant (`GGML_TYPE_Q8_K = 15`, 256 elems / 292 bytes).
    Q8K = 15,
    /// Signed 8-bit integer (`GGML_TYPE_I8 = 24`).
    I8 = 24,
    /// BFloat16 (`GGML_TYPE_BF16 = 30`).
    Bf16 = 30,
    /// BitNet 1.58-bit base-3 ternary (`GGML_TYPE_TQ1_0 = 34`, 256 elems / 54 bytes).
    Tq1_0 = 34,
    /// BitNet 1.58-bit 2-bit ternary (`GGML_TYPE_TQ2_0 = 35`, 256 elems / 66 bytes).
    Tq2_0 = 35,
    /// Microsoft BitNet.cpp packed 2-bit ternary (`GGML_TYPE_I2_S = 36`, 128 elems / 32 bytes + 32B tensor tail).
    I2S = 36,
    /// PrismML 1-bit bipolar quantization (`GGML_TYPE_Q1_0 = 41`, 128 elems / 18 bytes: 2B f16 scale + 16B packed bits).
    Q1_0 = 41,
    /// Inferent native 1.58-bit 2-bit packed ternary (4 weights/byte, no interleaved block header).
    InferentBit1_58 = 100,
}

impl GgmlType {
    /// Decodes a raw GGML type discriminant from a GGUF tensor info entry.
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            9 => Some(Self::Q8_1),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            15 => Some(Self::Q8K),
            24 => Some(Self::I8),
            30 => Some(Self::Bf16),
            34 => Some(Self::Tq1_0),
            35 => Some(Self::Tq2_0),
            36 => Some(Self::I2S),
            41 => Some(Self::Q1_0),
            100 => Some(Self::InferentBit1_58),
            _ => None,
        }
    }

    /// Canonical llama.cpp / GGML type name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::I8 => "I8",
            Self::Bf16 => "BF16",
            Self::Tq1_0 => "TQ1_0",
            Self::Tq2_0 => "TQ2_0",
            Self::I2S => "I2_S",
            Self::Q1_0 => "Q1_0",
            Self::InferentBit1_58 => "INFERENT_BIT1_58",
        }
    }

    /// Logical elements per quantization block (`1` for scalar types, `4` for `InferentBit1_58`).
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::I8 | Self::Bf16 => 1,
            Self::InferentBit1_58 => 4,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 => 32,
            Self::I2S | Self::Q1_0 => 128,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q8K
            | Self::Tq1_0
            | Self::Tq2_0 => 256,
        }
    }

    /// Encoded bytes per quantization block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::I8 | Self::InferentBit1_58 => 1,
            Self::Q4_0 | Self::Q1_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
            Self::Tq1_0 => 54,
            Self::Tq2_0 => 66,
            Self::I2S => 32,
        }
    }

    /// Trailing per-tensor footer bytes (`32` for `I2_S`, `0` for all other types).
    pub const fn tensor_tail_bytes(self) -> usize {
        match self {
            Self::I2S => 32,
            _ => 0,
        }
    }

    /// Returns `true` if this GGML type natively encodes 1.58-bit ternary weights
    /// that can be unpacked directly without intermediate `f32` re-quantization.
    pub const fn is_native_ternary(self) -> bool {
        matches!(
            self,
            Self::Tq1_0 | Self::Tq2_0 | Self::I2S | Self::InferentBit1_58
        )
    }

    /// Maps the GGML type to the corresponding [`DType`] used by [`TensorDescriptor`].
    ///
    /// Block-quantized formats and `BF16` map to [`DType::U8`] raw packed bytes so
    /// downstream kernels never misinterpret quantized/BF16 bytes as IEEE-754 F16 or
    /// raw `DType::Bit1_58` weights.
    pub const fn to_dtype(self) -> DType {
        match self {
            Self::F32 => DType::F32,
            Self::F16 => DType::F16,
            Self::I8 => DType::I8,
            Self::InferentBit1_58 => DType::Bit1_58,
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q8K
            | Self::Bf16
            | Self::Tq1_0
            | Self::Tq2_0
            | Self::I2S
            | Self::Q1_0 => DType::U8,
        }
    }

    /// Block geometry `(elements_per_block, bytes_per_block)` for block-quantized formats.
    pub const fn block_geometry(self) -> Option<(usize, usize)> {
        match self {
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q8_1 => Some((32, 36)),
            Self::Q2K => Some((256, 84)),
            Self::Q3K => Some((256, 110)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            Self::Q8K => Some((256, 292)),
            Self::Tq1_0 => Some((256, 54)),
            Self::Tq2_0 => Some((256, 66)),
            Self::I2S => Some((128, 32)),
            Self::Q1_0 => Some((128, 18)),
            Self::F32 | Self::F16 | Self::I8 | Self::Bf16 | Self::InferentBit1_58 => None,
        }
    }

    /// Computes `(storage_dtype, storage_shape, row_stride_bytes, total_byte_len)` for a
    /// row-major logical shape.
    pub fn compute_storage_layout(
        self,
        logical_shape: TensorShape,
    ) -> Result<(DType, TensorShape, usize, usize)> {
        match self {
            Self::I2S => {
                let dims = logical_shape.dims();
                let ne0 = dims[dims.len() - 1];
                if ne0 % 128 != 0 {
                    return Err(InferentError::DimensionMismatch(format!(
                        "GGML type {self:?} requires innermost dimension ({ne0}) to be divisible by block size 128"
                    )));
                }
                let num_elems = logical_shape.num_elements()?;
                let packed_bytes = num_elems / 4;
                let total_bytes = packed_bytes.checked_add(32).ok_or_else(|| {
                    InferentError::DimensionMismatch("GGML I2_S tensor byte length overflow".into())
                })?;
                let storage_shape = TensorShape::vector(total_bytes)?;
                Ok((DType::U8, storage_shape, total_bytes, total_bytes))
            }
            Self::Bf16 => {
                let dims = logical_shape.dims();
                let rank = dims.len();
                let ne0 = dims[rank - 1];
                let inner_bytes = ne0.checked_mul(2).ok_or_else(|| {
                    InferentError::DimensionMismatch("GGML BF16 row byte length overflow".into())
                })?;
                let mut storage_dims = [0usize; 4];
                storage_dims[..rank].copy_from_slice(dims);
                storage_dims[rank - 1] = inner_bytes;
                let storage_shape = TensorShape::from_slice(&storage_dims[..rank])?;
                let row_stride_bytes = tensor_unpadded_row_bytes(DType::U8, storage_shape)?;
                let total_bytes = storage_shape
                    .rows()
                    .checked_mul(row_stride_bytes)
                    .ok_or_else(|| {
                        InferentError::DimensionMismatch("GGML tensor byte length overflow".into())
                    })?;
                Ok((DType::U8, storage_shape, row_stride_bytes, total_bytes))
            }
            _ => {
                let dtype = self.to_dtype();
                if let Some((block_elems, block_bytes)) = self.block_geometry() {
                    let dims = logical_shape.dims();
                    let ne0 = dims[dims.len() - 1];
                    if ne0 % block_elems != 0 {
                        return Err(InferentError::DimensionMismatch(format!(
                            "GGML type {self:?} requires innermost dimension ({ne0}) to be divisible by block size {block_elems}"
                        )));
                    }
                    let blocks_per_inner = ne0 / block_elems;
                    let inner_bytes = blocks_per_inner.checked_mul(block_bytes).ok_or_else(|| {
                        InferentError::DimensionMismatch(
                            "GGML block row byte length overflow".into(),
                        )
                    })?;

                    let mut storage_dims = [0usize; 4];
                    let rank = dims.len();
                    storage_dims[..rank].copy_from_slice(dims);
                    storage_dims[rank - 1] = inner_bytes;
                    let storage_shape = TensorShape::from_slice(&storage_dims[..rank])?;
                    let row_stride_bytes = tensor_unpadded_row_bytes(DType::U8, storage_shape)?;
                    let total_bytes = storage_shape
                        .rows()
                        .checked_mul(row_stride_bytes)
                        .ok_or_else(|| {
                            InferentError::DimensionMismatch(
                                "GGML tensor byte length overflow".into(),
                            )
                        })?;
                    Ok((DType::U8, storage_shape, row_stride_bytes, total_bytes))
                } else {
                    let row_stride_bytes = tensor_unpadded_row_bytes(dtype, logical_shape)?;
                    let total_bytes = logical_shape
                        .rows()
                        .checked_mul(row_stride_bytes)
                        .ok_or_else(|| {
                            InferentError::DimensionMismatch(
                                "GGML tensor byte length overflow".into(),
                            )
                        })?;
                    Ok((dtype, logical_shape, row_stride_bytes, total_bytes))
                }
            }
        }
    }

    /// Computes exact encoded payload byte length for a tensor with `logical_shape`.
    pub fn tensor_byte_len(self, logical_shape: TensorShape) -> Result<usize> {
        let (_, _, _, total_bytes) = self.compute_storage_layout(logical_shape)?;
        Ok(total_bytes)
    }
}

/// Detailed GGUF tensor entry preserving the original [`GgmlType`] and logical dimensions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    /// Unique tensor name.
    pub name: String,
    /// Original GGML element/quantization type.
    pub ggml_type: GgmlType,
    /// Logical tensor shape in row-major order (`[rows, cols]` for 2D).
    pub logical_shape: TensorShape,
    /// Byte offset relative to `tensor_data_offset`.
    pub relative_offset: usize,
    /// Absolute byte offset from start of mapped file.
    pub absolute_offset: usize,
    /// Exact payload byte length.
    pub byte_len: usize,
}

/// Zero-copy parsed GGUF v2/v3 header, metadata summary, and validated tensor descriptors.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedGguf {
    /// GGUF format version (`2` or `3`).
    pub version: u32,
    /// Effective tensor data alignment (`general.alignment`, defaulting to `32`).
    pub alignment: usize,
    /// Parsed `general.architecture` metadata string if present.
    pub architecture: Option<String>,
    /// Number of metadata key-value entries in the archive.
    pub metadata_kv_count: usize,
    /// Aligned absolute byte offset where the tensor data section starts.
    pub tensor_data_offset: usize,
    /// High-level model metadata for runtime initialization.
    pub metadata: ModelMetadata,
    /// Validated zero-copy [`TensorDescriptor`] table for [`crate::MappedWeights`].
    pub descriptors: Vec<TensorDescriptor>,
    /// Original GGUF tensor metadata preserving GGML block types and logical shapes.
    pub gguf_tensors: Vec<GgufTensorInfo>,
}

/// Full zero-copy GGUF v2/v3 parse result retaining all metadata key-value entries.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedGgufFull {
    /// Validated GGUF header, model summary, `TensorDescriptor`s, and `GgufTensorInfo`s.
    pub parsed: ParsedGguf,
    /// Complete metadata key-value map in deterministic sorted key order.
    pub kv: BTreeMap<String, GgufMetaValue>,
}

impl ParsedGgufFull {
    /// Looks up a raw metadata value by exact key.
    #[inline]
    pub fn get(&self, key: &str) -> Option<&GgufMetaValue> {
        self.kv.get(key)
    }

    /// Looks up a UTF-8 string metadata value by exact key.
    #[inline]
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.kv.get(key).and_then(GgufMetaValue::as_str)
    }

    /// Looks up a non-negative integer metadata value as `u64`.
    #[inline]
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.kv.get(key).and_then(GgufMetaValue::as_u64)
    }

    /// Looks up a non-negative integer metadata value as `usize`.
    #[inline]
    pub fn get_usize(&self, key: &str) -> Option<usize> {
        self.kv.get(key).and_then(GgufMetaValue::as_usize)
    }

    /// Looks up an integer metadata value as `i64`.
    #[inline]
    pub fn get_i64(&self, key: &str) -> Option<i64> {
        self.kv.get(key).and_then(GgufMetaValue::as_i64)
    }

    /// Looks up a float metadata value as `f32`.
    #[inline]
    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.kv.get(key).and_then(GgufMetaValue::as_f32)
    }

    /// Looks up a boolean metadata value.
    #[inline]
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.kv.get(key).and_then(GgufMetaValue::as_bool)
    }

    /// Looks up `<architecture>.<suffix>` as `u64`.
    pub fn get_arch_u64(&self, suffix: &str) -> Option<u64> {
        let arch = self.parsed.architecture.as_deref()?;
        self.get_u64(&format!("{arch}.{suffix}"))
    }

    /// Looks up `<architecture>.<suffix>` as `usize`.
    pub fn get_arch_usize(&self, suffix: &str) -> Option<usize> {
        let arch = self.parsed.architecture.as_deref()?;
        self.get_usize(&format!("{arch}.{suffix}"))
    }

    /// Looks up `<architecture>.<suffix>` as `f32`.
    pub fn get_arch_f32(&self, suffix: &str) -> Option<f32> {
        let arch = self.parsed.architecture.as_deref()?;
        self.get_f32(&format!("{arch}.{suffix}"))
    }

    /// Looks up `<architecture>.<suffix>` as `&str`.
    pub fn get_arch_str(&self, suffix: &str) -> Option<&str> {
        let arch = self.parsed.architecture.as_deref()?;
        self.get_str(&format!("{arch}.{suffix}"))
    }

    /// Finds a tensor's [`GgufTensorInfo`] by exact name.
    pub fn tensor_info(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.parsed.gguf_tensors.iter().find(|t| t.name == name)
    }

    /// Returns a bounds-checked zero-copy payload slice for the named tensor.
    pub fn tensor_bytes<'a>(
        &self,
        file_bytes: &'a [u8],
        name: &str,
    ) -> Result<(&GgufTensorInfo, &'a [u8])> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| InferentError::TensorNotFound(name.to_owned()))?;
        let slice = checked_slice(file_bytes, info.absolute_offset, info.byte_len)?;
        Ok((info, slice))
    }
}

/// Cursor over an immutable mapped byte slice with overflow-free bounds checking.
struct ByteCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    #[inline]
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline]
    const fn position(&self) -> usize {
        self.pos
    }

    #[inline]
    const fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    #[inline]
    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let slice = checked_slice(self.bytes, self.pos, len)?;
        self.pos += len;
        Ok(slice)
    }

    #[inline]
    fn skip(&mut self, len: usize) -> Result<()> {
        let span = checked_span(self.pos, len, self.bytes.len())?;
        self.pos = span.end;
        Ok(())
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    #[inline]
    fn read_u16_le(&mut self) -> Result<u16> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    #[inline]
    fn read_i16_le(&mut self) -> Result<i16> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    #[inline]
    fn read_u32_le(&mut self) -> Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_i32_le(&mut self) -> Result<i32> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_u64_le(&mut self) -> Result<u64> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn read_i64_le(&mut self) -> Result<i64> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn read_f32_le(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32_le()?))
    }

    #[inline]
    fn read_f64_le(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.read_u64_le()?))
    }

    fn read_gguf_raw_bytes(&mut self) -> Result<&'a [u8]> {
        let len_u64 = self.read_u64_le()?;
        let len = checked_u64_to_usize(len_u64, "GGUF string length")?;
        // OutOfBounds MUST precede MAX_GGUF_STRING_LEN InvalidFormat check.
        if len > self.remaining() {
            return Err(InferentError::OutOfBounds {
                offset: self.pos,
                end: self.pos.saturating_add(len),
                available: self.bytes.len(),
            });
        }
        if len > MAX_GGUF_STRING_LEN {
            return Err(InferentError::InvalidFormat(format!(
                "GGUF string length ({len}) exceeds maximum allowed ({MAX_GGUF_STRING_LEN})"
            )));
        }
        self.read_bytes(len)
    }

    fn read_gguf_str(&mut self) -> Result<&'a str> {
        let raw = self.read_gguf_raw_bytes()?;
        core::str::from_utf8(raw).map_err(|err| {
            InferentError::InvalidFormat(format!("invalid UTF-8 in GGUF string: {err}"))
        })
    }
}

/// Parses and validates a GGUF v2 or v3 binary archive with zero weight copies.
pub fn parse_gguf(bytes: &[u8]) -> Result<ParsedGguf> {
    parse_gguf_impl(bytes, false).map(|(parsed, _)| parsed)
}

/// Parses and validates a GGUF v2 or v3 binary archive while retaining ALL metadata
/// key-value entries in [`ParsedGgufFull::kv`] (tolerant of non-UTF-8 raw-byte string values).
pub fn parse_gguf_with_metadata(bytes: &[u8]) -> Result<ParsedGgufFull> {
    parse_gguf_impl(bytes, true).map(|(parsed, kv)| ParsedGgufFull { parsed, kv })
}

fn parse_gguf_impl(
    bytes: &[u8],
    retain_kv: bool,
) -> Result<(ParsedGguf, BTreeMap<String, GgufMetaValue>)> {
    if bytes.len() < 4 {
        return Err(InferentError::OutOfBounds {
            offset: 0,
            end: 4,
            available: bytes.len(),
        });
    }

    let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if magic != GGUF_MAGIC {
        return Err(InferentError::InvalidMagic {
            expected: "GGUF",
            found: magic,
        });
    }

    if bytes.len() < GGUF_HEADER_SIZE {
        return Err(InferentError::OutOfBounds {
            offset: 0,
            end: GGUF_HEADER_SIZE,
            available: bytes.len(),
        });
    }

    let mut cursor = ByteCursor::new(bytes);
    cursor.skip(4)?;
    let version = cursor.read_u32_le()?;
    if version != GGUF_VERSION_2 && version != GGUF_VERSION_3 {
        return Err(InferentError::UnsupportedVersion {
            format: "GGUF",
            version,
        });
    }

    let tensor_count = checked_u64_to_usize(cursor.read_u64_le()?, "GGUF tensor_count")?;
    let metadata_kv_count =
        checked_u64_to_usize(cursor.read_u64_le()?, "GGUF metadata_kv_count")?;

    // Guard against hostile headers claiming millions of KVs in tiny buffers.
    // Every KV entry occupies at least 8 (key len) + 4 (value type) = 12 bytes.
    // OutOfBounds MUST run before MAX_GGUF_KV_COUNT InvalidFormat.
    if metadata_kv_count > cursor.remaining() / 12 {
        return Err(InferentError::OutOfBounds {
            offset: cursor.position(),
            end: cursor
                .position()
                .saturating_add(metadata_kv_count.saturating_mul(12)),
            available: bytes.len(),
        });
    }
    if metadata_kv_count > MAX_GGUF_KV_COUNT {
        return Err(InferentError::InvalidFormat(format!(
            "GGUF metadata_kv_count ({metadata_kv_count}) exceeds limit ({MAX_GGUF_KV_COUNT})"
        )));
    }

    let lif_default = LifConfig::default();
    let mut alignment = GGUF_DEFAULT_ALIGNMENT;
    let mut architecture: Option<String> = None;
    let mut hidden_dim = 0usize;
    let mut layer_count = 0usize;
    let mut lif_beta = lif_default.beta;
    let mut lif_threshold = lif_default.base_threshold;
    let mut kv_map = BTreeMap::new();
    let mut total_array_elems = 0usize;

    for _ in 0..metadata_kv_count {
        let key = cursor.read_gguf_str()?;
        if key.is_empty() {
            return Err(InferentError::InvalidFormat(
                "GGUF metadata key must not be empty".into(),
            ));
        }
        let value_type = cursor.read_u32_le()?;

        if retain_kv {
            let value = read_gguf_value(&mut cursor, value_type, 0, &mut total_array_elems)?;
            if key == "general.alignment" {
                let parsed = meta_value_to_usize(&value, key)?;
                if parsed == 0 || !parsed.is_power_of_two() {
                    return Err(InferentError::InvalidFormat(format!(
                        "GGUF general.alignment ({parsed}) must be a non-zero power of two"
                    )));
                }
                alignment = parsed;
            } else if key == "general.architecture" && value_type == GGUF_TYPE_STRING {
                match &value {
                    GgufMetaValue::String(s) => architecture = Some(s.clone()),
                    GgufMetaValue::RawString(_) => {
                        return Err(InferentError::InvalidFormat(
                            "invalid UTF-8 in GGUF string for key 'general.architecture'".into(),
                        ));
                    }
                    _ => {}
                }
            } else if key == "inferent.hidden_dim" || key.ends_with(".embedding_length") {
                if is_integer_value_type(value_type) {
                    hidden_dim = meta_value_to_usize(&value, key)?;
                }
            } else if key == "inferent.layer_count" || key.ends_with(".block_count") {
                if is_integer_value_type(value_type) {
                    layer_count = meta_value_to_usize(&value, key)?;
                }
            } else if key == "inferent.lif_beta" && is_float_value_type(value_type) {
                let v = value.as_f32().ok_or_else(|| {
                    InferentError::InvalidFormat("GGUF inferent.lif_beta expected float".into())
                })?;
                if !v.is_finite() {
                    return Err(InferentError::InvalidFormat(
                        "GGUF inferent.lif_beta must be finite".into(),
                    ));
                }
                lif_beta = v;
            } else if key == "inferent.lif_threshold" && is_float_value_type(value_type) {
                let v = value.as_f32().ok_or_else(|| {
                    InferentError::InvalidFormat(
                        "GGUF inferent.lif_threshold expected float".into(),
                    )
                })?;
                if !v.is_finite() {
                    return Err(InferentError::InvalidFormat(
                        "GGUF inferent.lif_threshold must be finite".into(),
                    ));
                }
                lif_threshold = v;
            }
            kv_map.insert(key.to_owned(), value);
        } else if key == "general.alignment" {
            let parsed = read_gguf_usize_value(&mut cursor, value_type, key)?;
            if parsed == 0 || !parsed.is_power_of_two() {
                return Err(InferentError::InvalidFormat(format!(
                    "GGUF general.alignment ({parsed}) must be a non-zero power of two"
                )));
            }
            alignment = parsed;
        } else if key == "general.architecture" && value_type == GGUF_TYPE_STRING {
            architecture = Some(cursor.read_gguf_str()?.to_owned());
        } else if key == "inferent.hidden_dim" || key.ends_with(".embedding_length") {
            if is_integer_value_type(value_type) {
                hidden_dim = read_gguf_usize_value(&mut cursor, value_type, key)?;
            } else {
                skip_gguf_value(&mut cursor, value_type, 0)?;
            }
        } else if key == "inferent.layer_count" || key.ends_with(".block_count") {
            if is_integer_value_type(value_type) {
                layer_count = read_gguf_usize_value(&mut cursor, value_type, key)?;
            } else {
                skip_gguf_value(&mut cursor, value_type, 0)?;
            }
        } else if key == "inferent.lif_beta" && is_float_value_type(value_type) {
            let v = read_gguf_f32_value(&mut cursor, value_type, key)?;
            if !v.is_finite() {
                return Err(InferentError::InvalidFormat(
                    "GGUF inferent.lif_beta must be finite".into(),
                ));
            }
            lif_beta = v;
        } else if key == "inferent.lif_threshold" && is_float_value_type(value_type) {
            let v = read_gguf_f32_value(&mut cursor, value_type, key)?;
            if !v.is_finite() {
                return Err(InferentError::InvalidFormat(
                    "GGUF inferent.lif_threshold must be finite".into(),
                ));
            }
            lif_threshold = v;
        } else {
            skip_gguf_value(&mut cursor, value_type, 0)?;
        }
    }

    // Each tensor info entry takes at least 8 (name len) + 4 (n_dims) + 4 (type) + 8 (offset) = 24 bytes.
    // OutOfBounds MUST run before MAX_GGUF_TENSOR_COUNT InvalidFormat.
    if tensor_count > cursor.remaining() / 24 {
        return Err(InferentError::OutOfBounds {
            offset: cursor.position(),
            end: cursor
                .position()
                .saturating_add(tensor_count.saturating_mul(24)),
            available: bytes.len(),
        });
    }
    if tensor_count > MAX_GGUF_TENSOR_COUNT {
        return Err(InferentError::InvalidFormat(format!(
            "GGUF tensor_count ({tensor_count}) exceeds limit ({MAX_GGUF_TENSOR_COUNT})"
        )));
    }

    struct RawTensorEntry {
        name: String,
        ggml_type: GgmlType,
        logical_shape: TensorShape,
        storage_dtype: DType,
        storage_shape: TensorShape,
        row_stride_bytes: usize,
        byte_len: usize,
        relative_offset: usize,
    }

    let mut raw_entries = Vec::with_capacity(tensor_count);
    let mut seen_names = HashSet::with_capacity(tensor_count);

    for _ in 0..tensor_count {
        let name = cursor.read_gguf_str()?;
        if name.is_empty() {
            return Err(InferentError::InvalidFormat(
                "GGUF tensor name must not be empty".into(),
            ));
        }
        let name_owned = name.to_owned();
        if !seen_names.insert(name_owned.clone()) {
            return Err(InferentError::InvalidFormat(format!(
                "duplicate GGUF tensor name '{name_owned}'"
            )));
        }

        let n_dims_u32 = cursor.read_u32_le()?;
        if !(1..=4).contains(&n_dims_u32) {
            return Err(InferentError::InvalidFormat(format!(
                "GGUF tensor '{name_owned}' has unsupported rank {n_dims_u32} (expected 1..=4)"
            )));
        }
        let n_dims = n_dims_u32 as usize;

        // GGUF stores dimensions innermost-first (`ne[0], ne[1], ...`).
        // Reverse into row-major order (`[outer, ..., inner]`) to match `TensorShape`.
        let mut ggml_dims = [0usize; 4];
        for slot in ggml_dims.iter_mut().take(n_dims) {
            *slot = checked_u64_to_usize(cursor.read_u64_le()?, "GGUF tensor dimension")?;
        }
        let mut row_major_dims = [0usize; 4];
        for i in 0..n_dims {
            row_major_dims[i] = ggml_dims[n_dims - 1 - i];
        }
        let logical_shape = TensorShape::from_slice(&row_major_dims[..n_dims])?;

        let raw_type = cursor.read_u32_le()?;
        let ggml_type = GgmlType::from_u32(raw_type).ok_or_else(|| {
            InferentError::InvalidFormat(format!(
                "unsupported GGML dtype id {raw_type} for tensor '{name_owned}'"
            ))
        })?;

        let relative_offset =
            checked_u64_to_usize(cursor.read_u64_le()?, "GGUF tensor relative offset")?;
        validate_offset_alignment(relative_offset, alignment)?;

        let (storage_dtype, storage_shape, row_stride_bytes, byte_len) =
            ggml_type.compute_storage_layout(logical_shape)?;

        raw_entries.push(RawTensorEntry {
            name: name_owned,
            ggml_type,
            logical_shape,
            storage_dtype,
            storage_shape,
            row_stride_bytes,
            byte_len,
            relative_offset,
        });
    }

    let tensor_data_offset = align_up(cursor.position(), alignment).ok_or_else(|| {
        InferentError::InvalidFormat("GGUF tensor_data_offset alignment overflow".into())
    })?;
    if tensor_data_offset > bytes.len() {
        return Err(InferentError::OutOfBounds {
            offset: cursor.position(),
            end: tensor_data_offset,
            available: bytes.len(),
        });
    }

    let mut descriptors = Vec::with_capacity(raw_entries.len());
    let mut gguf_tensors = Vec::with_capacity(raw_entries.len());

    for entry in raw_entries {
        let absolute_offset = tensor_data_offset
            .checked_add(entry.relative_offset)
            .ok_or_else(|| {
                InferentError::InvalidFormat(format!(
                    "GGUF tensor '{}' absolute offset overflow",
                    entry.name
                ))
            })?;
        checked_span(absolute_offset, entry.byte_len, bytes.len())?;

        descriptors.push(TensorDescriptor {
            name: entry.name.clone(),
            dtype: entry.storage_dtype,
            shape: entry.storage_shape,
            data_offset: absolute_offset,
            byte_len: entry.byte_len,
            row_stride_bytes: entry.row_stride_bytes,
            scale: 1.0,
        });

        gguf_tensors.push(GgufTensorInfo {
            name: entry.name,
            ggml_type: entry.ggml_type,
            logical_shape: entry.logical_shape,
            relative_offset: entry.relative_offset,
            absolute_offset,
            byte_len: entry.byte_len,
        });
    }

    validate_non_overlapping_spans(&descriptors)?;

    let metadata = ModelMetadata {
        format: "GGUF".to_owned(),
        version,
        hidden_dim,
        layer_count,
        lif_beta,
        lif_threshold,
        tensor_count,
        file_size_bytes: bytes.len(),
    };

    Ok((
        ParsedGguf {
            version,
            alignment,
            architecture,
            metadata_kv_count,
            tensor_data_offset,
            metadata,
            descriptors,
            gguf_tensors,
        },
        kv_map,
    ))
}

const fn is_integer_value_type(value_type: u32) -> bool {
    matches!(
        value_type,
        GGUF_TYPE_UINT8
            | GGUF_TYPE_INT8
            | GGUF_TYPE_UINT16
            | GGUF_TYPE_INT16
            | GGUF_TYPE_UINT32
            | GGUF_TYPE_INT32
            | GGUF_TYPE_UINT64
            | GGUF_TYPE_INT64
    )
}

const fn is_float_value_type(value_type: u32) -> bool {
    matches!(value_type, GGUF_TYPE_FLOAT32 | GGUF_TYPE_FLOAT64)
}

const fn fixed_gguf_value_size(value_type: u32) -> Option<usize> {
    match value_type {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => Some(1),
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => Some(2),
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => Some(4),
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => Some(8),
        _ => None,
    }
}

const fn min_gguf_array_elem_bytes(elem_type: u32) -> Option<usize> {
    match elem_type {
        GGUF_TYPE_STRING => Some(8),
        GGUF_TYPE_ARRAY => Some(12),
        other => fixed_gguf_value_size(other),
    }
}

fn meta_value_to_usize(value: &GgufMetaValue, key: &str) -> Result<usize> {
    match *value {
        GgufMetaValue::Uint8(v) => Ok(usize::from(v)),
        GgufMetaValue::Int8(v) => usize::try_from(v).map_err(|_| {
            InferentError::InvalidFormat(format!("GGUF key '{key}' has negative value {v}"))
        }),
        GgufMetaValue::Uint16(v) => Ok(usize::from(v)),
        GgufMetaValue::Int16(v) => usize::try_from(v).map_err(|_| {
            InferentError::InvalidFormat(format!("GGUF key '{key}' has negative value {v}"))
        }),
        GgufMetaValue::Uint32(v) => checked_u64_to_usize(u64::from(v), key),
        GgufMetaValue::Int32(v) => usize::try_from(v).map_err(|_| {
            InferentError::InvalidFormat(format!("GGUF key '{key}' has negative value {v}"))
        }),
        GgufMetaValue::Uint64(v) => checked_u64_to_usize(v, key),
        GgufMetaValue::Int64(v) => {
            let u = u64::try_from(v).map_err(|_| {
                InferentError::InvalidFormat(format!("GGUF key '{key}' has negative value {v}"))
            })?;
            checked_u64_to_usize(u, key)
        }
        _ => Err(InferentError::InvalidFormat(format!(
            "GGUF key '{key}' expected integer type, found type tag {}",
            value.type_tag()
        ))),
    }
}

fn read_gguf_usize_value(cursor: &mut ByteCursor<'_>, value_type: u32, key: &str) -> Result<usize> {
    match value_type {
        GGUF_TYPE_UINT8 => Ok(usize::from(cursor.read_u8()?)),
        GGUF_TYPE_INT8 => {
            let v = cursor.read_u8()? as i8;
            usize::try_from(v).map_err(|_| {
                InferentError::InvalidFormat(format!("GGUF key '{key}' has negative value {v}"))
            })
        }
        GGUF_TYPE_UINT16 => Ok(usize::from(cursor.read_u16_le()?)),
        GGUF_TYPE_INT16 => {
            let v = cursor.read_i16_le()?;
            usize::try_from(v).map_err(|_| {
                InferentError::InvalidFormat(format!("GGUF key '{key}' has negative value {v}"))
            })
        }
        GGUF_TYPE_UINT32 => checked_u64_to_usize(u64::from(cursor.read_u32_le()?), key),
        GGUF_TYPE_INT32 => {
            let v = cursor.read_i32_le()?;
            usize::try_from(v).map_err(|_| {
                InferentError::InvalidFormat(format!("GGUF key '{key}' has negative value {v}"))
            })
        }
        GGUF_TYPE_UINT64 => checked_u64_to_usize(cursor.read_u64_le()?, key),
        GGUF_TYPE_INT64 => {
            let v = cursor.read_i64_le()?;
            let u = u64::try_from(v).map_err(|_| {
                InferentError::InvalidFormat(format!("GGUF key '{key}' has negative value {v}"))
            })?;
            checked_u64_to_usize(u, key)
        }
        _ => Err(InferentError::InvalidFormat(format!(
            "GGUF key '{key}' expected integer type, found type tag {value_type}"
        ))),
    }
}

fn read_gguf_f32_value(cursor: &mut ByteCursor<'_>, value_type: u32, key: &str) -> Result<f32> {
    match value_type {
        GGUF_TYPE_FLOAT32 => cursor.read_f32_le(),
        GGUF_TYPE_FLOAT64 => Ok(cursor.read_f64_le()? as f32),
        _ => Err(InferentError::InvalidFormat(format!(
            "GGUF key '{key}' expected float type, found type tag {value_type}"
        ))),
    }
}

fn read_gguf_string_value(cursor: &mut ByteCursor<'_>) -> Result<GgufMetaValue> {
    let raw = cursor.read_gguf_raw_bytes()?;
    match core::str::from_utf8(raw) {
        Ok(s) => Ok(GgufMetaValue::String(s.to_owned())),
        Err(_) => Ok(GgufMetaValue::RawString(raw.to_vec())),
    }
}

fn read_gguf_value(
    cursor: &mut ByteCursor<'_>,
    value_type: u32,
    depth: usize,
    total_array_elems: &mut usize,
) -> Result<GgufMetaValue> {
    if depth > MAX_GGUF_ARRAY_DEPTH {
        return Err(InferentError::InvalidFormat(format!(
            "GGUF metadata array nesting depth exceeded limit ({MAX_GGUF_ARRAY_DEPTH})"
        )));
    }
    match value_type {
        GGUF_TYPE_UINT8 => Ok(GgufMetaValue::Uint8(cursor.read_u8()?)),
        GGUF_TYPE_INT8 => Ok(GgufMetaValue::Int8(cursor.read_u8()? as i8)),
        GGUF_TYPE_UINT16 => Ok(GgufMetaValue::Uint16(cursor.read_u16_le()?)),
        GGUF_TYPE_INT16 => Ok(GgufMetaValue::Int16(cursor.read_i16_le()?)),
        GGUF_TYPE_UINT32 => Ok(GgufMetaValue::Uint32(cursor.read_u32_le()?)),
        GGUF_TYPE_INT32 => Ok(GgufMetaValue::Int32(cursor.read_i32_le()?)),
        GGUF_TYPE_FLOAT32 => Ok(GgufMetaValue::Float32(cursor.read_f32_le()?)),
        GGUF_TYPE_BOOL => {
            let raw = cursor.read_u8()?;
            if raw > 1 {
                return Err(InferentError::InvalidFormat(format!(
                    "invalid GGUF bool byte {raw:#x} (expected 0 or 1)"
                )));
            }
            Ok(GgufMetaValue::Bool(raw == 1))
        }
        GGUF_TYPE_STRING => read_gguf_string_value(cursor),
        GGUF_TYPE_UINT64 => Ok(GgufMetaValue::Uint64(cursor.read_u64_le()?)),
        GGUF_TYPE_INT64 => Ok(GgufMetaValue::Int64(cursor.read_i64_le()?)),
        GGUF_TYPE_FLOAT64 => Ok(GgufMetaValue::Float64(cursor.read_f64_le()?)),
        GGUF_TYPE_ARRAY => {
            let elem_type = cursor.read_u32_le()?;
            let min_elem = min_gguf_array_elem_bytes(elem_type).ok_or_else(|| {
                InferentError::InvalidFormat(format!("unknown GGUF array element type {elem_type}"))
            })?;
            let count = checked_u64_to_usize(cursor.read_u64_le()?, "GGUF array length")?;

            // 1. OutOfBounds check against remaining buffer MUST run first.
            if count > cursor.remaining() / min_elem {
                return Err(InferentError::OutOfBounds {
                    offset: cursor.position(),
                    end: cursor
                        .position()
                        .saturating_add(count.saturating_mul(min_elem)),
                    available: cursor.bytes.len(),
                });
            }
            // 2. Hard per-array DoS cap.
            if count > MAX_GGUF_ARRAY_LEN {
                return Err(InferentError::InvalidFormat(format!(
                    "GGUF array length ({count}) exceeds limit ({MAX_GGUF_ARRAY_LEN})"
                )));
            }
            // 3. Cumulative retained array element budget before Vec::with_capacity.
            let next_total = total_array_elems.checked_add(count).ok_or_else(|| {
                InferentError::InvalidFormat("GGUF cumulative array elements overflow".into())
            })?;
            if next_total > MAX_GGUF_TOTAL_ARRAY_ELEMENTS {
                return Err(InferentError::InvalidFormat(format!(
                    "GGUF cumulative array elements ({next_total}) exceeds limit ({MAX_GGUF_TOTAL_ARRAY_ELEMENTS})"
                )));
            }
            *total_array_elems = next_total;

            let next_depth = if elem_type == GGUF_TYPE_ARRAY {
                depth + 1
            } else {
                depth
            };
            let mut elements = Vec::with_capacity(count);
            for _ in 0..count {
                elements.push(read_gguf_value(
                    cursor,
                    elem_type,
                    next_depth,
                    total_array_elems,
                )?);
            }
            Ok(GgufMetaValue::Array {
                elem_type,
                elements,
            })
        }
        other => Err(InferentError::InvalidFormat(format!(
            "unknown GGUF metadata value type {other}"
        ))),
    }
}

fn skip_gguf_value(cursor: &mut ByteCursor<'_>, value_type: u32, depth: usize) -> Result<()> {
    if depth > MAX_GGUF_ARRAY_DEPTH {
        return Err(InferentError::InvalidFormat(format!(
            "GGUF metadata array nesting depth exceeded limit ({MAX_GGUF_ARRAY_DEPTH})"
        )));
    }
    match value_type {
        GGUF_TYPE_BOOL => {
            let raw = cursor.read_u8()?;
            if raw > 1 {
                return Err(InferentError::InvalidFormat(format!(
                    "invalid GGUF bool byte {raw:#x} (expected 0 or 1)"
                )));
            }
            Ok(())
        }
        GGUF_TYPE_STRING => {
            let _ = cursor.read_gguf_raw_bytes()?;
            Ok(())
        }
        GGUF_TYPE_ARRAY => {
            let elem_type = cursor.read_u32_le()?;
            let min_elem = min_gguf_array_elem_bytes(elem_type).ok_or_else(|| {
                InferentError::InvalidFormat(format!("unknown GGUF array element type {elem_type}"))
            })?;
            let count = checked_u64_to_usize(cursor.read_u64_le()?, "GGUF array length")?;

            // OutOfBounds check MUST precede MAX_GGUF_ARRAY_LEN InvalidFormat check.
            if count > cursor.remaining() / min_elem {
                return Err(InferentError::OutOfBounds {
                    offset: cursor.position(),
                    end: cursor
                        .position()
                        .saturating_add(count.saturating_mul(min_elem)),
                    available: cursor.bytes.len(),
                });
            }
            if count > MAX_GGUF_ARRAY_LEN {
                return Err(InferentError::InvalidFormat(format!(
                    "GGUF array length ({count}) exceeds limit ({MAX_GGUF_ARRAY_LEN})"
                )));
            }

            if let Some(elem_size) = fixed_gguf_value_size(elem_type) {
                let total_bytes = count.checked_mul(elem_size).ok_or_else(|| {
                    InferentError::InvalidFormat("GGUF fixed array byte length overflow".into())
                })?;
                if elem_type == GGUF_TYPE_BOOL {
                    let slice = cursor.read_bytes(total_bytes)?;
                    if let Some(&bad) = slice.iter().find(|&&b| b > 1) {
                        return Err(InferentError::InvalidFormat(format!(
                            "invalid GGUF bool array element {bad:#x}"
                        )));
                    }
                } else {
                    cursor.skip(total_bytes)?;
                }
                Ok(())
            } else if elem_type == GGUF_TYPE_STRING {
                for _ in 0..count {
                    let _ = cursor.read_gguf_raw_bytes()?;
                }
                Ok(())
            } else if elem_type == GGUF_TYPE_ARRAY {
                for _ in 0..count {
                    skip_gguf_value(cursor, GGUF_TYPE_ARRAY, depth + 1)?;
                }
                Ok(())
            } else {
                Err(InferentError::InvalidFormat(format!(
                    "unknown GGUF array element type {elem_type}"
                )))
            }
        }
        other => {
            let size = fixed_gguf_value_size(other).ok_or_else(|| {
                InferentError::InvalidFormat(format!(
                    "unknown GGUF metadata value type {other}"
                ))
            })?;
            cursor.skip(size)
        }
    }
}

/// Typed GGUF metadata value for parsing full metadata and constructing synthetic GGUF archives.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufMetaValue {
    /// Unsigned 8-bit integer.
    Uint8(u8),
    /// Signed 8-bit integer.
    Int8(i8),
    /// Unsigned 16-bit integer.
    Uint16(u16),
    /// Signed 16-bit integer.
    Int16(i16),
    /// Unsigned 32-bit integer.
    Uint32(u32),
    /// Signed 32-bit integer.
    Int32(i32),
    /// 32-bit IEEE-754 float.
    Float32(f32),
    /// Boolean flag.
    Bool(bool),
    /// Valid UTF-8 string.
    String(String),
    /// Non-UTF-8 raw byte string (wire tag `GGUF_TYPE_STRING = 8`), preserving rare raw-byte
    /// vocabulary tokens inside `tokenizer.ggml.tokens` without failing GGUF parsing.
    RawString(Vec<u8>),
    /// Typed homogeneous array (`elem_type` is one of `GGUF_TYPE_*`).
    Array {
        /// GGUF element type tag.
        elem_type: u32,
        /// Array elements matching `elem_type`.
        elements: Vec<GgufMetaValue>,
    },
    /// Unsigned 64-bit integer.
    Uint64(u64),
    /// Signed 64-bit integer.
    Int64(i64),
    /// 64-bit IEEE-754 float.
    Float64(f64),
}

impl GgufMetaValue {
    /// Returns the GGUF type tag discriminant for this value.
    pub const fn type_tag(&self) -> u32 {
        match self {
            Self::Uint8(_) => GGUF_TYPE_UINT8,
            Self::Int8(_) => GGUF_TYPE_INT8,
            Self::Uint16(_) => GGUF_TYPE_UINT16,
            Self::Int16(_) => GGUF_TYPE_INT16,
            Self::Uint32(_) => GGUF_TYPE_UINT32,
            Self::Int32(_) => GGUF_TYPE_INT32,
            Self::Float32(_) => GGUF_TYPE_FLOAT32,
            Self::Bool(_) => GGUF_TYPE_BOOL,
            Self::String(_) | Self::RawString(_) => GGUF_TYPE_STRING,
            Self::Array { .. } => GGUF_TYPE_ARRAY,
            Self::Uint64(_) => GGUF_TYPE_UINT64,
            Self::Int64(_) => GGUF_TYPE_INT64,
            Self::Float64(_) => GGUF_TYPE_FLOAT64,
        }
    }

    /// Interprets any non-negative integer metadata variant as `u64`.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::Uint8(v) => Some(u64::from(v)),
            Self::Int8(v) => u64::try_from(v).ok(),
            Self::Uint16(v) => Some(u64::from(v)),
            Self::Int16(v) => u64::try_from(v).ok(),
            Self::Uint32(v) => Some(u64::from(v)),
            Self::Int32(v) => u64::try_from(v).ok(),
            Self::Uint64(v) => Some(v),
            Self::Int64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// Interprets any non-negative integer metadata variant as `usize`.
    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    /// Interprets any integer metadata variant fitting in `i64`.
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::Uint8(v) => Some(i64::from(v)),
            Self::Int8(v) => Some(i64::from(v)),
            Self::Uint16(v) => Some(i64::from(v)),
            Self::Int16(v) => Some(i64::from(v)),
            Self::Uint32(v) => Some(i64::from(v)),
            Self::Int32(v) => Some(i64::from(v)),
            Self::Uint64(v) => i64::try_from(v).ok(),
            Self::Int64(v) => Some(v),
            _ => None,
        }
    }

    /// Interprets a numeric metadata variant (float or integer) as `f32`.
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::Float32(v) => Some(v),
            Self::Float64(v) => Some(v as f32),
            Self::Uint8(v) => Some(f32::from(v)),
            Self::Int8(v) => Some(f32::from(v)),
            Self::Uint16(v) => Some(f32::from(v)),
            Self::Int16(v) => Some(f32::from(v)),
            Self::Uint32(v) => Some(v as f32),
            Self::Int32(v) => Some(v as f32),
            Self::Uint64(v) => Some(v as f32),
            Self::Int64(v) => Some(v as f32),
            _ => None,
        }
    }

    /// Interprets a numeric metadata variant (float or integer) as `f64`.
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Float32(v) => Some(f64::from(v)),
            Self::Float64(v) => Some(v),
            Self::Uint8(v) => Some(f64::from(v)),
            Self::Int8(v) => Some(f64::from(v)),
            Self::Uint16(v) => Some(f64::from(v)),
            Self::Int16(v) => Some(f64::from(v)),
            Self::Uint32(v) => Some(f64::from(v)),
            Self::Int32(v) => Some(f64::from(v)),
            Self::Uint64(v) => Some(v as f64),
            Self::Int64(v) => Some(v as f64),
            _ => None,
        }
    }

    /// Returns the boolean value if this variant is [`Self::Bool`].
    pub const fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    /// Returns the UTF-8 string slice if this variant is [`Self::String`].
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns the raw byte slice if this variant is [`Self::String`] or [`Self::RawString`].
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::String(s) => Some(s.as_bytes()),
            Self::RawString(b) => Some(b.as_slice()),
            _ => None,
        }
    }

    /// Converts [`Self::String`] or [`Self::RawString`] into a UTF-8 string (lossily replacing
    /// invalid sequences in `RawString`).
    pub fn to_string_lossy(&self) -> Option<Cow<'_, str>> {
        match self {
            Self::String(s) => Some(Cow::Borrowed(s.as_str())),
            Self::RawString(b) => Some(String::from_utf8_lossy(b)),
            _ => None,
        }
    }

    /// Returns `(elem_type, elements)` if this variant is [`Self::Array`].
    pub fn as_array(&self) -> Option<(u32, &[GgufMetaValue])> {
        match self {
            Self::Array {
                elem_type,
                elements,
            } => Some((*elem_type, elements.as_slice())),
            _ => None,
        }
    }

    /// Extracts a `GGUF_TYPE_STRING` array into `Vec<String>` using lossy UTF-8 decoding
    /// for any [`Self::RawString`] elements.
    pub fn as_string_array_lossy(&self) -> Option<Vec<String>> {
        let (elem_type, elements) = self.as_array()?;
        if elem_type != GGUF_TYPE_STRING {
            return None;
        }
        let mut out = Vec::with_capacity(elements.len());
        for elem in elements {
            out.push(elem.to_string_lossy()?.into_owned());
        }
        Some(out)
    }

    /// Extracts a `GGUF_TYPE_STRING` array into raw byte vectors without lossy conversion.
    pub fn as_raw_string_array(&self) -> Option<Vec<Vec<u8>>> {
        let (elem_type, elements) = self.as_array()?;
        if elem_type != GGUF_TYPE_STRING {
            return None;
        }
        let mut out = Vec::with_capacity(elements.len());
        for elem in elements {
            out.push(elem.as_bytes()?.to_vec());
        }
        Some(out)
    }

    /// Extracts a float array (`FLOAT32` or `FLOAT64`) into `Vec<f32>`.
    pub fn as_f32_array(&self) -> Option<Vec<f32>> {
        let (elem_type, elements) = self.as_array()?;
        if !is_float_value_type(elem_type) {
            return None;
        }
        let mut out = Vec::with_capacity(elements.len());
        for elem in elements {
            out.push(elem.as_f32()?);
        }
        Some(out)
    }

    /// Extracts an integer array whose elements fit in `i32`.
    pub fn as_i32_array(&self) -> Option<Vec<i32>> {
        let (elem_type, elements) = self.as_array()?;
        if !is_integer_value_type(elem_type) {
            return None;
        }
        let mut out = Vec::with_capacity(elements.len());
        for elem in elements {
            out.push(i32::try_from(elem.as_i64()?).ok()?);
        }
        Some(out)
    }

    /// Extracts a non-negative integer array whose elements fit in `u32`.
    pub fn as_u32_array(&self) -> Option<Vec<u32>> {
        let (elem_type, elements) = self.as_array()?;
        if !is_integer_value_type(elem_type) {
            return None;
        }
        let mut out = Vec::with_capacity(elements.len());
        for elem in elements {
            out.push(u32::try_from(elem.as_u64()?).ok()?);
        }
        Some(out)
    }

    fn write_payload(&self, out: &mut Vec<u8>) -> Result<()> {
        match self {
            Self::Uint8(v) => out.push(*v),
            Self::Int8(v) => out.push(*v as u8),
            Self::Uint16(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::Int16(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::Uint32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::Int32(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::Float32(v) => out.extend_from_slice(&v.to_bits().to_le_bytes()),
            Self::Bool(v) => out.push(u8::from(*v)),
            Self::String(s) => write_gguf_str(out, s),
            Self::RawString(b) => {
                out.extend_from_slice(&(b.len() as u64).to_le_bytes());
                out.extend_from_slice(b);
            }
            Self::Array {
                elem_type,
                elements,
            } => {
                out.extend_from_slice(&elem_type.to_le_bytes());
                out.extend_from_slice(&(elements.len() as u64).to_le_bytes());
                for elem in elements {
                    if elem.type_tag() != *elem_type {
                        return Err(InferentError::InvalidConfig(format!(
                            "GGUF array element type mismatch: expected tag {elem_type}, got {}",
                            elem.type_tag()
                        )));
                    }
                    elem.write_payload(out)?;
                }
            }
            Self::Uint64(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::Int64(v) => out.extend_from_slice(&v.to_le_bytes()),
            Self::Float64(v) => out.extend_from_slice(&v.to_bits().to_le_bytes()),
        }
        Ok(())
    }
}

/// Configuration for generating a synthetic GGUF v2/v3 archive via [`write_synthetic_gguf`].
#[derive(Debug, Clone)]
pub struct SyntheticGgufConfig<'a> {
    /// GGUF format version (`2` or `3`).
    pub version: u32,
    /// Value written to `general.alignment` (must be a power of two; e.g., `32` or `64`).
    /// When `None`, omits `general.alignment` so parsers fall back to `GGUF_DEFAULT_ALIGNMENT` (32).
    pub alignment: Option<u32>,
    /// Model architecture written to `general.architecture`.
    pub architecture: &'a str,
    /// Optional hidden dimension written to `<architecture>.embedding_length`.
    pub hidden_dim: Option<u32>,
    /// Optional layer count written to `<architecture>.block_count`.
    pub layer_count: Option<u32>,
    /// Additional metadata key-value entries appended to the header.
    pub extra_metadata: Vec<(String, GgufMetaValue)>,
}

impl Default for SyntheticGgufConfig<'static> {
    fn default() -> Self {
        Self {
            version: GGUF_VERSION_3,
            alignment: Some(GGUF_DEFAULT_ALIGNMENT as u32),
            architecture: "bitnet",
            hidden_dim: None,
            layer_count: None,
            extra_metadata: Vec::new(),
        }
    }
}

/// Tensor specification for [`write_synthetic_gguf`].
#[derive(Debug, Clone)]
pub struct GgufTensorSpec<'a> {
    /// Unique tensor name.
    pub name: &'a str,
    /// GGML storage/quantization type.
    pub ggml_type: GgmlType,
    /// Row-major logical dimensions (matching [`TensorShape`], reversed into GGML order on write).
    pub shape: TensorShape,
    /// Exact raw payload bytes matching `ggml_type` and `shape`.
    pub data: &'a [u8],
}

/// Deterministically builds a valid GGUF v2/v3 binary archive in memory.
///
/// Designed for unit tests, offline micro-LLM generation, and CLI smoke verification.
pub fn write_synthetic_gguf(
    config: &SyntheticGgufConfig<'_>,
    tensors: &[GgufTensorSpec<'_>],
) -> Result<Vec<u8>> {
    if config.version != GGUF_VERSION_2 && config.version != GGUF_VERSION_3 {
        return Err(InferentError::UnsupportedVersion {
            format: "GGUF",
            version: config.version,
        });
    }

    let effective_alignment = match config.alignment {
        Some(a) => {
            let align = a as usize;
            if align == 0 || !align.is_power_of_two() {
                return Err(InferentError::InvalidConfig(format!(
                    "GGUF alignment ({align}) must be a non-zero power of two"
                )));
            }
            align
        }
        None => GGUF_DEFAULT_ALIGNMENT,
    };

    let mut kvs: Vec<(String, GgufMetaValue)> = Vec::new();
    kvs.push((
        "general.architecture".to_owned(),
        GgufMetaValue::String(config.architecture.to_owned()),
    ));
    if let Some(a) = config.alignment {
        kvs.push(("general.alignment".to_owned(), GgufMetaValue::Uint32(a)));
    }
    if let Some(dim) = config.hidden_dim {
        kvs.push((
            format!("{}.embedding_length", config.architecture),
            GgufMetaValue::Uint32(dim),
        ));
    }
    if let Some(layers) = config.layer_count {
        kvs.push((
            format!("{}.block_count", config.architecture),
            GgufMetaValue::Uint32(layers),
        ));
    }
    kvs.extend(config.extra_metadata.iter().cloned());

    let mut seen_names = HashSet::with_capacity(tensors.len());
    let mut rel_offsets = Vec::with_capacity(tensors.len());
    let mut data_cursor = 0usize;

    for spec in tensors {
        if spec.name.is_empty() {
            return Err(InferentError::InvalidConfig(
                "GGUF tensor name must not be empty".into(),
            ));
        }
        if !seen_names.insert(spec.name) {
            return Err(InferentError::InvalidConfig(format!(
                "duplicate GGUF tensor name '{}'",
                spec.name
            )));
        }
        let (_, _, _, expected_len) = spec.ggml_type.compute_storage_layout(spec.shape)?;
        if spec.data.len() != expected_len {
            return Err(InferentError::DimensionMismatch(format!(
                "GGUF tensor '{}' data length ({}) does not match expected {expected_len} bytes for {:?} {:?}",
                spec.name,
                spec.data.len(),
                spec.ggml_type,
                spec.shape.dims()
            )));
        }
        let aligned_rel = align_up(data_cursor, effective_alignment).ok_or_else(|| {
            InferentError::InvalidConfig("GGUF tensor relative offset overflow".into())
        })?;
        rel_offsets.push(aligned_rel);
        data_cursor = aligned_rel.checked_add(spec.data.len()).ok_or_else(|| {
            InferentError::InvalidConfig("GGUF tensor data section overflow".into())
        })?;
    }

    let mut out = Vec::new();
    // Header
    out.extend_from_slice(&GGUF_MAGIC);
    out.extend_from_slice(&config.version.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

    // Metadata KVs
    for (key, value) in &kvs {
        if key.is_empty() {
            return Err(InferentError::InvalidConfig(
                "GGUF metadata key must not be empty".into(),
            ));
        }
        write_gguf_str(&mut out, key);
        out.extend_from_slice(&value.type_tag().to_le_bytes());
        value.write_payload(&mut out)?;
    }

    // Tensor info table
    for (spec, &rel_offset) in tensors.iter().zip(rel_offsets.iter()) {
        write_gguf_str(&mut out, spec.name);
        out.extend_from_slice(&(spec.shape.rank() as u32).to_le_bytes());
        // Write dimensions innermost-first per GGUF specification.
        for &dim in spec.shape.dims().iter().rev() {
            out.extend_from_slice(&(dim as u64).to_le_bytes());
        }
        out.extend_from_slice(&(spec.ggml_type as u32).to_le_bytes());
        out.extend_from_slice(&(rel_offset as u64).to_le_bytes());
    }

    // Align tensor data section start.
    let tensor_data_offset = align_up(out.len(), effective_alignment).ok_or_else(|| {
        InferentError::InvalidConfig("GGUF tensor_data_offset overflow".into())
    })?;
    out.resize(tensor_data_offset, 0u8);

    // Write tensor payloads with deterministic zero padding between tensors.
    for (spec, &rel_offset) in tensors.iter().zip(rel_offsets.iter()) {
        let target = tensor_data_offset + rel_offset;
        if out.len() < target {
            out.resize(target, 0u8);
        }
        out.extend_from_slice(spec.data);
    }

    Ok(out)
}

#[inline]
fn write_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}
