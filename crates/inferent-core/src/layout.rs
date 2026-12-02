//! Alignment primitives, 1.58-bit ternary encoding, tensor shapes, and binary format constants.

use core::fmt;
use core::ops::{Deref, DerefMut};

use serde::{Deserialize, Serialize};

use crate::error::{InferentError, Result};

/// Standard CPU cache-line alignment in bytes (64 bytes on modern x86_64 and AArch64).
pub const CACHE_LINE_SIZE: usize = 64;

/// Minimum virtual memory page alignment in bytes (4 KiB).
pub const MIN_PAGE_SIZE: usize = 4096;

/// Number of 1.58-bit (2-bit encoded) ternary weights packed per byte.
pub const WEIGHTS_PER_BYTE: usize = 4;

/// Magic header for the Inferent custom aligned binary weight format (`.infb`).
pub const INFB_MAGIC: [u8; 4] = *b"INF1";

/// Current version of the `.infb` binary weight format.
pub const INFB_VERSION: u32 = 1;

/// Fixed size of the `.infb` file header (64 bytes = 1 cache line).
pub const INFB_HEADER_SIZE: usize = 64;

/// Fixed size of each tensor directory entry in `.infb` (128 bytes = 2 cache lines).
pub const INFB_TENSOR_ENTRY_SIZE: usize = 128;

/// Wrapper enforcing 64-byte CPU cache-line alignment to prevent false sharing
/// and ensure aligned SIMD memory access.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheAligned<T>(pub T);

impl<T> CacheAligned<T> {
    /// Wraps `value` in a 64-byte cache-line-aligned container.
    #[inline]
    pub const fn new(value: T) -> Self {
        Self(value)
    }

    /// Consumes the wrapper and returns the inner value.
    #[inline]
    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<T> Deref for CacheAligned<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for CacheAligned<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Checks whether `value` is aligned to `align` (which must be a power of two).
#[inline]
pub const fn is_aligned(value: usize, align: usize) -> bool {
    align.is_power_of_two() && (value & (align - 1)) == 0
}

/// Rounds `value` up to the next multiple of `align` (which must be a power of two).
///
/// Returns `None` on integer overflow or if `align` is not a power of two.
#[inline]
pub const fn align_up(value: usize, align: usize) -> Option<usize> {
    if !align.is_power_of_two() {
        return None;
    }
    let mask = align - 1;
    match value.checked_add(mask) {
        Some(sum) => Some(sum & !mask),
        None => None,
    }
}

/// Returns the unpadded number of bytes needed to store `cols` 2-bit ternary weights.
#[inline]
pub const fn packed_row_bytes(cols: usize) -> usize {
    cols.div_ceil(WEIGHTS_PER_BYTE)
}

/// BitNet b1.58 ternary weight value in `{-1, 0, +1}`.
///
/// Encoded at 2 bits per weight (4 weights/byte, LSB-first):
/// - `0b00` => `0`
/// - `0b01` => `+1`
/// - `0b10` => `-1`
/// - `0b11` => reserved / padding
#[repr(i8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TernaryWeight {
    /// Zero weight (`0b00`).
    #[default]
    Zero = 0,
    /// Positive unit weight (`0b01`).
    PosOne = 1,
    /// Negative unit weight (`0b10`).
    NegOne = -1,
}

impl TernaryWeight {
    /// 2-bit representation of `0`.
    pub const BITS_ZERO: u8 = 0b00;
    /// 2-bit representation of `+1`.
    pub const BITS_POS_ONE: u8 = 0b01;
    /// 2-bit representation of `-1`.
    pub const BITS_NEG_ONE: u8 = 0b10;
    /// Reserved / padding 2-bit code.
    pub const BITS_RESERVED: u8 = 0b11;

    /// Converts a ternary weight into its canonical 2-bit code.
    #[inline]
    pub const fn to_bits(self) -> u8 {
        match self {
            Self::Zero => Self::BITS_ZERO,
            Self::PosOne => Self::BITS_POS_ONE,
            Self::NegOne => Self::BITS_NEG_ONE,
        }
    }

    /// Decodes a 2-bit code (`0..=3`). Returns `None` for the reserved `0b11` padding code.
    #[inline]
    pub const fn from_bits(code: u8) -> Option<Self> {
        match code & 0b11 {
            Self::BITS_ZERO => Some(Self::Zero),
            Self::BITS_POS_ONE => Some(Self::PosOne),
            Self::BITS_NEG_ONE => Some(Self::NegOne),
            _ => None,
        }
    }

    /// Converts an `i8` in `{-1, 0, 1}` into a [`TernaryWeight`].
    #[inline]
    pub const fn from_i8(v: i8) -> Option<Self> {
        match v {
            0 => Some(Self::Zero),
            1 => Some(Self::PosOne),
            -1 => Some(Self::NegOne),
            _ => None,
        }
    }

    /// Returns the numeric value as `i8` (`-1`, `0`, or `1`).
    #[inline]
    pub const fn as_i8(self) -> i8 {
        self as i8
    }

    /// Packs four ternary weights into a single byte (LSB-first).
    #[inline]
    pub const fn pack4(weights: [TernaryWeight; 4]) -> u8 {
        weights[0].to_bits()
            | (weights[1].to_bits() << 2)
            | (weights[2].to_bits() << 4)
            | (weights[3].to_bits() << 6)
    }

    /// Unpacks a single byte into four signed values (`-1`, `0`, `+1`), treating
    /// reserved `0b11` padding bits as `0`.
    #[inline]
    pub const fn unpack4_lossy(byte: u8) -> [i8; 4] {
        [
            Self::decode_2bit_i8(byte & 0b11),
            Self::decode_2bit_i8((byte >> 2) & 0b11),
            Self::decode_2bit_i8((byte >> 4) & 0b11),
            Self::decode_2bit_i8((byte >> 6) & 0b11),
        ]
    }

    #[inline]
    const fn decode_2bit_i8(code: u8) -> i8 {
        match code {
            Self::BITS_POS_ONE => 1,
            Self::BITS_NEG_ONE => -1,
            _ => 0,
        }
    }
}

/// Supported tensor element storage data types.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    /// 1.58-bit ternary weights packed 4 per byte (2 bits/weight).
    Bit1_58 = 0,
    /// IEEE-754 32-bit little-endian floating point.
    F32 = 1,
    /// IEEE-754 16-bit little-endian floating point.
    F16 = 2,
    /// Signed 8-bit integer.
    I8 = 3,
    /// Unsigned 8-bit integer / raw packed bytes.
    U8 = 4,
}

impl DType {
    /// Decodes a binary format `u32` tag into a [`DType`].
    pub const fn from_tag(tag: u32) -> Option<Self> {
        match tag {
            0 => Some(Self::Bit1_58),
            1 => Some(Self::F32),
            2 => Some(Self::F16),
            3 => Some(Self::I8),
            4 => Some(Self::U8),
            _ => None,
        }
    }

    /// Human-readable canonical name for diagnostics.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bit1_58 => "Bit1_58",
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::I8 => "I8",
            Self::U8 => "U8",
        }
    }

    /// Minimum unpadded byte width for a single row of `cols` elements.
    pub const fn row_byte_len(self, cols: usize) -> Option<usize> {
        match self {
            Self::Bit1_58 => Some(packed_row_bytes(cols)),
            Self::F32 => cols.checked_mul(4),
            Self::F16 => cols.checked_mul(2),
            Self::I8 | Self::U8 => Some(cols),
        }
    }

    /// Computes a cache-line-aligned row stride in bytes for `cols` elements.
    pub const fn cache_aligned_row_stride(self, cols: usize) -> Option<usize> {
        match self.row_byte_len(cols) {
            Some(bytes) => align_up(bytes, CACHE_LINE_SIZE),
            None => None,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Zero-allocation stack representation of up to 4D tensor dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorShape {
    dims: [usize; 4],
    rank: usize,
}

impl TensorShape {
    /// Creates a 1D vector shape `[len]`.
    pub fn vector(len: usize) -> Result<Self> {
        if len == 0 {
            return Err(InferentError::DimensionMismatch(
                "vector length must be non-zero".into(),
            ));
        }
        Ok(Self {
            dims: [len, 1, 1, 1],
            rank: 1,
        })
    }

    /// Creates a 2D matrix shape `[rows, cols]`.
    pub fn matrix(rows: usize, cols: usize) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(InferentError::DimensionMismatch(
                "matrix dimensions must be non-zero".into(),
            ));
        }
        Ok(Self {
            dims: [rows, cols, 1, 1],
            rank: 2,
        })
    }

    /// Creates a tensor shape from 1..=4 dimensions.
    pub fn from_slice(slice: &[usize]) -> Result<Self> {
        if slice.is_empty() || slice.len() > 4 {
            return Err(InferentError::DimensionMismatch(format!(
                "tensor rank {} out of supported range 1..=4",
                slice.len()
            )));
        }
        let mut dims = [1usize; 4];
        for (i, &d) in slice.iter().enumerate() {
            if d == 0 {
                return Err(InferentError::DimensionMismatch(format!(
                    "dimension {i} must be non-zero"
                )));
            }
            dims[i] = d;
        }
        Ok(Self {
            dims,
            rank: slice.len(),
        })
    }

    /// Number of active dimensions (`1..=4`).
    #[inline]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Active dimension slice.
    #[inline]
    pub fn dims(&self) -> &[usize] {
        &self.dims[..self.rank]
    }

    /// Number of rows (`dims[0]` for rank >= 2, `1` for rank 1).
    #[inline]
    pub const fn rows(&self) -> usize {
        if self.rank >= 2 {
            self.dims[0]
        } else {
            1
        }
    }

    /// Number of columns (`dims[1]` for rank >= 2, `dims[0]` for rank 1).
    #[inline]
    pub const fn cols(&self) -> usize {
        if self.rank >= 2 {
            self.dims[1]
        } else {
            self.dims[0]
        }
    }

    /// Total element count, checked against overflow.
    pub fn num_elements(&self) -> Result<usize> {
        let mut total = 1usize;
        for &d in self.dims() {
            total = total.checked_mul(d).ok_or_else(|| {
                InferentError::DimensionMismatch("tensor element count overflow".into())
            })?;
        }
        Ok(total)
    }
}

/// Metadata describing a tensor stored inside a mapped binary archive.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorDescriptor {
    /// Unique tensor identifier (e.g., `"layers.0.bitlinear.weight"`).
    pub name: String,
    /// Storage element data type.
    pub dtype: DType,
    /// Logical tensor dimensions.
    pub shape: TensorShape,
    /// Absolute byte offset from start of mapped file.
    pub data_offset: usize,
    /// Total byte length of the tensor payload inside the mapped file.
    pub byte_len: usize,
    /// Byte stride between consecutive rows (may be padded to 64-byte cache lines).
    pub row_stride_bytes: usize,
    /// Per-tensor absmean scaling factor (`gamma`) for BitLinear 1.58-bit projections.
    pub scale: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_aligned_has_64_byte_alignment() {
        assert_eq!(core::mem::align_of::<CacheAligned<u8>>(), CACHE_LINE_SIZE);
        assert_eq!(core::mem::align_of::<CacheAligned<[f32; 16]>>(), 64);
        let aligned = CacheAligned::new([1.0f32; 16]);
        let addr = (&*aligned as *const [f32; 16]) as usize;
        assert!(is_aligned(addr, CACHE_LINE_SIZE));
    }

    #[test]
    fn ternary_pack_unpack_roundtrip() {
        let weights = [
            TernaryWeight::Zero,
            TernaryWeight::PosOne,
            TernaryWeight::NegOne,
            TernaryWeight::PosOne,
        ];
        let byte = TernaryWeight::pack4(weights);
        assert_eq!(byte, 0b01_10_01_00);
        assert_eq!(TernaryWeight::unpack4_lossy(byte), [0, 1, -1, 1]);
        assert_eq!(TernaryWeight::from_bits(0b11), None);
        assert_eq!(TernaryWeight::unpack4_lossy(0b11_11_11_11), [0, 0, 0, 0]);
    }

    #[test]
    fn align_up_and_row_stride_calculations() {
        assert_eq!(align_up(0, 64), Some(0));
        assert_eq!(align_up(1, 64), Some(64));
        assert_eq!(align_up(64, 64), Some(64));
        assert_eq!(align_up(65, 64), Some(128));
        assert_eq!(align_up(10, 3), None);

        assert_eq!(DType::Bit1_58.row_byte_len(256), Some(64));
        assert_eq!(DType::Bit1_58.row_byte_len(257), Some(65));
        assert_eq!(DType::Bit1_58.cache_aligned_row_stride(257), Some(128));
    }
}
