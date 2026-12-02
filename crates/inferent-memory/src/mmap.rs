//! Zero-copy memory-mapped weight archive loader (`MappedWeights`) and
//! lifetime-bound tensor slice views (`MappedTensorSlice<'a>`).

use core::fmt;
use core::mem::{align_of, size_of};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use inferent_core::{
    is_aligned, DType, InferentError, ModelMetadata, Result, TensorDescriptor, TensorShape,
    TensorSliceView, CACHE_LINE_SIZE, INFB_MAGIC,
};
use memmap2::Mmap;

use crate::alignment::{
    checked_slice, checked_span, page_size, validate_cache_alignment, validate_offset_alignment,
    AlignmentReport,
};
use crate::format::{parse_infb, tensor_unpadded_row_bytes};
use crate::gguf::{parse_gguf, GGUF_MAGIC};

/// Lifetime-bound zero-copy byte slice referencing mapped model weights.
///
/// Guarantees:
/// - Zero heap allocations on creation or row access.
/// - All byte ranges are bounds-checked against the underlying memory map.
/// - Exposes alignment metadata so SIMD kernels can verify 64-byte cache-line
///   and OS virtual memory page alignment.
#[derive(Debug, Clone, Copy)]
pub struct MappedTensorSlice<'a> {
    name: &'a str,
    dtype: DType,
    shape: TensorShape,
    data: &'a [u8],
    row_stride_bytes: usize,
    unpadded_row_bytes: usize,
    scale: f32,
}

impl<'a> MappedTensorSlice<'a> {
    /// Constructs a validated zero-copy tensor slice from a borrowed byte buffer.
    ///
    /// Useful for both memory-mapped regions and zero-copy unit tests.
    pub fn from_borrowed(
        name: &'a str,
        dtype: DType,
        shape: TensorShape,
        data: &'a [u8],
        row_stride_bytes: usize,
        scale: f32,
    ) -> Result<Self> {
        let rows = shape.rows();
        let min_row_bytes = tensor_unpadded_row_bytes(dtype, shape)?;
        if row_stride_bytes < min_row_bytes {
            return Err(InferentError::InvalidFormat(format!(
                "row stride {row_stride_bytes} smaller than minimum row byte width {min_row_bytes}"
            )));
        }
        let required_bytes = rows.checked_mul(row_stride_bytes).ok_or_else(|| {
            InferentError::DimensionMismatch("tensor byte length overflow".into())
        })?;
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
            data: &data[..required_bytes],
            row_stride_bytes,
            unpadded_row_bytes: min_row_bytes,
            scale,
        })
    }

    /// Constructs a `MappedTensorSlice` from a descriptor and full mapped backing slice.
    pub fn from_descriptor(desc: &'a TensorDescriptor, backing: &'a [u8]) -> Result<Self> {
        let span = checked_span(desc.data_offset, desc.byte_len, backing.len())?;
        Self::from_borrowed(
            &desc.name,
            desc.dtype,
            desc.shape,
            &backing[span],
            desc.row_stride_bytes,
            desc.scale,
        )
    }

    /// Base virtual memory address of the backing tensor bytes.
    #[inline]
    pub fn as_ptr_addr(&self) -> usize {
        self.data.as_ptr() as usize
    }

    /// Returns `true` if the tensor start address is aligned to `align` bytes.
    #[inline]
    pub fn is_aligned_to(&self, align: usize) -> bool {
        is_aligned(self.as_ptr_addr(), align)
    }

    /// Returns `true` if the tensor start address is aligned to the runtime OS page size.
    #[inline]
    pub fn is_page_aligned(&self) -> bool {
        self.is_aligned_to(page_size())
    }

    /// Total mapped byte length of this tensor view (`rows * row_stride_bytes`).
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.data.len()
    }

    /// Unpadded byte width of a single logical row (excluding any cache-line tail padding).
    #[inline]
    pub fn packed_row_bytes_unpadded(&self) -> usize {
        self.unpadded_row_bytes
    }

    /// Raw zero-copy byte view preserving the full `'a` backing lifetime.
    #[inline]
    pub fn as_mapped_bytes(&self) -> &'a [u8] {
        self.data
    }

    /// Safe bounds-checked view of the unpadded bytes for `row` (excluding cache-line padding).
    #[inline]
    pub fn row_packed_bytes(&self, row: usize) -> Result<&'a [u8]> {
        let rows = self.shape.rows();
        if row >= rows {
            return Err(InferentError::OutOfBounds {
                offset: row,
                end: row + 1,
                available: rows,
            });
        }
        let start = row * self.row_stride_bytes;
        let end = start + self.unpadded_row_bytes;
        Ok(&self.data[start..end])
    }

    /// Returns a bounds-checked subslice `[offset .. offset + len)` with the backing lifetime `'a`.
    #[inline]
    pub fn subslice_bytes(&self, offset: usize, len: usize) -> Result<&'a [u8]> {
        checked_slice(self.data, offset, len)
    }

    /// Returns a zero-copy read-only `&'a [f32]` view over a contiguous `DType::F32` tensor.
    ///
    /// Verifies:
    /// - `self.dtype == DType::F32`.
    /// - Multi-row tensors have no inter-row padding (`row_stride_bytes == unpadded_row_bytes`);
    ///   single-row tensors strip any trailing cache-line padding automatically.
    /// - Little-endian host byte order (matching `.infb` and GGUF IEEE-754 LE layout).
    /// - Backing pointer is aligned to `align_of::<f32>()` (4 bytes).
    /// - Byte length matches `num_elements * size_of::<f32>()`.
    pub fn as_f32_slice(&self) -> Result<&'a [f32]> {
        if self.dtype != DType::F32 {
            return Err(InferentError::DTypeMismatch {
                expected: DType::F32.name(),
                found: self.dtype.name(),
            });
        }
        let bytes = if self.shape.rows() == 1 {
            &self.data[..self.unpadded_row_bytes]
        } else if self.row_stride_bytes == self.unpadded_row_bytes {
            self.data
        } else {
            return Err(InferentError::InvalidFormat(format!(
                "cannot view padded multi-row F32 tensor '{}' (stride {} != row bytes {}) as flat &[f32]; use row_f32_slice(row)",
                self.name, self.row_stride_bytes, self.unpadded_row_bytes
            )));
        };

        let elem_count = self.shape.num_elements()?;
        bytes_to_f32_slice(bytes, elem_count)
    }

    /// Returns a zero-copy read-only `&'a [f32]` view of a single row of a `DType::F32` tensor.
    ///
    /// Works seamlessly for both tightly packed and 64-byte cache-line-padded multi-row tensors.
    pub fn row_f32_slice(&self, row: usize) -> Result<&'a [f32]> {
        if self.dtype != DType::F32 {
            return Err(InferentError::DTypeMismatch {
                expected: DType::F32.name(),
                found: self.dtype.name(),
            });
        }
        let row_bytes = self.row_packed_bytes(row)?;
        let elem_count = row_bytes.len() / size_of::<f32>();
        bytes_to_f32_slice(row_bytes, elem_count)
    }

    /// Decodes a single row of a `DType::F16` tensor from little-endian IEEE-754 half-precision
    /// floats into caller-provided `dst` (`f32`) with zero heap allocations.
    ///
    /// Works seamlessly for both tightly packed and 64-byte cache-line-padded tensors (stripping
    /// any trailing row padding automatically) and requires no alignment on `self.data`.
    pub fn read_f16_row_into(&self, row: usize, dst: &mut [f32]) -> Result<()> {
        if self.dtype != DType::F16 {
            return Err(InferentError::DTypeMismatch {
                expected: DType::F16.name(),
                found: self.dtype.name(),
            });
        }
        let row_bytes = self.row_packed_bytes(row)?;
        let expected_elems = row_bytes.len() / size_of::<u16>();
        if dst.len() != expected_elems {
            return Err(InferentError::DimensionMismatch(format!(
                "F16 row read for tensor '{}' expected destination length {expected_elems}, got {}",
                self.name,
                dst.len()
            )));
        }
        for (out, chunk) in dst.iter_mut().zip(row_bytes.chunks_exact(2)) {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            *out = crate::dequant::f16_to_f32(bits);
        }
        Ok(())
    }

    /// Returns a zero-copy read-only `&'a [u8]` view over a `DType::U8` tensor,
    /// automatically stripping trailing cache-line padding for 1D / single-row tensors.
    ///
    /// Multi-row `U8` tensors with inter-row padding (`row_stride_bytes != unpadded_row_bytes`)
    /// return [`InferentError::InvalidFormat`] (use [`Self::row_packed_bytes`] per row instead).
    pub fn as_u8_bytes(&self) -> Result<&'a [u8]> {
        if self.dtype != DType::U8 {
            return Err(InferentError::DTypeMismatch {
                expected: DType::U8.name(),
                found: self.dtype.name(),
            });
        }
        if self.shape.rows() == 1 {
            Ok(&self.data[..self.unpadded_row_bytes])
        } else if self.row_stride_bytes == self.unpadded_row_bytes {
            Ok(self.data)
        } else {
            Err(InferentError::InvalidFormat(format!(
                "cannot view padded multi-row U8 tensor '{}' (stride {} != row bytes {}) as flat &[u8]; use row_packed_bytes(row)",
                self.name, self.row_stride_bytes, self.unpadded_row_bytes
            )))
        }
    }
}

fn bytes_to_f32_slice(bytes: &[u8], expected_elems: usize) -> Result<&[f32]> {
    #[cfg(not(target_endian = "little"))]
    {
        let _ = (bytes, expected_elems);
        return Err(InferentError::InvalidFormat(
            "zero-copy f32 slice view requires a little-endian host".into(),
        ));
    }

    #[cfg(target_endian = "little")]
    {
        let expected_bytes = expected_elems.checked_mul(size_of::<f32>()).ok_or_else(|| {
            InferentError::DimensionMismatch("f32 slice byte length overflow".into())
        })?;
        if bytes.len() != expected_bytes {
            return Err(InferentError::DimensionMismatch(format!(
                "f32 byte length mismatch: expected {expected_bytes} bytes, got {}",
                bytes.len()
            )));
        }

        let addr = bytes.as_ptr() as usize;
        let required = align_of::<f32>();
        if !is_aligned(addr, required) {
            return Err(InferentError::MisalignedPointer {
                address: addr,
                required,
            });
        }

        // SAFETY:
        // 1. Host endianness is verified little-endian at compile time, matching `.infb`/GGUF LE IEEE-754.
        // 2. `bytes.as_ptr()` is aligned to `align_of::<f32>()` (checked above).
        // 3. `bytes.len() == expected_elems * size_of::<f32>()`, so the resulting slice covers
        //    strictly initialized, in-bounds bytes owned by `bytes`.
        // 4. Every 4-byte bit pattern is a valid `f32`, and the returned slice is immutable and
        //    lifetime-bound to `bytes`.
        Ok(unsafe { core::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), expected_elems) })
    }
}

impl<'a> TensorSliceView for MappedTensorSlice<'a> {
    #[inline]
    fn name(&self) -> &str {
        self.name
    }

    #[inline]
    fn shape(&self) -> TensorShape {
        self.shape
    }

    #[inline]
    fn dtype(&self) -> DType {
        self.dtype
    }

    #[inline]
    fn scale(&self) -> f32 {
        self.scale
    }

    #[inline]
    fn row_stride_bytes(&self) -> usize {
        self.row_stride_bytes
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        self.data
    }

    #[inline]
    fn row_bytes(&self, row: usize) -> Result<&[u8]> {
        let rows = self.shape.rows();
        if row >= rows {
            return Err(InferentError::OutOfBounds {
                offset: row,
                end: row + 1,
                available: rows,
            });
        }
        let start = row * self.row_stride_bytes;
        let end = start + self.row_stride_bytes;
        Ok(&self.data[start..end])
    }

    #[inline]
    fn is_cache_aligned(&self) -> bool {
        self.is_aligned_to(CACHE_LINE_SIZE)
    }
}

/// Zero-copy memory-mapped model weight archive backed by `memmap2::Mmap`.
///
/// Automatically detects `.infb` (`"INF1"`) and GGUF v2/v3 (`"GGUF"`) archives by magic
/// bytes, validates the full header, directory, alignment, and non-overlapping tensor
/// bounds up front, and serves lifetime-bound [`MappedTensorSlice`] views directly from
/// virtual memory with zero heap copies of weight payloads.
pub struct MappedWeights {
    mmap: Mmap,
    metadata: ModelMetadata,
    descriptors: Vec<TensorDescriptor>,
    name_index: HashMap<String, usize>,
    alignment_report: AlignmentReport,
}

impl fmt::Debug for MappedWeights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MappedWeights")
            .field("format", &self.metadata.format)
            .field("version", &self.metadata.version)
            .field("file_len", &self.mmap.len())
            .field("tensor_count", &self.descriptors.len())
            .field("alignment_report", &self.alignment_report)
            .finish()
    }
}

impl MappedWeights {
    /// Opens and memory-maps a weight archive in standard mode.
    ///
    /// - Auto-detects `.infb` (`INF1`) and GGUF v2/v3 (`GGUF`) formats by magic header.
    /// - Validates headers, metadata, tensor directory, non-overlapping spans, and bounds.
    /// - Allows standard GGUF 32-byte alignment while accurately reporting alignment status
    ///   via [`Self::alignment_report()`].
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())?;
        let file_meta_len = file.metadata()?.len();
        if file_meta_len < 4 {
            return Err(InferentError::OutOfBounds {
                offset: 0,
                end: 4,
                available: file_meta_len as usize,
            });
        }

        // SAFETY:
        // - `file` was opened read-only (`File::open`) and is non-empty (`>= 4` bytes).
        // - Inferent requires weight archive files to remain immutable on disk for the lifetime
        //   of the `MappedWeights` handle (standard read-only `mmap` contract).
        // - The returned `Mmap` is encapsulated inside `MappedWeights`; all exposed views are
        //   immutable `&[u8]` / `MappedTensorSlice<'_>` references lifetime-bound to `&self`,
        //   ensuring no raw pointers or dangling slices can escape after unmapping.
        let mmap = unsafe { Mmap::map(&file)? };

        if mmap.len() < 4 {
            return Err(InferentError::OutOfBounds {
                offset: 0,
                end: 4,
                available: mmap.len(),
            });
        }

        let magic = [mmap[0], mmap[1], mmap[2], mmap[3]];
        let (metadata, descriptors) = match magic {
            INFB_MAGIC => {
                let parsed = parse_infb(&mmap)?;
                (parsed.metadata, parsed.descriptors)
            }
            GGUF_MAGIC => {
                let parsed = parse_gguf(&mmap)?;
                (parsed.metadata, parsed.descriptors)
            }
            found => {
                return Err(InferentError::InvalidMagic {
                    expected: "INF1 or GGUF",
                    found,
                });
            }
        };

        let mut name_index = HashMap::with_capacity(descriptors.len());
        for (idx, desc) in descriptors.iter().enumerate() {
            // Validate every tensor slice constructor up front so runtime lookups are guaranteed valid.
            let _ = MappedTensorSlice::from_descriptor(desc, &mmap)?;
            name_index.insert(desc.name.clone(), idx);
        }

        let alignment_report = AlignmentReport::inspect(mmap.as_ptr() as usize, &descriptors);

        Ok(Self {
            mmap,
            metadata,
            descriptors,
            name_index,
            alignment_report,
        })
    }

    /// Opens and memory-maps a weight archive in strict cache-line alignment mode.
    ///
    /// Performs all validation of [`Self::open()`] and additionally requires that the
    /// mmap base address and **every** tensor payload start offset/address are aligned
    /// to [`CACHE_LINE_SIZE`] (64 bytes). Returns [`InferentError::MisalignedOffset`]
    /// (or [`InferentError::MisalignedPointer`]) if any tensor fails 64-byte alignment.
    pub fn open_strict(path: impl AsRef<Path>) -> Result<Self> {
        let weights = Self::open(path)?;
        let base_addr = weights.mmap.as_ptr() as usize;
        validate_cache_alignment(base_addr)?;

        for desc in &weights.descriptors {
            validate_offset_alignment(desc.data_offset, CACHE_LINE_SIZE)?;
            validate_cache_alignment(base_addr + desc.data_offset)?;
        }

        Ok(weights)
    }

    /// High-level model metadata parsed from the archive header.
    #[inline]
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Slice of all validated tensor descriptors in directory order.
    #[inline]
    pub fn descriptors(&self) -> &[TensorDescriptor] {
        &self.descriptors
    }

    /// Returns `true` if a tensor with the given `name` exists in this archive.
    #[inline]
    pub fn contains_tensor(&self, name: &str) -> bool {
        self.name_index.contains_key(name)
    }

    /// Returns a zero-copy [`MappedTensorSlice`] for the named tensor.
    pub fn tensor(&self, name: &str) -> Result<MappedTensorSlice<'_>> {
        let &idx = self
            .name_index
            .get(name)
            .ok_or_else(|| InferentError::TensorNotFound(name.to_owned()))?;
        MappedTensorSlice::from_descriptor(&self.descriptors[idx], &self.mmap)
    }

    /// Returns a zero-copy [`MappedTensorSlice`] by directory index.
    pub fn tensor_by_index(&self, index: usize) -> Result<MappedTensorSlice<'_>> {
        let desc = self.descriptors.get(index).ok_or(InferentError::OutOfBounds {
            offset: index,
            end: index + 1,
            available: self.descriptors.len(),
        })?;
        MappedTensorSlice::from_descriptor(desc, &self.mmap)
    }

    /// Iterates over zero-copy [`MappedTensorSlice`] views for all tensors in directory order.
    pub fn tensors(&self) -> impl Iterator<Item = Result<MappedTensorSlice<'_>>> {
        self.descriptors
            .iter()
            .map(|desc| MappedTensorSlice::from_descriptor(desc, &self.mmap))
    }

    /// Returns a diagnostic [`AlignmentReport`] describing cache-line and page alignment.
    #[inline]
    pub fn alignment_report(&self) -> AlignmentReport {
        self.alignment_report.clone()
    }

    /// Total byte length of the mapped archive.
    #[inline]
    pub fn file_len(&self) -> usize {
        self.mmap.len()
    }

    /// Raw read-only byte view over the entire memory-mapped file.
    #[inline]
    pub fn as_raw_bytes(&self) -> &[u8] {
        &self.mmap
    }

    /// Returns the exact unpadded byte slice for a 1D `DType::U8` metadata tensor
    /// (such as `inferent_core::METADATA_ARCH_TENSOR`), stripping trailing 64-byte
    /// cache-line padding automatically.
    pub fn metadata_bytes(&self, name: &str) -> Result<&[u8]> {
        let slice = self.tensor(name)?;
        if slice.shape().rank() != 1 {
            return Err(InferentError::DimensionMismatch(format!(
                "metadata tensor '{name}' must be rank 1, found rank {}",
                slice.shape().rank()
            )));
        }
        slice.as_u8_bytes()
    }

    /// Alias for [`Self::metadata_bytes`] emphasizing embedded JSON metadata tensor retrieval.
    #[inline]
    pub fn metadata_json_bytes(&self, name: &str) -> Result<&[u8]> {
        self.metadata_bytes(name)
    }

    /// Zero-copy reads and deserializes a JSON-encoded 1D `DType::U8` metadata tensor into `T`.
    pub fn read_json_metadata<T: serde::de::DeserializeOwned>(&self, name: &str) -> Result<T> {
        let bytes = self.metadata_bytes(name)?;
        serde_json::from_slice(bytes).map_err(|err| {
            InferentError::InvalidFormat(format!(
                "failed to deserialize JSON metadata tensor '{name}': {err}"
            ))
        })
    }
}
