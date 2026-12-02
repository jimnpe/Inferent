//! Cache-line and OS virtual memory page alignment utilities, checked byte-span
//! arithmetic, and 64-byte aligned owned buffer primitives.

use core::mem::{align_of, size_of};
use core::ops::{Deref, DerefMut, Range};
use std::sync::OnceLock;

use inferent_core::{
    is_aligned, InferentError, Result, TensorDescriptor, CACHE_LINE_SIZE, MIN_PAGE_SIZE,
};

/// Queries the host OS virtual memory page size in bytes.
///
/// The value is queried once and cached for the lifetime of the process.
/// Always returns a power-of-two value `>= MIN_PAGE_SIZE` (4096 bytes).
#[inline]
pub fn page_size() -> usize {
    static CACHED_PAGE_SIZE: OnceLock<usize> = OnceLock::new();
    *CACHED_PAGE_SIZE.get_or_init(query_os_page_size)
}

#[cfg(unix)]
fn query_os_page_size() -> usize {
    extern "C" {
        fn getpagesize() -> core::ffi::c_int;
    }
    // SAFETY: `getpagesize()` is a thread-safe POSIX/BSD libc function that takes
    // no pointers or arguments and returns the system page size in bytes.
    let raw = unsafe { getpagesize() };
    if raw > 0 {
        let size = raw as usize;
        if size.is_power_of_two() && size >= MIN_PAGE_SIZE {
            return size;
        }
    }
    MIN_PAGE_SIZE
}

#[cfg(not(unix))]
fn query_os_page_size() -> usize {
    MIN_PAGE_SIZE
}

/// Validates that a virtual memory address is aligned to `required` (must be a power of two).
#[inline]
pub fn validate_pointer_alignment(address: usize, required: usize) -> Result<()> {
    if !required.is_power_of_two() {
        return Err(InferentError::InvalidConfig(format!(
            "alignment {required} must be a non-zero power of two"
        )));
    }
    if !is_aligned(address, required) {
        return Err(InferentError::MisalignedPointer { address, required });
    }
    Ok(())
}

/// Validates that a file or buffer byte offset is aligned to `required` (must be a power of two).
#[inline]
pub fn validate_offset_alignment(offset: usize, required: usize) -> Result<()> {
    if !required.is_power_of_two() {
        return Err(InferentError::InvalidConfig(format!(
            "alignment {required} must be a non-zero power of two"
        )));
    }
    if !is_aligned(offset, required) {
        return Err(InferentError::MisalignedOffset { offset, required });
    }
    Ok(())
}

/// Validates that a virtual memory address is aligned to [`CACHE_LINE_SIZE`] (64 bytes).
#[inline]
pub fn validate_cache_alignment(address: usize) -> Result<()> {
    validate_pointer_alignment(address, CACHE_LINE_SIZE)
}

/// Validates that a virtual memory address is aligned to the runtime OS [`page_size()`].
#[inline]
pub fn validate_page_alignment(address: usize) -> Result<()> {
    validate_pointer_alignment(address, page_size())
}

/// Validates that `[offset .. offset + len)` does not overflow and fits inside `total_len`.
///
/// Prevents integer overflow and out-of-bounds panics when parsing untrusted or
/// corrupted binary headers and tensor directories.
#[inline]
pub fn checked_span(offset: usize, len: usize, total_len: usize) -> Result<Range<usize>> {
    let end = offset.checked_add(len).ok_or_else(|| {
        InferentError::InvalidFormat(format!(
            "byte span overflow: offset {offset} + len {len}"
        ))
    })?;
    if end > total_len {
        return Err(InferentError::OutOfBounds {
            offset,
            end,
            available: total_len,
        });
    }
    Ok(offset..end)
}

/// Returns a bounds-checked subslice `&buf[offset .. offset + len]`.
#[inline]
pub fn checked_slice(buf: &[u8], offset: usize, len: usize) -> Result<&[u8]> {
    let span = checked_span(offset, len, buf.len())?;
    Ok(&buf[span])
}

/// Safely narrows a `u64` value parsed from a binary file into `usize`.
#[inline]
pub fn checked_u64_to_usize(value: u64, context: &str) -> Result<usize> {
    usize::try_from(value).map_err(|_| {
        InferentError::InvalidFormat(format!("{context} value {value} exceeds platform usize"))
    })
}

/// Diagnostic summary describing cache-line and page alignment of a mapped weight archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlignmentReport {
    /// Runtime OS virtual memory page size in bytes.
    pub os_page_size: usize,
    /// Base virtual memory address of the mapped buffer.
    pub base_address: usize,
    /// Whether `base_address` is aligned to `os_page_size`.
    pub base_page_aligned: bool,
    /// Whether `base_address` is aligned to `CACHE_LINE_SIZE` (64 bytes).
    pub base_cache_aligned: bool,
    /// Total number of tensor descriptors inspected.
    pub total_tensors: usize,
    /// Number of tensors whose payload start address is 64-byte cache-line aligned.
    pub cache_aligned_tensors: usize,
    /// Number of tensors whose payload start address is aligned to `os_page_size`.
    pub page_aligned_tensors: usize,
    /// Number of tensors whose `row_stride_bytes` is a multiple of `CACHE_LINE_SIZE`.
    pub cache_aligned_row_strides: usize,
    /// Names of tensors whose payload start address is not 64-byte aligned.
    pub misaligned_tensors: Vec<String>,
}

impl AlignmentReport {
    /// Inspects a mapped base address and tensor descriptor list to produce an [`AlignmentReport`].
    pub fn inspect(base_address: usize, descriptors: &[TensorDescriptor]) -> Self {
        let os_page_size = page_size();
        let base_page_aligned = is_aligned(base_address, os_page_size);
        let base_cache_aligned = is_aligned(base_address, CACHE_LINE_SIZE);

        let mut cache_aligned_tensors = 0usize;
        let mut page_aligned_tensors = 0usize;
        let mut cache_aligned_row_strides = 0usize;
        let mut misaligned_tensors = Vec::new();

        for desc in descriptors {
            let addr = base_address.wrapping_add(desc.data_offset);
            if is_aligned(addr, CACHE_LINE_SIZE) {
                cache_aligned_tensors += 1;
            } else {
                misaligned_tensors.push(desc.name.clone());
            }
            if is_aligned(addr, os_page_size) {
                page_aligned_tensors += 1;
            }
            if is_aligned(desc.row_stride_bytes, CACHE_LINE_SIZE) {
                cache_aligned_row_strides += 1;
            }
        }

        Self {
            os_page_size,
            base_address,
            base_page_aligned,
            base_cache_aligned,
            total_tensors: descriptors.len(),
            cache_aligned_tensors,
            page_aligned_tensors,
            cache_aligned_row_strides,
            misaligned_tensors,
        }
    }

    /// Returns `true` if the base pointer and every tensor start address are 64-byte aligned.
    #[inline]
    pub fn all_cache_aligned(&self) -> bool {
        self.base_cache_aligned && self.misaligned_tensors.is_empty()
    }

    /// Returns `true` if every tensor's `row_stride_bytes` is a multiple of 64 bytes.
    #[inline]
    pub fn all_rows_cache_aligned(&self) -> bool {
        self.cache_aligned_row_strides == self.total_tensors
    }
}

/// A single 64-byte CPU cache-line-aligned block.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheLineBlock(pub [u8; CACHE_LINE_SIZE]);

impl Default for CacheLineBlock {
    #[inline]
    fn default() -> Self {
        Self([0u8; CACHE_LINE_SIZE])
    }
}

const _: () = {
    assert!(size_of::<CacheLineBlock>() == CACHE_LINE_SIZE);
    assert!(align_of::<CacheLineBlock>() == CACHE_LINE_SIZE);
};

/// Owned byte buffer guaranteed to be aligned to a 64-byte CPU cache-line boundary.
///
/// Backed by `Vec<CacheLineBlock>`, ensuring the Rust global allocator always provides
/// a 64-byte aligned allocation without requiring custom unsafe allocator calls.
/// Useful for synthetic weight generation and alignment-guaranteed unit testing.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CacheLineBuffer {
    blocks: Vec<CacheLineBlock>,
    len: usize,
}

impl CacheLineBuffer {
    /// Creates an empty 64-byte aligned buffer without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self {
            blocks: Vec::new(),
            len: 0,
        }
    }

    /// Creates a zero-initialized 64-byte aligned buffer of exactly `len` logical bytes.
    pub fn new_zeroed(len: usize) -> Self {
        let num_blocks = len.div_ceil(CACHE_LINE_SIZE);
        Self {
            blocks: vec![CacheLineBlock::default(); num_blocks],
            len,
        }
    }

    /// Allocates a 64-byte aligned buffer pre-reserved for at least `capacity_bytes`.
    pub fn with_capacity_bytes(capacity_bytes: usize) -> Self {
        let num_blocks = capacity_bytes.div_ceil(CACHE_LINE_SIZE);
        Self {
            blocks: Vec::with_capacity(num_blocks),
            len: 0,
        }
    }

    /// Copies `bytes` into a newly allocated 64-byte cache-line-aligned buffer.
    pub fn from_slice(bytes: &[u8]) -> Self {
        let mut buf = Self::new_zeroed(bytes.len());
        buf.as_mut_slice().copy_from_slice(bytes);
        buf
    }

    /// Logical byte length of the buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the buffer contains zero logical bytes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Allocated capacity in bytes (always a multiple of 64).
    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.blocks.capacity() * CACHE_LINE_SIZE
    }

    /// Base virtual memory address of the buffer.
    #[inline]
    pub fn as_ptr_addr(&self) -> usize {
        self.blocks.as_ptr() as usize
    }

    /// Returns `true` if the base address is 64-byte cache-line aligned (always `true`).
    #[inline]
    pub fn is_cache_aligned(&self) -> bool {
        is_aligned(self.as_ptr_addr(), CACHE_LINE_SIZE)
    }

    /// Resizes the logical buffer length, zero-filling any newly exposed bytes.
    pub fn resize_zeroed(&mut self, new_len: usize) {
        let needed_blocks = new_len.div_ceil(CACHE_LINE_SIZE);
        if needed_blocks > self.blocks.len() {
            self.blocks.resize(needed_blocks, CacheLineBlock::default());
        } else {
            self.blocks.truncate(needed_blocks);
            if new_len < self.len {
                // Zero trailing bytes in the final retained block so shrinking & re-growing is deterministic.
                let tail_offset = new_len % CACHE_LINE_SIZE;
                if tail_offset != 0 {
                    if let Some(last) = self.blocks.last_mut() {
                        last.0[tail_offset..].fill(0);
                    }
                }
            }
        }
        self.len = new_len;
    }

    /// Returns the logical bytes as an immutable slice.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        let ptr = self.blocks.as_ptr().cast::<u8>();
        // SAFETY: `CacheLineBlock` is `#[repr(C, align(64))]` wrapping `[u8; 64]` with
        // size == 64 and zero padding. `self.len <= self.blocks.len() * 64` is maintained
        // by all constructors and mutators, and `Vec::as_ptr()` is always non-null and
        // valid for reads of `0` bytes even when empty.
        unsafe { core::slice::from_raw_parts(ptr, self.len) }
    }

    /// Returns the logical bytes as a mutable slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let ptr = self.blocks.as_mut_ptr().cast::<u8>();
        // SAFETY: `CacheLineBlock` is `#[repr(C, align(64))]` wrapping `[u8; 64]` with
        // size == 64 and zero padding. `self.len <= self.blocks.len() * 64` is maintained
        // by all constructors and mutators, we hold `&mut self` ensuring exclusive access,
        // and `Vec::as_mut_ptr()` is always non-null and valid for `0` bytes when empty.
        unsafe { core::slice::from_raw_parts_mut(ptr, self.len) }
    }
}

impl Deref for CacheLineBuffer {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for CacheLineBuffer {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl AsRef<[u8]> for CacheLineBuffer {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsMut<[u8]> for CacheLineBuffer {
    #[inline]
    fn as_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}
