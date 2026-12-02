//! Error definitions shared across all Inferent crates.

use thiserror::Error;

/// Unified result alias for Inferent operations.
pub type Result<T> = std::result::Result<T, InferentError>;

/// Errors returned by memory mapping, weight parsing, SNN execution, or FFI layers.
#[derive(Debug, Error)]
pub enum InferentError {
    /// Underlying OS or filesystem I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Binary file header magic bytes did not match expected format signature.
    #[error("invalid file magic: expected {expected}, found {found:?}")]
    InvalidMagic {
        /// Expected human-readable magic string.
        expected: &'static str,
        /// Actual leading bytes encountered.
        found: [u8; 4],
    },

    /// Unsupported file format version.
    #[error("unsupported {format} format version: {version}")]
    UnsupportedVersion {
        /// Format identifier (e.g., `"INF1"`, `"GGUF"`).
        format: &'static str,
        /// Version number present in the file header.
        version: u32,
    },

    /// File or tensor byte offset failed alignment validation.
    #[error("misaligned offset {offset:#x}: required alignment {required} bytes")]
    MisalignedOffset {
        /// Observed byte offset.
        offset: usize,
        /// Required power-of-two alignment in bytes.
        required: usize,
    },

    /// Virtual memory pointer failed alignment validation.
    #[error("misaligned pointer {address:#x}: required alignment {required} bytes")]
    MisalignedPointer {
        /// Observed memory address.
        address: usize,
        /// Required power-of-two alignment in bytes.
        required: usize,
    },

    /// Requested byte span or index exceeds mapped file or tensor bounds.
    #[error("out of bounds access: requested [{offset}..{end}), available {available} bytes")]
    OutOfBounds {
        /// Start byte offset.
        offset: usize,
        /// Exclusive end byte offset.
        end: usize,
        /// Total available buffer length in bytes.
        available: usize,
    },

    /// Malformed binary header, directory, or metadata structure.
    #[error("invalid binary format: {0}")]
    InvalidFormat(String),

    /// Encountered reserved 2-bit ternary code (`0b11`) in strict decode mode.
    #[error("invalid reserved 2-bit ternary weight code 0b11 at element index {index}")]
    InvalidTernaryCode {
        /// Linear weight element index.
        index: usize,
    },

    /// Tensor or vector dimensions did not match kernel requirements.
    #[error("dimension mismatch: {0}")]
    DimensionMismatch(String),

    /// Requested tensor name was not found in the loaded weight archive.
    #[error("tensor not found: {0}")]
    TensorNotFound(String),

    /// Invalid dtype for the requested operation or view.
    #[error("dtype mismatch: expected {expected}, found {found}")]
    DTypeMismatch {
        /// Expected dtype description.
        expected: &'static str,
        /// Actual dtype description.
        found: &'static str,
    },

    /// Invalid runtime, LIF, or temporal buffer configuration parameter.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
}
