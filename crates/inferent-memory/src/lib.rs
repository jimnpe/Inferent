//! Zero-copy memory mapping (`memmap2`), cache/page alignment validators,
//! and safe boundary parsers for GGUF v2/v3 and custom `.infb` (`INF1`) 1.58-bit weights.
//!
//! Owned by the **Core Memory Agent**.

pub mod alignment;
pub mod dequant;
pub mod format;
pub mod gguf;
pub mod mmap;

pub use alignment::{
    checked_slice, checked_span, page_size, validate_cache_alignment, validate_offset_alignment,
    validate_page_alignment, validate_pointer_alignment, AlignmentReport, CacheLineBlock,
    CacheLineBuffer,
};
pub use dequant::{
    bf16_to_f32, dequantize_block_i2_s, dequantize_block_q2_k, dequantize_block_q3_k,
    dequantize_block_q4_0, dequantize_block_q4_1, dequantize_block_q4_k, dequantize_block_q5_0,
    dequantize_block_q5_1, dequantize_block_q5_k, dequantize_block_q6_k, dequantize_block_q8_0,
    dequantize_block_q8_1, dequantize_block_q8_k, dequantize_block_tq1_0, dequantize_block_tq2_0,
    dequantize_gguf_tensor_f32, dequantize_i2_s_blocks_f32, dequantize_row_f32,
    dequantize_tensor_f32, f16_to_f32, f32_to_f16, read_i2_s_tensor_scale, unpack_i2_s_row_ternary,
    unpack_native_ternary_row, unpack_native_ternary_tensor, NativeTernaryUnpack,
};
pub use format::{
    parse_infb, InfbHeader, InfbModelConfig, InfbStreamWriter, InfbTensorInput, InfbTensorSpec,
    InfbWriter, ParsedInfb, INFB_FLAG_CACHE_ALIGNED_ROWS, INFB_FLAG_PAGE_ALIGNED_DATA,
    INFB_TENSOR_NAME_MAX_BYTES,
};
pub use gguf::{
    parse_gguf, parse_gguf_with_metadata, write_synthetic_gguf, GgmlType, GgufMetaValue,
    GgufTensorInfo, GgufTensorSpec, ParsedGguf, ParsedGgufFull, SyntheticGgufConfig,
    GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION_2, GGUF_VERSION_3, MAX_GGUF_ARRAY_DEPTH,
    MAX_GGUF_ARRAY_LEN, MAX_GGUF_KV_COUNT, MAX_GGUF_STRING_LEN, MAX_GGUF_TENSOR_COUNT,
    MAX_GGUF_TOTAL_ARRAY_ELEMENTS,
};
pub use mmap::{MappedTensorSlice, MappedWeights};
