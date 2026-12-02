//! Core shared contracts, alignment primitives, 1.58-bit ternary weight encoding,
//! and error types for the Inferent LLM inference engine.

#![forbid(unsafe_code)]

pub mod contract;
pub mod error;
pub mod layout;
pub mod llm;

pub use contract::{
    ExecutionMetrics, LifConfig, ModelMetadata, SimdBackend, SpikeEvent, TensorSliceView,
};
pub use error::{InferentError, Result};
pub use layout::{
    align_up, is_aligned, packed_row_bytes, CacheAligned, DType, TensorDescriptor, TensorShape,
    TernaryWeight, CACHE_LINE_SIZE, INFB_HEADER_SIZE, INFB_MAGIC, INFB_TENSOR_ENTRY_SIZE,
    INFB_VERSION, MIN_PAGE_SIZE, WEIGHTS_PER_BYTE,
};
pub use llm::{
    ChatMessage, ChatRole, ConversionReport, ConvertOptions, ConvertProgress, FfnActivation,
    GenerationConfig, LayerTelemetry, LlmArchConfig, LlmArchitecture, LlmGenerationMetrics,
    QuantStats, RopeType, SnnExecutionMode, TensorConversionSummary, TokenStreamEvent,
    TokenizerKind, TokenizerMetadata, METADATA_ARCH_TENSOR, METADATA_CONVERSION_TENSOR,
    METADATA_TENSOR_PREFIX, METADATA_TOKENIZER_TENSOR,
};
