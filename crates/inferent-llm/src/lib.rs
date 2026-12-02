//! Pure-Rust, zero-`unsafe` GGUF → 1.58-bit SNN `.infb` converter, embedded GPT-2 BPE &
//! SentencePiece tokenizer, bounded KV cache, deterministic sampler, synthetic micro-LLM
//! GGUF generator, and zero-copy Spiking Transformer runtime.

#![forbid(unsafe_code)]

pub mod converter;
pub mod kv_cache;
pub mod model;
pub mod sampler;
pub mod synthetic;
pub mod tokenizer;

pub use converter::convert_gguf_to_infb;
pub use kv_cache::KvCache;
pub use model::{SnnLlmModel, SnnLlmSession};
pub use sampler::Sampler;
pub use synthetic::{generate_micro_llm_gguf, MicroLlmConfig, MicroLlmSummary};
pub use tokenizer::{ChatTemplateStyle, StreamingDecoder, Tokenizer};
