//! Shared LLM architecture, tokenizer, quantization, conversion, chat, and
//! real-time SNN telemetry data transfer objects (DTOs).
//!
//! All types in this module serialize cleanly to deterministic JSON for
//! embedding inside frozen `INF1` v1 `DType::U8` metadata tensors
//! (`__inferent.arch.json`, `__inferent.tokenizer.json`, `__inferent.conversion.json`)
//! as well as CLI `--json` and Studio HTTP/SSE endpoints.

#![forbid(unsafe_code)]

use core::fmt;

use serde::{Deserialize, Serialize};

use crate::contract::{ExecutionMetrics, LifConfig, SimdBackend, SpikeEvent};
use crate::error::{InferentError, Result};
use crate::layout::DType;

/// Reserved prefix for internal JSON metadata tensors stored inside frozen `INF1` v1 archives.
pub const METADATA_TENSOR_PREFIX: &str = "__inferent.";

/// Reserved `DType::U8` 1D tensor storing JSON-serialized [`LlmArchConfig`] (20 bytes <= 64B limit).
pub const METADATA_ARCH_TENSOR: &str = "__inferent.arch.json";

/// Reserved `DType::U8` 1D tensor storing JSON-serialized [`TokenizerMetadata`] (25 bytes <= 64B limit).
pub const METADATA_TOKENIZER_TENSOR: &str = "__inferent.tokenizer.json";

/// Reserved `DType::U8` 1D tensor storing JSON-serialized [`ConversionReport`] (26 bytes <= 64B limit).
pub const METADATA_CONVERSION_TENSOR: &str = "__inferent.conversion.json";

/// Supported transformer LLM architectures executed by the Inferent SNN runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LlmArchitecture {
    /// Llama / SmolLM / TinyLlama / Mistral / Yi / Granite / Stories decoder-only transformer (`"llama"`).
    #[serde(rename = "llama")]
    Llama,
    /// Qwen2 / Qwen2.5 transformer with NeoX RoPE and QKV biases (`"qwen2"`).
    #[serde(rename = "qwen2")]
    Qwen2,
    /// Qwen3 transformer with explicit `head_dim`, NeoX RoPE, and QK-Norm (`"qwen3"`).
    #[serde(rename = "qwen3")]
    Qwen3,
    /// Native Microsoft BitNet b1.58 transformer with SubLN and ReLU² FFN (`"bitnet-b1.58"`).
    #[serde(rename = "bitnet-b1.58")]
    BitNetB1_58,
    /// Google Gemma / Gemma2 / Gemma3 decoder transformer with GeGLU FFN and sqrt(d) embedding scale (`"gemma"`).
    #[serde(rename = "gemma")]
    Gemma,
}

impl LlmArchitecture {
    /// Canonical wire/metadata string identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
            Self::BitNetB1_58 => "bitnet-b1.58",
            Self::Gemma => "gemma",
        }
    }

    /// Resolves a GGUF `general.architecture` string into an [`LlmArchitecture`].
    pub fn from_gguf_arch(arch: &str) -> Option<Self> {
        let lower = arch.to_ascii_lowercase();
        match lower.as_str() {
            "llama" | "mistral" | "ministral" | "smollm" | "smollm2" | "yi" | "granite"
            | "olmo" | "olmo2" | "internlm2" | "deepseek2" | "phi2" | "phi3" | "starcoder2"
            | "stablelm" | "exaone" | "cohere" | "command-r" | "nemotron" | "baichuan"
            | "falcon" => Some(Self::Llama),
            "qwen2" | "qwen2moe" => Some(Self::Qwen2),
            "qwen3" | "qwen3moe" => Some(Self::Qwen3),
            "bitnet-b1.58" | "bitnet" | "bitnet-25" => Some(Self::BitNetB1_58),
            "gemma" | "gemma2" | "gemma3" => Some(Self::Gemma),
            _ => None,
        }
    }

    /// Default RoPE pairing layout for this architecture.
    #[inline]
    pub const fn default_rope_type(self) -> RopeType {
        match self {
            Self::Llama => RopeType::Normal,
            Self::Qwen2 | Self::Qwen3 | Self::BitNetB1_58 | Self::Gemma => RopeType::NeoX,
        }
    }

    /// Resolves the default RoPE pairing layout for a raw GGUF `general.architecture` identifier,
    /// ensuring split-half NeoX architectures mapped to [`Self::Llama`] (`phi2`, `phi3`,
    /// `starcoder2`, `stablelm`, `falcon`) default to [`RopeType::NeoX`].
    pub fn default_rope_type_for_gguf_arch(arch: &str) -> Option<RopeType> {
        let lower = arch.to_ascii_lowercase();
        match lower.as_str() {
            "phi2" | "phi3" | "starcoder2" | "stablelm" | "qwen2" | "qwen2moe" | "qwen3"
            | "qwen3moe" | "gemma" | "gemma2" | "gemma3" | "falcon" => Some(RopeType::NeoX),
            _ => Self::from_gguf_arch(&lower).map(Self::default_rope_type),
        }
    }

    /// Default gated FFN activation function for this architecture.
    #[inline]
    pub const fn default_ffn_activation(self) -> FfnActivation {
        match self {
            Self::BitNetB1_58 => FfnActivation::ReluSquared,
            Self::Gemma => FfnActivation::Gelu,
            Self::Llama | Self::Qwen2 | Self::Qwen3 => FfnActivation::SwiGlu,
        }
    }
}

impl fmt::Display for LlmArchitecture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Rotary Position Embedding (RoPE) pairing layout within each attention head.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RopeType {
    /// Interleaved RoPE pairs `(2i, 2i + 1)` (Llama / llama.cpp standard).
    #[default]
    Normal,
    /// Split-half GPT-NeoX RoPE pairs `(i, i + head_dim / 2)` (Qwen2 / Qwen3 / Gemma).
    NeoX,
}

impl RopeType {
    /// Canonical lowercase string representation (`"normal"` or `"neox"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::NeoX => "neox",
        }
    }
}

impl fmt::Display for RopeType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Gated Feed-Forward Network (FFN) activation function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum FfnActivation {
    /// Gated SiLU FFN: `silu(gate) * up` (`"swiglu"`).
    #[default]
    #[serde(rename = "swiglu")]
    SwiGlu,
    /// Squared ReLU gated FFN: `relu(gate)^2 * up` (`"relu_squared"`, BitNet b1.58).
    #[serde(rename = "relu_squared")]
    ReluSquared,
    /// Gated Tanh-GELU FFN: `gelu(gate) * up` (`"gelu"`, Gemma / Gemma2 / Gemma3).
    #[serde(rename = "gelu")]
    Gelu,
}

impl FfnActivation {
    /// Canonical wire string representation (`"swiglu"`, `"relu_squared"`, or `"gelu"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SwiGlu => "swiglu",
            Self::ReluSquared => "relu_squared",
            Self::Gelu => "gelu",
        }
    }
}

impl fmt::Display for FfnActivation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Spiking Neural Network execution mode inside transformer blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SnnExecutionMode {
    /// Hybrid spiking-gated mode: authentic LIF membrane integration gates silent channels to
    /// zero while preserving continuous amplitudes on fired channels.
    #[default]
    Hybrid,
    /// Strict event-driven spike-only mode: fired channels emit pure ternary `{-1, +1}` spikes
    /// driving event-driven sparse BitLinear accumulation.
    Strict,
}

impl SnnExecutionMode {
    /// Canonical lowercase string representation (`"hybrid"` or `"strict"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::Strict => "strict",
        }
    }
}

impl fmt::Display for SnnExecutionMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Tokenizer family stored in `__inferent.tokenizer.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TokenizerKind {
    /// Byte-level GPT-2 BPE (SmolLM2, Qwen2/2.5/3, Llama 3, BitNet b1.58).
    #[default]
    Gpt2,
    /// SentencePiece BPE/Unigram with `▁` prefix and `<0xHH>` byte fallback (TinyLlama, Stories).
    Llama,
}

impl TokenizerKind {
    /// Canonical lowercase string representation (`"gpt2"` or `"llama"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gpt2 => "gpt2",
            Self::Llama => "llama",
        }
    }
}

impl fmt::Display for TokenizerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Role of a message inside a chat conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    /// System prompt guiding assistant behavior.
    System,
    /// User message turn.
    User,
    /// Assistant response turn.
    Assistant,
}

impl ChatRole {
    /// Canonical lowercase role label (`"system"`, `"user"`, or `"assistant"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

impl fmt::Display for ChatRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

fn default_true() -> bool {
    true
}

fn default_one_usize() -> usize {
    1
}

/// Architectural configuration of a converted SNN LLM stored in `__inferent.arch.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmArchConfig {
    /// Transformer architecture family.
    pub architecture: LlmArchitecture,
    /// Human-readable model name.
    pub name: String,
    /// Vocabulary token count.
    pub vocab_size: usize,
    /// Residual stream hidden dimension (`d_model`).
    pub hidden_dim: usize,
    /// FFN intermediate hidden width (`d_ff`).
    pub intermediate_dim: usize,
    /// Number of transformer layers (`blk.0 .. blk.{num_layers - 1}`).
    pub num_layers: usize,
    /// Number of query attention heads.
    pub num_heads: usize,
    /// Number of key/value attention heads (for GQA/MQA/MHA).
    pub num_kv_heads: usize,
    /// Explicit per-head dimension (may differ from `hidden_dim / num_heads`, e.g., Qwen3-0.6B).
    pub head_dim: usize,
    /// Maximum model context window in tokens.
    pub context_length: usize,
    /// RoPE base frequency `theta` (e.g., `10000.0`, `100000.0`, `1000000.0`).
    pub rope_freq_base: f32,
    /// RoPE pair indexing convention (`"normal"` or `"neox"`).
    pub rope_type: RopeType,
    /// RMSNorm numerical stability epsilon (e.g., `1e-5` or `1e-6`).
    pub rms_norm_eps: f32,
    /// FFN gated activation function (`"swiglu"`, `"relu_squared"`, or `"gelu"`).
    pub ffn_activation: FfnActivation,
    /// Whether `output.weight` is tied to `token_embd.weight`.
    pub tied_embeddings: bool,
    /// Whether attention Q/K/V projections include additive bias vectors (Qwen2/2.5).
    pub has_qkv_bias: bool,
    /// Whether per-head Q and K RMSNorm weights exist (Qwen3).
    pub has_qk_norm: bool,
    /// Whether BitNet-style post-attention / post-FFN SubLN weights exist.
    pub has_sub_norm: bool,
    /// Explicitly tags offline-generated miniature synthetic test models.
    #[serde(default)]
    pub synthetic_micro_model: bool,
    /// Optional partial RoPE dimension count (`<= head_dim`; `None` means full `head_dim`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_dim: Option<usize>,
    /// Optional embedding scale factor applied after token lookup (e.g. `sqrt(hidden_dim)` for Gemma).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_scale: Option<f32>,
    /// Number of balanced-ternary 1.58-bit planes per linear projection (`1` for native ternary, `5` default for continuous GGUFs).
    #[serde(default = "default_one_usize")]
    pub ternary_planes: usize,
}

impl LlmArchConfig {
    /// Validates structural and numerical invariants of the LLM architecture.
    ///
    /// Note: intentionally does **not** require `num_heads * head_dim == hidden_dim`,
    /// because architectures such as Qwen3-0.6B legitimately use an explicit `head_dim`
    /// where `q_dim != hidden_dim`.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0
            || self.hidden_dim == 0
            || self.intermediate_dim == 0
            || self.num_layers == 0
            || self.num_heads == 0
            || self.num_kv_heads == 0
            || self.head_dim == 0
            || self.context_length == 0
        {
            return Err(InferentError::InvalidConfig(
                "LlmArchConfig dimensions, layer/head counts, vocab_size, and context_length must all be non-zero".into(),
            ));
        }
        if self.num_heads % self.num_kv_heads != 0 {
            return Err(InferentError::InvalidConfig(format!(
                "num_heads ({}) must be evenly divisible by num_kv_heads ({})",
                self.num_heads, self.num_kv_heads
            )));
        }
        if self.head_dim % 2 != 0 {
            return Err(InferentError::InvalidConfig(format!(
                "head_dim ({}) must be even for RoPE rotation",
                self.head_dim
            )));
        }
        if let Some(rdim) = self.rope_dim {
            if rdim == 0 || rdim % 2 != 0 || rdim > self.head_dim {
                return Err(InferentError::InvalidConfig(format!(
                    "rope_dim ({rdim}) must be non-zero, even, and <= head_dim ({})",
                    self.head_dim
                )));
            }
        }
        if let Some(scale) = self.embedding_scale {
            if !scale.is_finite() || scale <= 0.0 {
                return Err(InferentError::InvalidConfig(format!(
                    "embedding_scale ({scale}) must be finite and positive"
                )));
            }
        }
        if self.num_heads.checked_mul(self.head_dim).is_none()
            || self.num_kv_heads.checked_mul(self.head_dim).is_none()
        {
            return Err(InferentError::InvalidConfig(
                "attention projection dimension overflow (num_heads * head_dim)".into(),
            ));
        }
        if !self.rope_freq_base.is_finite() || self.rope_freq_base <= 0.0 {
            return Err(InferentError::InvalidConfig(format!(
                "rope_freq_base ({}) must be finite and positive",
                self.rope_freq_base
            )));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(InferentError::InvalidConfig(format!(
                "rms_norm_eps ({}) must be finite and positive",
                self.rms_norm_eps
            )));
        }
        Ok(())
    }

    /// Effective rotary dimension per attention head (`rope_dim.unwrap_or(head_dim)`).
    #[inline]
    pub const fn effective_rope_dim(&self) -> usize {
        match self.rope_dim {
            Some(d) => d,
            None => self.head_dim,
        }
    }

    /// Total query projection width (`num_heads * head_dim`).
    #[inline]
    pub const fn q_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    /// Total key/value projection width (`num_kv_heads * head_dim`).
    #[inline]
    pub const fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    /// Number of query heads sharing each KV head (`num_heads / num_kv_heads`).
    #[inline]
    pub const fn kv_group_size(&self) -> usize {
        self.num_heads / self.num_kv_heads
    }
}

/// Embedded tokenizer vocabulary and chat-template metadata stored in `__inferent.tokenizer.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenizerMetadata {
    /// Tokenizer family (`"gpt2"` or `"llama"`).
    pub model: TokenizerKind,
    /// Optional pre-tokenizer variant identifier (e.g., `"smollm"`, `"qwen2"`, `"llama3"`).
    #[serde(default)]
    pub pre_tokenizer: Option<String>,
    /// Ordered vocabulary token strings indexed by token ID.
    pub tokens: Vec<String>,
    /// BPE merge rules (`"tok_a tok_b"`) in rank order (GPT-2 BPE models).
    #[serde(default)]
    pub merges: Vec<String>,
    /// Per-token merge scores (SentencePiece models).
    #[serde(default)]
    pub scores: Vec<f32>,
    /// Per-token GGUF token types (normal, control, byte, unused, user-defined).
    #[serde(default)]
    pub token_types: Vec<i32>,
    /// Optional beginning-of-sequence token ID.
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    /// Optional end-of-sequence token ID.
    #[serde(default)]
    pub eos_token_id: Option<u32>,
    /// Optional unknown token ID.
    #[serde(default)]
    pub unk_token_id: Option<u32>,
    /// Optional padding token ID.
    #[serde(default)]
    pub pad_token_id: Option<u32>,
    /// Whether BOS token should be prepended automatically during encoding.
    #[serde(default)]
    pub add_bos_token: bool,
    /// Whether SentencePiece should prepend a leading `▁` space prefix (default `true` for Llama SPM).
    #[serde(default = "default_true")]
    pub add_space_prefix: bool,
    /// Optional chat template string extracted from GGUF metadata.
    #[serde(default)]
    pub chat_template: Option<String>,
    /// Model-specific generation stop token IDs (e.g., `<|im_end|>`, `<|eot_id|>`).
    #[serde(default)]
    pub stop_token_ids: Vec<u32>,
}

/// Authentic quantization quality and ternary weight distribution statistics.
///
/// Uses `f64` precision for aggregate error/sparsity statistics so multi-tensor
/// aggregation in [`ConversionReport`] preserves full numerical accuracy, and
/// `snr_db: Option<f32>` so zero-signal or lossless zero-error tensors serialize as
/// valid JSON `null` instead of `NaN`/`Infinity`.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct QuantStats {
    /// Count of quantized `-1` weights.
    pub neg_one: u64,
    /// Count of quantized `0` weights.
    pub zero: u64,
    /// Count of quantized `+1` weights.
    pub pos_one: u64,
    /// Total weights quantized (`neg_one + zero + pos_one`).
    pub total_weights: u64,
    /// Fraction of zero weights in `[0.0, 1.0]`.
    pub sparsity: f64,
    /// Mean squared quantization error `mean((w - w_hat)^2)` over finite weights.
    pub mse: f64,
    /// Root mean squared quantization error `sqrt(mse)`.
    pub rmse: f64,
    /// Cosine similarity between original `w` and dequantized `w_hat` in `[-1.0, 1.0]`.
    pub cosine_similarity: f64,
    /// Signal-to-noise ratio in dB (`10 * log10(||w||^2 / ||w - w_hat||^2)`), or `None`
    /// when signal energy or quantization error is zero/non-finite.
    pub snr_db: Option<f32>,
    /// Number of non-finite (`NaN`/`±Inf`) source weights clamped to `0`.
    pub non_finite_count: u64,
    /// Mean absolute per-row scale factor `gamma` across all rows.
    pub mean_abs_scale: f32,
}

/// Per-tensor summary recorded inside [`ConversionReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorConversionSummary {
    /// Canonical `.infb` tensor name.
    pub name: String,
    /// Original GGML source type name (e.g., `"Q4_K"`, `"Q8_0"`, `"I2_S"`, `"F16"`).
    pub src_ggml_type: String,
    /// Target `.infb` storage dtype.
    pub dst_dtype: DType,
    /// Logical tensor dimensions.
    pub shape: Vec<usize>,
    /// Source byte length in the input GGUF archive.
    pub src_bytes: u64,
    /// Output byte length written to the `.infb` archive.
    pub dst_bytes: u64,
    /// Whether companion `*.row_scales` (`F32`) were emitted for this tensor.
    pub per_row_scales: bool,
    /// Number of 1.58-bit ternary planes emitted for this tensor (`1` for native ternary/non-ternary).
    #[serde(default = "default_one_usize")]
    pub planes: usize,
    /// Quantization quality statistics when converted to `DType::Bit1_58`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quant_stats: Option<QuantStats>,
}

/// Complete GGUF → 1.58-bit SNN `.infb` conversion report stored in `__inferent.conversion.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversionReport {
    /// Source GGUF filename or display label.
    pub source_file: String,
    /// Source GGUF size in bytes.
    pub source_bytes: u64,
    /// Resulting `.infb` file size in bytes.
    pub output_bytes: u64,
    /// Compression ratio `source_bytes / output_bytes`.
    pub compression_ratio: f64,
    /// Total number of tensors written into the `.infb` archive.
    pub tensor_count: usize,
    /// Number of tensors quantized to `DType::Bit1_58`.
    pub quantized_tensor_count: usize,
    /// Global count of `-1` ternary weights across all quantized tensors.
    pub neg_one: u64,
    /// Global count of `0` ternary weights across all quantized tensors.
    pub zero: u64,
    /// Global count of `+1` ternary weights across all quantized tensors.
    pub pos_one: u64,
    /// Global count of all ternary weights (`neg_one + zero + pos_one`).
    pub total_ternary_weights: u64,
    /// Global weight sparsity `zero / total_ternary_weights` in `[0.0, 1.0]`.
    pub weight_sparsity: f64,
    /// Mean SNR (dB) across quantized tensors with finite SNR, if any.
    pub mean_snr_db: Option<f32>,
    /// Mean cosine similarity across quantized tensors.
    pub mean_cosine_similarity: f64,
    /// Aggregate root mean squared quantization error across quantized tensors.
    pub rmse: f64,
    /// Default LIF neuron parameters embedded into the `.infb` archive header.
    pub lif_defaults: LifConfig,
    /// Total wall-clock conversion time in milliseconds.
    #[serde(default)]
    pub elapsed_ms: u64,
    /// Non-fatal diagnostic warnings emitted during conversion.
    #[serde(default)]
    pub warnings: Vec<String>,
    /// Per-tensor conversion audit entries.
    #[serde(default)]
    pub tensors: Vec<TensorConversionSummary>,
}

/// Options controlling GGUF → 1.58-bit SNN `.infb` conversion.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ConvertOptions {
    /// Default LIF membrane decay `beta` in `(0.0, 1.0]`.
    pub lif_beta: f32,
    /// Default LIF firing threshold `v_th` (`> 0.0`).
    pub lif_threshold: f32,
    /// When `true`, quantize `token_embd.weight` to `Bit1_58`; otherwise store as `F16`.
    pub quantize_embeddings: bool,
    /// When `true`, quantize untied `output.weight` to `Bit1_58`; otherwise store as `F16`.
    pub quantize_lm_head: bool,
    /// When `true` (default), emit per-row `F32` absmean scales alongside each `Bit1_58` matrix.
    pub per_row_scales: bool,
    /// When `true` (default), align the `.infb` data section to a 4096-byte page boundary.
    pub page_aligned_data: bool,
    /// Optional explicit balanced-ternary residual plane count (`1..=6`).
    /// `None` auto-selects `1` plane for native ternary (`TQ1_0`/`TQ2_0`/`I2_S`) and synthetic
    /// micro-models, and `5` balanced-ternary planes (~28–30 dB SNR) for continuous/block-quantized GGUFs.
    pub ternary_planes: Option<u8>,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        let lif = LifConfig::default();
        Self {
            lif_beta: lif.beta,
            lif_threshold: lif.base_threshold,
            quantize_embeddings: false,
            quantize_lm_head: false,
            per_row_scales: true,
            page_aligned_data: true,
            ternary_planes: None,
        }
    }
}

impl ConvertOptions {
    /// Validates LIF and quantization conversion parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.lif_beta.is_finite() || self.lif_beta <= 0.0 || self.lif_beta > 1.0 {
            return Err(InferentError::InvalidConfig(format!(
                "ConvertOptions lif_beta ({}) must be finite and in (0.0, 1.0]",
                self.lif_beta
            )));
        }
        if !self.lif_threshold.is_finite() || self.lif_threshold <= 0.0 {
            return Err(InferentError::InvalidConfig(format!(
                "ConvertOptions lif_threshold ({}) must be finite and > 0.0",
                self.lif_threshold
            )));
        }
        if let Some(p) = self.ternary_planes {
            if !(1..=6).contains(&p) {
                return Err(InferentError::InvalidConfig(format!(
                    "ConvertOptions ternary_planes ({p}) must be in 1..=6"
                )));
            }
        }
        Ok(())
    }
}

/// Live per-tensor conversion progress event emitted to CLI and Studio SSE streams.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConvertProgress {
    /// Zero-based index of the tensor currently processed.
    pub tensor_index: usize,
    /// Total number of source tensors in the conversion job.
    pub total_tensors: usize,
    /// Name of the tensor currently processed.
    pub tensor_name: String,
    /// Source GGML type label.
    pub src_dtype: String,
    /// Destination `.infb` dtype.
    pub dst_dtype: DType,
    /// Cumulative bytes written to the output stream so far.
    pub bytes_written: u64,
    /// Overall completion fraction in `[0.0, 1.0]`.
    pub fraction: f32,
}

/// Single message turn in a chat conversation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    /// Speaker role (`system`, `user`, or `assistant`).
    pub role: ChatRole,
    /// UTF-8 message body.
    pub content: String,
}

impl ChatMessage {
    /// Creates a system prompt message.
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
        }
    }

    /// Creates a user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
        }
    }

    /// Creates an assistant message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
        }
    }
}

/// Sampling and SNN runtime parameters for a chat/text generation request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GenerationConfig {
    /// Sampling temperature (`0.0` = deterministic greedy argmax).
    pub temperature: f32,
    /// Nucleus sampling cumulative probability threshold in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Top-K candidate truncation (`0` = disabled / full vocabulary).
    pub top_k: usize,
    /// Repetition penalty applied to recently emitted tokens (`>= 1.0`).
    pub repeat_penalty: f32,
    /// Rolling token history window used by repetition penalty.
    pub repeat_last_n: usize,
    /// Maximum number of new tokens to generate (`>= 1`).
    pub max_tokens: usize,
    /// Deterministic PRNG seed for reproducible sampling.
    pub seed: u64,
    /// Optional literal stop sequences halting generation when matched.
    pub stop_sequences: Vec<String>,
    /// SNN spiking execution mode (`hybrid` or `strict`).
    pub snn_mode: SnnExecutionMode,
    /// LIF neuron dynamics configuration.
    pub lif: LifConfig,
    /// Number of discrete LIF integration timesteps per token (`>= 1`).
    pub timesteps: usize,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
            max_tokens: 256,
            seed: 42,
            stop_sequences: Vec::new(),
            snn_mode: SnnExecutionMode::Hybrid,
            lif: LifConfig::default(),
            timesteps: 1,
        }
    }
}

impl GenerationConfig {
    /// Validates sampling and LIF parameters before starting generation.
    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(InferentError::InvalidConfig(format!(
                "temperature ({}) must be finite and >= 0.0",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(InferentError::InvalidConfig(format!(
                "top_p ({}) must be finite and in (0.0, 1.0]",
                self.top_p
            )));
        }
        if !self.repeat_penalty.is_finite() || self.repeat_penalty < 1.0 {
            return Err(InferentError::InvalidConfig(format!(
                "repeat_penalty ({}) must be finite and >= 1.0",
                self.repeat_penalty
            )));
        }
        if self.max_tokens == 0 {
            return Err(InferentError::InvalidConfig(
                "max_tokens must be >= 1".into(),
            ));
        }
        if self.timesteps == 0 {
            return Err(InferentError::InvalidConfig(
                "timesteps must be >= 1".into(),
            ));
        }
        if !self.lif.beta.is_finite() || self.lif.beta <= 0.0 || self.lif.beta > 1.0 {
            return Err(InferentError::InvalidConfig(format!(
                "lif.beta ({}) must be finite and in (0.0, 1.0]",
                self.lif.beta
            )));
        }
        if !self.lif.base_threshold.is_finite() || self.lif.base_threshold <= 0.0 {
            return Err(InferentError::InvalidConfig(format!(
                "lif.base_threshold ({}) must be finite and > 0.0",
                self.lif.base_threshold
            )));
        }
        if !self.lif.adaptive_threshold_boost.is_finite()
            || self.lif.adaptive_threshold_boost < 0.0
        {
            return Err(InferentError::InvalidConfig(format!(
                "lif.adaptive_threshold_boost ({}) must be finite and >= 0.0",
                self.lif.adaptive_threshold_boost
            )));
        }
        if !self.lif.threshold_decay.is_finite()
            || self.lif.threshold_decay < 0.0
            || self.lif.threshold_decay > 1.0
        {
            return Err(InferentError::InvalidConfig(format!(
                "lif.threshold_decay ({}) must be finite and in [0.0, 1.0]",
                self.lif.threshold_decay
            )));
        }
        Ok(())
    }
}

/// Authentic per-layer SNN spiking & membrane telemetry for a single token step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerTelemetry {
    /// Zero-based transformer layer index.
    pub layer_index: usize,
    /// Number of LIF neurons that fired during this step.
    pub active_spikes: u64,
    /// Total LIF neurons in this layer.
    pub total_neurons: usize,
    /// Fraction of neurons that fired (`active_spikes / total_neurons`).
    pub spike_rate: f32,
    /// Number of skipped zero-state synaptic operations in this layer.
    pub skipped_zero_ops: u64,
    /// Total dense equivalent synaptic operations in this layer.
    pub total_synapses: u64,
    /// Effective sparsity ratio (`skipped_zero_ops / total_synapses`).
    pub sparsity_ratio: f32,
    /// Mean absolute membrane potential across neurons in this layer.
    pub mean_membrane: f32,
    /// Maximum absolute membrane potential across neurons in this layer.
    pub max_membrane: f32,
    /// Bounded sample of authentic [`SpikeEvent`]s emitted by this layer for raster visualization.
    #[serde(default)]
    pub sample_spikes: Vec<SpikeEvent>,
}

/// Real-time token + SNN telemetry event streamed during generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenStreamEvent {
    /// Generated vocabulary token ID.
    pub token_id: u32,
    /// Incrementally decoded UTF-8 text chunk for this token.
    pub text: String,
    /// Zero-based decode step index.
    pub step_index: usize,
    /// Aggregate SNN execution metrics for this token step.
    pub step_metrics: ExecutionMetrics,
    /// Aggregate spike firing rate across layers for this token step.
    pub spike_rate: f32,
    /// Running decode throughput in tokens/second.
    pub decode_tok_s: f64,
    /// Per-layer authentic spiking telemetry snapshot.
    #[serde(default)]
    pub layers: Vec<LayerTelemetry>,
}

/// Complete end-of-turn generation performance and authentic SNN telemetry summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlmGenerationMetrics {
    /// Number of input prompt tokens processed during prefill.
    pub prompt_tokens: usize,
    /// Number of generated output tokens.
    pub generated_tokens: usize,
    /// Reason generation ended (`"stop"`, `"length"`, or `"cancelled"`).
    pub finish_reason: String,
    /// Time to first token in milliseconds.
    pub ttft_ms: f64,
    /// Total prompt prefill duration in milliseconds.
    pub prefill_ms: f64,
    /// Total decode duration in milliseconds.
    pub decode_ms: f64,
    /// Prompt prefill throughput in tokens/second.
    pub prefill_tok_s: f64,
    /// Token decode throughput in tokens/second.
    pub decode_tok_s: f64,
    /// Cumulative SNN execution metrics across the entire turn.
    pub execution: ExecutionMetrics,
    /// Aggregate spike firing rate across layers and steps.
    pub spike_rate: f64,
    /// Aggregate synaptic sparsity ratio across the turn.
    pub sparsity_ratio: f64,
    /// Total zero-copy memory-mapped `.infb` archive size in bytes.
    pub mmap_bytes: usize,
    /// Allocated KV cache footprint in bytes.
    pub kv_cache_bytes: usize,
    /// Process resident set size (RSS) in bytes (0 if unavailable on platform).
    pub rss_bytes: u64,
    /// Active SIMD backend executed on the host CPU.
    pub simd_backend: SimdBackend,
    /// SNN execution mode active during this turn.
    pub snn_mode: SnnExecutionMode,
    /// Final per-layer authentic SNN telemetry summary.
    #[serde(default)]
    pub layer_telemetry: Vec<LayerTelemetry>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::INFB_TENSOR_ENTRY_SIZE;

    #[test]
    fn metadata_tensor_constants_fit_inf1_name_limit() {
        let names = [
            METADATA_ARCH_TENSOR,
            METADATA_TOKENIZER_TENSOR,
            METADATA_CONVERSION_TENSOR,
        ];
        const _: () = assert!(INFB_TENSOR_ENTRY_SIZE >= 64);
        for name in names {
            assert!(!name.is_empty());
            assert!(name.len() <= 64, "tensor name '{name}' exceeds 64B INF1 limit");
            assert!(name.starts_with(METADATA_TENSOR_PREFIX));
            assert!(!name.as_bytes().contains(&0));
        }
        assert_ne!(names[0], names[1]);
        assert_ne!(names[1], names[2]);
        assert_ne!(names[0], names[2]);
    }

    #[test]
    fn enum_serde_exact_wire_strings() {
        assert_eq!(
            serde_json::to_string(&LlmArchitecture::Llama).unwrap(),
            "\"llama\""
        );
        assert_eq!(
            serde_json::to_string(&LlmArchitecture::Qwen2).unwrap(),
            "\"qwen2\""
        );
        assert_eq!(
            serde_json::to_string(&LlmArchitecture::Qwen3).unwrap(),
            "\"qwen3\""
        );
        assert_eq!(
            serde_json::to_string(&LlmArchitecture::BitNetB1_58).unwrap(),
            "\"bitnet-b1.58\""
        );
        assert_eq!(
            LlmArchitecture::from_gguf_arch("LLAMA"),
            Some(LlmArchitecture::Llama)
        );
        assert_eq!(
            LlmArchitecture::from_gguf_arch("bitnet-25"),
            Some(LlmArchitecture::BitNetB1_58)
        );
        assert_eq!(
            LlmArchitecture::from_gguf_arch("bitnet"),
            Some(LlmArchitecture::BitNetB1_58)
        );
        assert_eq!(LlmArchitecture::from_gguf_arch("unknown"), None);
        assert_eq!(LlmArchitecture::Qwen2.default_rope_type(), RopeType::NeoX);
        assert_eq!(
            LlmArchitecture::BitNetB1_58.default_rope_type(),
            RopeType::NeoX
        );
        assert_eq!(
            LlmArchitecture::default_rope_type_for_gguf_arch("bitnet-b1.58"),
            Some(RopeType::NeoX)
        );
        assert_eq!(
            LlmArchitecture::BitNetB1_58.default_ffn_activation(),
            FfnActivation::ReluSquared
        );

        assert_eq!(serde_json::to_string(&RopeType::Normal).unwrap(), "\"normal\"");
        assert_eq!(serde_json::to_string(&RopeType::NeoX).unwrap(), "\"neox\"");
        assert_eq!(
            serde_json::to_string(&FfnActivation::SwiGlu).unwrap(),
            "\"swiglu\""
        );
        assert_eq!(
            serde_json::to_string(&FfnActivation::ReluSquared).unwrap(),
            "\"relu_squared\""
        );
        assert_eq!(
            serde_json::to_string(&SnnExecutionMode::Hybrid).unwrap(),
            "\"hybrid\""
        );
        assert_eq!(
            serde_json::to_string(&SnnExecutionMode::Strict).unwrap(),
            "\"strict\""
        );
        assert_eq!(
            serde_json::to_string(&TokenizerKind::Gpt2).unwrap(),
            "\"gpt2\""
        );
        assert_eq!(
            serde_json::to_string(&TokenizerKind::Llama).unwrap(),
            "\"llama\""
        );
        assert_eq!(
            serde_json::to_string(&ChatRole::System).unwrap(),
            "\"system\""
        );
        assert_eq!(serde_json::to_string(&ChatRole::User).unwrap(), "\"user\"");
        assert_eq!(
            serde_json::to_string(&ChatRole::Assistant).unwrap(),
            "\"assistant\""
        );
    }

    #[test]
    fn llm_arch_config_matches_project_contract_json() {
        let project_json = r#"{
          "architecture": "llama",
          "name": "SmolLM2-135M-Instruct",
          "vocab_size": 49152,
          "hidden_dim": 576,
          "intermediate_dim": 1536,
          "num_layers": 30,
          "num_heads": 9,
          "num_kv_heads": 3,
          "head_dim": 64,
          "context_length": 8192,
          "rope_freq_base": 100000.0,
          "rope_type": "normal",
          "rms_norm_eps": 1e-5,
          "ffn_activation": "swiglu",
          "tied_embeddings": true,
          "has_qkv_bias": false,
          "has_qk_norm": false,
          "has_sub_norm": false,
          "synthetic_micro_model": false
        }"#;

        let cfg: LlmArchConfig = serde_json::from_str(project_json).unwrap();
        assert_eq!(cfg.architecture, LlmArchitecture::Llama);
        assert_eq!(cfg.name, "SmolLM2-135M-Instruct");
        assert_eq!(cfg.vocab_size, 49152);
        assert_eq!(cfg.hidden_dim, 576);
        assert_eq!(cfg.intermediate_dim, 1536);
        assert_eq!(cfg.num_layers, 30);
        assert_eq!(cfg.num_heads, 9);
        assert_eq!(cfg.num_kv_heads, 3);
        assert_eq!(cfg.head_dim, 64);
        assert_eq!(cfg.context_length, 8192);
        assert_eq!(cfg.rope_freq_base, 100000.0);
        assert_eq!(cfg.rope_type, RopeType::Normal);
        assert!((cfg.rms_norm_eps - 1e-5).abs() < 1e-12);
        assert_eq!(cfg.ffn_activation, FfnActivation::SwiGlu);
        assert!(cfg.tied_embeddings);
        assert!(!cfg.has_qkv_bias);
        assert!(!cfg.has_qk_norm);
        assert!(!cfg.has_sub_norm);
        assert!(!cfg.synthetic_micro_model);
        assert_eq!(cfg.q_dim(), 576);
        assert_eq!(cfg.kv_dim(), 192);
        assert_eq!(cfg.kv_group_size(), 3);
        cfg.validate().unwrap();

        let serialized = serde_json::to_string(&cfg).unwrap();
        let roundtrip: LlmArchConfig = serde_json::from_str(&serialized).unwrap();
        assert_eq!(roundtrip, cfg);
    }

    #[test]
    fn llm_arch_config_validation_and_qwen3_explicit_head_dim() {
        let qwen3 = LlmArchConfig {
            architecture: LlmArchitecture::Qwen3,
            name: "Qwen3-0.6B".into(),
            vocab_size: 151936,
            hidden_dim: 1024,
            intermediate_dim: 3072,
            num_layers: 28,
            num_heads: 16,
            num_kv_heads: 8,
            head_dim: 128, // 16 * 128 = 2048 != hidden_dim (1024) — must be allowed!
            context_length: 40960,
            rope_freq_base: 1_000_000.0,
            rope_type: RopeType::NeoX,
            rms_norm_eps: 1e-6,
            ffn_activation: FfnActivation::SwiGlu,
            tied_embeddings: true,
            has_qkv_bias: false,
            has_qk_norm: true,
            has_sub_norm: false,
            synthetic_micro_model: false,
            rope_dim: None,
            embedding_scale: None,
            ternary_planes: 1,
        };
        qwen3.validate().unwrap();
        assert_eq!(qwen3.q_dim(), 2048);
        assert_eq!(qwen3.kv_dim(), 1024);
        assert_eq!(qwen3.kv_group_size(), 2);

        let mut bad = qwen3.clone();
        bad.vocab_size = 0;
        assert!(matches!(bad.validate(), Err(InferentError::InvalidConfig(_))));

        let mut bad_gqa = qwen3.clone();
        bad_gqa.num_heads = 9;
        bad_gqa.num_kv_heads = 4;
        assert!(matches!(
            bad_gqa.validate(),
            Err(InferentError::InvalidConfig(_))
        ));

        let mut odd_head = qwen3.clone();
        odd_head.head_dim = 63;
        assert!(matches!(
            odd_head.validate(),
            Err(InferentError::InvalidConfig(_))
        ));

        let mut bad_rope = qwen3.clone();
        bad_rope.rope_freq_base = 0.0;
        assert!(matches!(
            bad_rope.validate(),
            Err(InferentError::InvalidConfig(_))
        ));

        let mut bad_eps = qwen3;
        bad_eps.rms_norm_eps = f32::NAN;
        assert!(matches!(
            bad_eps.validate(),
            Err(InferentError::InvalidConfig(_))
        ));
    }

    #[test]
    fn tokenizer_metadata_gpt2_and_llama_roundtrip() {
        let gpt2 = TokenizerMetadata {
            model: TokenizerKind::Gpt2,
            pre_tokenizer: Some("smollm".into()),
            tokens: vec!["<|im_start|>".into(), "hello".into(), " world".into()],
            merges: vec!["h e".into(), "he llo".into()],
            scores: Vec::new(),
            token_types: vec![3, 1, 1],
            bos_token_id: Some(0),
            eos_token_id: Some(0),
            unk_token_id: None,
            pad_token_id: Some(0),
            add_bos_token: false,
            add_space_prefix: false,
            chat_template: Some("{% for m in messages %}{{ m.content }}{% endfor %}".into()),
            stop_token_ids: vec![0],
        };
        let rt: TokenizerMetadata =
            serde_json::from_str(&serde_json::to_string(&gpt2).unwrap()).unwrap();
        assert_eq!(rt, gpt2);

        // Minimal SentencePiece JSON with omitted optional fields.
        let minimal = r#"{"model":"llama","tokens":["<unk>","<s>","</s>","▁hi"],"scores":[0.0,0.0,0.0,-1.5]}"#;
        let sp: TokenizerMetadata = serde_json::from_str(minimal).unwrap();
        assert_eq!(sp.model, TokenizerKind::Llama);
        assert_eq!(sp.tokens.len(), 4);
        assert_eq!(sp.scores, vec![0.0, 0.0, 0.0, -1.5]);
        assert!(sp.merges.is_empty());
        assert!(!sp.add_bos_token);
        assert!(sp.add_space_prefix);
    }

    #[test]
    fn quant_stats_and_conversion_dtos_roundtrip() {
        let stats = QuantStats {
            neg_one: 100,
            zero: 200,
            pos_one: 100,
            total_weights: 400,
            sparsity: 0.5,
            mse: 0.0,
            rmse: 0.0,
            cosine_similarity: 1.0,
            snr_db: None,
            non_finite_count: 0,
            mean_abs_scale: 0.25,
        };
        let json = serde_json::to_string(&stats).unwrap();
        assert!(json.contains("\"snr_db\":null"));
        let stats_rt: QuantStats = serde_json::from_str(&json).unwrap();
        assert_eq!(stats_rt, stats);

        let partial_opts: ConvertOptions =
            serde_json::from_str(r#"{"quantize_embeddings": true}"#).unwrap();
        assert!(partial_opts.quantize_embeddings);
        assert!(!partial_opts.quantize_lm_head);
        assert!(partial_opts.per_row_scales);
        assert!(partial_opts.page_aligned_data);
        assert_eq!(partial_opts.ternary_planes, None);
        partial_opts.validate().unwrap();

        let bad_opts = ConvertOptions {
            lif_beta: 0.0,
            ..ConvertOptions::default()
        };
        assert!(matches!(
            bad_opts.validate(),
            Err(InferentError::InvalidConfig(_))
        ));

        let progress = ConvertProgress {
            tensor_index: 2,
            total_tensors: 10,
            tensor_name: "blk.0.attn_q.weight".into(),
            src_dtype: "Q4_K".into(),
            dst_dtype: DType::Bit1_58,
            bytes_written: 65536,
            fraction: 0.2,
        };
        let progress_rt: ConvertProgress =
            serde_json::from_str(&serde_json::to_string(&progress).unwrap()).unwrap();
        assert_eq!(progress_rt, progress);

        let report = ConversionReport {
            source_file: "model.gguf".into(),
            source_bytes: 1_000_000,
            output_bytes: 400_000,
            compression_ratio: 2.5,
            tensor_count: 12,
            quantized_tensor_count: 7,
            neg_one: 100,
            zero: 200,
            pos_one: 100,
            total_ternary_weights: 400,
            weight_sparsity: 0.5,
            mean_snr_db: Some(11.2),
            mean_cosine_similarity: 0.91,
            rmse: 0.08,
            lif_defaults: LifConfig::default(),
            elapsed_ms: 42,
            warnings: vec!["sample warning".into()],
            tensors: vec![TensorConversionSummary {
                name: "blk.0.attn_q.weight".into(),
                src_ggml_type: "Q4_K".into(),
                dst_dtype: DType::Bit1_58,
                shape: vec![64, 64],
                src_bytes: 2304,
                dst_bytes: 4096,
                per_row_scales: true,
                planes: 5,
                quant_stats: Some(stats),
            }],
        };
        let report_rt: ConversionReport =
            serde_json::from_str(&serde_json::to_string(&report).unwrap()).unwrap();
        assert_eq!(report_rt, report);
    }

    #[test]
    fn generation_config_and_telemetry_dtos_roundtrip() {
        let def = GenerationConfig::default();
        def.validate().unwrap();

        let partial: GenerationConfig =
            serde_json::from_str(r#"{"temperature": 0.0, "snn_mode": "strict"}"#).unwrap();
        assert_eq!(partial.temperature, 0.0);
        assert_eq!(partial.snn_mode, SnnExecutionMode::Strict);
        assert_eq!(partial.top_p, def.top_p);
        assert_eq!(partial.max_tokens, def.max_tokens);
        partial.validate().unwrap();

        for bad in [
            GenerationConfig {
                temperature: -0.1,
                ..def.clone()
            },
            GenerationConfig {
                temperature: f32::NAN,
                ..def.clone()
            },
            GenerationConfig {
                top_p: 0.0,
                ..def.clone()
            },
            GenerationConfig {
                top_p: 1.01,
                ..def.clone()
            },
            GenerationConfig {
                repeat_penalty: 0.9,
                ..def.clone()
            },
            GenerationConfig {
                max_tokens: 0,
                ..def.clone()
            },
            GenerationConfig {
                timesteps: 0,
                ..def.clone()
            },
            GenerationConfig {
                lif: LifConfig {
                    base_threshold: 0.0,
                    ..LifConfig::default()
                },
                ..def.clone()
            },
        ] {
            assert!(matches!(
                bad.validate(),
                Err(InferentError::InvalidConfig(_))
            ));
        }

        let msg = ChatMessage::user("hello");
        assert_eq!(msg.role, ChatRole::User);
        assert_eq!(ChatMessage::system("sys").role, ChatRole::System);
        assert_eq!(ChatMessage::assistant("ok").role, ChatRole::Assistant);

        let layer = LayerTelemetry {
            layer_index: 0,
            active_spikes: 12,
            total_neurons: 128,
            spike_rate: 12.0 / 128.0,
            skipped_zero_ops: 900,
            total_synapses: 1024,
            sparsity_ratio: 900.0 / 1024.0,
            mean_membrane: 0.21,
            max_membrane: 0.49,
            sample_spikes: vec![SpikeEvent {
                index: 3,
                polarity: 1,
                timestamp: 1,
            }],
        };
        let event = TokenStreamEvent {
            token_id: 42,
            text: "Hi".into(),
            step_index: 0,
            step_metrics: ExecutionMetrics::default(),
            spike_rate: 0.1,
            decode_tok_s: 32.5,
            layers: vec![layer.clone()],
        };
        let event_rt: TokenStreamEvent =
            serde_json::from_str(&serde_json::to_string(&event).unwrap()).unwrap();
        assert_eq!(event_rt, event);

        let metrics = LlmGenerationMetrics {
            prompt_tokens: 16,
            generated_tokens: 8,
            finish_reason: "stop".into(),
            ttft_ms: 12.3,
            prefill_ms: 10.0,
            decode_ms: 80.0,
            prefill_tok_s: 1600.0,
            decode_tok_s: 100.0,
            execution: ExecutionMetrics::default(),
            spike_rate: 0.15,
            sparsity_ratio: 0.85,
            mmap_bytes: 1_048_576,
            kv_cache_bytes: 65_536,
            rss_bytes: 2_097_152,
            simd_backend: SimdBackend::Avx2,
            snn_mode: SnnExecutionMode::Hybrid,
            layer_telemetry: vec![layer],
        };
        let metrics_rt: LlmGenerationMetrics =
            serde_json::from_str(&serde_json::to_string(&metrics).unwrap()).unwrap();
        assert_eq!(metrics_rt, metrics);
    }
}
