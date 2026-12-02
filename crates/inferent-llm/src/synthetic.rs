//! Offline built-in miniature GGUF v3 LLM generator for zero-network verification.
//!
//! Synthesizes a structurally authentic, mathematically valid Llama/Qwen2/Qwen3/BitNet
//! GGUF v3 archive containing all real embeddings, norms, attention/FFN projection weights,
//! a complete GPT-2 byte-level BPE vocabulary, and a ChatML template.
//! Explicitly tagged with `inferent.synthetic_micro_model = true`.

#![forbid(unsafe_code)]

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use inferent_core::{InferentError, LlmArchitecture, Result, TensorShape};
use inferent_memory::gguf::{GGUF_TYPE_INT32, GGUF_TYPE_STRING};
use inferent_memory::{
    f32_to_f16, write_synthetic_gguf, GgmlType, GgufMetaValue, GgufTensorSpec,
    SyntheticGgufConfig, GGUF_VERSION_3,
};
use serde::{Deserialize, Serialize};

use crate::sampler::SplitMix64;

/// Configuration for synthesizing a miniature GGUF v3 model archive offline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MicroLlmConfig {
    /// Human-readable model name stored in `general.name`.
    pub name: String,
    /// Transformer architecture (`llama`, `qwen2`, `qwen3`, or `bitnet-b1.58`).
    pub architecture: LlmArchitecture,
    /// Number of transformer blocks (`>= 1`).
    pub num_layers: usize,
    /// Hidden residual dimension (must be divisible by `num_heads * 2`).
    pub hidden_dim: usize,
    /// FFN intermediate width (defaults to `hidden_dim * 2` if `0`).
    pub intermediate_dim: usize,
    /// Number of query attention heads.
    pub num_heads: usize,
    /// Number of key/value attention heads (must divide `num_heads`).
    pub num_kv_heads: usize,
    /// Vocabulary size (`>= 264` to hold special tokens + all 256 GPT-2 byte tokens).
    pub vocab_size: usize,
    /// Context window length in tokens.
    pub context_length: usize,
    /// Whether `output.weight` is tied to `token_embd.weight`.
    pub tied_embeddings: bool,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for MicroLlmConfig {
    fn default() -> Self {
        Self {
            name: "Inferent-Micro-SNN-Test".into(),
            architecture: LlmArchitecture::Llama,
            num_layers: 2,
            hidden_dim: 128,
            intermediate_dim: 256,
            num_heads: 4,
            num_kv_heads: 2,
            vocab_size: 512,
            context_length: 256,
            tied_embeddings: true,
            seed: 42,
        }
    }
}

/// Summary returned after writing a synthetic micro-LLM GGUF file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MicroLlmSummary {
    /// Path where the `.gguf` file was written.
    pub path: PathBuf,
    /// Total file size in bytes.
    pub file_bytes: usize,
    /// Architecture string written to `general.architecture`.
    pub architecture: String,
    /// Number of transformer layers.
    pub num_layers: usize,
    /// Hidden dimension.
    pub hidden_dim: usize,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Total number of tensors written into the GGUF archive.
    pub tensor_count: usize,
    /// Always `true` — explicitly marks this model as an offline synthetic micro-LLM.
    pub synthetic_micro_model: bool,
}

fn gpt2_byte_unicode_chars() -> [char; 256] {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);

    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n: u32 = 0;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut enc = ['\0'; 256];
    for (b, c_u32) in bs.into_iter().zip(cs) {
        enc[b as usize] = char::from_u32(c_u32).expect("valid unicode");
    }
    enc
}

fn build_micro_vocab(vocab_size: usize) -> (Vec<String>, Vec<i32>, Vec<String>) {
    let enc = gpt2_byte_unicode_chars();
    let sp = enc[b' ' as usize];

    let mut tokens = Vec::with_capacity(vocab_size);
    let mut types = Vec::with_capacity(vocab_size);

    // 0..4: standard special tokens.
    let specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<unk>"];
    for s in specials {
        if tokens.len() < vocab_size {
            tokens.push(s.to_owned());
            types.push(3); // CONTROL
        }
    }

    // Prioritize printable ASCII bytes first (0x20..=0x7E + '\n' + '\t') so even small
    // vocab_size=256 covers all normal English/punctuation/newlines cleanly.
    let mut ordered_bytes: Vec<u8> = Vec::with_capacity(256);
    ordered_bytes.push(b'\n');
    ordered_bytes.push(b'\t');
    ordered_bytes.extend(b' '..=b'~');
    for b in 0u8..=255u8 {
        if !ordered_bytes.contains(&b) {
            ordered_bytes.push(b);
        }
    }
    for b in ordered_bytes {
        if tokens.len() >= vocab_size {
            break;
        }
        tokens.push(enc[b as usize].to_string());
        types.push(1); // NORMAL
    }

    // Common words for readable BPE tokens when vocab_size > 260.
    let words = [
        "the", "and", "is", "to", "in", "of", "for", "on", "with", "that", "this", "it",
        "hello", "world", "inferent", "spiking", "neural", "network", "chromebook", "model",
        "fast", "zero", "copy", "bit", "snn", "ready", "local", "engine", "system", "user",
        "assistant", "hi", "ok", "yes", "no", "run", "test", "rust", "simd", "cache",
    ];
    for w in words {
        if tokens.len() >= vocab_size {
            break;
        }
        tokens.push(w.to_owned());
        types.push(1);
        if tokens.len() < vocab_size {
            tokens.push(format!("{sp}{w}"));
            types.push(1);
        }
    }

    let mut idx = 0usize;
    while tokens.len() < vocab_size {
        tokens.push(format!("tok{idx}"));
        types.push(1);
        idx += 1;
    }

    let merges = if vocab_size > 260 {
        vec![
            "h e".to_owned(),
            "i n".to_owned(),
            "t h".to_owned(),
            "th e".to_owned(),
        ]
    } else {
        Vec::new()
    };
    (tokens, types, merges)
}

fn synth_f16_matrix(rng: &mut SplitMix64, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * cols * 2);
    for _ in 0..(rows * cols) {
        // Uniform in [-1, 1] scaled for stable activations.
        let u = (rng.next_f64() * 2.0 - 1.0) as f32;
        let bits = f32_to_f16(u * scale);
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn synth_f16_emb_matrix(rng: &mut SplitMix64, rows: usize, cols: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * cols * 2);
    for r in 0..rows {
        // Keep special control-token rows (0..4: EOS/BOS/IM_START/IM_END/UNK) smaller
        // than printable text tokens so untrained micro-LLMs don't spuriously stop on step 0.
        let row_scale = if r < 4 { scale * 0.05 } else { scale };
        for _ in 0..cols {
            let u = (rng.next_f64() * 2.0 - 1.0) as f32;
            let bits = f32_to_f16(u * row_scale);
            out.extend_from_slice(&bits.to_le_bytes());
        }
    }
    out
}

fn synth_f32_vec(val: f32, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 4);
    for _ in 0..len {
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}

/// Generates a complete, valid miniature GGUF v3 LLM archive at `output_path` with zero network
/// access, ready for immediate conversion (`convert_gguf_to_infb`) and spiking inference.
pub fn generate_micro_llm_gguf(
    output_path: &Path,
    cfg: &MicroLlmConfig,
) -> Result<MicroLlmSummary> {
    if cfg.num_layers == 0 || cfg.hidden_dim == 0 || cfg.num_heads == 0 || cfg.num_kv_heads == 0 {
        return Err(InferentError::InvalidConfig(
            "MicroLlmConfig layers, hidden_dim, num_heads, and num_kv_heads must be non-zero"
                .into(),
        ));
    }
    if cfg.vocab_size < 64 {
        return Err(InferentError::InvalidConfig(format!(
            "MicroLlmConfig vocab_size ({}) must be >= 64",
            cfg.vocab_size
        )));
    }
    if cfg.num_heads % cfg.num_kv_heads != 0 {
        return Err(InferentError::InvalidConfig(format!(
            "num_heads ({}) must be divisible by num_kv_heads ({})",
            cfg.num_heads, cfg.num_kv_heads
        )));
    }
    if cfg.hidden_dim % cfg.num_heads != 0 {
        return Err(InferentError::InvalidConfig(format!(
            "hidden_dim ({}) must be divisible by num_heads ({})",
            cfg.hidden_dim, cfg.num_heads
        )));
    }
    let head_dim = cfg.hidden_dim / cfg.num_heads;
    if head_dim % 2 != 0 {
        return Err(InferentError::InvalidConfig(format!(
            "derived head_dim ({head_dim}) must be even for RoPE"
        )));
    }

    let intermediate_dim = if cfg.intermediate_dim == 0 {
        cfg.hidden_dim * 2
    } else {
        cfg.intermediate_dim
    };
    let q_dim = cfg.num_heads * head_dim;
    let kv_dim = cfg.num_kv_heads * head_dim;
    let arch = cfg.architecture.as_str();

    let (vocab_tokens, vocab_types, vocab_merges) = build_micro_vocab(cfg.vocab_size);
    let mut rng = SplitMix64::new(cfg.seed);

    let mut owned_tensors: Vec<(String, GgmlType, TensorShape, Vec<u8>)> = Vec::new();

    // Embeddings (`[vocab_size, hidden_dim]`, F16)
    let emb_scale = 0.25 / (cfg.hidden_dim as f32).sqrt().max(1.0);
    owned_tensors.push((
        "token_embd.weight".into(),
        GgmlType::F16,
        TensorShape::matrix(cfg.vocab_size, cfg.hidden_dim)?,
        synth_f16_emb_matrix(&mut rng, cfg.vocab_size, cfg.hidden_dim, emb_scale),
    ));

    // Output RMSNorm (`[hidden_dim]`, F32)
    owned_tensors.push((
        "output_norm.weight".into(),
        GgmlType::F32,
        TensorShape::vector(cfg.hidden_dim)?,
        synth_f32_vec(1.0, cfg.hidden_dim),
    ));

    if !cfg.tied_embeddings {
        owned_tensors.push((
            "output.weight".into(),
            GgmlType::F16,
            TensorShape::matrix(cfg.vocab_size, cfg.hidden_dim)?,
            synth_f16_emb_matrix(&mut rng, cfg.vocab_size, cfg.hidden_dim, emb_scale),
        ));
    }

    let proj_scale = 0.5 / (cfg.hidden_dim as f32).sqrt().max(1.0);
    let ffn_down_scale = 0.5 / (intermediate_dim as f32).sqrt().max(1.0);

    for l in 0..cfg.num_layers {
        owned_tensors.push((
            format!("blk.{l}.attn_norm.weight"),
            GgmlType::F32,
            TensorShape::vector(cfg.hidden_dim)?,
            synth_f32_vec(1.0, cfg.hidden_dim),
        ));
        owned_tensors.push((
            format!("blk.{l}.ffn_norm.weight"),
            GgmlType::F32,
            TensorShape::vector(cfg.hidden_dim)?,
            synth_f32_vec(1.0, cfg.hidden_dim),
        ));

        owned_tensors.push((
            format!("blk.{l}.attn_q.weight"),
            GgmlType::F16,
            TensorShape::matrix(q_dim, cfg.hidden_dim)?,
            synth_f16_matrix(&mut rng, q_dim, cfg.hidden_dim, proj_scale),
        ));
        owned_tensors.push((
            format!("blk.{l}.attn_k.weight"),
            GgmlType::F16,
            TensorShape::matrix(kv_dim, cfg.hidden_dim)?,
            synth_f16_matrix(&mut rng, kv_dim, cfg.hidden_dim, proj_scale),
        ));
        owned_tensors.push((
            format!("blk.{l}.attn_v.weight"),
            GgmlType::F16,
            TensorShape::matrix(kv_dim, cfg.hidden_dim)?,
            synth_f16_matrix(&mut rng, kv_dim, cfg.hidden_dim, proj_scale),
        ));
        owned_tensors.push((
            format!("blk.{l}.attn_output.weight"),
            GgmlType::F16,
            TensorShape::matrix(cfg.hidden_dim, q_dim)?,
            synth_f16_matrix(&mut rng, cfg.hidden_dim, q_dim, proj_scale),
        ));

        if cfg.architecture == LlmArchitecture::Qwen2 {
            owned_tensors.push((
                format!("blk.{l}.attn_q.bias"),
                GgmlType::F32,
                TensorShape::vector(q_dim)?,
                synth_f32_vec(0.01, q_dim),
            ));
            owned_tensors.push((
                format!("blk.{l}.attn_k.bias"),
                GgmlType::F32,
                TensorShape::vector(kv_dim)?,
                synth_f32_vec(0.0, kv_dim),
            ));
            owned_tensors.push((
                format!("blk.{l}.attn_v.bias"),
                GgmlType::F32,
                TensorShape::vector(kv_dim)?,
                synth_f32_vec(0.0, kv_dim),
            ));
        }

        if cfg.architecture == LlmArchitecture::Qwen3 {
            owned_tensors.push((
                format!("blk.{l}.attn_q_norm.weight"),
                GgmlType::F32,
                TensorShape::vector(head_dim)?,
                synth_f32_vec(1.0, head_dim),
            ));
            owned_tensors.push((
                format!("blk.{l}.attn_k_norm.weight"),
                GgmlType::F32,
                TensorShape::vector(head_dim)?,
                synth_f32_vec(1.0, head_dim),
            ));
        }

        if cfg.architecture == LlmArchitecture::BitNetB1_58 {
            owned_tensors.push((
                format!("blk.{l}.attn_sub_norm.weight"),
                GgmlType::F32,
                TensorShape::vector(q_dim)?,
                synth_f32_vec(1.0, q_dim),
            ));
            owned_tensors.push((
                format!("blk.{l}.ffn_sub_norm.weight"),
                GgmlType::F32,
                TensorShape::vector(intermediate_dim)?,
                synth_f32_vec(1.0, intermediate_dim),
            ));
        }

        if cfg.architecture == LlmArchitecture::Gemma {
            owned_tensors.push((
                format!("blk.{l}.attn_post_norm.weight"),
                GgmlType::F32,
                TensorShape::vector(cfg.hidden_dim)?,
                synth_f32_vec(1.0, cfg.hidden_dim),
            ));
            owned_tensors.push((
                format!("blk.{l}.ffn_post_norm.weight"),
                GgmlType::F32,
                TensorShape::vector(cfg.hidden_dim)?,
                synth_f32_vec(1.0, cfg.hidden_dim),
            ));
        }

        owned_tensors.push((
            format!("blk.{l}.ffn_gate.weight"),
            GgmlType::F16,
            TensorShape::matrix(intermediate_dim, cfg.hidden_dim)?,
            synth_f16_matrix(&mut rng, intermediate_dim, cfg.hidden_dim, proj_scale),
        ));
        owned_tensors.push((
            format!("blk.{l}.ffn_up.weight"),
            GgmlType::F16,
            TensorShape::matrix(intermediate_dim, cfg.hidden_dim)?,
            synth_f16_matrix(&mut rng, intermediate_dim, cfg.hidden_dim, proj_scale),
        ));
        owned_tensors.push((
            format!("blk.{l}.ffn_down.weight"),
            GgmlType::F16,
            TensorShape::matrix(cfg.hidden_dim, intermediate_dim)?,
            synth_f16_matrix(&mut rng, cfg.hidden_dim, intermediate_dim, ffn_down_scale),
        ));
    }

    let extra_metadata = vec![
        ("general.name".into(), GgufMetaValue::String(cfg.name.clone())),
        (
            format!("{arch}.context_length"),
            GgufMetaValue::Uint32(cfg.context_length as u32),
        ),
        (
            format!("{arch}.feed_forward_length"),
            GgufMetaValue::Uint32(intermediate_dim as u32),
        ),
        (
            format!("{arch}.attention.head_count"),
            GgufMetaValue::Uint32(cfg.num_heads as u32),
        ),
        (
            format!("{arch}.attention.head_count_kv"),
            GgufMetaValue::Uint32(cfg.num_kv_heads as u32),
        ),
        (
            format!("{arch}.attention.key_length"),
            GgufMetaValue::Uint32(head_dim as u32),
        ),
        (
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            GgufMetaValue::Float32(1e-5),
        ),
        (
            format!("{arch}.rope.freq_base"),
            GgufMetaValue::Float32(10000.0),
        ),
        (
            "tokenizer.ggml.model".into(),
            GgufMetaValue::String("gpt2".into()),
        ),
        (
            "tokenizer.ggml.pre".into(),
            GgufMetaValue::String("smollm".into()),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            GgufMetaValue::Array {
                elem_type: GGUF_TYPE_STRING,
                elements: vocab_tokens
                    .into_iter()
                    .map(GgufMetaValue::String)
                    .collect(),
            },
        ),
        (
            "tokenizer.ggml.token_type".into(),
            GgufMetaValue::Array {
                elem_type: GGUF_TYPE_INT32,
                elements: vocab_types.into_iter().map(GgufMetaValue::Int32).collect(),
            },
        ),
        (
            "tokenizer.ggml.merges".into(),
            GgufMetaValue::Array {
                elem_type: GGUF_TYPE_STRING,
                elements: vocab_merges
                    .into_iter()
                    .map(GgufMetaValue::String)
                    .collect(),
            },
        ),
        ("tokenizer.ggml.bos_token_id".into(), GgufMetaValue::Uint32(0)),
        ("tokenizer.ggml.eos_token_id".into(), GgufMetaValue::Uint32(2)),
        (
            "tokenizer.ggml.unknown_token_id".into(),
            GgufMetaValue::Uint32(3),
        ),
        (
            "tokenizer.ggml.add_bos_token".into(),
            GgufMetaValue::Bool(false),
        ),
        (
            "tokenizer.chat_template".into(),
            GgufMetaValue::String(
                "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n".into(),
            ),
        ),
        (
            "inferent.synthetic_micro_model".into(),
            GgufMetaValue::Bool(true),
        ),
    ];

    let specs: Vec<GgufTensorSpec<'_>> = owned_tensors
        .iter()
        .map(|(name, ty, shape, data)| GgufTensorSpec {
            name: name.as_str(),
            ggml_type: *ty,
            shape: *shape,
            data: data.as_slice(),
        })
        .collect();

    let gguf_cfg = SyntheticGgufConfig {
        version: GGUF_VERSION_3,
        alignment: Some(64),
        architecture: arch,
        hidden_dim: Some(cfg.hidden_dim as u32),
        layer_count: Some(cfg.num_layers as u32),
        extra_metadata,
    };

    let bytes = write_synthetic_gguf(&gguf_cfg, &specs)?;
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut file = File::create(output_path)?;
    file.write_all(&bytes)?;
    file.flush()?;

    Ok(MicroLlmSummary {
        path: output_path.to_path_buf(),
        file_bytes: bytes.len(),
        architecture: arch.to_owned(),
        num_layers: cfg.num_layers,
        hidden_dim: cfg.hidden_dim,
        vocab_size: cfg.vocab_size,
        tensor_count: owned_tensors.len(),
        synthetic_micro_model: true,
    })
}
