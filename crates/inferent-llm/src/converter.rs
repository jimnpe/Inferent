//! Zero-copy streaming GGUF v2/v3 → 1.58-bit SNN `.infb` (`INF1` v1) converter.
//!
//! Maps source GGUF weights via `memmap2`, dequantizes any of the 20 supported GGML formats
//! (or directly unpacks native ternary formats), applies absmean 1.58-bit ternary quantization
//! with per-row scales to linear projections, preserves norms/biases in `F32` and embeddings in
//! `F16` (or `Bit1_58` when opted in), and streams directly to disk via [`InfbStreamWriter`]
//! with `O(largest single tensor)` RAM.

#![forbid(unsafe_code)]

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use inferent_core::{
    ConversionReport, ConvertOptions, ConvertProgress, DType, InferentError, LifConfig,
    LlmArchConfig, LlmArchitecture, QuantStats, Result, RopeType, TensorConversionSummary,
    TensorShape, TernaryWeight, TokenizerKind, TokenizerMetadata, METADATA_ARCH_TENSOR,
    METADATA_CONVERSION_TENSOR, METADATA_TOKENIZER_TENSOR,
};
use inferent_memory::{
    checked_slice, dequantize_gguf_tensor_f32, parse_gguf_with_metadata,
    unpack_native_ternary_tensor, GgmlType, GgufMetaValue, GgufTensorInfo, InfbModelConfig,
    InfbStreamWriter, MappedWeights, ParsedGgufFull,
};
use inferent_snn::{
    pack_ternary_matrix_aligned, quantize_f32_rows_to_balanced_ternary_planes,
    quantize_f32_to_ternary,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TensorPolicy {
    F32,
    F16,
    Bit1_58 { per_row_scales: bool, planes: usize },
}

fn is_native_ternary_ggml(t: GgmlType) -> bool {
    matches!(t, GgmlType::Tq1_0 | GgmlType::Tq2_0 | GgmlType::I2S)
}

fn resolve_default_ternary_planes(
    full: &ParsedGgufFull,
    hidden_dim: usize,
    synthetic: bool,
    opts: &ConvertOptions,
) -> usize {
    if let Some(p) = opts.ternary_planes {
        return usize::from(p);
    }
    if synthetic || hidden_dim < 128 {
        return 1;
    }
    let has_any_2d = full
        .parsed
        .gguf_tensors
        .iter()
        .any(|t| t.logical_shape.rank() == 2 && t.name != "token_embd.weight" && t.name != "output.weight");
    let all_native_ternary = has_any_2d
        && full
            .parsed
            .gguf_tensors
            .iter()
            .filter(|t| t.logical_shape.rank() == 2 && t.name != "token_embd.weight" && t.name != "output.weight")
            .all(|t| is_native_ternary_ggml(t.ggml_type) || t.ggml_type == GgmlType::Q1_0);
    if all_native_ternary {
        1
    } else {
        5
    }
}

fn classify_tensor_policy(
    info: &GgufTensorInfo,
    opts: &ConvertOptions,
    default_planes: usize,
) -> TensorPolicy {
    let name = info.name.as_str();
    if name.ends_with(".bias")
        || name.ends_with("_norm.weight")
        || name == "output_norm.weight"
        || info.logical_shape.rank() == 1
    {
        return TensorPolicy::F32;
    }
    if name == "token_embd.weight" {
        return if opts.quantize_embeddings {
            TensorPolicy::Bit1_58 {
                per_row_scales: opts.per_row_scales,
                planes: 1,
            }
        } else {
            TensorPolicy::F16
        };
    }
    if name == "output.weight" {
        return if opts.quantize_lm_head {
            let planes = if opts.per_row_scales && !is_native_ternary_ggml(info.ggml_type) {
                default_planes
            } else {
                1
            };
            TensorPolicy::Bit1_58 {
                per_row_scales: opts.per_row_scales,
                planes,
            }
        } else {
            TensorPolicy::F16
        };
    }
    if info.logical_shape.rank() == 2 {
        let planes = if !opts.per_row_scales
            || (opts.ternary_planes.is_none() && is_native_ternary_ggml(info.ggml_type))
        {
            1
        } else {
            default_planes
        };
        TensorPolicy::Bit1_58 {
            per_row_scales: opts.per_row_scales,
            planes,
        }
    } else {
        TensorPolicy::F32
    }
}

fn row_scales_tensor_name(weight_name: &str) -> String {
    if let Some(prefix) = weight_name.strip_suffix(".weight") {
        format!("{prefix}.row_scales")
    } else {
        format!("{weight_name}.row_scales")
    }
}

fn plane_weight_tensor_name(weight_name: &str, plane_idx: usize) -> String {
    if plane_idx == 0 {
        weight_name.to_owned()
    } else if let Some(prefix) = weight_name.strip_suffix(".weight") {
        format!("{prefix}.plane{plane_idx}.weight")
    } else {
        format!("{weight_name}.plane{plane_idx}")
    }
}

fn plane_row_scales_tensor_name(weight_name: &str, plane_idx: usize) -> String {
    if plane_idx == 0 {
        row_scales_tensor_name(weight_name)
    } else if let Some(prefix) = weight_name.strip_suffix(".weight") {
        format!("{prefix}.plane{plane_idx}.row_scales")
    } else {
        format!("{weight_name}.plane{plane_idx}.row_scales")
    }
}

fn extract_arch_config(full: &ParsedGgufFull, opts: &ConvertOptions) -> Result<LlmArchConfig> {
    let arch_str = full
        .parsed
        .architecture
        .as_deref()
        .unwrap_or("llama");
    let architecture = LlmArchitecture::from_gguf_arch(arch_str).ok_or_else(|| {
        InferentError::InvalidFormat(format!(
            "unsupported GGUF general.architecture '{arch_str}' (supported: llama, mistral, smollm2, qwen2, qwen3, gemma, bitnet-b1.58)"
        ))
    })?;

    let name = full
        .get_str("general.name")
        .unwrap_or(arch_str)
        .to_owned();

    let emb_info = full.tensor_info("token_embd.weight").ok_or_else(|| {
        InferentError::InvalidFormat("GGUF missing required tensor 'token_embd.weight'".into())
    })?;
    let vocab_from_emb = emb_info.logical_shape.rows();
    let hidden_from_emb = emb_info.logical_shape.cols();

    let hidden_dim = full
        .get_arch_usize("embedding_length")
        .unwrap_or(hidden_from_emb);
    let num_layers = full.get_arch_usize("block_count").unwrap_or_else(|| {
        let mut max_layer = 0usize;
        let mut found = false;
        for t in &full.parsed.gguf_tensors {
            if let Some(rest) = t.name.strip_prefix("blk.") {
                if let Some((idx_str, _)) = rest.split_once('.') {
                    if let Ok(idx) = idx_str.parse::<usize>() {
                        max_layer = max_layer.max(idx);
                        found = true;
                    }
                }
            }
        }
        if found {
            max_layer + 1
        } else {
            0
        }
    });

    let intermediate_dim = full
        .get_arch_usize("feed_forward_length")
        .or_else(|| {
            full.tensor_info("blk.0.ffn_gate.weight")
                .or_else(|| full.tensor_info("blk.0.ffn_up.weight"))
                .map(|t| t.logical_shape.rows())
        })
        .unwrap_or(hidden_dim * 2);

    let num_heads = full
        .get_arch_usize("attention.head_count")
        .unwrap_or(1);
    let num_kv_heads = full
        .get_arch_usize("attention.head_count_kv")
        .unwrap_or(num_heads);

    let head_dim = full
        .get_arch_usize("attention.key_length")
        .or_else(|| {
            full.tensor_info("blk.0.attn_q.weight")
                .map(|t| t.logical_shape.rows().checked_div(num_heads).unwrap_or(0))
        })
        .unwrap_or_else(|| hidden_dim / num_heads.max(1));

    let context_length = full
        .get_arch_usize("context_length")
        .unwrap_or(2048);

    let rope_freq_base = full
        .get_arch_f32("rope.freq_base")
        .unwrap_or(match architecture {
            LlmArchitecture::Qwen2 | LlmArchitecture::Qwen3 => 1_000_000.0,
            _ => 10_000.0,
        });

    let rope_type = match full.get_arch_str("rope.scaling.type") {
        Some(s) if s.eq_ignore_ascii_case("neox") => RopeType::NeoX,
        Some(s) if s.eq_ignore_ascii_case("normal") => RopeType::Normal,
        _ => LlmArchitecture::default_rope_type_for_gguf_arch(arch_str)
            .unwrap_or_else(|| architecture.default_rope_type()),
    };

    let rms_norm_eps = full
        .get_arch_f32("attention.layer_norm_rms_epsilon")
        .unwrap_or(1e-5);

    let ffn_activation = architecture.default_ffn_activation();
    let tied_embeddings = full.tensor_info("output.weight").is_none();
    let has_qkv_bias = full.tensor_info("blk.0.attn_q.bias").is_some();
    let has_qk_norm = full.tensor_info("blk.0.attn_q_norm.weight").is_some()
        && full.tensor_info("blk.0.attn_k_norm.weight").is_some();
    let has_sub_norm = full.tensor_info("blk.0.attn_sub_norm.weight").is_some()
        || full.tensor_info("blk.0.ffn_sub_norm.weight").is_some();
    let synthetic_micro_model = full
        .get_bool("inferent.synthetic_micro_model")
        .unwrap_or(false);
    let rope_dim = full
        .get_arch_usize("rope.dimension_count")
        .filter(|&d| d > 0 && d < head_dim);
    let embedding_scale = if matches!(architecture, LlmArchitecture::Gemma) {
        Some((hidden_dim as f32).sqrt())
    } else {
        None
    };
    let ternary_planes = resolve_default_ternary_planes(full, hidden_dim, synthetic_micro_model, opts);

    let cfg = LlmArchConfig {
        architecture,
        name,
        vocab_size: vocab_from_emb,
        hidden_dim,
        intermediate_dim,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        context_length,
        rope_freq_base,
        rope_type,
        rms_norm_eps,
        ffn_activation,
        tied_embeddings,
        has_qkv_bias,
        has_qk_norm,
        has_sub_norm,
        synthetic_micro_model,
        rope_dim,
        embedding_scale,
        ternary_planes,
    };
    cfg.validate()?;
    Ok(cfg)
}

fn extract_string_array(val: Option<&GgufMetaValue>) -> Vec<String> {
    let Some(GgufMetaValue::Array { elements, .. }) = val else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(elements.len());
    for elem in elements {
        match elem {
            GgufMetaValue::String(s) => out.push(s.clone()),
            GgufMetaValue::RawString(bytes) => {
                out.push(String::from_utf8_lossy(bytes).into_owned());
            }
            _ => {}
        }
    }
    out
}

fn extract_f32_array(val: Option<&GgufMetaValue>) -> Vec<f32> {
    let Some(GgufMetaValue::Array { elements, .. }) = val else {
        return Vec::new();
    };
    elements.iter().filter_map(GgufMetaValue::as_f32).collect()
}

fn extract_i32_array(val: Option<&GgufMetaValue>) -> Vec<i32> {
    let Some(GgufMetaValue::Array { elements, .. }) = val else {
        return Vec::new();
    };
    elements
        .iter()
        .filter_map(|v| v.as_i64().map(|x| x as i32))
        .collect()
}

fn extract_tokenizer_metadata(
    full: &ParsedGgufFull,
    vocab_size: usize,
) -> Result<TokenizerMetadata> {
    let model = match full.get_str("tokenizer.ggml.model") {
        Some(s) if s.eq_ignore_ascii_case("llama") || s.eq_ignore_ascii_case("spm") => {
            TokenizerKind::Llama
        }
        _ => TokenizerKind::Gpt2,
    };
    let pre_tokenizer = full.get_str("tokenizer.ggml.pre").map(ToOwned::to_owned);
    let mut tokens = extract_string_array(full.get("tokenizer.ggml.tokens"));
    if tokens.is_empty() {
        // Synthesize deterministic placeholder tokens only if the GGUF omitted tokenizer metadata.
        tokens = (0..vocab_size).map(|i| format!("<tok_{i}>")).collect();
    }
    let merges = extract_string_array(full.get("tokenizer.ggml.merges"));
    let scores = extract_f32_array(full.get("tokenizer.ggml.scores"));
    let token_types = extract_i32_array(full.get("tokenizer.ggml.token_type"));
    let bos_token_id = full.get_u64("tokenizer.ggml.bos_token_id").map(|v| v as u32);
    let eos_token_id = full.get_u64("tokenizer.ggml.eos_token_id").map(|v| v as u32);
    let unk_token_id = full
        .get_u64("tokenizer.ggml.unknown_token_id")
        .map(|v| v as u32);
    let pad_token_id = full
        .get_u64("tokenizer.ggml.padding_token_id")
        .map(|v| v as u32);
    let add_bos_token = full
        .get_bool("tokenizer.ggml.add_bos_token")
        .unwrap_or(matches!(model, TokenizerKind::Llama));
    let add_space_prefix = full
        .get_bool("tokenizer.ggml.add_space_prefix")
        .unwrap_or(matches!(model, TokenizerKind::Llama));
    let chat_template = full
        .get_str("tokenizer.chat_template")
        .map(ToOwned::to_owned);

    let mut stop_token_ids = Vec::new();
    if let Some(eos) = eos_token_id {
        stop_token_ids.push(eos);
    }
    for (idx, tok) in tokens.iter().enumerate() {
        if matches!(
            tok.as_str(),
            "<|im_end|>"
                | "<|eot_id|>"
                | "<|end_of_text|>"
                | "<|endoftext|>"
                | "<|end|>"
                | "<end_of_turn>"
                | "<｜end▁of▁sentence｜>"
                | "</s>"
        ) {
            let id = idx as u32;
            if !stop_token_ids.contains(&id) {
                stop_token_ids.push(id);
            }
        }
    }

    Ok(TokenizerMetadata {
        model,
        pre_tokenizer,
        tokens,
        merges,
        scores,
        token_types,
        bos_token_id,
        eos_token_id,
        unk_token_id,
        pad_token_id,
        add_bos_token,
        add_space_prefix,
        chat_template,
        stop_token_ids,
    })
}

fn compute_per_tensor_quant_stats(
    weights: &[f32],
    ternary: &[inferent_core::TernaryWeight],
    gamma: f32,
) -> QuantStats {
    let mut neg_one = 0u64;
    let mut zero = 0u64;
    let mut pos_one = 0u64;
    let mut non_finite_count = 0u64;
    let mut finite_count = 0u64;
    let mut sq_err = 0.0f64;
    let mut sig_sq = 0.0f64;
    let mut rec_sq = 0.0f64;
    let mut dot = 0.0f64;

    for (&w, &tw) in weights.iter().zip(ternary.iter()) {
        let q = tw.as_i8();
        match q {
            -1 => neg_one += 1,
            0 => zero += 1,
            _ => pos_one += 1,
        }
        if !w.is_finite() {
            non_finite_count += 1;
            continue;
        }
        finite_count += 1;
        let wf = f64::from(w);
        let rf = f64::from(gamma) * f64::from(q);
        let diff = wf - rf;
        sq_err += diff * diff;
        sig_sq += wf * wf;
        rec_sq += rf * rf;
        dot += wf * rf;
    }

    let total_weights = neg_one + zero + pos_one;
    let sparsity = if total_weights > 0 {
        (zero as f64) / (total_weights as f64)
    } else {
        0.0
    };
    let mse = if finite_count > 0 {
        sq_err / (finite_count as f64)
    } else {
        0.0
    };
    let rmse = mse.sqrt();
    let cosine_similarity = if sig_sq > 0.0 && rec_sq > 0.0 {
        (dot / (sig_sq.sqrt() * rec_sq.sqrt())).clamp(-1.0, 1.0)
    } else if sig_sq == 0.0 && rec_sq == 0.0 {
        1.0
    } else {
        0.0
    };
    let snr_db = if sig_sq > 0.0 && sq_err > 0.0 {
        let db = 10.0 * (sig_sq / sq_err).log10();
        if db.is_finite() {
            Some(db as f32)
        } else {
            None
        }
    } else {
        None
    };

    QuantStats {
        neg_one,
        zero,
        pos_one,
        total_weights,
        sparsity,
        mse,
        rmse,
        cosine_similarity,
        snr_db,
        non_finite_count,
        mean_abs_scale: gamma.abs(),
    }
}

/// Converts a GGUF v2/v3 model file at `input_gguf` into a strictly aligned, zero-copy
/// 1.58-bit SNN `.infb` (`INF1` v1) archive at `output_infb`.
///
/// Streams tensor payloads directly to a temporary sibling file and atomically renames on
/// completion; if `cancel` becomes `true` or an error occurs, the temporary file is removed.
pub fn convert_gguf_to_infb(
    input_gguf: &Path,
    output_infb: &Path,
    opts: &ConvertOptions,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(ConvertProgress),
) -> Result<ConversionReport> {
    opts.validate()?;
    let started = Instant::now();

    if cancel.load(Ordering::Relaxed) {
        return Err(InferentError::InvalidConfig(
            "conversion cancelled before start".into(),
        ));
    }

    let mapped = MappedWeights::open(input_gguf)?;
    let raw_bytes = mapped.as_raw_bytes();
    let source_bytes = raw_bytes.len() as u64;
    let full = parse_gguf_with_metadata(raw_bytes)?;

    let arch = extract_arch_config(&full, opts)?;
    let tok_meta = extract_tokenizer_metadata(&full, arch.vocab_size)?;

    let arch_json = serde_json::to_vec(&arch)
        .map_err(|e| InferentError::InvalidFormat(format!("arch JSON serialize error: {e}")))?;
    let tok_json = serde_json::to_vec(&tok_meta)
        .map_err(|e| InferentError::InvalidFormat(format!("tokenizer JSON serialize error: {e}")))?;

    let mut warnings = Vec::new();
    if arch.synthetic_micro_model {
        warnings.push("Source GGUF is a synthetic offline micro-LLM for testing".into());
    }

    // Build deterministic tensor plan.
    struct PlannedItem<'a> {
        info: &'a GgufTensorInfo,
        policy: TensorPolicy,
        plane_dir_indices: Vec<(usize, Option<usize>)>,
    }

    let infb_cfg = InfbModelConfig {
        hidden_dim: arch.hidden_dim as u32,
        layer_count: arch.num_layers as u32,
        lif_beta: opts.lif_beta,
        lif_threshold: opts.lif_threshold,
        cache_aligned_rows: true,
        page_aligned_data: opts.page_aligned_data,
    };

    let mut stream = InfbStreamWriter::new(infb_cfg);
    stream.plan_u8_tensor(METADATA_ARCH_TENSOR, arch_json.len())?;
    stream.plan_u8_tensor(METADATA_TOKENIZER_TENSOR, tok_json.len())?;

    let mut items = Vec::with_capacity(full.parsed.gguf_tensors.len());
    for info in &full.parsed.gguf_tensors {
        let policy = classify_tensor_policy(info, opts, arch.ternary_planes);
        let mut plane_dir_indices = Vec::new();
        match policy {
            TensorPolicy::F32 => {
                let w_idx = stream.plan_tensor(&info.name, DType::F32, info.logical_shape, 1.0)?;
                plane_dir_indices.push((w_idx, None));
            }
            TensorPolicy::F16 => {
                let w_idx = stream.plan_tensor(&info.name, DType::F16, info.logical_shape, 1.0)?;
                plane_dir_indices.push((w_idx, None));
            }
            TensorPolicy::Bit1_58 {
                per_row_scales,
                planes,
            } => {
                let sshape = TensorShape::vector(info.logical_shape.rows())?;
                for p in 0..planes {
                    let wname = plane_weight_tensor_name(&info.name, p);
                    let w_idx =
                        stream.plan_tensor(&wname, DType::Bit1_58, info.logical_shape, 1.0)?;
                    let s_idx = if per_row_scales {
                        let sname = plane_row_scales_tensor_name(&info.name, p);
                        Some(stream.plan_tensor(sname, DType::F32, sshape, 1.0)?)
                    } else {
                        None
                    };
                    plane_dir_indices.push((w_idx, s_idx));
                }
            }
        }
        items.push(PlannedItem {
            info,
            policy,
            plane_dir_indices,
        });
    }

    // Deferred trailing conversion report JSON tensor.
    stream.plan_deferred_u8_tensor(METADATA_CONVERSION_TENSOR)?;

    if let Some(parent) = output_infb.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    static TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let tmp_seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = output_infb.with_extension(format!(
        "infb.tmp.{}.{tmp_seq}",
        std::process::id()
    ));

    let result = (|| -> Result<ConversionReport> {
        let file = File::create(&tmp_path)?;
        let mut writer = BufWriter::with_capacity(256 * 1024, file);

        stream.begin_data_section(&mut writer)?;
        stream.write_u8_tensor(&mut writer, &arch_json)?;
        stream.write_u8_tensor(&mut writer, &tok_json)?;

        let total_tensors = items.len();
        let mut tensor_summaries = Vec::with_capacity(total_tensors);
        let mut quantized_tensor_count = 0usize;
        let mut global_neg_one = 0u64;
        let mut global_zero = 0u64;
        let mut global_pos_one = 0u64;
        let mut global_sq_err_sum = 0.0f64;
        let mut global_weight_count_for_mse = 0u64;
        let mut cos_sum = 0.0f64;
        let mut snr_sum = 0.0f64;
        let mut snr_count = 0usize;

        // Reusable scratch buffer sized to largest single tensor (`O(1 tensor)` peak RAM).
        let mut f32_buf: Vec<f32> = Vec::new();

        for (idx, item) in items.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err(InferentError::InvalidConfig(
                    "conversion cancelled by user".into(),
                ));
            }

            let info = item.info;
            let num_elems = info.logical_shape.num_elements()?;
            let use_exact_native_i2s = matches!(
                item.policy,
                TensorPolicy::Bit1_58 { planes: 1, .. }
            ) && (info.ggml_type == GgmlType::I2S
                || (info.ggml_type == GgmlType::InferentBit1_58
                    && info.logical_shape.rows() == 1));

            let before_bytes = stream.bytes_written();
            let (dst_dtype, per_row_scales, planes_written, quant_stats) = if use_exact_native_i2s {
                let per_row = matches!(
                    item.policy,
                    TensorPolicy::Bit1_58 {
                        per_row_scales: true,
                        ..
                    }
                );
                let rows = info.logical_shape.rows();
                let cols = info.logical_shape.cols();
                let src_slice = checked_slice(raw_bytes, info.absolute_offset, info.byte_len)?;
                let mut unpacked =
                    unpack_native_ternary_tensor(info.ggml_type, src_slice, num_elems)?;
                let raw_scale = unpacked.scales.first().copied().unwrap_or(1.0);
                let abs_scale = if raw_scale.is_finite() {
                    raw_scale.abs()
                } else {
                    0.0
                };
                if raw_scale < 0.0 {
                    for w in &mut unpacked.weights {
                        *w = match *w {
                            TernaryWeight::PosOne => TernaryWeight::NegOne,
                            TernaryWeight::NegOne => TernaryWeight::PosOne,
                            TernaryWeight::Zero => TernaryWeight::Zero,
                        };
                    }
                }

                let mut neg_one = 0u64;
                let mut zero = 0u64;
                let mut pos_one = 0u64;
                let mut row_scales = Vec::with_capacity(rows);
                let mut scale_sum = 0.0f64;
                for row_weights in unpacked.weights.chunks_exact(cols) {
                    let mut has_nz = false;
                    for &w in row_weights {
                        match w {
                            TernaryWeight::NegOne => {
                                neg_one += 1;
                                has_nz = true;
                            }
                            TernaryWeight::Zero => {
                                zero += 1;
                            }
                            TernaryWeight::PosOne => {
                                pos_one += 1;
                                has_nz = true;
                            }
                        }
                    }
                    let rs = if has_nz { abs_scale } else { 0.0 };
                    scale_sum += f64::from(rs);
                    row_scales.push(rs);
                }

                let mean_abs_scale = if rows > 0 {
                    (scale_sum / (rows as f64)) as f32
                } else {
                    abs_scale
                };
                let total_weights = neg_one + zero + pos_one;
                let sparsity = if total_weights > 0 {
                    (zero as f64) / (total_weights as f64)
                } else {
                    0.0
                };
                let stats = QuantStats {
                    neg_one,
                    zero,
                    pos_one,
                    total_weights,
                    sparsity,
                    mse: 0.0,
                    rmse: 0.0,
                    cosine_similarity: 1.0,
                    snr_db: None,
                    non_finite_count: 0,
                    mean_abs_scale,
                };

                let (packed, _stride) =
                    pack_ternary_matrix_aligned(&unpacked.weights, rows, cols)?;
                let (w_dir_idx, s_dir_idx) = item.plane_dir_indices[0];
                stream.set_tensor_scale(w_dir_idx, mean_abs_scale)?;
                stream.write_tensor_bytes(&mut writer, &packed)?;
                if per_row {
                    debug_assert!(s_dir_idx.is_some());
                    stream.write_f32_tensor(&mut writer, &row_scales)?;
                }
                (DType::Bit1_58, per_row, 1usize, Some(stats))
            } else {
                f32_buf.resize(num_elems, 0.0);
                dequantize_gguf_tensor_f32(info, raw_bytes, &mut f32_buf)?;

                match item.policy {
                    TensorPolicy::F32 => {
                        stream.write_f32_tensor(&mut writer, &f32_buf)?;
                        (DType::F32, false, 1usize, None)
                    }
                    TensorPolicy::F16 => {
                        stream.write_f16_tensor(&mut writer, &f32_buf)?;
                        (DType::F16, false, 1usize, None)
                    }
                    TensorPolicy::Bit1_58 {
                        per_row_scales: true,
                        planes,
                    } => {
                        let rows = info.logical_shape.rows();
                        let cols = info.logical_shape.cols();
                        let (plane_payloads, stats) = quantize_f32_rows_to_balanced_ternary_planes(
                            &f32_buf, rows, cols, planes,
                        )?;
                        let mean_scale = if stats.mean_abs_scale.is_finite() {
                            stats.mean_abs_scale
                        } else {
                            1.0
                        };
                        for (p, ((packed, row_scales), &(w_dir_idx, s_dir_idx))) in plane_payloads
                            .iter()
                            .zip(item.plane_dir_indices.iter())
                            .enumerate()
                        {
                            let p_scale = if p == 0 {
                                mean_scale
                            } else {
                                let s_mean = if row_scales.is_empty() {
                                    1.0
                                } else {
                                    (row_scales.iter().map(|&x| f64::from(x.abs())).sum::<f64>()
                                        / (row_scales.len() as f64))
                                        as f32
                                };
                                if s_mean.is_finite() {
                                    s_mean
                                } else {
                                    1.0
                                }
                            };
                            stream.set_tensor_scale(w_dir_idx, p_scale)?;
                            stream.write_tensor_bytes(&mut writer, packed)?;
                            debug_assert!(s_dir_idx.is_some());
                            stream.write_f32_tensor(&mut writer, row_scales)?;
                        }
                        (DType::Bit1_58, true, planes, Some(stats))
                    }
                    TensorPolicy::Bit1_58 {
                        per_row_scales: false,
                        ..
                    } => {
                        let rows = info.logical_shape.rows();
                        let cols = info.logical_shape.cols();
                        let (ternary, gamma) = quantize_f32_to_ternary(&f32_buf);
                        let stats = compute_per_tensor_quant_stats(&f32_buf, &ternary, gamma);
                        let (packed, _stride) = pack_ternary_matrix_aligned(&ternary, rows, cols)?;
                        stream.set_tensor_scale(item.plane_dir_indices[0].0, gamma)?;
                        stream.write_tensor_bytes(&mut writer, &packed)?;
                        (DType::Bit1_58, false, 1usize, Some(stats))
                    }
                }
            };

            let dst_bytes = (stream.bytes_written().saturating_sub(before_bytes)) as u64;

            if let Some(stats) = quant_stats {
                quantized_tensor_count += 1;
                global_neg_one += stats.neg_one;
                global_zero += stats.zero;
                global_pos_one += stats.pos_one;
                let valid = (num_elems as u64).saturating_sub(stats.non_finite_count);
                global_sq_err_sum += stats.mse * (valid as f64);
                global_weight_count_for_mse += valid;
                cos_sum += stats.cosine_similarity;
                if let Some(db) = stats.snr_db {
                    snr_sum += f64::from(db);
                    snr_count += 1;
                }
            }

            tensor_summaries.push(TensorConversionSummary {
                name: info.name.clone(),
                src_ggml_type: format!("{:?}", info.ggml_type),
                dst_dtype,
                shape: info.logical_shape.dims().to_vec(),
                src_bytes: info.byte_len as u64,
                dst_bytes,
                per_row_scales,
                planes: planes_written,
                quant_stats,
            });

            on_progress(ConvertProgress {
                tensor_index: idx,
                total_tensors,
                tensor_name: info.name.clone(),
                src_dtype: format!("{:?}", info.ggml_type),
                dst_dtype,
                bytes_written: stream.bytes_written() as u64,
                fraction: ((idx + 1) as f32) / (total_tensors.max(1) as f32),
            });
        }

        let total_ternary_weights = global_neg_one + global_zero + global_pos_one;
        let weight_sparsity = if total_ternary_weights > 0 {
            (global_zero as f64) / (total_ternary_weights as f64)
        } else {
            0.0
        };
        let rmse = if global_weight_count_for_mse > 0 {
            (global_sq_err_sum / (global_weight_count_for_mse as f64)).sqrt()
        } else {
            0.0
        };
        let mean_cosine_similarity = if quantized_tensor_count > 0 {
            cos_sum / (quantized_tensor_count as f64)
        } else {
            1.0
        };
        let mean_snr_db = if snr_count > 0 {
            Some((snr_sum / (snr_count as f64)) as f32)
        } else {
            None
        };

        let lif_defaults = LifConfig {
            beta: opts.lif_beta,
            base_threshold: opts.lif_threshold,
            ..LifConfig::default()
        };

        // Estimate final size including the deferred conversion report JSON, then finalize cleanly.
        let source_file = input_gguf
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| input_gguf.display().to_string());

        let mut report = ConversionReport {
            source_file,
            source_bytes,
            output_bytes: 0,
            compression_ratio: 1.0,
            tensor_count: stream.planned_count(),
            quantized_tensor_count,
            neg_one: global_neg_one,
            zero: global_zero,
            pos_one: global_pos_one,
            total_ternary_weights,
            weight_sparsity,
            mean_snr_db,
            mean_cosine_similarity,
            rmse,
            lif_defaults,
            elapsed_ms: started.elapsed().as_millis() as u64,
            warnings,
            tensors: tensor_summaries,
        };

        // Two-pass size stabilization so embedded `output_bytes` & `compression_ratio` match
        // the real final `.infb` file size cleanly.
        let base_bytes = stream.bytes_written();
        let draft_json = serde_json::to_vec(&report)
            .map_err(|e| InferentError::InvalidFormat(format!("report JSON error: {e}")))?;
        let est_total = inferent_core::align_up(base_bytes, 64).unwrap_or(base_bytes)
            + inferent_core::align_up(draft_json.len(), 64).unwrap_or(draft_json.len());
        report.output_bytes = est_total as u64;
        report.compression_ratio = if est_total > 0 {
            (source_bytes as f64) / (est_total as f64)
        } else {
            1.0
        };
        let report_json = serde_json::to_vec(&report)
            .map_err(|e| InferentError::InvalidFormat(format!("report JSON error: {e}")))?;

        stream.write_u8_tensor(&mut writer, &report_json)?;
        let actual_total = stream.finish_with_seek(&mut writer)?;
        report.output_bytes = actual_total as u64;
        report.compression_ratio = if actual_total > 0 {
            (source_bytes as f64) / (actual_total as f64)
        } else {
            1.0
        };
        report.elapsed_ms = started.elapsed().as_millis() as u64;

        Ok(report)
    })();

    match result {
        Ok(report) => {
            fs::rename(&tmp_path, output_infb)?;
            // Strict alignment sanity check on the newly written `.infb` archive.
            let _ = MappedWeights::open_strict(output_infb)?;
            Ok(report)
        }
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            Err(err)
        }
    }
}

/// Returns whether a GGUF file uses native ternary weight types (`TQ1_0`/`TQ2_0`/`I2_S`).
pub fn is_native_ternary_type(t: GgmlType) -> bool {
    matches!(
        t,
        GgmlType::Tq1_0 | GgmlType::Tq2_0 | GgmlType::I2S | GgmlType::InferentBit1_58
    )
}
