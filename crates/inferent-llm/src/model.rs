//! Zero-copy Spiking Transformer LLM execution runtime (`SnnLlmModel` & `SnnLlmSession`).
//!
//! Opens converted `.infb` (`INF1` v1) archives strictly via `MappedWeights::open_strict`,
//! executing real RMSNorm, SIMD 1.58-bit BitLinear projections (with per-row scales),
//! Normal & NeoX RoPE (explicit `head_dim`), Qwen2 QKV biases, Qwen3 QK-Norm, BitNet SubLN,
//! GQA/MHA bounded KV cache, SwiGLU / ReLU² FFN, authentic per-layer [`LifLayer`] membrane
//! dynamics & [`TemporalRingBuffer`] state in both `Hybrid` and `Strict` spiking modes,
//! token-by-token streaming, 1-token atomic cancellation, and authentic SNN telemetry.

#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use inferent_core::{
    ChatMessage, ConversionReport, DType, ExecutionMetrics, FfnActivation, GenerationConfig,
    InferentError, LayerTelemetry, LifConfig, LlmArchConfig, LlmGenerationMetrics, Result,
    SimdBackend, SnnExecutionMode, SpikeEvent, TensorSliceView, TokenStreamEvent,
    TokenizerMetadata, METADATA_ARCH_TENSOR, METADATA_CONVERSION_TENSOR,
    METADATA_TOKENIZER_TENSOR,
};
use inferent_memory::{MappedTensorSlice, MappedWeights};
use inferent_snn::{
    active_simd_backend, apply_rope_partial_inplace, dot_f16_f32, gelu_tanh, lif_gate_step,
    parallel_for_chunks_mut, pool_threads, relu_squared, rmsnorm_into, silu, softmax_inplace,
    BitLinearMultiPlane, LifLayer, TemporalRingBuffer,
};

use crate::kv_cache::KvCache;
use crate::sampler::Sampler;
use crate::tokenizer::{ChatTemplateStyle, Tokenizer};

/// Maximum authentic sample spike events emitted per layer per token for raster visualization.
const MAX_SAMPLE_SPIKES_PER_LAYER: usize = 64;

/// Maximum balanced-ternary residual planes supported per linear projection.
const MAX_TERNARY_PLANES: usize = 6;

#[derive(Debug, Clone)]
struct ProjectionIndices {
    planes: Vec<(usize, Option<usize>)>,
}

#[derive(Debug, Clone)]
struct LayerTensorIndices {
    attn_norm: usize,
    ffn_norm: usize,
    attn_q: ProjectionIndices,
    attn_k: ProjectionIndices,
    attn_v: ProjectionIndices,
    attn_output: ProjectionIndices,
    ffn_gate: ProjectionIndices,
    ffn_up: ProjectionIndices,
    ffn_down: ProjectionIndices,
    attn_q_bias: Option<usize>,
    attn_k_bias: Option<usize>,
    attn_v_bias: Option<usize>,
    attn_output_bias: Option<usize>,
    ffn_gate_bias: Option<usize>,
    ffn_up_bias: Option<usize>,
    ffn_down_bias: Option<usize>,
    attn_q_norm: Option<usize>,
    attn_k_norm: Option<usize>,
    attn_sub_norm: Option<usize>,
    ffn_sub_norm: Option<usize>,
    attn_post_norm: Option<usize>,
    ffn_post_norm: Option<usize>,
}

/// Zero-copy memory-mapped 1.58-bit SNN LLM model loaded from a frozen `INF1` v1 `.infb` archive.
#[derive(Debug)]
pub struct SnnLlmModel {
    weights: MappedWeights,
    arch: LlmArchConfig,
    tokenizer: Tokenizer,
    conversion_report: Option<ConversionReport>,
    backend: SimdBackend,
    token_embd_idx: usize,
    token_embd_scales_idx: Option<usize>,
    output_norm_idx: usize,
    output_planes: Option<ProjectionIndices>,
    output_bias_idx: Option<usize>,
    layers: Vec<LayerTensorIndices>,
}

impl SnnLlmModel {
    /// Opens an `.infb` (`INF1` v1) SNN LLM archive with strict 64-byte alignment verification.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let weights = MappedWeights::open_strict(path)?;
        Self::from_mapped_weights(weights)
    }

    /// Wraps an already-opened [`MappedWeights`] archive into a validated [`SnnLlmModel`].
    pub fn from_mapped_weights(weights: MappedWeights) -> Result<Self> {
        let arch_slice = weights.tensor(METADATA_ARCH_TENSOR)?;
        let arch: LlmArchConfig = serde_json::from_slice(arch_slice.as_u8_bytes()?).map_err(|e| {
            InferentError::InvalidFormat(format!("invalid {METADATA_ARCH_TENSOR} JSON: {e}"))
        })?;
        arch.validate()?;

        let tok_slice = weights.tensor(METADATA_TOKENIZER_TENSOR)?;
        let tok_meta: TokenizerMetadata =
            serde_json::from_slice(tok_slice.as_u8_bytes()?).map_err(|e| {
                InferentError::InvalidFormat(format!(
                    "invalid {METADATA_TOKENIZER_TENSOR} JSON: {e}"
                ))
            })?;
        let tokenizer = Tokenizer::from_metadata(&tok_meta)?;

        let conversion_report = match weights.tensor(METADATA_CONVERSION_TENSOR) {
            Ok(slice) => serde_json::from_slice(slice.as_u8_bytes()?).ok(),
            Err(_) => None,
        };

        let find_req = |name: &str| -> Result<usize> {
            weights
                .descriptors()
                .iter()
                .position(|d| d.name == name)
                .ok_or_else(|| InferentError::TensorNotFound(name.to_owned()))
        };
        let find_opt = |name: &str| -> Option<usize> {
            weights.descriptors().iter().position(|d| d.name == name)
        };
        let find_proj = |prefix: &str| -> Result<ProjectionIndices> {
            let mut planes = Vec::with_capacity(MAX_TERNARY_PLANES);
            let w0 = find_req(&format!("{prefix}.weight"))?;
            let s0 = find_opt(&format!("{prefix}.row_scales"));
            planes.push((w0, s0));
            for p in 1..MAX_TERNARY_PLANES {
                if let Some(wp) = find_opt(&format!("{prefix}.plane{p}.weight")) {
                    let sp = find_opt(&format!("{prefix}.plane{p}.row_scales"));
                    planes.push((wp, sp));
                } else {
                    break;
                }
            }
            Ok(ProjectionIndices { planes })
        };

        let token_embd_idx = find_req("token_embd.weight")?;
        let token_embd_scales_idx = find_opt("token_embd.row_scales");
        let output_norm_idx = find_req("output_norm.weight")?;
        let output_planes = if arch.tied_embeddings {
            None
        } else {
            Some(find_proj("output")?)
        };
        let output_bias_idx = find_opt("output.bias");

        let mut layers = Vec::with_capacity(arch.num_layers);
        for i in 0..arch.num_layers {
            layers.push(LayerTensorIndices {
                attn_norm: find_req(&format!("blk.{i}.attn_norm.weight"))?,
                ffn_norm: find_req(&format!("blk.{i}.ffn_norm.weight"))?,
                attn_q: find_proj(&format!("blk.{i}.attn_q"))?,
                attn_k: find_proj(&format!("blk.{i}.attn_k"))?,
                attn_v: find_proj(&format!("blk.{i}.attn_v"))?,
                attn_output: find_proj(&format!("blk.{i}.attn_output"))?,
                ffn_gate: find_proj(&format!("blk.{i}.ffn_gate"))?,
                ffn_up: find_proj(&format!("blk.{i}.ffn_up"))?,
                ffn_down: find_proj(&format!("blk.{i}.ffn_down"))?,
                attn_q_bias: find_opt(&format!("blk.{i}.attn_q.bias")),
                attn_k_bias: find_opt(&format!("blk.{i}.attn_k.bias")),
                attn_v_bias: find_opt(&format!("blk.{i}.attn_v.bias")),
                attn_output_bias: find_opt(&format!("blk.{i}.attn_output.bias")),
                ffn_gate_bias: find_opt(&format!("blk.{i}.ffn_gate.bias")),
                ffn_up_bias: find_opt(&format!("blk.{i}.ffn_up.bias")),
                ffn_down_bias: find_opt(&format!("blk.{i}.ffn_down.bias")),
                attn_q_norm: find_opt(&format!("blk.{i}.attn_q_norm.weight")),
                attn_k_norm: find_opt(&format!("blk.{i}.attn_k_norm.weight")),
                attn_sub_norm: find_opt(&format!("blk.{i}.attn_sub_norm.weight")),
                ffn_sub_norm: find_opt(&format!("blk.{i}.ffn_sub_norm.weight")),
                attn_post_norm: find_opt(&format!("blk.{i}.attn_post_norm.weight"))
                    .or_else(|| find_opt(&format!("blk.{i}.post_attention_norm.weight"))),
                ffn_post_norm: find_opt(&format!("blk.{i}.ffn_post_norm.weight"))
                    .or_else(|| find_opt(&format!("blk.{i}.post_ffw_norm.weight"))),
            });
        }

        Ok(Self {
            weights,
            arch,
            tokenizer,
            conversion_report,
            backend: active_simd_backend(),
            token_embd_idx,
            token_embd_scales_idx,
            output_norm_idx,
            output_planes,
            output_bias_idx,
            layers,
        })
    }

    /// Parsed LLM architecture configuration.
    #[inline]
    pub fn arch(&self) -> &LlmArchConfig {
        &self.arch
    }

    /// Embedded tokenizer.
    #[inline]
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Embedded conversion quality report if present in the `.infb` archive.
    #[inline]
    pub fn conversion_report(&self) -> Option<&ConversionReport> {
        self.conversion_report.as_ref()
    }

    /// Underlying zero-copy mapped weights archive.
    #[inline]
    pub fn mapped_weights(&self) -> &MappedWeights {
        &self.weights
    }

    /// Active runtime SIMD backend.
    #[inline]
    pub fn simd_backend(&self) -> SimdBackend {
        self.backend
    }

    /// Total mapped `.infb` archive size in bytes.
    #[inline]
    pub fn mmap_bytes(&self) -> usize {
        self.weights.file_len()
    }

    /// Creates a new stateful inference session with bounded KV cache and per-layer LIF neurons.
    pub fn new_session(
        &self,
        max_context: usize,
        lif: LifConfig,
        mode: SnnExecutionMode,
    ) -> Result<SnnLlmSession<'_>> {
        let effective_ctx = max_context.clamp(2, self.arch.context_length.max(2));
        let kv_cache = KvCache::new(self.arch.num_layers, effective_ctx, self.arch.kv_dim())?;
        let mut lif_layers = Vec::with_capacity(self.arch.num_layers);
        for _ in 0..self.arch.num_layers {
            lif_layers.push(LifLayer::new(self.arch.intermediate_dim, lif)?);
        }
        let temporal_buffer = TemporalRingBuffer::new(16, self.arch.intermediate_dim)?;

        Ok(SnnLlmSession {
            model: self,
            kv_cache,
            lif_layers,
            temporal_buffer,
            lif_config: lif,
            mode,
            x: vec![0.0; self.arch.hidden_dim],
            xb: vec![0.0; self.arch.hidden_dim],
            xb2: vec![0.0; self.arch.hidden_dim],
            q: vec![0.0; self.arch.q_dim()],
            k: vec![0.0; self.arch.kv_dim()],
            v: vec![0.0; self.arch.kv_dim()],
            att_out: vec![0.0; self.arch.q_dim()],
            att_scores: vec![0.0; effective_ctx],
            gate: vec![0.0; self.arch.intermediate_dim],
            up: vec![0.0; self.arch.intermediate_dim],
            ffn_hidden: vec![0.0; self.arch.intermediate_dim],
            logits: vec![0.0; self.arch.vocab_size],
            spikes_scratch: Vec::with_capacity(self.arch.intermediate_dim),
            membrane_scratch: vec![0.0; self.arch.intermediate_dim],
            timestep_counter: 0,
        })
    }

    #[inline]
    fn slice_at(&self, idx: usize) -> Result<MappedTensorSlice<'_>> {
        self.weights.tensor_by_index(idx)
    }

    #[inline]
    fn opt_f32_slice(&self, idx: Option<usize>) -> Result<Option<&[f32]>> {
        match idx {
            Some(i) => Ok(Some(self.weights.tensor_by_index(i)?.as_f32_slice()?)),
            None => Ok(None),
        }
    }

    fn build_multi_plane(&self, proj: &ProjectionIndices) -> Result<BitLinearMultiPlane<'_>> {
        let mut planes = Vec::with_capacity(proj.planes.len());
        for &(w_idx, s_idx) in &proj.planes {
            let slice = self.slice_at(w_idx)?;
            let scales = self.opt_f32_slice(s_idx)?;
            planes.push((slice, scales));
        }
        BitLinearMultiPlane::with_backend(planes, self.backend)
    }

    fn lookup_embedding(&self, token_id: u32, dst: &mut [f32]) -> Result<()> {
        let row = token_id as usize;
        let emb = self.slice_at(self.token_embd_idx)?;
        match emb.dtype() {
            DType::F16 => emb.read_f16_row_into(row, dst)?,
            DType::F32 => {
                let src = emb.row_f32_slice(row)?;
                dst.copy_from_slice(src);
            }
            DType::Bit1_58 => {
                let packed = emb.row_packed_bytes(row)?;
                let trits = inferent_snn::unpack_ternary_row_lossy(packed, dst.len())?;
                let scale = match self.opt_f32_slice(self.token_embd_scales_idx)? {
                    Some(scales) => scales.get(row).copied().unwrap_or(emb.scale()),
                    None => emb.scale(),
                };
                for (out, &t) in dst.iter_mut().zip(trits.iter()) {
                    *out = f32::from(t) * scale;
                }
            }
            other => {
                return Err(InferentError::DTypeMismatch {
                    expected: "F16, F32, or Bit1_58",
                    found: other.name(),
                });
            }
        }
        if let Some(emb_scale) = self.arch.embedding_scale {
            for v in dst.iter_mut() {
                *v *= emb_scale;
            }
        }
        Ok(())
    }

    fn project_lm_head(&self, hidden: &[f32], logits: &mut [f32]) -> Result<ExecutionMetrics> {
        let base_idx = match &self.output_planes {
            Some(proj) => proj.planes[0].0,
            None => self.token_embd_idx,
        };
        let slice = self.slice_at(base_idx)?;
        let vocab = slice.shape().rows();
        if logits.len() != vocab {
            return Err(InferentError::DimensionMismatch(format!(
                "LM head logits len {} != vocab_size {vocab}",
                logits.len()
            )));
        }

        let metrics = match slice.dtype() {
            DType::Bit1_58 => {
                let layer = if let Some(proj) = &self.output_planes {
                    self.build_multi_plane(proj)?
                } else {
                    let scales = self.opt_f32_slice(self.token_embd_scales_idx)?;
                    BitLinearMultiPlane::with_backend(vec![(slice, scales)], self.backend)?
                };
                layer.forward_dense(hidden, logits)?
            }
            DType::F16 => {
                let threads = pool_threads();
                if threads <= 1 || vocab < 512 {
                    for (r, slot) in logits.iter_mut().enumerate() {
                        let row_bytes = slice.row_packed_bytes(r)?;
                        *slot = dot_f16_f32(row_bytes, hidden)?;
                    }
                } else {
                    let chunk_rows = vocab.div_ceil(threads * 2).max(64);
                    let row_stride = slice.row_stride_bytes();
                    let raw = slice.as_bytes();
                    let row_bytes_len = hidden.len() * 2;
                    parallel_for_chunks_mut(logits, chunk_rows, |start_row, out_chunk| {
                        for (local_r, slot) in out_chunk.iter_mut().enumerate() {
                            let off = (start_row + local_r) * row_stride;
                            let row_bytes = &raw[off..off + row_bytes_len];
                            *slot = dot_f16_f32(row_bytes, hidden).unwrap_or(0.0);
                        }
                    });
                }
                ExecutionMetrics {
                    total_synapses: (vocab as u64) * (hidden.len() as u64),
                    active_spikes: 0,
                    skipped_zero_ops: 0,
                    ternary_add_subs: 0,
                    backend_id: self.backend as u32,
                }
            }
            DType::F32 => {
                let threads = pool_threads();
                if threads <= 1 || vocab < 512 {
                    for (r, slot) in logits.iter_mut().enumerate() {
                        let row = slice.row_f32_slice(r)?;
                        let mut acc = 0.0f32;
                        for (&w, &x) in row.iter().zip(hidden.iter()) {
                            acc += w * x;
                        }
                        *slot = acc;
                    }
                } else {
                    let chunk_rows = vocab.div_ceil(threads * 2).max(64);
                    parallel_for_chunks_mut(logits, chunk_rows, |start_row, out_chunk| {
                        for (local_r, slot) in out_chunk.iter_mut().enumerate() {
                            if let Ok(row) = slice.row_f32_slice(start_row + local_r) {
                                let mut acc = 0.0f32;
                                for (&w, &x) in row.iter().zip(hidden.iter()) {
                                    acc += w * x;
                                }
                                *slot = acc;
                            }
                        }
                    });
                }
                ExecutionMetrics {
                    total_synapses: (vocab as u64) * (hidden.len() as u64),
                    active_spikes: 0,
                    skipped_zero_ops: 0,
                    ternary_add_subs: 0,
                    backend_id: self.backend as u32,
                }
            }
            other => {
                return Err(InferentError::DTypeMismatch {
                    expected: "F16, F32, or Bit1_58",
                    found: other.name(),
                });
            }
        };

        if let Some(bias) = self.opt_f32_slice(self.output_bias_idx)? {
            add_inplace(logits, bias);
        }
        Ok(metrics)
    }
}

/// Stateful per-conversation inference session borrowing [`SnnLlmModel`] zero-copy.
#[derive(Debug)]
pub struct SnnLlmSession<'a> {
    model: &'a SnnLlmModel,
    kv_cache: KvCache,
    lif_layers: Vec<LifLayer>,
    temporal_buffer: TemporalRingBuffer,
    lif_config: LifConfig,
    mode: SnnExecutionMode,
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att_out: Vec<f32>,
    att_scores: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    ffn_hidden: Vec<f32>,
    logits: Vec<f32>,
    spikes_scratch: Vec<SpikeEvent>,
    membrane_scratch: Vec<f32>,
    timestep_counter: u32,
}

impl<'a> SnnLlmSession<'a> {
    /// Resets KV cache, all per-layer LIF membrane states, and temporal ring buffer.
    pub fn reset(&mut self) {
        self.kv_cache.clear();
        for lif in &mut self.lif_layers {
            lif.reset();
        }
        self.temporal_buffer.reset();
        self.timestep_counter = 0;
    }

    /// Updates LIF parameters and execution mode, rebuilding LIF layers if config changed.
    pub fn configure_snn(&mut self, lif: LifConfig, mode: SnnExecutionMode) -> Result<()> {
        self.mode = mode;
        if self.lif_config != lif {
            let mut new_lifs = Vec::with_capacity(self.lif_layers.len());
            for _ in 0..self.lif_layers.len() {
                new_lifs.push(LifLayer::new(self.model.arch.intermediate_dim, lif)?);
            }
            self.lif_layers = new_lifs;
            self.lif_config = lif;
        }
        Ok(())
    }

    /// Allocated KV cache footprint in bytes.
    #[inline]
    pub fn kv_cache_bytes(&self) -> usize {
        self.kv_cache.memory_bytes()
    }

    /// Executes a single genuine spiking transformer forward pass for `token_id` at sequence
    /// position `pos`, updating `self.logits` and returning authentic step & per-layer telemetry.
    pub fn forward_token(
        &mut self,
        token_id: u32,
        pos: usize,
        lif_timesteps: usize,
    ) -> Result<(ExecutionMetrics, Vec<LayerTelemetry>)> {
        let arch = &self.model.arch;
        if (token_id as usize) >= arch.vocab_size {
            return Err(InferentError::OutOfBounds {
                offset: token_id as usize,
                end: (token_id as usize) + 1,
                available: arch.vocab_size,
            });
        }

        self.model.lookup_embedding(token_id, &mut self.x)?;

        let mut step_metrics = ExecutionMetrics {
            backend_id: self.model.backend as u32,
            ..ExecutionMetrics::default()
        };
        let mut layer_telemetry = Vec::with_capacity(arch.num_layers);
        let head_dim = arch.head_dim;
        let kv_group_size = arch.kv_group_size();
        let inv_sqrt_head = 1.0f32 / (head_dim as f32).sqrt();
        let num_t = lif_timesteps.max(1);

        for l in 0..arch.num_layers {
            let lt = &self.model.layers[l];
            let mut layer_synapses = 0u64;
            let mut layer_skipped = 0u64;

            // 1. Pre-attention RMSNorm.
            let attn_norm = self.model.slice_at(lt.attn_norm)?.as_f32_slice()?;
            rmsnorm_into(&self.x, attn_norm, arch.rms_norm_eps, &mut self.xb)?;

            // 2. 1.58-bit SIMD BitLinear Q, K, V projections (1..=6 balanced-ternary planes).
            let m_q = project_bitlinear(self.model, &lt.attn_q, &self.xb, &mut self.q)?;
            let m_k = project_bitlinear(self.model, &lt.attn_k, &self.xb, &mut self.k)?;
            let m_v = project_bitlinear(self.model, &lt.attn_v, &self.xb, &mut self.v)?;
            for m in [m_q, m_k, m_v] {
                accumulate_exec(&mut step_metrics, m);
                layer_synapses += m.total_synapses;
                layer_skipped += m.skipped_zero_ops;
            }

            // Optional QKV biases.
            if let Some(bias) = self.model.opt_f32_slice(lt.attn_q_bias)? {
                add_inplace(&mut self.q, bias);
            }
            if let Some(bias) = self.model.opt_f32_slice(lt.attn_k_bias)? {
                add_inplace(&mut self.k, bias);
            }
            if let Some(bias) = self.model.opt_f32_slice(lt.attn_v_bias)? {
                add_inplace(&mut self.v, bias);
            }

            // Optional Qwen3 per-head QK-Norm.
            if let (Some(qn), Some(kn)) = (
                self.model.opt_f32_slice(lt.attn_q_norm)?,
                self.model.opt_f32_slice(lt.attn_k_norm)?,
            ) {
                let mut tmp = vec![0.0f32; head_dim];
                for head in self.q.chunks_exact_mut(head_dim) {
                    rmsnorm_into(head, qn, arch.rms_norm_eps, &mut tmp)?;
                    head.copy_from_slice(&tmp);
                }
                for head in self.k.chunks_exact_mut(head_dim) {
                    rmsnorm_into(head, kn, arch.rms_norm_eps, &mut tmp)?;
                    head.copy_from_slice(&tmp);
                }
            }

            // 3. Normal / NeoX RoPE with explicit `head_dim` and optional partial `rope_dim`.
            let rope_dim = arch.effective_rope_dim();
            apply_rope_partial_inplace(
                &mut self.q,
                pos,
                head_dim,
                rope_dim,
                arch.rope_freq_base,
                arch.rope_type,
            )?;
            apply_rope_partial_inplace(
                &mut self.k,
                pos,
                head_dim,
                rope_dim,
                arch.rope_freq_base,
                arch.rope_type,
            )?;

            // 4. Write K/V into bounded KV cache and compute Causal GQA/MHA attention.
            self.kv_cache.write(l, pos, &self.k, &self.v)?;
            self.att_out.fill(0.0);
            let seq_len = pos + 1;

            for h in 0..arch.num_heads {
                let kv_h = h / kv_group_size;
                let q_head = &self.q[h * head_dim..(h + 1) * head_dim];
                let scores = &mut self.att_scores[..seq_len];

                for (t, score_slot) in scores.iter_mut().enumerate() {
                    let k_t = self.kv_cache.key_at(l, t)?;
                    let k_head = &k_t[kv_h * head_dim..(kv_h + 1) * head_dim];
                    let mut dot = 0.0f64;
                    for (&qv, &kv) in q_head.iter().zip(k_head.iter()) {
                        dot += f64::from(qv) * f64::from(kv);
                    }
                    *score_slot = (dot as f32) * inv_sqrt_head;
                }

                softmax_inplace(scores)?;

                let out_head = &mut self.att_out[h * head_dim..(h + 1) * head_dim];
                for (t, &weight) in scores.iter().enumerate() {
                    if weight == 0.0 {
                        continue;
                    }
                    let v_t = self.kv_cache.value_at(l, t)?;
                    let v_head = &v_t[kv_h * head_dim..(kv_h + 1) * head_dim];
                    for (o, &vv) in out_head.iter_mut().zip(v_head.iter()) {
                        *o += weight * vv;
                    }
                }
            }

            // Optional BitNet post-attention SubLN.
            if let Some(sub_norm) = self.model.opt_f32_slice(lt.attn_sub_norm)? {
                let mut normed = vec![0.0f32; self.att_out.len()];
                rmsnorm_into(&self.att_out, sub_norm, arch.rms_norm_eps, &mut normed)?;
                self.att_out.copy_from_slice(&normed);
            }

            // 5. Output projection + optional bias + optional Gemma 2/3 post-attention RMSNorm + residual.
            let m_o = project_bitlinear(self.model, &lt.attn_output, &self.att_out, &mut self.xb2)?;
            accumulate_exec(&mut step_metrics, m_o);
            layer_synapses += m_o.total_synapses;
            layer_skipped += m_o.skipped_zero_ops;
            if let Some(bias) = self.model.opt_f32_slice(lt.attn_output_bias)? {
                add_inplace(&mut self.xb2, bias);
            }
            if let Some(post_norm) = self.model.opt_f32_slice(lt.attn_post_norm)? {
                let mut normed = vec![0.0f32; self.xb2.len()];
                rmsnorm_into(&self.xb2, post_norm, arch.rms_norm_eps, &mut normed)?;
                self.xb2.copy_from_slice(&normed);
            }
            add_inplace(&mut self.x, &self.xb2);

            // 6. Pre-FFN RMSNorm + 1.58-bit SIMD gate & up projections.
            let ffn_norm = self.model.slice_at(lt.ffn_norm)?.as_f32_slice()?;
            rmsnorm_into(&self.x, ffn_norm, arch.rms_norm_eps, &mut self.xb)?;

            let m_gate = project_bitlinear(self.model, &lt.ffn_gate, &self.xb, &mut self.gate)?;
            let m_up = project_bitlinear(self.model, &lt.ffn_up, &self.xb, &mut self.up)?;
            for m in [m_gate, m_up] {
                accumulate_exec(&mut step_metrics, m);
                layer_synapses += m.total_synapses;
                layer_skipped += m.skipped_zero_ops;
            }
            if let Some(bias) = self.model.opt_f32_slice(lt.ffn_gate_bias)? {
                add_inplace(&mut self.gate, bias);
            }
            if let Some(bias) = self.model.opt_f32_slice(lt.ffn_up_bias)? {
                add_inplace(&mut self.up, bias);
            }

            // Gated FFN nonlinearity (SwiGLU, BitNet ReLU², or Gemma GeGLU).
            match arch.ffn_activation {
                FfnActivation::SwiGlu => {
                    for ((dst, &g), &u) in self
                        .ffn_hidden
                        .iter_mut()
                        .zip(self.gate.iter())
                        .zip(self.up.iter())
                    {
                        *dst = silu(g) * u;
                    }
                }
                FfnActivation::ReluSquared => {
                    for ((dst, &g), &u) in self
                        .ffn_hidden
                        .iter_mut()
                        .zip(self.gate.iter())
                        .zip(self.up.iter())
                    {
                        *dst = relu_squared(g) * u;
                    }
                }
                FfnActivation::Gelu => {
                    for ((dst, &g), &u) in self
                        .ffn_hidden
                        .iter_mut()
                        .zip(self.gate.iter())
                        .zip(self.up.iter())
                    {
                        *dst = gelu_tanh(g) * u;
                    }
                }
            }

            // 7. Scale-invariant per-token LIF membrane integration & spike gating.
            // Reset per-layer membrane for this token position so unrelated prior tokens
            // never bleed membrane potential into subsequent tokens, while preserving
            // authentic intra-token LIF integration across `num_t` sub-steps and monotonic
            // sensitivity to `lif_config.base_threshold` across all model scales.
            let ffn_rms = {
                let mut sq = 0.0f64;
                for &v in &self.ffn_hidden {
                    sq += f64::from(v) * f64::from(v);
                }
                if self.ffn_hidden.is_empty() {
                    0.0f32
                } else {
                    (sq / (self.ffn_hidden.len() as f64)).sqrt() as f32
                }
            };
            let eff_vth = (self.lif_config.base_threshold * ffn_rms).max(1e-7);
            let eff_boost = if num_t > 1 {
                self.lif_config.adaptive_threshold_boost * ffn_rms
            } else {
                0.0
            };
            let eff_lif = LifConfig {
                base_threshold: eff_vth,
                adaptive_threshold_boost: eff_boost,
                ..self.lif_config
            };
            self.lif_layers[l].reset_with_config(eff_lif)?;

            let mut active_spikes_layer = 0u64;
            if num_t <= 1 {
                let ts = self.timestep_counter;
                let lif_m = lif_gate_step(
                    &mut self.lif_layers[l],
                    &mut self.ffn_hidden,
                    ts,
                    &mut self.spikes_scratch,
                    self.mode,
                )?;
                active_spikes_layer += lif_m.active_spikes;
            } else {
                let orig = self.ffn_hidden.clone();
                let mut acc_hidden = vec![0.0f32; orig.len()];
                let mut union_spikes: Vec<Option<SpikeEvent>> = vec![None; orig.len()];
                for sub_t in 0..num_t {
                    self.ffn_hidden.copy_from_slice(&orig);
                    let ts = self.timestep_counter.wrapping_add(sub_t as u32);
                    let lif_m = lif_gate_step(
                        &mut self.lif_layers[l],
                        &mut self.ffn_hidden,
                        ts,
                        &mut self.spikes_scratch,
                        self.mode,
                    )?;
                    active_spikes_layer += lif_m.active_spikes;
                    for (acc, &val) in acc_hidden.iter_mut().zip(self.ffn_hidden.iter()) {
                        *acc += val;
                    }
                    for &ev in &self.spikes_scratch {
                        let idx = ev.index as usize;
                        if idx < union_spikes.len() {
                            union_spikes[idx] = Some(ev);
                        }
                    }
                }
                let inv_t = 1.0f32 / (num_t as f32);
                for (dst, &acc) in self.ffn_hidden.iter_mut().zip(acc_hidden.iter()) {
                    *dst = acc * inv_t;
                }
                self.spikes_scratch.clear();
                self.spikes_scratch.extend(union_spikes.into_iter().flatten());
            }
            step_metrics.active_spikes = step_metrics
                .active_spikes
                .saturating_add(active_spikes_layer);

            if l == arch.num_layers - 1 {
                let _ = self
                    .temporal_buffer
                    .push_frame(self.timestep_counter, &self.spikes_scratch);
            }

            // Optional BitNet FFN SubLN before down projection (only in Hybrid mode).
            if matches!(self.mode, SnnExecutionMode::Hybrid) {
                if let Some(sub_norm) = self.model.opt_f32_slice(lt.ffn_sub_norm)? {
                    let mut normed = vec![0.0f32; self.ffn_hidden.len()];
                    rmsnorm_into(&self.ffn_hidden, sub_norm, arch.rms_norm_eps, &mut normed)?;
                    self.ffn_hidden.copy_from_slice(&normed);
                }
            }

            // 8. Event-driven 1.58-bit FFN down projection + optional bias + optional Gemma 2/3 post-FFN RMSNorm + residual.
            let down_layer = self.model.build_multi_plane(&lt.ffn_down)?;
            let m_down = match self.mode {
                SnnExecutionMode::Strict => {
                    down_layer.forward_spikes(&self.spikes_scratch, &mut self.xb2)?
                }
                SnnExecutionMode::Hybrid => {
                    // Track exact silent channels gated to 0.0 by authentic LIF membrane dynamics.
                    let silent_channels = self
                        .ffn_hidden
                        .len()
                        .saturating_sub(self.spikes_scratch.len());
                    let num_planes = down_layer.num_planes() as u64;
                    let mut m = if self.spikes_scratch.is_empty() {
                        self.xb2.fill(0.0);
                        let tot = (down_layer.rows() as u64)
                            * (down_layer.cols() as u64)
                            * num_planes;
                        ExecutionMetrics {
                            total_synapses: tot,
                            active_spikes: 0,
                            skipped_zero_ops: tot,
                            ternary_add_subs: 0,
                            backend_id: self.model.backend as u32,
                        }
                    } else {
                        down_layer.forward_dense(&self.ffn_hidden, &mut self.xb2)?
                    };
                    let gated_skipped = (down_layer.rows() as u64)
                        * (silent_channels as u64)
                        * num_planes;
                    m.skipped_zero_ops = m.skipped_zero_ops.max(gated_skipped).min(m.total_synapses);
                    m
                }
            };
            accumulate_exec(&mut step_metrics, m_down);
            layer_synapses += m_down.total_synapses;
            layer_skipped += m_down.skipped_zero_ops;
            if let Some(bias) = self.model.opt_f32_slice(lt.ffn_down_bias)? {
                add_inplace(&mut self.xb2, bias);
            }
            if let Some(post_norm) = self.model.opt_f32_slice(lt.ffn_post_norm)? {
                let mut normed = vec![0.0f32; self.xb2.len()];
                rmsnorm_into(&self.xb2, post_norm, arch.rms_norm_eps, &mut normed)?;
                self.xb2.copy_from_slice(&normed);
            }
            add_inplace(&mut self.x, &self.xb2);

            // Capture authentic membrane statistics & bounded spike raster sample.
            self.lif_layers[l].copy_membrane_potentials(&mut self.membrane_scratch)?;
            let mut abs_sum = 0.0f64;
            let mut max_abs = 0.0f32;
            for &v in &self.membrane_scratch {
                let av = v.abs();
                abs_sum += f64::from(av);
                if av > max_abs {
                    max_abs = av;
                }
            }
            let total_neurons = self.membrane_scratch.len();
            let mean_membrane = if total_neurons > 0 {
                (abs_sum / (total_neurons as f64)) as f32
            } else {
                0.0
            };
            let spike_rate = if total_neurons > 0 {
                ((self.spikes_scratch.len() as f64) / (total_neurons as f64)) as f32
            } else {
                0.0
            };
            let sparsity_ratio = if layer_synapses > 0 {
                ((layer_skipped as f64) / (layer_synapses as f64)) as f32
            } else {
                0.0
            };

            let sample_spikes = sample_evenly(&self.spikes_scratch, MAX_SAMPLE_SPIKES_PER_LAYER);

            layer_telemetry.push(LayerTelemetry {
                layer_index: l,
                active_spikes: active_spikes_layer,
                total_neurons,
                spike_rate,
                skipped_zero_ops: layer_skipped,
                total_synapses: layer_synapses,
                sparsity_ratio,
                mean_membrane,
                max_membrane: max_abs,
                sample_spikes,
            });
        }

        // 9. Final RMSNorm + LM Head logits projection.
        let out_norm = self
            .model
            .slice_at(self.model.output_norm_idx)?
            .as_f32_slice()?;
        rmsnorm_into(&self.x, out_norm, arch.rms_norm_eps, &mut self.xb)?;

        let m_head = self.model.project_lm_head(&self.xb, &mut self.logits)?;
        accumulate_exec(&mut step_metrics, m_head);
        self.timestep_counter = self.timestep_counter.wrapping_add(num_t as u32);

        Ok((step_metrics, layer_telemetry))
    }

    /// Executes full chat prompt formatting, prefill, and streaming autoregressive generation
    /// with 1-token atomic cancellation and authentic per-token SNN telemetry.
    pub fn generate_chat(
        &mut self,
        messages: &[ChatMessage],
        system: Option<&str>,
        cfg: &GenerationConfig,
        cancel: &AtomicBool,
        mut on_token: impl FnMut(TokenStreamEvent) -> bool,
    ) -> Result<LlmGenerationMetrics> {
        cfg.validate()?;
        self.configure_snn(cfg.lif, cfg.snn_mode)?;
        self.reset();

        let max_ctx = self.kv_cache.max_seq_len();
        let max_prompt = max_ctx.saturating_sub(1).max(1);
        let prompt_ids = self.model.tokenizer.encode_chat_within_context(
            messages,
            system,
            None::<ChatTemplateStyle>,
            max_prompt,
        )?;
        let prompt_tokens = prompt_ids.len();
        if prompt_tokens == 0 {
            return Err(InferentError::InvalidConfig(
                "encoded chat prompt produced zero tokens".into(),
            ));
        }

        let mut cumulative_exec = ExecutionMetrics {
            backend_id: self.model.backend as u32,
            ..ExecutionMetrics::default()
        };
        let mut last_layers = Vec::new();
        let mut spike_rate_sum = 0.0f64;
        let mut spike_rate_steps = 0usize;

        let t_start = Instant::now();
        let mut cancelled = false;
        let mut pos = 0usize;

        // Prefill phase.
        for &tok in &prompt_ids {
            if cancel.load(Ordering::Relaxed) {
                cancelled = true;
                break;
            }
            let (m, layers) = self.forward_token(tok, pos, cfg.timesteps)?;
            accumulate_exec(&mut cumulative_exec, m);
            cumulative_exec.active_spikes = cumulative_exec
                .active_spikes
                .saturating_add(m.active_spikes);
            if !layers.is_empty() {
                let mean_sr: f64 =
                    layers.iter().map(|l| f64::from(l.spike_rate)).sum::<f64>()
                        / (layers.len() as f64);
                spike_rate_sum += mean_sr;
                spike_rate_steps += 1;
            }
            last_layers = layers;
            pos += 1;
        }
        let prefill_ms = t_start.elapsed().as_secs_f64() * 1000.0;

        let mut sampler = Sampler::new(cfg.seed);
        let mut decoder = self.model.tokenizer.streaming_decoder(true);
        let mut history = prompt_ids;
        let mut generated_tokens = 0usize;
        let mut generated_text = String::new();
        let mut ttft_ms = prefill_ms;
        let mut finish_reason = if cancelled {
            "cancelled".to_owned()
        } else {
            "length".to_owned()
        };

        let decode_start = Instant::now();
        if !cancelled {
            let max_new = cfg.max_tokens.min(max_ctx.saturating_sub(pos));
            for step_idx in 0..max_new {
                if cancel.load(Ordering::Relaxed) {
                    finish_reason = "cancelled".to_owned();
                    break;
                }

                let next_id = sampler.sample(&mut self.logits, &history, cfg)?;
                if self.model.tokenizer.is_stop_token(next_id) {
                    finish_reason = "stop".to_owned();
                    break;
                }

                let chunk = decoder.push(next_id);
                generated_text.push_str(&chunk);
                history.push(next_id);
                generated_tokens += 1;

                if generated_tokens == 1 {
                    ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                }

                // Check literal stop sequences.
                let hit_stop_seq = cfg
                    .stop_sequences
                    .iter()
                    .any(|s| !s.is_empty() && generated_text.ends_with(s));

                let step_sr = if !last_layers.is_empty() {
                    (last_layers.iter().map(|l| l.spike_rate).sum::<f32>())
                        / (last_layers.len() as f32)
                } else {
                    0.0
                };
                let decode_elapsed_s = decode_start.elapsed().as_secs_f64().max(1e-6);
                let decode_tok_s = (generated_tokens as f64) / decode_elapsed_s;

                let mut chunk = chunk;
                let is_last_step = step_idx + 1 >= max_new || pos >= max_ctx || hit_stop_seq;
                if is_last_step {
                    let tail = decoder.finish();
                    if !tail.is_empty() {
                        chunk.push_str(&tail);
                    }
                }

                let keep_going = on_token(TokenStreamEvent {
                    token_id: next_id,
                    text: chunk,
                    step_index: step_idx,
                    step_metrics: cumulative_exec,
                    spike_rate: step_sr,
                    decode_tok_s,
                    layers: last_layers.clone(),
                });

                if !keep_going || cancel.load(Ordering::Relaxed) {
                    finish_reason = "cancelled".to_owned();
                    break;
                }
                if hit_stop_seq {
                    finish_reason = "stop".to_owned();
                    break;
                }

                // Forward the newly sampled token to produce logits for the next step.
                if step_idx + 1 < max_new && pos < max_ctx {
                    let (m, layers) = self.forward_token(next_id, pos, cfg.timesteps)?;
                    accumulate_exec(&mut cumulative_exec, m);
                    cumulative_exec.active_spikes = cumulative_exec
                        .active_spikes
                        .saturating_add(m.active_spikes);
                    if !layers.is_empty() {
                        let mean_sr: f64 = layers
                            .iter()
                            .map(|l| f64::from(l.spike_rate))
                            .sum::<f64>()
                            / (layers.len() as f64);
                        spike_rate_sum += mean_sr;
                        spike_rate_steps += 1;
                    }
                    last_layers = layers;
                    pos += 1;
                }
            }
        }

        let tail = decoder.finish();
        if !tail.is_empty() && finish_reason != "cancelled" && generated_tokens < cfg.max_tokens {
            let decode_elapsed_s = decode_start.elapsed().as_secs_f64().max(1e-6);
            let _ = on_token(TokenStreamEvent {
                token_id: 0,
                text: tail,
                step_index: generated_tokens,
                step_metrics: cumulative_exec,
                spike_rate: 0.0,
                decode_tok_s: (generated_tokens as f64) / decode_elapsed_s,
                layers: last_layers.clone(),
            });
        }

        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        let prefill_tok_s = if prefill_ms > 0.0 {
            (prompt_tokens as f64) / (prefill_ms / 1000.0)
        } else {
            0.0
        };
        let decode_tok_s = if decode_ms > 0.0 && generated_tokens > 0 {
            (generated_tokens as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let spike_rate = if spike_rate_steps > 0 {
            spike_rate_sum / (spike_rate_steps as f64)
        } else {
            0.0
        };

        Ok(LlmGenerationMetrics {
            prompt_tokens,
            generated_tokens,
            finish_reason,
            ttft_ms,
            prefill_ms,
            decode_ms,
            prefill_tok_s,
            decode_tok_s,
            execution: cumulative_exec,
            spike_rate,
            sparsity_ratio: cumulative_exec.sparsity_ratio(),
            mmap_bytes: self.model.mmap_bytes(),
            kv_cache_bytes: self.kv_cache.memory_bytes(),
            rss_bytes: read_process_rss_bytes(),
            simd_backend: self.model.backend,
            snn_mode: self.mode,
            layer_telemetry: last_layers,
        })
    }
}

fn project_bitlinear(
    model: &SnnLlmModel,
    proj: &ProjectionIndices,
    input: &[f32],
    output: &mut [f32],
) -> Result<ExecutionMetrics> {
    let layer = model.build_multi_plane(proj)?;
    layer.forward_dense(input, output)
}

#[inline]
fn add_inplace(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

#[inline]
fn accumulate_exec(acc: &mut ExecutionMetrics, delta: ExecutionMetrics) {
    acc.total_synapses = acc.total_synapses.saturating_add(delta.total_synapses);
    acc.skipped_zero_ops = acc.skipped_zero_ops.saturating_add(delta.skipped_zero_ops);
    acc.ternary_add_subs = acc.ternary_add_subs.saturating_add(delta.ternary_add_subs);
}

fn sample_evenly(spikes: &[SpikeEvent], limit: usize) -> Vec<SpikeEvent> {
    if spikes.len() <= limit {
        return spikes.to_vec();
    }
    let mut out = Vec::with_capacity(limit);
    let step = spikes.len() / limit;
    for i in 0..limit {
        out.push(spikes[i * step]);
    }
    out
}

/// Reads current process Resident Set Size (RSS) in bytes from `/proc/self/statm` on Linux.
pub fn read_process_rss_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = std::fs::read_to_string("/proc/self/statm") {
            let mut parts = content.split_whitespace();
            let _size_pages = parts.next();
            if let Some(rss_pages_str) = parts.next() {
                if let Ok(pages) = rss_pages_str.parse::<u64>() {
                    return pages.saturating_mul(inferent_memory::page_size() as u64);
                }
            }
        }
        0
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::converter::convert_gguf_to_infb;
    use crate::synthetic::{generate_micro_llm_gguf, MicroLlmConfig};
    use inferent_core::{ConvertOptions, LlmArchitecture};
    use tempfile::TempDir;

    fn run_end_to_end_arch(arch: LlmArchitecture, mode: SnnExecutionMode) {
        let dir = TempDir::new().unwrap();
        let gguf_path = dir.path().join("micro.gguf");
        let infb_path = dir.path().join("micro.infb");

        let cfg = MicroLlmConfig {
            name: format!("test-{arch}"),
            architecture: arch,
            num_layers: 2,
            hidden_dim: 64,
            intermediate_dim: 128,
            num_heads: 4,
            num_kv_heads: 2,
            vocab_size: 320,
            context_length: 128,
            tied_embeddings: true,
            seed: 77,
        };
        let summary = generate_micro_llm_gguf(&gguf_path, &cfg).unwrap();
        assert!(summary.synthetic_micro_model);

        let cancel = AtomicBool::new(false);
        let mut progress_count = 0usize;
        let report = convert_gguf_to_infb(
            &gguf_path,
            &infb_path,
            &ConvertOptions::default(),
            &cancel,
            |p| {
                assert!(p.fraction > 0.0 && p.fraction <= 1.0);
                progress_count += 1;
            },
        )
        .unwrap();
        assert!(progress_count > 0);
        assert!(report.total_ternary_weights > 0);
        assert!(report.quantized_tensor_count >= 14); // 7 projections x 2 layers
        assert!(report.output_bytes > 4096);

        let model = SnnLlmModel::open(&infb_path).unwrap();
        assert_eq!(model.arch().architecture, arch);
        assert!(model.arch().synthetic_micro_model);
        assert!(model.conversion_report().is_some());

        let mut session = model.new_session(64, LifConfig::default(), mode).unwrap();
        let gen_cfg = GenerationConfig {
            temperature: 0.0,
            max_tokens: 6,
            seed: 42,
            snn_mode: mode,
            lif: LifConfig {
                beta: 0.85,
                base_threshold: 0.05,
                ..LifConfig::default()
            },
            ..GenerationConfig::default()
        };

        let mut tokens_1 = Vec::new();
        let m1 = session
            .generate_chat(
                &[ChatMessage::user("hello inferent")],
                Some("Be concise."),
                &gen_cfg,
                &cancel,
                |ev| {
                    tokens_1.push(ev.token_id);
                    true
                },
            )
            .unwrap();
        assert!(m1.prompt_tokens > 0);
        assert!(m1.generated_tokens > 0);
        assert!(m1.execution.total_synapses > 0);
        assert_eq!(m1.layer_telemetry.len(), 2);

        // Deterministic replay produces identical token IDs.
        let mut tokens_2 = Vec::new();
        let _ = session
            .generate_chat(
                &[ChatMessage::user("hello inferent")],
                Some("Be concise."),
                &gen_cfg,
                &cancel,
                |ev| {
                    tokens_2.push(ev.token_id);
                    true
                },
            )
            .unwrap();
        assert_eq!(tokens_1, tokens_2);
    }

    #[test]
    fn end_to_end_llama_qwen2_qwen3_bitnet_hybrid_and_strict() {
        run_end_to_end_arch(LlmArchitecture::Llama, SnnExecutionMode::Hybrid);
        run_end_to_end_arch(LlmArchitecture::Llama, SnnExecutionMode::Strict);
        run_end_to_end_arch(LlmArchitecture::Qwen2, SnnExecutionMode::Hybrid);
        run_end_to_end_arch(LlmArchitecture::Qwen3, SnnExecutionMode::Hybrid);
        run_end_to_end_arch(LlmArchitecture::BitNetB1_58, SnnExecutionMode::Strict);
    }

    #[test]
    fn conversion_and_generation_cancellation() {
        let dir = TempDir::new().unwrap();
        let gguf_path = dir.path().join("c.gguf");
        let infb_path = dir.path().join("c.infb");
        generate_micro_llm_gguf(&gguf_path, &MicroLlmConfig::default()).unwrap();

        let pre_cancel = AtomicBool::new(true);
        assert!(convert_gguf_to_infb(
            &gguf_path,
            &infb_path,
            &ConvertOptions::default(),
            &pre_cancel,
            |_| {}
        )
        .is_err());
        assert!(!infb_path.exists());

        let no_cancel = AtomicBool::new(false);
        convert_gguf_to_infb(
            &gguf_path,
            &infb_path,
            &ConvertOptions::default(),
            &no_cancel,
            |_| {},
        )
        .unwrap();

        let model = SnnLlmModel::open(&infb_path).unwrap();
        let mut session = model
            .new_session(64, LifConfig::default(), SnnExecutionMode::Hybrid)
            .unwrap();
        let gen_cancel = AtomicBool::new(false);
        let mut seen = 0usize;
        let metrics = session
            .generate_chat(
                &[ChatMessage::user("test cancel")],
                None,
                &GenerationConfig {
                    max_tokens: 16,
                    temperature: 0.0,
                    ..GenerationConfig::default()
                },
                &gen_cancel,
                |_| {
                    seen += 1;
                    gen_cancel.store(true, Ordering::Relaxed);
                    true
                },
            )
            .unwrap();
        assert_eq!(seen, 1);
        assert_eq!(metrics.finish_reason, "cancelled");
    }

    #[test]
    fn multi_timestep_lif_accumulates_spikes_and_activations() {
        let dir = TempDir::new().unwrap();
        let gguf_path = dir.path().join("mt.gguf");
        let infb_path = dir.path().join("mt.infb");
        generate_micro_llm_gguf(&gguf_path, &MicroLlmConfig::default()).unwrap();
        let cancel = AtomicBool::new(false);
        convert_gguf_to_infb(
            &gguf_path,
            &infb_path,
            &ConvertOptions::default(),
            &cancel,
            |_| {},
        )
        .unwrap();

        let model = SnnLlmModel::open(&infb_path).unwrap();
        let lif_cfg = LifConfig {
            beta: 0.85,
            base_threshold: 0.45,
            adaptive_threshold_boost: 0.35,
            threshold_decay: 0.90,
            soft_reset: true,
        };
        let mut s1 = model
            .new_session(32, lif_cfg, SnnExecutionMode::Hybrid)
            .unwrap();
        let (m1, layers1) = s1.forward_token(1, 0, 1).unwrap();

        let mut s4 = model
            .new_session(32, lif_cfg, SnnExecutionMode::Hybrid)
            .unwrap();
        let (m4, layers4) = s4.forward_token(1, 0, 4).unwrap();

        // Multi-timestep integration accumulates total active spikes across 4 sub-steps
        // and preserves union of spiked neurons despite adaptive threshold boost on later steps.
        assert!(m4.active_spikes >= m1.active_spikes);
        assert!(layers4[0].spike_rate >= layers1[0].spike_rate);
    }

    #[test]
    fn gemma_post_norms_and_architecture_aliases_execute_cleanly() {
        for alias in [
            "phi2",
            "phi3",
            "starcoder2",
            "stablelm",
            "exaone",
            "cohere",
            "command-r",
            "nemotron",
            "olmo",
            "baichuan",
            "falcon",
        ] {
            assert_eq!(
                LlmArchitecture::from_gguf_arch(alias),
                Some(LlmArchitecture::Llama),
                "alias {alias} should map to Llama"
            );
        }
        assert_eq!(
            LlmArchitecture::default_rope_type_for_gguf_arch("phi3"),
            Some(inferent_core::RopeType::NeoX)
        );
        assert_eq!(
            LlmArchitecture::default_rope_type_for_gguf_arch("starcoder2"),
            Some(inferent_core::RopeType::NeoX)
        );
        assert_eq!(
            LlmArchitecture::default_rope_type_for_gguf_arch("stablelm"),
            Some(inferent_core::RopeType::NeoX)
        );
        assert_eq!(
            LlmArchitecture::default_rope_type_for_gguf_arch("falcon"),
            Some(inferent_core::RopeType::NeoX)
        );
        assert_eq!(
            LlmArchitecture::default_rope_type_for_gguf_arch("nemotron"),
            Some(inferent_core::RopeType::Normal)
        );

        run_end_to_end_arch(LlmArchitecture::Gemma, SnnExecutionMode::Hybrid);
    }
}

