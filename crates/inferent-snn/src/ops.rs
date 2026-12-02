//! Pure-Rust, zero-`unsafe`, zero-allocation transformer & LIF spiking primitive operations.
//!
//! Provides the core building blocks consumed by M2's spiking transformer runtime (`inferent-llm`):
//! - [`rmsnorm_into`] — numerically stable `f64`-accumulated RMSNorm.
//! - [`apply_rope_inplace`] — Normal (Llama interleaved) and NeoX (Qwen2/3 split-half) RoPE
//!   supporting explicit `head_dim`.
//! - [`silu`], [`silu_inplace`], [`relu_squared`], [`relu_squared_inplace`] — gated FFN activations.
//! - [`softmax_inplace`] — max-shifted numerically stable softmax supporting `-inf` causal/top-k masks.
//! - [`dot_f16_f32`] — zero-copy IEEE-754 `f16` × `f32` dot product for LM head / embeddings.
//! - [`lif_gate_step`] — authentic [`LifLayer`] membrane integration & adaptive-threshold channel
//!   gating in both [`SnnExecutionMode::Hybrid`] and [`SnnExecutionMode::Strict`] modes.

#![forbid(unsafe_code)]

use inferent_core::{ExecutionMetrics, InferentError, Result, RopeType, SnnExecutionMode, SpikeEvent};

use crate::lif::LifLayer;

/// Computes RMSNorm into caller-provided `out` with zero heap allocations:
/// `out[i] = (input[i] / sqrt(mean(input^2) + eps)) * weight[i]`.
///
/// Accumulates the sum of squares in `f64` to prevent `f32` overflow on large activations.
pub fn rmsnorm_into(input: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<()> {
    if input.is_empty() {
        return Err(InferentError::DimensionMismatch(
            "rmsnorm_into requires non-empty input slice".into(),
        ));
    }
    if weight.len() != input.len() {
        return Err(InferentError::DimensionMismatch(format!(
            "rmsnorm_into weight length ({}) does not match input length ({})",
            weight.len(),
            input.len()
        )));
    }
    if out.len() != input.len() {
        return Err(InferentError::DimensionMismatch(format!(
            "rmsnorm_into output length ({}) does not match input length ({})",
            out.len(),
            input.len()
        )));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(InferentError::InvalidConfig(format!(
            "rmsnorm_into eps ({eps}) must be finite and > 0.0"
        )));
    }

    let mut sum_sq = 0.0f64;
    for &x in input {
        let xd = f64::from(x);
        sum_sq += xd * xd;
    }
    let inv_rms = 1.0f64 / (sum_sq / (input.len() as f64) + f64::from(eps)).sqrt();

    for ((dst, &x), &w) in out.iter_mut().zip(input.iter()).zip(weight.iter()) {
        *dst = (f64::from(x) * inv_rms * f64::from(w)) as f32;
    }
    Ok(())
}

/// Applies Rotary Position Embeddings (RoPE) in-place across all heads packed in `data`
/// (`data.len() == num_heads * head_dim`) at sequence position `pos`.
///
/// Supports both:
/// - [`RopeType::Normal`]: interleaved pairs `(2i, 2i + 1)` (Llama / llama.cpp standard).
/// - [`RopeType::NeoX`]: split-half pairs `(i, i + rope_dim / 2)` (Qwen2 / Qwen3 / Gemma / GPT-NeoX).
pub fn apply_rope_inplace(
    data: &mut [f32],
    pos: usize,
    head_dim: usize,
    freq_base: f32,
    rope_type: RopeType,
) -> Result<()> {
    apply_rope_partial_inplace(data, pos, head_dim, head_dim, freq_base, rope_type)
}

/// Applies Rotary Position Embeddings (RoPE) in-place to the leading `rope_dim` elements
/// (`rope_dim <= head_dim`) of each attention head packed in `data`.
pub fn apply_rope_partial_inplace(
    data: &mut [f32],
    pos: usize,
    head_dim: usize,
    rope_dim: usize,
    freq_base: f32,
    rope_type: RopeType,
) -> Result<()> {
    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(InferentError::DimensionMismatch(format!(
            "apply_rope_inplace requires non-zero even head_dim, got {head_dim}"
        )));
    }
    if rope_dim == 0 || rope_dim % 2 != 0 || rope_dim > head_dim {
        return Err(InferentError::DimensionMismatch(format!(
            "apply_rope_partial_inplace requires non-zero even rope_dim <= head_dim ({head_dim}), got {rope_dim}"
        )));
    }
    if data.is_empty() || data.len() % head_dim != 0 {
        return Err(InferentError::DimensionMismatch(format!(
            "apply_rope_inplace data length ({}) must be a non-zero multiple of head_dim ({head_dim})",
            data.len()
        )));
    }
    if !freq_base.is_finite() || freq_base <= 0.0 {
        return Err(InferentError::InvalidConfig(format!(
            "apply_rope_inplace freq_base ({freq_base}) must be finite and > 0.0"
        )));
    }

    if pos == 0 {
        return Ok(());
    }

    let half = rope_dim / 2;
    let pos_f64 = pos as f64;
    let base_f64 = f64::from(freq_base);
    let inv_rope_dim = 1.0f64 / (rope_dim as f64);

    for i in 0..half {
        let exponent = -((2 * i) as f64) * inv_rope_dim;
        let angle = pos_f64 * base_f64.powf(exponent);
        let (sin, cos) = angle.sin_cos();

        match rope_type {
            RopeType::Normal => {
                for head in data.chunks_exact_mut(head_dim) {
                    let x0 = f64::from(head[2 * i]);
                    let x1 = f64::from(head[2 * i + 1]);
                    head[2 * i] = (x0 * cos - x1 * sin) as f32;
                    head[2 * i + 1] = (x0 * sin + x1 * cos) as f32;
                }
            }
            RopeType::NeoX => {
                for head in data.chunks_exact_mut(head_dim) {
                    let x0 = f64::from(head[i]);
                    let x1 = f64::from(head[i + half]);
                    head[i] = (x0 * cos - x1 * sin) as f32;
                    head[i + half] = (x0 * sin + x1 * cos) as f32;
                }
            }
        }
    }

    Ok(())
}

/// Numerically stable SiLU / Swish activation: `x * sigmoid(x)`.
///
/// Sign-split `f64` formulation prevents `exp(-x)` overflow for large negative `x`.
#[inline]
pub fn silu(x: f32) -> f32 {
    let xd = f64::from(x);
    if xd >= 0.0 {
        (xd / (1.0 + (-xd).exp())) as f32
    } else {
        let ex = xd.exp();
        (xd * (ex / (1.0 + ex))) as f32
    }
}

/// Applies [`silu`] elementwise in-place.
pub fn silu_inplace(xs: &mut [f32]) {
    for x in xs.iter_mut() {
        *x = silu(*x);
    }
}

/// Tanh-approximated GELU activation (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`)
/// used by Gemma / Gemma2 / Gemma3 GeGLU FFN layers.
#[inline]
pub fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;
    let xd = f64::from(x);
    let inner = SQRT_2_OVER_PI * (xd + 0.044_715 * xd * xd * xd);
    (0.5 * xd * (1.0 + inner.tanh())) as f32
}

/// Squared ReLU activation: `max(0, x)^2` (BitNet b1.58 FFN gate).
///
/// Returns exact `+0.0` for all `x <= 0.0` (including `-0.0`) and preserves `NaN`.
#[inline]
pub fn relu_squared(x: f32) -> f32 {
    if x > 0.0 {
        x * x
    } else if x.is_nan() {
        f32::NAN
    } else {
        0.0
    }
}

/// Applies [`relu_squared`] elementwise in-place.
pub fn relu_squared_inplace(xs: &mut [f32]) {
    for x in xs.iter_mut() {
        *x = relu_squared(*x);
    }
}

/// Numerically stable max-shifted softmax computed in-place with zero heap allocations.
///
/// Explicitly permits `-f32::INFINITY` entries (mapping them cleanly to `0.0` for causal
/// attention masks and Top-K/Top-P filtering) while rejecting empty slices, `NaN`, `+f32::INFINITY`,
/// and all-`-f32::INFINITY` inputs.
pub fn softmax_inplace(logits: &mut [f32]) -> Result<()> {
    if logits.is_empty() {
        return Err(InferentError::DimensionMismatch(
            "softmax_inplace requires non-empty logits slice".into(),
        ));
    }

    let mut max_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_nan() || v == f32::INFINITY {
            return Err(InferentError::InvalidConfig(format!(
                "softmax_inplace encountered invalid logit {v} at index {idx}"
            )));
        }
        if v > max_val {
            max_val = v;
        }
    }
    if max_val == f32::NEG_INFINITY {
        return Err(InferentError::InvalidConfig(
            "softmax_inplace requires at least one finite logit (all entries were -inf)".into(),
        ));
    }

    let max_f64 = f64::from(max_val);
    let mut sum = 0.0f64;
    for slot in logits.iter_mut() {
        let e = (f64::from(*slot) - max_f64).exp();
        *slot = e as f32;
        sum += e;
    }

    let inv_sum = 1.0f64 / sum;
    for slot in logits.iter_mut() {
        *slot = (f64::from(*slot) * inv_sum) as f32;
    }
    Ok(())
}

/// Precomputed IEEE-754 `f16` → `f32` lookup table (256 KiB, built once per process)
/// eliminating branch-heavy software bit-unpacking inside the LM head hot loop.
#[inline]
fn f16_lut() -> &'static [f32; 65536] {
    static LUT: std::sync::OnceLock<Box<[f32; 65536]>> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = vec![0.0f32; 65536].into_boxed_slice();
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = inferent_memory::dequant::f16_to_f32(i as u16);
        }
        table.try_into().expect("table length is 65536")
    })
}

/// Computes the inner product between a little-endian IEEE-754 `f16` byte row and an `f32`
/// vector using a branchless LUT and 8-way unrolled accumulation.
pub fn dot_f16_f32(f16_le_bytes: &[u8], x: &[f32]) -> Result<f32> {
    let expected_bytes = x.len().checked_mul(2).ok_or_else(|| {
        InferentError::DimensionMismatch("dot_f16_f32 byte length overflow".into())
    })?;
    if f16_le_bytes.len() != expected_bytes {
        return Err(InferentError::DimensionMismatch(format!(
            "dot_f16_f32 expected {expected_bytes} f16 bytes for {} f32 elements, got {}",
            x.len(),
            f16_le_bytes.len()
        )));
    }

    let lut = f16_lut();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;

    let mut i = 0usize;
    let n = x.len();
    while i + 4 <= n {
        let b = &f16_le_bytes[i * 2..i * 2 + 8];
        s0 += lut[u16::from_le_bytes([b[0], b[1]]) as usize] * x[i];
        s1 += lut[u16::from_le_bytes([b[2], b[3]]) as usize] * x[i + 1];
        s2 += lut[u16::from_le_bytes([b[4], b[5]]) as usize] * x[i + 2];
        s3 += lut[u16::from_le_bytes([b[6], b[7]]) as usize] * x[i + 3];
        i += 4;
    }

    let mut acc = f64::from(s0) + f64::from(s1) + f64::from(s2) + f64::from(s3);
    while i < n {
        let bits = u16::from_le_bytes([f16_le_bytes[i * 2], f16_le_bytes[i * 2 + 1]]);
        acc += f64::from(lut[bits as usize]) * f64::from(x[i]);
        i += 1;
    }
    Ok(acc as f32)
}

/// Integrates `activations` into an authentic [`LifLayer`] at timestep `timestamp`, populates
/// `spikes_out` (reusing caller capacity with zero heap allocations), and gates `activations`
/// in-place according to `mode`:
/// - [`SnnExecutionMode::Hybrid`]: silent channels are zeroed (`0.0`); fired channels retain
///   their continuous `f32` amplitude.
/// - [`SnnExecutionMode::Strict`]: silent channels are zeroed (`0.0`); fired channels become
///   pure ternary spikes (`+1.0` or `-1.0`) matching `spikes_out`.
///
/// Validates dimensions and finite activations atomically **before** calling [`LifLayer::step`],
/// guaranteeing membrane potentials and thresholds are never mutated on error.
pub fn lif_gate_step(
    lif: &mut LifLayer,
    activations: &mut [f32],
    timestamp: u32,
    spikes_out: &mut Vec<SpikeEvent>,
    mode: SnnExecutionMode,
) -> Result<ExecutionMetrics> {
    if activations.len() != lif.len() {
        return Err(InferentError::DimensionMismatch(format!(
            "lif_gate_step activation length ({}) does not match LIF neuron count ({})",
            activations.len(),
            lif.len()
        )));
    }
    if let Some((idx, &v)) = activations.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(InferentError::InvalidConfig(format!(
            "lif_gate_step activation at index {idx} is non-finite ({v})"
        )));
    }

    let active_count = lif.step(activations, timestamp, spikes_out)?;
    let n = activations.len();
    let mut spike_idx = 0usize;
    for (ch, slot) in activations.iter_mut().enumerate() {
        if spike_idx < spikes_out.len() && (spikes_out[spike_idx].index as usize) == ch {
            if matches!(mode, SnnExecutionMode::Strict) {
                *slot = f32::from(spikes_out[spike_idx].polarity);
            }
            spike_idx += 1;
        } else {
            *slot = 0.0;
        }
    }
    debug_assert_eq!(spike_idx, spikes_out.len());

    let total = n as u64;
    let active = active_count as u64;
    let skipped = total.saturating_sub(active);

    Ok(ExecutionMetrics {
        total_synapses: total,
        active_spikes: active,
        skipped_zero_ops: skipped,
        ternary_add_subs: active,
        backend_id: crate::active_simd_backend() as u32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitlinear::{pack_ternary_matrix_aligned, BitLinearLayer};
    use inferent_core::{DType, LifConfig, TensorShape, TernaryWeight};
    use inferent_memory::MappedTensorSlice;

    #[test]
    fn rmsnorm_exact_values_zero_input_large_magnitude_and_errors() {
        // Analytical [3.0, 4.0]: mean(x^2) = 12.5, rms = sqrt(12.5 + eps)
        let x = [3.0f32, 4.0];
        let w = [1.0f32, 2.0];
        let eps = 1e-6f32;
        let mut out = [0.0f32; 2];
        rmsnorm_into(&x, &w, eps, &mut out).unwrap();
        let inv_rms = 1.0f64 / (12.5f64 + f64::from(eps)).sqrt();
        assert!((out[0] - (3.0 * inv_rms) as f32).abs() < 1e-6);
        assert!((out[1] - (8.0 * inv_rms) as f32).abs() < 1e-6);

        // All-zero input yields finite 0.0 (no division by zero).
        let mut z_out = [9.0f32; 4];
        rmsnorm_into(&[0.0; 4], &[1.0; 4], 1e-5, &mut z_out).unwrap();
        assert_eq!(z_out, [0.0; 4]);

        // Large 1e20 magnitude must NOT overflow f32 sum-of-squares (accumulated in f64).
        let big = [1e20f32, -1e20, 1e20, -1e20];
        let mut big_out = [0.0f32; 4];
        rmsnorm_into(&big, &[1.0; 4], 1e-5, &mut big_out).unwrap();
        for (&a, &expected) in big_out.iter().zip([1.0f32, -1.0, 1.0, -1.0].iter()) {
            assert!(a.is_finite());
            assert!((a - expected).abs() < 1e-5);
        }

        // Error checks.
        assert!(matches!(
            rmsnorm_into(&[], &[], 1e-5, &mut []),
            Err(InferentError::DimensionMismatch(_))
        ));
        assert!(matches!(
            rmsnorm_into(&[1.0, 2.0], &[1.0], 1e-5, &mut out),
            Err(InferentError::DimensionMismatch(_))
        ));
        assert!(matches!(
            rmsnorm_into(&[1.0, 2.0], &[1.0, 1.0], 1e-5, &mut [0.0]),
            Err(InferentError::DimensionMismatch(_))
        ));
        for bad_eps in [0.0f32, -1e-5, f32::NAN, f32::INFINITY] {
            assert!(matches!(
                rmsnorm_into(&x, &w, bad_eps, &mut out),
                Err(InferentError::InvalidConfig(_))
            ));
        }
    }

    #[test]
    fn rope_normal_and_neox_analytical_norm_and_relative_pos() {
        // 1. pos == 0 is exact no-op, but still validates bad arguments first.
        let mut v0 = [1.0f32, 2.0, 3.0, 4.0];
        apply_rope_inplace(&mut v0, 0, 4, 10000.0, RopeType::Normal).unwrap();
        assert_eq!(v0, [1.0, 2.0, 3.0, 4.0]);
        assert!(matches!(
            apply_rope_inplace(&mut v0, 0, 3, 10000.0, RopeType::Normal),
            Err(InferentError::DimensionMismatch(_))
        ));

        // 2. Analytical check at head_dim = 4, pos = 1, freq_base = 10000.0:
        //    i = 0 => theta_0 = 1.0; i = 1 => theta_1 = 10000^(-2/4) = 0.01.
        let (s0, c0) = 1.0f64.sin_cos();
        let (s1, c1) = 0.01f64.sin_cos();
        let orig = [1.0f32, 2.0, 3.0, 4.0];

        let mut normal = orig;
        apply_rope_inplace(&mut normal, 1, 4, 10000.0, RopeType::Normal).unwrap();
        assert!((normal[0] - (1.0 * c0 - 2.0 * s0) as f32).abs() < 1e-6);
        assert!((normal[1] - (1.0 * s0 + 2.0 * c0) as f32).abs() < 1e-6);
        assert!((normal[2] - (3.0 * c1 - 4.0 * s1) as f32).abs() < 1e-6);
        assert!((normal[3] - (3.0 * s1 + 4.0 * c1) as f32).abs() < 1e-6);

        let mut neox = orig;
        apply_rope_inplace(&mut neox, 1, 4, 10000.0, RopeType::NeoX).unwrap();
        assert!((neox[0] - (1.0 * c0 - 3.0 * s0) as f32).abs() < 1e-6);
        assert!((neox[2] - (1.0 * s0 + 3.0 * c0) as f32).abs() < 1e-6);
        assert!((neox[1] - (2.0 * c1 - 4.0 * s1) as f32).abs() < 1e-6);
        assert!((neox[3] - (2.0 * s1 + 4.0 * c1) as f32).abs() < 1e-6);

        // 3. Qwen3-style multi-head explicit head_dim = 128 (4 heads -> len 512),
        //    L2 norm conservation across positions, and relative position invariance.
        let head_dim = 128;
        let q_base: Vec<f32> = (0..(4 * head_dim))
            .map(|i| (((i * 17 + 3) % 23) as f32 - 11.0) * 0.1)
            .collect();
        let k_base: Vec<f32> = (0..(4 * head_dim))
            .map(|i| (((i * 29 + 7) % 19) as f32 - 9.0) * 0.1)
            .collect();

        for rope_type in [RopeType::Normal, RopeType::NeoX] {
            let base_norm: f64 = q_base.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            for &pos in &[0usize, 1, 17, 1024, 8192] {
                let mut rot = q_base.clone();
                apply_rope_inplace(&mut rot, pos, head_dim, 1_000_000.0, rope_type).unwrap();
                let rot_norm: f64 = rot.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                assert!(
                    (rot_norm - base_norm).abs() <= 1e-3,
                    "L2 norm drift for {rope_type:?} pos={pos}: {rot_norm} vs {base_norm}"
                );
            }

            // Relative position invariance: dot(RoPE(q, m), RoPE(k, n)) == dot(RoPE(q, m - n), k)
            let (m, n) = (53usize, 19usize);
            let mut q_m = q_base.clone();
            let mut k_n = k_base.clone();
            let mut q_rel = q_base.clone();
            apply_rope_inplace(&mut q_m, m, head_dim, 100_000.0, rope_type).unwrap();
            apply_rope_inplace(&mut k_n, n, head_dim, 100_000.0, rope_type).unwrap();
            apply_rope_inplace(&mut q_rel, m - n, head_dim, 100_000.0, rope_type).unwrap();
            let dot_abs: f64 = q_m
                .iter()
                .zip(k_n.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let dot_rel: f64 = q_rel
                .iter()
                .zip(k_base.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            assert!(
                (dot_abs - dot_rel).abs() < 1e-4,
                "relative RoPE invariance failed for {rope_type:?}: {dot_abs} vs {dot_rel}"
            );
        }

        // 4. Error checks.
        let mut buf = [1.0f32; 6];
        assert!(matches!(
            apply_rope_inplace(&mut buf, 1, 0, 10000.0, RopeType::Normal),
            Err(InferentError::DimensionMismatch(_))
        ));
        assert!(matches!(
            apply_rope_inplace(&mut buf, 1, 3, 10000.0, RopeType::Normal),
            Err(InferentError::DimensionMismatch(_))
        ));
        assert!(matches!(
            apply_rope_inplace(&mut [], 1, 4, 10000.0, RopeType::Normal),
            Err(InferentError::DimensionMismatch(_))
        ));
        assert!(matches!(
            apply_rope_inplace(&mut buf, 1, 4, 10000.0, RopeType::Normal),
            Err(InferentError::DimensionMismatch(_))
        ));
        assert!(matches!(
            apply_rope_inplace(&mut v0, 1, 4, 0.0, RopeType::Normal),
            Err(InferentError::InvalidConfig(_))
        ));
        assert!(matches!(
            apply_rope_inplace(&mut v0, 1, 4, f32::NAN, RopeType::Normal),
            Err(InferentError::InvalidConfig(_))
        ));
    }

    #[test]
    fn silu_and_relu_squared_values_and_extreme_stability() {
        assert_eq!(silu(0.0), 0.0);
        assert!((silu(1.0) - (1.0 / (1.0 + (-1.0f64).exp())) as f32).abs() < 1e-6);
        assert_eq!(silu(-1000.0), 0.0);
        assert!(silu(-1000.0).is_finite());
        assert!((silu(100.0) - 100.0).abs() < 1e-5);

        let mut s_buf = [-1000.0f32, -1.0, 0.0, 2.0];
        let s_expected: Vec<f32> = s_buf.iter().map(|&x| silu(x)).collect();
        silu_inplace(&mut s_buf);
        assert_eq!(s_buf, s_expected.as_slice());

        assert_eq!(relu_squared(-5.0), 0.0);
        assert_eq!(relu_squared(-0.0).to_bits(), 0.0f32.to_bits());
        assert_eq!(relu_squared(0.0), 0.0);
        assert_eq!(relu_squared(2.5), 6.25);
        assert!(relu_squared(f32::NAN).is_nan());

        let mut r_buf = [-3.0f32, -0.0, 0.0, 1.5, 2.5];
        relu_squared_inplace(&mut r_buf);
        assert_eq!(r_buf, [0.0, 0.0, 0.0, 2.25, 6.25]);
    }

    #[test]
    fn softmax_shift_invariance_neg_inf_mask_and_errors() {
        let mut a = [1.0f32, 2.0, 3.0, 4.0];
        let mut b = [1001.0f32, 1002.0, 1003.0, 1004.0];
        let mut c = [-999.0f32, -998.0, -997.0, -996.0];
        softmax_inplace(&mut a).unwrap();
        softmax_inplace(&mut b).unwrap();
        softmax_inplace(&mut c).unwrap();

        let sum_a: f32 = a.iter().sum();
        assert!((sum_a - 1.0).abs() < 1e-6);
        for i in 0..4 {
            assert!((a[i] - b[i]).abs() < 1e-6);
            assert!((a[i] - c[i]).abs() < 1e-6);
        }

        // Causal / top-k -inf mask yields exact 0.0 at masked entries and sum == 1.0.
        let mut masked = [2.0f32, f32::NEG_INFINITY, 2.0, f32::NEG_INFINITY];
        softmax_inplace(&mut masked).unwrap();
        assert_eq!(masked[1], 0.0);
        assert_eq!(masked[3], 0.0);
        assert!((masked[0] - 0.5).abs() < 1e-6);
        assert!((masked[2] - 0.5).abs() < 1e-6);

        // Error checks.
        assert!(matches!(
            softmax_inplace(&mut []),
            Err(InferentError::DimensionMismatch(_))
        ));
        assert!(matches!(
            softmax_inplace(&mut [1.0, f32::NAN]),
            Err(InferentError::InvalidConfig(_))
        ));
        assert!(matches!(
            softmax_inplace(&mut [1.0, f32::INFINITY]),
            Err(InferentError::InvalidConfig(_))
        ));
        assert!(matches!(
            softmax_inplace(&mut [f32::NEG_INFINITY, f32::NEG_INFINITY]),
            Err(InferentError::InvalidConfig(_))
        ));
    }

    #[test]
    fn dot_f16_f32_matches_f32_reference_and_rejects_bad_len() {
        assert_eq!(dot_f16_f32(&[], &[]).unwrap(), 0.0);

        let dim = 576;
        let mut f16_bytes = Vec::with_capacity(dim * 2);
        let mut ref_w = Vec::with_capacity(dim);
        let mut x = Vec::with_capacity(dim);
        for i in 0..dim {
            let raw = match i {
                0 => 0.0f32,
                1 => -0.0,
                2 => 2.0f32.powi(-24), // subnormal
                _ => (((i * 23) % 31) as f32 - 15.0) * 0.125,
            };
            let bits = inferent_memory::dequant::f32_to_f16(raw);
            f16_bytes.extend_from_slice(&bits.to_le_bytes());
            ref_w.push(inferent_memory::dequant::f16_to_f32(bits));
            x.push((((i * 11 + 3) % 19) as f32 - 9.0) * 0.2);
        }
        let expected: f64 = ref_w
            .iter()
            .zip(x.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let actual = dot_f16_f32(&f16_bytes, &x).unwrap();
        assert!((actual - (expected as f32)).abs() < 1e-4);

        // Wrong byte length rejected.
        assert!(matches!(
            dot_f16_f32(&f16_bytes[..f16_bytes.len() - 1], &x),
            Err(InferentError::DimensionMismatch(_))
        ));
    }

    #[test]
    fn lif_gate_step_hybrid_vs_strict_temporal_memory_and_atomic_errors() {
        let cfg = LifConfig {
            beta: 0.8,
            base_threshold: 1.0,
            adaptive_threshold_boost: 0.2,
            threshold_decay: 0.9,
            soft_reset: true,
        };

        // 1. Subthreshold leaky integration fires on step 2 (0.8 * 0.7 + 0.7 = 1.26 >= 1.0).
        let mut lif_h = LifLayer::new(4, cfg).unwrap();
        let mut lif_s = LifLayer::new(4, cfg).unwrap();
        let mut spikes_h = Vec::with_capacity(4);
        let mut spikes_s = Vec::with_capacity(4);
        let init_cap = spikes_h.capacity();

        // Step 1: ch0 subthreshold (+0.7), ch1 supra (+1.5), ch2 silent (0.1), ch3 neg supra (-1.2).
        let mut act_h = [0.7f32, 1.5, 0.1, -1.2];
        let mut act_s = act_h;
        let mh1 = lif_gate_step(&mut lif_h, &mut act_h, 0, &mut spikes_h, SnnExecutionMode::Hybrid)
            .unwrap();
        let ms1 = lif_gate_step(&mut lif_s, &mut act_s, 0, &mut spikes_s, SnnExecutionMode::Strict)
            .unwrap();
        assert_eq!(spikes_h, spikes_s);
        assert_eq!(spikes_h.len(), 2); // ch1 (+1) and ch3 (-1)
        assert_eq!(act_h, [0.0, 1.5, 0.0, -1.2]);
        assert_eq!(act_s, [0.0, 1.0, 0.0, -1.0]);
        assert_eq!(mh1.active_spikes, 2);
        assert_eq!(mh1.skipped_zero_ops + mh1.ternary_add_subs, mh1.total_synapses);
        assert_eq!(ms1.active_spikes, 2);

        // Verify Strict gated output matches BitLinearLayer::forward_spikes_per_row bit-for-bit!
        let w_tern = vec![
            TernaryWeight::PosOne,
            TernaryWeight::NegOne,
            TernaryWeight::PosOne,
            TernaryWeight::NegOne,
            TernaryWeight::Zero,
            TernaryWeight::PosOne,
            TernaryWeight::NegOne,
            TernaryWeight::PosOne,
        ];
        let (packed, stride) = pack_ternary_matrix_aligned(&w_tern, 2, 4).unwrap();
        let slice = MappedTensorSlice::from_borrowed(
            "gate.w",
            DType::Bit1_58,
            TensorShape::matrix(2, 4).unwrap(),
            &packed,
            stride,
            1.0,
        )
        .unwrap();
        let layer = BitLinearLayer::new(slice).unwrap();
        let scales = [0.5f32, 1.25];
        let mut out_dense = [0.0f32; 2];
        let mut out_spikes = [0.0f32; 2];
        layer
            .forward_dense_per_row(&act_s, Some(&scales), &mut out_dense)
            .unwrap();
        layer
            .forward_spikes_per_row(&spikes_s, Some(&scales), &mut out_spikes)
            .unwrap();
        assert_eq!(out_dense, out_spikes);

        // Step 2: ch0 integrates 0.8 * 0.7 + 0.7 = 1.26 >= 1.0 -> fires!
        let mut act2 = [0.7f32, 0.0, 0.0, 0.0];
        let mh2 = lif_gate_step(&mut lif_h, &mut act2, 1, &mut spikes_h, SnnExecutionMode::Hybrid)
            .unwrap();
        assert_eq!(mh2.active_spikes, 1);
        assert_eq!(spikes_h[0].index, 0);
        assert_eq!(spikes_h[0].polarity, 1);
        assert_eq!(act2, [0.7, 0.0, 0.0, 0.0]);

        // Zero reallocation of pre-reserved spikes_out across 20 steps.
        for t in 2..22u32 {
            let mut step_act = [0.6f32, -0.6, 0.4, -0.4];
            lif_gate_step(&mut lif_h, &mut step_act, t, &mut spikes_h, SnnExecutionMode::Hybrid)
                .unwrap();
        }
        assert_eq!(spikes_h.capacity(), init_cap);

        // Atomic validation: dimension mismatch and non-finite input do NOT mutate LIF state!
        let mut mem_before = [0.0f32; 4];
        let mut th_before = [0.0f32; 4];
        lif_h.copy_membrane_potentials(&mut mem_before).unwrap();
        lif_h.copy_thresholds(&mut th_before).unwrap();

        assert!(matches!(
            lif_gate_step(&mut lif_h, &mut [0.0; 3], 99, &mut spikes_h, SnnExecutionMode::Hybrid),
            Err(InferentError::DimensionMismatch(_))
        ));
        assert!(matches!(
            lif_gate_step(
                &mut lif_h,
                &mut [0.5, f32::NAN, 0.5, 0.5],
                99,
                &mut spikes_h,
                SnnExecutionMode::Hybrid
            ),
            Err(InferentError::InvalidConfig(_))
        ));
        assert!(matches!(
            lif_gate_step(
                &mut lif_h,
                &mut [0.5, 0.5, f32::INFINITY, 0.5],
                99,
                &mut spikes_h,
                SnnExecutionMode::Strict
            ),
            Err(InferentError::InvalidConfig(_))
        ));

        let mut mem_after = [0.0f32; 4];
        let mut th_after = [0.0f32; 4];
        lif_h.copy_membrane_potentials(&mut mem_after).unwrap();
        lif_h.copy_thresholds(&mut th_after).unwrap();
        assert_eq!(mem_after, mem_before);
        assert_eq!(th_after, th_before);
    }
}
