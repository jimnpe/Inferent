//! BitLinear 1.58-bit ternary (`{-1, 0, +1}`) weight packing, absmean quantization,
//! and zero-copy [`BitLinearLayer`] projections over [`MappedTensorSlice`].

#![forbid(unsafe_code)]

use inferent_core::{
    packed_row_bytes, DType, ExecutionMetrics, InferentError, QuantStats, Result, SimdBackend,
    SpikeEvent, TensorSliceView, TernaryWeight, WEIGHTS_PER_BYTE,
};
use inferent_memory::MappedTensorSlice;

use crate::simd;

/// Packs a slice of ternary weights (`{-1, 0, +1}`) into LSB-first 2-bit bytes
/// (`4` weights per byte).
///
/// Any trailing 2-bit lanes in the final byte when `weights.len() % 4 != 0` are
/// zero-filled (`0b00` = [`TernaryWeight::Zero`]).
pub fn pack_ternary_row(weights: &[TernaryWeight]) -> Vec<u8> {
    let packed_len = packed_row_bytes(weights.len());
    let mut out = vec![0u8; packed_len];
    for (chunk_idx, chunk) in weights.chunks(WEIGHTS_PER_BYTE).enumerate() {
        let mut group = [TernaryWeight::Zero; WEIGHTS_PER_BYTE];
        group[..chunk.len()].copy_from_slice(chunk);
        out[chunk_idx] = TernaryWeight::pack4(group);
    }
    out
}

/// Packs a single row of ternary weights into caller-provided `dst` without heap allocation.
///
/// Returns the number of packed bytes written (`packed_row_bytes(weights.len())`).
/// Any extra padding bytes in `dst` beyond the packed width are zeroed.
pub fn pack_ternary_row_into(weights: &[TernaryWeight], dst: &mut [u8]) -> Result<usize> {
    let packed_len = packed_row_bytes(weights.len());
    if dst.len() < packed_len {
        return Err(InferentError::OutOfBounds {
            offset: 0,
            end: packed_len,
            available: dst.len(),
        });
    }
    for (chunk_idx, chunk) in weights.chunks(WEIGHTS_PER_BYTE).enumerate() {
        let mut group = [TernaryWeight::Zero; WEIGHTS_PER_BYTE];
        group[..chunk.len()].copy_from_slice(chunk);
        dst[chunk_idx] = TernaryWeight::pack4(group);
    }
    dst[packed_len..].fill(0);
    Ok(packed_len)
}

/// Packs a row-major `[rows, cols]` ternary weight matrix with 64-byte cache-line-aligned
/// row strides.
///
/// Returns `(packed_bytes, row_stride_bytes)` where `row_stride_bytes` is a multiple of
/// [`inferent_core::CACHE_LINE_SIZE`] (`64` bytes) and every inter-row padding byte is `0x00`.
pub fn pack_ternary_matrix_aligned(
    weights: &[TernaryWeight],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, usize)> {
    if rows == 0 || cols == 0 {
        return Err(InferentError::DimensionMismatch(
            "ternary matrix dimensions must be non-zero".into(),
        ));
    }
    let expected_elements = rows.checked_mul(cols).ok_or_else(|| {
        InferentError::DimensionMismatch("ternary matrix element count overflow".into())
    })?;
    if weights.len() != expected_elements {
        return Err(InferentError::DimensionMismatch(format!(
            "expected {} ternary weights for {}x{} matrix, found {}",
            expected_elements,
            rows,
            cols,
            weights.len()
        )));
    }

    let row_stride = DType::Bit1_58
        .cache_aligned_row_stride(cols)
        .ok_or_else(|| InferentError::DimensionMismatch("row stride overflow".into()))?;
    let total_bytes = rows
        .checked_mul(row_stride)
        .ok_or_else(|| InferentError::DimensionMismatch("packed matrix byte overflow".into()))?;

    let mut buffer = vec![0u8; total_bytes];
    for row in 0..rows {
        let src = &weights[row * cols..(row + 1) * cols];
        let dst = &mut buffer[row * row_stride..(row + 1) * row_stride];
        pack_ternary_row_into(src, dst)?;
    }

    Ok((buffer, row_stride))
}

/// Strictly unpacks `cols` 1.58-bit ternary weights from `packed`.
///
/// Returns [`InferentError::InvalidTernaryCode`] if any active element `0..cols`
/// contains the reserved `0b11` bit pattern.
pub fn unpack_ternary_row_strict(packed: &[u8], cols: usize) -> Result<Vec<TernaryWeight>> {
    let required = packed_row_bytes(cols);
    if packed.len() < required {
        return Err(InferentError::OutOfBounds {
            offset: 0,
            end: required,
            available: packed.len(),
        });
    }

    let mut out = Vec::with_capacity(cols);
    for col in 0..cols {
        let byte = packed[col >> 2];
        let code = (byte >> ((col & 3) << 1)) & 0b11;
        let weight = TernaryWeight::from_bits(code)
            .ok_or(InferentError::InvalidTernaryCode { index: col })?;
        out.push(weight);
    }
    Ok(out)
}

/// Lossily unpacks `cols` 1.58-bit ternary weights into signed `i8` values in `{-1, 0, +1}`,
/// treating any reserved `0b11` padding codes as `0`.
pub fn unpack_ternary_row_lossy(packed: &[u8], cols: usize) -> Result<Vec<i8>> {
    let required = packed_row_bytes(cols);
    if packed.len() < required {
        return Err(InferentError::OutOfBounds {
            offset: 0,
            end: required,
            available: packed.len(),
        });
    }

    let mut out = Vec::with_capacity(cols);
    let full_bytes = cols / WEIGHTS_PER_BYTE;
    for &byte in packed.iter().take(full_bytes) {
        out.extend_from_slice(&TernaryWeight::unpack4_lossy(byte));
    }

    let rem = cols % WEIGHTS_PER_BYTE;
    if rem > 0 {
        let unpacked = TernaryWeight::unpack4_lossy(packed[full_bytes]);
        out.extend_from_slice(&unpacked[..rem]);
    }
    Ok(out)
}

/// Quantizes `f32` weights to BitNet b1.58 ternary weights `{-1, 0, +1}` using
/// per-tensor absmean scaling:
///
/// - `gamma = mean(|W|)` (accumulated in `f64` for numerical stability)
/// - `W_q = RoundClip(W / gamma, -1, +1)`
///
/// Returns `(ternary_weights, gamma)`. Non-finite inputs are mapped to `0`.
/// If `weights` is empty or all-zero, returns `gamma = 0.0` with all zero weights.
pub fn quantize_f32_to_ternary(weights: &[f32]) -> (Vec<TernaryWeight>, f32) {
    if weights.is_empty() {
        return (Vec::new(), 0.0);
    }

    let mut abs_sum = 0.0f64;
    let mut valid_count = 0usize;
    for &w in weights {
        if w.is_finite() {
            abs_sum += (w as f64).abs();
            valid_count += 1;
        }
    }

    if valid_count == 0 || abs_sum == 0.0 {
        return (vec![TernaryWeight::Zero; weights.len()], 0.0);
    }

    let gamma_f64 = abs_sum / (valid_count as f64);
    let gamma = gamma_f64 as f32;
    let inv_gamma = 1.0f64 / gamma_f64;

    let mut quantized = Vec::with_capacity(weights.len());
    for &w in weights {
        if !w.is_finite() {
            quantized.push(TernaryWeight::Zero);
            continue;
        }
        let rounded = ((w as f64) * inv_gamma).round().clamp(-1.0, 1.0) as i8;
        let tw = match rounded {
            1 => TernaryWeight::PosOne,
            -1 => TernaryWeight::NegOne,
            _ => TernaryWeight::Zero,
        };
        quantized.push(tw);
    }

    (quantized, gamma)
}

/// Quantizes a row-major `[rows, cols]` `f32` matrix into 64-byte cache-line-aligned 1.58-bit
/// ternary rows with per-row absmean scaling (`gamma_r = mean(|W[r, :]|)`).
///
/// Returns `(packed_bytes, row_scales, quant_stats)`:
/// - `packed_bytes` has exact length `rows * DType::Bit1_58.cache_aligned_row_stride(cols)` with
///   every trailing bit/byte padding deterministically zeroed (`0x00`).
/// - `row_scales` has length `rows`, storing each row's finite absmean scale (`0.0` for all-zero,
///   all-non-finite, or `f32`-underflow rows).
/// - `quant_stats` reports exact `{-1, 0, +1}` counts, `f64` sparsity/MSE/RMSE/cosine similarity,
///   JSON-safe `snr_db: Option<f32>` (`None` when signal energy or quantization error is zero),
///   `non_finite_count`, and `mean_abs_scale`.
pub fn quantize_f32_rows_to_ternary(
    weights: &[f32],
    rows: usize,
    cols: usize,
) -> Result<(Vec<u8>, Vec<f32>, QuantStats)> {
    if rows == 0 || cols == 0 {
        return Err(InferentError::DimensionMismatch(
            "ternary matrix dimensions must be non-zero".into(),
        ));
    }
    let expected_elements = rows.checked_mul(cols).ok_or_else(|| {
        InferentError::DimensionMismatch("ternary matrix element count overflow".into())
    })?;
    if weights.len() != expected_elements {
        return Err(InferentError::DimensionMismatch(format!(
            "expected {} weights for {}x{} matrix, found {}",
            expected_elements,
            rows,
            cols,
            weights.len()
        )));
    }

    let row_stride = DType::Bit1_58
        .cache_aligned_row_stride(cols)
        .ok_or_else(|| InferentError::DimensionMismatch("row stride overflow".into()))?;
    let total_bytes = rows
        .checked_mul(row_stride)
        .ok_or_else(|| InferentError::DimensionMismatch("packed matrix byte overflow".into()))?;

    let mut packed = vec![0u8; total_bytes];
    let mut row_scales = Vec::with_capacity(rows);

    let mut neg_one: u64 = 0;
    let mut zero: u64 = 0;
    let mut pos_one: u64 = 0;
    let mut non_finite_count: u64 = 0;
    let mut finite_count: u64 = 0;

    let mut sq_err_sum = 0.0f64;
    let mut signal_sq_sum = 0.0f64;
    let mut recon_sq_sum = 0.0f64;
    let mut dot_sum = 0.0f64;
    let mut scale_sum = 0.0f64;

    for row in 0..rows {
        let row_src = &weights[row * cols..(row + 1) * cols];
        let row_dst = &mut packed[row * row_stride..(row + 1) * row_stride];

        let mut abs_sum = 0.0f64;
        let mut row_finite = 0usize;
        for &w in row_src {
            if w.is_finite() {
                abs_sum += (w as f64).abs();
                row_finite += 1;
            } else {
                non_finite_count += 1;
            }
        }

        let gamma_f64 = if row_finite > 0 {
            abs_sum / (row_finite as f64)
        } else {
            0.0
        };
        let gamma_f32 = gamma_f64 as f32;

        if row_finite == 0 || abs_sum == 0.0 || gamma_f32 == 0.0 || !gamma_f32.is_finite() {
            row_scales.push(0.0);
            zero += cols as u64;
            for &w in row_src {
                if w.is_finite() {
                    let wf = w as f64;
                    signal_sq_sum += wf * wf;
                    sq_err_sum += wf * wf;
                    finite_count += 1;
                }
            }
            continue;
        }

        let inv_gamma = 1.0f64 / gamma_f64;
        let recon_scale = f64::from(gamma_f32);
        row_scales.push(gamma_f32);
        scale_sum += recon_scale;

        for (chunk_idx, chunk) in row_src.chunks(WEIGHTS_PER_BYTE).enumerate() {
            let mut group = [TernaryWeight::Zero; WEIGHTS_PER_BYTE];
            for (lane, &w) in chunk.iter().enumerate() {
                if !w.is_finite() {
                    group[lane] = TernaryWeight::Zero;
                    zero += 1;
                    continue;
                }
                let wf = f64::from(w);
                let rounded = (wf * inv_gamma).round().clamp(-1.0, 1.0) as i8;
                let tw = match rounded {
                    1 => {
                        pos_one += 1;
                        TernaryWeight::PosOne
                    }
                    -1 => {
                        neg_one += 1;
                        TernaryWeight::NegOne
                    }
                    _ => {
                        zero += 1;
                        TernaryWeight::Zero
                    }
                };
                group[lane] = tw;

                let w_hat = f64::from(tw.as_i8()) * recon_scale;
                let diff = wf - w_hat;
                sq_err_sum += diff * diff;
                signal_sq_sum += wf * wf;
                recon_sq_sum += w_hat * w_hat;
                dot_sum += wf * w_hat;
                finite_count += 1;
            }
            row_dst[chunk_idx] = TernaryWeight::pack4(group);
        }
    }

    let total_weights = expected_elements as u64;
    let sparsity = (zero as f64) / (total_weights as f64);
    let (mse, rmse) = if finite_count == 0 {
        (0.0f64, 0.0f64)
    } else {
        let m = sq_err_sum / (finite_count as f64);
        (m, m.sqrt())
    };
    let denom = signal_sq_sum.sqrt() * recon_sq_sum.sqrt();
    let cosine_similarity = if denom > 0.0 {
        (dot_sum / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let snr_db = if signal_sq_sum > 0.0 && sq_err_sum > 0.0 {
        let snr = (10.0 * (signal_sq_sum / sq_err_sum).log10()) as f32;
        if snr.is_finite() {
            Some(snr)
        } else {
            None
        }
    } else {
        None
    };
    let mean_abs_scale = (scale_sum / (rows as f64)) as f32;

    let stats = QuantStats {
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
        mean_abs_scale,
    };

    Ok((packed, row_scales, stats))
}

/// Packed 64-byte-aligned ternary weight bytes and per-row `f32` scale vector for a single plane.
pub type QuantizedTernaryPlane = (Vec<u8>, Vec<f32>);

/// Quantizes a row-major `[rows, cols]` `f32` matrix into `planes` (`1..=6`) 64-byte
/// cache-line-aligned 1.58-bit balanced-ternary residual planes (`W ≈ Σ_p α_p[r] · T_p[r, :]`).
///
/// - When `planes == 1`, delegates directly to [`quantize_f32_rows_to_ternary`] for exact
///   BitNet b1.58 absmean parity.
/// - When `planes >= 2`, applies Balanced-Ternary Base-3 Residual Decomposition per row:
///   at each plane `p`, `M_r = max_j |r_j|`, threshold `τ = M_r / 3`, ternary digits
///   `T_p[j] ∈ {-1, 0, +1}`, and least-squares optimal scale
///   `α_p = ((r · T_p) / (T_p · T_p)).clamp(0.5 * M_r, (2/3) * M_r)`.
///   This contracts heavy-tailed outlier residuals by `3×` per plane while preserving
///   `~65–75%` zero-weight sparsity and `28–30 dB` reconstruction SNR at `planes = 5`.
pub fn quantize_f32_rows_to_balanced_ternary_planes(
    weights: &[f32],
    rows: usize,
    cols: usize,
    planes: usize,
) -> Result<(Vec<QuantizedTernaryPlane>, QuantStats)> {
    if !(1..=6).contains(&planes) {
        return Err(InferentError::InvalidConfig(format!(
            "ternary plane count must be in 1..=6, got {planes}"
        )));
    }
    if planes == 1 {
        let (packed, scales, stats) = quantize_f32_rows_to_ternary(weights, rows, cols)?;
        return Ok((vec![(packed, scales)], stats));
    }

    if rows == 0 || cols == 0 {
        return Err(InferentError::DimensionMismatch(
            "ternary matrix dimensions must be non-zero".into(),
        ));
    }
    let expected_elements = rows.checked_mul(cols).ok_or_else(|| {
        InferentError::DimensionMismatch("ternary matrix element count overflow".into())
    })?;
    if weights.len() != expected_elements {
        return Err(InferentError::DimensionMismatch(format!(
            "expected {} weights for {}x{} matrix, found {}",
            expected_elements,
            rows,
            cols,
            weights.len()
        )));
    }

    let row_stride = DType::Bit1_58
        .cache_aligned_row_stride(cols)
        .ok_or_else(|| InferentError::DimensionMismatch("row stride overflow".into()))?;
    let total_bytes = rows
        .checked_mul(row_stride)
        .ok_or_else(|| InferentError::DimensionMismatch("packed matrix byte overflow".into()))?;

    let mut plane_packed: Vec<Vec<u8>> = (0..planes).map(|_| vec![0u8; total_bytes]).collect();
    let mut plane_scales: Vec<Vec<f32>> =
        (0..planes).map(|_| Vec::with_capacity(rows)).collect();

    let mut neg_one: u64 = 0;
    let mut zero: u64 = 0;
    let mut pos_one: u64 = 0;
    let mut non_finite_count: u64 = 0;
    let mut finite_count: u64 = 0;

    let mut sq_err_sum = 0.0f64;
    let mut signal_sq_sum = 0.0f64;
    let mut recon_sq_sum = 0.0f64;
    let mut dot_sum = 0.0f64;
    let mut scale_sum = 0.0f64;

    let mut residual = vec![0.0f64; cols];

    for row in 0..rows {
        let row_src = &weights[row * cols..(row + 1) * cols];
        for (dst, &w) in residual.iter_mut().zip(row_src.iter()) {
            if w.is_finite() {
                *dst = f64::from(w);
            } else {
                *dst = 0.0;
                non_finite_count += 1;
            }
        }

        for p in 0..planes {
            let mut max_abs = 0.0f64;
            for &r in &residual {
                let a = r.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }

            if max_abs == 0.0 || !max_abs.is_finite() {
                plane_scales[p].push(0.0);
                zero += cols as u64;
                continue;
            }

            let tau = max_abs / 3.0;
            let mut dot_rt = 0.0f64;
            let mut active_cnt: u64 = 0;
            for &r in &residual {
                if r >= tau {
                    dot_rt += r;
                    active_cnt += 1;
                } else if r <= -tau {
                    dot_rt -= r;
                    active_cnt += 1;
                }
            }

            let alpha_f64 = if active_cnt > 0 {
                (dot_rt / (active_cnt as f64)).clamp(0.5 * max_abs, (2.0 / 3.0) * max_abs)
            } else {
                0.0
            };
            let alpha_f32 = alpha_f64 as f32;

            if alpha_f32 == 0.0 || !alpha_f32.is_finite() {
                plane_scales[p].push(0.0);
                zero += cols as u64;
                continue;
            }

            let recon_scale = f64::from(alpha_f32);
            plane_scales[p].push(alpha_f32);
            if p == 0 {
                scale_sum += recon_scale;
            }

            let row_dst = &mut plane_packed[p][row * row_stride..(row + 1) * row_stride];
            for (chunk_idx, chunk) in residual.chunks_mut(WEIGHTS_PER_BYTE).enumerate() {
                let mut group = [TernaryWeight::Zero; WEIGHTS_PER_BYTE];
                for (lane, r) in chunk.iter_mut().enumerate() {
                    let tw = if *r >= tau {
                        pos_one += 1;
                        *r -= recon_scale;
                        TernaryWeight::PosOne
                    } else if *r <= -tau {
                        neg_one += 1;
                        *r += recon_scale;
                        TernaryWeight::NegOne
                    } else {
                        zero += 1;
                        TernaryWeight::Zero
                    };
                    group[lane] = tw;
                }
                row_dst[chunk_idx] = TernaryWeight::pack4(group);
            }
        }

        // Accumulate exact reconstruction error against the original finite weights.
        for (&w, &rem) in row_src.iter().zip(residual.iter()) {
            if w.is_finite() {
                let wf = f64::from(w);
                let w_hat = wf - rem;
                sq_err_sum += rem * rem;
                signal_sq_sum += wf * wf;
                recon_sq_sum += w_hat * w_hat;
                dot_sum += wf * w_hat;
                finite_count += 1;
            }
        }
    }

    let total_weights = (expected_elements as u64).saturating_mul(planes as u64);
    let sparsity = (zero as f64) / (total_weights as f64);
    let (mse, rmse) = if finite_count == 0 {
        (0.0f64, 0.0f64)
    } else {
        let m = sq_err_sum / (finite_count as f64);
        (m, m.sqrt())
    };
    let denom = signal_sq_sum.sqrt() * recon_sq_sum.sqrt();
    let cosine_similarity = if denom > 0.0 {
        (dot_sum / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let snr_db = if signal_sq_sum > 0.0 && sq_err_sum > 0.0 {
        let snr = (10.0 * (signal_sq_sum / sq_err_sum).log10()) as f32;
        if snr.is_finite() {
            Some(snr)
        } else {
            None
        }
    } else {
        None
    };
    let mean_abs_scale = (scale_sum / (rows as f64)) as f32;

    let stats = QuantStats {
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
        mean_abs_scale,
    };

    let out_planes = plane_packed.into_iter().zip(plane_scales).collect();
    Ok((out_planes, stats))
}

/// Zero-copy BitLinear 1.58-bit projection layer borrowing a [`MappedTensorSlice`].
///
/// Never copies weight bytes onto the heap during construction or inference.
#[derive(Debug, Clone, Copy)]
pub struct BitLinearLayer<'a> {
    weights: MappedTensorSlice<'a>,
    backend: SimdBackend,
}

impl<'a> BitLinearLayer<'a> {
    /// Creates a new zero-copy `BitLinearLayer` using the highest-performance SIMD
    /// backend detected on the host CPU at runtime.
    pub fn new(weights: MappedTensorSlice<'a>) -> Result<Self> {
        Self::with_backend(weights, simd::detect_backend())
    }

    /// Creates a new zero-copy `BitLinearLayer` pinned to an explicit [`SimdBackend`].
    ///
    /// Validates dtype (`Bit1_58`), 2D matrix rank, finite scale factor, buffer bounds,
    /// and host CPU support for `backend`.
    pub fn with_backend(weights: MappedTensorSlice<'a>, backend: SimdBackend) -> Result<Self> {
        if !simd::is_backend_supported(backend) {
            return Err(InferentError::InvalidConfig(format!(
                "SIMD backend '{}' is not supported on this CPU",
                backend.as_str()
            )));
        }
        if weights.dtype() != DType::Bit1_58 {
            return Err(InferentError::DTypeMismatch {
                expected: DType::Bit1_58.name(),
                found: weights.dtype().name(),
            });
        }
        if weights.shape().rank() != 2 {
            return Err(InferentError::DimensionMismatch(format!(
                "BitLinear layer '{}' requires rank-2 tensor, found rank {}",
                weights.name(),
                weights.shape().rank()
            )));
        }
        if !weights.scale().is_finite() {
            return Err(InferentError::InvalidConfig(format!(
                "BitLinear layer '{}' has non-finite scale {}",
                weights.name(),
                weights.scale()
            )));
        }
        let min_row_bytes = packed_row_bytes(weights.shape().cols());
        if weights.row_stride_bytes() < min_row_bytes {
            return Err(InferentError::InvalidFormat(format!(
                "row stride {} smaller than minimum packed row bytes {}",
                weights.row_stride_bytes(),
                min_row_bytes
            )));
        }
        let required_bytes = weights
            .shape()
            .rows()
            .checked_mul(weights.row_stride_bytes())
            .ok_or_else(|| InferentError::DimensionMismatch("weight byte length overflow".into()))?;
        if weights.as_bytes().len() < required_bytes {
            return Err(InferentError::OutOfBounds {
                offset: 0,
                end: required_bytes,
                available: weights.as_bytes().len(),
            });
        }

        Ok(Self { weights, backend })
    }

    /// Canonical tensor name of the underlying weight matrix.
    #[inline]
    pub fn name(&self) -> &str {
        self.weights.name()
    }

    /// Number of output neurons (`rows`).
    #[inline]
    pub fn rows(&self) -> usize {
        self.weights.shape().rows()
    }

    /// Number of input features (`cols`).
    #[inline]
    pub fn cols(&self) -> usize {
        self.weights.shape().cols()
    }

    /// Per-tensor absmean scale factor `gamma`.
    #[inline]
    pub fn scale(&self) -> f32 {
        self.weights.scale()
    }

    /// Active SIMD backend bound to this layer.
    #[inline]
    pub fn backend(&self) -> SimdBackend {
        self.backend
    }

    /// Borrowed zero-copy tensor slice reference.
    #[inline]
    pub fn weights(&self) -> &MappedTensorSlice<'a> {
        &self.weights
    }

    /// Returns `true` if the backing tensor memory is 64-byte cache-line aligned.
    #[inline]
    pub fn is_cache_aligned(&self) -> bool {
        self.weights.is_cache_aligned()
    }

    /// Executes dense multiplication-free 1.58-bit ternary matrix-vector projection:
    /// `output = scale * W * input`.
    pub fn forward_dense(&self, input: &[f32], output: &mut [f32]) -> Result<ExecutionMetrics> {
        simd::matvec_ternary_dense(self.backend, &self.weights, input, output)
    }

    /// Executes event-driven sparse spike projection:
    /// `output[r] = scale * sum_{s active} (s.polarity * W[r, s.index])`.
    ///
    /// Completely skips silent inputs (`polarity == 0` or absent from `spikes`).
    pub fn forward_spikes(
        &self,
        spikes: &[SpikeEvent],
        output: &mut [f32],
    ) -> Result<ExecutionMetrics> {
        simd::accumulate_spikes_into(self.backend, &self.weights, spikes, output)
    }

    /// Executes dense 1.58-bit ternary projection with optional per-row scales and
    /// deterministic parallel row chunking.
    pub fn forward_dense_per_row(
        &self,
        input: &[f32],
        row_scales: Option<&[f32]>,
        output: &mut [f32],
    ) -> Result<ExecutionMetrics> {
        simd::matvec_ternary_dense_per_row(self.backend, &self.weights, input, row_scales, output)
    }

    /// Executes event-driven sparse spike projection with optional per-row scales and
    /// deterministic parallel row chunking.
    pub fn forward_spikes_per_row(
        &self,
        spikes: &[SpikeEvent],
        row_scales: Option<&[f32]>,
        output: &mut [f32],
    ) -> Result<ExecutionMetrics> {
        simd::accumulate_spikes_into_per_row(
            self.backend,
            &self.weights,
            spikes,
            row_scales,
            output,
        )
    }
}

/// Zero-copy multi-plane BitLinear 1.58-bit projection layer borrowing `1..=6`
/// [`MappedTensorSlice`] ternary residual planes and optional per-row scales.
///
/// Computes `y = Σ_{p=0..K-1} (α_p ⊙ (T_p · x))` in a single L1-cached fused pass.
#[derive(Debug, Clone)]
pub struct BitLinearMultiPlane<'a> {
    planes: Vec<(MappedTensorSlice<'a>, Option<&'a [f32]>)>,
    rows: usize,
    cols: usize,
    backend: SimdBackend,
}

impl<'a> BitLinearMultiPlane<'a> {
    /// Creates a new zero-copy multi-plane BitLinear layer using the active SIMD backend.
    pub fn new(planes: Vec<(MappedTensorSlice<'a>, Option<&'a [f32]>)>) -> Result<Self> {
        Self::with_backend(planes, simd::detect_backend())
    }

    /// Creates a new zero-copy multi-plane BitLinear layer pinned to `backend`.
    pub fn with_backend(
        planes: Vec<(MappedTensorSlice<'a>, Option<&'a [f32]>)>,
        backend: SimdBackend,
    ) -> Result<Self> {
        if planes.is_empty() {
            return Err(InferentError::InvalidConfig(
                "BitLinearMultiPlane requires at least one ternary plane".into(),
            ));
        }
        if !simd::is_backend_supported(backend) {
            return Err(InferentError::InvalidConfig(format!(
                "SIMD backend '{}' is not supported on this CPU",
                backend.as_str()
            )));
        }

        let base = BitLinearLayer::with_backend(planes[0].0, backend)?;
        let rows = base.rows();
        let cols = base.cols();

        for (p_idx, &(slice, rscales)) in planes.iter().enumerate() {
            let layer = BitLinearLayer::with_backend(slice, backend)?;
            if layer.rows() != rows || layer.cols() != cols {
                return Err(InferentError::DimensionMismatch(format!(
                    "BitLinearMultiPlane plane {p_idx} shape ({}x{}) does not match base ({rows}x{cols})",
                    layer.rows(),
                    layer.cols()
                )));
            }
            if let Some(scales) = rscales {
                if scales.len() != rows {
                    return Err(InferentError::DimensionMismatch(format!(
                        "BitLinearMultiPlane plane {p_idx} row_scales length {} != rows {rows}",
                        scales.len()
                    )));
                }
            }
        }

        Ok(Self {
            planes,
            rows,
            cols,
            backend,
        })
    }

    /// Number of output neurons (`rows`).
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of input features (`cols`).
    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Number of balanced-ternary residual planes (`1..=6`).
    #[inline]
    pub fn num_planes(&self) -> usize {
        self.planes.len()
    }

    /// Active SIMD backend bound to this layer.
    #[inline]
    pub fn backend(&self) -> SimdBackend {
        self.backend
    }

    /// Executes fused multi-plane dense ternary matrix-vector projection.
    pub fn forward_dense(&self, input: &[f32], output: &mut [f32]) -> Result<ExecutionMetrics> {
        let refs: Vec<(&MappedTensorSlice<'a>, Option<&[f32]>)> =
            self.planes.iter().map(|(w, s)| (w, *s)).collect();
        simd::matvec_ternary_planes_dense(self.backend, &refs, input, output)
    }

    /// Executes fused multi-plane event-driven sparse spike projection.
    pub fn forward_spikes(
        &self,
        spikes: &[SpikeEvent],
        output: &mut [f32],
    ) -> Result<ExecutionMetrics> {
        let refs: Vec<(&MappedTensorSlice<'a>, Option<&[f32]>)> =
            self.planes.iter().map(|(w, s)| (w, *s)).collect();
        simd::accumulate_spikes_planes(self.backend, &refs, spikes, output)
    }
}

/// Executes a dense BitLinear projection over any [`TensorSliceView`] using the
/// active runtime SIMD backend.
pub fn forward_dense_view<V: TensorSliceView + ?Sized>(
    weights: &V,
    input: &[f32],
    output: &mut [f32],
) -> Result<ExecutionMetrics> {
    simd::matvec_ternary_dense(simd::detect_backend(), weights, input, output)
}

/// Executes an event-driven sparse spike projection over any [`TensorSliceView`]
/// using the active runtime SIMD backend.
pub fn forward_spikes_view<V: TensorSliceView + ?Sized>(
    weights: &V,
    spikes: &[SpikeEvent],
    output: &mut [f32],
) -> Result<ExecutionMetrics> {
    simd::accumulate_spikes_into(simd::detect_backend(), weights, spikes, output)
}

/// Executes a dense per-row scaled BitLinear projection over any [`TensorSliceView`]
/// using the active runtime SIMD backend.
pub fn forward_dense_view_per_row<V: TensorSliceView + ?Sized>(
    weights: &V,
    input: &[f32],
    row_scales: Option<&[f32]>,
    output: &mut [f32],
) -> Result<ExecutionMetrics> {
    simd::matvec_ternary_dense_per_row(simd::detect_backend(), weights, input, row_scales, output)
}

/// Executes a sparse spike per-row scaled BitLinear projection over any [`TensorSliceView`]
/// using the active runtime SIMD backend.
pub fn forward_spikes_view_per_row<V: TensorSliceView + ?Sized>(
    weights: &V,
    spikes: &[SpikeEvent],
    row_scales: Option<&[f32]>,
    output: &mut [f32],
) -> Result<ExecutionMetrics> {
    simd::accumulate_spikes_into_per_row(simd::detect_backend(), weights, spikes, row_scales, output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use inferent_core::{is_aligned, CacheAligned, TensorShape, CACHE_LINE_SIZE};

    fn make_pattern(len: usize, seed: usize) -> Vec<TernaryWeight> {
        (0..len)
            .map(|i| match (i * 7 + seed * 13 + (i >> 2)) % 3 {
                0 => TernaryWeight::Zero,
                1 => TernaryWeight::PosOne,
                _ => TernaryWeight::NegOne,
            })
            .collect()
    }

    #[test]
    fn pack_unpack_roundtrip_edge_lengths() {
        for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 63, 64, 65, 255, 256, 257, 513] {
            let weights = make_pattern(len, len + 1);
            let packed = pack_ternary_row(&weights);
            assert_eq!(packed.len(), packed_row_bytes(len));

            let strict = unpack_ternary_row_strict(&packed, len).unwrap();
            assert_eq!(strict, weights, "strict roundtrip failed for len={len}");

            let lossy = unpack_ternary_row_lossy(&packed, len).unwrap();
            let expected_i8: Vec<i8> = weights.iter().map(|w| w.as_i8()).collect();
            assert_eq!(lossy, expected_i8, "lossy roundtrip failed for len={len}");
        }
    }

    #[test]
    fn reserved_0b11_strict_error_vs_lossy_zero() {
        // Lane 0 = +1 (0b01), Lane 1 = -1 (0b10), Lane 2 = reserved (0b11), Lane 3 = 0 (0b00)
        // Byte 1: Lane 4 = +1 (0b01), Lane 5 = reserved (0b11)
        let packed = [0b00_11_10_01u8, 0b00_00_11_01u8];

        let err = unpack_ternary_row_strict(&packed, 6).unwrap_err();
        match err {
            InferentError::InvalidTernaryCode { index } => assert_eq!(index, 2),
            other => panic!("expected InvalidTernaryCode at index 2, got {other:?}"),
        }

        // Strict decode on first 2 lanes (before reserved code) succeeds.
        let prefix = unpack_ternary_row_strict(&packed, 2).unwrap();
        assert_eq!(prefix, vec![TernaryWeight::PosOne, TernaryWeight::NegOne]);

        // Lossy decode maps every reserved 0b11 lane to 0.
        let lossy = unpack_ternary_row_lossy(&packed, 6).unwrap();
        assert_eq!(lossy, vec![1, -1, 0, 0, 1, 0]);
    }

    #[test]
    fn pack_matrix_aligned_enforces_64_byte_stride_and_zero_padding() {
        let rows = 5;
        let cols = 259; // packed_row_bytes = 65 -> cache aligned stride = 128
        let weights = make_pattern(rows * cols, 42);
        let (buf, stride) = pack_ternary_matrix_aligned(&weights, rows, cols).unwrap();

        assert_eq!(stride, 128);
        assert!(is_aligned(stride, CACHE_LINE_SIZE));
        assert_eq!(buf.len(), rows * stride);

        let active_bytes = packed_row_bytes(cols);
        for r in 0..rows {
            let row_slice = &buf[r * stride..(r + 1) * stride];
            let unpacked = unpack_ternary_row_strict(row_slice, cols).unwrap();
            assert_eq!(unpacked, weights[r * cols..(r + 1) * cols]);
            assert!(row_slice[active_bytes..].iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn quantize_f32_absmean_computes_gamma_and_ternary_values() {
        let w = [2.0f32, -2.0, 0.1, -0.1, 1.5, -1.5, 0.0, 0.0];
        let (q, gamma) = quantize_f32_to_ternary(&w);
        let expected_gamma = (2.0 + 2.0 + 0.1 + 0.1 + 1.5 + 1.5) / 8.0;
        assert!((gamma - expected_gamma).abs() < 1e-6);
        assert_eq!(
            q,
            vec![
                TernaryWeight::PosOne,
                TernaryWeight::NegOne,
                TernaryWeight::Zero,
                TernaryWeight::Zero,
                TernaryWeight::PosOne,
                TernaryWeight::NegOne,
                TernaryWeight::Zero,
                TernaryWeight::Zero,
            ]
        );

        let (empty_q, empty_gamma) = quantize_f32_to_ternary(&[]);
        assert!(empty_q.is_empty());
        assert_eq!(empty_gamma, 0.0);

        let (zero_q, zero_gamma) = quantize_f32_to_ternary(&[0.0, -0.0, f32::NAN]);
        assert_eq!(zero_q, vec![TernaryWeight::Zero; 3]);
        assert_eq!(zero_gamma, 0.0);
    }

    #[test]
    fn bitlinear_layer_zero_copy_pointer_and_cache_alignment() {
        // 2 rows x 16 cols -> packed 4 bytes/row, stride 64 bytes -> 128 bytes total.
        let mut aligned = CacheAligned::new([0u8; 128]);
        let w0 = [TernaryWeight::PosOne; 16];
        let w1 = [TernaryWeight::NegOne; 16];
        pack_ternary_row_into(&w0, &mut aligned.0[0..64]).unwrap();
        pack_ternary_row_into(&w1, &mut aligned.0[64..128]).unwrap();

        let slice = MappedTensorSlice::from_borrowed(
            "layer0.weight",
            DType::Bit1_58,
            TensorShape::matrix(2, 16).unwrap(),
            &aligned.0,
            64,
            0.5,
        )
        .unwrap();

        let layer = BitLinearLayer::new(slice).unwrap();
        assert!(layer.is_cache_aligned());
        assert_eq!(layer.weights().as_ptr_addr(), aligned.0.as_ptr() as usize);

        let input = [1.0f32; 16];
        let mut out = [0.0f32; 2];
        let metrics = layer.forward_dense(&input, &mut out).unwrap();
        assert_eq!(out, [8.0, -8.0]);
        assert_eq!(metrics.total_synapses, 32);
        assert_eq!(metrics.ternary_add_subs, 32);
        assert_eq!(metrics.skipped_zero_ops, 0);
    }

    #[test]
    fn bitlinear_rejects_wrong_dtype_or_rank() {
        let bytes = [0u8; 64];
        let f32_slice = MappedTensorSlice::from_borrowed(
            "bad.dtype",
            DType::F32,
            TensorShape::matrix(2, 4).unwrap(),
            &bytes,
            16,
            1.0,
        )
        .unwrap();
        assert!(matches!(
            BitLinearLayer::new(f32_slice),
            Err(InferentError::DTypeMismatch { .. })
        ));

        let vec_slice = MappedTensorSlice::from_borrowed(
            "bad.rank",
            DType::Bit1_58,
            TensorShape::vector(16).unwrap(),
            &bytes,
            64,
            1.0,
        )
        .unwrap();
        assert!(matches!(
            BitLinearLayer::new(vec_slice),
            Err(InferentError::DimensionMismatch(_))
        ));
    }

    #[test]
    fn quantize_rows_single_row_matches_quantize_f32_to_ternary() {
        let row = [2.0f32, -2.0, 0.1, -0.1, 1.5, -1.5, 0.0, 0.75, -0.75];
        let (q_ref, gamma_ref) = quantize_f32_to_ternary(&row);
        let (packed, scales, stats) = quantize_f32_rows_to_ternary(&row, 1, row.len()).unwrap();

        assert_eq!(scales.len(), 1);
        assert_eq!(scales[0].to_bits(), gamma_ref.to_bits());
        assert_eq!(unpack_ternary_row_strict(&packed, row.len()).unwrap(), q_ref);
        assert_eq!(stats.total_weights, row.len() as u64);
        assert_eq!(stats.neg_one + stats.zero + stats.pos_one, stats.total_weights);
    }

    #[test]
    fn quantize_rows_64b_stride_and_zero_padding_across_edge_widths() {
        for cols in [1usize, 3, 4, 5, 17, 63, 64, 255, 256, 257, 259] {
            let rows = 3;
            let weights: Vec<f32> = (0..(rows * cols))
                .map(|i| (((i * 19 + 5) % 11) as f32 - 5.0) * 0.3)
                .collect();
            let (packed, scales, stats) =
                quantize_f32_rows_to_ternary(&weights, rows, cols).unwrap();
            let expected_stride = DType::Bit1_58.cache_aligned_row_stride(cols).unwrap();
            assert_eq!(packed.len(), rows * expected_stride);
            assert_eq!(scales.len(), rows);
            assert_eq!(stats.total_weights, (rows * cols) as u64);

            let active_bytes = packed_row_bytes(cols);
            for r in 0..rows {
                let row_slice = &packed[r * expected_stride..(r + 1) * expected_stride];
                let unpacked = unpack_ternary_row_strict(row_slice, cols).unwrap();
                let (ref_q, ref_g) = quantize_f32_to_ternary(&weights[r * cols..(r + 1) * cols]);
                assert_eq!(unpacked, ref_q, "row {r} mismatch for cols={cols}");
                assert_eq!(scales[r], ref_g);
                // Trailing upper bits of final partial byte must be 0b00.
                let rem = cols % 4;
                if rem != 0 {
                    let last = row_slice[active_bytes - 1];
                    assert_eq!(last >> (rem * 2), 0, "non-zero trailing lane bits for cols={cols}");
                }
                // Trailing cache-line padding bytes must all be 0x00.
                assert!(row_slice[active_bytes..].iter().all(|&b| b == 0));
            }
        }
    }

    #[test]
    fn quantize_rows_distinct_row_scales_and_stats_accuracy() {
        let cols = 64;
        let mut weights = Vec::with_capacity(3 * cols);
        for &mag in &[0.01f32, 1.0, 100.0] {
            for c in 0..cols {
                let v = match c % 4 {
                    0 => mag * 1.2,
                    1 => -mag * 1.1,
                    2 => mag * 0.1,
                    _ => mag * 0.9,
                };
                weights.push(v);
            }
        }
        let (_, scales, stats) = quantize_f32_rows_to_ternary(&weights, 3, cols).unwrap();
        assert!(scales[0] < 0.02 && scales[0] > 0.005);
        assert!(scales[1] < 2.0 && scales[1] > 0.5);
        assert!(scales[2] < 200.0 && scales[2] > 50.0);
        assert_eq!(stats.neg_one + stats.zero + stats.pos_one, stats.total_weights);
        assert!(stats.mse.is_finite() && stats.mse > 0.0);
        assert!(stats.rmse.is_finite() && (stats.rmse - stats.mse.sqrt()).abs() < 1e-12);
        assert!(stats.cosine_similarity > 0.85 && stats.cosine_similarity <= 1.0);
        assert!(stats.snr_db.is_some());
        assert!(stats.mean_abs_scale.is_finite() && stats.mean_abs_scale > 10.0);
    }

    #[test]
    fn quantize_rows_exact_ternary_zero_mse_and_json_safe_snr_none() {
        let weights = [
            0.5f32, -0.5, 0.5, -0.5, // row 0: exact gamma = 0.5 -> lossless
            2.0, -2.0, 2.0, -2.0, // row 1: exact gamma = 2.0 -> lossless
        ];
        let (_, scales, stats) = quantize_f32_rows_to_ternary(&weights, 2, 4).unwrap();
        assert_eq!(scales, vec![0.5, 2.0]);
        assert_eq!(stats.mse, 0.0);
        assert_eq!(stats.rmse, 0.0);
        assert!((stats.cosine_similarity - 1.0).abs() < 1e-12);
        assert_eq!(stats.snr_db, None);
    }

    #[test]
    fn quantize_rows_zero_variance_and_non_finite_handling() {
        let weights = [
            0.0f32, -0.0, 0.0, 0.0, // row 0: all zero
            f32::NAN, f32::INFINITY, 2.0, -2.0, // row 1: mixed non-finite & finite
            f32::NAN, f32::NEG_INFINITY, f32::INFINITY, f32::NAN, // row 2: all non-finite
        ];
        let (packed, scales, stats) = quantize_f32_rows_to_ternary(&weights, 3, 4).unwrap();
        assert_eq!(scales, vec![0.0, 2.0, 0.0]);
        assert_eq!(stats.non_finite_count, 6);
        assert_eq!(stats.neg_one + stats.zero + stats.pos_one, 12);
        assert!(stats.sparsity.is_finite());
        assert!(stats.mse.is_finite());
        assert!(stats.rmse.is_finite());
        assert!(stats.cosine_similarity.is_finite());
        assert!(stats.mean_abs_scale.is_finite());

        // Row 1 non-finite entries at cols 0, 1 decode as Zero; cols 2, 3 decode as +1, -1.
        let stride = DType::Bit1_58.cache_aligned_row_stride(4).unwrap();
        assert_eq!(
            unpack_ternary_row_strict(&packed[stride..2 * stride], 4).unwrap(),
            vec![
                TernaryWeight::Zero,
                TernaryWeight::Zero,
                TernaryWeight::PosOne,
                TernaryWeight::NegOne,
            ]
        );
        // Row 0 & Row 2 are all zeros.
        assert_eq!(
            unpack_ternary_row_strict(&packed[0..stride], 4).unwrap(),
            vec![TernaryWeight::Zero; 4]
        );
        assert_eq!(
            unpack_ternary_row_strict(&packed[2 * stride..3 * stride], 4).unwrap(),
            vec![TernaryWeight::Zero; 4]
        );

        // Full all-zero matrix yields finite stats and snr_db == None.
        let (_, z_scales, z_stats) = quantize_f32_rows_to_ternary(&[0.0; 8], 2, 4).unwrap();
        assert_eq!(z_scales, vec![0.0, 0.0]);
        assert_eq!(z_stats.sparsity, 1.0);
        assert_eq!(z_stats.mse, 0.0);
        assert_eq!(z_stats.cosine_similarity, 0.0);
        assert_eq!(z_stats.snr_db, None);
    }

    #[test]
    fn quantize_rows_rejects_zero_mismatch_and_overflow_dims() {
        assert!(matches!(
            quantize_f32_rows_to_ternary(&[], 0, 4),
            Err(InferentError::DimensionMismatch(_))
        ));
        assert!(matches!(
            quantize_f32_rows_to_ternary(&[], 4, 0),
            Err(InferentError::DimensionMismatch(_))
        ));
        assert!(matches!(
            quantize_f32_rows_to_ternary(&[1.0; 7], 2, 4),
            Err(InferentError::DimensionMismatch(_))
        ));
        assert!(matches!(
            quantize_f32_rows_to_ternary(&[], usize::MAX, 2),
            Err(InferentError::DimensionMismatch(_))
        ));
    }

    #[test]
    fn bitlinear_per_row_none_matches_legacy_and_some_replaces_tensor_scale() {
        let mut aligned = CacheAligned::new([0u8; 3 * 64]);
        pack_ternary_row_into(&[TernaryWeight::PosOne; 8], &mut aligned.0[0..64]).unwrap();
        pack_ternary_row_into(&[TernaryWeight::NegOne; 8], &mut aligned.0[64..128]).unwrap();
        pack_ternary_row_into(&[TernaryWeight::PosOne; 8], &mut aligned.0[128..192]).unwrap();

        let slice = MappedTensorSlice::from_borrowed(
            "per_row.w",
            DType::Bit1_58,
            TensorShape::matrix(3, 8).unwrap(),
            &aligned.0,
            64,
            7.5, // Non-unit tensor scale: MUST be replaced (not multiplied!) when Some(row_scales).
        )
        .unwrap();
        let layer = BitLinearLayer::new(slice).unwrap();

        let input = [1.0f32; 8];
        let mut legacy = [0.0f32; 3];
        let mut none_out = [0.0f32; 3];
        layer.forward_dense(&input, &mut legacy).unwrap();
        layer.forward_dense_per_row(&input, None, &mut none_out).unwrap();
        assert_eq!(none_out, legacy);
        assert_eq!(none_out, [60.0, -60.0, 60.0]);

        let row_scales = [0.5f32, 2.0, 0.0];
        let mut per_row_out = [0.0f32; 3];
        layer
            .forward_dense_per_row(&input, Some(&row_scales), &mut per_row_out)
            .unwrap();
        assert_eq!(per_row_out, [4.0, -16.0, 0.0]);

        // Sparse spikes: None matches legacy, Some replaces tensor scale.
        let spikes = [
            SpikeEvent { index: 0, polarity: 1, timestamp: 0 },
            SpikeEvent { index: 3, polarity: 1, timestamp: 0 },
            SpikeEvent { index: 7, polarity: -1, timestamp: 0 },
        ]; // net sum = +1 for +1 rows, -1 for -1 rows
        let mut sp_legacy = [0.0f32; 3];
        let mut sp_none = [0.0f32; 3];
        let mut sp_some = [0.0f32; 3];
        layer.forward_spikes(&spikes, &mut sp_legacy).unwrap();
        layer.forward_spikes_per_row(&spikes, None, &mut sp_none).unwrap();
        layer
            .forward_spikes_per_row(&spikes, Some(&row_scales), &mut sp_some)
            .unwrap();
        assert_eq!(sp_none, sp_legacy);
        assert_eq!(sp_some, [0.5, -2.0, 0.0]);
    }

    #[test]
    fn bitlinear_per_row_validates_scale_len_and_non_finite_even_on_empty_spikes() {
        let buf = [0u8; 2 * 64];
        let slice = MappedTensorSlice::from_borrowed(
            "bad_scales.w",
            DType::Bit1_58,
            TensorShape::matrix(2, 8).unwrap(),
            &buf,
            64,
            1.0,
        )
        .unwrap();
        let layer = BitLinearLayer::new(slice).unwrap();
        let input = [1.0f32; 8];
        let mut out = [0.0f32; 2];

        assert!(matches!(
            layer.forward_dense_per_row(&input, Some(&[1.0]), &mut out),
            Err(InferentError::DimensionMismatch(_))
        ));
        assert!(matches!(
            layer.forward_spikes_per_row(&[], Some(&[1.0, 2.0, 3.0]), &mut out),
            Err(InferentError::DimensionMismatch(_))
        ));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                layer.forward_dense_per_row(&input, Some(&[1.0, bad]), &mut out),
                Err(InferentError::InvalidConfig(_))
            ));
            assert!(matches!(
                layer.forward_spikes_per_row(&[], Some(&[bad, 1.0]), &mut out),
                Err(InferentError::InvalidConfig(_))
            ));
        }
    }

    #[test]
    fn balanced_ternary_multi_plane_snr_monotonic_with_outliers_and_strict_codes() {
        let rows = 8;
        let cols = 128;
        // Deterministic pseudo-Gaussian weights with 10x heavy-tailed outliers.
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut weights = Vec::with_capacity(rows * cols);
        for i in 0..(rows * cols) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u1 = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u2 = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            let mut v = ((u1 - 0.5) + (u2 - 0.5)) as f32;
            if i % 37 == 0 {
                v *= 10.0;
            }
            weights.push(v);
        }

        let (p1, s1) = quantize_f32_rows_to_balanced_ternary_planes(&weights, rows, cols, 1).unwrap();
        let (p3, s3) = quantize_f32_rows_to_balanced_ternary_planes(&weights, rows, cols, 3).unwrap();
        let (p5, s5) = quantize_f32_rows_to_balanced_ternary_planes(&weights, rows, cols, 5).unwrap();

        let snr1 = s1.snr_db.unwrap();
        let snr3 = s3.snr_db.unwrap();
        let snr5 = s5.snr_db.unwrap();
        assert!(snr3 > snr1 + 8.0, "expected snr3 ({snr3}) >> snr1 ({snr1})");
        assert!(snr5 > snr3 + 8.0, "expected snr5 ({snr5}) >> snr3 ({snr3})");
        assert!(snr5 > 24.0, "expected 5-plane SNR > 24 dB with 10x outliers, got {snr5}");
        assert!(s5.sparsity > 0.55, "expected high ternary zero sparsity, got {}", s5.sparsity);
        assert_eq!(p1.len(), 1);
        assert_eq!(p3.len(), 3);
        assert_eq!(p5.len(), 5);

        // Verify zero reserved 0b11 codes across all planes.
        let stride = DType::Bit1_58.cache_aligned_row_stride(cols).unwrap();
        for (packed, scales) in &p5 {
            assert_eq!(scales.len(), rows);
            for r in 0..rows {
                let row_slice = &packed[r * stride..(r + 1) * stride];
                unpack_ternary_row_strict(row_slice, cols).unwrap();
            }
        }
    }

    #[test]
    fn bitlinear_multi_plane_dense_and_spikes_simd_parity() {
        let rows = 16;
        let cols = 73; // non-multiple of 4 & 16 to test tail handling
        let weights: Vec<f32> = (0..(rows * cols))
            .map(|i| (((i * 29 + 11) % 31) as f32 - 15.0) * 0.07)
            .collect();
        let (planes_raw, _) =
            quantize_f32_rows_to_balanced_ternary_planes(&weights, rows, cols, 5).unwrap();
        let stride = DType::Bit1_58.cache_aligned_row_stride(cols).unwrap();

        let slices: Vec<(MappedTensorSlice<'_>, Option<&[f32]>)> = planes_raw
            .iter()
            .enumerate()
            .map(|(p, (buf, scales))| {
                let slice = MappedTensorSlice::from_borrowed(
                    "multi.w",
                    DType::Bit1_58,
                    TensorShape::matrix(rows, cols).unwrap(),
                    buf.as_slice(),
                    stride,
                    1.0,
                )
                .unwrap();
                let _ = p;
                (slice, Some(scales.as_slice()))
            })
            .collect();

        let scalar_layer =
            BitLinearMultiPlane::with_backend(slices.clone(), SimdBackend::Scalar).unwrap();
        let active_layer = BitLinearMultiPlane::new(slices).unwrap();
        assert_eq!(active_layer.num_planes(), 5);

        let input: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.13).sin()).collect();
        let mut out_scalar = vec![0.0f32; rows];
        let mut out_active = vec![0.0f32; rows];
        scalar_layer.forward_dense(&input, &mut out_scalar).unwrap();
        active_layer.forward_dense(&input, &mut out_active).unwrap();

        for r in 0..rows {
            assert!(
                (out_scalar[r] - out_active[r]).abs() < 1e-4,
                "dense parity mismatch row {r}: scalar={} active={}",
                out_scalar[r],
                out_active[r]
            );
            // Also verify close match to FP32 matvec.
            let fp32: f32 = (0..cols).map(|c| weights[r * cols + c] * input[c]).sum();
            assert!(
                (out_active[r] - fp32).abs() < 0.05,
                "5-plane matvec diverged from fp32 at row {r}: got {}, fp32 {}",
                out_active[r],
                fp32
            );
        }

        let spikes = [
            SpikeEvent { index: 0, polarity: 1, timestamp: 0 },
            SpikeEvent { index: 17, polarity: -1, timestamp: 0 },
            SpikeEvent { index: 72, polarity: 1, timestamp: 0 },
        ];
        let mut sp_scalar = vec![0.0f32; rows];
        let mut sp_active = vec![0.0f32; rows];
        scalar_layer.forward_spikes(&spikes, &mut sp_scalar).unwrap();
        active_layer.forward_spikes(&spikes, &mut sp_active).unwrap();
        for r in 0..rows {
            assert!(
                (sp_scalar[r] - sp_active[r]).abs() < 1e-5,
                "spike parity mismatch row {r}: scalar={} active={}",
                sp_scalar[r],
                sp_active[r]
            );
        }
    }
}

