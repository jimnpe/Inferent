//! Runtime SIMD feature detection and safe dispatch for 1.58-bit ternary
//! multiplication-free dot products and event-driven sparse spike accumulation.
//!
//! All `unsafe` intrinsics are strictly isolated in [`x86_64`] and [`aarch64`].
//! This dispatch module itself contains zero `unsafe` code.

pub mod pool;
pub mod scalar;

#[cfg(target_arch = "x86_64")]
mod x86_64;

#[cfg(target_arch = "aarch64")]
mod aarch64;

pub use pool::{parallel_for_chunks_mut, pool_threads};

use inferent_core::{
    align_up, packed_row_bytes, DType, ExecutionMetrics, InferentError, Result, SimdBackend,
    SpikeEvent, TensorSliceView,
};

const PARALLEL_MIN_ROWS: usize = 64;
const PARALLEL_MIN_WORK: usize = 65_536;
const PARALLEL_ROW_ALIGN: usize = 16;

/// Detects the highest-performance SIMD backend supported by the current CPU at runtime.
///
/// Selection precedence:
/// 1. `SimdBackend::Avx512` on `x86_64` when both `avx512f` and `avx512bw` are present.
/// 2. `SimdBackend::Avx2` on `x86_64` when `avx2` is present.
/// 3. `SimdBackend::Neon` on `aarch64` when `neon` is present.
/// 4. `SimdBackend::Scalar` portable fallback otherwise.
#[inline]
pub fn detect_backend() -> SimdBackend {
    #[cfg(target_arch = "x86_64")]
    {
        if x86_64::has_avx512() {
            return SimdBackend::Avx512;
        }
        if x86_64::has_avx2() {
            return SimdBackend::Avx2;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if aarch64::has_neon() {
            return SimdBackend::Neon;
        }
    }

    SimdBackend::Scalar
}

/// Returns `true` if the specified [`SimdBackend`] can execute natively on the current CPU.
#[inline]
pub fn is_backend_supported(backend: SimdBackend) -> bool {
    match backend {
        SimdBackend::Scalar => true,
        SimdBackend::Avx512 => {
            #[cfg(target_arch = "x86_64")]
            {
                x86_64::has_avx512()
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        }
        SimdBackend::Avx2 => {
            #[cfg(target_arch = "x86_64")]
            {
                x86_64::has_avx2()
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        }
        SimdBackend::Neon => {
            #[cfg(target_arch = "aarch64")]
            {
                aarch64::has_neon()
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                false
            }
        }
    }
}

/// Computes an unscaled, multiplication-free 1.58-bit ternary dot product between a
/// single packed ternary row and a dense `f32` activation vector using the specified backend.
///
/// If `backend` is unsupported on the current target architecture, returns
/// [`InferentError::InvalidConfig`].
pub fn dot_ternary_f32(backend: SimdBackend, packed_row: &[u8], input: &[f32]) -> Result<f32> {
    if !is_backend_supported(backend) {
        return Err(InferentError::InvalidConfig(format!(
            "SIMD backend '{}' is not supported on this CPU",
            backend.as_str()
        )));
    }
    let required = packed_row_bytes(input.len());
    if packed_row.len() < required {
        return Err(InferentError::OutOfBounds {
            offset: 0,
            end: required,
            available: packed_row.len(),
        });
    }

    let result = match backend {
        SimdBackend::Scalar => scalar::dot_ternary_f32_scalar(packed_row, input),
        SimdBackend::Avx2 => {
            #[cfg(target_arch = "x86_64")]
            {
                x86_64::dot_ternary_f32_avx2(packed_row, input)
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("validated by is_backend_supported")
            }
        }
        SimdBackend::Avx512 => {
            #[cfg(target_arch = "x86_64")]
            {
                x86_64::dot_ternary_f32_avx512(packed_row, input)
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("validated by is_backend_supported")
            }
        }
        SimdBackend::Neon => {
            #[cfg(target_arch = "aarch64")]
            {
                aarch64::dot_ternary_f32_neon(packed_row, input)
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                unreachable!("validated by is_backend_supported")
            }
        }
    };

    Ok(result)
}

/// Validates common matrix tensor view invariants for 1.58-bit BitLinear kernels.
fn validate_bitlinear_view<V: TensorSliceView + ?Sized>(
    weights: &V,
    output_len: usize,
) -> Result<(usize, usize, usize, f32)> {
    if weights.dtype() != DType::Bit1_58 {
        return Err(InferentError::DTypeMismatch {
            expected: DType::Bit1_58.name(),
            found: weights.dtype().name(),
        });
    }
    let shape = weights.shape();
    if shape.rank() != 2 {
        return Err(InferentError::DimensionMismatch(format!(
            "BitLinear weight tensor '{}' must have rank 2, found rank {}",
            weights.name(),
            shape.rank()
        )));
    }
    let rows = shape.rows();
    let cols = shape.cols();
    if output_len != rows {
        return Err(InferentError::DimensionMismatch(format!(
            "output length {} does not match weight rows {}",
            output_len, rows
        )));
    }
    let row_stride = weights.row_stride_bytes();
    let min_row_bytes = packed_row_bytes(cols);
    if row_stride < min_row_bytes {
        return Err(InferentError::InvalidFormat(format!(
            "row stride {} smaller than minimum packed row bytes {}",
            row_stride, min_row_bytes
        )));
    }
    let required_bytes = rows
        .checked_mul(row_stride)
        .ok_or_else(|| InferentError::DimensionMismatch("tensor byte length overflow".into()))?;
    let data = weights.as_bytes();
    if data.len() < required_bytes {
        return Err(InferentError::OutOfBounds {
            offset: 0,
            end: required_bytes,
            available: data.len(),
        });
    }
    let scale = weights.scale();
    if !scale.is_finite() {
        return Err(InferentError::InvalidConfig(format!(
            "tensor '{}' has non-finite scale factor {}",
            weights.name(),
            scale
        )));
    }
    Ok((rows, cols, row_stride, scale))
}

/// Computes dense multiplication-free 1.58-bit ternary matrix-vector projection:
/// `output = scale * W * input`.
///
/// Applies `scale` once per output element; zero floating-point multiplications
/// occur inside the inner weight loop.
pub fn matvec_ternary_dense<V: TensorSliceView + ?Sized>(
    backend: SimdBackend,
    weights: &V,
    input: &[f32],
    output: &mut [f32],
) -> Result<ExecutionMetrics> {
    if !is_backend_supported(backend) {
        return Err(InferentError::InvalidConfig(format!(
            "SIMD backend '{}' is not supported on this CPU",
            backend.as_str()
        )));
    }
    let (rows, cols, row_stride, scale) = validate_bitlinear_view(weights, output.len())?;
    if input.len() != cols {
        return Err(InferentError::DimensionMismatch(format!(
            "input length {} does not match weight cols {}",
            input.len(),
            cols
        )));
    }

    let data = weights.as_bytes();
    match backend {
        SimdBackend::Scalar => {
            scalar::matvec_ternary_dense_scalar(data, rows, row_stride, scale, input, output);
        }
        SimdBackend::Avx2 => {
            #[cfg(target_arch = "x86_64")]
            {
                x86_64::matvec_ternary_dense_avx2(data, rows, row_stride, scale, input, output);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("validated by is_backend_supported")
            }
        }
        SimdBackend::Avx512 => {
            #[cfg(target_arch = "x86_64")]
            {
                x86_64::matvec_ternary_dense_avx512(data, rows, row_stride, scale, input, output);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("validated by is_backend_supported")
            }
        }
        SimdBackend::Neon => {
            #[cfg(target_arch = "aarch64")]
            {
                aarch64::matvec_ternary_dense_neon(data, rows, row_stride, scale, input, output);
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                unreachable!("validated by is_backend_supported")
            }
        }
    }

    let total_synapses = (rows as u64).saturating_mul(cols as u64);
    Ok(ExecutionMetrics {
        total_synapses,
        active_spikes: 0,
        skipped_zero_ops: 0,
        ternary_add_subs: total_synapses,
        backend_id: backend as u32,
    })
}

/// Event-driven sparse spike-driven ternary synaptic accumulation:
/// `output[r] = scale * sum_{s in active_spikes} (s.polarity * W[r, s.index])`.
///
/// Overwrites `output` with the computed synaptic currents. Strictly iterates ONLY over
/// active [`SpikeEvent`]s (`polarity != 0`), skipping all zero-state input neurons
/// completely. When zero active spikes are present, zeroes `output` and performs zero
/// synaptic operations (`skipped_zero_ops == total_synapses`, `ternary_add_subs == 0`).
pub fn accumulate_spikes_into<V: TensorSliceView + ?Sized>(
    backend: SimdBackend,
    weights: &V,
    spikes: &[SpikeEvent],
    output: &mut [f32],
) -> Result<ExecutionMetrics> {
    if !is_backend_supported(backend) {
        return Err(InferentError::InvalidConfig(format!(
            "SIMD backend '{}' is not supported on this CPU",
            backend.as_str()
        )));
    }
    let (rows, cols, row_stride, scale) = validate_bitlinear_view(weights, output.len())?;

    // Validate spikes and count strictly active events (polarity in {-1, +1}).
    let mut active_spikes: u64 = 0;
    for spike in spikes {
        match spike.polarity {
            0 => continue,
            1 | -1 => {
                let col = spike.index as usize;
                if col >= cols {
                    return Err(InferentError::OutOfBounds {
                        offset: col,
                        end: col.saturating_add(1),
                        available: cols,
                    });
                }
                active_spikes = active_spikes.saturating_add(1);
            }
            other => {
                return Err(InferentError::InvalidConfig(format!(
                    "invalid spike polarity {} at neuron index {} (expected -1, 0, or +1)",
                    other, spike.index
                )));
            }
        }
    }

    let total_synapses = (rows as u64).saturating_mul(cols as u64);

    // Pure zero-state fast path: skip 100% of synaptic operations.
    if active_spikes == 0 {
        output.fill(0.0);
        return Ok(ExecutionMetrics {
            total_synapses,
            active_spikes: 0,
            skipped_zero_ops: total_synapses,
            ternary_add_subs: 0,
            backend_id: backend as u32,
        });
    }

    let data = weights.as_bytes();
    match backend {
        SimdBackend::Scalar => {
            scalar::accumulate_spikes_scalar(data, rows, row_stride, scale, spikes, output);
        }
        SimdBackend::Avx2 => {
            #[cfg(target_arch = "x86_64")]
            {
                x86_64::accumulate_spikes_avx2(data, rows, row_stride, scale, spikes, output);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("validated by is_backend_supported")
            }
        }
        SimdBackend::Avx512 => {
            #[cfg(target_arch = "x86_64")]
            {
                x86_64::accumulate_spikes_avx512(data, rows, row_stride, scale, spikes, output);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("validated by is_backend_supported")
            }
        }
        SimdBackend::Neon => {
            #[cfg(target_arch = "aarch64")]
            {
                aarch64::accumulate_spikes_neon(data, rows, row_stride, scale, spikes, output);
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                unreachable!("validated by is_backend_supported")
            }
        }
    }

    let ternary_add_subs = (rows as u64).saturating_mul(active_spikes);
    let skipped_zero_ops = total_synapses.saturating_sub(ternary_add_subs);

    Ok(ExecutionMetrics {
        total_synapses,
        active_spikes,
        skipped_zero_ops,
        ternary_add_subs,
        backend_id: backend as u32,
    })
}

fn dispatch_dense_raw(
    backend: SimdBackend,
    data: &[u8],
    rows: usize,
    row_stride: usize,
    scale: f32,
    input: &[f32],
    output: &mut [f32],
) {
    match backend {
        SimdBackend::Scalar => {
            scalar::matvec_ternary_dense_scalar(data, rows, row_stride, scale, input, output);
        }
        SimdBackend::Avx2 => {
            #[cfg(target_arch = "x86_64")]
            {
                x86_64::matvec_ternary_dense_avx2(data, rows, row_stride, scale, input, output);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("validated by is_backend_supported")
            }
        }
        SimdBackend::Avx512 => {
            #[cfg(target_arch = "x86_64")]
            {
                x86_64::matvec_ternary_dense_avx512(data, rows, row_stride, scale, input, output);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("validated by is_backend_supported")
            }
        }
        SimdBackend::Neon => {
            #[cfg(target_arch = "aarch64")]
            {
                aarch64::matvec_ternary_dense_neon(data, rows, row_stride, scale, input, output);
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                unreachable!("validated by is_backend_supported")
            }
        }
    }
}

fn dispatch_spikes_raw(
    backend: SimdBackend,
    data: &[u8],
    rows: usize,
    row_stride: usize,
    scale: f32,
    spikes: &[SpikeEvent],
    output: &mut [f32],
) {
    match backend {
        SimdBackend::Scalar => {
            scalar::accumulate_spikes_scalar(data, rows, row_stride, scale, spikes, output);
        }
        SimdBackend::Avx2 => {
            #[cfg(target_arch = "x86_64")]
            {
                x86_64::accumulate_spikes_avx2(data, rows, row_stride, scale, spikes, output);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("validated by is_backend_supported")
            }
        }
        SimdBackend::Avx512 => {
            #[cfg(target_arch = "x86_64")]
            {
                x86_64::accumulate_spikes_avx512(data, rows, row_stride, scale, spikes, output);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                unreachable!("validated by is_backend_supported")
            }
        }
        SimdBackend::Neon => {
            #[cfg(target_arch = "aarch64")]
            {
                aarch64::accumulate_spikes_neon(data, rows, row_stride, scale, spikes, output);
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                unreachable!("validated by is_backend_supported")
            }
        }
    }
}

#[inline]
fn resolve_chunk_rows(rows: usize, work: usize, max_threads: usize) -> usize {
    if max_threads <= 1 || rows < PARALLEL_MIN_ROWS || work < PARALLEL_MIN_WORK {
        return rows;
    }
    let raw = rows.div_ceil(max_threads).max(PARALLEL_ROW_ALIGN);
    let aligned = align_up(raw, PARALLEL_ROW_ALIGN).unwrap_or(rows);
    aligned.min(rows)
}

fn validate_row_scales(row_scales: Option<&[f32]>, rows: usize) -> Result<()> {
    if let Some(scales) = row_scales {
        if scales.len() != rows {
            return Err(InferentError::DimensionMismatch(format!(
                "row_scales length {} does not match weight rows {}",
                scales.len(),
                rows
            )));
        }
        if let Some((idx, &s)) = scales.iter().enumerate().find(|(_, s)| !s.is_finite()) {
            return Err(InferentError::InvalidConfig(format!(
                "row_scales[{idx}] must be finite, got {s}"
            )));
        }
    }
    Ok(())
}

#[inline]
fn host_max_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Computes dense multiplication-free 1.58-bit ternary matrix-vector projection with optional
/// per-row scales and deterministic 16-row-aligned `std::thread::scope` parallelism:
/// - When `row_scales` is `Some(scales)`, `output[r] = scales[r] * dot(W[r, :], input)` (replaces
///   tensor-level `weights.scale()`, never double-scaling).
/// - When `row_scales` is `None`, `output[r] = weights.scale() * dot(W[r, :], input)`.
///
/// Output is bit-identical to single-threaded execution across all SIMD backends.
pub fn matvec_ternary_dense_per_row<V: TensorSliceView + ?Sized>(
    backend: SimdBackend,
    weights: &V,
    input: &[f32],
    row_scales: Option<&[f32]>,
    output: &mut [f32],
) -> Result<ExecutionMetrics> {
    matvec_ternary_dense_per_row_with_threads(
        backend,
        weights,
        input,
        row_scales,
        output,
        host_max_threads(),
    )
}

pub(crate) fn matvec_ternary_dense_per_row_with_threads<V: TensorSliceView + ?Sized>(
    backend: SimdBackend,
    weights: &V,
    input: &[f32],
    row_scales: Option<&[f32]>,
    output: &mut [f32],
    max_threads: usize,
) -> Result<ExecutionMetrics> {
    if !is_backend_supported(backend) {
        return Err(InferentError::InvalidConfig(format!(
            "SIMD backend '{}' is not supported on this CPU",
            backend.as_str()
        )));
    }
    let (rows, cols, row_stride, tensor_scale) = validate_bitlinear_view(weights, output.len())?;
    if input.len() != cols {
        return Err(InferentError::DimensionMismatch(format!(
            "input length {} does not match weight cols {}",
            input.len(),
            cols
        )));
    }
    validate_row_scales(row_scales, rows)?;

    let data = weights.as_bytes();
    let kernel_scale = if row_scales.is_some() {
        1.0f32
    } else {
        tensor_scale
    };
    let work = rows.saturating_mul(cols);
    let chunk_rows = resolve_chunk_rows(rows, work, max_threads);

    if chunk_rows >= rows {
        dispatch_dense_raw(backend, data, rows, row_stride, kernel_scale, input, output);
        if let Some(scales) = row_scales {
            for (out_slot, &sc) in output.iter_mut().zip(scales.iter()) {
                *out_slot *= sc;
            }
        }
    } else {
        parallel_for_chunks_mut(output, chunk_rows, |row_start, out_chunk| {
            let chunk_len = out_chunk.len();
            let data_chunk =
                &data[row_start * row_stride..(row_start + chunk_len) * row_stride];
            dispatch_dense_raw(
                backend,
                data_chunk,
                chunk_len,
                row_stride,
                kernel_scale,
                input,
                out_chunk,
            );
            if let Some(scales) = row_scales {
                for (out_slot, &sc) in out_chunk
                    .iter_mut()
                    .zip(scales[row_start..row_start + chunk_len].iter())
                {
                    *out_slot *= sc;
                }
            }
        });
    }

    let total_synapses = (rows as u64).saturating_mul(cols as u64);
    Ok(ExecutionMetrics {
        total_synapses,
        active_spikes: 0,
        skipped_zero_ops: 0,
        ternary_add_subs: total_synapses,
        backend_id: backend as u32,
    })
}

/// Fused multi-plane 1.58-bit balanced-ternary dense matrix-vector projection:
/// `output[r] = sum_{p=0..planes.len()} scale_p[r] * dot_ternary(W_p[r, :], input)`.
///
/// Executes all planes inside a single persistent worker-pool barrier per projection so
/// `input` stays resident in L1 cache and zero threads are spawned.
pub fn matvec_ternary_planes_dense<V: TensorSliceView>(
    backend: SimdBackend,
    planes: &[(&V, Option<&[f32]>)],
    input: &[f32],
    output: &mut [f32],
) -> Result<ExecutionMetrics> {
    if planes.is_empty() {
        return Err(InferentError::InvalidConfig(
            "matvec_ternary_planes_dense requires at least one plane".into(),
        ));
    }
    if planes.len() == 1 {
        return matvec_ternary_dense_per_row(backend, planes[0].0, input, planes[0].1, output);
    }
    if !is_backend_supported(backend) {
        return Err(InferentError::InvalidConfig(format!(
            "SIMD backend '{}' is not supported on this CPU",
            backend.as_str()
        )));
    }

    let (rows, cols, _, _) = validate_bitlinear_view(planes[0].0, output.len())?;
    if input.len() != cols {
        return Err(InferentError::DimensionMismatch(format!(
            "input length {} does not match weight cols {}",
            input.len(),
            cols
        )));
    }

    type ValidatedPlane<'a> = (&'a [u8], usize, f32, Option<&'a [f32]>);
    let mut validated: Vec<ValidatedPlane<'_>> = Vec::with_capacity(planes.len());
    for &(w, rscales) in planes {
        let (p_rows, p_cols, p_stride, p_scale) = validate_bitlinear_view(w, output.len())?;
        if p_rows != rows || p_cols != cols {
            return Err(InferentError::DimensionMismatch(format!(
                "plane shape ({p_rows}x{p_cols}) does not match base plane ({rows}x{cols})"
            )));
        }
        validate_row_scales(rscales, rows)?;
        validated.push((w.as_bytes(), p_stride, p_scale, rscales));
    }

    let num_planes = validated.len();
    let work = rows.saturating_mul(cols).saturating_mul(num_planes);
    let chunk_rows = resolve_chunk_rows(rows, work, pool_threads());

    let run_chunk = |row_start: usize, out_chunk: &mut [f32]| {
        let chunk_len = out_chunk.len();
        let mut tmp = vec![0.0f32; chunk_len];
        for (p_idx, &(data, row_stride, tensor_scale, rscales)) in validated.iter().enumerate() {
            let kernel_scale = if rscales.is_some() { 1.0 } else { tensor_scale };
            let data_chunk = &data[row_start * row_stride..(row_start + chunk_len) * row_stride];
            if p_idx == 0 {
                dispatch_dense_raw(
                    backend,
                    data_chunk,
                    chunk_len,
                    row_stride,
                    kernel_scale,
                    input,
                    out_chunk,
                );
                if let Some(scales) = rscales {
                    for (slot, &sc) in out_chunk
                        .iter_mut()
                        .zip(scales[row_start..row_start + chunk_len].iter())
                    {
                        *slot *= sc;
                    }
                }
            } else {
                dispatch_dense_raw(
                    backend,
                    data_chunk,
                    chunk_len,
                    row_stride,
                    kernel_scale,
                    input,
                    &mut tmp,
                );
                if let Some(scales) = rscales {
                    for ((slot, &t), &sc) in out_chunk
                        .iter_mut()
                        .zip(tmp.iter())
                        .zip(scales[row_start..row_start + chunk_len].iter())
                    {
                        *slot += t * sc;
                    }
                } else {
                    for (slot, &t) in out_chunk.iter_mut().zip(tmp.iter()) {
                        *slot += t;
                    }
                }
            }
        }
    };

    if chunk_rows >= rows {
        run_chunk(0, output);
    } else {
        parallel_for_chunks_mut(output, chunk_rows, run_chunk);
    }

    let total_synapses = (rows as u64)
        .saturating_mul(cols as u64)
        .saturating_mul(num_planes as u64);
    Ok(ExecutionMetrics {
        total_synapses,
        active_spikes: 0,
        skipped_zero_ops: 0,
        ternary_add_subs: total_synapses,
        backend_id: backend as u32,
    })
}

/// Fused multi-plane event-driven sparse spike accumulation across `1..=K` ternary planes.
pub fn accumulate_spikes_planes<V: TensorSliceView>(
    backend: SimdBackend,
    planes: &[(&V, Option<&[f32]>)],
    spikes: &[SpikeEvent],
    output: &mut [f32],
) -> Result<ExecutionMetrics> {
    if planes.is_empty() {
        return Err(InferentError::InvalidConfig(
            "accumulate_spikes_planes requires at least one plane".into(),
        ));
    }
    if planes.len() == 1 {
        return accumulate_spikes_into_per_row(backend, planes[0].0, spikes, planes[0].1, output);
    }
    if !is_backend_supported(backend) {
        return Err(InferentError::InvalidConfig(format!(
            "SIMD backend '{}' is not supported on this CPU",
            backend.as_str()
        )));
    }
    let (rows, cols, _, _) = validate_bitlinear_view(planes[0].0, output.len())?;

    type ValidatedPlane<'a> = (&'a [u8], usize, f32, Option<&'a [f32]>);
    let mut validated: Vec<ValidatedPlane<'_>> = Vec::with_capacity(planes.len());
    for &(w, rscales) in planes {
        let (p_rows, p_cols, p_stride, p_scale) = validate_bitlinear_view(w, output.len())?;
        if p_rows != rows || p_cols != cols {
            return Err(InferentError::DimensionMismatch(format!(
                "plane shape ({p_rows}x{p_cols}) does not match base plane ({rows}x{cols})"
            )));
        }
        validate_row_scales(rscales, rows)?;
        validated.push((w.as_bytes(), p_stride, p_scale, rscales));
    }

    let mut active_spikes: u64 = 0;
    for spike in spikes {
        match spike.polarity {
            0 => continue,
            1 | -1 => {
                let col = spike.index as usize;
                if col >= cols {
                    return Err(InferentError::OutOfBounds {
                        offset: col,
                        end: col.saturating_add(1),
                        available: cols,
                    });
                }
                active_spikes = active_spikes.saturating_add(1);
            }
            other => {
                return Err(InferentError::InvalidConfig(format!(
                    "invalid spike polarity {} at neuron index {} (expected -1, 0, or +1)",
                    other, spike.index
                )));
            }
        }
    }

    let num_planes = validated.len() as u64;
    let total_synapses = (rows as u64)
        .saturating_mul(cols as u64)
        .saturating_mul(num_planes);
    if active_spikes == 0 {
        output.fill(0.0);
        return Ok(ExecutionMetrics {
            total_synapses,
            active_spikes: 0,
            skipped_zero_ops: total_synapses,
            ternary_add_subs: 0,
            backend_id: backend as u32,
        });
    }

    let work = rows
        .saturating_mul(usize::try_from(active_spikes).unwrap_or(usize::MAX))
        .saturating_mul(validated.len());
    let chunk_rows = resolve_chunk_rows(rows, work, pool_threads());

    let run_chunk = |row_start: usize, out_chunk: &mut [f32]| {
        let chunk_len = out_chunk.len();
        let mut tmp = vec![0.0f32; chunk_len];
        for (p_idx, &(data, row_stride, tensor_scale, rscales)) in validated.iter().enumerate() {
            let kernel_scale = if rscales.is_some() { 1.0 } else { tensor_scale };
            let data_chunk = &data[row_start * row_stride..(row_start + chunk_len) * row_stride];
            if p_idx == 0 {
                dispatch_spikes_raw(
                    backend,
                    data_chunk,
                    chunk_len,
                    row_stride,
                    kernel_scale,
                    spikes,
                    out_chunk,
                );
                if let Some(scales) = rscales {
                    for (slot, &sc) in out_chunk
                        .iter_mut()
                        .zip(scales[row_start..row_start + chunk_len].iter())
                    {
                        *slot *= sc;
                    }
                }
            } else {
                dispatch_spikes_raw(
                    backend,
                    data_chunk,
                    chunk_len,
                    row_stride,
                    kernel_scale,
                    spikes,
                    &mut tmp,
                );
                if let Some(scales) = rscales {
                    for ((slot, &t), &sc) in out_chunk
                        .iter_mut()
                        .zip(tmp.iter())
                        .zip(scales[row_start..row_start + chunk_len].iter())
                    {
                        *slot += t * sc;
                    }
                } else {
                    for (slot, &t) in out_chunk.iter_mut().zip(tmp.iter()) {
                        *slot += t;
                    }
                }
            }
        }
    };

    if chunk_rows >= rows {
        run_chunk(0, output);
    } else {
        parallel_for_chunks_mut(output, chunk_rows, run_chunk);
    }

    let ternary_add_subs = (rows as u64)
        .saturating_mul(active_spikes)
        .saturating_mul(num_planes);
    let skipped_zero_ops = total_synapses.saturating_sub(ternary_add_subs);
    Ok(ExecutionMetrics {
        total_synapses,
        active_spikes,
        skipped_zero_ops,
        ternary_add_subs,
        backend_id: backend as u32,
    })
}

/// Event-driven sparse spike-driven ternary synaptic accumulation with optional per-row scales
/// and deterministic 16-row-aligned persistent worker-pool parallelism:
/// - When `row_scales` is `Some(scales)`, `output[r] = scales[r] * sum_{s active}(s.polarity * W[r, s.index])`.
/// - When `row_scales` is `None`, `output[r] = weights.scale() * sum_{s active}(s.polarity * W[r, s.index])`.
///
/// Output and [`ExecutionMetrics`] are bit-identical to single-threaded execution.
pub fn accumulate_spikes_into_per_row<V: TensorSliceView + ?Sized>(
    backend: SimdBackend,
    weights: &V,
    spikes: &[SpikeEvent],
    row_scales: Option<&[f32]>,
    output: &mut [f32],
) -> Result<ExecutionMetrics> {
    accumulate_spikes_into_per_row_with_threads(
        backend,
        weights,
        spikes,
        row_scales,
        output,
        host_max_threads(),
    )
}

pub(crate) fn accumulate_spikes_into_per_row_with_threads<V: TensorSliceView + ?Sized>(
    backend: SimdBackend,
    weights: &V,
    spikes: &[SpikeEvent],
    row_scales: Option<&[f32]>,
    output: &mut [f32],
    max_threads: usize,
) -> Result<ExecutionMetrics> {
    if !is_backend_supported(backend) {
        return Err(InferentError::InvalidConfig(format!(
            "SIMD backend '{}' is not supported on this CPU",
            backend.as_str()
        )));
    }
    let (rows, cols, row_stride, tensor_scale) = validate_bitlinear_view(weights, output.len())?;
    // Validate row_scales BEFORE the zero-spike fast path so malformed scales never slip through.
    validate_row_scales(row_scales, rows)?;

    let mut active_spikes: u64 = 0;
    for spike in spikes {
        match spike.polarity {
            0 => continue,
            1 | -1 => {
                let col = spike.index as usize;
                if col >= cols {
                    return Err(InferentError::OutOfBounds {
                        offset: col,
                        end: col.saturating_add(1),
                        available: cols,
                    });
                }
                active_spikes = active_spikes.saturating_add(1);
            }
            other => {
                return Err(InferentError::InvalidConfig(format!(
                    "invalid spike polarity {} at neuron index {} (expected -1, 0, or +1)",
                    other, spike.index
                )));
            }
        }
    }

    let total_synapses = (rows as u64).saturating_mul(cols as u64);
    if active_spikes == 0 {
        output.fill(0.0);
        return Ok(ExecutionMetrics {
            total_synapses,
            active_spikes: 0,
            skipped_zero_ops: total_synapses,
            ternary_add_subs: 0,
            backend_id: backend as u32,
        });
    }

    let data = weights.as_bytes();
    let kernel_scale = if row_scales.is_some() {
        1.0f32
    } else {
        tensor_scale
    };
    let work = rows.saturating_mul(usize::try_from(active_spikes).unwrap_or(usize::MAX));
    let chunk_rows = resolve_chunk_rows(rows, work, max_threads);

    if chunk_rows >= rows {
        dispatch_spikes_raw(backend, data, rows, row_stride, kernel_scale, spikes, output);
        if let Some(scales) = row_scales {
            for (out_slot, &sc) in output.iter_mut().zip(scales.iter()) {
                *out_slot *= sc;
            }
        }
    } else {
        parallel_for_chunks_mut(output, chunk_rows, |row_start, out_chunk| {
            let chunk_len = out_chunk.len();
            let data_chunk =
                &data[row_start * row_stride..(row_start + chunk_len) * row_stride];
            dispatch_spikes_raw(
                backend,
                data_chunk,
                chunk_len,
                row_stride,
                kernel_scale,
                spikes,
                out_chunk,
            );
            if let Some(scales) = row_scales {
                for (out_slot, &sc) in out_chunk
                    .iter_mut()
                    .zip(scales[row_start..row_start + chunk_len].iter())
                {
                    *out_slot *= sc;
                }
            }
        });
    }

    let ternary_add_subs = (rows as u64).saturating_mul(active_spikes);
    let skipped_zero_ops = total_synapses.saturating_sub(ternary_add_subs);
    Ok(ExecutionMetrics {
        total_synapses,
        active_spikes,
        skipped_zero_ops,
        ternary_add_subs,
        backend_id: backend as u32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitlinear::{pack_ternary_matrix_aligned, pack_ternary_row};
    use inferent_core::{TensorShape, TernaryWeight};
    use inferent_memory::MappedTensorSlice;

    const EDGE_WIDTHS: &[usize] = &[1, 3, 4, 7, 15, 16, 31, 32, 63, 64, 129, 256, 513];

    fn deterministic_weights(rows: usize, cols: usize, seed: usize) -> Vec<TernaryWeight> {
        let mut out = Vec::with_capacity(rows * cols);
        let mut state: u64 = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A;
        for _ in 0..(rows * cols) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let tw = match state % 3 {
                0 => TernaryWeight::Zero,
                1 => TernaryWeight::PosOne,
                _ => TernaryWeight::NegOne,
            };
            out.push(tw);
        }
        out
    }

    fn deterministic_inputs(cols: usize, seed: usize, integer_only: bool) -> Vec<f32> {
        let mut out = Vec::with_capacity(cols);
        let mut state: u64 = (seed as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0x1234_5678;
        for _ in 0..cols {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            if integer_only {
                let v = ((state % 7) as i32) - 3; // {-3, -2, -1, 0, 1, 2, 3}
                out.push(v as f32);
            } else {
                let unit = ((state & 0xFFFF) as f32) / 65535.0;
                out.push((unit * 4.0) - 2.0);
            }
        }
        out
    }

    #[test]
    fn runtime_backend_detection_matches_host_capabilities() {
        let active = detect_backend();
        assert!(is_backend_supported(active));
        assert!(is_backend_supported(SimdBackend::Scalar));

        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
            {
                assert_eq!(active, SimdBackend::Avx512);
            } else if std::is_x86_feature_detected!("avx2") {
                assert_eq!(active, SimdBackend::Avx2);
            } else {
                assert_eq!(active, SimdBackend::Scalar);
            }
        }
    }

    #[test]
    fn simd_vs_scalar_dot_exact_and_fractional_parity_across_edge_widths() {
        let active = detect_backend();

        // Empty row check
        assert_eq!(dot_ternary_f32(SimdBackend::Scalar, &[], &[]).unwrap(), 0.0);
        assert_eq!(dot_ternary_f32(active, &[], &[]).unwrap(), 0.0);

        for &width in EDGE_WIDTHS {
            let weights = deterministic_weights(1, width, width + 17);
            let packed = pack_ternary_row(&weights);

            // 1. Exact integer-valued f32 inputs: bit-for-bit exact parity.
            let int_in = deterministic_inputs(width, width + 101, true);
            let scalar_exact = dot_ternary_f32(SimdBackend::Scalar, &packed, &int_in).unwrap();
            let simd_exact = dot_ternary_f32(active, &packed, &int_in).unwrap();
            assert_eq!(
                simd_exact, scalar_exact,
                "exact dot mismatch at width={width} on backend={}",
                active.as_str()
            );

            // 2. Fractional f32 inputs: tolerance <= 1e-5.
            let frac_in = deterministic_inputs(width, width + 203, false);
            let scalar_frac = dot_ternary_f32(SimdBackend::Scalar, &packed, &frac_in).unwrap();
            let simd_frac = dot_ternary_f32(active, &packed, &frac_in).unwrap();
            assert!(
                (simd_frac - scalar_frac).abs() <= 1e-5,
                "fractional dot mismatch at width={width}: simd={simd_frac} vs scalar={scalar_frac}"
            );
        }
    }

    #[test]
    fn simd_vs_scalar_matvec_parity_across_edge_widths_and_rows() {
        let active = detect_backend();
        let row_counts = [1usize, 3, 7, 8, 9, 15, 16, 17];

        for (case_idx, &cols) in EDGE_WIDTHS.iter().enumerate() {
            let rows = row_counts[case_idx % row_counts.len()];
            let weights = deterministic_weights(rows, cols, case_idx + 99);
            let (packed, stride) = pack_ternary_matrix_aligned(&weights, rows, cols).unwrap();
            let scale = 0.375f32;
            let tensor = MappedTensorSlice::from_borrowed(
                "parity.w",
                DType::Bit1_58,
                TensorShape::matrix(rows, cols).unwrap(),
                &packed,
                stride,
                scale,
            )
            .unwrap();

            // Integer inputs -> bit-for-bit exact match (scale 0.375 is exact binary fraction 3/8).
            let int_in = deterministic_inputs(cols, case_idx + 313, true);
            let mut out_scalar = vec![0.0f32; rows];
            let mut out_simd = vec![0.0f32; rows];
            let m_scalar =
                matvec_ternary_dense(SimdBackend::Scalar, &tensor, &int_in, &mut out_scalar)
                    .unwrap();
            let m_simd = matvec_ternary_dense(active, &tensor, &int_in, &mut out_simd).unwrap();
            assert_eq!(out_simd, out_scalar, "exact matvec mismatch for {rows}x{cols}");
            assert_eq!(m_scalar.total_synapses, (rows * cols) as u64);
            assert_eq!(m_simd.backend_id, active as u32);

            // Fractional inputs -> within 1e-5.
            let frac_in = deterministic_inputs(cols, case_idx + 509, false);
            matvec_ternary_dense(SimdBackend::Scalar, &tensor, &frac_in, &mut out_scalar).unwrap();
            matvec_ternary_dense(active, &tensor, &frac_in, &mut out_simd).unwrap();
            for r in 0..rows {
                assert!(
                    (out_simd[r] - out_scalar[r]).abs() <= 1e-5,
                    "fractional matvec mismatch at {rows}x{cols} row={r}: {} vs {}",
                    out_simd[r],
                    out_scalar[r]
                );
            }
        }
    }

    #[test]
    fn reserved_0b11_codes_treated_as_zero_by_both_simd_and_scalar() {
        let active = detect_backend();
        let cols = 37;
        // Fill packed row with 0b11 in every other lane, +1/-1 in others.
        let mut packed = vec![0b11_10_11_01u8; packed_row_bytes(cols)];
        packed[0] = 0b11_11_11_11; // all reserved
        let input = deterministic_inputs(cols, 777, false);

        let s_scalar = dot_ternary_f32(SimdBackend::Scalar, &packed, &input).unwrap();
        let s_simd = dot_ternary_f32(active, &packed, &input).unwrap();
        assert!((s_simd - s_scalar).abs() <= 1e-5);
    }

    #[test]
    fn sparse_zero_spikes_skip_100_percent_synaptic_ops() {
        let active = detect_backend();
        let rows = 19;
        let cols = 64;
        let weights = deterministic_weights(rows, cols, 12);
        let (packed, stride) = pack_ternary_matrix_aligned(&weights, rows, cols).unwrap();
        let tensor = MappedTensorSlice::from_borrowed(
            "sparse.zero",
            DType::Bit1_58,
            TensorShape::matrix(rows, cols).unwrap(),
            &packed,
            stride,
            0.75,
        )
        .unwrap();

        // Pre-fill with sentinel values to ensure zero-spike fast path overwrites output cleanly.
        let mut out = vec![123.456f32; rows];
        let metrics = accumulate_spikes_into(active, &tensor, &[], &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0.0));
        assert_eq!(metrics.total_synapses, (rows * cols) as u64);
        assert_eq!(metrics.active_spikes, 0);
        assert_eq!(metrics.skipped_zero_ops, metrics.total_synapses);
        assert_eq!(metrics.ternary_add_subs, 0);
        assert_eq!(metrics.sparsity_ratio(), 1.0);

        // Spikes with polarity == 0 must also be completely skipped.
        let inactive_spikes = [
            SpikeEvent {
                index: 0,
                polarity: 0,
                timestamp: 1,
            },
            SpikeEvent {
                index: 63,
                polarity: 0,
                timestamp: 1,
            },
        ];
        out.fill(-99.0);
        let m2 = accumulate_spikes_into(active, &tensor, &inactive_spikes, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0.0));
        assert_eq!(m2.skipped_zero_ops, m2.total_synapses);
        assert_eq!(m2.ternary_add_subs, 0);
        assert_eq!(m2.active_spikes, 0);
    }

    #[test]
    fn sparse_spikes_match_dense_ternary_projection_and_simd_scalar_parity() {
        let active = detect_backend();
        let row_counts = [1usize, 3, 7, 8, 9, 15, 16, 17, 33];

        for (case_idx, &cols) in EDGE_WIDTHS.iter().enumerate() {
            let rows = row_counts[case_idx % row_counts.len()];
            let weights = deterministic_weights(rows, cols, case_idx + 404);
            let (packed, stride) = pack_ternary_matrix_aligned(&weights, rows, cols).unwrap();
            let scale = 0.625f32;
            let tensor = MappedTensorSlice::from_borrowed(
                "sparse.parity",
                DType::Bit1_58,
                TensorShape::matrix(rows, cols).unwrap(),
                &packed,
                stride,
                scale,
            )
            .unwrap();

            // Build sparse spikes (~15% active) + matching {-1.0, 0.0, +1.0} dense input vector.
            let mut spikes = Vec::new();
            let mut dense_input = vec![0.0f32; cols];
            let mut expected_active = 0u64;
            for col in (0..cols).step_by(7) {
                let pol: i8 = if (col + case_idx) % 2 == 0 { 1 } else { -1 };
                spikes.push(SpikeEvent {
                    index: col as u32,
                    polarity: pol,
                    timestamp: case_idx as u32,
                });
                dense_input[col] = pol as f32;
                expected_active += 1;
            }
            // Inject an inert polarity=0 event to ensure it is ignored.
            spikes.push(SpikeEvent {
                index: 0,
                polarity: 0,
                timestamp: case_idx as u32,
            });

            let mut out_dense = vec![0.0f32; rows];
            let mut out_sparse_scalar = vec![0.0f32; rows];
            let mut out_sparse_simd = vec![0.0f32; rows];

            matvec_ternary_dense(active, &tensor, &dense_input, &mut out_dense).unwrap();
            let ms_scalar = accumulate_spikes_into(
                SimdBackend::Scalar,
                &tensor,
                &spikes,
                &mut out_sparse_scalar,
            )
            .unwrap();
            let ms_simd =
                accumulate_spikes_into(active, &tensor, &spikes, &mut out_sparse_simd).unwrap();

            // Exact bit-for-bit equality across dense ternary, scalar sparse, and SIMD sparse.
            assert_eq!(out_sparse_simd, out_sparse_scalar, "sparse SIMD vs scalar {rows}x{cols}");
            assert_eq!(out_sparse_simd, out_dense, "sparse vs dense ternary {rows}x{cols}");

            let total_synapses = (rows * cols) as u64;
            let expected_ops = (rows as u64) * expected_active;
            assert_eq!(ms_simd.total_synapses, total_synapses);
            assert_eq!(ms_simd.active_spikes, expected_active);
            assert_eq!(ms_simd.ternary_add_subs, expected_ops);
            assert_eq!(ms_simd.skipped_zero_ops, total_synapses - expected_ops);
            assert_eq!(ms_scalar.ternary_add_subs, expected_ops);
        }
    }

    #[test]
    fn sparse_spikes_reject_oob_index_and_invalid_polarity() {
        let weights = vec![TernaryWeight::PosOne; 8];
        let (packed, stride) = pack_ternary_matrix_aligned(&weights, 2, 4).unwrap();
        let tensor = MappedTensorSlice::from_borrowed(
            "bounds.w",
            DType::Bit1_58,
            TensorShape::matrix(2, 4).unwrap(),
            &packed,
            stride,
            1.0,
        )
        .unwrap();

        let mut out = [0.0f32; 2];
        let oob = [SpikeEvent {
            index: 4,
            polarity: 1,
            timestamp: 0,
        }];
        assert!(matches!(
            accumulate_spikes_into(SimdBackend::Scalar, &tensor, &oob, &mut out),
            Err(InferentError::OutOfBounds { .. })
        ));

        let bad_pol = [SpikeEvent {
            index: 1,
            polarity: 2,
            timestamp: 0,
        }];
        assert!(matches!(
            accumulate_spikes_into(SimdBackend::Scalar, &tensor, &bad_pol, &mut out),
            Err(InferentError::InvalidConfig(_))
        ));
    }

    #[test]
    fn unpadded_row_stride_dense_and_sparse_parity() {
        let active = detect_backend();
        let rows = 11;
        let cols = 35; // packed_row_bytes = 9 (not 64-byte aligned)
        let packed_stride = packed_row_bytes(cols);
        assert_eq!(packed_stride, 9);

        let weights = deterministic_weights(rows, cols, 808);
        let mut tightly_packed = Vec::with_capacity(rows * packed_stride);
        for r in 0..rows {
            tightly_packed.extend_from_slice(&pack_ternary_row(&weights[r * cols..(r + 1) * cols]));
        }

        let tensor = MappedTensorSlice::from_borrowed(
            "tight.w",
            DType::Bit1_58,
            TensorShape::matrix(rows, cols).unwrap(),
            &tightly_packed,
            packed_stride,
            0.5,
        )
        .unwrap();

        let input = deterministic_inputs(cols, 909, true);
        let mut out_scalar = vec![0.0f32; rows];
        let mut out_simd = vec![0.0f32; rows];
        matvec_ternary_dense(SimdBackend::Scalar, &tensor, &input, &mut out_scalar).unwrap();
        matvec_ternary_dense(active, &tensor, &input, &mut out_simd).unwrap();
        assert_eq!(out_simd, out_scalar);

        let spikes = [
            SpikeEvent {
                index: 0,
                polarity: 1,
                timestamp: 0,
            },
            SpikeEvent {
                index: 17,
                polarity: -1,
                timestamp: 0,
            },
            SpikeEvent {
                index: 34,
                polarity: 1,
                timestamp: 0,
            },
        ];
        accumulate_spikes_into(SimdBackend::Scalar, &tensor, &spikes, &mut out_scalar).unwrap();
        accumulate_spikes_into(active, &tensor, &spikes, &mut out_simd).unwrap();
        assert_eq!(out_simd, out_scalar);
    }

    #[test]
    fn parallel_vs_single_thread_bit_identical_dense_and_sparse() {
        let active = detect_backend();
        let backends = if active == SimdBackend::Scalar {
            vec![SimdBackend::Scalar]
        } else {
            vec![SimdBackend::Scalar, active]
        };

        // Test both 16-aligned (256x512) and irregular non-multiple-of-16 (273x319) shapes
        // large enough to trigger parallel row chunking (rows*cols >= 65536 and rows*spikes >= 65536).
        for &(rows, cols) in &[(256usize, 512usize), (273usize, 319usize)] {
            let weights = deterministic_weights(rows, cols, rows * 7 + cols);
            let (packed, stride) = pack_ternary_matrix_aligned(&weights, rows, cols).unwrap();
            let tensor = MappedTensorSlice::from_borrowed(
                "par.w",
                DType::Bit1_58,
                TensorShape::matrix(rows, cols).unwrap(),
                &packed,
                stride,
                0.75,
            )
            .unwrap();

            let input = deterministic_inputs(cols, rows + 31, false);
            let row_scales: Vec<f32> = (0..rows)
                .map(|r| if r % 29 == 0 { 0.0 } else { 0.05 * ((r % 17) as f32 + 1.0) })
                .collect();

            // ~260 active spikes so rows * active_spikes >= 65_536 triggers parallel sparse chunks!
            let mut spikes = Vec::new();
            let mut expected_active = 0u64;
            for col in 0..cols {
                if col % 5 != 0 {
                    spikes.push(SpikeEvent {
                        index: col as u32,
                        polarity: if col % 2 == 0 { 1 } else { -1 },
                        timestamp: 1,
                    });
                    expected_active += 1;
                }
            }
            assert!(rows * (expected_active as usize) >= PARALLEL_MIN_WORK);

            for &backend in &backends {
                for scales_opt in [None, Some(row_scales.as_slice())] {
                    let mut out_1t = vec![0.0f32; rows];
                    let mut out_4t = vec![0.0f32; rows];
                    let m_1t = matvec_ternary_dense_per_row_with_threads(
                        backend,
                        &tensor,
                        &input,
                        scales_opt,
                        &mut out_1t,
                        1,
                    )
                    .unwrap();
                    let m_4t = matvec_ternary_dense_per_row_with_threads(
                        backend,
                        &tensor,
                        &input,
                        scales_opt,
                        &mut out_4t,
                        4,
                    )
                    .unwrap();
                    assert_eq!(m_1t, m_4t);
                    for r in 0..rows {
                        assert_eq!(
                            out_1t[r].to_bits(),
                            out_4t[r].to_bits(),
                            "dense parallel mismatch {rows}x{cols} row={r} backend={}",
                            backend.as_str()
                        );
                    }

                    let mut sp_1t = vec![0.0f32; rows];
                    let mut sp_4t = vec![0.0f32; rows];
                    let ms_1t = accumulate_spikes_into_per_row_with_threads(
                        backend,
                        &tensor,
                        &spikes,
                        scales_opt,
                        &mut sp_1t,
                        1,
                    )
                    .unwrap();
                    let ms_4t = accumulate_spikes_into_per_row_with_threads(
                        backend,
                        &tensor,
                        &spikes,
                        scales_opt,
                        &mut sp_4t,
                        4,
                    )
                    .unwrap();
                    assert_eq!(ms_1t, ms_4t);
                    assert_eq!(ms_4t.active_spikes, expected_active);
                    assert_eq!(
                        ms_4t.skipped_zero_ops + ms_4t.ternary_add_subs,
                        ms_4t.total_synapses
                    );
                    for r in 0..rows {
                        assert_eq!(
                            sp_1t[r].to_bits(),
                            sp_4t[r].to_bits(),
                            "sparse parallel mismatch {rows}x{cols} row={r} backend={}",
                            backend.as_str()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn per_row_sparse_zero_spikes_fast_path_zeroes_output() {
        let active = detect_backend();
        let rows = 128;
        let cols = 64;
        let weights = deterministic_weights(rows, cols, 55);
        let (packed, stride) = pack_ternary_matrix_aligned(&weights, rows, cols).unwrap();
        let tensor = MappedTensorSlice::from_borrowed(
            "par.zero",
            DType::Bit1_58,
            TensorShape::matrix(rows, cols).unwrap(),
            &packed,
            stride,
            2.0,
        )
        .unwrap();

        let scales = vec![0.5f32; rows];
        let mut out = vec![99.5f32; rows];
        let metrics =
            accumulate_spikes_into_per_row(active, &tensor, &[], Some(&scales), &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0.0));
        assert_eq!(metrics.total_synapses, (rows * cols) as u64);
        assert_eq!(metrics.active_spikes, 0);
        assert_eq!(metrics.skipped_zero_ops, metrics.total_synapses);
        assert_eq!(metrics.ternary_add_subs, 0);
    }
}

