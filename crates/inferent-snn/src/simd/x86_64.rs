//! `x86_64` SIMD kernels (AVX2 and AVX-512) for multiplication-free 1.58-bit
//! ternary dot products and event-driven sparse spike accumulation.
//!
//! All `unsafe` intrinsics for `x86_64` are strictly isolated inside this module
//! and wrapped behind safe runtime-checked entry points.

#![allow(unsafe_code)]

use core::arch::x86_64::*;

use inferent_core::{packed_row_bytes, SpikeEvent, TernaryWeight};

use super::scalar::dot_ternary_f32_scalar;

/// Returns `true` if the current `x86_64` CPU supports AVX-512F and AVX-512BW.
#[inline]
pub(crate) fn has_avx512() -> bool {
    std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw")
}

/// Returns `true` if the current `x86_64` CPU supports AVX2.
#[inline]
pub(crate) fn has_avx2() -> bool {
    std::is_x86_feature_detected!("avx2")
}

// ============================================================================
// Safe Runtime-Checked Entry Points
// ============================================================================

/// Safe AVX2 ternary dot product entry point. Falls back to scalar if AVX2 is unavailable.
#[inline]
pub(crate) fn dot_ternary_f32_avx2(packed_row: &[u8], input: &[f32]) -> f32 {
    if has_avx2() {
        // SAFETY: `has_avx2()` verified CPU support for AVX2, and caller
        // verified `packed_row.len() >= packed_row_bytes(input.len())`.
        unsafe { dot_ternary_f32_avx2_inner(packed_row, input) }
    } else {
        dot_ternary_f32_scalar(packed_row, input)
    }
}

/// Safe AVX-512 ternary dot product entry point. Falls back to AVX2/scalar if unavailable.
#[inline]
pub(crate) fn dot_ternary_f32_avx512(packed_row: &[u8], input: &[f32]) -> f32 {
    if has_avx512() {
        // SAFETY: `has_avx512()` verified CPU support for AVX-512F + AVX-512BW,
        // and caller verified `packed_row.len() >= packed_row_bytes(input.len())`.
        unsafe { dot_ternary_f32_avx512_inner(packed_row, input) }
    } else {
        dot_ternary_f32_avx2(packed_row, input)
    }
}

/// Safe AVX2 dense ternary matrix-vector entry point.
pub(crate) fn matvec_ternary_dense_avx2(
    data: &[u8],
    rows: usize,
    row_stride: usize,
    scale: f32,
    input: &[f32],
    output: &mut [f32],
) {
    debug_assert!(output.len() >= rows);
    debug_assert!(data.len() >= rows * row_stride);
    debug_assert!(row_stride >= packed_row_bytes(input.len()));

    if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support; slice bounds are validated
        // by `simd::matvec_ternary_dense` before calling this function.
        unsafe {
            matvec_ternary_dense_avx2_inner(data, rows, row_stride, scale, input, output);
        }
    } else {
        super::scalar::matvec_ternary_dense_scalar(data, rows, row_stride, scale, input, output);
    }
}

/// Safe AVX-512 dense ternary matrix-vector entry point.
pub(crate) fn matvec_ternary_dense_avx512(
    data: &[u8],
    rows: usize,
    row_stride: usize,
    scale: f32,
    input: &[f32],
    output: &mut [f32],
) {
    debug_assert!(output.len() >= rows);
    debug_assert!(data.len() >= rows * row_stride);
    debug_assert!(row_stride >= packed_row_bytes(input.len()));

    if has_avx512() {
        // SAFETY: `has_avx512()` verified AVX-512F + AVX-512BW support; slice bounds
        // are validated by `simd::matvec_ternary_dense` before calling this function.
        unsafe {
            matvec_ternary_dense_avx512_inner(data, rows, row_stride, scale, input, output);
        }
    } else {
        matvec_ternary_dense_avx2(data, rows, row_stride, scale, input, output);
    }
}

/// Safe AVX2 event-driven sparse spike accumulation entry point.
pub(crate) fn accumulate_spikes_avx2(
    data: &[u8],
    rows: usize,
    row_stride: usize,
    scale: f32,
    spikes: &[SpikeEvent],
    output: &mut [f32],
) {
    debug_assert!(output.len() >= rows);
    debug_assert!(data.len() >= rows * row_stride);

    if has_avx2() {
        // SAFETY: `has_avx2()` verified AVX2 support; spike indices and slice bounds
        // are validated by `simd::accumulate_spikes_into` prior to invocation.
        unsafe {
            accumulate_spikes_avx2_inner(data, rows, row_stride, scale, spikes, output);
        }
    } else {
        super::scalar::accumulate_spikes_scalar(data, rows, row_stride, scale, spikes, output);
    }
}

/// Safe AVX-512 event-driven sparse spike accumulation entry point.
pub(crate) fn accumulate_spikes_avx512(
    data: &[u8],
    rows: usize,
    row_stride: usize,
    scale: f32,
    spikes: &[SpikeEvent],
    output: &mut [f32],
) {
    debug_assert!(output.len() >= rows);
    debug_assert!(data.len() >= rows * row_stride);

    if has_avx512() {
        // SAFETY: `has_avx512()` verified AVX-512F + AVX-512BW support; spike indices
        // and slice bounds are validated by `simd::accumulate_spikes_into`.
        unsafe {
            accumulate_spikes_avx512_inner(data, rows, row_stride, scale, spikes, output);
        }
    } else {
        accumulate_spikes_avx2(data, rows, row_stride, scale, spikes, output);
    }
}

// ============================================================================
// AVX2 Kernel Implementations
// ============================================================================

/// Horizontal sum of 8 `f32` lanes in a `__m256` vector.
///
/// # Safety
/// Caller must guarantee the CPU supports AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let total = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(total)
}

/// AVX2 multiplication-free ternary dot product processing 16 weights (4 packed bytes)
/// per main loop iteration via conditional add/sub masks.
///
/// # Safety
/// - CPU must support AVX2.
/// - `packed_row.len() >= packed_row_bytes(input.len())`.
#[target_feature(enable = "avx2")]
unsafe fn dot_ternary_f32_avx2_inner(packed_row: &[u8], input: &[f32]) -> f32 {
    let cols = input.len();
    assert!(packed_row.len() >= packed_row_bytes(cols));

    let in_ptr = input.as_ptr();
    let w_ptr = packed_row.as_ptr();

    let shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    let mask3 = _mm256_set1_epi32(0b11);
    let one = _mm256_set1_epi32(TernaryWeight::BITS_POS_ONE as i32);
    let two = _mm256_set1_epi32(TernaryWeight::BITS_NEG_ONE as i32);
    let mut acc_pos0 = _mm256_setzero_ps();
    let mut acc_neg0 = _mm256_setzero_ps();
    let mut acc_pos1 = _mm256_setzero_ps();
    let mut acc_neg1 = _mm256_setzero_ps();

    let mut col = 0usize;

    // 2x unrolled main loop: 16 weights = 4 packed bytes per iteration.
    while col + 16 <= cols {
        let byte_idx = col >> 2;
        // SAFETY: `col + 16 <= cols` ensures `in_ptr.add(col .. col + 16)` is in bounds
        // of `input` and `byte_idx + 4 <= packed_row_bytes(cols) <= packed_row.len()`.
        // Unaligned loads (`loadu`) permit any byte alignment.
        let (lo16, hi16, x0, x1) = unsafe {
            let b0 = *w_ptr.add(byte_idx) as u32;
            let b1 = *w_ptr.add(byte_idx + 1) as u32;
            let b2 = *w_ptr.add(byte_idx + 2) as u32;
            let b3 = *w_ptr.add(byte_idx + 3) as u32;
            (
                (b0 | (b1 << 8)) as i32,
                (b2 | (b3 << 8)) as i32,
                _mm256_loadu_ps(in_ptr.add(col)),
                _mm256_loadu_ps(in_ptr.add(col + 8)),
            )
        };

        let codes0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(lo16), shifts), mask3);
        let codes1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(hi16), shifts), mask3);

        let pos0 = _mm256_castsi256_ps(_mm256_cmpeq_epi32(codes0, one));
        let neg0 = _mm256_castsi256_ps(_mm256_cmpeq_epi32(codes0, two));
        let pos1 = _mm256_castsi256_ps(_mm256_cmpeq_epi32(codes1, one));
        let neg1 = _mm256_castsi256_ps(_mm256_cmpeq_epi32(codes1, two));

        acc_pos0 = _mm256_add_ps(acc_pos0, _mm256_and_ps(x0, pos0));
        acc_neg0 = _mm256_add_ps(acc_neg0, _mm256_and_ps(x0, neg0));
        acc_pos1 = _mm256_add_ps(acc_pos1, _mm256_and_ps(x1, pos1));
        acc_neg1 = _mm256_add_ps(acc_neg1, _mm256_and_ps(x1, neg1));

        col += 16;
    }

    // Optional single 8-weight block (2 packed bytes).
    if col + 8 <= cols {
        let byte_idx = col >> 2;
        // SAFETY: `col + 8 <= cols` ensures `in_ptr.add(col .. col + 8)` is in bounds
        // and `byte_idx + 2 <= packed_row_bytes(cols) <= packed_row.len()`.
        let (w16, x) = unsafe {
            let b0 = *w_ptr.add(byte_idx) as u32;
            let b1 = *w_ptr.add(byte_idx + 1) as u32;
            ((b0 | (b1 << 8)) as i32, _mm256_loadu_ps(in_ptr.add(col)))
        };

        let codes = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(w16), shifts), mask3);
        let pos = _mm256_castsi256_ps(_mm256_cmpeq_epi32(codes, one));
        let neg = _mm256_castsi256_ps(_mm256_cmpeq_epi32(codes, two));

        acc_pos0 = _mm256_add_ps(acc_pos0, _mm256_and_ps(x, pos));
        acc_neg0 = _mm256_add_ps(acc_neg0, _mm256_and_ps(x, neg));
        col += 8;
    }

    let pos_sum = _mm256_add_ps(acc_pos0, acc_pos1);
    let neg_sum = _mm256_add_ps(acc_neg0, acc_neg1);
    // SAFETY: AVX2 is active on this function.
    let mut total = unsafe { hsum256_ps(_mm256_sub_ps(pos_sum, neg_sum)) };

    // Scalar tail for remaining < 8 elements (`col` is a multiple of 8, hence byte-aligned).
    while col < cols {
        let byte = packed_row[col >> 2];
        let code = (byte >> ((col & 3) << 1)) & 0b11;
        let x = input[col];
        match code {
            TernaryWeight::BITS_POS_ONE => total += x,
            TernaryWeight::BITS_NEG_ONE => total -= x,
            _ => {}
        }
        col += 1;
    }

    total
}

/// AVX2 dense ternary matrix-vector product.
///
/// # Safety
/// - CPU must support AVX2.
/// - `output.len() >= rows`, `data.len() >= rows * row_stride`,
///   `row_stride >= packed_row_bytes(input.len())`.
#[target_feature(enable = "avx2")]
unsafe fn matvec_ternary_dense_avx2_inner(
    data: &[u8],
    rows: usize,
    row_stride: usize,
    scale: f32,
    input: &[f32],
    output: &mut [f32],
) {
    for (row, out_slot) in output.iter_mut().enumerate().take(rows) {
        let start = row * row_stride;
        let row_bytes = &data[start..start + row_stride];
        // SAFETY: AVX2 is enabled on this function and `row_bytes.len() == row_stride >= packed_row_bytes(input.len())`.
        let dot = unsafe { dot_ternary_f32_avx2_inner(row_bytes, input) };
        *out_slot = dot * scale;
    }
}

/// AVX2 event-driven sparse spike accumulation processing 8 output rows in parallel.
///
/// # Safety
/// - CPU must support AVX2.
/// - `output.len() >= rows`, `data.len() >= rows * row_stride`.
/// - Every active spike satisfies `(spike.index as usize) / 4 < row_stride`.
#[target_feature(enable = "avx2")]
unsafe fn accumulate_spikes_avx2_inner(
    data: &[u8],
    rows: usize,
    row_stride: usize,
    scale: f32,
    spikes: &[SpikeEvent],
    output: &mut [f32],
) {
    let data_ptr = data.as_ptr();
    let out_ptr = output.as_mut_ptr();

    let mask3 = _mm256_set1_epi32(0b11);
    let one = _mm256_set1_epi32(TernaryWeight::BITS_POS_ONE as i32);
    let two = _mm256_set1_epi32(TernaryWeight::BITS_NEG_ONE as i32);
    let scale_vec = _mm256_set1_ps(scale);

    let mut row = 0usize;
    while row + 8 <= rows {
        let base_offset = row * row_stride;
        let mut acc = _mm256_setzero_si256();

        for spike in spikes {
            if spike.polarity == 0 {
                continue;
            }
            let col = spike.index as usize;
            let byte_idx = col >> 2;
            let shift = ((col & 3) << 1) as i32;

            // SAFETY: Caller validated `row + 8 <= rows`, `rows * row_stride <= data.len()`,
            // and `byte_idx < row_stride`, so all 8 offsets `base_offset + k * row_stride + byte_idx`
            // are strictly within `data`.
            let (b0, b1, b2, b3, b4, b5, b6, b7) = unsafe {
                (
                    *data_ptr.add(base_offset + byte_idx) as i32,
                    *data_ptr.add(base_offset + row_stride + byte_idx) as i32,
                    *data_ptr.add(base_offset + 2 * row_stride + byte_idx) as i32,
                    *data_ptr.add(base_offset + 3 * row_stride + byte_idx) as i32,
                    *data_ptr.add(base_offset + 4 * row_stride + byte_idx) as i32,
                    *data_ptr.add(base_offset + 5 * row_stride + byte_idx) as i32,
                    *data_ptr.add(base_offset + 6 * row_stride + byte_idx) as i32,
                    *data_ptr.add(base_offset + 7 * row_stride + byte_idx) as i32,
                )
            };

            let bytes_v = _mm256_setr_epi32(b0, b1, b2, b3, b4, b5, b6, b7);
            let shifted = _mm256_srlv_epi32(bytes_v, _mm256_set1_epi32(shift));
            let codes = _mm256_and_si256(shifted, mask3);

            // `cmpeq` yields -1 (0xFFFF_FFFF) for match and 0 otherwise.
            let pos_mask = _mm256_cmpeq_epi32(codes, one);
            let neg_mask = _mm256_cmpeq_epi32(codes, two);

            if spike.polarity > 0 {
                // Subtracting -1 adds +1; adding -1 subtracts 1.
                acc = _mm256_sub_epi32(acc, pos_mask);
                acc = _mm256_add_epi32(acc, neg_mask);
            } else {
                acc = _mm256_add_epi32(acc, pos_mask);
                acc = _mm256_sub_epi32(acc, neg_mask);
            }
        }

        let scaled = _mm256_mul_ps(_mm256_cvtepi32_ps(acc), scale_vec);
        // SAFETY: `row + 8 <= rows <= output.len()`, so storing 8 `f32`s via `storeu`
        // at `out_ptr.add(row)` is strictly within bounds.
        unsafe {
            _mm256_storeu_ps(out_ptr.add(row), scaled);
        }

        row += 8;
    }

    // Scalar tail for remaining < 8 rows.
    for (r, out_slot) in output.iter_mut().enumerate().take(rows).skip(row) {
        let row_base = r * row_stride;
        let mut acc: i32 = 0;
        for spike in spikes {
            if spike.polarity == 0 {
                continue;
            }
            let col = spike.index as usize;
            let byte = data[row_base + (col >> 2)];
            let code = (byte >> ((col & 3) << 1)) & 0b11;
            if spike.polarity > 0 {
                match code {
                    TernaryWeight::BITS_POS_ONE => acc += 1,
                    TernaryWeight::BITS_NEG_ONE => acc -= 1,
                    _ => {}
                }
            } else {
                match code {
                    TernaryWeight::BITS_POS_ONE => acc -= 1,
                    TernaryWeight::BITS_NEG_ONE => acc += 1,
                    _ => {}
                }
            }
        }
        *out_slot = (acc as f32) * scale;
    }
}

// ============================================================================
// AVX-512 Kernel Implementations (`avx512f` + `avx512bw`)
// ============================================================================
// Note: AVX-512 intrinsics stabilized in Rust 1.89 while the workspace MSRV
// metadata is pinned at 1.80. These kernels are gated behind runtime CPUID
// detection (`avx512f` + `avx512bw`).

/// Horizontal sum of 16 `f32` lanes in a `__m512` vector using pure AVX-512F + SSE.
///
/// # Safety
/// Caller must guarantee the CPU supports AVX-512F.
#[inline]
#[allow(clippy::incompatible_msrv)]
#[target_feature(enable = "avx512f")]
unsafe fn hsum512_ps(v: __m512) -> f32 {
    let q0 = _mm512_castps512_ps128(v);
    let q1 = _mm512_extractf32x4_ps::<1>(v);
    let q2 = _mm512_extractf32x4_ps::<2>(v);
    let q3 = _mm512_extractf32x4_ps::<3>(v);
    let sum128 = _mm_add_ps(_mm_add_ps(q0, q1), _mm_add_ps(q2, q3));
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let total = _mm_add_ss(sums, shuf2);
    _mm_cvtss_f32(total)
}

/// AVX-512 multiplication-free ternary dot product processing 16 weights (4 packed bytes)
/// per iteration using hardware `__mmask16` predicate masks (`_mm512_mask_add_ps`).
///
/// # Safety
/// - CPU must support AVX-512F and AVX-512BW.
/// - `packed_row.len() >= packed_row_bytes(input.len())`.
#[allow(clippy::incompatible_msrv)]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn dot_ternary_f32_avx512_inner(packed_row: &[u8], input: &[f32]) -> f32 {
    let cols = input.len();
    assert!(packed_row.len() >= packed_row_bytes(cols));

    let in_ptr = input.as_ptr();
    let w_ptr = packed_row.as_ptr();

    let shifts = _mm512_setr_epi32(
        0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
    );
    let mask3 = _mm512_set1_epi32(0b11);
    let one = _mm512_set1_epi32(TernaryWeight::BITS_POS_ONE as i32);
    let two = _mm512_set1_epi32(TernaryWeight::BITS_NEG_ONE as i32);
    let mut acc_pos = _mm512_setzero_ps();
    let mut acc_neg = _mm512_setzero_ps();

    let mut col = 0usize;
    while col + 16 <= cols {
        let byte_idx = col >> 2;
        // SAFETY: `col + 16 <= cols` guarantees `in_ptr.add(col .. col + 16)` is in bounds
        // and `byte_idx + 4 <= packed_row_bytes(cols) <= packed_row.len()`.
        let (packed32, x) = unsafe {
            let b0 = *w_ptr.add(byte_idx) as u32;
            let b1 = *w_ptr.add(byte_idx + 1) as u32;
            let b2 = *w_ptr.add(byte_idx + 2) as u32;
            let b3 = *w_ptr.add(byte_idx + 3) as u32;
            (
                (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)) as i32,
                _mm512_loadu_ps(in_ptr.add(col)),
            )
        };

        let v = _mm512_set1_epi32(packed32);
        let codes = _mm512_and_si512(_mm512_srlv_epi32(v, shifts), mask3);
        let pos_mask: __mmask16 = _mm512_cmpeq_epi32_mask(codes, one);
        let neg_mask: __mmask16 = _mm512_cmpeq_epi32_mask(codes, two);

        acc_pos = _mm512_mask_add_ps(acc_pos, pos_mask, acc_pos, x);
        acc_neg = _mm512_mask_add_ps(acc_neg, neg_mask, acc_neg, x);
        col += 16;
    }

    // SAFETY: AVX-512F is active on this function.
    let mut total = unsafe { hsum512_ps(_mm512_sub_ps(acc_pos, acc_neg)) };

    // Scalar tail for remaining < 16 weights.
    while col < cols {
        let byte = packed_row[col >> 2];
        let code = (byte >> ((col & 3) << 1)) & 0b11;
        let x = input[col];
        match code {
            TernaryWeight::BITS_POS_ONE => total += x,
            TernaryWeight::BITS_NEG_ONE => total -= x,
            _ => {}
        }
        col += 1;
    }

    total
}

/// AVX-512 dense ternary matrix-vector product.
///
/// # Safety
/// - CPU must support AVX-512F and AVX-512BW.
/// - `output.len() >= rows`, `data.len() >= rows * row_stride`,
///   `row_stride >= packed_row_bytes(input.len())`.
#[allow(clippy::incompatible_msrv)]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn matvec_ternary_dense_avx512_inner(
    data: &[u8],
    rows: usize,
    row_stride: usize,
    scale: f32,
    input: &[f32],
    output: &mut [f32],
) {
    for (row, out_slot) in output.iter_mut().enumerate().take(rows) {
        let start = row * row_stride;
        let row_bytes = &data[start..start + row_stride];
        // SAFETY: AVX-512F + AVX-512BW are enabled on this function and bounds are pre-validated.
        let dot = unsafe { dot_ternary_f32_avx512_inner(row_bytes, input) };
        *out_slot = dot * scale;
    }
}

/// AVX-512 event-driven sparse spike accumulation processing 16 output rows in parallel.
///
/// # Safety
/// - CPU must support AVX-512F and AVX-512BW.
/// - `output.len() >= rows`, `data.len() >= rows * row_stride`.
/// - Every active spike satisfies `(spike.index as usize) / 4 < row_stride`.
#[allow(clippy::incompatible_msrv)]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn accumulate_spikes_avx512_inner(
    data: &[u8],
    rows: usize,
    row_stride: usize,
    scale: f32,
    spikes: &[SpikeEvent],
    output: &mut [f32],
) {
    let data_ptr = data.as_ptr();
    let out_ptr = output.as_mut_ptr();

    let mask3 = _mm512_set1_epi32(0b11);
    let one = _mm512_set1_epi32(TernaryWeight::BITS_POS_ONE as i32);
    let two = _mm512_set1_epi32(TernaryWeight::BITS_NEG_ONE as i32);
    let scale_vec = _mm512_set1_ps(scale);

    let mut row = 0usize;
    while row + 16 <= rows {
        let base_offset = row * row_stride;
        let mut acc = _mm512_setzero_si512();

        for spike in spikes {
            if spike.polarity == 0 {
                continue;
            }
            let col = spike.index as usize;
            let byte_idx = col >> 2;
            let shift = ((col & 3) << 1) as i32;

            let mut lanes = [0i32; 16];
            // SAFETY: `row + 16 <= rows`, `rows * row_stride <= data.len()`, and `byte_idx < row_stride`,
            // so every `base_offset + k * row_stride + byte_idx` for `k in 0..16` is in bounds of `data`,
            // and `lanes` contains 16 valid `i32` elements (64 bytes) for `_mm512_loadu_si512`.
            let bytes_v = unsafe {
                for (k, lane) in lanes.iter_mut().enumerate() {
                    *lane = *data_ptr.add(base_offset + k * row_stride + byte_idx) as i32;
                }
                _mm512_loadu_si512(lanes.as_ptr().cast::<__m512i>())
            };

            let shifted = _mm512_srlv_epi32(bytes_v, _mm512_set1_epi32(shift));
            let codes = _mm512_and_si512(shifted, mask3);

            let pos_mask: __mmask16 = _mm512_cmpeq_epi32_mask(codes, one);
            let neg_mask: __mmask16 = _mm512_cmpeq_epi32_mask(codes, two);

            if spike.polarity > 0 {
                acc = _mm512_mask_add_epi32(acc, pos_mask, acc, one);
                acc = _mm512_mask_sub_epi32(acc, neg_mask, acc, one);
            } else {
                acc = _mm512_mask_sub_epi32(acc, pos_mask, acc, one);
                acc = _mm512_mask_add_epi32(acc, neg_mask, acc, one);
            }
        }

        let scaled = _mm512_mul_ps(_mm512_cvtepi32_ps(acc), scale_vec);
        // SAFETY: `row + 16 <= rows <= output.len()`, so storing 16 `f32`s via `storeu`
        // at `out_ptr.add(row)` is strictly within bounds.
        unsafe {
            _mm512_storeu_ps(out_ptr.add(row), scaled);
        }

        row += 16;
    }

    // Scalar tail for remaining < 16 rows.
    for (r, out_slot) in output.iter_mut().enumerate().take(rows).skip(row) {
        let row_base = r * row_stride;
        let mut acc: i32 = 0;
        for spike in spikes {
            if spike.polarity == 0 {
                continue;
            }
            let col = spike.index as usize;
            let byte = data[row_base + (col >> 2)];
            let code = (byte >> ((col & 3) << 1)) & 0b11;
            if spike.polarity > 0 {
                match code {
                    TernaryWeight::BITS_POS_ONE => acc += 1,
                    TernaryWeight::BITS_NEG_ONE => acc -= 1,
                    _ => {}
                }
            } else {
                match code {
                    TernaryWeight::BITS_POS_ONE => acc -= 1,
                    TernaryWeight::BITS_NEG_ONE => acc += 1,
                    _ => {}
                }
            }
        }
        *out_slot = (acc as f32) * scale;
    }
}
