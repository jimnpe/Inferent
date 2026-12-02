//! `aarch64` NEON SIMD kernels for multiplication-free 1.58-bit ternary dot
//! products and event-driven sparse spike accumulation.
//!
//! All `unsafe` intrinsics for `aarch64` are strictly isolated inside this module
//! and wrapped behind safe runtime-checked entry points.

#![allow(unsafe_code)]

use core::arch::aarch64::*;

use inferent_core::{packed_row_bytes, SpikeEvent, TernaryWeight};

use super::scalar::dot_ternary_f32_scalar;

/// Returns `true` if the current `aarch64` CPU supports NEON (standard on ARMv8-A).
#[inline]
pub(crate) fn has_neon() -> bool {
    std::arch::is_aarch64_feature_detected!("neon")
}

/// Safe NEON ternary dot product entry point.
#[inline]
pub(crate) fn dot_ternary_f32_neon(packed_row: &[u8], input: &[f32]) -> f32 {
    if has_neon() {
        // SAFETY: `has_neon()` verified NEON availability, and caller verified
        // `packed_row.len() >= packed_row_bytes(input.len())`.
        unsafe { dot_ternary_f32_neon_inner(packed_row, input) }
    } else {
        dot_ternary_f32_scalar(packed_row, input)
    }
}

/// Safe NEON dense ternary matrix-vector entry point.
pub(crate) fn matvec_ternary_dense_neon(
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

    if has_neon() {
        // SAFETY: `has_neon()` verified NEON availability; bounds are validated by
        // `simd::matvec_ternary_dense`.
        unsafe {
            matvec_ternary_dense_neon_inner(data, rows, row_stride, scale, input, output);
        }
    } else {
        super::scalar::matvec_ternary_dense_scalar(data, rows, row_stride, scale, input, output);
    }
}

/// Safe NEON event-driven sparse spike accumulation entry point.
pub(crate) fn accumulate_spikes_neon(
    data: &[u8],
    rows: usize,
    row_stride: usize,
    scale: f32,
    spikes: &[SpikeEvent],
    output: &mut [f32],
) {
    debug_assert!(output.len() >= rows);
    debug_assert!(data.len() >= rows * row_stride);

    if has_neon() {
        // SAFETY: `has_neon()` verified NEON availability; bounds and spike indices are
        // validated by `simd::accumulate_spikes_into`.
        unsafe {
            accumulate_spikes_neon_inner(data, rows, row_stride, scale, spikes, output);
        }
    } else {
        super::scalar::accumulate_spikes_scalar(data, rows, row_stride, scale, spikes, output);
    }
}

/// NEON multiplication-free ternary dot product processing 4 weights (1 packed byte)
/// per vector step via masked conditional add/sub.
///
/// # Safety
/// - CPU must support AArch64 NEON.
/// - `packed_row.len() >= packed_row_bytes(input.len())`.
#[target_feature(enable = "neon")]
unsafe fn dot_ternary_f32_neon_inner(packed_row: &[u8], input: &[f32]) -> f32 {
    let cols = input.len();
    assert!(packed_row.len() >= packed_row_bytes(cols));

    let in_ptr = input.as_ptr();
    let w_ptr = packed_row.as_ptr();
    let neg_shift_arr: [i32; 4] = [0, -2, -4, -6];

    // SAFETY: `neg_shift_arr` has 4 valid `i32` elements (16 bytes) for `vld1q_s32`.
    let neg_shifts = unsafe { vld1q_s32(neg_shift_arr.as_ptr()) };
    let mask3 = vdupq_n_u32(0b11);
    let one = vdupq_n_u32(TernaryWeight::BITS_POS_ONE as u32);
    let two = vdupq_n_u32(TernaryWeight::BITS_NEG_ONE as u32);
    let mut acc_pos0 = vdupq_n_f32(0.0);
    let mut acc_neg0 = vdupq_n_f32(0.0);
    let mut acc_pos1 = vdupq_n_f32(0.0);
    let mut acc_neg1 = vdupq_n_f32(0.0);

    let mut col = 0usize;
    while col + 16 <= cols {
        let byte_idx = col >> 2;
        // SAFETY: `col + 16 <= cols` guarantees `in_ptr.add(col..col+16)` and
        // `w_ptr.add(byte_idx..byte_idx+4)` are strictly in bounds.
        unsafe {
            let b0 = *w_ptr.add(byte_idx) as u32;
            let b1 = *w_ptr.add(byte_idx + 1) as u32;
            let b2 = *w_ptr.add(byte_idx + 2) as u32;
            let b3 = *w_ptr.add(byte_idx + 3) as u32;

            let x0 = vld1q_f32(in_ptr.add(col));
            let x1 = vld1q_f32(in_ptr.add(col + 4));
            let x2 = vld1q_f32(in_ptr.add(col + 8));
            let x3 = vld1q_f32(in_ptr.add(col + 12));

            let c0 = vandq_u32(vshlq_u32(vdupq_n_u32(b0), neg_shifts), mask3);
            let c1 = vandq_u32(vshlq_u32(vdupq_n_u32(b1), neg_shifts), mask3);
            let c2 = vandq_u32(vshlq_u32(vdupq_n_u32(b2), neg_shifts), mask3);
            let c3 = vandq_u32(vshlq_u32(vdupq_n_u32(b3), neg_shifts), mask3);

            let xb0 = vreinterpretq_u32_f32(x0);
            let xb1 = vreinterpretq_u32_f32(x1);
            let xb2 = vreinterpretq_u32_f32(x2);
            let xb3 = vreinterpretq_u32_f32(x3);

            acc_pos0 = vaddq_f32(acc_pos0, vreinterpretq_f32_u32(vandq_u32(xb0, vceqq_u32(c0, one))));
            acc_neg0 = vaddq_f32(acc_neg0, vreinterpretq_f32_u32(vandq_u32(xb0, vceqq_u32(c0, two))));
            acc_pos1 = vaddq_f32(acc_pos1, vreinterpretq_f32_u32(vandq_u32(xb1, vceqq_u32(c1, one))));
            acc_neg1 = vaddq_f32(acc_neg1, vreinterpretq_f32_u32(vandq_u32(xb1, vceqq_u32(c1, two))));
            acc_pos0 = vaddq_f32(acc_pos0, vreinterpretq_f32_u32(vandq_u32(xb2, vceqq_u32(c2, one))));
            acc_neg0 = vaddq_f32(acc_neg0, vreinterpretq_f32_u32(vandq_u32(xb2, vceqq_u32(c2, two))));
            acc_pos1 = vaddq_f32(acc_pos1, vreinterpretq_f32_u32(vandq_u32(xb3, vceqq_u32(c3, one))));
            acc_neg1 = vaddq_f32(acc_neg1, vreinterpretq_f32_u32(vandq_u32(xb3, vceqq_u32(c3, two))));
        }
        col += 16;
    }

    let mut acc_pos = vaddq_f32(acc_pos0, acc_pos1);
    let mut acc_neg = vaddq_f32(acc_neg0, acc_neg1);

    while col + 4 <= cols {
        let byte_idx = col >> 2;
        // SAFETY: `col + 4 <= cols` ensures `in_ptr.add(col .. col + 4)` is in bounds
        // of `input` and `byte_idx < packed_row_bytes(cols) <= packed_row.len()`.
        let (byte, x) = unsafe { (*w_ptr.add(byte_idx) as u32, vld1q_f32(in_ptr.add(col))) };

        let shifted = vshlq_u32(vdupq_n_u32(byte), neg_shifts);
        let codes = vandq_u32(shifted, mask3);

        let pos_mask = vceqq_u32(codes, one);
        let neg_mask = vceqq_u32(codes, two);

        let x_bits = vreinterpretq_u32_f32(x);
        let x_pos = vreinterpretq_f32_u32(vandq_u32(x_bits, pos_mask));
        let x_neg = vreinterpretq_f32_u32(vandq_u32(x_bits, neg_mask));

        acc_pos = vaddq_f32(acc_pos, x_pos);
        acc_neg = vaddq_f32(acc_neg, x_neg);
        col += 4;
    }

    let mut total = vaddvq_f32(vsubq_f32(acc_pos, acc_neg));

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

/// NEON dense ternary matrix-vector product.
///
/// # Safety
/// - CPU must support AArch64 NEON.
/// - `output.len() >= rows`, `data.len() >= rows * row_stride`,
///   `row_stride >= packed_row_bytes(input.len())`.
#[target_feature(enable = "neon")]
unsafe fn matvec_ternary_dense_neon_inner(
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
        // SAFETY: NEON is enabled on this function and slice bounds are pre-validated.
        let dot = unsafe { dot_ternary_f32_neon_inner(row_bytes, input) };
        *out_slot = dot * scale;
    }
}

/// NEON event-driven sparse spike accumulation processing 4 output rows in parallel.
///
/// # Safety
/// - CPU must support AArch64 NEON.
/// - `output.len() >= rows`, `data.len() >= rows * row_stride`.
/// - Every active spike satisfies `(spike.index as usize) / 4 < row_stride`.
#[target_feature(enable = "neon")]
unsafe fn accumulate_spikes_neon_inner(
    data: &[u8],
    rows: usize,
    row_stride: usize,
    scale: f32,
    spikes: &[SpikeEvent],
    output: &mut [f32],
) {
    let data_ptr = data.as_ptr();
    let out_ptr = output.as_mut_ptr();

    let mask3 = vdupq_n_u32(0b11);
    let one = vdupq_n_u32(TernaryWeight::BITS_POS_ONE as u32);
    let two = vdupq_n_u32(TernaryWeight::BITS_NEG_ONE as u32);

    let mut row = 0usize;
    while row + 4 <= rows {
        let base_offset = row * row_stride;
        let mut acc = vdupq_n_s32(0);

        for spike in spikes {
            if spike.polarity == 0 {
                continue;
            }
            let col = spike.index as usize;
            let byte_idx = col >> 2;
            let neg_shift = -(((col & 3) << 1) as i32);

            // SAFETY: `row + 4 <= rows`, `rows * row_stride <= data.len()`, and `byte_idx < row_stride`,
            // so all 4 offsets are strictly in bounds of `data`, and `lanes` has 4 valid `u32` elements.
            let bytes_v = unsafe {
                let lanes: [u32; 4] = [
                    *data_ptr.add(base_offset + byte_idx) as u32,
                    *data_ptr.add(base_offset + row_stride + byte_idx) as u32,
                    *data_ptr.add(base_offset + 2 * row_stride + byte_idx) as u32,
                    *data_ptr.add(base_offset + 3 * row_stride + byte_idx) as u32,
                ];
                vld1q_u32(lanes.as_ptr())
            };

            let shifted = vshlq_u32(bytes_v, vdupq_n_s32(neg_shift));
            let codes = vandq_u32(shifted, mask3);

            // `vceqq_u32` yields 0xFFFF_FFFF (-1 as i32) on match, 0 otherwise.
            let pos_mask = vreinterpretq_s32_u32(vceqq_u32(codes, one));
            let neg_mask = vreinterpretq_s32_u32(vceqq_u32(codes, two));

            if spike.polarity > 0 {
                acc = vsubq_s32(acc, pos_mask);
                acc = vaddq_s32(acc, neg_mask);
            } else {
                acc = vaddq_s32(acc, pos_mask);
                acc = vsubq_s32(acc, neg_mask);
            }
        }

        let scaled = vmulq_n_f32(vcvtq_f32_s32(acc), scale);
        // SAFETY: `row + 4 <= rows <= output.len()`, so storing 4 `f32`s at `out_ptr.add(row)`
        // is strictly within bounds.
        unsafe {
            vst1q_f32(out_ptr.add(row), scaled);
        }

        row += 4;
    }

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
