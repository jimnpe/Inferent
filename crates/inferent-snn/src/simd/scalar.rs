//! Portable, `#![forbid(unsafe_code)]` scalar reference kernels for 1.58-bit
//! BitLinear ternary matrix-vector multiplication and event-driven sparse
//! spike accumulation.
//!
//! All inner synaptic loops are strictly multiplication-free, using only
//! conditional addition and subtraction on decoded ternary weights `{-1, 0, +1}`.

#![forbid(unsafe_code)]

use inferent_core::{SpikeEvent, TernaryWeight, WEIGHTS_PER_BYTE};

/// Multiplication-free 1.58-bit ternary dot product over a single packed row.
///
/// Precondition (enforced by callers in `simd::mod`):
/// `packed_row.len() >= packed_row_bytes(input.len())`.
#[inline]
pub(crate) fn dot_ternary_f32_scalar(packed_row: &[u8], input: &[f32]) -> f32 {
    let cols = input.len();
    let full_bytes = cols / WEIGHTS_PER_BYTE;
    let mut acc = 0.0f32;

    for (b_idx, &byte) in packed_row.iter().take(full_bytes).enumerate() {
        let base = b_idx * WEIGHTS_PER_BYTE;
        let x0 = input[base];
        let x1 = input[base + 1];
        let x2 = input[base + 2];
        let x3 = input[base + 3];

        match byte & 0b11 {
            TernaryWeight::BITS_POS_ONE => acc += x0,
            TernaryWeight::BITS_NEG_ONE => acc -= x0,
            _ => {}
        }
        match (byte >> 2) & 0b11 {
            TernaryWeight::BITS_POS_ONE => acc += x1,
            TernaryWeight::BITS_NEG_ONE => acc -= x1,
            _ => {}
        }
        match (byte >> 4) & 0b11 {
            TernaryWeight::BITS_POS_ONE => acc += x2,
            TernaryWeight::BITS_NEG_ONE => acc -= x2,
            _ => {}
        }
        match (byte >> 6) & 0b11 {
            TernaryWeight::BITS_POS_ONE => acc += x3,
            TernaryWeight::BITS_NEG_ONE => acc -= x3,
            _ => {}
        }
    }

    let tail_start = full_bytes * WEIGHTS_PER_BYTE;
    if tail_start < cols {
        let byte = packed_row[full_bytes];
        for (lane, &x) in input[tail_start..cols].iter().enumerate() {
            let code = (byte >> (lane * 2)) & 0b11;
            match code {
                TernaryWeight::BITS_POS_ONE => acc += x,
                TernaryWeight::BITS_NEG_ONE => acc -= x,
                _ => {}
            }
        }
    }

    acc
}

/// Scalar dense ternary matrix-vector product `output = scale * W * input`.
///
/// Preconditions (enforced by `simd::matvec_ternary_dense`):
/// - `output.len() == rows`
/// - `data.len() >= rows * row_stride`
/// - `row_stride >= packed_row_bytes(input.len())`
pub(crate) fn matvec_ternary_dense_scalar(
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
        *out_slot = dot_ternary_f32_scalar(row_bytes, input) * scale;
    }
}

/// Scalar event-driven sparse spike accumulation `output[r] = scale * sum_{s active} s.polarity * W[r, s.index]`.
///
/// Only evaluates spikes where `polarity != 0`, completely skipping silent input neurons.
/// Uses exact integer accumulation in the inner loop and applies `scale` once per output row.
///
/// Preconditions (enforced by `simd::accumulate_spikes_into`):
/// - `output.len() == rows`
/// - `data.len() >= rows * row_stride`
/// - Every active spike satisfies `(spike.index as usize) < cols` and `spike.polarity in {-1, +1}`.
pub(crate) fn accumulate_spikes_scalar(
    data: &[u8],
    rows: usize,
    row_stride: usize,
    scale: f32,
    spikes: &[SpikeEvent],
    output: &mut [f32],
) {
    for (row, out_slot) in output.iter_mut().enumerate().take(rows) {
        let row_base = row * row_stride;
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
