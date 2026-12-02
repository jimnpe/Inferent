//! Pure-Rust, zero-`unsafe` GGML block dequantizers and lossless native ternary unpackers.
//!
//! Implements IEEE-754 half-precision (`f16`) and BFloat16 (`bf16`) conversion primitives,
//! exact llama.cpp / BitNet.cpp block dequantizers into `f32` for all 20 supported
//! [`GgmlType`] variants, and lossless direct ternary unpacking for `TQ1_0`, `TQ2_0`,
//! `I2_S`, and `InferentBit1_58`.

#![forbid(unsafe_code)]

use inferent_core::{packed_row_bytes, InferentError, Result, TernaryWeight};

use crate::alignment::checked_slice;
use crate::gguf::{GgmlType, GgufTensorInfo};

/// Converts an IEEE-754 binary16 (`f16`) bit pattern into `f32`.
///
/// Handles normals, subnormals, signed zero (`+0.0` / `-0.0`), `±Inf`, and quiet `NaN`
/// with bit-exact fidelity across all 65,536 `u16` values.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15);
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e: u32 = 113; // 127 - 14
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            (sign << 31) | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            (sign << 31) | 0x7F80_0000
        } else {
            (sign << 31) | 0x7FC0_0000 | (mant << 13)
        }
    } else {
        (sign << 31) | ((exp + 112) << 23) | (mant << 13)
    };

    f32::from_bits(f32_bits)
}

/// Converts an `f32` value into an IEEE-754 binary16 (`f16`) bit pattern using
/// round-to-nearest-even (RNE) rounding.
///
/// Correctly rounds ties to even across both normal and subnormal ranges, handles
/// subnormal-to-normal and normal-to-infinity carry transitions, preserves signed zero,
/// and propagates quiet `NaN`s.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        return if mant == 0 {
            sign | 0x7C00 // ±Inf
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16) // Quiet NaN preserving sign & payload
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // Overflow to ±Inf
    }
    if unbiased >= -14 {
        let h_exp = (unbiased + 15) as u32;
        let h_mant = mant >> 13;
        let rem = mant & 0x1FFF;
        let round_up = u32::from(rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0));
        // Carry from 0x3FF -> next exponent; carry from 0x7BFF -> 0x7C00 (±Inf) automatically.
        return sign | (((h_exp << 10) | h_mant) + round_up) as u16;
    }
    if unbiased >= -25 {
        let shift = (-1 - unbiased) as u32; // in 14..=24
        let full_mant = 0x0080_0000 | mant;
        let h_mant = full_mant >> shift;
        let half = 1u32 << (shift - 1);
        let rem = full_mant & ((1u32 << shift) - 1);
        let round_up = u32::from(rem > half || (rem == half && (h_mant & 1) != 0));
        // Carry from 0x03FF -> 0x0400 (smallest normal 2^-14) automatically.
        return sign | (h_mant + round_up) as u16;
    }

    sign // Underflow to signed zero
}

/// Converts a BFloat16 (`bf16`) bit pattern into `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
fn read_f16_le(bytes: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}

/// Shared 6-bit scale & min unpack helper for `Q4_K` and `Q5_K` (`ggml-quants.c`).
#[inline]
fn get_scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantizes one `GGML_TYPE_Q4_0` block (18 bytes → 32 `f32` values).
pub fn dequantize_block_q4_0(block: &[u8; 18], dst: &mut [f32; 32]) {
    let d = read_f16_le(&block[0..2]);
    let qs = &block[2..18];
    for j in 0..16 {
        let x0 = i32::from(qs[j] & 0x0F) - 8;
        let x1 = i32::from(qs[j] >> 4) - 8;
        dst[j] = (x0 as f32) * d;
        dst[j + 16] = (x1 as f32) * d;
    }
}

/// Dequantizes one `GGML_TYPE_Q4_1` block (20 bytes → 32 `f32` values).
pub fn dequantize_block_q4_1(block: &[u8; 20], dst: &mut [f32; 32]) {
    let d = read_f16_le(&block[0..2]);
    let m = read_f16_le(&block[2..4]);
    let qs = &block[4..20];
    for j in 0..16 {
        let x0 = f32::from(qs[j] & 0x0F);
        let x1 = f32::from(qs[j] >> 4);
        dst[j] = x0 * d + m;
        dst[j + 16] = x1 * d + m;
    }
}

/// Dequantizes one `GGML_TYPE_Q5_0` block (22 bytes → 32 `f32` values).
pub fn dequantize_block_q5_0(block: &[u8; 22], dst: &mut [f32; 32]) {
    let d = read_f16_le(&block[0..2]);
    let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    let qs = &block[6..22];
    for j in 0..16 {
        let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
        let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
        let x0 = i32::from((qs[j] & 0x0F) | xh_0) - 16;
        let x1 = i32::from((qs[j] >> 4) | xh_1) - 16;
        dst[j] = (x0 as f32) * d;
        dst[j + 16] = (x1 as f32) * d;
    }
}

/// Dequantizes one `GGML_TYPE_Q5_1` block (24 bytes → 32 `f32` values).
pub fn dequantize_block_q5_1(block: &[u8; 24], dst: &mut [f32; 32]) {
    let d = read_f16_le(&block[0..2]);
    let m = read_f16_le(&block[2..4]);
    let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
    let qs = &block[8..24];
    for j in 0..16 {
        let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
        let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
        let x0 = f32::from((qs[j] & 0x0F) | xh_0);
        let x1 = f32::from((qs[j] >> 4) | xh_1);
        dst[j] = x0 * d + m;
        dst[j + 16] = x1 * d + m;
    }
}

/// Dequantizes one `GGML_TYPE_Q8_0` block (34 bytes → 32 `f32` values).
pub fn dequantize_block_q8_0(block: &[u8; 34], dst: &mut [f32; 32]) {
    let d = read_f16_le(&block[0..2]);
    for j in 0..32 {
        dst[j] = f32::from(block[2 + j] as i8) * d;
    }
}

/// Dequantizes one `GGML_TYPE_Q8_1` block (36 bytes → 32 `f32` values).
///
/// Note: `s` at `[2..4]` stores `d * sum(qs)` strictly as a quantized dot-product
/// helper and is **not** added to element values.
pub fn dequantize_block_q8_1(block: &[u8; 36], dst: &mut [f32; 32]) {
    let d = read_f16_le(&block[0..2]);
    for j in 0..32 {
        dst[j] = f32::from(block[4 + j] as i8) * d;
    }
}

/// Dequantizes one `GGML_TYPE_Q2_K` block (84 bytes → 256 `f32` values).
pub fn dequantize_block_q2_k(block: &[u8; 84], dst: &mut [f32; 256]) {
    let scales = &block[0..16];
    let qs = &block[16..80];
    let d = read_f16_le(&block[80..82]);
    let dmin = read_f16_le(&block[82..84]);

    let mut is = 0usize;
    let mut y_idx = 0usize;
    let mut q_off = 0usize;

    for _half in 0..2 {
        for j in 0..4 {
            let shift = j * 2;

            let sc = scales[is];
            is += 1;
            let dl = d * f32::from(sc & 0x0F);
            let ml = dmin * f32::from(sc >> 4);
            for l in 0..16 {
                dst[y_idx] = dl * f32::from((qs[q_off + l] >> shift) & 3) - ml;
                y_idx += 1;
            }

            let sc = scales[is];
            is += 1;
            let dl = d * f32::from(sc & 0x0F);
            let ml = dmin * f32::from(sc >> 4);
            for l in 0..16 {
                dst[y_idx] = dl * f32::from((qs[q_off + l + 16] >> shift) & 3) - ml;
                y_idx += 1;
            }
        }
        q_off += 32;
    }
}

/// Dequantizes one `GGML_TYPE_Q3_K` block (110 bytes → 256 `f32` values).
pub fn dequantize_block_q3_k(block: &[u8; 110], dst: &mut [f32; 256]) {
    let hmask = &block[0..32];
    let qs = &block[32..96];
    let s = &block[96..108];
    let d_all = read_f16_le(&block[108..110]);

    let mut scales = [0u8; 16];
    for i in 0..4 {
        scales[i] = (s[i] & 0x0F) | ((s[8 + i] & 0x03) << 4);
        scales[i + 4] = (s[i + 4] & 0x0F) | (((s[8 + i] >> 2) & 0x03) << 4);
        scales[i + 8] = (s[i] >> 4) | (((s[8 + i] >> 4) & 0x03) << 4);
        scales[i + 12] = (s[i + 4] >> 4) | (((s[8 + i] >> 6) & 0x03) << 4);
    }

    let mut is = 0usize;
    let mut y_idx = 0usize;
    let mut q_off = 0usize;
    let mut m: u8 = 1;

    for _half in 0..2 {
        for j in 0..4 {
            let shift = j * 2;

            let dl = d_all * (i32::from(scales[is]) - 32) as f32;
            is += 1;
            for l in 0..16 {
                let q = i32::from((qs[q_off + l] >> shift) & 3)
                    - if (hmask[l] & m) != 0 { 0 } else { 4 };
                dst[y_idx] = dl * (q as f32);
                y_idx += 1;
            }

            let dl = d_all * (i32::from(scales[is]) - 32) as f32;
            is += 1;
            for l in 0..16 {
                let q = i32::from((qs[q_off + l + 16] >> shift) & 3)
                    - if (hmask[l + 16] & m) != 0 { 0 } else { 4 };
                dst[y_idx] = dl * (q as f32);
                y_idx += 1;
            }

            m = m.wrapping_shl(1);
        }
        q_off += 32;
    }
}

/// Dequantizes one `GGML_TYPE_Q4_K` block (144 bytes → 256 `f32` values).
pub fn dequantize_block_q4_k(block: &[u8; 144], dst: &mut [f32; 256]) {
    let d = read_f16_le(&block[0..2]);
    let dmin = read_f16_le(&block[2..4]);
    let scales: &[u8; 12] = &block[4..16].try_into().expect("slice length is 12");
    let qs = &block[16..144];

    let mut is = 0usize;
    let mut y_idx = 0usize;
    let mut q_off = 0usize;

    for _chunk in 0..4 {
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let d1 = d * f32::from(sc1);
        let mm1 = dmin * f32::from(m1);

        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d2 = d * f32::from(sc2);
        let mm2 = dmin * f32::from(m2);

        for l in 0..32 {
            dst[y_idx] = d1 * f32::from(qs[q_off + l] & 0x0F) - mm1;
            y_idx += 1;
        }
        for l in 0..32 {
            dst[y_idx] = d2 * f32::from(qs[q_off + l] >> 4) - mm2;
            y_idx += 1;
        }

        q_off += 32;
        is += 2;
    }
}

/// Dequantizes one `GGML_TYPE_Q5_K` block (176 bytes → 256 `f32` values).
pub fn dequantize_block_q5_k(block: &[u8; 176], dst: &mut [f32; 256]) {
    let d = read_f16_le(&block[0..2]);
    let dmin = read_f16_le(&block[2..4]);
    let scales: &[u8; 12] = &block[4..16].try_into().expect("slice length is 12");
    let qh = &block[16..48];
    let qs = &block[48..176];

    let mut is = 0usize;
    let mut y_idx = 0usize;
    let mut q_off = 0usize;
    let mut u1: u8 = 1;
    let mut u2: u8 = 2;

    for _chunk in 0..4 {
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let d1 = d * f32::from(sc1);
        let mm1 = dmin * f32::from(m1);

        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d2 = d * f32::from(sc2);
        let mm2 = dmin * f32::from(m2);

        for l in 0..32 {
            let hi = if (qh[l] & u1) != 0 { 16 } else { 0 };
            dst[y_idx] = d1 * f32::from((qs[q_off + l] & 0x0F) + hi) - mm1;
            y_idx += 1;
        }
        for l in 0..32 {
            let hi = if (qh[l] & u2) != 0 { 16 } else { 0 };
            dst[y_idx] = d2 * f32::from((qs[q_off + l] >> 4) + hi) - mm2;
            y_idx += 1;
        }

        q_off += 32;
        is += 2;
        u1 = u1.wrapping_shl(2);
        u2 = u2.wrapping_shl(2);
    }
}

/// Dequantizes one `GGML_TYPE_Q6_K` block (210 bytes → 256 `f32` values).
pub fn dequantize_block_q6_k(block: &[u8; 210], dst: &mut [f32; 256]) {
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = read_f16_le(&block[208..210]);

    for half in 0..2 {
        let y_off = half * 128;
        let ql_off = half * 64;
        let qh_off = half * 32;
        let sc_off = half * 8;

        for l in 0..32 {
            let is = l / 16;
            let q1 = i32::from((ql[ql_off + l] & 0x0F) | ((qh[qh_off + l] & 3) << 4)) - 32;
            let q2 =
                i32::from((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 3) << 4)) - 32;
            let q3 = i32::from((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) - 32;
            let q4 =
                i32::from((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) - 32;

            dst[y_off + l] = d * f32::from(scales[sc_off + is] as i8) * (q1 as f32);
            dst[y_off + l + 32] = d * f32::from(scales[sc_off + is + 2] as i8) * (q2 as f32);
            dst[y_off + l + 64] = d * f32::from(scales[sc_off + is + 4] as i8) * (q3 as f32);
            dst[y_off + l + 96] = d * f32::from(scales[sc_off + is + 6] as i8) * (q4 as f32);
        }
    }
}

/// Dequantizes one `GGML_TYPE_Q8_K` block (292 bytes → 256 `f32` values).
pub fn dequantize_block_q8_k(block: &[u8; 292], dst: &mut [f32; 256]) {
    let d = f32::from_le_bytes([block[0], block[1], block[2], block[3]]);
    for j in 0..256 {
        dst[j] = d * f32::from(block[4 + j] as i8);
    }
}

const TQ1_0_POW3: [u8; 5] = [1, 3, 9, 27, 81];

#[inline]
fn decode_tq1_0_trit(q: u8, n: usize) -> i8 {
    let xi = q.wrapping_mul(TQ1_0_POW3[n]);
    (((u16::from(xi) * 3) >> 8) as i8) - 1
}

/// Dequantizes one `GGML_TYPE_TQ1_0` base-3 ternary block (54 bytes → 256 `f32` values).
pub fn dequantize_block_tq1_0(block: &[u8; 54], dst: &mut [f32; 256]) {
    let qs = &block[0..48];
    let qh = &block[48..52];
    let d = read_f16_le(&block[52..54]);

    let mut y_idx = 0usize;
    for n in 0..5 {
        for &q in &qs[0..32] {
            dst[y_idx] = f32::from(decode_tq1_0_trit(q, n)) * d;
            y_idx += 1;
        }
    }
    for n in 0..5 {
        for &q in &qs[32..48] {
            dst[y_idx] = f32::from(decode_tq1_0_trit(q, n)) * d;
            y_idx += 1;
        }
    }
    for n in 0..4 {
        for &q in &qh[0..4] {
            dst[y_idx] = f32::from(decode_tq1_0_trit(q, n)) * d;
            y_idx += 1;
        }
    }
}

/// Dequantizes one `GGML_TYPE_TQ2_0` 2-bit ternary block (66 bytes → 256 `f32` values).
pub fn dequantize_block_tq2_0(block: &[u8; 66], dst: &mut [f32; 256]) {
    let qs = &block[0..64];
    let d = read_f16_le(&block[64..66]);

    let mut y_idx = 0usize;
    for j in [0usize, 32] {
        for l in 0..4 {
            let shift = l * 2;
            for m in 0..32 {
                let q = (qs[j + m] >> shift) & 3;
                dst[y_idx] = (i32::from(q) - 1) as f32 * d;
                y_idx += 1;
            }
        }
    }
}

/// Dequantizes one `GGML_TYPE_I2_S` 128-element packed ternary block (32 bytes → 128 `f32` values)
/// using the tensor-wide `scale` read from the trailing 32-byte `I2_S` footer.
///
/// Uses BitNet.cpp's MSB-first 4×32 interleaved layout (`0 => -1`, `1 => 0`, `2 => +1`)
/// and rejects reserved code `3` with [`InferentError::InvalidTernaryCode`].
pub fn dequantize_block_i2_s(block: &[u8; 32], scale: f32, dst: &mut [f32; 128]) -> Result<()> {
    for (j, &b) in block.iter().enumerate() {
        for gp in 0..4 {
            let shift = 6 - gp * 2;
            let code = (b >> shift) & 0b11;
            if code > 2 {
                return Err(InferentError::InvalidTernaryCode { index: gp * 32 + j });
            }
            let t = (code as i8) - 1;
            dst[gp * 32 + j] = f32::from(t) * scale;
        }
    }
    Ok(())
}

/// Reads the trailing tensor-wide little-endian `f32` scale from a complete `GGML_TYPE_I2_S`
/// tensor byte slice (`len == num_elements / 4 + 32`, `num_elements % 128 == 0`).
///
/// Bytes `[packed_len + 4 .. packed_len + 32]` are ignored alignment padding per BitNet.cpp.
pub fn read_i2_s_tensor_scale(tensor_bytes: &[u8], num_elements: usize) -> Result<f32> {
    if num_elements == 0 || num_elements % 128 != 0 {
        return Err(InferentError::DimensionMismatch(format!(
            "GGML I2_S requires non-zero num_elements divisible by 128, got {num_elements}"
        )));
    }
    let packed_len = num_elements / 4;
    let expected_len = packed_len.checked_add(32).ok_or_else(|| {
        InferentError::DimensionMismatch("GGML I2_S tensor byte length overflow".into())
    })?;
    if tensor_bytes.len() < expected_len {
        return Err(InferentError::OutOfBounds {
            offset: 0,
            end: expected_len,
            available: tensor_bytes.len(),
        });
    }
    if tensor_bytes.len() != expected_len {
        return Err(InferentError::DimensionMismatch(format!(
            "GGML I2_S expected {expected_len} bytes for {num_elements} elements, got {}",
            tensor_bytes.len()
        )));
    }
    Ok(f32::from_le_bytes([
        tensor_bytes[packed_len],
        tensor_bytes[packed_len + 1],
        tensor_bytes[packed_len + 2],
        tensor_bytes[packed_len + 3],
    ]))
}

/// Dequantizes a contiguous slice of packed `I2_S` 128-element blocks (without trailing 32B footer)
/// using a previously extracted tensor-wide `scale` from [`read_i2_s_tensor_scale`].
pub fn dequantize_i2_s_blocks_f32(
    packed_bytes: &[u8],
    scale: f32,
    num_elements: usize,
    dst: &mut [f32],
) -> Result<()> {
    if dst.len() != num_elements {
        return Err(InferentError::DimensionMismatch(format!(
            "I2_S destination slice length ({}) does not match num_elements ({num_elements})",
            dst.len()
        )));
    }
    if num_elements % 128 != 0 {
        return Err(InferentError::DimensionMismatch(format!(
            "GGML I2_S requires num_elements ({num_elements}) divisible by 128"
        )));
    }
    let expected_bytes = num_elements / 4;
    validate_src_len(packed_bytes.len(), expected_bytes, "I2_S packed blocks")?;

    let mut block_out = [0.0f32; 128];
    for (block_idx, (chunk, dst_chunk)) in packed_bytes
        .chunks_exact(32)
        .zip(dst.chunks_exact_mut(128))
        .enumerate()
    {
        let arr: &[u8; 32] = chunk.try_into().expect("chunk length is 32");
        dequantize_block_i2_s(arr, scale, &mut block_out).map_err(|err| match err {
            InferentError::InvalidTernaryCode { index } => InferentError::InvalidTernaryCode {
                index: block_idx * 128 + index,
            },
            other => other,
        })?;
        dst_chunk.copy_from_slice(&block_out);
    }
    Ok(())
}

fn validate_src_len(actual: usize, expected: usize, label: &str) -> Result<()> {
    if actual < expected {
        return Err(InferentError::OutOfBounds {
            offset: 0,
            end: expected,
            available: actual,
        });
    }
    if actual != expected {
        return Err(InferentError::DimensionMismatch(format!(
            "{label} expected {expected} source bytes, got {actual}"
        )));
    }
    Ok(())
}

fn dequantize_blocks<const BLOCK_BYTES: usize, const BLOCK_ELEMS: usize>(
    ggml_type: GgmlType,
    src_bytes: &[u8],
    num_elements: usize,
    dst: &mut [f32],
    dequant_fn: fn(&[u8; BLOCK_BYTES], &mut [f32; BLOCK_ELEMS]),
) -> Result<()> {
    if num_elements % BLOCK_ELEMS != 0 {
        return Err(InferentError::DimensionMismatch(format!(
            "GGML type {} requires num_elements ({num_elements}) divisible by block size {BLOCK_ELEMS}",
            ggml_type.name()
        )));
    }
    let num_blocks = num_elements / BLOCK_ELEMS;
    let expected_bytes = num_blocks.checked_mul(BLOCK_BYTES).ok_or_else(|| {
        InferentError::DimensionMismatch("GGML block byte count overflow".into())
    })?;
    validate_src_len(src_bytes.len(), expected_bytes, ggml_type.name())?;

    let mut block_out = [0.0f32; BLOCK_ELEMS];
    for (chunk, dst_chunk) in src_bytes
        .chunks_exact(BLOCK_BYTES)
        .zip(dst.chunks_exact_mut(BLOCK_ELEMS))
    {
        let arr: &[u8; BLOCK_BYTES] = chunk.try_into().expect("exact block size");
        dequant_fn(arr, &mut block_out);
        dst_chunk.copy_from_slice(&block_out);
    }
    Ok(())
}

/// Dequantizes a single contiguous row of `num_elements` of any [`GgmlType`] into `dst`.
///
/// For `GgmlType::I2S`, expects a self-contained single-row `I2_S` buffer (`num_elements / 4 + 32`
/// bytes); to stream rows out of a multi-row `I2_S` tensor (where the 32-byte scale tail resides
/// once at the end of the entire tensor), call [`read_i2_s_tensor_scale`] once followed by
/// [`dequantize_i2_s_blocks_f32`] per row.
pub fn dequantize_row_f32(
    ggml_type: GgmlType,
    src_bytes: &[u8],
    num_elements: usize,
    dst: &mut [f32],
) -> Result<()> {
    dequantize_tensor_f32(ggml_type, src_bytes, num_elements, dst)
}

/// Dequantizes a contiguous tensor payload of `num_elements` of any of the 20 supported
/// [`GgmlType`] variants into `dst` (`f32`).
pub fn dequantize_tensor_f32(
    ggml_type: GgmlType,
    src_bytes: &[u8],
    num_elements: usize,
    dst: &mut [f32],
) -> Result<()> {
    if dst.len() != num_elements {
        return Err(InferentError::DimensionMismatch(format!(
            "destination f32 slice length ({}) does not match num_elements ({num_elements})",
            dst.len()
        )));
    }

    match ggml_type {
        GgmlType::F32 => {
            let expected = num_elements.checked_mul(4).ok_or_else(|| {
                InferentError::DimensionMismatch("F32 byte count overflow".into())
            })?;
            validate_src_len(src_bytes.len(), expected, "F32")?;
            for (out, chunk) in dst.iter_mut().zip(src_bytes.chunks_exact(4)) {
                *out = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            Ok(())
        }
        GgmlType::F16 => {
            let expected = num_elements.checked_mul(2).ok_or_else(|| {
                InferentError::DimensionMismatch("F16 byte count overflow".into())
            })?;
            validate_src_len(src_bytes.len(), expected, "F16")?;
            for (out, chunk) in dst.iter_mut().zip(src_bytes.chunks_exact(2)) {
                *out = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
            Ok(())
        }
        GgmlType::Bf16 => {
            let expected = num_elements.checked_mul(2).ok_or_else(|| {
                InferentError::DimensionMismatch("BF16 byte count overflow".into())
            })?;
            validate_src_len(src_bytes.len(), expected, "BF16")?;
            for (out, chunk) in dst.iter_mut().zip(src_bytes.chunks_exact(2)) {
                *out = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
            Ok(())
        }
        GgmlType::I8 => {
            validate_src_len(src_bytes.len(), num_elements, "I8")?;
            for (out, &b) in dst.iter_mut().zip(src_bytes.iter()) {
                *out = f32::from(b as i8);
            }
            Ok(())
        }
        GgmlType::InferentBit1_58 => {
            let expected = packed_row_bytes(num_elements);
            validate_src_len(src_bytes.len(), expected, "INFERENT_BIT1_58")?;
            for (i, out) in dst.iter_mut().enumerate() {
                let code = (src_bytes[i >> 2] >> ((i & 3) << 1)) & 0b11;
                let tw = TernaryWeight::from_bits(code)
                    .ok_or(InferentError::InvalidTernaryCode { index: i })?;
                *out = f32::from(tw.as_i8());
            }
            Ok(())
        }
        GgmlType::Q4_0 => {
            dequantize_blocks::<18, 32>(ggml_type, src_bytes, num_elements, dst, dequantize_block_q4_0)
        }
        GgmlType::Q4_1 => {
            dequantize_blocks::<20, 32>(ggml_type, src_bytes, num_elements, dst, dequantize_block_q4_1)
        }
        GgmlType::Q5_0 => {
            dequantize_blocks::<22, 32>(ggml_type, src_bytes, num_elements, dst, dequantize_block_q5_0)
        }
        GgmlType::Q5_1 => {
            dequantize_blocks::<24, 32>(ggml_type, src_bytes, num_elements, dst, dequantize_block_q5_1)
        }
        GgmlType::Q8_0 => {
            dequantize_blocks::<34, 32>(ggml_type, src_bytes, num_elements, dst, dequantize_block_q8_0)
        }
        GgmlType::Q8_1 => {
            dequantize_blocks::<36, 32>(ggml_type, src_bytes, num_elements, dst, dequantize_block_q8_1)
        }
        GgmlType::Q2K => dequantize_blocks::<84, 256>(
            ggml_type,
            src_bytes,
            num_elements,
            dst,
            dequantize_block_q2_k,
        ),
        GgmlType::Q3K => dequantize_blocks::<110, 256>(
            ggml_type,
            src_bytes,
            num_elements,
            dst,
            dequantize_block_q3_k,
        ),
        GgmlType::Q4K => dequantize_blocks::<144, 256>(
            ggml_type,
            src_bytes,
            num_elements,
            dst,
            dequantize_block_q4_k,
        ),
        GgmlType::Q5K => dequantize_blocks::<176, 256>(
            ggml_type,
            src_bytes,
            num_elements,
            dst,
            dequantize_block_q5_k,
        ),
        GgmlType::Q6K => dequantize_blocks::<210, 256>(
            ggml_type,
            src_bytes,
            num_elements,
            dst,
            dequantize_block_q6_k,
        ),
        GgmlType::Q8K => dequantize_blocks::<292, 256>(
            ggml_type,
            src_bytes,
            num_elements,
            dst,
            dequantize_block_q8_k,
        ),
        GgmlType::Tq1_0 => dequantize_blocks::<54, 256>(
            ggml_type,
            src_bytes,
            num_elements,
            dst,
            dequantize_block_tq1_0,
        ),
        GgmlType::Tq2_0 => dequantize_blocks::<66, 256>(
            ggml_type,
            src_bytes,
            num_elements,
            dst,
            dequantize_block_tq2_0,
        ),
        GgmlType::I2S => {
            let scale = read_i2_s_tensor_scale(src_bytes, num_elements)?;
            let packed_len = num_elements / 4;
            dequantize_i2_s_blocks_f32(&src_bytes[..packed_len], scale, num_elements, dst)
        }
        GgmlType::Q1_0 => dequantize_blocks::<18, 128>(
            ggml_type,
            src_bytes,
            num_elements,
            dst,
            dequantize_block_q1_0,
        ),
    }
}

/// Dequantizes a single PrismML `Q1_0` block (128 elements from 18 bytes: `2B f16 d + 16B packed bits`).
///
/// Layout: LSB-first bit `b = (qs[j / 8] >> (j % 8)) & 1`, mapping `1 -> +d`, `0 -> -d`.
pub fn dequantize_block_q1_0(src: &[u8; 18], dst: &mut [f32; 128]) {
    let d = read_f16_le(&src[0..2]);
    let neg_d = -d;
    let qs = &src[2..18];
    for (byte_idx, &byte) in qs.iter().enumerate() {
        let base = byte_idx * 8;
        for bit_idx in 0..8 {
            let bit = (byte >> bit_idx) & 1;
            dst[base + bit_idx] = if bit != 0 { d } else { neg_d };
        }
    }
}

/// Zero-copy convenience dequantizer for any tensor parsed from a GGUF file.
///
/// Automatically handles multi-row `InferentBit1_58` tensors whose rows have trailing
/// partial-byte bit padding when `row_elems % 4 != 0`.
pub fn dequantize_gguf_tensor_f32(
    info: &GgufTensorInfo,
    file_bytes: &[u8],
    dst: &mut [f32],
) -> Result<()> {
    let src = checked_slice(file_bytes, info.absolute_offset, info.byte_len)?;
    let total_elems = info.logical_shape.num_elements()?;
    if dst.len() != total_elems {
        return Err(InferentError::DimensionMismatch(format!(
            "tensor '{}' destination length ({}) does not match logical element count ({total_elems})",
            info.name,
            dst.len()
        )));
    }

    if info.ggml_type == GgmlType::InferentBit1_58 && info.logical_shape.rows() > 1 {
        let rows = info.logical_shape.rows();
        let row_elems = total_elems / rows;
        let row_bytes = packed_row_bytes(row_elems);
        let expected_bytes = rows.checked_mul(row_bytes).ok_or_else(|| {
            InferentError::DimensionMismatch("INFERENT_BIT1_58 byte count overflow".into())
        })?;
        validate_src_len(src.len(), expected_bytes, "INFERENT_BIT1_58")?;
        for r in 0..rows {
            let row_src = &src[r * row_bytes..(r + 1) * row_bytes];
            let row_dst = &mut dst[r * row_elems..(r + 1) * row_elems];
            dequantize_row_f32(GgmlType::InferentBit1_58, row_src, row_elems, row_dst).map_err(
                |err| match err {
                    InferentError::InvalidTernaryCode { index } => {
                        InferentError::InvalidTernaryCode {
                            index: r * row_elems + index,
                        }
                    }
                    other => other,
                },
            )?;
        }
        return Ok(());
    }

    dequantize_tensor_f32(info.ggml_type, src, total_elems, dst)
}

/// Result of lossless direct ternary unpacking for native ternary GGML formats
/// (`TQ1_0`, `TQ2_0`, `I2_S`, `InferentBit1_58`).
#[derive(Debug, Clone, PartialEq)]
pub struct NativeTernaryUnpack {
    /// Unpacked ternary weights in logical element order (`len == num_elements`).
    pub weights: Vec<TernaryWeight>,
    /// Number of consecutive elements sharing each scale entry
    /// (`256` for `TQ1_0`/`TQ2_0`, `num_elements` for `I2_S`/`InferentBit1_58`).
    pub scale_group_size: usize,
    /// Floating-point scale(s): length `num_elements / 256` for `TQ1_0`/`TQ2_0`,
    /// length `1` for `I2_S` (trailing tensor scale) and `InferentBit1_58` (`[1.0]`).
    pub scales: Vec<f32>,
}

/// Directly unpacks a native ternary tensor (`TQ1_0`, `TQ2_0`, `I2_S`, or `InferentBit1_58`)
/// into [`TernaryWeight`] values and floating-point scale(s) with zero intermediate `f32`
/// re-quantization loss.
pub fn unpack_native_ternary_tensor(
    ggml_type: GgmlType,
    src_bytes: &[u8],
    num_elements: usize,
) -> Result<NativeTernaryUnpack> {
    let mut weights = vec![TernaryWeight::Zero; num_elements];
    let mut scales = Vec::new();
    let scale_group_size =
        unpack_native_ternary_row(ggml_type, src_bytes, num_elements, &mut weights, &mut scales)?;
    Ok(NativeTernaryUnpack {
        weights,
        scale_group_size,
        scales,
    })
}

/// Losslessly unpacks packed `I2_S` row bytes (`cols / 4` bytes, without the trailing 32B
/// tensor footer) into `weights_out` (`len == cols`, `cols % 128 == 0`).
pub fn unpack_i2_s_row_ternary(
    packed_row_bytes: &[u8],
    cols: usize,
    weights_out: &mut [TernaryWeight],
) -> Result<()> {
    if weights_out.len() != cols {
        return Err(InferentError::DimensionMismatch(format!(
            "I2_S weights_out length ({}) does not match cols ({cols})",
            weights_out.len()
        )));
    }
    if cols % 128 != 0 {
        return Err(InferentError::DimensionMismatch(format!(
            "GGML I2_S requires cols ({cols}) divisible by 128"
        )));
    }
    validate_src_len(packed_row_bytes.len(), cols / 4, "I2_S packed row")?;

    for (block_idx, (chunk, dst_chunk)) in packed_row_bytes
        .chunks_exact(32)
        .zip(weights_out.chunks_exact_mut(128))
        .enumerate()
    {
        let block_base = block_idx * 128;
        for (j, &b) in chunk.iter().enumerate() {
            for gp in 0..4 {
                let shift = 6 - gp * 2;
                let code = (b >> shift) & 0b11;
                let tw = match code {
                    0 => TernaryWeight::NegOne,
                    1 => TernaryWeight::Zero,
                    2 => TernaryWeight::PosOne,
                    _ => {
                        return Err(InferentError::InvalidTernaryCode {
                            index: block_base + gp * 32 + j,
                        });
                    }
                };
                dst_chunk[gp * 32 + j] = tw;
            }
        }
    }
    Ok(())
}

/// Row-level native ternary unpack writing into caller-provided `weights_out` and `scales_out`.
///
/// Clears and populates `scales_out`, returning the `scale_group_size` (`256` for `TQ1_0`/`TQ2_0`,
/// `num_elements` for `I2_S`/`InferentBit1_58`).
///
/// For streaming rows out of a 2D `I2_S` tensor, call [`read_i2_s_tensor_scale`] once and
/// [`unpack_i2_s_row_ternary`] per row.
pub fn unpack_native_ternary_row(
    ggml_type: GgmlType,
    src_bytes: &[u8],
    num_elements: usize,
    weights_out: &mut [TernaryWeight],
    scales_out: &mut Vec<f32>,
) -> Result<usize> {
    if !ggml_type.is_native_ternary() {
        return Err(InferentError::DTypeMismatch {
            expected: "TQ1_0, TQ2_0, I2_S, or INFERENT_BIT1_58",
            found: ggml_type.name(),
        });
    }
    if weights_out.len() != num_elements {
        return Err(InferentError::DimensionMismatch(format!(
            "weights_out length ({}) does not match num_elements ({num_elements})",
            weights_out.len()
        )));
    }
    scales_out.clear();

    match ggml_type {
        GgmlType::Tq1_0 => {
            if num_elements % 256 != 0 {
                return Err(InferentError::DimensionMismatch(format!(
                    "GGML TQ1_0 requires num_elements ({num_elements}) divisible by 256"
                )));
            }
            let num_blocks = num_elements / 256;
            let expected_bytes = num_blocks.checked_mul(54).ok_or_else(|| {
                InferentError::DimensionMismatch("TQ1_0 byte length overflow".into())
            })?;
            validate_src_len(src_bytes.len(), expected_bytes, "TQ1_0")?;
            scales_out.reserve(num_blocks);

            for (block, dst_chunk) in src_bytes
                .chunks_exact(54)
                .zip(weights_out.chunks_exact_mut(256))
            {
                let qs = &block[0..48];
                let qh = &block[48..52];
                scales_out.push(read_f16_le(&block[52..54]));

                let mut y_idx = 0usize;
                for n in 0..5 {
                    for &q in &qs[0..32] {
                        dst_chunk[y_idx] = TernaryWeight::from_i8(decode_tq1_0_trit(q, n))
                            .expect("decode_tq1_0_trit always yields -1, 0, or 1");
                        y_idx += 1;
                    }
                }
                for n in 0..5 {
                    for &q in &qs[32..48] {
                        dst_chunk[y_idx] = TernaryWeight::from_i8(decode_tq1_0_trit(q, n))
                            .expect("decode_tq1_0_trit always yields -1, 0, or 1");
                        y_idx += 1;
                    }
                }
                for n in 0..4 {
                    for &q in &qh[0..4] {
                        dst_chunk[y_idx] = TernaryWeight::from_i8(decode_tq1_0_trit(q, n))
                            .expect("decode_tq1_0_trit always yields -1, 0, or 1");
                        y_idx += 1;
                    }
                }
            }
            Ok(256)
        }
        GgmlType::Tq2_0 => {
            if num_elements % 256 != 0 {
                return Err(InferentError::DimensionMismatch(format!(
                    "GGML TQ2_0 requires num_elements ({num_elements}) divisible by 256"
                )));
            }
            let num_blocks = num_elements / 256;
            let expected_bytes = num_blocks.checked_mul(66).ok_or_else(|| {
                InferentError::DimensionMismatch("TQ2_0 byte length overflow".into())
            })?;
            validate_src_len(src_bytes.len(), expected_bytes, "TQ2_0")?;
            scales_out.reserve(num_blocks);

            for (block_idx, (block, dst_chunk)) in src_bytes
                .chunks_exact(66)
                .zip(weights_out.chunks_exact_mut(256))
                .enumerate()
            {
                let qs = &block[0..64];
                scales_out.push(read_f16_le(&block[64..66]));
                let block_base = block_idx * 256;

                let mut y_idx = 0usize;
                for j in [0usize, 32] {
                    for l in 0..4 {
                        let shift = l * 2;
                        for m in 0..32 {
                            let q = (qs[j + m] >> shift) & 3;
                            let tw = match q {
                                0 => TernaryWeight::NegOne,
                                1 => TernaryWeight::Zero,
                                2 => TernaryWeight::PosOne,
                                _ => {
                                    return Err(InferentError::InvalidTernaryCode {
                                        index: block_base + y_idx,
                                    });
                                }
                            };
                            dst_chunk[y_idx] = tw;
                            y_idx += 1;
                        }
                    }
                }
            }
            Ok(256)
        }
        GgmlType::I2S => {
            let scale = read_i2_s_tensor_scale(src_bytes, num_elements)?;
            let packed_len = num_elements / 4;
            unpack_i2_s_row_ternary(&src_bytes[..packed_len], num_elements, weights_out)?;
            scales_out.push(scale);
            Ok(num_elements)
        }
        GgmlType::InferentBit1_58 => {
            let expected = packed_row_bytes(num_elements);
            validate_src_len(src_bytes.len(), expected, "INFERENT_BIT1_58")?;
            for (i, dst) in weights_out.iter_mut().enumerate() {
                let code = (src_bytes[i >> 2] >> ((i & 3) << 1)) & 0b11;
                *dst = TernaryWeight::from_bits(code)
                    .ok_or(InferentError::InvalidTernaryCode { index: i })?;
            }
            scales_out.push(1.0);
            Ok(num_elements)
        }
        _ => unreachable!("checked by is_native_ternary"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f32, expected: f32, tol: f32, label: &str) {
        assert!(
            (actual - expected).abs() <= tol,
            "{label}: expected {expected}, got {actual} (diff {})",
            (actual - expected).abs()
        );
    }

    #[test]
    fn f16_exhaustive_roundtrip_and_rne_ties() {
        // Exhaustive check across all 65,536 binary16 patterns.
        for bits in 0u16..=u16::MAX {
            let f = f16_to_f32(bits);
            let rt = f32_to_f16(f);
            let exp = (bits >> 10) & 0x1F;
            let mant = bits & 0x03FF;
            if exp == 31 && mant != 0 {
                assert!(f.is_nan(), "expected NaN for bits={bits:#06x}");
                assert!(f16_to_f32(rt).is_nan(), "roundtripped NaN failed for {bits:#06x}");
            } else {
                assert_eq!(rt, bits, "non-NaN f16 roundtrip mismatch for {bits:#06x} (f={f})");
            }
        }

        // Exact reference values including signed zero, subnormals, max finite, Inf, NaN.
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x3E00), 1.5);
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(f16_to_f32(0x03FF), 1023.0 * 2.0f32.powi(-24));
        assert_eq!(f16_to_f32(0x0400), 2.0f32.powi(-14));
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7E00).is_nan());

        // Round-to-nearest-even ties and carry transitions.
        assert_eq!(f32_to_f16(1.0 + 2.0f32.powi(-11)), 0x3C00);
        assert_eq!(f32_to_f16(1.0 + 2.0f32.powi(-10) + 2.0f32.powi(-11)), 0x3C02);
        assert_eq!(f32_to_f16(65519.996), 0x7BFF);
        assert_eq!(f32_to_f16(65520.0), 0x7C00);
        assert_eq!(f32_to_f16(2.0f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16(3.0 * 2.0f32.powi(-25)), 0x0002);
        assert_eq!(f32_to_f16(2.0f32.powi(-14) - 2.0f32.powi(-25)), 0x0400);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(-1e-12), 0x8000); // negative underflow preserves sign
    }

    #[test]
    fn bf16_exact_conversions() {
        assert_eq!(bf16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(bf16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0xBF80), -1.0);
        assert_eq!(bf16_to_f32(0x4049), 3.140625);
        assert_eq!(bf16_to_f32(0x7F80), f32::INFINITY);
        assert_eq!(bf16_to_f32(0x0001), f32::from_bits(0x0001_0000));
        assert_close(bf16_to_f32(0x0001), 9.183_5e-41, 1e-44, "bf16 min subnormal");
    }

    #[test]
    fn dequant_primitive_types_f32_f16_bf16_i8_inferent_bit158() {
        // F32
        let f32_vals = [0.0f32, -1.5, 3.25, 42.0];
        let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut out = [0.0f32; 4];
        dequantize_tensor_f32(GgmlType::F32, &f32_bytes, 4, &mut out).unwrap();
        assert_eq!(out, f32_vals);

        // F16
        let f16_bits = [0x0000u16, 0x8000, 0x3C00, 0xBC00, 0x3E00, 0x0001, 0x7BFF];
        let f16_bytes: Vec<u8> = f16_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let mut f16_out = [0.0f32; 7];
        dequantize_tensor_f32(GgmlType::F16, &f16_bytes, 7, &mut f16_out).unwrap();
        assert_eq!(f16_out[0].to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_out[1].to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_out[2], 1.0);
        assert_eq!(f16_out[3], -1.0);
        assert_eq!(f16_out[4], 1.5);
        assert_eq!(f16_out[5], 2.0f32.powi(-24));
        assert_eq!(f16_out[6], 65504.0);

        // BF16
        let bf16_bits = [0x0000u16, 0x8000, 0x3F80, 0xBF80, 0x4049, 0x7F80, 0x0001];
        let bf16_bytes: Vec<u8> = bf16_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let mut bf16_out = [0.0f32; 7];
        dequantize_tensor_f32(GgmlType::Bf16, &bf16_bytes, 7, &mut bf16_out).unwrap();
        assert_eq!(bf16_out[2], 1.0);
        assert_eq!(bf16_out[3], -1.0);
        assert_eq!(bf16_out[4], 3.140625);
        assert_eq!(bf16_out[5], f32::INFINITY);

        // I8
        let i8_vals = [-128i8, -1, 0, 1, 127];
        let i8_bytes: Vec<u8> = i8_vals.iter().map(|&v| v as u8).collect();
        let mut i8_out = [0.0f32; 5];
        dequantize_tensor_f32(GgmlType::I8, &i8_bytes, 5, &mut i8_out).unwrap();
        assert_eq!(i8_out, [-128.0, -1.0, 0.0, 1.0, 127.0]);

        // InferentBit1_58: 0x61 = 0b01_10_00_01 -> [1, 0, -1, 1]
        let mut bit_out = [0.0f32; 4];
        dequantize_tensor_f32(GgmlType::InferentBit1_58, &[0x61], 4, &mut bit_out).unwrap();
        assert_eq!(bit_out, [1.0, 0.0, -1.0, 1.0]);
        assert!(matches!(
            dequantize_tensor_f32(GgmlType::InferentBit1_58, &[0xFF], 4, &mut bit_out),
            Err(InferentError::InvalidTernaryCode { index: 0 })
        ));
    }

    #[test]
    fn dequant_legacy_blocks_q4_0_q4_1_q5_0_q5_1_q8_0_q8_1() {
        // Q4_0
        let mut q4_0 = [0u8; 18];
        q4_0[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        for j in 0..16 {
            q4_0[2 + j] = ((j & 0xF) | (((15 - j) & 0xF) << 4)) as u8;
        }
        let mut y32 = [0.0f32; 32];
        dequantize_block_q4_0(&q4_0, &mut y32);
        assert_eq!(&y32[0..4], &[-4.0, -3.5, -3.0, -2.5]);
        assert_eq!(y32[15], 3.5);
        assert_eq!(&y32[16..20], &[3.5, 3.0, 2.5, 2.0]);
        assert_eq!(y32[31], -4.0);

        // Q4_1
        let mut q4_1 = [0u8; 20];
        q4_1[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        q4_1[2..4].copy_from_slice(&f32_to_f16(-2.0).to_le_bytes());
        q4_1[4..20].copy_from_slice(&q4_0[2..18]);
        dequantize_block_q4_1(&q4_1, &mut y32);
        assert_eq!(&y32[0..4], &[-2.0, -1.75, -1.5, -1.25]);
        assert_eq!(y32[15], 1.75);
        assert_eq!(&y32[16..20], &[1.75, 1.5, 1.25, 1.0]);
        assert_eq!(y32[31], -2.0);

        // Q5_0
        let mut q5_0 = [0u8; 22];
        q5_0[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        q5_0[2..6].copy_from_slice(&0xA55A_3C0Fu32.to_le_bytes());
        for j in 0..16 {
            q5_0[6 + j] = (((j * 3) & 0xF) | (((j * 5) & 0xF) << 4)) as u8;
        }
        dequantize_block_q5_0(&q5_0, &mut y32);
        assert_eq!(&y32[0..4], &[0.0, 1.5, 3.0, 4.5]);
        assert_eq!(y32[15], -1.5);
        assert_eq!(&y32[16..20], &[-8.0, 2.5, -3.0, 7.5]);
        assert_eq!(y32[31], 5.5);

        // Q5_1
        let mut q5_1 = [0u8; 24];
        q5_1[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        q5_1[2..4].copy_from_slice(&f32_to_f16(-1.0).to_le_bytes());
        q5_1[4..8].copy_from_slice(&0xA55A_3C0Fu32.to_le_bytes());
        q5_1[8..24].copy_from_slice(&q5_0[6..22]);
        dequantize_block_q5_1(&q5_1, &mut y32);
        assert_eq!(&y32[0..4], &[3.0, 3.75, 4.5, 5.25]);
        assert_eq!(y32[15], 2.25);
        assert_eq!(&y32[16..20], &[-1.0, 4.25, 1.5, 6.75]);
        assert_eq!(y32[31], 5.75);

        // Q8_0
        let mut q8_0 = [0u8; 34];
        q8_0[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        for j in 0..32 {
            q8_0[2 + j] = ((j as i8) - 16) as u8;
        }
        dequantize_block_q8_0(&q8_0, &mut y32);
        assert_eq!(y32[0], -4.0);
        assert_eq!(y32[16], 0.0);
        assert_eq!(y32[31], 3.75);

        // Q8_1 (must ignore helper `s` at bytes [2..4])
        let mut q8_1 = [0u8; 36];
        q8_1[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        q8_1[2..4].copy_from_slice(&0xC400u16.to_le_bytes()); // s = -4.0
        q8_1[4..36].copy_from_slice(&q8_0[2..34]);
        dequantize_block_q8_1(&q8_1, &mut y32);
        assert_eq!(y32[0], -4.0);
        assert_eq!(y32[16], 0.0);
        assert_eq!(y32[31], 3.75);
    }

    #[test]
    fn dequant_k_quants_q2_k_q3_k_q4_k_q5_k_q6_k_q8_k() {
        let mut y256 = [0.0f32; 256];

        // Q2_K
        let mut q2k = [0u8; 84];
        for (i, slot) in q2k[..16].iter_mut().enumerate() {
            *slot = ((i & 0xF) | (((i + 1) & 0xF) << 4)) as u8;
        }
        for i in 0..64 {
            q2k[16 + i] = (i * 37 + 11) as u8;
        }
        q2k[80..82].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        q2k[82..84].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        dequantize_block_q2_k(&q2k, &mut y256);
        assert_eq!(&y256[0..4], &[-0.25, -0.25, -0.25, -0.25]);
        assert_eq!(&y256[16..18], &[1.0, -0.5]);
        assert_eq!(&y256[128..130], &[9.75, -2.25]);
        assert_eq!(y256[255], 0.0);

        // Q3_K
        let mut q3k = [0u8; 110];
        for (i, slot) in q3k[..32].iter_mut().enumerate() {
            *slot = (i * 19 + 5) as u8;
        }
        for i in 0..64 {
            q3k[32 + i] = (i * 29 + 3) as u8;
        }
        q3k[96..108].copy_from_slice(&[
            0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0, 0xE4, 0x93, 0x27, 0xB1,
        ]);
        q3k[108..110].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        dequantize_block_q3_k(&q3k, &mut y256);
        assert_eq!(&y256[0..4], &[-22.5, 30.0, -7.5, 15.0]);
        assert_eq!(&y256[128..130], &[-0.25, 0.0]);
        assert_eq!(y256[255], -15.0);

        // Q4_K
        let mut q4k = [0u8; 144];
        q4k[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        q4k[2..4].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        let k4_scales = [
            0xC1, 0x82, 0x43, 0x04, 0xC5, 0x86, 0x47, 0x08, 0x21, 0x43, 0x65, 0x87,
        ];
        q4k[4..16].copy_from_slice(&k4_scales);
        for i in 0..128 {
            q4k[16 + i] = (i * 13 + 7) as u8;
        }
        dequantize_block_q4_k(&q4k, &mut y256);
        assert_eq!(&y256[0..4], &[2.25, 0.75, -0.75, 5.75]);
        assert_eq!(&y256[32..34], &[-1.5, -0.5]);
        assert_eq!(&y256[128..130], &[159.0, 85.5]);
        assert_eq!(y256[255], 22.5);

        // Q5_K
        let mut q5k = [0u8; 176];
        q5k[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        q5k[2..4].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        q5k[4..16].copy_from_slice(&k4_scales);
        for i in 0..32 {
            q5k[16 + i] = (i * 23 + 1) as u8;
        }
        for i in 0..128 {
            q5k[48 + i] = (i * 13 + 7) as u8;
        }
        dequantize_block_q5_k(&q5k, &mut y256);
        assert_eq!(&y256[0..4], &[10.25, 0.75, 7.25, 5.75]);
        assert_eq!(&y256[32..34], &[-1.5, -0.5]);
        assert_eq!(&y256[128..130], &[159.0, 477.5]);
        assert_eq!(y256[255], 78.5);

        // Q6_K
        let mut q6k = [0u8; 210];
        for (i, slot) in q6k[..128].iter_mut().enumerate() {
            *slot = (i * 17 + 3) as u8;
        }
        for i in 0..64 {
            q6k[128 + i] = (i * 41 + 9) as u8;
        }
        for i in 0..16 {
            q6k[192 + i] = ((i as i8) - 8) as u8;
        }
        q6k[208..210].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        dequantize_block_q6_k(&q6k, &mut y256);
        assert_eq!(&y256[0..4], &[26.0, -8.0, -42.0, 52.0]);
        assert_eq!(y256[32], -4.5);
        assert_eq!(y256[64], 32.0);
        assert_eq!(y256[96], 15.0);
        assert_eq!(y256[128], 0.0);
        assert_eq!(y256[255], -43.75);

        // Q8_K
        let mut q8k = [0u8; 292];
        q8k[0..4].copy_from_slice(&0.125f32.to_le_bytes());
        for i in 0..256 {
            q8k[4 + i] = ((i as i16) - 128) as i8 as u8;
        }
        dequantize_block_q8_k(&q8k, &mut y256);
        assert_eq!(y256[0], -16.0);
        assert_eq!(y256[128], 0.0);
        assert_eq!(y256[255], 15.875);
    }

    #[test]
    fn dequant_and_native_unpack_tq1_0_tq2_0_i2_s() {
        // 1. TQ1_0: encode t[i] = (i % 3) - 1 using llama.cpp base-3 ceiling pack.
        let expected_tq1: Vec<i8> = (0..256).map(|i| ((i % 3) as i8) - 1).collect();
        let mut tq1_block = [0u8; 54];
        // First 32 bytes: 5 trits each across stride 32 (elements 0..160).
        for m in 0..32 {
            let mut val: u16 = 0;
            for n in 0..5 {
                val = val * 3 + ((expected_tq1[n * 32 + m] + 1) as u16);
            }
            tq1_block[m] = (val * 256).div_ceil(243) as u8;
        }
        // Next 16 bytes: 5 trits each across stride 16 (elements 160..240).
        for m in 0..16 {
            let mut val: u16 = 0;
            for n in 0..5 {
                val = val * 3 + ((expected_tq1[160 + n * 16 + m] + 1) as u16);
            }
            tq1_block[32 + m] = (val * 256).div_ceil(243) as u8;
        }
        // Last 4 bytes: 4 trits each across stride 4 (elements 240..256).
        for j in 0..4 {
            let mut val: u16 = 0;
            for n in 0..4 {
                val = val * 3 + ((expected_tq1[240 + n * 4 + j] + 1) as u16);
            }
            tq1_block[48 + j] = (val * 256).div_ceil(81) as u8;
        }
        assert_eq!(&tq1_block[0..4], &[69, 108, 207, 69]);
        assert_eq!(&tq1_block[32..36], &[148, 187, 49, 148]);
        assert_eq!(&tq1_block[48..52], &[48, 146, 187, 48]);
        tq1_block[52..54].copy_from_slice(&f32_to_f16(1.5).to_le_bytes());

        let mut y256 = [0.0f32; 256];
        dequantize_block_tq1_0(&tq1_block, &mut y256);
        for i in 0..256 {
            assert_eq!(y256[i], f32::from(expected_tq1[i]) * 1.5);
        }
        let unpacked_tq1 = unpack_native_ternary_tensor(GgmlType::Tq1_0, &tq1_block, 256).unwrap();
        assert_eq!(unpacked_tq1.scale_group_size, 256);
        assert_eq!(unpacked_tq1.scales, vec![1.5]);
        for i in 0..256 {
            assert_eq!(unpacked_tq1.weights[i].as_i8(), expected_tq1[i]);
        }

        // 2. TQ2_0: encode t[i] = ((i * 2 + 1) % 3) - 1 (LSB-first).
        let expected_tq2: Vec<i8> = (0..256).map(|i| (((i * 2 + 1) % 3) as i8) - 1).collect();
        let mut tq2_block = [0u8; 66];
        let mut idx = 0usize;
        for j in [0usize, 32] {
            for l in 0..4 {
                for m in 0..32 {
                    let q = (expected_tq2[idx] + 1) as u8;
                    tq2_block[j + m] |= q << (l * 2);
                    idx += 1;
                }
            }
        }
        assert_eq!(&tq2_block[0..4], &[0x49, 0x24, 0x92, 0x49]);
        assert_eq!(&tq2_block[32..36], &[0x92, 0x49, 0x24, 0x92]);
        tq2_block[64..66].copy_from_slice(&f32_to_f16(2.0).to_le_bytes());

        dequantize_block_tq2_0(&tq2_block, &mut y256);
        for i in 0..256 {
            assert_eq!(y256[i], f32::from(expected_tq2[i]) * 2.0);
        }
        let unpacked_tq2 = unpack_native_ternary_tensor(GgmlType::Tq2_0, &tq2_block, 256).unwrap();
        assert_eq!(unpacked_tq2.scale_group_size, 256);
        assert_eq!(unpacked_tq2.scales, vec![2.0]);
        for i in 0..256 {
            assert_eq!(unpacked_tq2.weights[i].as_i8(), expected_tq2[i]);
        }
        // Reserved code 3 must fail native unpack.
        let mut bad_tq2 = tq2_block;
        bad_tq2[0] |= 0b11;
        assert!(matches!(
            unpack_native_ternary_tensor(GgmlType::Tq2_0, &bad_tq2, 256),
            Err(InferentError::InvalidTernaryCode { index: 0 })
        ));

        // 3. I2_S: encode t[i] = (i % 3) - 1 (MSB-first 4x32 interleaved + 32B tail w/ non-zero padding).
        let expected_i2s: Vec<i8> = (0..128).map(|i| ((i % 3) as i8) - 1).collect();
        let mut i2s_tensor = vec![0xAAu8; 64]; // non-zero garbage in tail [36..64] must be ignored!
        for j in 0..32 {
            let q0 = (expected_i2s[j] + 1) as u8;
            let q1 = (expected_i2s[32 + j] + 1) as u8;
            let q2 = (expected_i2s[64 + j] + 1) as u8;
            let q3 = (expected_i2s[96 + j] + 1) as u8;
            i2s_tensor[j] = (q0 << 6) | (q1 << 4) | (q2 << 2) | q3;
        }
        assert_eq!(&i2s_tensor[0..4], &[0x24, 0x49, 0x92, 0x24]);
        i2s_tensor[32..36].copy_from_slice(&2.25f32.to_le_bytes());

        let mut y128 = [0.0f32; 128];
        dequantize_tensor_f32(GgmlType::I2S, &i2s_tensor, 128, &mut y128).unwrap();
        for i in 0..128 {
            assert_eq!(y128[i], f32::from(expected_i2s[i]) * 2.25);
        }
        let unpacked_i2s = unpack_native_ternary_tensor(GgmlType::I2S, &i2s_tensor, 128).unwrap();
        assert_eq!(unpacked_i2s.scale_group_size, 128);
        assert_eq!(unpacked_i2s.scales, vec![2.25]);
        for i in 0..128 {
            assert_eq!(unpacked_i2s.weights[i].as_i8(), expected_i2s[i]);
        }

        // Reserved code 3 at gp=2, j=5 => element index 64 + 5 = 69.
        let mut bad_i2s = i2s_tensor;
        bad_i2s[5] |= 0b11 << 2;
        assert!(matches!(
            dequantize_tensor_f32(GgmlType::I2S, &bad_i2s, 128, &mut y128),
            Err(InferentError::InvalidTernaryCode { index: 69 })
        ));
        assert!(matches!(
            unpack_native_ternary_tensor(GgmlType::I2S, &bad_i2s, 128),
            Err(InferentError::InvalidTernaryCode { index: 69 })
        ));
    }

    #[test]
    fn dequant_negative_guards() {
        // Wrong dst length.
        let mut dst = [0.0f32; 31];
        assert!(matches!(
            dequantize_tensor_f32(GgmlType::Q4_0, &[0u8; 18], 32, &mut dst),
            Err(InferentError::DimensionMismatch(_))
        ));

        // Truncated src bytes.
        let mut dst32 = [0.0f32; 32];
        assert!(matches!(
            dequantize_tensor_f32(GgmlType::Q4_0, &[0u8; 17], 32, &mut dst32),
            Err(InferentError::OutOfBounds { .. })
        ));

        // Non-block-aligned num_elements.
        let mut dst30 = [0.0f32; 30];
        assert!(matches!(
            dequantize_tensor_f32(GgmlType::Q4_0, &[0u8; 18], 30, &mut dst30),
            Err(InferentError::DimensionMismatch(_))
        ));

        // Non-native-ternary type rejected by unpack_native_ternary_tensor.
        assert!(matches!(
            unpack_native_ternary_tensor(GgmlType::Q4_0, &[0u8; 18], 32),
            Err(InferentError::DTypeMismatch { .. })
        ));
        assert!(matches!(
            unpack_native_ternary_tensor(GgmlType::F32, &[0u8; 16], 4),
            Err(InferentError::DTypeMismatch { .. })
        ));
    }

    #[test]
    fn dequant_q1_0_bipolar_block() {
        assert_eq!(GgmlType::from_u32(41), Some(GgmlType::Q1_0));
        let mut block = [0u8; 18];
        // f16(0.5) = 0x3800
        block[0] = 0x00;
        block[1] = 0x38;
        // Alternating bits 0b10101010 -> even bits 0 (-0.5), odd bits 1 (+0.5)
        for b in &mut block[2..18] {
            *b = 0b1010_1010;
        }
        let mut dst = [0.0f32; 128];
        dequantize_tensor_f32(GgmlType::Q1_0, &block, 128, &mut dst).unwrap();
        for (i, &val) in dst.iter().enumerate() {
            let expected = if i % 2 == 1 { 0.5 } else { -0.5 };
            assert_close(val, expected, 1e-6, "q1_0");
        }
    }
}
