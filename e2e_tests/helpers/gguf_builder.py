"""Pure-Python stdlib GGUF v2/v3 binary builder, GGML block encoders & dequantizers.

Supports all 13 GGUF metadata value types, all 20 GGML tensor types from PROJECT.md,
exact llama.cpp block layouts, architecture presets (llama, qwen2, qwen3, mixed-quant,
zero/NaN/Inf), and hostile malformed GGUF variants for security/robustness testing.
"""

from __future__ import annotations

import math
import random
import struct
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal, Sequence

GGUF_MAGIC = b"GGUF"


def align_up(value: int, alignment: int) -> int:
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of two, got {alignment}")
    return (value + alignment - 1) & ~(alignment - 1)


def _round_f16(x: float) -> float:
    if math.isnan(x):
        return float("nan")
    if math.isinf(x):
        return x
    clamped = max(-65504.0, min(65504.0, float(x)))
    return float(struct.unpack("<e", struct.pack("<e", clamped))[0])


def f32_to_bf16_u16(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    if (u & 0x7FFF_FFFF) > 0x7F80_0000:
        return ((u >> 16) | 0x0040) & 0xFFFF
    bias = 0x7FFF + ((u >> 16) & 1)
    return ((u + bias) >> 16) & 0xFFFF


def bf16_u16_to_f32(h: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", (h & 0xFFFF) << 16))[0])


class GgmlType(IntEnum):
    """All 20 GGML tensor types supported across baseline + M1."""

    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    I8 = 24
    BF16 = 30
    TQ1_0 = 34
    TQ2_0 = 35
    I2_S = 36
    INFERENT_BIT1_58 = 100

    def block_geometry(self) -> tuple[int, int]:
        """Return `(block_elems, block_bytes)` for this GGML type."""
        table: dict[GgmlType, tuple[int, int]] = {
            GgmlType.F32: (1, 4),
            GgmlType.F16: (1, 2),
            GgmlType.Q4_0: (32, 18),
            GgmlType.Q4_1: (32, 20),
            GgmlType.Q5_0: (32, 22),
            GgmlType.Q5_1: (32, 24),
            GgmlType.Q8_0: (32, 34),
            GgmlType.Q8_1: (32, 36),
            GgmlType.Q2_K: (256, 84),
            GgmlType.Q3_K: (256, 110),
            GgmlType.Q4_K: (256, 144),
            GgmlType.Q5_K: (256, 176),
            GgmlType.Q6_K: (256, 210),
            GgmlType.Q8_K: (256, 292),
            GgmlType.I8: (1, 1),
            GgmlType.BF16: (1, 2),
            GgmlType.TQ1_0: (256, 54),
            GgmlType.TQ2_0: (256, 66),
            GgmlType.I2_S: (128, 32),
            GgmlType.INFERENT_BIT1_58: (4, 1),
        }
        return table[self]


class GgufValueType(IntEnum):
    """GGUF v2/v3 metadata value types (0..=12)."""

    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


@dataclass(frozen=True)
class GgufTensorSpec:
    """GGUF tensor specification using intuitive row-major `dims` `[rows, cols]`."""

    name: str
    dims: tuple[int, ...]
    ggml_type: GgmlType
    data: bytes


# ---------------------------------------------------------------------------
# Exact llama.cpp GGML block encoders
# ---------------------------------------------------------------------------


def _require_multiple(values: Sequence[float], block_elems: int, name: str) -> None:
    if len(values) == 0 or len(values) % block_elems != 0:
        raise ValueError(
            f"{name} requires non-empty multiple of {block_elems} elements, got {len(values)}"
        )


def encode_f32(values: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *(float(v) for v in values))


def encode_f16(values: Sequence[float]) -> bytes:
    clamped = [
        float(v) if (math.isnan(v) or math.isinf(v)) else max(-65504.0, min(65504.0, float(v)))
        for v in values
    ]
    return struct.pack(f"<{len(clamped)}e", *clamped)


def encode_bf16(values: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(values)}H", *(f32_to_bf16_u16(v) for v in values))


def encode_i8(values: Sequence[float]) -> bytes:
    return struct.pack(
        f"<{len(values)}b", *(min(127, max(-128, int(round(v)))) for v in values)
    )


def encode_q4_0(values: Sequence[float]) -> bytes:
    _require_multiple(values, 32, "Q4_0")
    out = bytearray()
    for off in range(0, len(values), 32):
        blk = values[off : off + 32]
        amax = max(abs(v) for v in blk)
        d = _round_f16(amax / 7.0)
        inv_d = (1.0 / d) if d != 0.0 else 0.0
        qs = bytearray(16)
        for j in range(16):
            q0 = min(15, max(0, int(round(blk[j] * inv_d)) + 8))
            q1 = min(15, max(0, int(round(blk[j + 16] * inv_d)) + 8))
            qs[j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
        out.extend(struct.pack("<e", d))
        out.extend(qs)
    return bytes(out)


def encode_q4_1(values: Sequence[float]) -> bytes:
    _require_multiple(values, 32, "Q4_1")
    out = bytearray()
    for off in range(0, len(values), 32):
        blk = values[off : off + 32]
        vmin = min(blk)
        vmax = max(blk)
        d = _round_f16((vmax - vmin) / 15.0)
        m = _round_f16(vmin)
        inv_d = (1.0 / d) if d != 0.0 else 0.0
        qs = bytearray(16)
        for j in range(16):
            q0 = min(15, max(0, int(math.floor((blk[j] - m) * inv_d + 0.5))))
            q1 = min(15, max(0, int(math.floor((blk[j + 16] - m) * inv_d + 0.5))))
            qs[j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
        out.extend(struct.pack("<ee", d, m))
        out.extend(qs)
    return bytes(out)


def encode_q5_0(values: Sequence[float]) -> bytes:
    _require_multiple(values, 32, "Q5_0")
    out = bytearray()
    for off in range(0, len(values), 32):
        blk = values[off : off + 32]
        amax = max(abs(v) for v in blk)
        d = _round_f16(amax / 15.0)
        inv_d = (1.0 / d) if d != 0.0 else 0.0
        qh = 0
        qs = bytearray(16)
        for j in range(16):
            q0 = min(31, max(0, int(round(blk[j] * inv_d)) + 16))
            q1 = min(31, max(0, int(round(blk[j + 16] * inv_d)) + 16))
            qs[j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
            qh |= ((q0 >> 4) & 1) << j
            qh |= ((q1 >> 4) & 1) << (j + 16)
        out.extend(struct.pack("<eI", d, qh))
        out.extend(qs)
    return bytes(out)


def encode_q5_1(values: Sequence[float]) -> bytes:
    _require_multiple(values, 32, "Q5_1")
    out = bytearray()
    for off in range(0, len(values), 32):
        blk = values[off : off + 32]
        vmin = min(blk)
        vmax = max(blk)
        d = _round_f16((vmax - vmin) / 31.0)
        m = _round_f16(vmin)
        inv_d = (1.0 / d) if d != 0.0 else 0.0
        qh = 0
        qs = bytearray(16)
        for j in range(16):
            q0 = min(31, max(0, int(math.floor((blk[j] - m) * inv_d + 0.5))))
            q1 = min(31, max(0, int(math.floor((blk[j + 16] - m) * inv_d + 0.5))))
            qs[j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
            qh |= ((q0 >> 4) & 1) << j
            qh |= ((q1 >> 4) & 1) << (j + 16)
        out.extend(struct.pack("<eeI", d, m, qh))
        out.extend(qs)
    return bytes(out)


def encode_q8_0(values: Sequence[float]) -> bytes:
    _require_multiple(values, 32, "Q8_0")
    out = bytearray()
    for off in range(0, len(values), 32):
        blk = values[off : off + 32]
        amax = max(abs(v) for v in blk)
        d = _round_f16(amax / 127.0)
        inv_d = (1.0 / d) if d != 0.0 else 0.0
        qs = [min(127, max(-127, int(round(v * inv_d)))) for v in blk]
        out.extend(struct.pack("<e32b", d, *qs))
    return bytes(out)


def encode_q8_1(values: Sequence[float]) -> bytes:
    _require_multiple(values, 32, "Q8_1")
    out = bytearray()
    for off in range(0, len(values), 32):
        blk = values[off : off + 32]
        amax = max(abs(v) for v in blk)
        d = _round_f16(amax / 127.0)
        inv_d = (1.0 / d) if d != 0.0 else 0.0
        qs = [min(127, max(-127, int(round(v * inv_d)))) for v in blk]
        s = _round_f16(d * sum(qs))
        out.extend(struct.pack("<ee32b", d, s, *qs))
    return bytes(out)


def encode_q2_k(values: Sequence[float]) -> bytes:
    _require_multiple(values, 256, "Q2_K")
    out = bytearray()
    for off in range(0, len(values), 256):
        blk = values[off : off + 256]
        s_vals: list[float] = []
        m_vals: list[float] = []
        for g in range(16):
            grp = blk[g * 16 : (g + 1) * 16]
            vmin = min(0.0, min(grp))
            vmax = max(grp)
            m_vals.append(-vmin)
            s_vals.append((vmax - vmin) / 3.0)

        max_s = max(s_vals)
        max_m = max(m_vals)
        d = _round_f16(max_s / 15.0) if max_s > 0.0 else 0.0
        dmin = _round_f16(max_m / 15.0) if max_m > 0.0 else 0.0

        scales = bytearray(16)
        qs = bytearray(64)
        for g in range(16):
            sc = min(15, max(0, int(round(s_vals[g] / d)))) if d > 0.0 else 0
            mn = min(15, max(0, int(round(m_vals[g] / dmin)))) if dmin > 0.0 else 0
            scales[g] = (sc & 0x0F) | ((mn & 0x0F) << 4)

        for half in range(2):
            base_val = half * 128
            base_q = half * 32
            is_idx = half * 8
            for shift in (0, 2, 4, 6):
                for sub in range(2):
                    sc_byte = scales[is_idx]
                    is_idx += 1
                    dl = d * (sc_byte & 0x0F)
                    ml = dmin * (sc_byte >> 4)
                    inv_dl = (1.0 / dl) if dl > 0.0 else 0.0
                    val_off = base_val + (shift // 2) * 32 + sub * 16
                    q_off = base_q + sub * 16
                    for l in range(16):
                        q = min(3, max(0, int(round((blk[val_off + l] + ml) * inv_dl))))
                        qs[q_off + l] |= (q & 0x03) << shift

        out.extend(scales)
        out.extend(qs)
        out.extend(struct.pack("<ee", d, dmin))
    return bytes(out)


def encode_q3_k(values: Sequence[float]) -> bytes:
    """Encode 256-element blocks in llama.cpp `block_q3_K` format (110 bytes/block)."""
    _require_multiple(values, 256, "Q3_K")
    out = bytearray()
    for off in range(0, len(values), 256):
        blk = values[off : off + 256]
        amax_list = [max(abs(v) for v in blk[g * 16 : (g + 1) * 16]) for g in range(16)]
        global_max = max(amax_list)
        d = _round_f16(global_max / (4.0 * 31.0)) if global_max > 0.0 else 0.0
        if global_max > 0.0 and d == 0.0:
            d = _round_f16(global_max / 4.0)

        sc_signed = []
        for am in amax_list:
            if d > 0.0:
                s = min(31, max(-32, int(round((am / 4.0) / d))))
                if am > 0.0 and s == 0:
                    s = 1
            else:
                s = 0
            sc_signed.append(s)

        # Pack 16 6-bit unsigned scales (s + 32 in 0..63) into 12 bytes
        u_sc = [s + 32 for s in sc_signed]
        scales = bytearray(12)
        for i in range(8):
            scales[i] = (u_sc[i] & 0x0F) | ((u_sc[i + 8] & 0x0F) << 4)
        for i in range(4):
            scales[8 + i] = (
                ((u_sc[i] >> 4) & 3)
                | (((u_sc[i + 4] >> 4) & 3) << 2)
                | (((u_sc[i + 8] >> 4) & 3) << 4)
                | (((u_sc[i + 12] >> 4) & 3) << 6)
            )

        hmask = bytearray(32)
        qs = bytearray(64)
        m_bit = 1
        for half in range(2):
            base_val = half * 128
            base_q = half * 32
            for j in range(4):
                shift = j * 2
                for sub in range(2):
                    sb = half * 8 + j * 2 + sub
                    dl = d * sc_signed[sb]
                    inv_dl = (1.0 / dl) if dl != 0.0 else 0.0
                    for l in range(16):
                        v = blk[base_val + j * 32 + sub * 16 + l]
                        q = min(3, max(-4, int(round(v * inv_dl))))
                        u = q + 4  # 0..7
                        qs[base_q + sub * 16 + l] |= (u & 0x03) << shift
                        if u & 0x04:
                            hmask[sub * 16 + l] |= m_bit
                m_bit <<= 1

        out.extend(hmask)
        out.extend(qs)
        out.extend(scales)
        out.extend(struct.pack("<e", d))
    return bytes(out)


def _pack_k4_scales(sc: Sequence[int], mn: Sequence[int]) -> bytes:
    scales = bytearray(12)
    for j in range(4):
        scales[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6)
        scales[j + 4] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6)
        scales[j + 8] = (sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4)
    return bytes(scales)


def _get_scale_min_k4(j: int, scales: bytes | bytearray) -> tuple[int, int]:
    if j < 4:
        return (scales[j] & 63, scales[j + 4] & 63)
    sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4)
    mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)
    return (sc, mn)


def encode_q4_k(values: Sequence[float]) -> bytes:
    _require_multiple(values, 256, "Q4_K")
    out = bytearray()
    for off in range(0, len(values), 256):
        blk = values[off : off + 256]
        s_vals: list[float] = []
        m_vals: list[float] = []
        for sb in range(8):
            grp = blk[sb * 32 : (sb + 1) * 32]
            vmin = min(0.0, min(grp))
            vmax = max(grp)
            m_vals.append(-vmin)
            s_vals.append((vmax - vmin) / 15.0)

        max_s = max(s_vals)
        max_m = max(m_vals)
        d = _round_f16(max_s / 63.0) if max_s > 0.0 else 0.0
        dmin = _round_f16(max_m / 63.0) if max_m > 0.0 else 0.0
        if max_s > 0.0 and d == 0.0:
            d = _round_f16(max_s)
        if max_m > 0.0 and dmin == 0.0:
            dmin = _round_f16(max_m)

        sc = [min(63, max(0, int(round(s_vals[b] / d)))) if d > 0.0 else 0 for b in range(8)]
        mn = [min(63, max(0, int(round(m_vals[b] / dmin)))) if dmin > 0.0 else 0 for b in range(8)]
        scales = _pack_k4_scales(sc, mn)

        qs = bytearray(128)
        for c in range(4):
            d1 = d * sc[2 * c]
            m1 = dmin * mn[2 * c]
            d2 = d * sc[2 * c + 1]
            m2 = dmin * mn[2 * c + 1]
            inv_d1 = (1.0 / d1) if d1 > 0.0 else 0.0
            inv_d2 = (1.0 / d2) if d2 > 0.0 else 0.0
            for l in range(32):
                q1 = min(15, max(0, int(round((blk[64 * c + l] + m1) * inv_d1))))
                q2 = min(15, max(0, int(round((blk[64 * c + 32 + l] + m2) * inv_d2))))
                qs[32 * c + l] = (q1 & 0x0F) | ((q2 & 0x0F) << 4)

        out.extend(struct.pack("<ee", d, dmin))
        out.extend(scales)
        out.extend(qs)
    return bytes(out)


def encode_q5_k(values: Sequence[float]) -> bytes:
    _require_multiple(values, 256, "Q5_K")
    out = bytearray()
    for off in range(0, len(values), 256):
        blk = values[off : off + 256]
        s_vals: list[float] = []
        m_vals: list[float] = []
        for sb in range(8):
            grp = blk[sb * 32 : (sb + 1) * 32]
            vmin = min(0.0, min(grp))
            vmax = max(grp)
            m_vals.append(-vmin)
            s_vals.append((vmax - vmin) / 31.0)

        max_s = max(s_vals)
        max_m = max(m_vals)
        d = _round_f16(max_s / 63.0) if max_s > 0.0 else 0.0
        dmin = _round_f16(max_m / 63.0) if max_m > 0.0 else 0.0
        if max_s > 0.0 and d == 0.0:
            d = _round_f16(max_s)
        if max_m > 0.0 and dmin == 0.0:
            dmin = _round_f16(max_m)

        sc = [min(63, max(0, int(round(s_vals[b] / d)))) if d > 0.0 else 0 for b in range(8)]
        mn = [min(63, max(0, int(round(m_vals[b] / dmin)))) if dmin > 0.0 else 0 for b in range(8)]
        scales = _pack_k4_scales(sc, mn)

        qh = bytearray(32)
        qs = bytearray(128)
        for c in range(4):
            d1 = d * sc[2 * c]
            m1 = dmin * mn[2 * c]
            d2 = d * sc[2 * c + 1]
            m2 = dmin * mn[2 * c + 1]
            inv_d1 = (1.0 / d1) if d1 > 0.0 else 0.0
            inv_d2 = (1.0 / d2) if d2 > 0.0 else 0.0
            u1 = 1 << (2 * c)
            u2 = 1 << (2 * c + 1)
            for l in range(32):
                q1 = min(31, max(0, int(round((blk[64 * c + l] + m1) * inv_d1))))
                q2 = min(31, max(0, int(round((blk[64 * c + 32 + l] + m2) * inv_d2))))
                qs[32 * c + l] = (q1 & 0x0F) | ((q2 & 0x0F) << 4)
                if q1 & 0x10:
                    qh[l] |= u1
                if q2 & 0x10:
                    qh[l] |= u2

        out.extend(struct.pack("<ee", d, dmin))
        out.extend(scales)
        out.extend(qh)
        out.extend(qs)
    return bytes(out)


def encode_q6_k(values: Sequence[float]) -> bytes:
    _require_multiple(values, 256, "Q6_K")
    out = bytearray()
    for off in range(0, len(values), 256):
        blk = values[off : off + 256]
        sub_max = [max(abs(v) for v in blk[sb * 16 : (sb + 1) * 16]) for sb in range(16)]
        global_max = max(sub_max)
        d = _round_f16(global_max / (31.0 * 63.0)) if global_max > 0.0 else 0.0
        if global_max > 0.0 and d == 0.0:
            d = _round_f16(global_max / 31.0)

        scales: list[int] = []
        for sm in sub_max:
            if d > 0.0:
                s = min(127, max(-127, int(round((sm / 31.0) / d))))
                if sm > 0.0 and s == 0:
                    s = 1
            else:
                s = 0
            scales.append(s)

        u_vals = [0] * 256
        for sb in range(16):
            dl = d * scales[sb]
            inv_dl = (1.0 / dl) if dl != 0.0 else 0.0
            for l in range(16):
                q = min(31, max(-32, int(round(blk[sb * 16 + l] * inv_dl))))
                u_vals[sb * 16 + l] = q + 32

        ql = bytearray(128)
        qh = bytearray(64)
        for half in range(2):
            base = 128 * half
            ql_off = 64 * half
            qh_off = 32 * half
            for l in range(32):
                u1 = u_vals[base + l]
                u2 = u_vals[base + l + 32]
                u3 = u_vals[base + l + 64]
                u4 = u_vals[base + l + 96]
                ql[ql_off + l] = (u1 & 0x0F) | ((u3 & 0x0F) << 4)
                ql[ql_off + l + 32] = (u2 & 0x0F) | ((u4 & 0x0F) << 4)
                qh[qh_off + l] = (
                    ((u1 >> 4) & 3)
                    | (((u2 >> 4) & 3) << 2)
                    | (((u3 >> 4) & 3) << 4)
                    | (((u4 >> 4) & 3) << 6)
                )

        out.extend(ql)
        out.extend(qh)
        out.extend(struct.pack("<16be", *scales, d))
    return bytes(out)


def encode_q8_k(values: Sequence[float]) -> bytes:
    _require_multiple(values, 256, "Q8_K")
    out = bytearray()
    for off in range(0, len(values), 256):
        blk = values[off : off + 256]
        amax = max(abs(v) for v in blk)
        d = float(amax / 127.0)
        inv_d = (1.0 / d) if d != 0.0 else 0.0
        qs = [min(127, max(-127, int(round(v * inv_d)))) for v in blk]
        bsums = [sum(qs[g * 16 : (g + 1) * 16]) for g in range(16)]
        out.extend(struct.pack("<f256b16h", d, *qs, *bsums))
    return bytes(out)


def _absmean_trits(blk: Sequence[float]) -> tuple[list[int], float]:
    """Absmean quantize `blk` to trits in `{-1, 0, +1}` + float scale."""
    mean_abs = sum(abs(v) for v in blk) / len(blk) if blk else 0.0
    if mean_abs == 0.0:
        return ([0] * len(blk), 0.0)
    trits = [max(-1, min(1, int(round(v / mean_abs)))) for v in blk]
    return (trits, mean_abs)


def encode_tq1_0(values: Sequence[float]) -> bytes:
    _require_multiple(values, 256, "TQ1_0")
    out = bytearray()
    for off in range(0, len(values), 256):
        blk = values[off : off + 256]
        trits, scale = _absmean_trits(blk)
        d = _round_f16(scale)
        t = [w + 1 for w in trits]  # {0, 1, 2}
        qs = bytearray(48)
        qh = bytearray(4)
        for m in range(32):
            q = 0
            for n in range(5):
                q = q * 3 + t[n * 32 + m]
            qs[m] = (q * 256 + 242) // 243
        for m in range(16):
            q = 0
            for n in range(5):
                q = q * 3 + t[160 + n * 16 + m]
            qs[32 + m] = (q * 256 + 242) // 243
        for m in range(4):
            q = 0
            for n in range(4):
                q = q * 3 + t[240 + n * 4 + m]
            qh[m] = (q * 256 + 80) // 81
        out.extend(qs)
        out.extend(qh)
        out.extend(struct.pack("<e", d))
    return bytes(out)


def encode_tq2_0(values: Sequence[float]) -> bytes:
    _require_multiple(values, 256, "TQ2_0")
    out = bytearray()
    for off in range(0, len(values), 256):
        blk = values[off : off + 256]
        trits, scale = _absmean_trits(blk)
        d = _round_f16(scale)
        t = [w + 1 for w in trits]
        qs = bytearray(64)
        for half in range(2):
            base = 128 * half
            q_off = 32 * half
            for m in range(32):
                b = (
                    (t[base + m] & 3)
                    | ((t[base + 32 + m] & 3) << 2)
                    | ((t[base + 64 + m] & 3) << 4)
                    | ((t[base + 96 + m] & 3) << 6)
                )
                qs[q_off + m] = b
        out.extend(qs)
        out.extend(struct.pack("<e", d))
    return bytes(out)


def encode_i2_s(values: Sequence[float]) -> bytes:
    """Encode bitnet.cpp `I2_S` (ID 36) with 32B trailing per-tensor f32 scale block."""
    _require_multiple(values, 128, "I2_S")
    trits, scale = _absmean_trits(values)
    t = [w + 1 for w in trits]  # 0->-1, 1->0, 2->+1
    out = bytearray()
    for off in range(0, len(values), 128):
        for gp in range(32):
            b = (
                ((t[off + gp] & 3) << 6)
                | ((t[off + gp + 32] & 3) << 4)
                | ((t[off + gp + 64] & 3) << 2)
                | (t[off + gp + 96] & 3)
            )
            out.append(b)
    # 32-byte trailer carrying per-tensor f32 scale (compatible with both nelem/4 & nelem/4+32)
    out.extend(struct.pack("<f", float(scale)))
    out.extend(b"\x00" * 28)
    return bytes(out)


def encode_inferent_bit1_58(values: Sequence[float], *, cols: int | None = None) -> bytes:
    """Encode Inferent native 1.58-bit ternary (ID 100): 4 weights/byte LSB-first."""
    if not values:
        raise ValueError("INFERENT_BIT1_58 requires non-empty values")
    row_len = cols if cols is not None else len(values)
    if len(values) % row_len != 0:
        raise ValueError(f"values length {len(values)} not divisible by cols {row_len}")
    trits, _scale = _absmean_trits(values)
    out = bytearray()
    for row_start in range(0, len(values), row_len):
        row = trits[row_start : row_start + row_len]
        for i in range(0, row_len, 4):
            byte = 0
            for lane in range(4):
                if i + lane < row_len:
                    w = row[i + lane]
                    code = 0 if w == 0 else (1 if w > 0 else 2)
                    byte |= code << (lane * 2)
            out.append(byte)
    return bytes(out)


def encode_tensor(
    values: Sequence[float],
    ggml_type: GgmlType,
    *,
    cols: int | None = None,
) -> bytes:
    """Encode a flat sequence of floats into the requested `GgmlType` payload."""
    if ggml_type is GgmlType.F32:
        return encode_f32(values)
    if ggml_type is GgmlType.F16:
        return encode_f16(values)
    if ggml_type is GgmlType.BF16:
        return encode_bf16(values)
    if ggml_type is GgmlType.I8:
        return encode_i8(values)
    if ggml_type is GgmlType.Q4_0:
        return encode_q4_0(values)
    if ggml_type is GgmlType.Q4_1:
        return encode_q4_1(values)
    if ggml_type is GgmlType.Q5_0:
        return encode_q5_0(values)
    if ggml_type is GgmlType.Q5_1:
        return encode_q5_1(values)
    if ggml_type is GgmlType.Q8_0:
        return encode_q8_0(values)
    if ggml_type is GgmlType.Q8_1:
        return encode_q8_1(values)
    if ggml_type is GgmlType.Q2_K:
        return encode_q2_k(values)
    if ggml_type is GgmlType.Q3_K:
        return encode_q3_k(values)
    if ggml_type is GgmlType.Q4_K:
        return encode_q4_k(values)
    if ggml_type is GgmlType.Q5_K:
        return encode_q5_k(values)
    if ggml_type is GgmlType.Q6_K:
        return encode_q6_k(values)
    if ggml_type is GgmlType.Q8_K:
        return encode_q8_k(values)
    if ggml_type is GgmlType.TQ1_0:
        return encode_tq1_0(values)
    if ggml_type is GgmlType.TQ2_0:
        return encode_tq2_0(values)
    if ggml_type is GgmlType.I2_S:
        return encode_i2_s(values)
    if ggml_type is GgmlType.INFERENT_BIT1_58:
        return encode_inferent_bit1_58(values, cols=cols)
    raise ValueError(f"Unsupported GgmlType: {ggml_type!r}")


# ---------------------------------------------------------------------------
# Reference pure-Python GGML dequantizers (for self-check & fidelity tests)
# ---------------------------------------------------------------------------


def dequantize_tensor(
    data: bytes,
    ggml_type: GgmlType,
    num_elements: int,
    *,
    cols: int | None = None,
) -> list[float]:
    """Reference pure-Python llama.cpp-compatible dequantizer for all 20 GGML types."""
    if ggml_type is GgmlType.F32:
        return list(struct.unpack(f"<{num_elements}f", data[: num_elements * 4]))
    if ggml_type is GgmlType.F16:
        return [float(x) for x in struct.unpack(f"<{num_elements}e", data[: num_elements * 2])]
    if ggml_type is GgmlType.BF16:
        u16s = struct.unpack(f"<{num_elements}H", data[: num_elements * 2])
        return [bf16_u16_to_f32(h) for h in u16s]
    if ggml_type is GgmlType.I8:
        return [float(x) for x in struct.unpack(f"<{num_elements}b", data[:num_elements])]

    if ggml_type is GgmlType.Q4_0:
        out: list[float] = []
        for off in range(0, (num_elements // 32) * 18, 18):
            d = float(struct.unpack_from("<e", data, off)[0])
            qs = data[off + 2 : off + 18]
            blk = [0.0] * 32
            for j in range(16):
                blk[j] = ((qs[j] & 0x0F) - 8) * d
                blk[j + 16] = ((qs[j] >> 4) - 8) * d
            out.extend(blk)
        return out

    if ggml_type is GgmlType.Q4_1:
        out = []
        for off in range(0, (num_elements // 32) * 20, 20):
            d, m = struct.unpack_from("<ee", data, off)
            qs = data[off + 4 : off + 20]
            blk = [0.0] * 32
            for j in range(16):
                blk[j] = (qs[j] & 0x0F) * float(d) + float(m)
                blk[j + 16] = (qs[j] >> 4) * float(d) + float(m)
            out.extend(blk)
        return out

    if ggml_type is GgmlType.Q5_0:
        out = []
        for off in range(0, (num_elements // 32) * 22, 22):
            d, qh = struct.unpack_from("<eI", data, off)
            qs = data[off + 6 : off + 22]
            blk = [0.0] * 32
            for j in range(16):
                xh0 = ((qh >> j) & 1) << 4
                xh1 = ((qh >> (j + 16)) & 1) << 4
                blk[j] = (((qs[j] & 0x0F) | xh0) - 16) * float(d)
                blk[j + 16] = (((qs[j] >> 4) | xh1) - 16) * float(d)
            out.extend(blk)
        return out

    if ggml_type is GgmlType.Q5_1:
        out = []
        for off in range(0, (num_elements // 32) * 24, 24):
            d, m, qh = struct.unpack_from("<eeI", data, off)
            qs = data[off + 8 : off + 24]
            blk = [0.0] * 32
            for j in range(16):
                xh0 = ((qh >> j) & 1) << 4
                xh1 = ((qh >> (j + 16)) & 1) << 4
                blk[j] = ((qs[j] & 0x0F) | xh0) * float(d) + float(m)
                blk[j + 16] = ((qs[j] >> 4) | xh1) * float(d) + float(m)
            out.extend(blk)
        return out

    if ggml_type is GgmlType.Q8_0:
        out = []
        for off in range(0, (num_elements // 32) * 34, 34):
            d = float(struct.unpack_from("<e", data, off)[0])
            qs = struct.unpack_from("<32b", data, off + 2)
            out.extend(q * d for q in qs)
        return out

    if ggml_type is GgmlType.Q8_1:
        out = []
        for off in range(0, (num_elements // 32) * 36, 36):
            d = float(struct.unpack_from("<e", data, off)[0])
            qs = struct.unpack_from("<32b", data, off + 4)
            out.extend(q * d for q in qs)
        return out

    if ggml_type is GgmlType.Q2_K:
        out = []
        for off in range(0, (num_elements // 256) * 84, 84):
            scales = data[off : off + 16]
            qs = data[off + 16 : off + 80]
            d, dmin = struct.unpack_from("<ee", data, off + 80)
            blk = [0.0] * 256
            for half in range(2):
                base_val = half * 128
                q = qs[half * 32 : (half + 1) * 32]
                is_idx = half * 8
                for shift in (0, 2, 4, 6):
                    sc0 = scales[is_idx]
                    is_idx += 1
                    dl0 = float(d) * (sc0 & 0x0F)
                    ml0 = float(dmin) * (sc0 >> 4)
                    for l in range(16):
                        blk[base_val + (shift // 2) * 32 + l] = dl0 * ((q[l] >> shift) & 3) - ml0
                    sc1 = scales[is_idx]
                    is_idx += 1
                    dl1 = float(d) * (sc1 & 0x0F)
                    ml1 = float(dmin) * (sc1 >> 4)
                    for l in range(16):
                        blk[base_val + (shift // 2) * 32 + 16 + l] = (
                            dl1 * ((q[16 + l] >> shift) & 3) - ml1
                        )
            out.extend(blk)
        return out

    if ggml_type is GgmlType.Q3_K:
        out = []
        for off in range(0, (num_elements // 256) * 110, 110):
            hmask = data[off : off + 32]
            qs = data[off + 32 : off + 96]
            raw_sc = data[off + 96 : off + 108]
            d = float(struct.unpack_from("<e", data, off + 108)[0])
            sc_signed = [0] * 16
            for i in range(4):
                sc_signed[i] = ((raw_sc[i] & 0x0F) | (((raw_sc[8 + i] >> 0) & 3) << 4)) - 32
                sc_signed[i + 4] = ((raw_sc[i + 4] & 0x0F) | (((raw_sc[8 + i] >> 2) & 3) << 4)) - 32
                sc_signed[i + 8] = ((raw_sc[i] >> 4) | (((raw_sc[8 + i] >> 4) & 3) << 4)) - 32
                sc_signed[i + 12] = ((raw_sc[i + 4] >> 4) | (((raw_sc[8 + i] >> 6) & 3) << 4)) - 32
            blk = [0.0] * 256
            m_bit = 1
            for half in range(2):
                base_val = half * 128
                base_q = half * 32
                for j in range(4):
                    shift = j * 2
                    for sub in range(2):
                        dl = d * sc_signed[half * 8 + j * 2 + sub]
                        for l in range(16):
                            low2 = (qs[base_q + sub * 16 + l] >> shift) & 3
                            hi1 = 4 if (hmask[sub * 16 + l] & m_bit) else 0
                            blk[base_val + j * 32 + sub * 16 + l] = dl * ((low2 | hi1) - 4)
                    m_bit <<= 1
            out.extend(blk)
        return out

    if ggml_type is GgmlType.Q4_K:
        out = []
        for off in range(0, (num_elements // 256) * 144, 144):
            d, dmin = struct.unpack_from("<ee", data, off)
            scales = data[off + 4 : off + 16]
            qs = data[off + 16 : off + 144]
            blk = [0.0] * 256
            for c in range(4):
                sc0, mn0 = _get_scale_min_k4(2 * c, scales)
                sc1, mn1 = _get_scale_min_k4(2 * c + 1, scales)
                d1, m1 = float(d) * sc0, float(dmin) * mn0
                d2, m2 = float(d) * sc1, float(dmin) * mn1
                q = qs[32 * c : 32 * c + 32]
                for l in range(32):
                    blk[64 * c + l] = d1 * (q[l] & 0x0F) - m1
                    blk[64 * c + 32 + l] = d2 * (q[l] >> 4) - m2
            out.extend(blk)
        return out

    if ggml_type is GgmlType.Q5_K:
        out = []
        for off in range(0, (num_elements // 256) * 176, 176):
            d, dmin = struct.unpack_from("<ee", data, off)
            scales = data[off + 4 : off + 16]
            qh = data[off + 16 : off + 48]
            qs = data[off + 48 : off + 176]
            blk = [0.0] * 256
            for c in range(4):
                sc0, mn0 = _get_scale_min_k4(2 * c, scales)
                sc1, mn1 = _get_scale_min_k4(2 * c + 1, scales)
                d1, m1 = float(d) * sc0, float(dmin) * mn0
                d2, m2 = float(d) * sc1, float(dmin) * mn1
                u1 = 1 << (2 * c)
                u2 = 1 << (2 * c + 1)
                q = qs[32 * c : 32 * c + 32]
                for l in range(32):
                    v1 = (q[l] & 0x0F) + (16 if (qh[l] & u1) else 0)
                    v2 = (q[l] >> 4) + (16 if (qh[l] & u2) else 0)
                    blk[64 * c + l] = d1 * v1 - m1
                    blk[64 * c + 32 + l] = d2 * v2 - m2
            out.extend(blk)
        return out

    if ggml_type is GgmlType.Q6_K:
        out = []
        for off in range(0, (num_elements // 256) * 210, 210):
            ql = data[off : off + 128]
            qh = data[off + 128 : off + 192]
            scales = struct.unpack_from("<16b", data, off + 192)
            d = float(struct.unpack_from("<e", data, off + 208)[0])
            blk = [0.0] * 256
            for half in range(2):
                base = 128 * half
                ql_s = ql[64 * half : 64 * (half + 1)]
                qh_s = qh[32 * half : 32 * (half + 1)]
                sc_s = scales[8 * half : 8 * (half + 1)]
                for l in range(32):
                    is_ = l // 16
                    q1 = ((ql_s[l] & 0x0F) | (((qh_s[l] >> 0) & 3) << 4)) - 32
                    q2 = ((ql_s[l + 32] & 0x0F) | (((qh_s[l] >> 2) & 3) << 4)) - 32
                    q3 = ((ql_s[l] >> 4) | (((qh_s[l] >> 4) & 3) << 4)) - 32
                    q4 = ((ql_s[l + 32] >> 4) | (((qh_s[l] >> 6) & 3) << 4)) - 32
                    blk[base + l] = d * sc_s[is_ + 0] * q1
                    blk[base + l + 32] = d * sc_s[is_ + 2] * q2
                    blk[base + l + 64] = d * sc_s[is_ + 4] * q3
                    blk[base + l + 96] = d * sc_s[is_ + 6] * q4
            out.extend(blk)
        return out

    if ggml_type is GgmlType.Q8_K:
        out = []
        for off in range(0, (num_elements // 256) * 292, 292):
            d = float(struct.unpack_from("<f", data, off)[0])
            qs = struct.unpack_from("<256b", data, off + 4)
            out.extend(q * d for q in qs)
        return out

    if ggml_type is GgmlType.TQ1_0:
        pow3 = (1, 3, 9, 27, 81)
        out = []
        for off in range(0, (num_elements // 256) * 54, 54):
            qs = data[off : off + 48]
            qh = data[off + 48 : off + 52]
            d = float(struct.unpack_from("<e", data, off + 52)[0])
            blk = [0.0] * 256
            for n in range(5):
                for m in range(32):
                    xi = (((qs[m] * pow3[n]) & 0xFF) * 3) >> 8
                    blk[n * 32 + m] = (xi - 1) * d
            for n in range(5):
                for m in range(16):
                    xi = (((qs[32 + m] * pow3[n]) & 0xFF) * 3) >> 8
                    blk[160 + n * 16 + m] = (xi - 1) * d
            for n in range(4):
                for m in range(4):
                    xi = (((qh[m] * pow3[n]) & 0xFF) * 3) >> 8
                    blk[240 + n * 4 + m] = (xi - 1) * d
            out.extend(blk)
        return out

    if ggml_type is GgmlType.TQ2_0:
        out = []
        for off in range(0, (num_elements // 256) * 66, 66):
            qs = data[off : off + 64]
            d = float(struct.unpack_from("<e", data, off + 64)[0])
            blk = [0.0] * 256
            for half in range(2):
                base = 128 * half
                q_off = 32 * half
                for m in range(32):
                    b = qs[q_off + m]
                    for l in range(4):
                        blk[base + l * 32 + m] = (((b >> (2 * l)) & 3) - 1) * d
            out.extend(blk)
        return out

    if ggml_type is GgmlType.I2_S:
        packed_len = num_elements // 4
        scale = (
            float(struct.unpack_from("<f", data, packed_len)[0])
            if len(data) >= packed_len + 4
            else 1.0
        )
        out = []
        for off in range(0, packed_len, 32):
            blk = [0.0] * 128
            for gp in range(32):
                b = data[off + gp]
                blk[gp] = (((b >> 6) & 3) - 1) * scale
                blk[gp + 32] = (((b >> 4) & 3) - 1) * scale
                blk[gp + 64] = (((b >> 2) & 3) - 1) * scale
                blk[gp + 96] = ((b & 3) - 1) * scale
            out.extend(blk)
        return out

    if ggml_type is GgmlType.INFERENT_BIT1_58:
        row_len = cols if cols is not None else num_elements
        row_bytes = (row_len + 3) // 4
        rows = num_elements // row_len
        out = []
        decode_map = (0.0, 1.0, -1.0, 0.0)
        for r in range(rows):
            r_start = r * row_bytes
            for c in range(row_len):
                code = (data[r_start + c // 4] >> ((c % 4) * 2)) & 0x03
                out.append(decode_map[code])
        return out

    raise ValueError(f"Unsupported GgmlType for dequantization: {ggml_type!r}")


# ---------------------------------------------------------------------------
# GGUF v2 / v3 wire serializer
# ---------------------------------------------------------------------------


def _pack_gguf_str(value: str | bytes) -> bytes:
    raw = value if isinstance(value, (bytes, bytearray)) else value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + bytes(raw)


def _pack_gguf_value(value_type: GgufValueType, value: Any) -> bytes:
    if value_type is GgufValueType.UINT8:
        return struct.pack("<B", int(value))
    if value_type is GgufValueType.INT8:
        return struct.pack("<b", int(value))
    if value_type is GgufValueType.UINT16:
        return struct.pack("<H", int(value))
    if value_type is GgufValueType.INT16:
        return struct.pack("<h", int(value))
    if value_type is GgufValueType.UINT32:
        return struct.pack("<I", int(value))
    if value_type is GgufValueType.INT32:
        return struct.pack("<i", int(value))
    if value_type is GgufValueType.FLOAT32:
        return struct.pack("<f", float(value))
    if value_type is GgufValueType.BOOL:
        return struct.pack("<B", 1 if value else 0)
    if value_type is GgufValueType.STRING:
        return _pack_gguf_str(value)
    if value_type is GgufValueType.UINT64:
        return struct.pack("<Q", int(value))
    if value_type is GgufValueType.INT64:
        return struct.pack("<q", int(value))
    if value_type is GgufValueType.FLOAT64:
        return struct.pack("<d", float(value))
    if value_type is GgufValueType.ARRAY:
        elem_type, items = value
        et = GgufValueType(elem_type)
        buf = bytearray(struct.pack("<IQ", int(et), len(items)))
        for item in items:
            buf.extend(_pack_gguf_value(et, item))
        return bytes(buf)
    raise ValueError(f"Unsupported GgufValueType: {value_type!r}")


class GgufBuilder:
    """Pure-Python GGUF v2/v3 serializer reversing logical row-major dims to wire `ne`."""

    def __init__(
        self,
        *,
        version: int = 3,
        alignment: int = 32,
        emit_alignment_kv: bool | None = None,
    ) -> None:
        if version not in (2, 3):
            raise ValueError(f"GGUF version must be 2 or 3, got {version}")
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"alignment must be a positive power of two, got {alignment}")
        self._version = version
        self._alignment = alignment
        self._emit_alignment_kv = (alignment != 32) if emit_alignment_kv is None else emit_alignment_kv
        self._kvs: list[tuple[str, GgufValueType, Any]] = []
        self._tensors: list[GgufTensorSpec] = []

    def add_kv(self, key: str, value_type: GgufValueType, value: Any) -> "GgufBuilder":
        self._kvs.append((key, value_type, value))
        return self

    def add_string(self, key: str, value: str | bytes) -> "GgufBuilder":
        return self.add_kv(key, GgufValueType.STRING, value)

    def add_u32(self, key: str, value: int) -> "GgufBuilder":
        return self.add_kv(key, GgufValueType.UINT32, value)

    def add_u64(self, key: str, value: int) -> "GgufBuilder":
        return self.add_kv(key, GgufValueType.UINT64, value)

    def add_i32(self, key: str, value: int) -> "GgufBuilder":
        return self.add_kv(key, GgufValueType.INT32, value)

    def add_f32(self, key: str, value: float) -> "GgufBuilder":
        return self.add_kv(key, GgufValueType.FLOAT32, value)

    def add_bool(self, key: str, value: bool) -> "GgufBuilder":
        return self.add_kv(key, GgufValueType.BOOL, value)

    def add_array(
        self, key: str, elem_type: GgufValueType, values: Sequence[Any]
    ) -> "GgufBuilder":
        return self.add_kv(key, GgufValueType.ARRAY, (elem_type, list(values)))

    def add_tensor(self, spec: GgufTensorSpec) -> "GgufBuilder":
        if not spec.name:
            raise ValueError("Tensor name must be non-empty")
        if not (1 <= len(spec.dims) <= 4) or any(d <= 0 for d in spec.dims):
            raise ValueError(f"Invalid tensor dims {spec.dims!r} for {spec.name!r}")
        self._tensors.append(spec)
        return self

    def build_bytes(self) -> bytes:
        kvs = list(self._kvs)
        has_align = any(k == "general.alignment" for k, _, _ in kvs)
        if self._emit_alignment_kv and not has_align:
            kvs.insert(0, ("general.alignment", GgufValueType.UINT32, self._alignment))

        header = struct.pack("<4sIQQ", GGUF_MAGIC, self._version, len(self._tensors), len(kvs))

        kv_buf = bytearray()
        for key, vtype, val in kvs:
            kv_buf.extend(_pack_gguf_str(key))
            kv_buf.extend(struct.pack("<I", int(vtype)))
            kv_buf.extend(_pack_gguf_value(vtype, val))

        rel_offsets: list[int] = []
        cursor = 0
        for spec in self._tensors:
            rel = align_up(cursor, self._alignment)
            rel_offsets.append(rel)
            cursor = rel + len(spec.data)

        tensor_buf = bytearray()
        for spec, rel_off in zip(self._tensors, rel_offsets):
            tensor_buf.extend(_pack_gguf_str(spec.name))
            # Reverse logical row-major [rows, cols] -> GGUF wire innermost-first [cols, rows]
            ne = tuple(reversed(spec.dims))
            tensor_buf.extend(struct.pack("<I", len(ne)))
            for d in ne:
                tensor_buf.extend(struct.pack("<Q", int(d)))
            tensor_buf.extend(struct.pack("<IQ", int(spec.ggml_type), rel_off))

        prefix = header + bytes(kv_buf) + bytes(tensor_buf)
        data_offset = align_up(len(prefix), self._alignment)
        out = bytearray(prefix)
        out.extend(b"\x00" * (data_offset - len(prefix)))

        data_written = 0
        for spec, rel_off in zip(self._tensors, rel_offsets):
            if rel_off > data_written:
                out.extend(b"\x00" * (rel_off - data_written))
                data_written = rel_off
            out.extend(spec.data)
            data_written += len(spec.data)

        return bytes(out)

    def write(self, path: Path | str) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(self.build_bytes())
        return out_path


# ---------------------------------------------------------------------------
# Deterministic weight & vocabulary synthesis helpers
# ---------------------------------------------------------------------------


def _synth_weights(count: int, rng: random.Random, scale: float = 0.25) -> list[float]:
    return [rng.gauss(0.0, scale) for _ in range(count)]


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _build_tokenizer_metadata(
    builder: GgufBuilder,
    *,
    vocab_size: int,
    tokenizer_model: str,
    pre_tokenizer: str,
    include_chat_template: bool,
    chat_template: str | None,
    raw_non_utf8_token: bool,
) -> None:
    if vocab_size < 32:
        raise ValueError(f"vocab_size must be >= 32, got {vocab_size}")

    tokens: list[str | bytes] = []
    token_types: list[int] = []
    scores: list[float] = []
    merges: list[str] = []

    if tokenizer_model == "gpt2":
        b2u = _gpt2_bytes_to_unicode()
        specials = [
            ("<|endoftext|>", 3),
            ("<|im_start|>", 3),
            ("<|im_end|>", 3),
            ("<unk>", 2),
        ]
        for tok, tt in specials:
            tokens.append(tok)
            token_types.append(tt)

        # Include all printable ASCII, whitespace, and UTF-8 multi-byte 0x80..0xFF bytes
        priority_bytes = [0x0A, 0x09, 0x0D] + list(range(0x20, 0x7F)) + list(range(0x80, 0x100))
        extra_bytes = [b for b in range(256) if b not in set(priority_bytes)]
        for b in priority_bytes:
            if len(tokens) < vocab_size:
                tokens.append(b2u[b])
                token_types.append(1)

        # Common multi-char merges (with GPT-2 space marker 'Ġ' = b2u[0x20])
        sp = b2u[0x20]
        merge_pairs = [
            ("H", "e"),
            ("l", "l"),
            ("l", "o"),
            ("He", "ll"),
            ("Hell", "o"),
            (sp, "w"),
            ("o", "r"),
            ("l", "d"),
            (sp, "t"),
            ("h", "e"),
            (sp + "t", "he"),
            ("i", "n"),
            ("e", "r"),
            ("a", "n"),
            ("o", "n"),
            ("t", "o"),
            ("e", "s"),
            (sp, "a"),
            ("H", "i"),
        ]
        for left, right in merge_pairs:
            merged = left + right
            if len(tokens) < vocab_size and merged not in tokens:
                tokens.append(merged)
                token_types.append(1)
                merges.append(f"{left} {right}")

        for b in extra_bytes:
            if len(tokens) < vocab_size:
                tokens.append(b2u[b])
                token_types.append(1)

        idx = 0
        while len(tokens) < vocab_size:
            tokens.append(f"tok_{idx}")
            token_types.append(1)
            idx += 1

        bos_id = 0
        eos_id = 2
        unk_id = 3
        pad_id = 0
    else:
        # SentencePiece ("llama")
        specials = [
            ("<unk>", 2, 0.0),
            ("<s>", 3, 0.0),
            ("</s>", 3, 0.0),
            ("<|im_start|>", 3, 0.0),
            ("<|im_end|>", 3, 0.0),
            ("\u2581", 1, -1.0),
            ("\n", 1, -1.5),
        ]
        for tok, tt, sc in specials:
            tokens.append(tok)
            token_types.append(tt)
            scores.append(sc)

        for code in range(0x20, 0x7F):
            if len(tokens) < vocab_size:
                ch = "\u2581" if code == 0x20 else chr(code)
                if ch not in tokens:
                    tokens.append(ch)
                    token_types.append(1)
                    scores.append(-2.0)

        # UTF-8 continuation & multi-byte lead byte-fallback tokens (<0x80>..<0xFF>)
        for byte_val in range(0x80, 0x100):
            if len(tokens) < vocab_size:
                tokens.append(f"<0x{byte_val:02X}>")
                token_types.append(6)
                scores.append(-10.0)

        common_words = [
            "\u2581Hello",
            "\u2581world",
            "\u2581the",
            "\u2581is",
            "\u2581a",
            "\u2581to",
            "\u2581and",
            "\u2581of",
            "\u2581in",
            "\u2581Hi",
            "\u2581Test",
            "\u2581Count",
            "\u2581Once",
            "\u2581upon",
            "\u2581time",
            "\u2581You",
            "\u2581are",
            "\u2581helpful",
            "\u2581SNN",
            "\u2581Chromebook",
            "Hello",
            "world",
            "the",
            "ing",
            "ed",
            "er",
        ]
        for i, word in enumerate(common_words):
            if len(tokens) < vocab_size and word not in tokens:
                tokens.append(word)
                token_types.append(1)
                scores.append(-0.5 - i * 0.05)

        for byte_val in range(0x00, 0x80):
            if len(tokens) < vocab_size:
                tokens.append(f"<0x{byte_val:02X}>")
                token_types.append(6)
                scores.append(-10.0)

        idx = 0
        while len(tokens) < vocab_size:
            tokens.append(f"\u2581w{idx}")
            token_types.append(1)
            scores.append(-5.0 - idx * 0.01)
            idx += 1

        bos_id = 1
        eos_id = 2
        unk_id = 0
        pad_id = 0

    if raw_non_utf8_token:
        # Inject raw invalid UTF-8 bytes into a non-special token slot (EC7)
        target_idx = min(len(tokens) - 1, 10)
        tokens[target_idx] = b"\xff\xfe\x80"

    builder.add_string("tokenizer.ggml.model", tokenizer_model)
    if tokenizer_model == "gpt2":
        builder.add_string("tokenizer.ggml.pre", pre_tokenizer)
    builder.add_array("tokenizer.ggml.tokens", GgufValueType.STRING, tokens)
    builder.add_array("tokenizer.ggml.token_type", GgufValueType.INT32, token_types)
    if tokenizer_model == "gpt2":
        builder.add_array("tokenizer.ggml.merges", GgufValueType.STRING, merges)
    else:
        builder.add_array("tokenizer.ggml.scores", GgufValueType.FLOAT32, scores)

    builder.add_u32("tokenizer.ggml.bos_token_id", bos_id)
    builder.add_u32("tokenizer.ggml.eos_token_id", eos_id)
    builder.add_u32("tokenizer.ggml.unknown_token_id", unk_id)
    builder.add_u32("tokenizer.ggml.padding_token_id", pad_id)
    builder.add_bool("tokenizer.ggml.add_bos_token", tokenizer_model != "gpt2")

    if include_chat_template:
        tpl = chat_template or (
            "{% for message in messages %}"
            "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
            "{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        )
        builder.add_string("tokenizer.chat_template", tpl)


# ---------------------------------------------------------------------------
# High-level GGUF Presets
# ---------------------------------------------------------------------------


def build_minimal_valid_gguf(
    out_path: Path | str,
    *,
    alignment: int = 64,
    layers: int = 2,
    dim: int = 64,
    include_q8_0: bool = True,
    include_f32: bool = True,
    include_f16: bool = True,
    include_q4_0: bool = True,
    include_k_and_ternary: bool = False,
    seed: int = 42,
) -> Path:
    """Build a minimal valid GGUF v3 passing prebuilt baseline `inferent inspect --strict`.

    Uses ONLY the 9 baseline-supported GGML types (`F32`, `F16`, `Q4_0`, `Q8_0`,
    `Q2_K`, `I8`, `TQ1_0`, `TQ2_0`, `INFERENT_BIT1_58`).
    """
    rng = random.Random(seed)
    builder = GgufBuilder(version=3, alignment=alignment, emit_alignment_kv=True)
    builder.add_string("general.architecture", "inferent")
    builder.add_string("general.name", "synthetic-minimal-baseline")
    builder.add_u32("inferent.hidden_dim", dim)
    builder.add_u32("inferent.layer_count", layers)
    builder.add_f32("inferent.lif_beta", 0.85)
    builder.add_f32("inferent.lif_threshold", 0.5)

    for i in range(layers):
        vals = _synth_weights(dim * dim, rng, 0.5)
        builder.add_tensor(
            GgufTensorSpec(
                name=f"layers.{i}.bitlinear.weight",
                dims=(dim, dim),
                ggml_type=GgmlType.INFERENT_BIT1_58,
                data=encode_inferent_bit1_58(vals, cols=dim),
            )
        )

    if include_f32:
        builder.add_tensor(
            GgufTensorSpec(
                name="norm.f32.weight",
                dims=(dim,),
                ggml_type=GgmlType.F32,
                data=encode_f32([1.0] * dim),
            )
        )
    if include_f16:
        builder.add_tensor(
            GgufTensorSpec(
                name="embd.f16.weight",
                dims=(4, dim),
                ggml_type=GgmlType.F16,
                data=encode_f16(_synth_weights(4 * dim, rng, 0.2)),
            )
        )
    if include_q4_0:
        q_dim = align_up(dim, 32)
        builder.add_tensor(
            GgufTensorSpec(
                name="proj.q4_0.weight",
                dims=(4, q_dim),
                ggml_type=GgmlType.Q4_0,
                data=encode_q4_0(_synth_weights(4 * q_dim, rng, 0.4)),
            )
        )
    if include_q8_0:
        q_dim = align_up(dim, 32)
        builder.add_tensor(
            GgufTensorSpec(
                name="proj.q8_0.weight",
                dims=(4, q_dim),
                ggml_type=GgmlType.Q8_0,
                data=encode_q8_0(_synth_weights(4 * q_dim, rng, 0.4)),
            )
        )
    if include_k_and_ternary:
        k_dim = align_up(max(dim, 256), 256)
        builder.add_tensor(
            GgufTensorSpec(
                name="proj.q2_k.weight",
                dims=(2, k_dim),
                ggml_type=GgmlType.Q2_K,
                data=encode_q2_k(_synth_weights(2 * k_dim, rng, 0.4)),
            )
        )
        builder.add_tensor(
            GgufTensorSpec(
                name="proj.tq1_0.weight",
                dims=(2, k_dim),
                ggml_type=GgmlType.TQ1_0,
                data=encode_tq1_0(_synth_weights(2 * k_dim, rng, 0.4)),
            )
        )
        builder.add_tensor(
            GgufTensorSpec(
                name="proj.tq2_0.weight",
                dims=(2, k_dim),
                ggml_type=GgmlType.TQ2_0,
                data=encode_tq2_0(_synth_weights(2 * k_dim, rng, 0.4)),
            )
        )

    return builder.write(out_path)


def _add_transformer_arch_kvs(
    builder: GgufBuilder,
    *,
    arch: str,
    name: str,
    layers: int,
    dim: int,
    intermediate_dim: int,
    num_heads: int,
    num_kv_heads: int | None,
    head_dim: int | None,
    vocab_size: int,
    context_length: int,
    include_rope_freq_base: bool,
    rope_freq_base: float,
    include_rms_eps: bool,
    rms_eps: float,
) -> None:
    builder.add_string("general.architecture", arch)
    builder.add_string("general.name", name)
    builder.add_u32(f"{arch}.vocab_size", vocab_size)
    builder.add_u32(f"{arch}.context_length", context_length)
    builder.add_u32(f"{arch}.embedding_length", dim)
    builder.add_u32(f"{arch}.block_count", layers)
    builder.add_u32(f"{arch}.feed_forward_length", intermediate_dim)
    builder.add_u32(f"{arch}.attention.head_count", num_heads)
    if num_kv_heads is not None:
        builder.add_u32(f"{arch}.attention.head_count_kv", num_kv_heads)
    if head_dim is not None:
        builder.add_u32(f"{arch}.attention.key_length", head_dim)
        builder.add_u32(f"{arch}.attention.value_length", head_dim)
        builder.add_u32(f"{arch}.rope.dimension_count", head_dim)
    if include_rms_eps:
        builder.add_f32(f"{arch}.attention.layer_norm_rms_epsilon", rms_eps)
    if include_rope_freq_base:
        builder.add_f32(f"{arch}.rope.freq_base", rope_freq_base)


def build_llama_gguf(
    out_path: Path | str,
    *,
    layers: int = 2,
    dim: int = 64,
    intermediate_dim: int = 128,
    num_heads: int = 4,
    num_kv_heads: int | None = 2,
    vocab_size: int = 256,
    weight_type: GgmlType = GgmlType.Q8_0,
    tied_embeddings: bool = False,
    tokenizer_model: str = "llama",
    pre_tokenizer: str = "smollm",
    alignment: int = 32,
    include_chat_template: bool = True,
    chat_template: str | None = None,
    include_rope_freq_base: bool = True,
    include_rms_eps: bool = True,
    raw_non_utf8_token: bool = False,
    seed: int = 42,
) -> Path:
    """Build a complete synthetic Llama-architecture GGUF v3 model."""
    rng = random.Random(seed)
    eff_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
    head_dim = dim // num_heads
    q_dim = num_heads * head_dim
    kv_dim = eff_kv_heads * head_dim

    builder = GgufBuilder(version=3, alignment=alignment)
    _add_transformer_arch_kvs(
        builder,
        arch="llama",
        name="synthetic-llama-e2e",
        layers=layers,
        dim=dim,
        intermediate_dim=intermediate_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=None,
        vocab_size=vocab_size,
        context_length=512,
        include_rope_freq_base=include_rope_freq_base,
        rope_freq_base=10000.0,
        include_rms_eps=include_rms_eps,
        rms_eps=1e-5,
    )
    _build_tokenizer_metadata(
        builder,
        vocab_size=vocab_size,
        tokenizer_model=tokenizer_model,
        pre_tokenizer=pre_tokenizer,
        include_chat_template=include_chat_template,
        chat_template=chat_template,
        raw_non_utf8_token=raw_non_utf8_token,
    )

    embd_vals = _synth_weights(vocab_size * dim, rng, 0.25)
    builder.add_tensor(
        GgufTensorSpec(
            name="token_embd.weight",
            dims=(vocab_size, dim),
            ggml_type=weight_type,
            data=encode_tensor(embd_vals, weight_type, cols=dim),
        )
    )
    builder.add_tensor(
        GgufTensorSpec(
            name="output_norm.weight",
            dims=(dim,),
            ggml_type=GgmlType.F32,
            data=encode_f32([1.0] * dim),
        )
    )
    if not tied_embeddings:
        out_vals = _synth_weights(vocab_size * dim, rng, 0.25)
        builder.add_tensor(
            GgufTensorSpec(
                name="output.weight",
                dims=(vocab_size, dim),
                ggml_type=weight_type,
                data=encode_tensor(out_vals, weight_type, cols=dim),
            )
        )

    for i in range(layers):
        builder.add_tensor(
            GgufTensorSpec(
                name=f"blk.{i}.attn_norm.weight",
                dims=(dim,),
                ggml_type=GgmlType.F32,
                data=encode_f32([1.0] * dim),
            )
        )
        builder.add_tensor(
            GgufTensorSpec(
                name=f"blk.{i}.ffn_norm.weight",
                dims=(dim,),
                ggml_type=GgmlType.F32,
                data=encode_f32([1.0] * dim),
            )
        )
        linears = [
            (f"blk.{i}.attn_q.weight", (q_dim, dim)),
            (f"blk.{i}.attn_k.weight", (kv_dim, dim)),
            (f"blk.{i}.attn_v.weight", (kv_dim, dim)),
            (f"blk.{i}.attn_output.weight", (dim, q_dim)),
            (f"blk.{i}.ffn_gate.weight", (intermediate_dim, dim)),
            (f"blk.{i}.ffn_up.weight", (intermediate_dim, dim)),
            (f"blk.{i}.ffn_down.weight", (dim, intermediate_dim)),
        ]
        for tname, (rows, cols) in linears:
            vals = _synth_weights(rows * cols, rng, 0.3)
            builder.add_tensor(
                GgufTensorSpec(
                    name=tname,
                    dims=(rows, cols),
                    ggml_type=weight_type,
                    data=encode_tensor(vals, weight_type, cols=cols),
                )
            )

    return builder.write(out_path)


def build_qwen2_gguf(
    out_path: Path | str,
    *,
    layers: int = 2,
    dim: int = 64,
    intermediate_dim: int = 128,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    vocab_size: int = 256,
    weight_type: GgmlType = GgmlType.Q8_0,
    alignment: int = 32,
    seed: int = 43,
) -> Path:
    """Build a synthetic Qwen2.5-architecture GGUF v3 with Q/K/V F32 biases and ChatML."""
    rng = random.Random(seed)
    head_dim = dim // num_heads
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim

    builder = GgufBuilder(version=3, alignment=alignment)
    _add_transformer_arch_kvs(
        builder,
        arch="qwen2",
        name="synthetic-qwen2-e2e",
        layers=layers,
        dim=dim,
        intermediate_dim=intermediate_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=None,
        vocab_size=vocab_size,
        context_length=512,
        include_rope_freq_base=True,
        rope_freq_base=1_000_000.0,
        include_rms_eps=True,
        rms_eps=1e-6,
    )
    _build_tokenizer_metadata(
        builder,
        vocab_size=vocab_size,
        tokenizer_model="gpt2",
        pre_tokenizer="qwen2",
        include_chat_template=True,
        chat_template=None,
        raw_non_utf8_token=False,
    )

    builder.add_tensor(
        GgufTensorSpec(
            name="token_embd.weight",
            dims=(vocab_size, dim),
            ggml_type=weight_type,
            data=encode_tensor(_synth_weights(vocab_size * dim, rng, 0.25), weight_type, cols=dim),
        )
    )
    builder.add_tensor(
        GgufTensorSpec(
            name="output_norm.weight",
            dims=(dim,),
            ggml_type=GgmlType.F32,
            data=encode_f32([1.0] * dim),
        )
    )
    builder.add_tensor(
        GgufTensorSpec(
            name="output.weight",
            dims=(vocab_size, dim),
            ggml_type=weight_type,
            data=encode_tensor(_synth_weights(vocab_size * dim, rng, 0.25), weight_type, cols=dim),
        )
    )

    for i in range(layers):
        builder.add_tensor(
            GgufTensorSpec(
                name=f"blk.{i}.attn_norm.weight",
                dims=(dim,),
                ggml_type=GgmlType.F32,
                data=encode_f32([1.0] * dim),
            )
        )
        builder.add_tensor(
            GgufTensorSpec(
                name=f"blk.{i}.ffn_norm.weight",
                dims=(dim,),
                ggml_type=GgmlType.F32,
                data=encode_f32([1.0] * dim),
            )
        )
        # Qwen2 F32 attention Q/K/V biases (EC4)
        builder.add_tensor(
            GgufTensorSpec(
                name=f"blk.{i}.attn_q.bias",
                dims=(q_dim,),
                ggml_type=GgmlType.F32,
                data=encode_f32(_synth_weights(q_dim, rng, 0.15)),
            )
        )
        builder.add_tensor(
            GgufTensorSpec(
                name=f"blk.{i}.attn_k.bias",
                dims=(kv_dim,),
                ggml_type=GgmlType.F32,
                data=encode_f32(_synth_weights(kv_dim, rng, 0.15)),
            )
        )
        builder.add_tensor(
            GgufTensorSpec(
                name=f"blk.{i}.attn_v.bias",
                dims=(kv_dim,),
                ggml_type=GgmlType.F32,
                data=encode_f32(_synth_weights(kv_dim, rng, 0.15)),
            )
        )

        linears = [
            (f"blk.{i}.attn_q.weight", (q_dim, dim)),
            (f"blk.{i}.attn_k.weight", (kv_dim, dim)),
            (f"blk.{i}.attn_v.weight", (kv_dim, dim)),
            (f"blk.{i}.attn_output.weight", (dim, q_dim)),
            (f"blk.{i}.ffn_gate.weight", (intermediate_dim, dim)),
            (f"blk.{i}.ffn_up.weight", (intermediate_dim, dim)),
            (f"blk.{i}.ffn_down.weight", (dim, intermediate_dim)),
        ]
        for tname, (rows, cols) in linears:
            builder.add_tensor(
                GgufTensorSpec(
                    name=tname,
                    dims=(rows, cols),
                    ggml_type=weight_type,
                    data=encode_tensor(_synth_weights(rows * cols, rng, 0.3), weight_type, cols=cols),
                )
            )

    return builder.write(out_path)


def build_qwen3_gguf(
    out_path: Path | str,
    *,
    layers: int = 2,
    dim: int = 64,
    intermediate_dim: int = 128,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 32,
    vocab_size: int = 256,
    weight_type: GgmlType = GgmlType.Q8_0,
    alignment: int = 32,
    seed: int = 44,
) -> Path:
    """Build a synthetic Qwen3 GGUF v3 with explicit head_dim != dim/num_heads + QK-Norm."""
    rng = random.Random(seed)
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim

    builder = GgufBuilder(version=3, alignment=alignment)
    _add_transformer_arch_kvs(
        builder,
        arch="qwen3",
        name="synthetic-qwen3-e2e",
        layers=layers,
        dim=dim,
        intermediate_dim=intermediate_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        context_length=512,
        include_rope_freq_base=True,
        rope_freq_base=1_000_000.0,
        include_rms_eps=True,
        rms_eps=1e-6,
    )
    _build_tokenizer_metadata(
        builder,
        vocab_size=vocab_size,
        tokenizer_model="gpt2",
        pre_tokenizer="qwen2",
        include_chat_template=True,
        chat_template=None,
        raw_non_utf8_token=False,
    )

    # Tied embeddings (no output.weight)
    builder.add_tensor(
        GgufTensorSpec(
            name="token_embd.weight",
            dims=(vocab_size, dim),
            ggml_type=weight_type,
            data=encode_tensor(_synth_weights(vocab_size * dim, rng, 0.25), weight_type, cols=dim),
        )
    )
    builder.add_tensor(
        GgufTensorSpec(
            name="output_norm.weight",
            dims=(dim,),
            ggml_type=GgmlType.F32,
            data=encode_f32([1.0] * dim),
        )
    )

    for i in range(layers):
        builder.add_tensor(
            GgufTensorSpec(
                name=f"blk.{i}.attn_norm.weight",
                dims=(dim,),
                ggml_type=GgmlType.F32,
                data=encode_f32([1.0] * dim),
            )
        )
        builder.add_tensor(
            GgufTensorSpec(
                name=f"blk.{i}.ffn_norm.weight",
                dims=(dim,),
                ggml_type=GgmlType.F32,
                data=encode_f32([1.0] * dim),
            )
        )
        # Qwen3 QK-Norm weights (F32, [head_dim])
        builder.add_tensor(
            GgufTensorSpec(
                name=f"blk.{i}.attn_q_norm.weight",
                dims=(head_dim,),
                ggml_type=GgmlType.F32,
                data=encode_f32([1.0] * head_dim),
            )
        )
        builder.add_tensor(
            GgufTensorSpec(
                name=f"blk.{i}.attn_k_norm.weight",
                dims=(head_dim,),
                ggml_type=GgmlType.F32,
                data=encode_f32([1.0] * head_dim),
            )
        )

        linears = [
            (f"blk.{i}.attn_q.weight", (q_dim, dim)),
            (f"blk.{i}.attn_k.weight", (kv_dim, dim)),
            (f"blk.{i}.attn_v.weight", (kv_dim, dim)),
            (f"blk.{i}.attn_output.weight", (dim, q_dim)),
            (f"blk.{i}.ffn_gate.weight", (intermediate_dim, dim)),
            (f"blk.{i}.ffn_up.weight", (intermediate_dim, dim)),
            (f"blk.{i}.ffn_down.weight", (dim, intermediate_dim)),
        ]
        for tname, (rows, cols) in linears:
            builder.add_tensor(
                GgufTensorSpec(
                    name=tname,
                    dims=(rows, cols),
                    ggml_type=weight_type,
                    data=encode_tensor(_synth_weights(rows * cols, rng, 0.3), weight_type, cols=cols),
                )
            )

    return builder.write(out_path)


def build_mixed_quant_gguf(
    out_path: Path | str,
    *,
    dim: int = 256,
    intermediate_dim: int = 512,
    layers: int = 2,
    vocab_size: int = 256,
    tensor_types: Sequence[GgmlType] = (
        GgmlType.Q5_0,
        GgmlType.Q4_1,
        GgmlType.Q4_K,
        GgmlType.Q6_K,
        GgmlType.Q8_0,
        GgmlType.BF16,
        GgmlType.F16,
        GgmlType.F32,
    ),
    alignment: int = 32,
    seed: int = 45,
) -> Path:
    """Build a mixed-quant Llama GGUF v3 exercising multiple GGML block formats together."""
    if not tensor_types:
        raise ValueError("tensor_types must be non-empty")
    rng = random.Random(seed)
    num_heads = 4
    num_kv_heads = 2
    head_dim = dim // num_heads
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim

    builder = GgufBuilder(version=3, alignment=alignment)
    _add_transformer_arch_kvs(
        builder,
        arch="llama",
        name="synthetic-mixed-quant-e2e",
        layers=layers,
        dim=dim,
        intermediate_dim=intermediate_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=None,
        vocab_size=vocab_size,
        context_length=512,
        include_rope_freq_base=True,
        rope_freq_base=10000.0,
        include_rms_eps=True,
        rms_eps=1e-5,
    )
    _build_tokenizer_metadata(
        builder,
        vocab_size=vocab_size,
        tokenizer_model="llama",
        pre_tokenizer="default",
        include_chat_template=True,
        chat_template=None,
        raw_non_utf8_token=False,
    )

    embd_type = tensor_types[0]
    builder.add_tensor(
        GgufTensorSpec(
            name="token_embd.weight",
            dims=(vocab_size, dim),
            ggml_type=embd_type,
            data=encode_tensor(_synth_weights(vocab_size * dim, rng, 0.25), embd_type, cols=dim),
        )
    )
    builder.add_tensor(
        GgufTensorSpec(
            name="output_norm.weight",
            dims=(dim,),
            ggml_type=GgmlType.F32,
            data=encode_f32([1.0] * dim),
        )
    )
    out_type = tensor_types[-1]
    builder.add_tensor(
        GgufTensorSpec(
            name="output.weight",
            dims=(vocab_size, dim),
            ggml_type=out_type,
            data=encode_tensor(_synth_weights(vocab_size * dim, rng, 0.25), out_type, cols=dim),
        )
    )

    type_idx = 0
    for i in range(layers):
        builder.add_tensor(
            GgufTensorSpec(
                name=f"blk.{i}.attn_norm.weight",
                dims=(dim,),
                ggml_type=GgmlType.F32,
                data=encode_f32([1.0] * dim),
            )
        )
        builder.add_tensor(
            GgufTensorSpec(
                name=f"blk.{i}.ffn_norm.weight",
                dims=(dim,),
                ggml_type=GgmlType.F32,
                data=encode_f32([1.0] * dim),
            )
        )
        linears = [
            (f"blk.{i}.attn_q.weight", (q_dim, dim)),
            (f"blk.{i}.attn_k.weight", (kv_dim, dim)),
            (f"blk.{i}.attn_v.weight", (kv_dim, dim)),
            (f"blk.{i}.attn_output.weight", (dim, q_dim)),
            (f"blk.{i}.ffn_gate.weight", (intermediate_dim, dim)),
            (f"blk.{i}.ffn_up.weight", (intermediate_dim, dim)),
            (f"blk.{i}.ffn_down.weight", (dim, intermediate_dim)),
        ]
        for tname, (rows, cols) in linears:
            gtype = tensor_types[type_idx % len(tensor_types)]
            type_idx += 1
            builder.add_tensor(
                GgufTensorSpec(
                    name=tname,
                    dims=(rows, cols),
                    ggml_type=gtype,
                    data=encode_tensor(_synth_weights(rows * cols, rng, 0.3), gtype, cols=cols),
                )
            )

    return builder.write(out_path)


def build_zero_or_nan_gguf(
    out_path: Path | str,
    *,
    mode: Literal["all_zero", "nan", "inf"] = "all_zero",
    dim: int = 64,
) -> Path:
    """Build a valid Llama GGUF whose `blk.0.attn_q.weight` (F32) is all-zero, NaN, or Inf (EC8)."""
    rng = random.Random(88)
    intermediate_dim = dim * 2
    num_heads = 4
    num_kv_heads = 2
    head_dim = dim // num_heads
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    vocab_size = 256

    builder = GgufBuilder(version=3, alignment=32)
    _add_transformer_arch_kvs(
        builder,
        arch="llama",
        name=f"synthetic-ec8-{mode}",
        layers=1,
        dim=dim,
        intermediate_dim=intermediate_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=None,
        vocab_size=vocab_size,
        context_length=256,
        include_rope_freq_base=True,
        rope_freq_base=10000.0,
        include_rms_eps=True,
        rms_eps=1e-5,
    )
    _build_tokenizer_metadata(
        builder,
        vocab_size=vocab_size,
        tokenizer_model="llama",
        pre_tokenizer="default",
        include_chat_template=True,
        chat_template=None,
        raw_non_utf8_token=False,
    )

    builder.add_tensor(
        GgufTensorSpec(
            name="token_embd.weight",
            dims=(vocab_size, dim),
            ggml_type=GgmlType.F32,
            data=encode_f32(_synth_weights(vocab_size * dim, rng, 0.2)),
        )
    )
    builder.add_tensor(
        GgufTensorSpec(
            name="output_norm.weight",
            dims=(dim,),
            ggml_type=GgmlType.F32,
            data=encode_f32([1.0] * dim),
        )
    )
    builder.add_tensor(
        GgufTensorSpec(
            name="blk.0.attn_norm.weight",
            dims=(dim,),
            ggml_type=GgmlType.F32,
            data=encode_f32([1.0] * dim),
        )
    )
    builder.add_tensor(
        GgufTensorSpec(
            name="blk.0.ffn_norm.weight",
            dims=(dim,),
            ggml_type=GgmlType.F32,
            data=encode_f32([1.0] * dim),
        )
    )

    if mode == "all_zero":
        special_vals = [0.0] * (q_dim * dim)
    elif mode == "nan":
        special_vals = _synth_weights(q_dim * dim, rng, 0.2)
        special_vals[0] = float("nan")
        special_vals[len(special_vals) // 2] = float("nan")
    elif mode == "inf":
        special_vals = _synth_weights(q_dim * dim, rng, 0.2)
        special_vals[0] = float("inf")
        special_vals[-1] = float("-inf")
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    builder.add_tensor(
        GgufTensorSpec(
            name="blk.0.attn_q.weight",
            dims=(q_dim, dim),
            ggml_type=GgmlType.F32,
            data=encode_f32(special_vals),
        )
    )
    for tname, (rows, cols) in (
        ("blk.0.attn_k.weight", (kv_dim, dim)),
        ("blk.0.attn_v.weight", (kv_dim, dim)),
        ("blk.0.attn_output.weight", (dim, q_dim)),
        ("blk.0.ffn_gate.weight", (intermediate_dim, dim)),
        ("blk.0.ffn_up.weight", (intermediate_dim, dim)),
        ("blk.0.ffn_down.weight", (dim, intermediate_dim)),
    ):
        builder.add_tensor(
            GgufTensorSpec(
                name=tname,
                dims=(rows, cols),
                ggml_type=GgmlType.F32,
                data=encode_f32(_synth_weights(rows * cols, rng, 0.25)),
            )
        )

    return builder.write(out_path)


HostileGgufVariant = Literal[
    "bad_magic",
    "bad_version",
    "huge_kv_count",
    "huge_tensor_count",
    "overlapping_spans",
    "truncated_payload",
    "long_tensor_name",
    "unknown_ggml_type",
    "duplicate_tensor_name",
]


def build_hostile_gguf(out_path: Path | str, variant: HostileGgufVariant) -> Path:
    """Build hostile or malformed GGUF files for security and bounds-checking tests (EC14)."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if variant == "bad_magic":
        payload = struct.pack("<4sIQQ", b"BAD!", 3, 0, 0) + b"\x00" * 32
        path.write_bytes(payload)
        return path

    if variant == "bad_version":
        payload = struct.pack("<4sIQQ", GGUF_MAGIC, 99, 0, 0) + b"\x00" * 32
        path.write_bytes(payload)
        return path

    if variant == "huge_kv_count":
        payload = struct.pack("<4sIQQ", GGUF_MAGIC, 3, 0, 0xFFFF_FFFF_FFFF_FFFF) + b"\x00" * 16
        path.write_bytes(payload)
        return path

    if variant == "huge_tensor_count":
        payload = struct.pack("<4sIQQ", GGUF_MAGIC, 3, 0xFFFF_FFFF_FFFF_FFFF, 0) + b"\x00" * 16
        path.write_bytes(payload)
        return path

    if variant == "overlapping_spans":
        # Two F32 tensors both claiming relative_offset = 0
        hdr = struct.pack("<4sIQQ", GGUF_MAGIC, 3, 2, 0)
        t1 = _pack_gguf_str("t0.weight") + struct.pack("<IQ", 1, 16) + struct.pack("<IQ", 0, 0)
        t2 = _pack_gguf_str("t1.weight") + struct.pack("<IQ", 1, 16) + struct.pack("<IQ", 0, 0)
        prefix = hdr + t1 + t2
        data_off = align_up(len(prefix), 32)
        payload = prefix + b"\x00" * (data_off - len(prefix)) + encode_f32([1.0] * 16)
        path.write_bytes(payload)
        return path

    if variant == "truncated_payload":
        b = GgufBuilder(version=3, alignment=64, emit_alignment_kv=True)
        b.add_string("general.architecture", "llama")
        b.add_tensor(
            GgufTensorSpec("t0.weight", (8, 8), GgmlType.F32, encode_f32([1.0] * 64))
        )
        raw = b.build_bytes()
        path.write_bytes(raw[:-16])
        return path

    if variant == "long_tensor_name":
        # Valid GGUF, but tensor name is 80 bytes (> 64B INF1 max)
        long_name = "blk.0." + ("x" * 74)
        assert len(long_name.encode("utf-8")) == 80
        b = GgufBuilder(version=3, alignment=64, emit_alignment_kv=True)
        b.add_string("general.architecture", "llama")
        b.add_tensor(
            GgufTensorSpec(long_name, (8, 8), GgmlType.F32, encode_f32([0.5] * 64))
        )
        return b.write(path)

    if variant == "unknown_ggml_type":
        hdr = struct.pack("<4sIQQ", GGUF_MAGIC, 3, 1, 0)
        t0 = _pack_gguf_str("bogus.weight") + struct.pack("<IQ", 1, 16) + struct.pack("<IQ", 9999, 0)
        prefix = hdr + t0
        data_off = align_up(len(prefix), 32)
        payload = prefix + b"\x00" * (data_off - len(prefix)) + b"\x00" * 64
        path.write_bytes(payload)
        return path

    if variant == "duplicate_tensor_name":
        hdr = struct.pack("<4sIQQ", GGUF_MAGIC, 3, 2, 0)
        t1 = _pack_gguf_str("dup.weight") + struct.pack("<IQ", 1, 16) + struct.pack("<IQ", 0, 0)
        t2 = _pack_gguf_str("dup.weight") + struct.pack("<IQ", 1, 16) + struct.pack("<IQ", 0, 64)
        prefix = hdr + t1 + t2
        data_off = align_up(len(prefix), 32)
        payload = prefix + b"\x00" * (data_off - len(prefix)) + encode_f32([1.0] * 32)
        path.write_bytes(payload)
        return path

    raise ValueError(f"Unknown hostile GGUF variant: {variant!r}")
