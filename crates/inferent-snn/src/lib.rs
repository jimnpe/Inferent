//! Event-driven Spiking Neural Network (SNN) dynamics and SIMD-accelerated
//! BitLinear 1.58-bit ternary (`{-1, 0, +1}`) matrix kernels.
//!
//! Owned by the **SNN & Math Agent**.
//!
//! # Architecture
//! - [`bitlinear`]: Safe 1.58-bit ternary packing/unpacking, absmean quantization, and
//!   zero-copy [`BitLinearLayer`] projections borrowing [`inferent_memory::MappedTensorSlice`].
//! - [`simd`]: Runtime CPU feature detection and multiplication-free ternary SIMD kernels
//!   (AVX-512, AVX2, AArch64 NEON, and portable safe scalar fallback). All `unsafe`
//!   intrinsics are strictly isolated inside `simd::x86_64` and `simd::aarch64`.
//! - [`lif`]: 64-byte cache-line-aligned Leaky Integrate-and-Fire ([`LifLayer`]) neuron
//!   dynamics with dynamic adaptive firing thresholds and soft/hard reset.
//! - [`temporal`]: Zero-allocation-per-step [`TemporalRingBuffer`] storing bounded sparse
//!   spike windows and compact rolling temporal context.
//! - [`runtime`]: End-to-end multi-layer [`SnnRuntime`] (alias [`SnnEngine`]) combining
//!   zero-copy BitLinear projections, LIF spike emission, sparse propagation, and telemetry.

#![deny(unsafe_code)]

pub mod bitlinear;
pub mod lif;
pub mod ops;
pub mod runtime;
pub mod simd;
pub mod temporal;

use inferent_core::SimdBackend;

pub use bitlinear::{
    forward_dense_view, forward_dense_view_per_row, forward_spikes_view,
    forward_spikes_view_per_row, pack_ternary_matrix_aligned, pack_ternary_row,
    pack_ternary_row_into, quantize_f32_rows_to_balanced_ternary_planes,
    quantize_f32_rows_to_ternary, quantize_f32_to_ternary, unpack_ternary_row_lossy,
    unpack_ternary_row_strict, BitLinearLayer, BitLinearMultiPlane,
};
pub use lif::{validate_lif_config, AlignedStateBuffer, LifLayer};
pub use ops::{
    apply_rope_inplace, apply_rope_partial_inplace, dot_f16_f32, gelu_tanh, lif_gate_step,
    relu_squared, relu_squared_inplace, rmsnorm_into, silu, silu_inplace, softmax_inplace,
};
pub use runtime::{encode_input_spikes, SnnEngine, SnnRuntime, StepOutput};
pub use simd::{
    accumulate_spikes_into, accumulate_spikes_into_per_row, accumulate_spikes_planes,
    detect_backend, dot_ternary_f32, is_backend_supported, matvec_ternary_dense,
    matvec_ternary_dense_per_row, matvec_ternary_planes_dense, parallel_for_chunks_mut,
    pool_threads,
};
pub use temporal::TemporalRingBuffer;

/// Returns the highest-performance SIMD backend supported by the current CPU at runtime.
#[inline]
pub fn active_simd_backend() -> SimdBackend {
    simd::detect_backend()
}
