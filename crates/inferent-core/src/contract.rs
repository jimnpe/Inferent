//! Cross-crate traits and data contracts shared between `inferent-memory`,
//! `inferent-snn`, `inferent-ffi`, and `inferent-cli`.

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::layout::{DType, TensorShape};

/// Read-only zero-copy tensor slice interface implemented by `MappedTensorSlice<'a>`.
///
/// Consumed by `inferent-snn` kernels so compute routines never require raw pointer
/// arithmetic or heap copies of model weights.
pub trait TensorSliceView {
    /// Canonical tensor name.
    fn name(&self) -> &str;

    /// Logical tensor dimensions.
    fn shape(&self) -> TensorShape;

    /// Storage data type.
    fn dtype(&self) -> DType;

    /// Per-tensor scaling factor (`gamma`) for BitLinear 1.58-bit weights.
    fn scale(&self) -> f32;

    /// Stride in bytes between consecutive rows.
    fn row_stride_bytes(&self) -> usize;

    /// Raw zero-copy byte view of the entire tensor payload.
    fn as_bytes(&self) -> &[u8];

    /// Safe bounds-checked view of packed/element bytes for a single row.
    fn row_bytes(&self, row: usize) -> Result<&[u8]>;

    /// Returns `true` if the backing pointer is aligned to `CACHE_LINE_SIZE` (64 bytes).
    fn is_cache_aligned(&self) -> bool;
}

/// Discrete event emitted by a Leaky Integrate-and-Fire (LIF) neuron when membrane
/// potential crosses dynamic threshold `V_th`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpikeEvent {
    /// Neuron index within the layer.
    pub index: u32,
    /// Spike polarity: `+1` for excitatory (`V >= V_th`), `-1` for inhibitory (`V <= -V_th`).
    pub polarity: i8,
    /// Discrete temporal step at which the spike fired.
    pub timestamp: u32,
}

/// Configuration parameters for Leaky Integrate-and-Fire (LIF) neuron dynamics.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LifConfig {
    /// Membrane leak / decay factor `beta` in `(0.0, 1.0]`.
    pub beta: f32,
    /// Baseline firing threshold `V_th_0` (`> 0.0`).
    pub base_threshold: f32,
    /// Dynamic threshold boost added after a neuron fires (`>= 0.0`).
    pub adaptive_threshold_boost: f32,
    /// Exponential decay of dynamic threshold excess toward `base_threshold` in `[0.0, 1.0]`.
    pub threshold_decay: f32,
    /// If `true`, subtract threshold on spike (reset-by-subtraction); otherwise reset to `0.0`.
    pub soft_reset: bool,
}

impl Default for LifConfig {
    fn default() -> Self {
        Self {
            beta: 0.85,
            base_threshold: 0.5,
            adaptive_threshold_boost: 0.15,
            threshold_decay: 0.9,
            soft_reset: true,
        }
    }
}

/// Active SIMD instruction set selected at runtime for 1.58-bit ternary kernels.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SimdBackend {
    /// Intel/AMD AVX-512 (`avx512f` + `avx512bw`).
    Avx512 = 3,
    /// Intel/AMD AVX2 (`avx2`).
    Avx2 = 2,
    /// ARM64 NEON (`neon`).
    Neon = 1,
    /// Portable safe scalar fallback.
    Scalar = 0,
}

impl SimdBackend {
    /// Canonical lowercase label for CLI and metrics output.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Avx512 => "avx512",
            Self::Avx2 => "avx2",
            Self::Neon => "neon",
            Self::Scalar => "scalar",
        }
    }
}

/// Telemetry emitted after an event-driven SNN execution step.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ExecutionMetrics {
    /// Total synaptic evaluations across all executed layers if dense.
    pub total_synapses: u64,
    /// Number of input spikes that crossed dynamic threshold `V_th`.
    pub active_spikes: u64,
    /// Number of zero-state synaptic accumulations completely skipped.
    pub skipped_zero_ops: u64,
    /// Number of multiplication-free ternary add/subtract operations executed.
    pub ternary_add_subs: u64,
    /// SIMD backend active during execution.
    pub backend_id: u32,
}

impl ExecutionMetrics {
    /// Fraction of potential synaptic operations skipped due to spike sparsity in `[0.0, 1.0]`.
    pub fn sparsity_ratio(&self) -> f64 {
        if self.total_synapses == 0 {
            0.0
        } else {
            (self.skipped_zero_ops as f64) / (self.total_synapses as f64)
        }
    }
}

/// High-level model header metadata parsed from `.infb` or GGUF archives.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelMetadata {
    /// Source archive format (`"INF1"` or `"GGUF"`).
    pub format: String,
    /// Format version number.
    pub version: u32,
    /// Hidden state width (if specified by the archive).
    pub hidden_dim: usize,
    /// Number of spiking transformer / BitLinear layers.
    pub layer_count: usize,
    /// Default LIF decay `beta`.
    pub lif_beta: f32,
    /// Default LIF threshold `v_th`.
    pub lif_threshold: f32,
    /// Number of tensors in the archive.
    pub tensor_count: usize,
    /// Total mapped file size in bytes.
    pub file_size_bytes: usize,
}

#[cfg(test)]
mod tests {
    use core::mem::{align_of, offset_of, size_of};

    use super::*;

    #[test]
    fn ffi_repr_c_layouts_unchanged() {
        // SpikeEvent <-> InferentSpikeEvent { uint32_t index; int8_t polarity; uint32_t timestamp; }
        assert_eq!(align_of::<SpikeEvent>(), 4);
        assert_eq!(size_of::<SpikeEvent>(), 12);
        assert_eq!(offset_of!(SpikeEvent, index), 0);
        assert_eq!(offset_of!(SpikeEvent, polarity), 4);
        assert_eq!(offset_of!(SpikeEvent, timestamp), 8);

        // ExecutionMetrics <-> InferentExecutionMetrics { 4x uint64_t; uint32_t backend_id; }
        assert_eq!(align_of::<ExecutionMetrics>(), 8);
        assert_eq!(size_of::<ExecutionMetrics>(), 40);
        assert_eq!(offset_of!(ExecutionMetrics, total_synapses), 0);
        assert_eq!(offset_of!(ExecutionMetrics, active_spikes), 8);
        assert_eq!(offset_of!(ExecutionMetrics, skipped_zero_ops), 16);
        assert_eq!(offset_of!(ExecutionMetrics, ternary_add_subs), 24);
        assert_eq!(offset_of!(ExecutionMetrics, backend_id), 32);

        // LifConfig { 4x f32; bool; }
        assert_eq!(align_of::<LifConfig>(), 4);
        assert_eq!(size_of::<LifConfig>(), 20);
        assert_eq!(offset_of!(LifConfig, beta), 0);
        assert_eq!(offset_of!(LifConfig, base_threshold), 4);
        assert_eq!(offset_of!(LifConfig, adaptive_threshold_boost), 8);
        assert_eq!(offset_of!(LifConfig, threshold_decay), 12);
        assert_eq!(offset_of!(LifConfig, soft_reset), 16);

        // SimdBackend <-> InferentSimdBackend
        assert_eq!(size_of::<SimdBackend>(), 4);
        assert_eq!(SimdBackend::Scalar as u32, 0);
        assert_eq!(SimdBackend::Neon as u32, 1);
        assert_eq!(SimdBackend::Avx2 as u32, 2);
        assert_eq!(SimdBackend::Avx512 as u32, 3);
    }

    #[test]
    fn contract_types_serde_roundtrip() {
        for (backend, expected) in [
            (SimdBackend::Avx512, "\"avx512\""),
            (SimdBackend::Avx2, "\"avx2\""),
            (SimdBackend::Neon, "\"neon\""),
            (SimdBackend::Scalar, "\"scalar\""),
        ] {
            let json = serde_json::to_string(&backend).unwrap();
            assert_eq!(json, expected);
            assert_eq!(json, format!("\"{}\"", backend.as_str()));
            let back: SimdBackend = serde_json::from_str(&json).unwrap();
            assert_eq!(back, backend);
        }

        // Partial LifConfig JSON must fill missing fields from Default.
        let partial_lif: LifConfig = serde_json::from_str(r#"{"beta": 0.9}"#).unwrap();
        let def = LifConfig::default();
        assert_eq!(partial_lif.beta, 0.9);
        assert_eq!(partial_lif.base_threshold, def.base_threshold);
        assert_eq!(partial_lif.adaptive_threshold_boost, def.adaptive_threshold_boost);
        assert_eq!(partial_lif.threshold_decay, def.threshold_decay);
        assert_eq!(partial_lif.soft_reset, def.soft_reset);

        let spike = SpikeEvent {
            index: 17,
            polarity: -1,
            timestamp: 42,
        };
        let spike_rt: SpikeEvent =
            serde_json::from_str(&serde_json::to_string(&spike).unwrap()).unwrap();
        assert_eq!(spike_rt, spike);

        let metrics = ExecutionMetrics {
            total_synapses: 1024,
            active_spikes: 12,
            skipped_zero_ops: 800,
            ternary_add_subs: 224,
            backend_id: SimdBackend::Avx2 as u32,
        };
        let metrics_rt: ExecutionMetrics =
            serde_json::from_str(&serde_json::to_string(&metrics).unwrap()).unwrap();
        assert_eq!(metrics_rt, metrics);

        for dtype in [
            DType::Bit1_58,
            DType::F32,
            DType::F16,
            DType::I8,
            DType::U8,
        ] {
            let json = serde_json::to_string(&dtype).unwrap();
            assert_eq!(json, format!("\"{}\"", dtype.name()));
            let back: DType = serde_json::from_str(&json).unwrap();
            assert_eq!(back, dtype);
        }
    }
}
