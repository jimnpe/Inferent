//! End-to-end event-driven multi-layer Spiking Neural Network execution runtime
//! combining zero-copy [`BitLinearLayer`] projections, cache-line-aligned [`LifLayer`]
//! dynamics, and bounded [`TemporalRingBuffer`] temporal context.

#![forbid(unsafe_code)]

use inferent_core::{
    ExecutionMetrics, InferentError, LifConfig, Result, SimdBackend, SpikeEvent,
};
use inferent_memory::MappedTensorSlice;

use crate::bitlinear::BitLinearLayer;
use crate::lif::LifLayer;
use crate::temporal::TemporalRingBuffer;

/// Snapshot returned after executing one discrete timestep of [`SnnRuntime`].
#[derive(Debug, Clone, PartialEq)]
pub struct StepOutput {
    /// Discrete temporal step index executed.
    pub timestamp: u32,
    /// Output layer synaptic currents (`scale * W * x`) prior to LIF integration.
    pub output_currents: Vec<f32>,
    /// Output layer membrane potentials after LIF integration and reset.
    pub membrane_potentials: Vec<f32>,
    /// Sparse ternary spikes emitted by the final LIF layer at `timestamp`.
    pub emitted_spikes: Vec<SpikeEvent>,
    /// Compact rolling signed temporal context from [`TemporalRingBuffer`].
    pub temporal_context: Vec<f32>,
    /// Aggregated telemetry across all layers executed during this step.
    pub metrics: ExecutionMetrics,
}

/// Encodes a continuous `f32` activation slice into sparse ternary [`SpikeEvent`]s
/// using symmetric thresholding (`val >= threshold => +1`, `val <= -threshold => -1`).
///
/// Clears `spikes_out` and reuses its capacity to avoid per-step heap allocations.
/// Returns the number of emitted spikes.
pub fn encode_input_spikes(
    input: &[f32],
    threshold: f32,
    timestamp: u32,
    spikes_out: &mut Vec<SpikeEvent>,
) -> Result<usize> {
    if !threshold.is_finite() || threshold <= 0.0 {
        return Err(InferentError::InvalidConfig(format!(
            "spike encoding threshold must be finite and > 0.0, found {}",
            threshold
        )));
    }
    if input.len() > (u32::MAX as usize) {
        return Err(InferentError::DimensionMismatch(format!(
            "input length {} exceeds u32 neuron index limit",
            input.len()
        )));
    }

    spikes_out.clear();
    for (idx, &val) in input.iter().enumerate() {
        if val >= threshold {
            spikes_out.push(SpikeEvent {
                index: idx as u32,
                polarity: 1,
                timestamp,
            });
        } else if val <= -threshold {
            spikes_out.push(SpikeEvent {
                index: idx as u32,
                polarity: -1,
                timestamp,
            });
        }
    }
    Ok(spikes_out.len())
}

/// Event-driven multi-layer 1.58-bit Spiking Neural Network execution runtime.
///
/// Holds zero-copy [`BitLinearLayer`] projections, corresponding cache-line-aligned
/// [`LifLayer`] state, a bounded [`TemporalRingBuffer`], and pre-allocated reusable
/// scratch buffers so forward steps run with minimal/zero per-step allocations.
#[derive(Debug)]
pub struct SnnRuntime<'a> {
    layers: Vec<BitLinearLayer<'a>>,
    lif_layers: Vec<LifLayer>,
    temporal_buffer: TemporalRingBuffer,
    /// Reusable synaptic current buffer sized to `max(layer.rows())`.
    current_buf: Vec<f32>,
    /// Ping-pong sparse spike buffer A (holds latest layer's emitted spikes after step).
    spikes_a: Vec<SpikeEvent>,
    /// Ping-pong sparse spike buffer B.
    spikes_b: Vec<SpikeEvent>,
    /// Monotonic discrete timestep counter.
    step_counter: u32,
}

/// Backward-compatible alias matching architectural delegation terminology.
pub type SnnEngine<'a> = SnnRuntime<'a>;

impl<'a> SnnRuntime<'a> {
    /// Constructs a multi-layer `SnnRuntime` sharing a uniform [`LifConfig`] across all layers.
    pub fn new(
        layers: Vec<BitLinearLayer<'a>>,
        lif_config: LifConfig,
        temporal_window: usize,
    ) -> Result<Self> {
        let configs = vec![lif_config; layers.len()];
        Self::with_layer_configs(layers, &configs, temporal_window)
    }

    /// Constructs a multi-layer `SnnRuntime` with per-layer [`LifConfig`] settings.
    pub fn with_layer_configs(
        layers: Vec<BitLinearLayer<'a>>,
        lif_configs: &[LifConfig],
        temporal_window: usize,
    ) -> Result<Self> {
        if layers.is_empty() {
            return Err(InferentError::InvalidConfig(
                "SnnRuntime requires at least one BitLinear layer".into(),
            ));
        }
        if lif_configs.len() != layers.len() {
            return Err(InferentError::DimensionMismatch(format!(
                "expected {} LIF configs to match layer count, found {}",
                layers.len(),
                lif_configs.len()
            )));
        }

        // Validate dimension chaining across adjacent layers: layer[i].cols == layer[i-1].rows.
        for idx in 1..layers.len() {
            let prev_out = layers[idx - 1].rows();
            let curr_in = layers[idx].cols();
            if curr_in != prev_out {
                return Err(InferentError::DimensionMismatch(format!(
                    "layer {} input dimension {} does not match layer {} output dimension {}",
                    idx,
                    curr_in,
                    idx - 1,
                    prev_out
                )));
            }
        }

        let mut lif_layers = Vec::with_capacity(layers.len());
        let mut max_width = 0usize;
        for (layer, &cfg) in layers.iter().zip(lif_configs.iter()) {
            let width = layer.rows();
            max_width = max_width.max(width);
            lif_layers.push(LifLayer::new(width, cfg)?);
        }

        let output_dim = layers[layers.len() - 1].rows();
        let temporal_buffer = TemporalRingBuffer::new(temporal_window, output_dim)?;

        Ok(Self {
            layers,
            lif_layers,
            temporal_buffer,
            current_buf: vec![0.0; max_width],
            spikes_a: Vec::with_capacity(max_width),
            spikes_b: Vec::with_capacity(max_width),
            step_counter: 0,
        })
    }

    /// Convenience constructor building zero-copy [`BitLinearLayer`]s directly from
    /// borrowed [`MappedTensorSlice`] weight tensors.
    pub fn from_slices(
        slices: &[MappedTensorSlice<'a>],
        lif_config: LifConfig,
        temporal_window: usize,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(slices.len());
        for &slice in slices {
            layers.push(BitLinearLayer::new(slice)?);
        }
        Self::new(layers, lif_config, temporal_window)
    }

    /// Number of BitLinear + LIF layers in this runtime.
    #[inline]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Expected input feature width (`layers[0].cols()`).
    #[inline]
    pub fn input_dim(&self) -> usize {
        self.layers[0].cols()
    }

    /// Output layer neuron width (`layers[last].rows()`).
    #[inline]
    pub fn output_dim(&self) -> usize {
        self.layers[self.layers.len() - 1].rows()
    }

    /// Current monotonic timestep counter (number of steps executed since init/reset).
    #[inline]
    pub fn step_count(&self) -> u32 {
        self.step_counter
    }

    /// SIMD backend active on layer 0.
    #[inline]
    pub fn active_backend(&self) -> SimdBackend {
        self.layers[0].backend()
    }

    /// Returns a reference to BitLinear layer `index`.
    #[inline]
    pub fn layer(&self, index: usize) -> Option<&BitLinearLayer<'a>> {
        self.layers.get(index)
    }

    /// Returns a reference to LIF layer `index`.
    #[inline]
    pub fn lif_layer(&self, index: usize) -> Option<&LifLayer> {
        self.lif_layers.get(index)
    }

    /// Returns a reference to the bounded [`TemporalRingBuffer`].
    #[inline]
    pub fn temporal_buffer(&self) -> &TemporalRingBuffer {
        &self.temporal_buffer
    }

    /// Zero-copy slice of the final layer's synaptic currents from the most recent step.
    #[inline]
    pub fn last_output_currents(&self) -> &[f32] {
        &self.current_buf[..self.output_dim()]
    }

    /// Zero-copy slice of the final layer's emitted spikes from the most recent step.
    #[inline]
    pub fn last_emitted_spikes(&self) -> &[SpikeEvent] {
        &self.spikes_a
    }

    /// Encodes a continuous input vector into sparse [`SpikeEvent`]s stamped with the
    /// runtime's current timestep (`self.step_count()`).
    pub fn encode_input_spikes(
        &self,
        input: &[f32],
        threshold: f32,
        spikes_out: &mut Vec<SpikeEvent>,
    ) -> Result<usize> {
        if input.len() != self.input_dim() {
            return Err(InferentError::DimensionMismatch(format!(
                "input length {} does not match runtime input_dim {}",
                input.len(),
                self.input_dim()
            )));
        }
        encode_input_spikes(input, threshold, self.step_counter, spikes_out)
    }

    /// Resets all LIF membrane potentials, dynamic thresholds, temporal ring buffer state,
    /// scratch buffers, and timestep counter without releasing pre-allocated memory.
    pub fn reset_state(&mut self) {
        for lif in &mut self.lif_layers {
            lif.reset();
        }
        self.temporal_buffer.reset();
        self.current_buf.fill(0.0);
        self.spikes_a.clear();
        self.spikes_b.clear();
        self.step_counter = 0;
    }

    /// Executes a complete multi-layer event-driven forward pass using ONLY pre-allocated
    /// internal scratch buffers (zero heap allocations per step):
    ///
    /// 1. Layer 0: Dense multiplication-free BitLinear projection -> LIF 0 spikes.
    /// 2. Layers `1..L`: Sparse event-driven BitLinear spike accumulation -> LIF spikes.
    /// 3. Final emitted spikes pushed into [`TemporalRingBuffer`].
    ///
    /// Inspect results without allocation via [`Self::last_output_currents`],
    /// [`Self::last_emitted_spikes`], [`Self::lif_layer`], and [`Self::temporal_buffer`].
    pub fn step_in_place(&mut self, input: &[f32]) -> Result<ExecutionMetrics> {
        if input.len() != self.input_dim() {
            return Err(InferentError::DimensionMismatch(format!(
                "input length {} does not match runtime input_dim {}",
                input.len(),
                self.input_dim()
            )));
        }

        let timestamp = self.step_counter;
        let mut metrics = ExecutionMetrics {
            backend_id: self.layers[0].backend() as u32,
            ..ExecutionMetrics::default()
        };

        // Layer 0: Dense BitLinear input projection -> LIF spikes into `spikes_a`.
        let out0 = self.layers[0].rows();
        let m0 = self.layers[0].forward_dense(input, &mut self.current_buf[..out0])?;
        metrics.total_synapses = metrics.total_synapses.saturating_add(m0.total_synapses);
        metrics.skipped_zero_ops = metrics.skipped_zero_ops.saturating_add(m0.skipped_zero_ops);
        metrics.ternary_add_subs = metrics.ternary_add_subs.saturating_add(m0.ternary_add_subs);

        let fired0 =
            self.lif_layers[0].step(&self.current_buf[..out0], timestamp, &mut self.spikes_a)?;
        metrics.active_spikes = metrics.active_spikes.saturating_add(fired0 as u64);

        // Hidden / Output Layers 1..L: Pure event-driven sparse spike propagation.
        for idx in 1..self.layers.len() {
            let out_dim = self.layers[idx].rows();
            let mi = self.layers[idx]
                .forward_spikes(&self.spikes_a, &mut self.current_buf[..out_dim])?;
            metrics.total_synapses = metrics.total_synapses.saturating_add(mi.total_synapses);
            metrics.skipped_zero_ops = metrics.skipped_zero_ops.saturating_add(mi.skipped_zero_ops);
            metrics.ternary_add_subs = metrics.ternary_add_subs.saturating_add(mi.ternary_add_subs);

            let fired = self.lif_layers[idx].step(
                &self.current_buf[..out_dim],
                timestamp,
                &mut self.spikes_b,
            )?;
            metrics.active_spikes = metrics.active_spikes.saturating_add(fired as u64);

            core::mem::swap(&mut self.spikes_a, &mut self.spikes_b);
        }

        self.temporal_buffer.push_frame(timestamp, &self.spikes_a)?;
        self.step_counter = self.step_counter.wrapping_add(1);

        Ok(metrics)
    }

    /// Executes one event-driven forward pass from continuous input `input` and returns
    /// an owned [`StepOutput`] snapshot.
    pub fn step(&mut self, input: &[f32]) -> Result<StepOutput> {
        let timestamp = self.step_counter;
        let metrics = self.step_in_place(input)?;
        self.snapshot_output(timestamp, metrics)
    }

    /// Executes a purely event-driven multi-layer forward pass where even Layer 0 runs
    /// in sparse spike-driven mode over `input_spikes` (zero heap allocations per step).
    pub fn step_spikes_in_place(&mut self, input_spikes: &[SpikeEvent]) -> Result<ExecutionMetrics> {
        let timestamp = self.step_counter;
        let mut metrics = ExecutionMetrics {
            backend_id: self.layers[0].backend() as u32,
            ..ExecutionMetrics::default()
        };

        // Layer 0: Event-driven sparse spike projection -> LIF 0 spikes into `spikes_a`.
        let out0 = self.layers[0].rows();
        let m0 = self.layers[0].forward_spikes(input_spikes, &mut self.current_buf[..out0])?;
        metrics.total_synapses = metrics.total_synapses.saturating_add(m0.total_synapses);
        metrics.skipped_zero_ops = metrics.skipped_zero_ops.saturating_add(m0.skipped_zero_ops);
        metrics.ternary_add_subs = metrics.ternary_add_subs.saturating_add(m0.ternary_add_subs);

        let fired0 =
            self.lif_layers[0].step(&self.current_buf[..out0], timestamp, &mut self.spikes_a)?;
        metrics.active_spikes = metrics.active_spikes.saturating_add(fired0 as u64);

        // Layers 1..L: Event-driven sparse spike propagation.
        for idx in 1..self.layers.len() {
            let out_dim = self.layers[idx].rows();
            let mi = self.layers[idx]
                .forward_spikes(&self.spikes_a, &mut self.current_buf[..out_dim])?;
            metrics.total_synapses = metrics.total_synapses.saturating_add(mi.total_synapses);
            metrics.skipped_zero_ops = metrics.skipped_zero_ops.saturating_add(mi.skipped_zero_ops);
            metrics.ternary_add_subs = metrics.ternary_add_subs.saturating_add(mi.ternary_add_subs);

            let fired = self.lif_layers[idx].step(
                &self.current_buf[..out_dim],
                timestamp,
                &mut self.spikes_b,
            )?;
            metrics.active_spikes = metrics.active_spikes.saturating_add(fired as u64);

            core::mem::swap(&mut self.spikes_a, &mut self.spikes_b);
        }

        self.temporal_buffer.push_frame(timestamp, &self.spikes_a)?;
        self.step_counter = self.step_counter.wrapping_add(1);

        Ok(metrics)
    }

    /// Executes a purely event-driven forward pass over `input_spikes` and returns an
    /// owned [`StepOutput`] snapshot.
    pub fn step_spikes(&mut self, input_spikes: &[SpikeEvent]) -> Result<StepOutput> {
        let timestamp = self.step_counter;
        let metrics = self.step_spikes_in_place(input_spikes)?;
        self.snapshot_output(timestamp, metrics)
    }

    fn snapshot_output(&self, timestamp: u32, metrics: ExecutionMetrics) -> Result<StepOutput> {
        let out_dim = self.output_dim();
        let mut membrane_potentials = vec![0.0f32; out_dim];
        self.lif_layers[self.lif_layers.len() - 1]
            .copy_membrane_potentials(&mut membrane_potentials)?;

        let mut temporal_context = vec![0.0f32; out_dim];
        self.temporal_buffer
            .write_temporal_context(&mut temporal_context)?;

        Ok(StepOutput {
            timestamp,
            output_currents: self.current_buf[..out_dim].to_vec(),
            membrane_potentials,
            emitted_spikes: self.spikes_a.clone(),
            temporal_context,
            metrics,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitlinear::pack_ternary_matrix_aligned;
    use inferent_core::{DType, TensorShape, TernaryWeight};

    fn build_packed_weights(rows: usize, cols: usize, seed: usize) -> (Vec<u8>, usize) {
        let mut weights = Vec::with_capacity(rows * cols);
        let mut s = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xCAFE_BABE;
        for _ in 0..(rows * cols) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            weights.push(match s % 3 {
                0 => TernaryWeight::Zero,
                1 => TernaryWeight::PosOne,
                _ => TernaryWeight::NegOne,
            });
        }
        pack_ternary_matrix_aligned(&weights, rows, cols).unwrap()
    }

    #[test]
    fn encode_input_spikes_symmetric_thresholding() {
        let input = [0.8f32, 0.2, -0.2, -0.5, 0.5, 0.0];
        let mut spikes = Vec::with_capacity(input.len());
        let count = encode_input_spikes(&input, 0.5, 42, &mut spikes).unwrap();
        assert_eq!(count, 3);
        assert_eq!(
            spikes,
            vec![
                SpikeEvent {
                    index: 0,
                    polarity: 1,
                    timestamp: 42
                },
                SpikeEvent {
                    index: 3,
                    polarity: -1,
                    timestamp: 42
                },
                SpikeEvent {
                    index: 4,
                    polarity: 1,
                    timestamp: 42
                },
            ]
        );
        assert!(encode_input_spikes(&input, 0.0, 0, &mut spikes).is_err());
    }

    #[test]
    fn multi_layer_runtime_end_to_end_and_deterministic_reset() {
        // 3-layer SNN: 64 -> 32 -> 17 -> 8
        let (w0, s0) = build_packed_weights(32, 64, 1);
        let (w1, s1) = build_packed_weights(17, 32, 2);
        let (w2, s2) = build_packed_weights(8, 17, 3);

        let m0 = MappedTensorSlice::from_borrowed(
            "l0",
            DType::Bit1_58,
            TensorShape::matrix(32, 64).unwrap(),
            &w0,
            s0,
            0.25,
        )
        .unwrap();
        let m1 = MappedTensorSlice::from_borrowed(
            "l1",
            DType::Bit1_58,
            TensorShape::matrix(17, 32).unwrap(),
            &w1,
            s1,
            0.5,
        )
        .unwrap();
        let m2 = MappedTensorSlice::from_borrowed(
            "l2",
            DType::Bit1_58,
            TensorShape::matrix(8, 17).unwrap(),
            &w2,
            s2,
            0.5,
        )
        .unwrap();

        let cfg = LifConfig {
            beta: 0.85,
            base_threshold: 0.5,
            adaptive_threshold_boost: 0.2,
            threshold_decay: 0.9,
            soft_reset: true,
        };
        let mut runtime = SnnRuntime::from_slices(&[m0, m1, m2], cfg, 4).unwrap();
        assert_eq!(runtime.num_layers(), 3);
        assert_eq!(runtime.input_dim(), 64);
        assert_eq!(runtime.output_dim(), 8);
        assert_eq!(runtime.layer(0).unwrap().weights().as_ptr_addr(), w0.as_ptr() as usize);

        let total_synapses = (32 * 64 + 17 * 32 + 8 * 17) as u64;
        let input: Vec<f32> = (0..64)
            .map(|i| if i % 3 == 0 { 1.2 } else if i % 3 == 1 { -0.9 } else { 0.1 })
            .collect();

        // Execute 6 timesteps and record trajectory.
        let mut first_run = Vec::new();
        for t in 0..6u32 {
            let out = runtime.step(&input).unwrap();
            assert_eq!(out.timestamp, t);
            assert_eq!(out.output_currents.len(), 8);
            assert_eq!(out.membrane_potentials.len(), 8);
            assert_eq!(out.temporal_context.len(), 8);
            assert_eq!(out.metrics.total_synapses, total_synapses);
            assert_eq!(
                out.metrics.backend_id,
                crate::active_simd_backend() as u32
            );
            assert_eq!(
                out.metrics.skipped_zero_ops + out.metrics.ternary_add_subs,
                total_synapses
            );
            first_run.push(out);
        }
        assert_eq!(runtime.step_count(), 6);
        assert_eq!(runtime.temporal_buffer().len(), 4);

        // Reset state and verify 100% deterministic replay.
        runtime.reset_state();
        assert_eq!(runtime.step_count(), 0);
        assert!(runtime.temporal_buffer().is_empty());

        for expected in &first_run {
            let replayed = runtime.step(&input).unwrap();
            assert_eq!(&replayed, expected);
        }
    }

    #[test]
    fn runtime_zero_spikes_skip_100_percent_across_all_layers() {
        let (w0, s0) = build_packed_weights(16, 32, 11);
        let (w1, s1) = build_packed_weights(8, 16, 12);

        let m0 = MappedTensorSlice::from_borrowed(
            "l0",
            DType::Bit1_58,
            TensorShape::matrix(16, 32).unwrap(),
            &w0,
            s0,
            0.5,
        )
        .unwrap();
        let m1 = MappedTensorSlice::from_borrowed(
            "l1",
            DType::Bit1_58,
            TensorShape::matrix(8, 16).unwrap(),
            &w1,
            s1,
            0.5,
        )
        .unwrap();

        let mut runtime = SnnRuntime::from_slices(&[m0, m1], LifConfig::default(), 4).unwrap();
        let out = runtime.step_spikes(&[]).unwrap();

        let expected_synapses = (16 * 32 + 8 * 16) as u64;
        assert_eq!(out.metrics.total_synapses, expected_synapses);
        assert_eq!(out.metrics.skipped_zero_ops, expected_synapses);
        assert_eq!(out.metrics.ternary_add_subs, 0);
        assert_eq!(out.metrics.active_spikes, 0);
        assert_eq!(out.metrics.sparsity_ratio(), 1.0);
        assert!(out.emitted_spikes.is_empty());
        assert!(out.output_currents.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn runtime_zero_input_skips_all_hidden_layer_synapses() {
        let (w0, s0) = build_packed_weights(16, 32, 21);
        let (w1, s1) = build_packed_weights(8, 16, 22);
        let m0 = MappedTensorSlice::from_borrowed(
            "l0",
            DType::Bit1_58,
            TensorShape::matrix(16, 32).unwrap(),
            &w0,
            s0,
            1.0,
        )
        .unwrap();
        let m1 = MappedTensorSlice::from_borrowed(
            "l1",
            DType::Bit1_58,
            TensorShape::matrix(8, 16).unwrap(),
            &w1,
            s1,
            1.0,
        )
        .unwrap();

        let mut runtime = SnnRuntime::from_slices(&[m0, m1], LifConfig::default(), 4).unwrap();
        let zeros = [0.0f32; 32];
        let out = runtime.step(&zeros).unwrap();
        // Layer 0 runs dense (512 ops), emits 0 LIF spikes -> Layer 1 skips all 128 ops.
        assert_eq!(out.metrics.total_synapses, 512 + 128);
        assert_eq!(out.metrics.ternary_add_subs, 512);
        assert_eq!(out.metrics.skipped_zero_ops, 128);
        assert_eq!(out.metrics.active_spikes, 0);
    }

    #[test]
    fn runtime_validates_layer_chaining() {
        let (w0, s0) = build_packed_weights(16, 32, 31);
        let (w1, s1) = build_packed_weights(8, 15, 32); // mismatch: expects 16 cols
        let m0 = MappedTensorSlice::from_borrowed(
            "l0",
            DType::Bit1_58,
            TensorShape::matrix(16, 32).unwrap(),
            &w0,
            s0,
            1.0,
        )
        .unwrap();
        let m1 = MappedTensorSlice::from_borrowed(
            "l1",
            DType::Bit1_58,
            TensorShape::matrix(8, 15).unwrap(),
            &w1,
            s1,
            1.0,
        )
        .unwrap();

        assert!(matches!(
            SnnRuntime::from_slices(&[m0, m1], LifConfig::default(), 4),
            Err(InferentError::DimensionMismatch(_))
        ));
        assert!(matches!(
            SnnRuntime::from_slices(&[], LifConfig::default(), 4),
            Err(InferentError::InvalidConfig(_))
        ));
    }

    #[test]
    fn runtime_step_in_place_reuses_scratch_and_matches_step() {
        let (w0, s0) = build_packed_weights(24, 32, 41);
        let (w1, s1) = build_packed_weights(12, 24, 42);
        let m0 = MappedTensorSlice::from_borrowed(
            "l0",
            DType::Bit1_58,
            TensorShape::matrix(24, 32).unwrap(),
            &w0,
            s0,
            0.375,
        )
        .unwrap();
        let m1 = MappedTensorSlice::from_borrowed(
            "l1",
            DType::Bit1_58,
            TensorShape::matrix(12, 24).unwrap(),
            &w1,
            s1,
            0.5,
        )
        .unwrap();

        let mut rt_inplace = SnnRuntime::from_slices(&[m0, m1], LifConfig::default(), 6).unwrap();
        let mut rt_snapshot = SnnRuntime::from_slices(&[m0, m1], LifConfig::default(), 6).unwrap();

        let curr_ptr = rt_inplace.current_buf.as_ptr();
        let curr_cap = rt_inplace.current_buf.capacity();
        let input: Vec<f32> = (0..32).map(|i| ((i % 5) as f32 - 2.0) * 0.6).collect();
        let mut encoded = Vec::with_capacity(32);

        for _ in 0..20 {
            let m_in = rt_inplace.step_in_place(&input).unwrap();
            let snap = rt_snapshot.step(&input).unwrap();

            assert_eq!(rt_inplace.current_buf.as_ptr(), curr_ptr);
            assert_eq!(rt_inplace.current_buf.capacity(), curr_cap);
            assert_eq!(m_in, snap.metrics);
            assert_eq!(rt_inplace.last_output_currents(), snap.output_currents.as_slice());
            assert_eq!(rt_inplace.last_emitted_spikes(), snap.emitted_spikes.as_slice());
        }

        // Verify runtime's encode_input_spikes convenience method stamps current step_count.
        let count = rt_inplace
            .encode_input_spikes(&input, 0.5, &mut encoded)
            .unwrap();
        assert!(count > 0);
        assert!(encoded.iter().all(|s| s.timestamp == rt_inplace.step_count()));
    }
}

