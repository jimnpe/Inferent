//! Cache-line-aligned Leaky Integrate-and-Fire (LIF) spiking neuron layer with
//! dynamic adaptive firing thresholds and ternary spike emission (`-1` / `+1`).

#![forbid(unsafe_code)]

use inferent_core::{
    is_aligned, CacheAligned, InferentError, LifConfig, Result, SpikeEvent, CACHE_LINE_SIZE,
};

/// Number of `f32` neuron states stored per 64-byte CPU cache line.
const F32_PER_CACHE_LINE: usize = CACHE_LINE_SIZE / core::mem::size_of::<f32>();

/// Safe, 64-byte cache-line-aligned contiguous buffer of `f32` neuron state values.
///
/// Backed by `Vec<CacheAligned<[f32; 16]>>`, guaranteeing 64-byte allocation alignment
/// from Rust's global allocator with zero `unsafe` code.
#[derive(Debug, Clone, PartialEq)]
pub struct AlignedStateBuffer {
    blocks: Vec<CacheAligned<[f32; F32_PER_CACHE_LINE]>>,
    len: usize,
}

impl AlignedStateBuffer {
    /// Allocates a cache-line-aligned buffer of `len` elements initialized to `initial`.
    pub fn new(len: usize, initial: f32) -> Self {
        let num_blocks = len.div_ceil(F32_PER_CACHE_LINE);
        let blocks = vec![CacheAligned::new([initial; F32_PER_CACHE_LINE]); num_blocks];
        Self { blocks, len }
    }

    /// Number of active elements stored in the buffer.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when the buffer holds zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Fills all active and padding elements with `value`.
    #[inline]
    pub fn fill(&mut self, value: f32) {
        for block in &mut self.blocks {
            block.0.fill(value);
        }
    }

    /// Reads element at `index`, returning `None` if out of bounds.
    #[inline]
    pub fn get(&self, index: usize) -> Option<f32> {
        if index >= self.len {
            return None;
        }
        Some(self.blocks[index / F32_PER_CACHE_LINE].0[index % F32_PER_CACHE_LINE])
    }

    /// Writes `value` at `index` if in bounds.
    #[inline]
    pub fn set(&mut self, index: usize, value: f32) -> bool {
        if index >= self.len {
            return false;
        }
        self.blocks[index / F32_PER_CACHE_LINE].0[index % F32_PER_CACHE_LINE] = value;
        true
    }

    /// Copies all active `len` elements into `dst`.
    pub fn copy_to_slice(&self, dst: &mut [f32]) -> Result<()> {
        if dst.len() != self.len {
            return Err(InferentError::DimensionMismatch(format!(
                "destination slice length {} does not match state length {}",
                dst.len(),
                self.len
            )));
        }
        let mut offset = 0usize;
        for block in &self.blocks {
            let take = (self.len - offset).min(F32_PER_CACHE_LINE);
            dst[offset..offset + take].copy_from_slice(&block.0[..take]);
            offset += take;
            if offset >= self.len {
                break;
            }
        }
        Ok(())
    }

    /// Returns the base memory address of the backing cache-line-aligned allocation.
    #[inline]
    pub fn as_ptr_addr(&self) -> usize {
        self.blocks.as_ptr() as usize
    }

    /// Returns `true` if the backing allocation is 64-byte cache-line aligned.
    #[inline]
    pub fn is_cache_aligned(&self) -> bool {
        is_aligned(self.as_ptr_addr(), CACHE_LINE_SIZE)
    }
}

/// Validates [`LifConfig`] parameters against physical/numerical invariants.
pub fn validate_lif_config(config: LifConfig) -> Result<()> {
    if !config.beta.is_finite() || config.beta <= 0.0 || config.beta > 1.0 {
        return Err(InferentError::InvalidConfig(format!(
            "LIF beta must be finite and in (0.0, 1.0], found {}",
            config.beta
        )));
    }
    if !config.base_threshold.is_finite() || config.base_threshold <= 0.0 {
        return Err(InferentError::InvalidConfig(format!(
            "LIF base_threshold must be finite and > 0.0, found {}",
            config.base_threshold
        )));
    }
    if !config.adaptive_threshold_boost.is_finite() || config.adaptive_threshold_boost < 0.0 {
        return Err(InferentError::InvalidConfig(format!(
            "LIF adaptive_threshold_boost must be finite and >= 0.0, found {}",
            config.adaptive_threshold_boost
        )));
    }
    if !config.threshold_decay.is_finite()
        || config.threshold_decay < 0.0
        || config.threshold_decay > 1.0
    {
        return Err(InferentError::InvalidConfig(format!(
            "LIF threshold_decay must be finite and in [0.0, 1.0], found {}",
            config.threshold_decay
        )));
    }
    Ok(())
}

/// Event-driven Leaky Integrate-and-Fire (LIF) neuron layer with cache-line-aligned
/// membrane potentials and dynamic adaptive thresholds.
///
/// Per-step dynamics for each neuron `i`:
/// 1. Adaptive threshold decay toward baseline:
///    `V_th[i] = base_threshold + threshold_decay * max(V_th[i] - base_threshold, 0)`
/// 2. Leaky membrane integration:
///    `V[i] = beta * V[i] + I[i]`
/// 3. Ternary spike emission & reset:
///    - If `V[i] >= V_th[i]`: emit `+1` spike, reset (`V[i] -= V_th[i]` if soft reset,
///      else `V[i] = 0.0`), and boost `V_th[i] += adaptive_threshold_boost`.
///    - Else if `V[i] <= -V_th[i]`: emit `-1` spike, reset (`V[i] += V_th[i]` if soft reset,
///      else `V[i] = 0.0`), and boost `V_th[i] += adaptive_threshold_boost`.
#[derive(Debug, Clone)]
pub struct LifLayer {
    config: LifConfig,
    membrane: AlignedStateBuffer,
    thresholds: AlignedStateBuffer,
}

impl LifLayer {
    /// Creates a new cache-line-aligned `LifLayer` with `num_neurons` neurons.
    pub fn new(num_neurons: usize, config: LifConfig) -> Result<Self> {
        if num_neurons == 0 {
            return Err(InferentError::DimensionMismatch(
                "LIF layer must contain at least one neuron".into(),
            ));
        }
        if num_neurons > (u32::MAX as usize) {
            return Err(InferentError::DimensionMismatch(format!(
                "LIF neuron count {} exceeds u32 index limit",
                num_neurons
            )));
        }
        validate_lif_config(config)?;

        Ok(Self {
            config,
            membrane: AlignedStateBuffer::new(num_neurons, 0.0),
            thresholds: AlignedStateBuffer::new(num_neurons, config.base_threshold),
        })
    }

    /// Number of LIF neurons in this layer.
    #[inline]
    pub fn len(&self) -> usize {
        self.membrane.len()
    }

    /// Returns `true` if this layer has zero neurons (never true for valid layers).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.membrane.is_empty()
    }

    /// Active [`LifConfig`] parameters.
    #[inline]
    pub fn config(&self) -> LifConfig {
        self.config
    }

    /// Returns `true` if both membrane and threshold buffers are 64-byte cache-line aligned.
    #[inline]
    pub fn is_cache_aligned(&self) -> bool {
        self.membrane.is_cache_aligned() && self.thresholds.is_cache_aligned()
    }

    /// Resets all membrane potentials to `0.0` and all dynamic thresholds to `base_threshold`.
    pub fn reset(&mut self) {
        self.membrane.fill(0.0);
        self.thresholds.fill(self.config.base_threshold);
    }

    /// Updates the active [`LifConfig`] in place without heap reallocation and resets
    /// all membrane potentials to `0.0` and thresholds to `config.base_threshold`.
    pub fn reset_with_config(&mut self, config: LifConfig) -> Result<()> {
        validate_lif_config(config)?;
        self.config = config;
        self.membrane.fill(0.0);
        self.thresholds.fill(config.base_threshold);
        Ok(())
    }

    /// Reads the current membrane potential `V[index]`.
    #[inline]
    pub fn membrane_potential(&self, index: usize) -> Option<f32> {
        self.membrane.get(index)
    }

    /// Reads the current dynamic threshold `V_th[index]`.
    #[inline]
    pub fn threshold(&self, index: usize) -> Option<f32> {
        self.thresholds.get(index)
    }

    /// Copies all current membrane potentials into `dst` without heap allocation.
    pub fn copy_membrane_potentials(&self, dst: &mut [f32]) -> Result<()> {
        self.membrane.copy_to_slice(dst)
    }

    /// Copies all current dynamic thresholds into `dst` without heap allocation.
    pub fn copy_thresholds(&self, dst: &mut [f32]) -> Result<()> {
        self.thresholds.copy_to_slice(dst)
    }

    /// Advances all neurons by one discrete timestep `timestamp` given input currents `I_t`.
    ///
    /// Clears `spikes_out` and appends emitted [`SpikeEvent`]s, reusing caller buffer
    /// capacity for zero per-step heap allocation when pre-reserved. Returns the count
    /// of emitted spikes.
    pub fn step(
        &mut self,
        input_current: &[f32],
        timestamp: u32,
        spikes_out: &mut Vec<SpikeEvent>,
    ) -> Result<usize> {
        let num_neurons = self.len();
        if input_current.len() != num_neurons {
            return Err(InferentError::DimensionMismatch(format!(
                "LIF input current length {} does not match neuron count {}",
                input_current.len(),
                num_neurons
            )));
        }

        spikes_out.clear();

        let beta = self.config.beta;
        let base_th = self.config.base_threshold;
        let boost = self.config.adaptive_threshold_boost;
        let th_decay = self.config.threshold_decay;
        let soft_reset = self.config.soft_reset;

        let mut base_idx = 0usize;
        for (mem_block, th_block) in self
            .membrane
            .blocks
            .iter_mut()
            .zip(self.thresholds.blocks.iter_mut())
        {
            let active = (num_neurons - base_idx).min(F32_PER_CACHE_LINE);
            let inputs = &input_current[base_idx..base_idx + active];

            for lane in 0..active {
                let excess = (th_block.0[lane] - base_th).max(0.0);
                let mut v_th = base_th + th_decay * excess;
                let mut v = beta * mem_block.0[lane] + inputs[lane];

                if v >= v_th {
                    spikes_out.push(SpikeEvent {
                        index: (base_idx + lane) as u32,
                        polarity: 1,
                        timestamp,
                    });
                    v = if soft_reset { v - v_th } else { 0.0 };
                    v_th += boost;
                } else if v <= -v_th {
                    spikes_out.push(SpikeEvent {
                        index: (base_idx + lane) as u32,
                        polarity: -1,
                        timestamp,
                    });
                    v = if soft_reset { v + v_th } else { 0.0 };
                    v_th += boost;
                }

                mem_block.0[lane] = v;
                th_block.0[lane] = v_th;
            }

            base_idx += active;
            if base_idx >= num_neurons {
                break;
            }
        }

        Ok(spikes_out.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lif_state_buffers_are_64_byte_cache_aligned() {
        for width in [1usize, 15, 16, 17, 63, 64, 129] {
            let lif = LifLayer::new(width, LifConfig::default()).unwrap();
            assert!(lif.is_cache_aligned(), "LIF state not 64-byte aligned for width={width}");
            assert_eq!(lif.membrane.as_ptr_addr() % CACHE_LINE_SIZE, 0);
            assert_eq!(lif.thresholds.as_ptr_addr() % CACHE_LINE_SIZE, 0);
        }
    }

    #[test]
    fn lif_leaky_integration_and_decay_without_firing() {
        let cfg = LifConfig {
            beta: 0.8,
            base_threshold: 1.0,
            adaptive_threshold_boost: 0.2,
            threshold_decay: 0.5,
            soft_reset: true,
        };
        let mut lif = LifLayer::new(2, cfg).unwrap();
        let mut spikes = Vec::with_capacity(2);

        // Step 0: V = 0.8 * 0 + [0.4, -0.5] = [0.4, -0.5]
        let fired = lif.step(&[0.4, -0.5], 0, &mut spikes).unwrap();
        assert_eq!(fired, 0);
        assert!(spikes.is_empty());
        assert!((lif.membrane_potential(0).unwrap() - 0.4).abs() < 1e-6);
        assert!((lif.membrane_potential(1).unwrap() + 0.5).abs() < 1e-6);

        // Step 1 (zero input): V = 0.8 * [0.4, -0.5] = [0.32, -0.4]
        let fired = lif.step(&[0.0, 0.0], 1, &mut spikes).unwrap();
        assert_eq!(fired, 0);
        assert!((lif.membrane_potential(0).unwrap() - 0.32).abs() < 1e-6);
        assert!((lif.membrane_potential(1).unwrap() + 0.4).abs() < 1e-6);
    }

    #[test]
    fn lif_dynamic_threshold_and_soft_vs_hard_reset() {
        let soft_cfg = LifConfig {
            beta: 0.9,
            base_threshold: 1.0,
            adaptive_threshold_boost: 0.5,
            threshold_decay: 0.5,
            soft_reset: true,
        };
        let mut soft = LifLayer::new(2, soft_cfg).unwrap();
        let mut hard = LifLayer::new(
            2,
            LifConfig {
                soft_reset: false,
                ..soft_cfg
            },
        )
        .unwrap();
        let mut spikes = Vec::with_capacity(2);

        // Input [1.3, -1.4] crosses +1.0 and -1.0 thresholds simultaneously.
        let n_soft = soft.step(&[1.3, -1.4], 7, &mut spikes).unwrap();
        assert_eq!(n_soft, 2);
        assert_eq!(
            spikes,
            vec![
                SpikeEvent {
                    index: 0,
                    polarity: 1,
                    timestamp: 7
                },
                SpikeEvent {
                    index: 1,
                    polarity: -1,
                    timestamp: 7
                },
            ]
        );
        // Soft reset subtracts threshold: 1.3 - 1.0 = 0.3, -1.4 + 1.0 = -0.4.
        assert!((soft.membrane_potential(0).unwrap() - 0.3).abs() < 1e-6);
        assert!((soft.membrane_potential(1).unwrap() + 0.4).abs() < 1e-6);
        // Threshold boosted to 1.0 + 0.5 = 1.5.
        assert!((soft.threshold(0).unwrap() - 1.5).abs() < 1e-6);
        assert!((soft.threshold(1).unwrap() - 1.5).abs() < 1e-6);

        // Hard reset zeroes membrane potentials while applying identical adaptive boost.
        let n_hard = hard.step(&[1.3, -1.4], 7, &mut spikes).unwrap();
        assert_eq!(n_hard, 2);
        assert_eq!(hard.membrane_potential(0).unwrap(), 0.0);
        assert_eq!(hard.membrane_potential(1).unwrap(), 0.0);
        assert!((hard.threshold(0).unwrap() - 1.5).abs() < 1e-6);

        // Next step with zero input: excess (0.5) decays by 0.5 -> threshold becomes 1.25.
        soft.step(&[0.0, 0.0], 8, &mut spikes).unwrap();
        assert!(spikes.is_empty());
        assert!((soft.threshold(0).unwrap() - 1.25).abs() < 1e-6);

        // Next step: excess (0.25) decays by 0.5 -> threshold becomes 1.125.
        soft.step(&[0.0, 0.0], 9, &mut spikes).unwrap();
        assert!((soft.threshold(0).unwrap() - 1.125).abs() < 1e-6);
    }

    #[test]
    fn lif_reuses_caller_spike_buffer_without_reallocation() {
        let mut lif = LifLayer::new(32, LifConfig::default()).unwrap();
        let mut spikes = Vec::with_capacity(32);
        let initial_ptr = spikes.as_ptr();
        let initial_cap = spikes.capacity();
        let input = [1.0f32; 32];

        for t in 0..50u32 {
            lif.step(&input, t, &mut spikes).unwrap();
            assert_eq!(spikes.as_ptr(), initial_ptr);
            assert_eq!(spikes.capacity(), initial_cap);
        }
    }

    #[test]
    fn lif_validates_config_and_dimensions() {
        assert!(LifLayer::new(0, LifConfig::default()).is_err());
        assert!(LifLayer::new(
            4,
            LifConfig {
                beta: 0.0,
                ..LifConfig::default()
            }
        )
        .is_err());
        assert!(LifLayer::new(
            4,
            LifConfig {
                beta: 1.5,
                ..LifConfig::default()
            }
        )
        .is_err());
        assert!(LifLayer::new(
            4,
            LifConfig {
                base_threshold: 0.0,
                ..LifConfig::default()
            }
        )
        .is_err());
        assert!(LifLayer::new(
            4,
            LifConfig {
                adaptive_threshold_boost: -0.1,
                ..LifConfig::default()
            }
        )
        .is_err());
        assert!(LifLayer::new(
            4,
            LifConfig {
                threshold_decay: 1.1,
                ..LifConfig::default()
            }
        )
        .is_err());
    }
}

