//! Fixed-capacity, zero-allocation-per-step [`TemporalRingBuffer`] maintaining
//! recent sparse spike frames and O(1) incremental rolling temporal context
//! with minimal KV-cache memory footprint.

#![forbid(unsafe_code)]

use inferent_core::{InferentError, Result, SpikeEvent};

/// Default inert placeholder stored in unused ring-buffer slab slots.
const EMPTY_SPIKE: SpikeEvent = SpikeEvent {
    index: 0,
    polarity: 0,
    timestamp: 0,
};

/// Fixed-window ring buffer storing sparse spike activity and compact rolling
/// firing-rate / signed temporal context.
///
/// After initialization via [`TemporalRingBuffer::new`] or
/// [`TemporalRingBuffer::with_max_spikes_per_frame`], [`TemporalRingBuffer::push_frame`]
/// performs **zero heap allocations** and updates rolling temporal statistics in
/// `O(active_spikes)` time by incrementally subtracting evicted frames and adding
/// incoming frames.
#[derive(Debug, Clone)]
pub struct TemporalRingBuffer {
    window_size: usize,
    num_neurons: usize,
    max_spikes_per_frame: usize,
    /// Flat pre-allocated slab of size `window_size * max_spikes_per_frame`.
    spike_slab: Vec<SpikeEvent>,
    /// Active spike count stored in each ring slot (`0..=max_spikes_per_frame`).
    frame_lens: Vec<usize>,
    /// Timestamps stored in each ring slot.
    frame_timestamps: Vec<u32>,
    /// Rolling sum of spike polarities (`+1`/`-1`) per neuron across the active window.
    signed_counts: Vec<i32>,
    /// Rolling count of spikes (`|polarity| == 1`) per neuron across the active window.
    firing_counts: Vec<u32>,
    /// Next slot index to write (`0..window_size`).
    write_cursor: usize,
    /// Number of valid frames currently stored (`0..=window_size`).
    len: usize,
    /// Total number of frames pushed since creation or last reset.
    total_frames_pushed: u64,
    /// Total active spikes currently residing within the ring window.
    window_spike_count: usize,
}

impl TemporalRingBuffer {
    /// Creates a new `TemporalRingBuffer` with capacity for up to `num_neurons`
    /// active spikes per frame across `window_size` timesteps.
    pub fn new(window_size: usize, num_neurons: usize) -> Result<Self> {
        Self::with_max_spikes_per_frame(window_size, num_neurons, num_neurons)
    }

    /// Creates a `TemporalRingBuffer` with an explicit upper bound `max_spikes_per_frame`
    /// on sparse spikes stored per frame (strictly bounding KV/temporal cache memory).
    pub fn with_max_spikes_per_frame(
        window_size: usize,
        num_neurons: usize,
        max_spikes_per_frame: usize,
    ) -> Result<Self> {
        if window_size == 0 {
            return Err(InferentError::InvalidConfig(
                "temporal ring buffer window_size must be > 0".into(),
            ));
        }
        if num_neurons == 0 {
            return Err(InferentError::InvalidConfig(
                "temporal ring buffer num_neurons must be > 0".into(),
            ));
        }
        if max_spikes_per_frame == 0 {
            return Err(InferentError::InvalidConfig(
                "temporal ring buffer max_spikes_per_frame must be > 0".into(),
            ));
        }
        let slab_len = window_size.checked_mul(max_spikes_per_frame).ok_or_else(|| {
            InferentError::InvalidConfig("temporal ring buffer slab capacity overflow".into())
        })?;

        Ok(Self {
            window_size,
            num_neurons,
            max_spikes_per_frame,
            spike_slab: vec![EMPTY_SPIKE; slab_len],
            frame_lens: vec![0; window_size],
            frame_timestamps: vec![0; window_size],
            signed_counts: vec![0; num_neurons],
            firing_counts: vec![0; num_neurons],
            write_cursor: 0,
            len: 0,
            total_frames_pushed: 0,
            window_spike_count: 0,
        })
    }

    /// Configured fixed window capacity (maximum retained frames).
    #[inline]
    pub fn window_size(&self) -> usize {
        self.window_size
    }

    /// Number of neurons tracked by this buffer.
    #[inline]
    pub fn num_neurons(&self) -> usize {
        self.num_neurons
    }

    /// Maximum number of active spikes retained per frame slot.
    #[inline]
    pub fn max_spikes_per_frame(&self) -> usize {
        self.max_spikes_per_frame
    }

    /// Number of valid frames currently held in the ring (`0..=window_size`).
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no frames have been pushed yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns `true` if the ring has reached capacity and subsequent pushes evict oldest frames.
    #[inline]
    pub fn is_full(&self) -> bool {
        self.len == self.window_size
    }

    /// Total number of frames pushed since creation or last [`TemporalRingBuffer::reset`].
    #[inline]
    pub fn total_frames_pushed(&self) -> u64 {
        self.total_frames_pushed
    }

    /// Total number of active spikes currently stored across all frames in the active window.
    #[inline]
    pub fn window_spike_count(&self) -> usize {
        self.window_spike_count
    }

    /// Exact bounded heap footprint of the ring buffer backing allocations in bytes.
    pub fn memory_footprint_bytes(&self) -> usize {
        self.spike_slab.capacity() * core::mem::size_of::<SpikeEvent>()
            + self.frame_lens.capacity() * core::mem::size_of::<usize>()
            + self.frame_timestamps.capacity() * core::mem::size_of::<u32>()
            + self.signed_counts.capacity() * core::mem::size_of::<i32>()
            + self.firing_counts.capacity() * core::mem::size_of::<u32>()
    }

    /// Clears all frames and rolling counters without deallocating or reallocating memory.
    pub fn reset(&mut self) {
        self.frame_lens.fill(0);
        self.frame_timestamps.fill(0);
        self.signed_counts.fill(0);
        self.firing_counts.fill(0);
        self.write_cursor = 0;
        self.len = 0;
        self.total_frames_pushed = 0;
        self.window_spike_count = 0;
    }

    /// Appends a sparse spike frame for `timestamp` into the ring buffer with zero heap
    /// allocations, evicting the oldest frame when full.
    ///
    /// Inactive spikes (`polarity == 0`) are ignored. Fails atomically (without mutating
    /// ring state) if any active spike has an out-of-range neuron index, invalid polarity,
    /// or if the active spike count exceeds `max_spikes_per_frame`.
    pub fn push_frame(&mut self, timestamp: u32, spikes: &[SpikeEvent]) -> Result<()> {
        // Validate incoming spikes before mutating ring state.
        let mut active_count = 0usize;
        for spike in spikes {
            match spike.polarity {
                0 => continue,
                1 | -1 => {
                    let idx = spike.index as usize;
                    if idx >= self.num_neurons {
                        return Err(InferentError::OutOfBounds {
                            offset: idx,
                            end: idx.saturating_add(1),
                            available: self.num_neurons,
                        });
                    }
                    active_count += 1;
                }
                other => {
                    return Err(InferentError::InvalidConfig(format!(
                        "invalid spike polarity {} at neuron index {}",
                        other, spike.index
                    )));
                }
            }
        }
        if active_count > self.max_spikes_per_frame {
            return Err(InferentError::OutOfBounds {
                offset: 0,
                end: active_count,
                available: self.max_spikes_per_frame,
            });
        }

        let slot = self.write_cursor;
        let slot_base = slot * self.max_spikes_per_frame;

        // Evict oldest frame if overwriting an occupied ring slot.
        if self.len == self.window_size {
            let old_len = self.frame_lens[slot];
            for old_spike in &self.spike_slab[slot_base..slot_base + old_len] {
                let idx = old_spike.index as usize;
                self.signed_counts[idx] -= old_spike.polarity as i32;
                self.firing_counts[idx] -= 1;
            }
            self.window_spike_count -= old_len;
        }

        // Write active incoming spikes into the pre-allocated slab slot.
        let mut written = 0usize;
        for &spike in spikes {
            if spike.polarity == 0 {
                continue;
            }
            let idx = spike.index as usize;
            self.spike_slab[slot_base + written] = spike;
            self.signed_counts[idx] += spike.polarity as i32;
            self.firing_counts[idx] += 1;
            written += 1;
        }

        self.frame_lens[slot] = written;
        self.frame_timestamps[slot] = timestamp;
        self.window_spike_count += written;

        self.write_cursor = (slot + 1) % self.window_size;
        if self.len < self.window_size {
            self.len += 1;
        }
        self.total_frames_pushed = self.total_frames_pushed.saturating_add(1);

        Ok(())
    }

    /// Returns `(timestamp, spikes)` for the frame at `offset` (`0` = oldest retained frame,
    /// `len() - 1` = most recent frame).
    pub fn frame_from_oldest(&self, offset: usize) -> Option<(u32, &[SpikeEvent])> {
        if offset >= self.len {
            return None;
        }
        let oldest_slot = if self.len == self.window_size {
            self.write_cursor
        } else {
            0
        };
        let slot = (oldest_slot + offset) % self.window_size;
        let base = slot * self.max_spikes_per_frame;
        let count = self.frame_lens[slot];
        Some((self.frame_timestamps[slot], &self.spike_slab[base..base + count]))
    }

    /// Returns `(timestamp, spikes)` for the oldest retained frame in the window.
    #[inline]
    pub fn oldest_frame(&self) -> Option<(u32, &[SpikeEvent])> {
        self.frame_from_oldest(0)
    }

    /// Returns `(timestamp, spikes)` for the most recently pushed frame.
    #[inline]
    pub fn latest_frame(&self) -> Option<(u32, &[SpikeEvent])> {
        if self.len == 0 {
            None
        } else {
            self.frame_from_oldest(self.len - 1)
        }
    }

    /// Rolling firing rate (`active_spikes / window_len`, in `[0.0, 1.0]`) for `neuron`.
    #[inline]
    pub fn firing_rate(&self, neuron: usize) -> Option<f32> {
        if neuron >= self.num_neurons {
            return None;
        }
        if self.len == 0 {
            return Some(0.0);
        }
        Some((self.firing_counts[neuron] as f32) / (self.len as f32))
    }

    /// Rolling mean signed spike activity (`signed_sum / window_len`, in `[-1.0, +1.0]`)
    /// for `neuron`.
    #[inline]
    pub fn signed_activity(&self, neuron: usize) -> Option<f32> {
        if neuron >= self.num_neurons {
            return None;
        }
        if self.len == 0 {
            return Some(0.0);
        }
        Some((self.signed_counts[neuron] as f32) / (self.len as f32))
    }

    /// Writes the rolling signed temporal context vector into `dst` without heap allocation.
    pub fn write_temporal_context(&self, dst: &mut [f32]) -> Result<()> {
        if dst.len() != self.num_neurons {
            return Err(InferentError::DimensionMismatch(format!(
                "temporal context buffer length {} does not match num_neurons {}",
                dst.len(),
                self.num_neurons
            )));
        }
        if self.len == 0 {
            dst.fill(0.0);
            return Ok(());
        }
        let inv_len = 1.0f32 / (self.len as f32);
        for (slot, &signed) in dst.iter_mut().zip(self.signed_counts.iter()) {
            *slot = (signed as f32) * inv_len;
        }
        Ok(())
    }

    /// Writes the rolling unsigned firing rate vector into `dst` without heap allocation.
    pub fn write_firing_rates(&self, dst: &mut [f32]) -> Result<()> {
        if dst.len() != self.num_neurons {
            return Err(InferentError::DimensionMismatch(format!(
                "firing rate buffer length {} does not match num_neurons {}",
                dst.len(),
                self.num_neurons
            )));
        }
        if self.len == 0 {
            dst.fill(0.0);
            return Ok(());
        }
        let inv_len = 1.0f32 / (self.len as f32);
        for (slot, &count) in dst.iter_mut().zip(self.firing_counts.iter()) {
            *slot = (count as f32) * inv_len;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_wraparound_and_exact_rolling_statistics() {
        let window = 4usize;
        let neurons = 6usize;
        let mut ring = TemporalRingBuffer::new(window, neurons).unwrap();
        let initial_footprint = ring.memory_footprint_bytes();
        assert!(ring.is_empty());
        assert!(!ring.is_full());
        assert!(ring.latest_frame().is_none());
        assert!(ring.oldest_frame().is_none());

        // Push 10 frames (2.5x wrap-around) with deterministic spike patterns.
        let mut history: Vec<(u32, Vec<SpikeEvent>)> = Vec::new();
        for t in 0..10u32 {
            let mut frame = Vec::new();
            let idx_pos = (t as usize) % neurons;
            let idx_neg = ((t as usize) + 2) % neurons;
            frame.push(SpikeEvent {
                index: idx_pos as u32,
                polarity: 1,
                timestamp: t,
            });
            if idx_neg != idx_pos {
                frame.push(SpikeEvent {
                    index: idx_neg as u32,
                    polarity: -1,
                    timestamp: t,
                });
            }
            ring.push_frame(t, &frame).unwrap();
            history.push((t, frame));
            if history.len() > window {
                history.remove(0);
            }

            // Bounded footprint must never grow after initialization.
            assert_eq!(ring.memory_footprint_bytes(), initial_footprint);
            assert_eq!(ring.len(), history.len());
            assert_eq!(ring.total_frames_pushed(), (t + 1) as u64);

            // Check chronological frame order from oldest to newest.
            for (offset, (exp_t, exp_spikes)) in history.iter().enumerate() {
                let (got_t, got_spikes) = ring.frame_from_oldest(offset).unwrap();
                assert_eq!(got_t, *exp_t);
                assert_eq!(got_spikes, exp_spikes.as_slice());
            }

            // Check rolling firing rate and signed context against brute-force window sum.
            let mut expected_signed = vec![0i32; neurons];
            let mut expected_firing = vec![0u32; neurons];
            let mut expected_total = 0usize;
            for (_, f) in &history {
                for s in f {
                    expected_signed[s.index as usize] += s.polarity as i32;
                    expected_firing[s.index as usize] += 1;
                    expected_total += 1;
                }
            }
            assert_eq!(ring.window_spike_count(), expected_total);

            let mut ctx = vec![0.0f32; neurons];
            let mut rates = vec![0.0f32; neurons];
            ring.write_temporal_context(&mut ctx).unwrap();
            ring.write_firing_rates(&mut rates).unwrap();
            let denom = history.len() as f32;
            for n in 0..neurons {
                let exp_ctx = (expected_signed[n] as f32) / denom;
                let exp_rate = (expected_firing[n] as f32) / denom;
                assert!((ctx[n] - exp_ctx).abs() < 1e-6);
                assert!((rates[n] - exp_rate).abs() < 1e-6);
                assert!((ring.signed_activity(n).unwrap() - exp_ctx).abs() < 1e-6);
                assert!((ring.firing_rate(n).unwrap() - exp_rate).abs() < 1e-6);
            }
        }

        assert!(ring.is_full());
        assert_eq!(ring.oldest_frame().unwrap().0, 6);
        assert_eq!(ring.latest_frame().unwrap().0, 9);

        // Reset clears logical contents while keeping bounded allocation intact.
        ring.reset();
        assert!(ring.is_empty());
        assert_eq!(ring.window_spike_count(), 0);
        assert_eq!(ring.memory_footprint_bytes(), initial_footprint);
        assert_eq!(ring.firing_rate(0).unwrap(), 0.0);
    }

    #[test]
    fn ring_buffer_bounded_memory_under_long_stream() {
        let mut ring = TemporalRingBuffer::with_max_spikes_per_frame(8, 32, 8).unwrap();
        let footprint = ring.memory_footprint_bytes();
        let frame = [
            SpikeEvent {
                index: 1,
                polarity: 1,
                timestamp: 0,
            },
            SpikeEvent {
                index: 17,
                polarity: -1,
                timestamp: 0,
            },
        ];

        for t in 0..500u32 {
            ring.push_frame(t, &frame).unwrap();
        }
        assert_eq!(ring.memory_footprint_bytes(), footprint);
        assert_eq!(ring.len(), 8);
        assert_eq!(ring.window_spike_count(), 16);
        assert!((ring.signed_activity(1).unwrap() - 1.0).abs() < 1e-6);
        assert!((ring.signed_activity(17).unwrap() + 1.0).abs() < 1e-6);
    }

    #[test]
    fn ring_buffer_rejects_invalid_spikes_atomically() {
        let mut ring = TemporalRingBuffer::with_max_spikes_per_frame(2, 4, 2).unwrap();
        let valid = [SpikeEvent {
            index: 1,
            polarity: 1,
            timestamp: 0,
        }];
        ring.push_frame(0, &valid).unwrap();

        // Out-of-bounds index leaves buffer untouched.
        let bad_idx = [SpikeEvent {
            index: 4,
            polarity: 1,
            timestamp: 1,
        }];
        assert!(ring.push_frame(1, &bad_idx).is_err());
        assert_eq!(ring.len(), 1);
        assert_eq!(ring.window_spike_count(), 1);

        // Exceeding max_spikes_per_frame leaves buffer untouched.
        let too_many = [
            SpikeEvent {
                index: 0,
                polarity: 1,
                timestamp: 1,
            },
            SpikeEvent {
                index: 1,
                polarity: -1,
                timestamp: 1,
            },
            SpikeEvent {
                index: 2,
                polarity: 1,
                timestamp: 1,
            },
        ];
        assert!(ring.push_frame(1, &too_many).is_err());
        assert_eq!(ring.len(), 1);
    }
}

