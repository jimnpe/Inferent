//! Configurable deterministic token sampler supporting greedy argmax, temperature,
//! Top-K, Top-P nucleus sampling, repetition penalty, and SplitMix64 seeded PRNG.

#![forbid(unsafe_code)]

use inferent_core::{GenerationConfig, InferentError, Result};
use inferent_snn::softmax_inplace;

/// Deterministic SplitMix64 PRNG for bit-reproducible sampling across platforms.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new SplitMix64 generator initialized with `seed`.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Generates the next uniform `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Generates a uniform `f64` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // Use top 53 bits for exact IEEE-754 f64 mantissa uniformity.
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Reusable token sampler carrying deterministic PRNG state and scratch buffers.
#[derive(Debug, Clone)]
pub struct Sampler {
    rng: SplitMix64,
    candidates: Vec<(u32, f32)>,
    probs: Vec<f32>,
}

impl Sampler {
    /// Creates a new sampler initialized with `seed`.
    pub fn new(seed: u64) -> Self {
        Self {
            rng: SplitMix64::new(seed),
            candidates: Vec::new(),
            probs: Vec::new(),
        }
    }

    /// Reseeds the sampler's internal PRNG.
    pub fn reseed(&mut self, seed: u64) {
        self.rng = SplitMix64::new(seed);
    }

    /// Samples the next token ID from mutable `logits` according to `cfg` and recent `history`.
    ///
    /// Mutates `logits` in place when applying repetition penalty and NaN/Inf sanitization.
    pub fn sample(
        &mut self,
        logits: &mut [f32],
        history: &[u32],
        cfg: &GenerationConfig,
    ) -> Result<u32> {
        cfg.validate()?;
        if logits.is_empty() {
            return Err(InferentError::DimensionMismatch(
                "sampler requires non-empty logits slice".into(),
            ));
        }

        // Sanitize NaN/+Inf logits defensively; track whether any finite logit exists.
        let mut any_finite = false;
        for slot in logits.iter_mut() {
            if !slot.is_finite() {
                *slot = f32::NEG_INFINITY;
            } else {
                any_finite = true;
            }
        }
        if !any_finite {
            return Err(InferentError::InvalidConfig(
                "sampler received all non-finite logits".into(),
            ));
        }

        // Apply llama.cpp-compatible repetition penalty across the last `repeat_last_n` tokens.
        if cfg.repeat_penalty > 1.0 && cfg.repeat_last_n > 0 && !history.is_empty() {
            let start = history.len().saturating_sub(cfg.repeat_last_n);
            let window = &history[start..];
            // Deduplicate recent tokens so a token repeated multiple times is penalized once cleanly.
            let mut seen: Vec<u32> = window.to_vec();
            seen.sort_unstable();
            seen.dedup();
            for tok in seen {
                if let Some(slot) = logits.get_mut(tok as usize) {
                    if slot.is_finite() {
                        if *slot > 0.0 {
                            *slot /= cfg.repeat_penalty;
                        } else {
                            *slot *= cfg.repeat_penalty;
                        }
                    }
                }
            }
        }

        // Greedy decoding when temperature == 0.0 (tie-breaks deterministically to lowest ID).
        if cfg.temperature == 0.0 {
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &val) in logits.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_id = idx as u32;
                }
            }
            return Ok(best_id);
        }

        let inv_temp = 1.0f32 / cfg.temperature;
        self.candidates.clear();
        self.candidates.reserve(logits.len());
        for (idx, &val) in logits.iter().enumerate() {
            if val.is_finite() {
                self.candidates.push((idx as u32, val * inv_temp));
            }
        }
        if self.candidates.is_empty() {
            return Ok(0);
        }

        // Sort descending by scaled logit, tie-breaking by ascending token ID for determinism.
        let k = if cfg.top_k > 0 && cfg.top_k < self.candidates.len() {
            cfg.top_k
        } else {
            self.candidates.len()
        };

        if k < self.candidates.len() {
            self.candidates.select_nth_unstable_by(k - 1, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            self.candidates.truncate(k);
        }
        self.candidates
            .sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        self.probs.clear();
        self.probs.extend(self.candidates.iter().map(|&(_, l)| l));
        softmax_inplace(&mut self.probs)?;

        // Nucleus (Top-P) cutoff keeping at least 1 candidate.
        let mut cutoff = self.probs.len();
        if cfg.top_p < 1.0 {
            let mut cum = 0.0f64;
            for (i, &p) in self.probs.iter().enumerate() {
                cum += f64::from(p);
                if cum >= f64::from(cfg.top_p) {
                    cutoff = i + 1;
                    break;
                }
            }
        }

        let active_probs = &self.probs[..cutoff];
        let norm: f64 = active_probs.iter().map(|&p| f64::from(p)).sum();
        if norm <= 0.0 || !norm.is_finite() {
            return Ok(self.candidates[0].0);
        }

        let target = self.rng.next_f64() * norm;
        let mut acc = 0.0f64;
        for (idx, &p) in active_probs.iter().enumerate() {
            acc += f64::from(p);
            if target < acc {
                return Ok(self.candidates[idx].0);
            }
        }

        Ok(self.candidates[cutoff - 1].0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_seeded_sampling_are_deterministic() {
        let mut cfg = GenerationConfig {
            temperature: 0.0,
            repeat_penalty: 1.0,
            ..GenerationConfig::default()
        };
        let mut s = Sampler::new(123);
        let mut logits = vec![0.1, 2.5, 2.5, -1.0];
        // Greedy tie-break picks lowest ID (1).
        assert_eq!(s.sample(&mut logits, &[], &cfg).unwrap(), 1);

        // Repetition penalty suppresses token 1.
        cfg.repeat_penalty = 2.0;
        let mut logits2 = vec![0.1, 2.5, 2.5, -1.0];
        assert_eq!(s.sample(&mut logits2, &[1], &cfg).unwrap(), 2);

        // Seeded stochastic sampling is bit-identical across runs.
        cfg.temperature = 0.8;
        cfg.top_k = 3;
        cfg.top_p = 0.9;
        let mut s1 = Sampler::new(999);
        let mut s2 = Sampler::new(999);
        for _ in 0..16 {
            let mut a = vec![1.0, 1.2, 0.9, 1.1, 0.5];
            let mut b = a.clone();
            assert_eq!(
                s1.sample(&mut a, &[], &cfg).unwrap(),
                s2.sample(&mut b, &[], &cfg).unwrap()
            );
        }
    }

    #[test]
    fn sampler_handles_nan_and_rejects_all_non_finite() {
        let cfg = GenerationConfig {
            temperature: 0.0,
            ..GenerationConfig::default()
        };
        let mut s = Sampler::new(1);
        let mut mixed = vec![f32::NAN, -2.0, f32::INFINITY, 1.5];
        assert_eq!(s.sample(&mut mixed, &[], &cfg).unwrap(), 3);

        let mut all_bad = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        assert!(s.sample(&mut all_bad, &[], &cfg).is_err());
    }
}
