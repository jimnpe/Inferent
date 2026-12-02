//! Bounded, pre-allocated GQA/MHA Key-Value cache for zero-allocation-per-token decode.

#![forbid(unsafe_code)]

use inferent_core::{InferentError, Result};

/// Pre-allocated contiguous Key-Value cache spanning `num_layers x max_seq_len x kv_dim`.
#[derive(Debug, Clone)]
pub struct KvCache {
    num_layers: usize,
    max_seq_len: usize,
    kv_dim: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
    seq_len: usize,
}

impl KvCache {
    /// Allocates a bounded KV cache for `num_layers`, `max_seq_len`, and `kv_dim`.
    pub fn new(num_layers: usize, max_seq_len: usize, kv_dim: usize) -> Result<Self> {
        if num_layers == 0 || max_seq_len == 0 || kv_dim == 0 {
            return Err(InferentError::InvalidConfig(
                "KvCache dimensions (num_layers, max_seq_len, kv_dim) must all be non-zero".into(),
            ));
        }
        let layer_elems = max_seq_len.checked_mul(kv_dim).ok_or_else(|| {
            InferentError::DimensionMismatch("KvCache per-layer size overflow".into())
        })?;
        let total_elems = num_layers.checked_mul(layer_elems).ok_or_else(|| {
            InferentError::DimensionMismatch("KvCache total size overflow".into())
        })?;
        Ok(Self {
            num_layers,
            max_seq_len,
            kv_dim,
            keys: vec![0.0f32; total_elems],
            values: vec![0.0f32; total_elems],
            seq_len: 0,
        })
    }

    /// Number of transformer layers tracked.
    #[inline]
    pub const fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// Maximum cached sequence length.
    #[inline]
    pub const fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Width of each key/value vector (`num_kv_heads * head_dim`).
    #[inline]
    pub const fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    /// Current populated sequence length (`0..=max_seq_len`).
    #[inline]
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Total heap memory footprint of keys and values in bytes.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        (self.keys.len() + self.values.len()) * core::mem::size_of::<f32>()
    }

    /// Resets logical sequence position to 0 without reallocating buffers.
    pub fn clear(&mut self) {
        self.seq_len = 0;
    }

    #[inline]
    fn slot_offset(&self, layer: usize, pos: usize) -> Result<usize> {
        if layer >= self.num_layers {
            return Err(InferentError::OutOfBounds {
                offset: layer,
                end: layer + 1,
                available: self.num_layers,
            });
        }
        if pos >= self.max_seq_len {
            return Err(InferentError::OutOfBounds {
                offset: pos,
                end: pos + 1,
                available: self.max_seq_len,
            });
        }
        Ok((layer * self.max_seq_len + pos) * self.kv_dim)
    }

    /// Writes key and value vectors for `(layer, pos)` and advances `seq_len` if needed.
    pub fn write(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) -> Result<()> {
        if k.len() != self.kv_dim || v.len() != self.kv_dim {
            return Err(InferentError::DimensionMismatch(format!(
                "KvCache write expected kv_dim {}, got k={} v={}",
                self.kv_dim,
                k.len(),
                v.len()
            )));
        }
        let off = self.slot_offset(layer, pos)?;
        self.keys[off..off + self.kv_dim].copy_from_slice(k);
        self.values[off..off + self.kv_dim].copy_from_slice(v);
        if pos + 1 > self.seq_len {
            self.seq_len = pos + 1;
        }
        Ok(())
    }

    /// Returns the cached key slice for `(layer, pos)`.
    #[inline]
    pub fn key_at(&self, layer: usize, pos: usize) -> Result<&[f32]> {
        let off = self.slot_offset(layer, pos)?;
        Ok(&self.keys[off..off + self.kv_dim])
    }

    /// Returns the cached value slice for `(layer, pos)`.
    #[inline]
    pub fn value_at(&self, layer: usize, pos: usize) -> Result<&[f32]> {
        let off = self.slot_offset(layer, pos)?;
        Ok(&self.values[off..off + self.kv_dim])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_cache_write_read_clear_and_bounds() {
        let mut cache = KvCache::new(2, 4, 8).unwrap();
        assert_eq!(cache.memory_bytes(), 2 * 2 * 4 * 8 * 4);
        assert_eq!(cache.seq_len(), 0);

        let k = [1.0f32; 8];
        let v = [2.0f32; 8];
        cache.write(0, 0, &k, &v).unwrap();
        cache.write(1, 2, &k, &v).unwrap();
        assert_eq!(cache.seq_len(), 3);
        assert_eq!(cache.key_at(0, 0).unwrap(), &k);
        assert_eq!(cache.value_at(1, 2).unwrap(), &v);

        assert!(cache.write(2, 0, &k, &v).is_err());
        assert!(cache.write(0, 4, &k, &v).is_err());
        assert!(cache.write(0, 0, &[1.0; 4], &v).is_err());

        cache.clear();
        assert_eq!(cache.seq_len(), 0);
    }
}
