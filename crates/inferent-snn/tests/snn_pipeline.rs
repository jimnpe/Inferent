//! End-to-end integration tests exercising the public `inferent_snn` API over
//! zero-copy `MappedTensorSlice` weights, SIMD/Scalar parity, spike encoding,
//! LIF dynamics, and temporal ring buffer context.

use inferent_core::{
    CacheAligned, DType, LifConfig, RopeType, SimdBackend, SnnExecutionMode, TensorShape,
};
use inferent_memory::{f32_to_f16, MappedTensorSlice};
use inferent_snn::{
    active_simd_backend, apply_rope_inplace, dot_f16_f32, encode_input_spikes, lif_gate_step,
    pack_ternary_matrix_aligned, quantize_f32_rows_to_ternary, quantize_f32_to_ternary,
    relu_squared_inplace, rmsnorm_into, silu_inplace, softmax_inplace, BitLinearLayer, LifLayer,
    SnnRuntime, TemporalRingBuffer,
};

#[test]
fn public_pipeline_quantize_pack_zero_copy_snn_runtime() {
    // Synthesize float weights, quantize to 1.58-bit ternary, pack with 64-byte row stride.
    let f32_w0: Vec<f32> = (0..(24 * 48))
        .map(|i| (((i * 37) % 19) as f32 - 9.0) * 0.15)
        .collect();
    let f32_w1: Vec<f32> = (0..(12 * 24))
        .map(|i| (((i * 53) % 17) as f32 - 8.0) * 0.2)
        .collect();

    let (q0, gamma0) = quantize_f32_to_ternary(&f32_w0);
    let (q1, gamma1) = quantize_f32_to_ternary(&f32_w1);
    let (packed0, stride0) = pack_ternary_matrix_aligned(&q0, 24, 48).unwrap();
    let (packed1, stride1) = pack_ternary_matrix_aligned(&q1, 12, 24).unwrap();

    // Place packed weights into 64-byte aligned backing buffers to simulate mmap pages.
    let mut aligned0 = CacheAligned::new([0u8; 24 * 64]);
    let mut aligned1 = CacheAligned::new([0u8; 12 * 64]);
    assert_eq!(stride0, 64);
    assert_eq!(stride1, 64);
    aligned0.0.copy_from_slice(&packed0);
    aligned1.0.copy_from_slice(&packed1);

    let slice0 = MappedTensorSlice::from_borrowed(
        "layers.0.proj",
        DType::Bit1_58,
        TensorShape::matrix(24, 48).unwrap(),
        &aligned0.0,
        stride0,
        gamma0,
    )
    .unwrap();
    let slice1 = MappedTensorSlice::from_borrowed(
        "layers.1.proj",
        DType::Bit1_58,
        TensorShape::matrix(12, 24).unwrap(),
        &aligned1.0,
        stride1,
        gamma1,
    )
    .unwrap();

    // Compare active SIMD backend runtime vs Scalar reference runtime end-to-end.
    let active = active_simd_backend();
    let simd_layers = vec![
        BitLinearLayer::with_backend(slice0, active).unwrap(),
        BitLinearLayer::with_backend(slice1, active).unwrap(),
    ];
    let scalar_layers = vec![
        BitLinearLayer::with_backend(slice0, SimdBackend::Scalar).unwrap(),
        BitLinearLayer::with_backend(slice1, SimdBackend::Scalar).unwrap(),
    ];
    assert!(simd_layers[0].is_cache_aligned());
    assert!(simd_layers[1].is_cache_aligned());

    let cfg = LifConfig::default();
    let mut rt_simd = SnnRuntime::new(simd_layers, cfg, 8).unwrap();
    let mut rt_scalar = SnnRuntime::new(scalar_layers, cfg, 8).unwrap();

    let input: Vec<f32> = (0..48).map(|i| ((i % 7) as f32 - 3.0) * 0.4).collect();
    for _ in 0..10 {
        let out_simd = rt_simd.step(&input).unwrap();
        let out_scalar = rt_scalar.step(&input).unwrap();

        assert_eq!(out_simd.emitted_spikes, out_scalar.emitted_spikes);
        for (a, b) in out_simd
            .output_currents
            .iter()
            .zip(out_scalar.output_currents.iter())
        {
            assert!((a - b).abs() <= 1e-5, "output current mismatch: {a} vs {b}");
        }
        for (a, b) in out_simd
            .membrane_potentials
            .iter()
            .zip(out_scalar.membrane_potentials.iter())
        {
            assert!((a - b).abs() <= 1e-5, "membrane mismatch: {a} vs {b}");
        }
        assert_eq!(out_simd.temporal_context, out_scalar.temporal_context);
    }

    // Also verify pure spike-encoded step path matches bit-for-bit across SIMD and Scalar.
    rt_simd.reset_state();
    rt_scalar.reset_state();
    let mut encoded = Vec::with_capacity(48);
    let n_encoded = encode_input_spikes(&input, 0.75, 0, &mut encoded).unwrap();
    assert!(n_encoded > 0 && n_encoded < 48);

    let sp_simd = rt_simd.step_spikes(&encoded).unwrap();
    let sp_scalar = rt_scalar.step_spikes(&encoded).unwrap();
    assert_eq!(sp_simd.output_currents, sp_scalar.output_currents);
    assert_eq!(sp_simd.emitted_spikes, sp_scalar.emitted_spikes);
    assert!(sp_simd.metrics.sparsity_ratio() > 0.0);
}

#[test]
fn public_pipeline_per_row_parallel_and_ops_end_to_end() {
    let rows = 256;
    let cols = 512;
    let weights_f32: Vec<f32> = (0..(rows * cols))
        .map(|i| (((i * 41 + 13) % 23) as f32 - 11.0) * 0.12)
        .collect();

    let (packed, row_scales, stats) = quantize_f32_rows_to_ternary(&weights_f32, rows, cols).unwrap();
    let stride = DType::Bit1_58.cache_aligned_row_stride(cols).unwrap();
    assert_eq!(packed.len(), rows * stride);
    assert_eq!(row_scales.len(), rows);
    assert_eq!(stats.total_weights, (rows * cols) as u64);
    assert!(stats.cosine_similarity > 0.75);

    let slice = MappedTensorSlice::from_borrowed(
        "blk.0.ffn_gate.weight",
        DType::Bit1_58,
        TensorShape::matrix(rows, cols).unwrap(),
        &packed,
        stride,
        stats.mean_abs_scale,
    )
    .unwrap();

    let active = active_simd_backend();
    let layer_simd = BitLinearLayer::with_backend(slice, active).unwrap();
    let layer_scalar = BitLinearLayer::with_backend(slice, SimdBackend::Scalar).unwrap();

    // 1. RMSNorm input.
    let raw_in: Vec<f32> = (0..cols)
        .map(|i| (((i * 19 + 7) % 17) as f32 - 8.0) * 0.25)
        .collect();
    let norm_w = vec![1.0f32; cols];
    let mut normed = vec![0.0f32; cols];
    rmsnorm_into(&raw_in, &norm_w, 1e-5, &mut normed).unwrap();

    // 2. Parallel per-row dense BitLinear projection (SIMD vs Scalar parity).
    let mut out_simd = vec![0.0f32; rows];
    let mut out_scalar = vec![0.0f32; rows];
    let m_simd = layer_simd
        .forward_dense_per_row(&normed, Some(&row_scales), &mut out_simd)
        .unwrap();
    let m_scalar = layer_scalar
        .forward_dense_per_row(&normed, Some(&row_scales), &mut out_scalar)
        .unwrap();
    assert_eq!(m_simd.total_synapses, (rows * cols) as u64);
    assert_eq!(m_scalar.total_synapses, (rows * cols) as u64);
    for r in 0..rows {
        assert!(
            (out_simd[r] - out_scalar[r]).abs() <= 1e-4,
            "dense per-row parity mismatch at row {r}: {} vs {}",
            out_simd[r],
            out_scalar[r]
        );
    }

    // 3. Apply RoPE (both Normal and NeoX with head_dim = 64 on 256-dim vector = 4 heads).
    let mut rope_normal = out_simd.clone();
    let mut rope_neox = out_simd.clone();
    apply_rope_inplace(&mut rope_normal, 7, 64, 100_000.0, RopeType::Normal).unwrap();
    apply_rope_inplace(&mut rope_neox, 7, 64, 100_000.0, RopeType::NeoX).unwrap();
    assert_ne!(rope_normal, rope_neox);

    // 4. Activations (SiLU & ReLU²).
    let mut gate_silu = rope_normal.clone();
    silu_inplace(&mut gate_silu);
    let mut gate_relu2 = rope_neox.clone();
    relu_squared_inplace(&mut gate_relu2);
    assert!(gate_relu2.iter().all(|&v| v >= 0.0));

    // 5. Authentic LIF gating in Hybrid & Strict modes + TemporalRingBuffer push.
    let mut lif_hybrid = LifLayer::new(rows, LifConfig::default()).unwrap();
    let mut lif_strict = LifLayer::new(rows, LifConfig::default()).unwrap();
    let mut spikes_h = Vec::with_capacity(rows);
    let mut spikes_s = Vec::with_capacity(rows);
    let mut act_h = gate_silu.clone();
    let mut act_s = gate_silu;
    let mh = lif_gate_step(&mut lif_hybrid, &mut act_h, 0, &mut spikes_h, SnnExecutionMode::Hybrid)
        .unwrap();
    let ms = lif_gate_step(&mut lif_strict, &mut act_s, 0, &mut spikes_s, SnnExecutionMode::Strict)
        .unwrap();
    assert_eq!(spikes_h, spikes_s);
    assert_eq!(mh.active_spikes, ms.active_spikes);

    let mut ring = TemporalRingBuffer::new(4, rows).unwrap();
    ring.push_frame(0, &spikes_s).unwrap();
    assert_eq!(ring.window_spike_count(), spikes_s.len());

    // 6. Sparse per-row spike projection on a 256x512 matrix (SIMD vs Scalar bit-exact).
    let mut sp_in = Vec::new();
    encode_input_spikes(&normed, 0.5, 1, &mut sp_in).unwrap();
    let mut sp_out_simd = vec![0.0f32; rows];
    let mut sp_out_scalar = vec![0.0f32; rows];
    layer_simd
        .forward_spikes_per_row(&sp_in, Some(&row_scales), &mut sp_out_simd)
        .unwrap();
    layer_scalar
        .forward_spikes_per_row(&sp_in, Some(&row_scales), &mut sp_out_scalar)
        .unwrap();
    assert_eq!(sp_out_simd, sp_out_scalar);

    // 7. F16 LM-head logits dot product + softmax probabilities.
    let vocab = 16;
    let mut logits = Vec::with_capacity(vocab);
    for v in 0..vocab {
        let f16_row: Vec<u8> = (0..rows)
            .flat_map(|c| {
                let w = (((v * 31 + c * 7) % 13) as f32 - 6.0) * 0.05;
                f32_to_f16(w).to_le_bytes()
            })
            .collect();
        logits.push(dot_f16_f32(&f16_row, &act_h).unwrap());
    }
    softmax_inplace(&mut logits).unwrap();
    let prob_sum: f32 = logits.iter().sum();
    assert!((prob_sum - 1.0).abs() < 1e-5);
    assert!(logits.iter().all(|&p| p.is_finite() && p >= 0.0));
}
