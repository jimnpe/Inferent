//! Comprehensive integration and adversarial tests for `inferent-memory`.

use std::io::Write;

use std::io::Cursor;

use inferent_core::{
    align_up, ConversionReport, DType, FfnActivation, InferentError, LifConfig, LlmArchConfig,
    LlmArchitecture, RopeType, TensorShape, TensorSliceView, TernaryWeight, TokenizerKind,
    TokenizerMetadata, CACHE_LINE_SIZE, INFB_HEADER_SIZE, INFB_TENSOR_ENTRY_SIZE,
    METADATA_ARCH_TENSOR, METADATA_CONVERSION_TENSOR, METADATA_TOKENIZER_TENSOR, MIN_PAGE_SIZE,
};
use inferent_memory::gguf::{
    GGUF_TYPE_ARRAY, GGUF_TYPE_BOOL, GGUF_TYPE_FLOAT32, GGUF_TYPE_INT16, GGUF_TYPE_INT32,
    GGUF_TYPE_STRING, GGUF_TYPE_UINT32,
};
use inferent_memory::{
    checked_span, dequantize_gguf_tensor_f32, f32_to_f16, page_size, parse_gguf,
    parse_gguf_with_metadata, parse_infb, validate_cache_alignment, validate_offset_alignment,
    validate_page_alignment, validate_pointer_alignment, write_synthetic_gguf, CacheLineBuffer,
    GgmlType, GgufMetaValue, GgufTensorSpec, InfbModelConfig, InfbStreamWriter, InfbTensorInput,
    InfbWriter, MappedTensorSlice, MappedWeights, SyntheticGgufConfig, GGUF_DEFAULT_ALIGNMENT,
    GGUF_VERSION_2, GGUF_VERSION_3, MAX_GGUF_ARRAY_DEPTH, MAX_GGUF_ARRAY_LEN, MAX_GGUF_KV_COUNT,
    MAX_GGUF_STRING_LEN, MAX_GGUF_TOTAL_ARRAY_ELEMENTS,
};
use tempfile::NamedTempFile;

fn write_temp_file(bytes: &[u8]) -> NamedTempFile {
    let mut tmp = NamedTempFile::new().expect("create temp file");
    tmp.write_all(bytes).expect("write temp file");
    tmp.flush().expect("flush temp file");
    tmp
}

#[test]
fn os_page_size_is_valid_power_of_two() {
    let ps = page_size();
    assert!(ps >= MIN_PAGE_SIZE, "page size {ps} < {MIN_PAGE_SIZE}");
    assert!(ps.is_power_of_two(), "page size {ps} must be power of two");
    assert_eq!(ps, page_size(), "cached page size must be stable");
}

#[test]
fn cache_line_buffer_guarantees_64_byte_alignment_and_resize() {
    let empty = CacheLineBuffer::new();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert!(empty.is_cache_aligned());
    validate_cache_alignment(empty.as_ptr_addr()).expect("empty buffer dangling ptr is aligned");

    let payload: Vec<u8> = (0u8..137).collect();
    let mut buf = CacheLineBuffer::from_slice(&payload);
    assert_eq!(buf.len(), 137);
    assert!(buf.capacity_bytes() >= 192);
    assert!(buf.is_cache_aligned());
    assert_eq!(buf.as_slice(), payload.as_slice());
    validate_cache_alignment(buf.as_ptr_addr()).expect("64-byte aligned buffer");

    // Shrink and re-grow to verify tail zeroing determinism.
    buf.resize_zeroed(10);
    assert_eq!(buf.as_slice(), &payload[..10]);
    buf.resize_zeroed(100);
    assert_eq!(&buf[..10], &payload[..10]);
    assert!(buf[10..100].iter().all(|&b| b == 0));
    assert!(buf.is_cache_aligned());

    let prealloc = CacheLineBuffer::with_capacity_bytes(200);
    assert!(prealloc.is_empty());
    assert!(prealloc.capacity_bytes() >= 256);
    assert!(prealloc.is_cache_aligned());
}

#[test]
fn alignment_validators_reject_invalid_and_misaligned() {
    assert!(validate_cache_alignment(0).is_ok());
    assert!(validate_cache_alignment(64).is_ok());
    assert!(matches!(
        validate_cache_alignment(65),
        Err(InferentError::MisalignedPointer {
            address: 65,
            required: CACHE_LINE_SIZE
        })
    ));

    let ps = page_size();
    assert!(validate_page_alignment(ps * 3).is_ok());
    assert!(matches!(
        validate_page_alignment(ps + 64),
        Err(InferentError::MisalignedPointer { required, .. }) if required == ps
    ));

    assert!(matches!(
        validate_pointer_alignment(128, 3),
        Err(InferentError::InvalidConfig(_))
    ));
    assert!(matches!(
        validate_offset_alignment(32, 64),
        Err(InferentError::MisalignedOffset {
            offset: 32,
            required: 64
        })
    ));
    assert!(matches!(
        validate_offset_alignment(32, 0),
        Err(InferentError::InvalidConfig(_))
    ));
}

#[test]
fn checked_span_prevents_overflow_and_oob() {
    assert_eq!(checked_span(10, 20, 30).unwrap(), 10..30);
    assert_eq!(checked_span(30, 0, 30).unwrap(), 30..30);

    assert!(matches!(
        checked_span(usize::MAX - 5, 10, usize::MAX),
        Err(InferentError::InvalidFormat(_))
    ));
    assert!(matches!(
        checked_span(20, 15, 30),
        Err(InferentError::OutOfBounds {
            offset: 20,
            end: 35,
            available: 30
        })
    ));
}

#[test]
fn infb_roundtrip_bit1_58_and_f32_zero_copy_pointer_identity() {
    let config = InfbModelConfig {
        hidden_dim: 130,
        layer_count: 2,
        lif_beta: 0.875,
        lif_threshold: 0.625,
        cache_aligned_rows: true,
        page_aligned_data: false,
    };

    // 3 x 130 ternary matrix (unpadded packed row = ceil(130/4) = 33 bytes, padded stride = 64 bytes).
    let rows = 3usize;
    let cols = 130usize;
    let mut weights = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let w = match (r * 7 + c) % 3 {
                0 => TernaryWeight::Zero,
                1 => TernaryWeight::PosOne,
                _ => TernaryWeight::NegOne,
            };
            weights.push(w);
        }
    }

    let f32_bias: Vec<f32> = (0..16).map(|i| (i as f32) * 0.25 - 1.5).collect();
    let f32_padded_matrix: Vec<f32> = (0..10).map(|i| (i as f32) + 0.5).collect();
    let tensor_3d_i8: Vec<u8> = (0u8..24).collect();

    let mut writer = InfbWriter::new(config);
    writer
        .add_tensor(
            InfbTensorInput::from_ternary_weights(
                "layers.0.bitlinear.weight",
                rows,
                cols,
                &weights,
                0.75,
                true,
            )
            .unwrap(),
        )
        .unwrap()
        .add_tensor(
            InfbTensorInput::from_f32_slice(
                "layers.0.bias",
                TensorShape::vector(16).unwrap(),
                &f32_bias,
                true,
            )
            .unwrap(),
        )
        .unwrap()
        .add_tensor(
            InfbTensorInput::from_f32_slice(
                "layers.0.proj_f32",
                TensorShape::matrix(2, 5).unwrap(),
                &f32_padded_matrix,
                true,
            )
            .unwrap(),
        )
        .unwrap()
        .add_tensor(
            InfbTensorInput::from_unpadded_rows(
                "layers.0.state_3d",
                DType::I8,
                TensorShape::from_slice(&[2, 3, 4]).unwrap(),
                &tensor_3d_i8,
                1.0,
                true,
            )
            .unwrap(),
        )
        .unwrap();

    let bytes = writer.to_bytes().expect("serialize infb");
    let tmp = write_temp_file(&bytes);

    let mapped = MappedWeights::open_strict(tmp.path()).expect("open_strict infb");
    assert_eq!(mapped.file_len(), bytes.len());
    assert_eq!(mapped.as_raw_bytes(), bytes.as_slice());

    let meta = mapped.metadata();
    assert_eq!(meta.format, "INF1");
    assert_eq!(meta.version, 1);
    assert_eq!(meta.hidden_dim, 130);
    assert_eq!(meta.layer_count, 2);
    assert_eq!(meta.lif_beta, 0.875);
    assert_eq!(meta.lif_threshold, 0.625);
    assert_eq!(meta.tensor_count, 4);
    assert_eq!(meta.file_size_bytes, bytes.len());

    let report = mapped.alignment_report();
    assert!(report.base_page_aligned);
    assert!(report.base_cache_aligned);
    assert!(report.all_cache_aligned());
    assert!(report.all_rows_cache_aligned());
    assert_eq!(report.total_tensors, 4);
    assert_eq!(report.cache_aligned_tensors, 4);
    assert!(report.misaligned_tensors.is_empty());

    // Zero-copy pointer identity check for every tensor.
    let mmap_start = mapped.as_raw_bytes().as_ptr() as usize;
    let mmap_end = mmap_start + mapped.file_len();
    for (desc, tensor_res) in mapped.descriptors().iter().zip(mapped.tensors()) {
        let slice = tensor_res.expect("valid tensor slice");
        let addr = slice.as_ptr_addr();
        assert_eq!(addr, mmap_start + desc.data_offset);
        assert!(addr >= mmap_start && addr + slice.byte_len() <= mmap_end);
        assert!(slice.is_cache_aligned());
        assert!(slice.is_aligned_to(CACHE_LINE_SIZE));
    }

    // Verify Bit1_58 ternary tensor unpacking and row_packed_bytes vs row_bytes.
    let w_slice = mapped.tensor("layers.0.bitlinear.weight").unwrap();
    assert_eq!(w_slice.dtype(), DType::Bit1_58);
    assert_eq!(w_slice.shape(), TensorShape::matrix(rows, cols).unwrap());
    assert_eq!(w_slice.scale(), 0.75);
    assert_eq!(w_slice.row_stride_bytes(), 64);
    assert_eq!(w_slice.packed_row_bytes_unpadded(), 33);
    assert_eq!(w_slice.byte_len(), 3 * 64);

    for r in 0..rows {
        let padded_row = w_slice.row_bytes(r).unwrap();
        let packed_row = w_slice.row_packed_bytes(r).unwrap();
        assert_eq!(padded_row.len(), 64);
        assert_eq!(packed_row.len(), 33);
        assert_eq!(padded_row.as_ptr(), packed_row.as_ptr());
        assert!(padded_row[33..].iter().all(|&b| b == 0));

        for c in 0..cols {
            let code = (packed_row[c / 4] >> ((c % 4) * 2)) & 0b11;
            let decoded = TernaryWeight::from_bits(code).expect("valid ternary code");
            assert_eq!(decoded, weights[r * cols + c]);
        }
    }
    assert!(matches!(
        w_slice.row_bytes(rows),
        Err(InferentError::OutOfBounds { .. })
    ));
    assert!(matches!(
        w_slice.row_packed_bytes(rows),
        Err(InferentError::OutOfBounds { .. })
    ));
    assert!(matches!(
        w_slice.as_f32_slice(),
        Err(InferentError::DTypeMismatch {
            expected: "F32",
            found: "Bit1_58"
        })
    ));

    // Verify 1D F32 vector view via `as_f32_slice`.
    let bias_slice = mapped.tensor("layers.0.bias").unwrap();
    assert_eq!(bias_slice.as_f32_slice().unwrap(), f32_bias.as_slice());
    assert_eq!(bias_slice.subslice_bytes(0, 4).unwrap(), &f32_bias[0].to_le_bytes());

    // Verify padded multi-row F32 tensor rejects flat `as_f32_slice` but supports `row_f32_slice`.
    let proj_slice = mapped.tensor("layers.0.proj_f32").unwrap();
    assert!(matches!(
        proj_slice.as_f32_slice(),
        Err(InferentError::InvalidFormat(_))
    ));
    assert_eq!(proj_slice.row_f32_slice(0).unwrap(), &f32_padded_matrix[0..5]);
    assert_eq!(proj_slice.row_f32_slice(1).unwrap(), &f32_padded_matrix[5..10]);

    // Verify 3D tensor row access.
    let s3d = mapped.tensor("layers.0.state_3d").unwrap();
    assert_eq!(s3d.shape(), TensorShape::from_slice(&[2, 3, 4]).unwrap());
    assert_eq!(s3d.row_packed_bytes(0).unwrap(), &tensor_3d_i8[0..12]);
    assert_eq!(s3d.row_packed_bytes(1).unwrap(), &tensor_3d_i8[12..24]);

    // Verify lookup helpers and missing tensor error.
    assert!(mapped.contains_tensor("layers.0.bias"));
    assert!(!mapped.contains_tensor("nonexistent"));
    assert_eq!(mapped.tensor_by_index(1).unwrap().name(), "layers.0.bias");
    assert!(matches!(
        mapped.tensor("nonexistent"),
        Err(InferentError::TensorNotFound(_))
    ));
}

#[test]
fn infb_page_aligned_data_flag_and_determinism() {
    let config = InfbModelConfig {
        hidden_dim: 64,
        layer_count: 1,
        lif_beta: 0.9,
        lif_threshold: 0.5,
        cache_aligned_rows: true,
        page_aligned_data: true,
    };

    let mut writer = InfbWriter::new(config);
    let data: Vec<f32> = (0..16).map(|i| i as f32).collect();
    writer
        .add_tensor(
            InfbTensorInput::from_f32_slice(
                "norm.weight",
                TensorShape::vector(16).unwrap(),
                &data,
                true,
            )
            .unwrap(),
        )
        .unwrap();

    let bytes_a = writer.to_bytes().unwrap();
    let bytes_b = writer.to_bytes().unwrap();
    assert_eq!(bytes_a, bytes_b, "InfbWriter output must be bit-identical");

    let parsed = parse_infb(&bytes_a).unwrap();
    assert!(parsed.header.has_cache_aligned_rows());
    assert!(parsed.header.has_page_aligned_data());
    assert_eq!(parsed.header.data_section_offset, MIN_PAGE_SIZE);
    assert_eq!(parsed.descriptors[0].data_offset, MIN_PAGE_SIZE);

    let tmp = write_temp_file(&bytes_a);
    let mapped = MappedWeights::open_strict(tmp.path()).unwrap();
    let slice = mapped.tensor("norm.weight").unwrap();
    assert!(slice.is_aligned_to(MIN_PAGE_SIZE));
    if page_size() == MIN_PAGE_SIZE {
        assert!(slice.is_page_aligned());
        assert_eq!(mapped.alignment_report().page_aligned_tensors, 1);
    }
}

fn build_valid_two_tensor_infb() -> Vec<u8> {
    let mut writer = InfbWriter::new(InfbModelConfig {
        hidden_dim: 16,
        layer_count: 1,
        lif_beta: 0.85,
        lif_threshold: 0.5,
        cache_aligned_rows: true,
        page_aligned_data: false,
    });
    let a = vec![1.0f32; 16];
    let b = vec![2.0f32; 16];
    writer
        .add_tensor(
            InfbTensorInput::from_f32_slice("t0", TensorShape::vector(16).unwrap(), &a, true)
                .unwrap(),
        )
        .unwrap()
        .add_tensor(
            InfbTensorInput::from_f32_slice("t1", TensorShape::vector(16).unwrap(), &b, true)
                .unwrap(),
        )
        .unwrap();
    writer.to_bytes().unwrap()
}

#[test]
fn infb_rejects_truncated_files() {
    let valid = build_valid_two_tensor_infb();
    for &cut in &[0usize, 2, 4, 32, INFB_HEADER_SIZE + 10, valid.len() - 1] {
        let tmp = write_temp_file(&valid[..cut]);
        let res = MappedWeights::open(tmp.path());
        assert!(
            matches!(res, Err(InferentError::OutOfBounds { .. })),
            "expected OutOfBounds for truncation at {cut}, got {res:?}"
        );
    }
}

#[test]
fn infb_rejects_invalid_magic_and_version() {
    let mut bad_magic = build_valid_two_tensor_infb();
    bad_magic[0..4].copy_from_slice(b"NOPE");
    let tmp = write_temp_file(&bad_magic);
    assert!(matches!(
        MappedWeights::open(tmp.path()),
        Err(InferentError::InvalidMagic {
            found: [b'N', b'O', b'P', b'E'],
            ..
        })
    ));

    let mut bad_version = build_valid_two_tensor_infb();
    bad_version[4..8].copy_from_slice(&2u32.to_le_bytes());
    let tmp_v = write_temp_file(&bad_version);
    assert!(matches!(
        MappedWeights::open(tmp_v.path()),
        Err(InferentError::UnsupportedVersion {
            format: "INF1",
            version: 2
        })
    ));
}

#[test]
fn infb_rejects_misaligned_offsets() {
    // Corrupt tensor 0's `data_offset` to +16 (not 64-byte aligned), padding file so span stays in bounds.
    let mut data = build_valid_two_tensor_infb();
    let orig_offset = u64::from_le_bytes(
        data[INFB_HEADER_SIZE + 104..INFB_HEADER_SIZE + 112]
            .try_into()
            .unwrap(),
    );
    let misaligned = orig_offset + 16;
    data[INFB_HEADER_SIZE + 104..INFB_HEADER_SIZE + 112].copy_from_slice(&misaligned.to_le_bytes());
    let tmp = write_temp_file(&data);
    assert!(matches!(
        MappedWeights::open_strict(tmp.path()),
        Err(InferentError::MisalignedOffset {
            required: CACHE_LINE_SIZE,
            ..
        })
    ));

    // Set page_aligned_data flag (bit 1) while data_section_offset is only 64-byte aligned.
    let mut bad_page_flag = build_valid_two_tensor_infb();
    bad_page_flag[12..16].copy_from_slice(&(0b11u32).to_le_bytes());
    assert!(matches!(
        parse_infb(&bad_page_flag),
        Err(InferentError::MisalignedOffset {
            required: MIN_PAGE_SIZE,
            ..
        })
    ));
}

#[test]
fn infb_rejects_overlapping_and_overflowing_spans() {
    // Make tensor 1 overlap tensor 0 at the exact same offset.
    let mut overlap = build_valid_two_tensor_infb();
    let t0_offset: [u8; 8] = overlap[INFB_HEADER_SIZE + 104..INFB_HEADER_SIZE + 112]
        .try_into()
        .unwrap();
    let t1_entry = INFB_HEADER_SIZE + INFB_TENSOR_ENTRY_SIZE;
    overlap[t1_entry + 104..t1_entry + 112].copy_from_slice(&t0_offset);
    let err = parse_infb(&overlap).unwrap_err();
    assert!(
        matches!(err, InferentError::InvalidFormat(ref msg) if msg.contains("overlapping")),
        "expected overlapping error, got {err:?}"
    );

    // Overflowing offset + byte_len.
    let mut overflow = build_valid_two_tensor_infb();
    let huge_offset = (u64::MAX - 63) & !63u64; // 64-byte aligned near u64::MAX
    overflow[INFB_HEADER_SIZE + 104..INFB_HEADER_SIZE + 112]
        .copy_from_slice(&huge_offset.to_le_bytes());
    overflow[INFB_HEADER_SIZE + 112..INFB_HEADER_SIZE + 120]
        .copy_from_slice(&128u64.to_le_bytes());
    assert!(matches!(
        parse_infb(&overflow),
        Err(InferentError::InvalidFormat(_))
    ));

    // Out-of-bounds byte_len past EOF.
    let mut oob = build_valid_two_tensor_infb();
    oob[t1_entry + 112..t1_entry + 120].copy_from_slice(&4096u64.to_le_bytes());
    assert!(matches!(
        parse_infb(&oob),
        Err(InferentError::OutOfBounds { .. })
    ));
}

#[test]
fn infb_rejects_corrupted_reserved_flags_and_nan_params() {
    let mut bad_reserved = build_valid_two_tensor_infb();
    bad_reserved[55] = 0xAA;
    assert!(matches!(
        parse_infb(&bad_reserved),
        Err(InferentError::InvalidFormat(_))
    ));

    let mut bad_flags = build_valid_two_tensor_infb();
    bad_flags[12..16].copy_from_slice(&(1u32 << 7).to_le_bytes());
    assert!(matches!(
        parse_infb(&bad_flags),
        Err(InferentError::InvalidFormat(_))
    ));

    let mut nan_beta = build_valid_two_tensor_infb();
    nan_beta[40..44].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
    assert!(matches!(
        parse_infb(&nan_beta),
        Err(InferentError::InvalidFormat(_))
    ));
}

#[test]
fn gguf_v2_and_v3_roundtrip_all_metadata_types_and_zero_copy() {
    for &version in &[GGUF_VERSION_2, GGUF_VERSION_3] {
        let f32_vals: Vec<f32> = (0..32).map(|i| (i as f32) * 0.125 - 2.0).collect();
        let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let f16_bytes: Vec<u8> = [0x00, 0x3C].repeat(16); // 16 x f16(1.0) = 32 bytes
        let i8_bytes: Vec<u8> = (0u8..24).collect();
        let bit158_bytes: Vec<u8> = vec![0b01_10_00_01; 64]; // [2, 128] => 2 * 32 = 64 bytes
        let tq1_bytes: Vec<u8> = (0u8..108).collect(); // [2, 256] => 2 * 54 = 108 bytes
        let tq2_bytes: Vec<u8> = (0u8..66).collect(); // [256] => 66 bytes
        let q2k_bytes: Vec<u8> = (0u8..84).collect(); // [256] => 84 bytes

        let config = SyntheticGgufConfig {
            version,
            alignment: Some(64),
            architecture: "bitnet",
            hidden_dim: Some(256),
            layer_count: Some(6),
            extra_metadata: vec![
                ("test.u8".into(), GgufMetaValue::Uint8(7)),
                ("test.i8".into(), GgufMetaValue::Int8(-3)),
                ("test.u16".into(), GgufMetaValue::Uint16(1024)),
                ("test.i16".into(), GgufMetaValue::Int16(-512)),
                ("test.u32".into(), GgufMetaValue::Uint32(42)),
                ("test.i32".into(), GgufMetaValue::Int32(-99)),
                ("test.f32".into(), GgufMetaValue::Float32(3.5)),
                ("test.bool".into(), GgufMetaValue::Bool(true)),
                ("test.u64".into(), GgufMetaValue::Uint64(999_999)),
                ("test.i64".into(), GgufMetaValue::Int64(-999_999)),
                ("test.f64".into(), GgufMetaValue::Float64(core::f64::consts::E)),
                (
                    "test.u32_arr".into(),
                    GgufMetaValue::Array {
                        elem_type: GGUF_TYPE_UINT32,
                        elements: vec![GgufMetaValue::Uint32(1), GgufMetaValue::Uint32(2)],
                    },
                ),
                (
                    "test.str_arr".into(),
                    GgufMetaValue::Array {
                        elem_type: GGUF_TYPE_STRING,
                        elements: vec![
                            GgufMetaValue::String("alpha".into()),
                            GgufMetaValue::String("beta".into()),
                        ],
                    },
                ),
                (
                    "test.nested_arr".into(),
                    GgufMetaValue::Array {
                        elem_type: GGUF_TYPE_ARRAY,
                        elements: vec![GgufMetaValue::Array {
                            elem_type: GGUF_TYPE_INT16,
                            elements: vec![GgufMetaValue::Int16(-1), GgufMetaValue::Int16(1)],
                        }],
                    },
                ),
                ("inferent.lif_beta".into(), GgufMetaValue::Float32(0.8)),
                ("inferent.lif_threshold".into(), GgufMetaValue::Float32(0.4)),
            ],
        };

        let specs = [
            GgufTensorSpec {
                name: "blk.0.attn_norm.weight",
                ggml_type: GgmlType::F32,
                shape: TensorShape::matrix(4, 8).unwrap(),
                data: &f32_bytes,
            },
            GgufTensorSpec {
                name: "blk.0.f16_scale",
                ggml_type: GgmlType::F16,
                shape: TensorShape::vector(16).unwrap(),
                data: &f16_bytes,
            },
            GgufTensorSpec {
                name: "blk.0.i8_cube",
                ggml_type: GgmlType::I8,
                shape: TensorShape::from_slice(&[2, 3, 4]).unwrap(),
                data: &i8_bytes,
            },
            GgufTensorSpec {
                name: "blk.0.native_bit158",
                ggml_type: GgmlType::InferentBit1_58,
                shape: TensorShape::matrix(2, 128).unwrap(),
                data: &bit158_bytes,
            },
            GgufTensorSpec {
                name: "blk.0.ternary_tq1",
                ggml_type: GgmlType::Tq1_0,
                shape: TensorShape::matrix(2, 256).unwrap(),
                data: &tq1_bytes,
            },
            GgufTensorSpec {
                name: "blk.0.ternary_tq2",
                ggml_type: GgmlType::Tq2_0,
                shape: TensorShape::vector(256).unwrap(),
                data: &tq2_bytes,
            },
            GgufTensorSpec {
                name: "blk.0.q2k_proj",
                ggml_type: GgmlType::Q2K,
                shape: TensorShape::vector(256).unwrap(),
                data: &q2k_bytes,
            },
        ];

        let gguf_bytes = write_synthetic_gguf(&config, &specs).expect("build synthetic gguf");
        let parsed = parse_gguf(&gguf_bytes).expect("parse synthetic gguf");
        assert_eq!(parsed.version, version);
        assert_eq!(parsed.alignment, 64);
        assert_eq!(parsed.architecture.as_deref(), Some("bitnet"));
        assert_eq!(parsed.gguf_tensors[4].ggml_type, GgmlType::Tq1_0);
        assert_eq!(
            parsed.gguf_tensors[4].logical_shape,
            TensorShape::matrix(2, 256).unwrap()
        );

        let tmp = write_temp_file(&gguf_bytes);
        let mapped = MappedWeights::open_strict(tmp.path()).expect("open_strict 64B-aligned gguf");

        let meta = mapped.metadata();
        assert_eq!(meta.format, "GGUF");
        assert_eq!(meta.version, version);
        assert_eq!(meta.hidden_dim, 256);
        assert_eq!(meta.layer_count, 6);
        assert_eq!(meta.lif_beta, 0.8);
        assert_eq!(meta.lif_threshold, 0.4);
        assert_eq!(meta.tensor_count, specs.len());
        assert!(mapped.alignment_report().all_cache_aligned());

        let base_addr = mapped.as_raw_bytes().as_ptr() as usize;
        for (desc, spec) in mapped.descriptors().iter().zip(specs.iter()) {
            let slice = mapped.tensor(spec.name).unwrap();
            assert_eq!(slice.as_ptr_addr(), base_addr + desc.data_offset);
            assert!(slice.is_cache_aligned());
            assert_eq!(slice.as_bytes(), spec.data);
        }

        let norm = mapped.tensor("blk.0.attn_norm.weight").unwrap();
        assert_eq!(norm.shape(), TensorShape::matrix(4, 8).unwrap());
        assert_eq!(norm.as_f32_slice().unwrap(), f32_vals.as_slice());

        let bit158 = mapped.tensor("blk.0.native_bit158").unwrap();
        assert_eq!(bit158.dtype(), DType::Bit1_58);
        assert_eq!(bit158.shape(), TensorShape::matrix(2, 128).unwrap());
        assert_eq!(bit158.row_bytes(0).unwrap(), &bit158_bytes[0..32]);
        assert_eq!(bit158.row_bytes(1).unwrap(), &bit158_bytes[32..64]);

        let tq1 = mapped.tensor("blk.0.ternary_tq1").unwrap();
        assert_eq!(tq1.dtype(), DType::U8);
        assert_eq!(tq1.row_bytes(0).unwrap(), &tq1_bytes[0..54]);
        assert_eq!(tq1.row_bytes(1).unwrap(), &tq1_bytes[54..108]);
    }
}

#[test]
fn gguf_32_byte_alignment_accepted_by_open_rejected_by_open_strict() {
    // Default alignment (omitted `general.alignment` => 32 bytes).
    // Tensor 0 is 32 bytes (8 x f32) so tensor 1 starts at rel_offset = 32.
    // Either tensor 0 (if data_section % 64 == 32) or tensor 1 (if data_section % 64 == 0)
    // is guaranteed NOT 64-byte aligned.
    let t0_bytes = vec![0u8; 32];
    let t1_bytes = vec![1u8; 32];
    let config = SyntheticGgufConfig {
        version: GGUF_VERSION_3,
        alignment: None,
        architecture: "llama",
        hidden_dim: Some(8),
        layer_count: Some(1),
        extra_metadata: Vec::new(),
    };
    let specs = [
        GgufTensorSpec {
            name: "w0",
            ggml_type: GgmlType::F32,
            shape: TensorShape::vector(8).unwrap(),
            data: &t0_bytes,
        },
        GgufTensorSpec {
            name: "w1",
            ggml_type: GgmlType::F32,
            shape: TensorShape::vector(8).unwrap(),
            data: &t1_bytes,
        },
    ];

    let bytes = write_synthetic_gguf(&config, &specs).unwrap();
    let parsed = parse_gguf(&bytes).unwrap();
    assert_eq!(parsed.alignment, GGUF_DEFAULT_ALIGNMENT);

    let tmp = write_temp_file(&bytes);
    let standard = MappedWeights::open(tmp.path()).expect("standard open accepts 32B GGUF");
    let report = standard.alignment_report();
    assert!(!report.all_cache_aligned());
    assert_eq!(report.misaligned_tensors.len(), 1);

    let strict = MappedWeights::open_strict(tmp.path());
    assert!(
        matches!(
            strict,
            Err(InferentError::MisalignedOffset {
                required: CACHE_LINE_SIZE,
                ..
            })
        ),
        "expected MisalignedOffset(64) from open_strict, got {strict:?}"
    );
}

#[test]
fn gguf_rejects_malformed_truncated_and_hostile_inputs() {
    let config = SyntheticGgufConfig::default();
    let payload = vec![0u8; 32];
    let valid = write_synthetic_gguf(
        &config,
        &[GgufTensorSpec {
            name: "w",
            ggml_type: GgmlType::F32,
            shape: TensorShape::vector(8).unwrap(),
            data: &payload,
        }],
    )
    .unwrap();

    // Bad magic
    let mut bad_magic = valid.clone();
    bad_magic[0..4].copy_from_slice(b"BAD!");
    assert!(matches!(
        parse_gguf(&bad_magic),
        Err(InferentError::InvalidMagic {
            expected: "GGUF",
            found: [b'B', b'A', b'D', b'!']
        })
    ));

    // Unsupported versions (1 and 4)
    for bad_ver in [1u32, 4u32] {
        let mut mutated = valid.clone();
        mutated[4..8].copy_from_slice(&bad_ver.to_le_bytes());
        assert!(matches!(
            parse_gguf(&mutated),
            Err(InferentError::UnsupportedVersion {
                format: "GGUF",
                version
            }) if version == bad_ver
        ));
    }

    // Truncation across header, metadata, tensor table, and payload
    for &cut in &[0usize, 3, 12, 24, valid.len() - 1] {
        assert!(
            matches!(parse_gguf(&valid[..cut]), Err(InferentError::OutOfBounds { .. })),
            "expected OutOfBounds for GGUF cut at {cut}"
        );
    }

    // Hostile DoS header: huge metadata_kv_count in tiny buffer (must fail immediately without OOM).
    let mut dos_kv = vec![0u8; 32];
    dos_kv[0..4].copy_from_slice(b"GGUF");
    dos_kv[4..8].copy_from_slice(&GGUF_VERSION_3.to_le_bytes());
    dos_kv[8..16].copy_from_slice(&0u64.to_le_bytes());
    dos_kv[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(matches!(
        parse_gguf(&dos_kv),
        Err(InferentError::OutOfBounds { .. })
    ));

    // Hostile DoS header: huge tensor_count in tiny buffer.
    let mut dos_tensors = vec![0u8; 32];
    dos_tensors[0..4].copy_from_slice(b"GGUF");
    dos_tensors[4..8].copy_from_slice(&GGUF_VERSION_3.to_le_bytes());
    dos_tensors[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    dos_tensors[16..24].copy_from_slice(&0u64.to_le_bytes());
    assert!(matches!(
        parse_gguf(&dos_tensors),
        Err(InferentError::OutOfBounds { .. })
    ));

    // Non-power-of-two general.alignment (48).
    let mut bad_align = Vec::new();
    bad_align.extend_from_slice(b"GGUF");
    bad_align.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
    bad_align.extend_from_slice(&0u64.to_le_bytes()); // tensors
    bad_align.extend_from_slice(&1u64.to_le_bytes()); // 1 KV
    let key = "general.alignment";
    bad_align.extend_from_slice(&(key.len() as u64).to_le_bytes());
    bad_align.extend_from_slice(key.as_bytes());
    bad_align.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
    bad_align.extend_from_slice(&48u32.to_le_bytes());
    assert!(matches!(
        parse_gguf(&bad_align),
        Err(InferentError::InvalidFormat(_))
    ));

    // Unknown metadata value type (99).
    let mut bad_type = Vec::new();
    bad_type.extend_from_slice(b"GGUF");
    bad_type.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
    bad_type.extend_from_slice(&0u64.to_le_bytes());
    bad_type.extend_from_slice(&1u64.to_le_bytes());
    bad_type.extend_from_slice(&3u64.to_le_bytes());
    bad_type.extend_from_slice(b"foo");
    bad_type.extend_from_slice(&99u32.to_le_bytes());
    bad_type.extend_from_slice(&[0u8; 16]);
    assert!(matches!(
        parse_gguf(&bad_type),
        Err(InferentError::InvalidFormat(_))
    ));

    // Overlapping GGUF tensor relative offsets (both tensors point to relative_offset = 0).
    let mut overlap_gguf = Vec::new();
    overlap_gguf.extend_from_slice(b"GGUF");
    overlap_gguf.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
    overlap_gguf.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
    overlap_gguf.extend_from_slice(&0u64.to_le_bytes()); // 0 KVs
    for name in ["a", "b"] {
        overlap_gguf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        overlap_gguf.extend_from_slice(name.as_bytes());
        overlap_gguf.extend_from_slice(&1u32.to_le_bytes()); // rank 1
        overlap_gguf.extend_from_slice(&8u64.to_le_bytes()); // 8 f32 = 32 bytes
        overlap_gguf.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
        overlap_gguf.extend_from_slice(&0u64.to_le_bytes()); // same relative offset 0!
    }
    let aligned_start = (overlap_gguf.len() + 31) & !31;
    overlap_gguf.resize(aligned_start + 64, 0);
    let err = parse_gguf(&overlap_gguf).unwrap_err();
    assert!(
        matches!(err, InferentError::InvalidFormat(ref msg) if msg.contains("overlapping")),
        "expected overlapping error, got {err:?}"
    );
}

#[test]
fn mapped_tensor_slice_borrowed_alignment_and_misaligned_f32_rejection() {
    let aligned = CacheLineBuffer::new_zeroed(128);
    let aligned_slice = MappedTensorSlice::from_borrowed(
        "aligned_f32",
        DType::F32,
        TensorShape::vector(16).unwrap(),
        &aligned[..64],
        64,
        1.0,
    )
    .unwrap();
    assert!(aligned_slice.is_cache_aligned());
    assert_eq!(aligned_slice.as_f32_slice().unwrap().len(), 16);

    // Offset by 1 byte breaks both 64-byte cache alignment and 4-byte f32 alignment.
    let misaligned_slice = MappedTensorSlice::from_borrowed(
        "unaligned_f32",
        DType::F32,
        TensorShape::vector(16).unwrap(),
        &aligned[1..65],
        64,
        1.0,
    )
    .unwrap();
    assert!(!misaligned_slice.is_cache_aligned());
    assert!(matches!(
        misaligned_slice.as_f32_slice(),
        Err(InferentError::MisalignedPointer { required: 4, .. })
    ));
}

#[test]
fn gguf_rejects_invalid_bool_and_misaligned_or_oob_relative_offsets() {
    // Invalid bool byte (2) in metadata KV.
    let mut bad_bool = Vec::new();
    bad_bool.extend_from_slice(b"GGUF");
    bad_bool.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
    bad_bool.extend_from_slice(&0u64.to_le_bytes());
    bad_bool.extend_from_slice(&1u64.to_le_bytes());
    bad_bool.extend_from_slice(&4u64.to_le_bytes());
    bad_bool.extend_from_slice(b"flag");
    bad_bool.extend_from_slice(&GGUF_TYPE_BOOL.to_le_bytes());
    bad_bool.push(2);
    assert!(matches!(
        parse_gguf(&bad_bool),
        Err(InferentError::InvalidFormat(_))
    ));

    // Helper to build a 1-tensor GGUF with arbitrary relative offset.
    let build_with_rel = |rel_offset: u64, payload_bytes: usize| {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(b"t");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&8u64.to_le_bytes()); // 8 f32 = 32 bytes
        buf.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
        buf.extend_from_slice(&rel_offset.to_le_bytes());
        let data_start = (buf.len() + 31) & !31;
        buf.resize(data_start + payload_bytes, 0);
        buf
    };

    // Relative offset 16 fails default 32-byte alignment.
    assert!(matches!(
        parse_gguf(&build_with_rel(16, 64)),
        Err(InferentError::MisalignedOffset {
            offset: 16,
            required: 32
        })
    ));

    // Relative offset 64 with only 32 bytes in data section fails OOB.
    assert!(matches!(
        parse_gguf(&build_with_rel(64, 32)),
        Err(InferentError::OutOfBounds { .. })
    ));

    // Overflowing relative offset near u64::MAX (aligned to 32).
    let huge_rel = (u64::MAX - 31) & !31u64;
    assert!(matches!(
        parse_gguf(&build_with_rel(huge_rel, 64)),
        Err(InferentError::InvalidFormat(_))
    ));
}

#[test]
fn infb_writer_write_to_path_and_duplicate_name_rejection() {
    let mut writer = InfbWriter::new(InfbModelConfig::default());
    let data = vec![0.5f32; 16];
    writer
        .add_tensor(
            InfbTensorInput::from_f32_slice("dup", TensorShape::vector(16).unwrap(), &data, true)
                .unwrap(),
        )
        .unwrap();

    let dup_res = writer.add_tensor(
        InfbTensorInput::from_f32_slice("dup", TensorShape::vector(16).unwrap(), &data, true)
            .unwrap(),
    );
    assert!(matches!(dup_res, Err(InferentError::InvalidConfig(_))));

    let tmp = NamedTempFile::new().expect("temp file");
    let written = writer.write_to_path(tmp.path()).expect("write_to_path");
    let mapped = MappedWeights::open_strict(tmp.path()).expect("open_strict written file");
    assert_eq!(mapped.file_len(), written);
    assert_eq!(mapped.tensor("dup").unwrap().as_f32_slice().unwrap(), data.as_slice());
}

#[test]
fn infb_stream_writer_byte_for_byte_parity_with_infb_writer() {
    let u8_lens = [1usize, 17, 64, 65, 513];
    let f16_padded_vals: Vec<f32> = (0..(3 * 13)).map(|i| (i as f32) * 0.25 - 4.0).collect();
    let f16_padded_raw: Vec<u8> = f16_padded_vals
        .iter()
        .flat_map(|&v| f32_to_f16(v).to_le_bytes())
        .collect();
    let f16_aligned_bits: Vec<u16> = (0..(4 * 64))
        .map(|i| f32_to_f16(((i % 19) as f32 - 9.0) * 0.5))
        .collect();
    let f16_aligned_raw: Vec<u8> = f16_aligned_bits
        .iter()
        .flat_map(|b| b.to_le_bytes())
        .collect();
    let f32_vec: Vec<f32> = (0..19).map(|i| (i as f32) * 0.125 - 1.0).collect();
    let f32_mat: Vec<f32> = (0..(3 * 7)).map(|i| (i as f32) - 10.0).collect();
    let i8_cube: Vec<u8> = (0..24).map(|i| (i as i8 - 12) as u8).collect();
    let bit158_weights: Vec<TernaryWeight> = (0..(5 * 130))
        .map(|i| match i % 3 {
            0 => TernaryWeight::NegOne,
            1 => TernaryWeight::Zero,
            _ => TernaryWeight::PosOne,
        })
        .collect();

    for cache_aligned_rows in [false, true] {
        for page_aligned_data in [false, true] {
            let cfg = InfbModelConfig {
                hidden_dim: 576,
                layer_count: 30,
                lif_beta: 0.85,
                lif_threshold: 0.5,
                cache_aligned_rows,
                page_aligned_data,
            };

            // Build reference archive with InfbWriter.
            let mut ref_writer = InfbWriter::new(cfg);
            let mut stream = InfbStreamWriter::new(cfg);

            for &len in &u8_lens {
                let name = format!("meta.u8.{len}");
                let bytes: Vec<u8> = (0..len).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
                ref_writer
                    .add_tensor(
                        InfbTensorInput::from_unpadded_rows(
                            &name,
                            DType::U8,
                            TensorShape::vector(len).unwrap(),
                            &bytes,
                            1.0,
                            cache_aligned_rows,
                        )
                        .unwrap(),
                    )
                    .unwrap();
                stream.plan_u8_tensor(&name, len).unwrap();
            }

            let bit158_input = InfbTensorInput::from_ternary_weights(
                "blk.0.attn_q.weight",
                5,
                130,
                &bit158_weights,
                0.375,
                cache_aligned_rows,
            )
            .unwrap();
            let bit158_padded_bytes = bit158_input.data.to_vec();

            ref_writer
                .add_tensor(
                    InfbTensorInput::from_unpadded_rows(
                        "emb.f16.padded",
                        DType::F16,
                        TensorShape::matrix(3, 13).unwrap(),
                        &f16_padded_raw,
                        1.0,
                        cache_aligned_rows,
                    )
                    .unwrap(),
                )
                .unwrap();
            stream
                .plan_tensor("emb.f16.padded", DType::F16, TensorShape::matrix(3, 13).unwrap(), 1.0)
                .unwrap();

            ref_writer
                .add_tensor(
                    InfbTensorInput::from_unpadded_rows(
                        "emb.f16.aligned",
                        DType::F16,
                        TensorShape::matrix(4, 64).unwrap(),
                        &f16_aligned_raw,
                        1.0,
                        cache_aligned_rows,
                    )
                    .unwrap(),
                )
                .unwrap();
            stream
                .plan_tensor(
                    "emb.f16.aligned",
                    DType::F16,
                    TensorShape::matrix(4, 64).unwrap(),
                    1.0,
                )
                .unwrap();

            ref_writer
                .add_tensor(
                    InfbTensorInput::from_f32_slice(
                        "norm.f32.vec",
                        TensorShape::vector(19).unwrap(),
                        &f32_vec,
                        cache_aligned_rows,
                    )
                    .unwrap(),
                )
                .unwrap();
            stream
                .plan_tensor("norm.f32.vec", DType::F32, TensorShape::vector(19).unwrap(), 1.0)
                .unwrap();

            ref_writer
                .add_tensor(
                    InfbTensorInput::from_f32_slice(
                        "proj.f32.mat",
                        TensorShape::matrix(3, 7).unwrap(),
                        &f32_mat,
                        cache_aligned_rows,
                    )
                    .unwrap(),
                )
                .unwrap();
            stream
                .plan_tensor("proj.f32.mat", DType::F32, TensorShape::matrix(3, 7).unwrap(), 1.0)
                .unwrap();

            ref_writer
                .add_tensor(
                    InfbTensorInput::from_unpadded_rows(
                        "cube.i8",
                        DType::I8,
                        TensorShape::from_slice(&[2, 3, 4]).unwrap(),
                        &i8_cube,
                        1.0,
                        cache_aligned_rows,
                    )
                    .unwrap(),
                )
                .unwrap();
            stream
                .plan_tensor(
                    "cube.i8",
                    DType::I8,
                    TensorShape::from_slice(&[2, 3, 4]).unwrap(),
                    1.0,
                )
                .unwrap();

            ref_writer.add_tensor(bit158_input).unwrap();
            stream
                .plan_tensor(
                    "blk.0.attn_q.weight",
                    DType::Bit1_58,
                    TensorShape::matrix(5, 130).unwrap(),
                    0.375,
                )
                .unwrap();

            let expected = ref_writer.to_bytes().unwrap();

            // Stream into plain Vec<u8> (non-seeking Write).
            let mut streamed = Vec::new();
            let data_off = stream.begin_data_section(&mut streamed).unwrap();
            assert_eq!(stream.expected_total_file_size(), Some(expected.len()));
            assert_eq!(data_off, streamed.len());

            for &len in &u8_lens {
                let bytes: Vec<u8> = (0..len).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
                stream.write_u8_tensor(&mut streamed, &bytes).unwrap();
            }
            stream.write_f16_tensor(&mut streamed, &f16_padded_vals).unwrap();
            stream.write_f16_bits_tensor(&mut streamed, &f16_aligned_bits).unwrap();
            stream.write_f32_tensor(&mut streamed, &f32_vec).unwrap();
            stream.write_f32_tensor(&mut streamed, &f32_mat).unwrap();
            stream.write_tensor_unpadded_rows(&mut streamed, &i8_cube).unwrap();
            stream.write_tensor_bytes(&mut streamed, &bit158_padded_bytes).unwrap();

            let total = stream.finish(&mut streamed).unwrap();
            assert_eq!(total, expected.len());
            assert_eq!(
                streamed, expected,
                "byte-for-byte mismatch for cache_aligned_rows={cache_aligned_rows}, page_aligned_data={page_aligned_data}"
            );

            // Verify frozen INF1 v1 invariants.
            assert_eq!(&streamed[0..4], b"INF1");
            assert_eq!(u32::from_le_bytes([streamed[4], streamed[5], streamed[6], streamed[7]]), 1);
            assert!(streamed[48..64].iter().all(|&b| b == 0));

            if cache_aligned_rows {
                let tmp = write_temp_file(&streamed);
                let mapped = MappedWeights::open_strict(tmp.path()).expect("open_strict streamed infb");
                assert!(mapped.alignment_report().all_cache_aligned());
                assert!(mapped.alignment_report().all_rows_cache_aligned());
            }
        }
    }
}

#[test]
fn infb_stream_writer_empty_archive_parity() {
    for page_aligned_data in [false, true] {
        let cfg = InfbModelConfig {
            page_aligned_data,
            ..InfbModelConfig::default()
        };
        let expected = InfbWriter::new(cfg).to_bytes().unwrap();
        let mut stream = InfbStreamWriter::new(cfg);
        let mut out = Vec::new();
        stream.begin_data_section(&mut out).unwrap();
        let total = stream.finish(&mut out).unwrap();
        assert_eq!(total, if page_aligned_data { 4096 } else { 64 });
        assert_eq!(out, expected);
        let parsed = parse_infb(&out).unwrap();
        assert_eq!(parsed.descriptors.len(), 0);
    }
}

#[test]
fn infb_stream_writer_deferred_conversion_metadata_and_scale_patch() {
    let arch = LlmArchConfig {
        architecture: LlmArchitecture::Llama,
        name: "MicroTest-1M".into(),
        vocab_size: 16,
        hidden_dim: 32,
        intermediate_dim: 64,
        num_layers: 1,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 8,
        context_length: 128,
        rope_freq_base: 10000.0,
        rope_type: RopeType::Normal,
        rms_norm_eps: 1e-5,
        ffn_activation: FfnActivation::SwiGlu,
        tied_embeddings: true,
        has_qkv_bias: false,
        has_qk_norm: false,
        has_sub_norm: false,
        synthetic_micro_model: true,
        rope_dim: None,
        embedding_scale: None,
        ternary_planes: 1,
    };
    let tok = TokenizerMetadata {
        model: TokenizerKind::Gpt2,
        pre_tokenizer: Some("smollm".into()),
        tokens: vec!["<bos>".into(), "hi".into(), " world".into()],
        merges: vec!["h i".into()],
        scores: Vec::new(),
        token_types: vec![3, 1, 1],
        bos_token_id: Some(0),
        eos_token_id: Some(0),
        unk_token_id: None,
        pad_token_id: Some(0),
        add_bos_token: false,
        add_space_prefix: false,
        chat_template: None,
        stop_token_ids: vec![0],
    };
    let arch_json = serde_json::to_vec(&arch).unwrap();
    let tok_json = serde_json::to_vec(&tok).unwrap();

    let cfg = InfbModelConfig {
        hidden_dim: 32,
        layer_count: 1,
        lif_beta: 0.85,
        lif_threshold: 0.5,
        cache_aligned_rows: true,
        page_aligned_data: true,
    };
    let mut stream = InfbStreamWriter::new(cfg);
    stream.plan_u8_tensor(METADATA_ARCH_TENSOR, arch_json.len()).unwrap();
    stream.plan_u8_tensor(METADATA_TOKENIZER_TENSOR, tok_json.len()).unwrap();
    stream
        .plan_tensor("token_embd.weight", DType::F16, TensorShape::matrix(16, 32).unwrap(), 1.0)
        .unwrap();
    let q_idx = stream
        .plan_tensor("blk.0.attn_q.weight", DType::Bit1_58, TensorShape::matrix(4, 32).unwrap(), 1.0)
        .unwrap();
    stream
        .plan_tensor("blk.0.attn_q.row_scales", DType::F32, TensorShape::vector(4).unwrap(), 1.0)
        .unwrap();
    stream.plan_deferred_u8_tensor(METADATA_CONVERSION_TENSOR).unwrap();

    let tmp = NamedTempFile::new().unwrap();
    let mut file = tmp.reopen().unwrap();
    stream.begin_data_section(&mut file).unwrap();
    assert_eq!(stream.expected_total_file_size(), None); // deferred tensor still unwritten

    stream.write_u8_tensor(&mut file, &arch_json).unwrap();
    stream.write_u8_tensor(&mut file, &tok_json).unwrap();
    let emb: Vec<f32> = (0..(16 * 32)).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
    stream.write_f16_tensor(&mut file, &emb).unwrap();

    // Write 4 rows x 64B cache-aligned Bit1_58 tensor and patch its scale post-header.
    let q_bytes = vec![0x55u8; 4 * 64];
    stream.write_tensor_bytes(&mut file, &q_bytes).unwrap();
    stream.set_tensor_scale(q_idx, 0.375).unwrap();
    stream.write_f32_tensor(&mut file, &[0.25, 0.5, 0.375, 0.125]).unwrap();

    let report = ConversionReport {
        source_file: "micro.gguf".into(),
        source_bytes: 16384,
        output_bytes: 8192,
        compression_ratio: 2.0,
        tensor_count: 6,
        quantized_tensor_count: 1,
        neg_one: 40,
        zero: 48,
        pos_one: 40,
        total_ternary_weights: 128,
        weight_sparsity: 48.0 / 128.0,
        mean_snr_db: Some(12.5),
        mean_cosine_similarity: 0.94,
        rmse: 0.05,
        lif_defaults: LifConfig::default(),
        elapsed_ms: 5,
        warnings: Vec::new(),
        tensors: Vec::new(),
    };
    let report_json = serde_json::to_vec(&report).unwrap();
    stream.write_u8_tensor(&mut file, &report_json).unwrap();
    assert!(stream.expected_total_file_size().is_some());

    let total_written = stream.finish_with_seek(&mut file).unwrap();
    drop(file);

    let mapped = MappedWeights::open_strict(tmp.path()).expect("open_strict deferred infb");
    assert_eq!(mapped.file_len(), total_written);
    assert!(mapped.alignment_report().all_cache_aligned());
    assert!(mapped.alignment_report().all_rows_cache_aligned());

    let rt_arch: LlmArchConfig = mapped.read_json_metadata(METADATA_ARCH_TENSOR).unwrap();
    let rt_tok: TokenizerMetadata = mapped.read_json_metadata(METADATA_TOKENIZER_TENSOR).unwrap();
    let rt_rep: ConversionReport = mapped.read_json_metadata(METADATA_CONVERSION_TENSOR).unwrap();
    assert_eq!(rt_arch, arch);
    assert_eq!(rt_tok, tok);
    assert_eq!(rt_rep, report);
    assert_eq!(mapped.tensor("blk.0.attn_q.weight").unwrap().scale(), 0.375);
    assert_eq!(
        mapped.tensor("blk.0.attn_q.row_scales").unwrap().as_f32_slice().unwrap(),
        &[0.25, 0.5, 0.375, 0.125]
    );
}

#[test]
fn infb_stream_writer_state_and_error_guards() {
    let mut s = InfbStreamWriter::new(InfbModelConfig::default());
    // Invalid names, scale, and 0-len u8.
    assert!(matches!(
        s.plan_u8_tensor("", 8),
        Err(InferentError::InvalidConfig(_))
    ));
    assert!(matches!(
        s.plan_u8_tensor("a".repeat(65), 8),
        Err(InferentError::InvalidConfig(_))
    ));
    assert!(matches!(
        s.plan_u8_tensor("bad\0name", 8),
        Err(InferentError::InvalidConfig(_))
    ));
    assert!(matches!(
        s.plan_u8_tensor("zero", 0),
        Err(InferentError::DimensionMismatch(_))
    ));
    assert!(matches!(
        s.plan_tensor("nan_scale", DType::F32, TensorShape::vector(4).unwrap(), f32::NAN),
        Err(InferentError::InvalidConfig(_))
    ));

    // Write before begin_data_section.
    let mut sink = Vec::new();
    assert!(matches!(
        s.write_u8_tensor(&mut sink, b"hi"),
        Err(InferentError::InvalidConfig(_))
    ));

    // Duplicate name rejection.
    s.plan_u8_tensor("m", 4).unwrap();
    assert!(matches!(
        s.plan_u8_tensor("m", 4),
        Err(InferentError::InvalidConfig(_))
    ));

    // Cannot plan after deferred U8 tensor.
    s.plan_deferred_u8_tensor("tail").unwrap();
    assert!(matches!(
        s.plan_u8_tensor("after_tail", 4),
        Err(InferentError::InvalidConfig(_))
    ));

    // Non-finite LIF config fails at begin_data_section.
    let mut bad_lif = InfbStreamWriter::new(InfbModelConfig {
        lif_beta: f32::INFINITY,
        ..InfbModelConfig::default()
    });
    assert!(matches!(
        bad_lif.begin_data_section(&mut sink),
        Err(InferentError::InvalidConfig(_))
    ));

    // Begin data section, test mismatches, incomplete finish, and non-seeking finish rejection.
    let mut cursor = Cursor::new(Vec::<u8>::new());
    s.begin_data_section(&mut cursor).unwrap();
    assert!(matches!(
        s.plan_u8_tensor("late", 4),
        Err(InferentError::InvalidConfig(_))
    ));
    assert!(matches!(
        s.write_f32_tensor(&mut cursor, &[1.0]),
        Err(InferentError::DTypeMismatch { .. })
    ));
    assert!(matches!(
        s.write_u8_tensor(&mut cursor, b"wrong_len"),
        Err(InferentError::DimensionMismatch(_))
    ));
    s.write_u8_tensor(&mut cursor, b"abcd").unwrap();
    // Incomplete finish before writing tail.
    assert!(matches!(
        s.finish_with_seek(&mut cursor),
        Err(InferentError::InvalidConfig(_))
    ));
    // Deferred tail cannot be empty or written with write_tensor_bytes.
    assert!(matches!(
        s.write_tensor_bytes(&mut cursor, b"x"),
        Err(InferentError::InvalidConfig(_))
    ));
    assert!(matches!(
        s.write_u8_tensor(&mut cursor, b""),
        Err(InferentError::DimensionMismatch(_))
    ));
    s.write_u8_tensor(&mut cursor, b"{}").unwrap();
    // Excess write fails.
    assert!(matches!(
        s.write_u8_tensor(&mut cursor, b"extra"),
        Err(InferentError::InvalidConfig(_))
    ));
    // Non-seeking finish rejects when needs_header_patch is true.
    assert!(matches!(
        s.finish(&mut cursor),
        Err(InferentError::InvalidConfig(_))
    ));
    s.finish_with_seek(&mut cursor).unwrap();
    // Calling finish_with_seek twice fails.
    assert!(matches!(
        s.finish_with_seek(&mut cursor),
        Err(InferentError::InvalidConfig(_))
    ));
}

#[test]
fn mapped_tensor_slice_read_f16_row_into_padded_unpadded_and_special_values() {
    let special_bits: [u16; 7] = [
        0x0000, // +0.0
        0x8000, // -0.0
        0x3C00, // 1.0
        0xC100, // -2.5
        0x0001, // smallest subnormal 2^-24
        0x7C00, // +Inf
        0x7E00, // NaN
    ];
    let special_bytes: Vec<u8> = special_bits.iter().flat_map(|b| b.to_le_bytes()).collect();

    // 1. Unaligned borrowed 1D F16 slice (&buf[1..]) must succeed (zero alignment requirement).
    let mut unaligned = vec![0xEEu8; 1 + special_bytes.len()];
    unaligned[1..].copy_from_slice(&special_bytes);
    let slice_1d = MappedTensorSlice::from_borrowed(
        "f16.special",
        DType::F16,
        TensorShape::vector(7).unwrap(),
        &unaligned[1..],
        14,
        1.0,
    )
    .unwrap();
    let mut dst = [0.0f32; 7];
    slice_1d.read_f16_row_into(0, &mut dst).unwrap();
    assert_eq!(dst[0].to_bits(), 0.0f32.to_bits());
    assert_eq!(dst[1].to_bits(), (-0.0f32).to_bits());
    assert_eq!(dst[2], 1.0);
    assert_eq!(dst[3], -2.5);
    assert_eq!(dst[4], 2.0f32.powi(-24));
    assert_eq!(dst[5], f32::INFINITY);
    assert!(dst[6].is_nan());

    // 2. Padded 2D F16 [3, 13] with 64B stride (unpadded row = 26B, 38B padding).
    let mut padded_2d = vec![0xFFu8; 3 * 64]; // poison padding bytes to verify they are skipped
    for r in 0..3 {
        for c in 0..13 {
            let v = (r as f32) * 10.0 + (c as f32) * 0.5 - 3.0;
            let b = f32_to_f16(v).to_le_bytes();
            padded_2d[r * 64 + c * 2..r * 64 + c * 2 + 2].copy_from_slice(&b);
        }
    }
    let slice_padded = MappedTensorSlice::from_borrowed(
        "f16.padded",
        DType::F16,
        TensorShape::matrix(3, 13).unwrap(),
        &padded_2d,
        64,
        1.0,
    )
    .unwrap();
    let mut row_out = [0.0f32; 13];
    for r in 0..3 {
        slice_padded.read_f16_row_into(r, &mut row_out).unwrap();
        for (c, &val) in row_out.iter().enumerate() {
            assert_eq!(val, (r as f32) * 10.0 + (c as f32) * 0.5 - 3.0);
        }
    }

    // 3. Unpadded 2D F16 [4, 64] (128B stride).
    let mut aligned_2d = Vec::with_capacity(4 * 128);
    for r in 0..4 {
        for c in 0..64 {
            let v = ((r * 64 + c) as f32) * 0.125;
            aligned_2d.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
    }
    let slice_aligned = MappedTensorSlice::from_borrowed(
        "f16.aligned",
        DType::F16,
        TensorShape::matrix(4, 64).unwrap(),
        &aligned_2d,
        128,
        1.0,
    )
    .unwrap();
    let mut row64 = [0.0f32; 64];
    slice_aligned.read_f16_row_into(3, &mut row64).unwrap();
    assert_eq!(row64[0], (3 * 64) as f32 * 0.125);
    assert_eq!(row64[63], (3 * 64 + 63) as f32 * 0.125);

    // 4. Negative checks: OOB row, wrong dst len, wrong dtype.
    assert!(matches!(
        slice_padded.read_f16_row_into(3, &mut row_out),
        Err(InferentError::OutOfBounds { .. })
    ));
    let mut short_dst = [0.0f32; 12];
    assert!(matches!(
        slice_padded.read_f16_row_into(0, &mut short_dst),
        Err(InferentError::DimensionMismatch(_))
    ));
    let f32_slice = MappedTensorSlice::from_borrowed(
        "not_f16",
        DType::F32,
        TensorShape::vector(4).unwrap(),
        &[0u8; 16],
        16,
        1.0,
    )
    .unwrap();
    assert!(matches!(
        f32_slice.read_f16_row_into(0, &mut [0.0; 4]),
        Err(InferentError::DTypeMismatch { .. })
    ));
}

#[test]
fn mapped_u8_bytes_and_metadata_json_helpers() {
    let cfg = InfbModelConfig {
        cache_aligned_rows: true,
        page_aligned_data: true,
        ..InfbModelConfig::default()
    };
    let mut writer = InfbStreamWriter::new(cfg);
    let lens = [1usize, 63, 64, 65, 513];
    for &len in &lens {
        writer.plan_u8_tensor(format!("u8.{len}"), len).unwrap();
    }
    writer
        .plan_tensor("u8.2d.unpadded", DType::U8, TensorShape::matrix(2, 64).unwrap(), 1.0)
        .unwrap();
    writer
        .plan_tensor("u8.2d.padded", DType::U8, TensorShape::matrix(2, 13).unwrap(), 1.0)
        .unwrap();
    writer
        .plan_tensor("f32.vec", DType::F32, TensorShape::vector(4).unwrap(), 1.0)
        .unwrap();
    let bad_json = b"{not valid json";
    writer.plan_u8_tensor("bad.json", bad_json.len()).unwrap();

    let mut buf = Vec::new();
    writer.begin_data_section(&mut buf).unwrap();
    for &len in &lens {
        let payload: Vec<u8> = (0..len).map(|i| b'a' + (i % 26) as u8).collect();
        writer.write_u8_tensor(&mut buf, &payload).unwrap();
    }
    let u8_2d_unpadded: Vec<u8> = (0..128u8).collect();
    writer.write_tensor_unpadded_rows(&mut buf, &u8_2d_unpadded).unwrap();
    let u8_2d_padded: Vec<u8> = (0..26u8).collect();
    writer.write_tensor_unpadded_rows(&mut buf, &u8_2d_padded).unwrap();
    writer.write_f32_tensor(&mut buf, &[1.0, 2.0, 3.0, 4.0]).unwrap();
    writer.write_u8_tensor(&mut buf, bad_json).unwrap();
    writer.finish(&mut buf).unwrap();

    let tmp = write_temp_file(&buf);
    let mapped = MappedWeights::open_strict(tmp.path()).unwrap();

    for &len in &lens {
        let name = format!("u8.{len}");
        let expected: Vec<u8> = (0..len).map(|i| b'a' + (i % 26) as u8).collect();
        let slice = mapped.tensor(&name).unwrap();
        assert_eq!(slice.as_bytes().len(), align_up(len, 64).unwrap());
        assert_eq!(slice.as_u8_bytes().unwrap(), expected.as_slice());
        assert_eq!(mapped.metadata_bytes(&name).unwrap(), expected.as_slice());
        assert_eq!(mapped.metadata_json_bytes(&name).unwrap(), expected.as_slice());
    }

    // 2D unpadded U8 succeeds in as_u8_bytes(), rejected by metadata_bytes (rank != 1).
    let s_unpad = mapped.tensor("u8.2d.unpadded").unwrap();
    assert_eq!(s_unpad.as_u8_bytes().unwrap(), u8_2d_unpadded.as_slice());
    assert!(matches!(
        mapped.metadata_bytes("u8.2d.unpadded"),
        Err(InferentError::DimensionMismatch(_))
    ));

    // 2D padded U8 rejected by as_u8_bytes(), accessible via row_packed_bytes.
    let s_pad = mapped.tensor("u8.2d.padded").unwrap();
    assert!(matches!(s_pad.as_u8_bytes(), Err(InferentError::InvalidFormat(_))));
    assert_eq!(s_pad.row_packed_bytes(0).unwrap(), &u8_2d_padded[0..13]);
    assert_eq!(s_pad.row_packed_bytes(1).unwrap(), &u8_2d_padded[13..26]);

    // Missing tensor, non-U8 dtype, and invalid JSON.
    assert!(matches!(
        mapped.metadata_bytes("does.not.exist"),
        Err(InferentError::TensorNotFound(_))
    ));
    assert!(matches!(
        mapped.metadata_bytes("f32.vec"),
        Err(InferentError::DTypeMismatch { .. })
    ));
    assert!(matches!(
        mapped.read_json_metadata::<serde_json::Value>("bad.json"),
        Err(InferentError::InvalidFormat(_))
    ));
}

#[test]
fn gguf_all_20_ggml_types_roundtrip_open_and_dequantize() {
    // Prepare deterministic valid payloads for EVERY ONE of the 20 GgmlType variants.
    let f32_bytes: Vec<u8> = [1.0f32, -2.5, 0.0, 4.25]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let f16_bytes: Vec<u8> = [1.0f32, -0.5, 2.0, 0.25]
        .iter()
        .flat_map(|&v| f32_to_f16(v).to_le_bytes())
        .collect();
    let bf16_bytes: Vec<u8> = [0x3F80u16, 0xBF80, 0x4000, 0x0000]
        .iter()
        .flat_map(|b| b.to_le_bytes())
        .collect();
    let i8_bytes: Vec<u8> = vec![0u8, 1, 255, 127];

    // 2D [2, 5] InferentBit1_58 (cols % 4 != 0 -> 2 bytes/row -> 4 bytes total).
    // Row 0: [+1, -1, 0, +1, -1] => [0b01_00_10_01, 0b00_00_00_10]
    // Row 1: [-1, 0, +1, -1, +1] => [0b10_01_00_10, 0b00_00_00_01]
    let bit158_2d_bytes = vec![0b01_00_10_01u8, 0b00_00_00_10, 0b10_01_00_10, 0b00_00_00_01];

    // 32-element block types: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1
    let mut q4_0 = vec![0u8; 18];
    q4_0[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
    let mut q4_1 = vec![0u8; 20];
    q4_1[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
    q4_1[2..4].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
    let mut q5_0 = vec![0u8; 22];
    q5_0[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
    let mut q5_1 = vec![0u8; 24];
    q5_1[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
    q5_1[2..4].copy_from_slice(&f32_to_f16(-1.0).to_le_bytes());
    let mut q8_0 = vec![0u8; 34];
    q8_0[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
    q8_0[2] = 4; // element 0 = 1.0
    let mut q8_1 = vec![0u8; 36];
    q8_1[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
    q8_1[4] = (-4i8) as u8; // element 0 = -1.0

    // 256-element block types: Q2K, Q3K, Q4K, Q5K, Q6K, Q8K, Tq1_0, Tq2_0
    let q2_k = vec![0u8; 84];
    let q3_k = vec![0u8; 110];
    let q4_k = vec![0u8; 144];
    let q5_k = vec![0u8; 176];
    let q6_k = vec![0u8; 210];
    let mut q8_k = vec![0u8; 292];
    q8_k[0..4].copy_from_slice(&0.5f32.to_le_bytes());
    q8_k[4] = 6; // element 0 = 3.0
    let tq1_0 = vec![0u8; 54];
    let tq2_0 = vec![0x55u8; 66]; // all 0b01 -> 0 ternary weights, scale f16(0x5555)

    // 2D [2, 128] I2_S => 256 / 4 + 32 = 96 bytes (all code 2 => +1 * scale 1.5 = +1.5).
    let mut i2_s = vec![0xAAu8; 96]; // 0b10_10_10_10 -> all +1!
    i2_s[64..68].copy_from_slice(&1.5f32.to_le_bytes());

    let specs = [
        GgufTensorSpec { name: "t.f32", ggml_type: GgmlType::F32, shape: TensorShape::vector(4).unwrap(), data: &f32_bytes },
        GgufTensorSpec { name: "t.f16", ggml_type: GgmlType::F16, shape: TensorShape::vector(4).unwrap(), data: &f16_bytes },
        GgufTensorSpec { name: "t.q4_0", ggml_type: GgmlType::Q4_0, shape: TensorShape::vector(32).unwrap(), data: &q4_0 },
        GgufTensorSpec { name: "t.q4_1", ggml_type: GgmlType::Q4_1, shape: TensorShape::vector(32).unwrap(), data: &q4_1 },
        GgufTensorSpec { name: "t.q5_0", ggml_type: GgmlType::Q5_0, shape: TensorShape::vector(32).unwrap(), data: &q5_0 },
        GgufTensorSpec { name: "t.q5_1", ggml_type: GgmlType::Q5_1, shape: TensorShape::vector(32).unwrap(), data: &q5_1 },
        GgufTensorSpec { name: "t.q8_0", ggml_type: GgmlType::Q8_0, shape: TensorShape::vector(32).unwrap(), data: &q8_0 },
        GgufTensorSpec { name: "t.q8_1", ggml_type: GgmlType::Q8_1, shape: TensorShape::vector(32).unwrap(), data: &q8_1 },
        GgufTensorSpec { name: "t.q2_k", ggml_type: GgmlType::Q2K, shape: TensorShape::vector(256).unwrap(), data: &q2_k },
        GgufTensorSpec { name: "t.q3_k", ggml_type: GgmlType::Q3K, shape: TensorShape::vector(256).unwrap(), data: &q3_k },
        GgufTensorSpec { name: "t.q4_k", ggml_type: GgmlType::Q4K, shape: TensorShape::vector(256).unwrap(), data: &q4_k },
        GgufTensorSpec { name: "t.q5_k", ggml_type: GgmlType::Q5K, shape: TensorShape::vector(256).unwrap(), data: &q5_k },
        GgufTensorSpec { name: "t.q6_k", ggml_type: GgmlType::Q6K, shape: TensorShape::vector(256).unwrap(), data: &q6_k },
        GgufTensorSpec { name: "t.q8_k", ggml_type: GgmlType::Q8K, shape: TensorShape::vector(256).unwrap(), data: &q8_k },
        GgufTensorSpec { name: "t.i8", ggml_type: GgmlType::I8, shape: TensorShape::vector(4).unwrap(), data: &i8_bytes },
        GgufTensorSpec { name: "t.bf16", ggml_type: GgmlType::Bf16, shape: TensorShape::vector(4).unwrap(), data: &bf16_bytes },
        GgufTensorSpec { name: "t.tq1_0", ggml_type: GgmlType::Tq1_0, shape: TensorShape::vector(256).unwrap(), data: &tq1_0 },
        GgufTensorSpec { name: "t.tq2_0", ggml_type: GgmlType::Tq2_0, shape: TensorShape::vector(256).unwrap(), data: &tq2_0 },
        GgufTensorSpec { name: "t.i2_s", ggml_type: GgmlType::I2S, shape: TensorShape::matrix(2, 128).unwrap(), data: &i2_s },
        GgufTensorSpec { name: "t.bit158", ggml_type: GgmlType::InferentBit1_58, shape: TensorShape::matrix(2, 5).unwrap(), data: &bit158_2d_bytes },
    ];
    assert_eq!(specs.len(), 20);

    let cfg = SyntheticGgufConfig {
        version: GGUF_VERSION_3,
        alignment: Some(64),
        architecture: "bitnet-b1.58",
        hidden_dim: Some(128),
        layer_count: Some(2),
        extra_metadata: Vec::new(),
    };
    let gguf_bytes = write_synthetic_gguf(&cfg, &specs).expect("write 20-type gguf");
    let parsed = parse_gguf(&gguf_bytes).expect("parse_gguf 20 types");
    let full = parse_gguf_with_metadata(&gguf_bytes).expect("parse_gguf_with_metadata 20 types");
    assert_eq!(full.parsed, parsed);
    assert_eq!(parsed.gguf_tensors.len(), 20);

    // BF16 MUST map to DType::U8 (never F16); I2_S preserves 2D logical shape and 96B storage length.
    let tmp = write_temp_file(&gguf_bytes);
    let mapped = MappedWeights::open_strict(tmp.path()).expect("open_strict 20-type gguf");
    assert_eq!(mapped.tensor("t.bf16").unwrap().dtype(), DType::U8);
    assert_eq!(mapped.tensor("t.i2_s").unwrap().dtype(), DType::U8);
    assert_eq!(mapped.tensor("t.i2_s").unwrap().byte_len(), 96);
    assert_eq!(
        full.tensor_info("t.i2_s").unwrap().logical_shape,
        TensorShape::matrix(2, 128).unwrap()
    );

    // Dequantize all 20 tensors via dequantize_gguf_tensor_f32.
    for info in &full.parsed.gguf_tensors {
        let n = info.logical_shape.num_elements().unwrap();
        let mut out = vec![0.0f32; n];
        dequantize_gguf_tensor_f32(info, &gguf_bytes, &mut out).unwrap();
        match info.name.as_str() {
            "t.bf16" => assert_eq!(out, vec![1.0, -1.0, 2.0, 0.0]),
            "t.q8_0" => assert_eq!(out[0], 1.0),
            "t.q8_1" => assert_eq!(out[0], -1.0),
            "t.q8_k" => assert_eq!(out[0], 3.0),
            "t.i2_s" => assert!(out.iter().all(|&v| v == 1.5)),
            "t.bit158" => assert_eq!(
                out,
                vec![1.0, -1.0, 0.0, 1.0, -1.0, -1.0, 0.0, 1.0, -1.0, 1.0]
            ),
            _ => {}
        }
    }
}

#[test]
fn gguf_full_metadata_raw_string_non_utf8_and_typed_accessors() {
    let raw_tok = vec![0xFFu8, 0xFE, 0x80];
    let cfg = SyntheticGgufConfig {
        version: GGUF_VERSION_3,
        alignment: Some(64),
        architecture: "qwen3",
        hidden_dim: Some(1024),
        layer_count: Some(28),
        extra_metadata: vec![
            ("qwen3.attention.head_count".into(), GgufMetaValue::Uint32(16)),
            ("qwen3.attention.head_count_kv".into(), GgufMetaValue::Uint32(8)),
            ("qwen3.rope.freq_base".into(), GgufMetaValue::Float32(1_000_000.0)),
            ("tokenizer.ggml.model".into(), GgufMetaValue::String("gpt2".into())),
            ("tokenizer.ggml.add_bos_token".into(), GgufMetaValue::Bool(false)),
            (
                "tokenizer.ggml.tokens".into(),
                GgufMetaValue::Array {
                    elem_type: GGUF_TYPE_STRING,
                    elements: vec![
                        GgufMetaValue::String("hello".into()),
                        GgufMetaValue::RawString(raw_tok.clone()),
                    ],
                },
            ),
            (
                "tokenizer.ggml.scores".into(),
                GgufMetaValue::Array {
                    elem_type: GGUF_TYPE_FLOAT32,
                    elements: vec![GgufMetaValue::Float32(-1.5), GgufMetaValue::Float32(-2.25)],
                },
            ),
            (
                "tokenizer.ggml.token_type".into(),
                GgufMetaValue::Array {
                    elem_type: GGUF_TYPE_INT32,
                    elements: vec![GgufMetaValue::Int32(1), GgufMetaValue::Int32(6)],
                },
            ),
            ("raw.single".into(), GgufMetaValue::RawString(vec![0xC3, 0x28])),
        ],
    };

    let bytes = write_synthetic_gguf(&cfg, &[]).unwrap();
    // Both parse_gguf and parse_gguf_with_metadata MUST accept non-UTF-8 token byte strings!
    let p_basic = parse_gguf(&bytes).expect("parse_gguf must tolerate non-UTF-8 value strings");
    let full = parse_gguf_with_metadata(&bytes).expect("parse_gguf_with_metadata");
    assert_eq!(full.parsed, p_basic);

    assert_eq!(full.get_str("general.architecture"), Some("qwen3"));
    assert_eq!(full.get_arch_usize("embedding_length"), Some(1024));
    assert_eq!(full.get_arch_u64("attention.head_count"), Some(16));
    assert_eq!(full.get_arch_usize("attention.head_count_kv"), Some(8));
    assert_eq!(full.get_arch_f32("rope.freq_base"), Some(1_000_000.0));
    assert_eq!(full.get_bool("tokenizer.ggml.add_bos_token"), Some(false));

    let tokens_val = full.get("tokenizer.ggml.tokens").unwrap();
    assert_eq!(
        tokens_val.as_raw_string_array().unwrap(),
        vec![b"hello".to_vec(), raw_tok]
    );
    let lossy = tokens_val.as_string_array_lossy().unwrap();
    assert_eq!(lossy[0], "hello");
    assert!(lossy[1].contains('\u{FFFD}'));

    assert_eq!(
        full.get("tokenizer.ggml.scores").unwrap().as_f32_array(),
        Some(vec![-1.5, -2.25])
    );
    assert_eq!(
        full.get("tokenizer.ggml.token_type").unwrap().as_i32_array(),
        Some(vec![1, 6])
    );
    assert_eq!(
        full.get("tokenizer.ggml.token_type").unwrap().as_u32_array(),
        Some(vec![1, 6])
    );
    assert_eq!(
        full.get("raw.single").unwrap().as_bytes(),
        Some(&[0xC3u8, 0x28][..])
    );
    assert_eq!(full.get("raw.single").unwrap().as_str(), None);
}

#[test]
fn gguf_hostile_limits_nesting_depth_and_dos_precedence() {
    // 1. Nested array exceeding MAX_GGUF_ARRAY_DEPTH rejected in both parsers.
    let mut nested = GgufMetaValue::Array {
        elem_type: GGUF_TYPE_UINT32,
        elements: vec![GgufMetaValue::Uint32(1)],
    };
    for _ in 0..=MAX_GGUF_ARRAY_DEPTH {
        nested = GgufMetaValue::Array {
            elem_type: GGUF_TYPE_ARRAY,
            elements: vec![nested],
        };
    }
    let cfg = SyntheticGgufConfig {
        extra_metadata: vec![("deep".into(), nested)],
        ..SyntheticGgufConfig::default()
    };
    let deep_bytes = write_synthetic_gguf(&cfg, &[]).unwrap();
    assert!(matches!(
        parse_gguf(&deep_bytes),
        Err(InferentError::InvalidFormat(_))
    ));
    assert!(matches!(
        parse_gguf_with_metadata(&deep_bytes),
        Err(InferentError::InvalidFormat(_))
    ));

    // 2. Tiny DoS headers still return OutOfBounds (precedence before MAX_GGUF_*).
    let mut dos_kv = vec![0u8; 32];
    dos_kv[0..4].copy_from_slice(b"GGUF");
    dos_kv[4..8].copy_from_slice(&GGUF_VERSION_3.to_le_bytes());
    dos_kv[8..16].copy_from_slice(&0u64.to_le_bytes());
    dos_kv[16..24].copy_from_slice(&((MAX_GGUF_KV_COUNT as u64) + 1).to_le_bytes());
    assert!(matches!(
        parse_gguf_with_metadata(&dos_kv),
        Err(InferentError::OutOfBounds { .. })
    ));

    // 3. Buffer large enough to pass remaining/12 check, exceeding MAX_GGUF_KV_COUNT -> InvalidFormat.
    let kv_over = MAX_GGUF_KV_COUNT + 1;
    let mut big_kv = vec![0u8; 24 + kv_over * 12];
    big_kv[0..4].copy_from_slice(b"GGUF");
    big_kv[4..8].copy_from_slice(&GGUF_VERSION_3.to_le_bytes());
    big_kv[8..16].copy_from_slice(&0u64.to_le_bytes());
    big_kv[16..24].copy_from_slice(&(kv_over as u64).to_le_bytes());
    assert!(matches!(
        parse_gguf(&big_kv),
        Err(InferentError::InvalidFormat(_))
    ));
    assert!(matches!(
        parse_gguf_with_metadata(&big_kv),
        Err(InferentError::InvalidFormat(_))
    ));

    // 4. Array length > MAX_GGUF_ARRAY_LEN in a sufficiently large buffer -> InvalidFormat.
    let arr_over = MAX_GGUF_ARRAY_LEN + 1;
    let mut big_arr = Vec::with_capacity(64 + arr_over);
    big_arr.extend_from_slice(b"GGUF");
    big_arr.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
    big_arr.extend_from_slice(&0u64.to_le_bytes());
    big_arr.extend_from_slice(&1u64.to_le_bytes());
    big_arr.extend_from_slice(&1u64.to_le_bytes());
    big_arr.extend_from_slice(b"a");
    big_arr.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
    big_arr.extend_from_slice(&0u32.to_le_bytes()); // GGUF_TYPE_UINT8 (1 byte/elem)
    big_arr.extend_from_slice(&(arr_over as u64).to_le_bytes());
    big_arr.resize(big_arr.len() + arr_over, 0);
    assert!(matches!(
        parse_gguf(&big_arr),
        Err(InferentError::InvalidFormat(_))
    ));
    assert!(matches!(
        parse_gguf_with_metadata(&big_arr),
        Err(InferentError::InvalidFormat(_))
    ));

    // 5. String length > MAX_GGUF_STRING_LEN in a sufficiently large buffer -> InvalidFormat.
    let str_over = MAX_GGUF_STRING_LEN + 1;
    let mut big_str = Vec::with_capacity(64 + str_over);
    big_str.extend_from_slice(b"GGUF");
    big_str.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
    big_str.extend_from_slice(&0u64.to_le_bytes());
    big_str.extend_from_slice(&1u64.to_le_bytes());
    big_str.extend_from_slice(&1u64.to_le_bytes());
    big_str.extend_from_slice(b"s");
    big_str.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
    big_str.extend_from_slice(&(str_over as u64).to_le_bytes());
    big_str.resize(big_str.len() + str_over, b'x');
    assert!(matches!(
        parse_gguf(&big_str),
        Err(InferentError::InvalidFormat(_))
    ));
    assert!(matches!(
        parse_gguf_with_metadata(&big_str),
        Err(InferentError::InvalidFormat(_))
    ));

    // 6. Cumulative array elements > MAX_GGUF_TOTAL_ARRAY_ELEMENTS across 3 arrays
    //    (each below MAX_GGUF_ARRAY_LEN) -> InvalidFormat in parse_gguf_with_metadata.
    let each_len = (MAX_GGUF_TOTAL_ARRAY_ELEMENTS / 3) + 1;
    assert!(each_len <= MAX_GGUF_ARRAY_LEN);
    assert!(each_len * 3 > MAX_GGUF_TOTAL_ARRAY_ELEMENTS);
    let mut cum_arr = Vec::with_capacity(128 + each_len * 3);
    cum_arr.extend_from_slice(b"GGUF");
    cum_arr.extend_from_slice(&GGUF_VERSION_3.to_le_bytes());
    cum_arr.extend_from_slice(&0u64.to_le_bytes());
    cum_arr.extend_from_slice(&3u64.to_le_bytes());
    for key in ["a", "b", "c"] {
        cum_arr.extend_from_slice(&(key.len() as u64).to_le_bytes());
        cum_arr.extend_from_slice(key.as_bytes());
        cum_arr.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
        cum_arr.extend_from_slice(&0u32.to_le_bytes()); // GGUF_TYPE_UINT8
        cum_arr.extend_from_slice(&(each_len as u64).to_le_bytes());
        cum_arr.resize(cum_arr.len() + each_len, 0);
    }
    assert!(matches!(
        parse_gguf_with_metadata(&cum_arr),
        Err(InferentError::InvalidFormat(_))
    ));
}

