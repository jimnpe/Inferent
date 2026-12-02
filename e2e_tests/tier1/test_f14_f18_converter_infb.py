"""Tier 1 isolated feature tests for F14-F18 (GGUF multi-quant parser, dequantizer, 1.58-bit quantization, streaming INF1 writer, progress/analytics)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from helpers.binary import (
    INFB_FLAG_CACHE_ALIGNED_ROWS,
    INFB_FLAG_PAGE_ALIGNED_DATA,
    DType,
    parse_infb_header,
    parse_inspect_output,
    read_infb_metadata_json,
    run_cli,
)
from helpers.gguf_builder import (
    GgmlType,
    build_llama_gguf,
    build_minimal_valid_gguf,
    build_mixed_quant_gguf,
    build_qwen2_gguf,
    build_qwen3_gguf,
)
from helpers.studio_server import StudioServer


def _extract_ternary_counts(report: dict[str, Any]) -> tuple[int, int, int]:
    """Extract (neg_one, zero, pos_one) counts from a conversion JSON report."""
    counts = report.get("ternary_counts") or report.get("counts") or report
    neg = int(counts.get("neg_one", counts.get("neg1", 0)))
    zero = int(counts.get("zero", counts.get("zeros", 0)))
    pos = int(counts.get("pos_one", counts.get("pos1", 0)))
    return (neg, zero, pos)


def _job_succeeded(job: dict[str, Any]) -> bool:
    st = str(job.get("status", job.get("state", ""))).lower()
    return st in {"completed", "succeeded", "ready", "done"}


# ===========================================================================
# F14: Full GGUF v2/v3 Metadata & Multi-Quant Parser
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f14
class TestF14GgufMetadataAndMultiQuantParser:
    @pytest.mark.baseline
    def test_f14_baseline_inspect_synthetic_gguf_v3_strict(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf_path = build_minimal_valid_gguf(tmp_path / "m.gguf", alignment=64, layers=2, dim=64)
        res = run_cli(["inspect", "--strict", gguf_path], bin_path=inferent_bin).assert_ok(
            "inspect --strict synthetic GGUF"
        )
        parsed = parse_inspect_output(res.stdout)
        assert parsed["format"] == "GGUF"
        assert parsed["version"] == 3
        assert parsed["alignment"]["all_tensors_64B"] is True
        names = {t["name"] for t in parsed["tensors"]}
        assert {
            "layers.0.bitlinear.weight",
            "layers.1.bitlinear.weight",
            "norm.f32.weight",
            "proj.q8_0.weight",
        }.issubset(names)

    @pytest.mark.baseline
    def test_f14_baseline_init_weights_gguf_roundtrip_inspect(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf_path = tmp_path / "weights.gguf"
        run_cli(
            [
                "init-weights",
                "--out",
                gguf_path,
                "--layers",
                "2",
                "--dim",
                "128",
                "--format",
                "gguf",
                "--seed",
                "42",
            ],
            bin_path=inferent_bin,
        ).assert_ok("init-weights gguf")

        res = run_cli(["inspect", "--strict", gguf_path], bin_path=inferent_bin).assert_ok(
            "inspect --strict init-weights gguf"
        )
        parsed = parse_inspect_output(res.stdout)
        by_name = {t["name"]: t for t in parsed["tensors"]}
        assert by_name["layers.0.bitlinear.weight"]["shape"] == [128, 128]
        assert by_name["layers.1.bitlinear.weight"]["shape"] == [128, 128]
        assert by_name["layers.0.bitlinear.weight"]["dtype"] == "Bit1_58"

    def test_f14_parses_mixed_quant_ggml_types_q5_0_q4_1_q4_k_q6_k_bf16(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        mixed = build_mixed_quant_gguf(tmp_path / "mixed.gguf")
        res = run_cli(["inspect", mixed], bin_path=inferent_bin).assert_ok(
            "inspect mixed-quant GGUF"
        )
        parsed = parse_inspect_output(res.stdout)
        assert parsed["format"] == "GGUF"
        assert len(parsed["tensors"]) >= 16

    def test_f14_preserves_full_llama_arch_and_tokenizer_metadata_on_convert(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(
            tmp_path / "llama.gguf",
            layers=2,
            dim=64,
            intermediate_dim=128,
            num_heads=4,
            num_kv_heads=2,
            vocab_size=256,
        )
        infb_path = tmp_path / "llama.infb"
        run_cli(["convert", gguf, "--out", infb_path], bin_path=inferent_bin).assert_ok()

        arch = read_infb_metadata_json(infb_path, "__inferent.arch.json")
        assert arch["architecture"] == "llama"
        assert arch["num_layers"] == 2
        assert arch["hidden_dim"] == 64
        assert arch["intermediate_dim"] == 128
        assert arch["num_heads"] == 4
        assert arch["num_kv_heads"] == 2
        assert arch["vocab_size"] == 256

        tok = read_infb_metadata_json(infb_path, "__inferent.tokenizer.json")
        assert len(tok["tokens"]) == 256
        assert tok.get("bos_token_id") is not None
        assert tok.get("eos_token_id") is not None
        assert tok.get("chat_template")

    def test_f14_parses_qwen2_and_qwen3_architecture_metadata(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        q2_gguf = build_qwen2_gguf(tmp_path / "qwen2.gguf")
        q2_infb = tmp_path / "qwen2.infb"
        run_cli(["convert", q2_gguf, "--out", q2_infb], bin_path=inferent_bin).assert_ok()
        q2_arch = read_infb_metadata_json(q2_infb, "__inferent.arch.json")
        assert q2_arch["architecture"] == "qwen2"
        assert q2_arch["has_qkv_bias"] is True

        q3_gguf = build_qwen3_gguf(tmp_path / "qwen3.gguf", head_dim=32)
        q3_infb = tmp_path / "qwen3.infb"
        run_cli(["convert", q3_gguf, "--out", q3_infb], bin_path=inferent_bin).assert_ok()
        q3_arch = read_infb_metadata_json(q3_infb, "__inferent.arch.json")
        assert q3_arch["architecture"] == "qwen3"
        assert q3_arch["head_dim"] == 32
        assert q3_arch["has_qk_norm"] is True
        assert q3_arch["tied_embeddings"] is True


# ===========================================================================
# F15: Genuine GGML Block Dequantizer (f32)
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f15
class TestF15GgmlBlockDequantizer:
    def test_f15_dequantizes_q8_0_weights_with_high_fidelity_snr(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(tmp_path / "q8.gguf", weight_type=GgmlType.Q8_0)
        infb = tmp_path / "q8.infb"
        res = run_cli(["convert", gguf, "--out", infb, "--json"], bin_path=inferent_bin).assert_ok()
        report = res.json()
        cos = float(report.get("mean_cosine_similarity", report.get("cosine_similarity", 0.0)))
        snr = float(report.get("mean_snr_db", report.get("snr_db", 0.0)))
        assert math.isfinite(cos) and cos > 0.5, f"Expected authentic cosine > 0.5, got {cos}"
        assert math.isfinite(snr)

    def test_f15_dequantizes_q4_0_and_q4_1_blocks_cleanly(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        for gtype, tag in ((GgmlType.Q4_0, "q4_0"), (GgmlType.Q4_1, "q4_1")):
            gguf = build_llama_gguf(tmp_path / f"{tag}.gguf", weight_type=gtype)
            infb = tmp_path / f"{tag}.infb"
            res = run_cli(["convert", gguf, "--out", infb, "--json"], bin_path=inferent_bin).assert_ok(tag)
            report = res.json()
            neg, zero, pos = _extract_ternary_counts(report)
            assert neg > 0 and pos > 0, f"{tag} produced degenerate ternary counts: {(neg, zero, pos)}"
            rmse = float(report.get("rmse", report.get("mean_rmse", 0.0)))
            assert math.isfinite(rmse) and rmse >= 0.0
            parse_infb_header(infb, validate_strict=True)

    def test_f15_dequantizes_q5_0_blocks_cleanly(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(tmp_path / "q5_0.gguf", weight_type=GgmlType.Q5_0)
        infb = tmp_path / "q5_0.infb"
        res = run_cli(["convert", gguf, "--out", infb, "--json"], bin_path=inferent_bin).assert_ok()
        report = res.json()
        neg, _zero, pos = _extract_ternary_counts(report)
        assert neg > 0 and pos > 0
        cos = float(report.get("mean_cosine_similarity", report.get("cosine_similarity", 0.0)))
        assert math.isfinite(cos) and cos > 0.4
        run_cli(["inspect", "--strict", infb], bin_path=inferent_bin).assert_ok()

    def test_f15_dequantizes_k_quants_q4_k_and_q6_k_cleanly(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf = build_mixed_quant_gguf(
            tmp_path / "kquants.gguf",
            dim=256,
            intermediate_dim=512,
            layers=1,
            tensor_types=(GgmlType.Q4_K, GgmlType.Q6_K),
        )
        infb = tmp_path / "kquants.infb"
        res = run_cli(["convert", gguf, "--out", infb, "--json"], bin_path=inferent_bin).assert_ok()
        report = res.json()
        neg, _zero, pos = _extract_ternary_counts(report)
        assert neg > 0 and pos > 0
        run_cli(["inspect", "--strict", infb], bin_path=inferent_bin).assert_ok()

    def test_f15_dequantizes_f16_bf16_and_f32_cleanly(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        for gtype, tag in (
            (GgmlType.F16, "f16"),
            (GgmlType.BF16, "bf16"),
            (GgmlType.F32, "f32"),
        ):
            gguf = build_llama_gguf(tmp_path / f"{tag}.gguf", layers=1, dim=64, weight_type=gtype)
            infb_path = tmp_path / f"{tag}.infb"
            run_cli(["convert", gguf, "--out", infb_path], bin_path=inferent_bin).assert_ok(tag)
            infb = parse_infb_header(infb_path, validate_strict=True)
            scale_entry = infb.tensors["blk.0.attn_q.row_scales"]
            assert scale_entry.dtype is DType.F32
            raw_scales = infb.read_tensor_bytes("blk.0.attn_q.row_scales")
            import struct

            n_rows = scale_entry.dims[0]
            scales = struct.unpack(f"<{n_rows}f", raw_scales[: n_rows * 4])
            assert all(math.isfinite(s) and s > 0.0 for s in scales)


# ===========================================================================
# F16: Absmean 1.58-Bit Ternary Quantization & Selective Tensor Policy
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f16
class TestF16AbsmeanTernaryQuantizationPolicy:
    def test_f16_default_policy_quantizes_linears_and_keeps_embd_f16_norms_f32(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(tmp_path / "policy.gguf", layers=2, dim=64)
        infb_path = tmp_path / "policy.infb"
        run_cli(["convert", gguf, "--out", infb_path], bin_path=inferent_bin).assert_ok()

        infb = parse_infb_header(infb_path, validate_strict=True)
        assert infb.tensors["token_embd.weight"].dtype is DType.F16
        assert infb.tensors["output_norm.weight"].dtype is DType.F32
        for i in range(2):
            assert infb.tensors[f"blk.{i}.attn_norm.weight"].dtype is DType.F32
            assert infb.tensors[f"blk.{i}.ffn_norm.weight"].dtype is DType.F32
            for proj in (
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_output",
                "ffn_gate",
                "ffn_up",
                "ffn_down",
            ):
                w_entry = infb.tensors[f"blk.{i}.{proj}.weight"]
                s_entry = infb.tensors[f"blk.{i}.{proj}.row_scales"]
                assert w_entry.dtype is DType.Bit1_58
                assert s_entry.dtype is DType.F32
                assert s_entry.rank == 1 and s_entry.dims[0] == w_entry.rows

    def test_f16_quantize_embeddings_flag_packs_token_embd_to_bit1_58(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(tmp_path / "embd.gguf", layers=1, dim=64, vocab_size=512)
        default_infb = tmp_path / "default.infb"
        quant_infb = tmp_path / "quant_embd.infb"
        run_cli(["convert", gguf, "--out", default_infb], bin_path=inferent_bin).assert_ok()
        run_cli(
            ["convert", gguf, "--out", quant_infb, "--quantize-embeddings"],
            bin_path=inferent_bin,
        ).assert_ok()

        infb = parse_infb_header(quant_infb, validate_strict=True)
        assert infb.tensors["token_embd.weight"].dtype is DType.Bit1_58
        assert infb.tensors["token_embd.row_scales"].dtype is DType.F32
        assert quant_infb.stat().st_size < default_infb.stat().st_size

    def test_f16_quantize_lm_head_flag_packs_output_weight_to_bit1_58(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(tmp_path / "untied.gguf", layers=1, dim=64, tied_embeddings=False)
        infb_path = tmp_path / "quant_lm.infb"
        run_cli(
            ["convert", gguf, "--out", infb_path, "--quantize-lm-head"],
            bin_path=inferent_bin,
        ).assert_ok()

        infb = parse_infb_header(infb_path, validate_strict=True)
        assert infb.tensors["output.weight"].dtype is DType.Bit1_58
        assert infb.tensors["output.row_scales"].dtype is DType.F32

    def test_f16_qwen2_biases_and_qwen3_qk_norms_preserved_as_f32(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        q2_gguf = build_qwen2_gguf(tmp_path / "q2.gguf", layers=2, dim=64)
        q2_infb_path = tmp_path / "q2.infb"
        run_cli(["convert", q2_gguf, "--out", q2_infb_path], bin_path=inferent_bin).assert_ok()
        q2_infb = parse_infb_header(q2_infb_path, validate_strict=True)
        for i in range(2):
            for b in ("attn_q.bias", "attn_k.bias", "attn_v.bias"):
                assert q2_infb.tensors[f"blk.{i}.{b}"].dtype is DType.F32

        q3_gguf = build_qwen3_gguf(tmp_path / "q3.gguf", layers=2, dim=64, head_dim=32)
        q3_infb_path = tmp_path / "q3.infb"
        run_cli(["convert", q3_gguf, "--out", q3_infb_path], bin_path=inferent_bin).assert_ok()
        q3_infb = parse_infb_header(q3_infb_path, validate_strict=True)
        for i in range(2):
            assert q3_infb.tensors[f"blk.{i}.attn_q_norm.weight"].dtype is DType.F32
            assert q3_infb.tensors[f"blk.{i}.attn_k_norm.weight"].dtype is DType.F32

    def test_f16_packed_bit1_58_payload_uses_only_valid_2bit_ternary_codes(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(tmp_path / "codes.gguf", layers=1, dim=64)
        infb_path = tmp_path / "codes.infb"
        run_cli(["convert", gguf, "--out", infb_path], bin_path=inferent_bin).assert_ok()

        infb = parse_infb_header(infb_path, validate_strict=True)
        entry = infb.tensors["blk.0.attn_q.weight"]
        raw = infb.read_tensor_bytes("blk.0.attn_q.weight")
        counts = {0: 0, 1: 0, 2: 0}
        for r in range(entry.rows):
            row_off = r * entry.row_stride_bytes
            for c in range(entry.cols):
                code = (raw[row_off + c // 4] >> ((c % 4) * 2)) & 0x03
                assert code != 3, f"Reserved 0b11 ternary code found at row={r}, col={c}"
                counts[code] += 1
        assert counts[0] > 0 and counts[1] > 0 and counts[2] > 0, (
            f"Expected all three ternary states {{-1, 0, +1}} present, got {counts}"
        )


# ===========================================================================
# F17: Streaming INF1 v1 Writer with Embedded Metadata
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f17
class TestF17StreamingInf1WriterAndMetadata:
    @pytest.mark.baseline
    def test_f17_baseline_init_weights_infb_strict_binary_layout(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        out_infb = tmp_path / "base.infb"
        run_cli(
            [
                "init-weights",
                "--out",
                out_infb,
                "--layers",
                "3",
                "--dim",
                "128",
                "--format",
                "infb",
                "--page-aligned",
            ],
            bin_path=inferent_bin,
        ).assert_ok("init-weights infb")

        infb = parse_infb_header(out_infb, validate_strict=True)
        assert infb.header.magic == b"INF1"
        assert infb.header.version == 1
        assert infb.header.flags == (INFB_FLAG_CACHE_ALIGNED_ROWS | INFB_FLAG_PAGE_ALIGNED_DATA)
        assert infb.header.reserved == b"\x00" * 16
        assert infb.header.data_section_offset % 4096 == 0
        assert infb.header.tensor_count == 3
        assert infb.header.total_file_size == out_infb.stat().st_size
        for entry in infb.tensor_list:
            assert entry.data_offset % 64 == 0
            assert entry.row_stride_bytes % 64 == 0

        res = run_cli(["inspect", "--strict", out_infb], bin_path=inferent_bin).assert_ok()
        parsed = parse_inspect_output(res.stdout)
        assert parsed["alignment"]["all_tensors_64B"] is True
        assert parsed["alignment"]["all_rows_64B"] is True

    def test_f17_converted_infb_passes_strict_header_alignment_and_inspect(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(tmp_path / "align32.gguf", layers=2, dim=64, alignment=32)
        infb_path = tmp_path / "align_strict.infb"
        run_cli(["convert", gguf, "--out", infb_path], bin_path=inferent_bin).assert_ok()

        infb = parse_infb_header(infb_path, validate_strict=True)
        assert infb.header.flags == (INFB_FLAG_CACHE_ALIGNED_ROWS | INFB_FLAG_PAGE_ALIGNED_DATA)
        assert infb.header.reserved == b"\x00" * 16
        assert infb.header.data_section_offset % 4096 == 0
        for entry in infb.tensor_list:
            assert entry.data_offset % 64 == 0
            assert entry.row_stride_bytes % 64 == 0

        res = run_cli(["inspect", "--strict", infb_path], bin_path=inferent_bin).assert_ok()
        parsed = parse_inspect_output(res.stdout)
        assert parsed["alignment"]["all_tensors_64B"] is True
        assert parsed["alignment"]["all_rows_64B"] is True

    def test_f17_embeds_all_three_reserved_metadata_json_tensors(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(tmp_path / "meta.gguf", layers=1, dim=64)
        infb_path = tmp_path / "meta.infb"
        run_cli(["convert", gguf, "--out", infb_path], bin_path=inferent_bin).assert_ok()

        infb = parse_infb_header(infb_path, validate_strict=True)
        for name in (
            "__inferent.arch.json",
            "__inferent.tokenizer.json",
            "__inferent.conversion.json",
        ):
            assert name in infb.tensors, f"Missing reserved metadata tensor {name!r}"
            assert infb.tensors[name].dtype is DType.U8
            assert infb.tensors[name].rank == 1
            decoded = infb.read_metadata_json(name)
            assert isinstance(decoded, dict) and len(decoded) > 0

    def test_f17_header_stores_custom_lif_beta_and_threshold(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(tmp_path / "lif.gguf", layers=1, dim=64)
        infb_path = tmp_path / "lif.infb"
        run_cli(
            [
                "convert",
                gguf,
                "--out",
                infb_path,
                "--lif-beta",
                "0.91",
                "--lif-threshold",
                "0.42",
            ],
            bin_path=inferent_bin,
        ).assert_ok()

        infb = parse_infb_header(infb_path, validate_strict=True)
        assert infb.header.lif_beta == pytest.approx(0.91, abs=1e-5)
        assert infb.header.lif_threshold == pytest.approx(0.42, abs=1e-5)

    def test_f17_atomic_write_leaves_no_tmp_file_after_success(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        out_dir = tmp_path / "atomic_out"
        out_dir.mkdir()
        gguf = build_llama_gguf(tmp_path / "atomic.gguf", layers=1, dim=64)
        infb_path = out_dir / "clean.infb"
        run_cli(["convert", gguf, "--out", infb_path], bin_path=inferent_bin).assert_ok()

        assert infb_path.is_file()
        leftovers = list(out_dir.glob("*.tmp")) + list(out_dir.glob("*.infb.tmp"))
        assert leftovers == [], f"Leftover temp files found after conversion: {leftovers}"


# ===========================================================================
# F18: Live Per-Tensor Conversion Progress, Analytics, Cancel & CLI/GUI Parity
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f18
class TestF18ConversionProgressAnalyticsCancelParity:
    def test_f18_cli_convert_json_emits_authentic_analytics_report(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(tmp_path / "stats.gguf", layers=2, dim=64)
        infb_path = tmp_path / "stats.infb"
        res = run_cli(
            ["convert", gguf, "--out", infb_path, "--json"], bin_path=inferent_bin
        ).assert_ok()
        report = res.json()
        src_b = int(report.get("source_bytes", report.get("source_size_bytes", 0)))
        out_b = int(report.get("output_bytes", report.get("infb_size_bytes", 0)))
        assert src_b == gguf.stat().st_size
        assert out_b == infb_path.stat().st_size
        assert float(report["compression_ratio"]) > 0.0
        neg, zero, pos = _extract_ternary_counts(report)
        assert neg > 0 and zero > 0 and pos > 0
        sparsity = float(report.get("sparsity", report.get("weight_sparsity", 0.0)))
        assert 0.0 < sparsity < 1.0
        assert math.isfinite(float(report.get("rmse", report.get("mean_rmse", 0.0))))
        assert math.isfinite(float(report.get("mean_cosine_similarity", report.get("cosine_similarity", 0.0))))
        assert math.isfinite(float(report.get("mean_snr_db", report.get("snr_db", 0.0))))

    def test_f18_api_convert_streams_per_tensor_sse_progress(
        self, studio_server: StudioServer, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(tmp_path / "sse_conv.gguf", layers=2, dim=64)
        imp = studio_server.upload_raw("/api/models/import", gguf.read_bytes(), filename="sse_conv.gguf")
        assert imp.status == 201
        source_id = imp.json().get("model", imp.json())["id"]

        conv_resp = studio_server.post("/api/models/convert", {"source_id": source_id})
        assert conv_resp.status == 202
        job_id = conv_resp.json()["job_id"]
        final_job, events = studio_server.wait_for_job(job_id, timeout=60.0)
        assert _job_succeeded(final_job), f"API conversion failed: {final_job}"
        assert len(events) >= 2, f"Expected multiple per-tensor SSE progress events, got {len(events)}"

    def test_f18_api_convert_delete_source_option_cleans_gguf(
        self, studio_server: StudioServer, models_dir: Path, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(tmp_path / "del_src.gguf", layers=1, dim=64)
        imp = studio_server.upload_raw("/api/models/import", gguf.read_bytes(), filename="del_src.gguf")
        assert imp.status == 201
        source_id = imp.json().get("model", imp.json())["id"]

        conv_resp = studio_server.post(
            "/api/models/convert", {"source_id": source_id, "delete_source": True}
        )
        assert conv_resp.status == 202
        final_job, _ = studio_server.wait_for_job(conv_resp.json()["job_id"], timeout=60.0)
        assert _job_succeeded(final_job)
        assert not (models_dir / "del_src.gguf").exists()
        infbs = list(models_dir.glob("*.infb"))
        assert len(infbs) == 1
        parse_infb_header(infbs[0], validate_strict=True)

    def test_f18_cli_and_api_convert_produce_parity_infb_structure(
        self, inferent_bin: Path, studio_server: StudioServer, models_dir: Path, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(tmp_path / "parity.gguf", layers=1, dim=64)
        cli_infb_path = tmp_path / "parity_cli.infb"
        run_cli(
            [
                "convert",
                gguf,
                "--out",
                cli_infb_path,
                "--lif-beta",
                "0.85",
                "--lif-threshold",
                "0.5",
            ],
            bin_path=inferent_bin,
        ).assert_ok()

        imp = studio_server.upload_raw("/api/models/import", gguf.read_bytes(), filename="parity.gguf")
        assert imp.status == 201
        source_id = imp.json().get("model", imp.json())["id"]
        conv_resp = studio_server.post(
            "/api/models/convert",
            {
                "source_id": source_id,
                "output_name": "parity_api.infb",
                "lif_beta": 0.85,
                "lif_threshold": 0.5,
            },
        )
        assert conv_resp.status == 202
        final_job, _ = studio_server.wait_for_job(conv_resp.json()["job_id"], timeout=60.0)
        assert _job_succeeded(final_job)

        api_infb_path = models_dir / "parity_api.infb"
        if not api_infb_path.exists():
            api_infb_path = next(models_dir.glob("*.infb"))

        cli_infb = parse_infb_header(cli_infb_path, validate_strict=True)
        api_infb = parse_infb_header(api_infb_path, validate_strict=True)
        assert set(cli_infb.tensors.keys()) == set(api_infb.tensors.keys())
        for tname, cli_t in cli_infb.tensors.items():
            api_t = api_infb.tensors[tname]
            assert cli_t.dtype == api_t.dtype
            if not tname.startswith("__inferent."):
                assert cli_t.dims == api_t.dims

        assert cli_infb.read_metadata_json("__inferent.arch.json") == api_infb.read_metadata_json(
            "__inferent.arch.json"
        )
        assert _extract_ternary_counts(
            cli_infb.read_metadata_json("__inferent.conversion.json")
        ) == _extract_ternary_counts(api_infb.read_metadata_json("__inferent.conversion.json"))

    def test_f18_api_convert_job_visible_in_jobs_listing_and_detail(
        self, studio_server: StudioServer, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(tmp_path / "joblist.gguf", layers=1, dim=64)
        imp = studio_server.upload_raw("/api/models/import", gguf.read_bytes(), filename="joblist.gguf")
        assert imp.status == 201
        source_id = imp.json().get("model", imp.json())["id"]

        conv_resp = studio_server.post("/api/models/convert", {"source_id": source_id})
        assert conv_resp.status == 202
        job_id = conv_resp.json()["job_id"]
        final_job, _ = studio_server.wait_for_job(job_id, timeout=60.0)
        assert _job_succeeded(final_job)

        list_resp = studio_server.get("/api/jobs")
        assert list_resp.status == 200
        jobs_raw = list_resp.json()
        jobs = jobs_raw if isinstance(jobs_raw, list) else jobs_raw.get("jobs", [])
        assert any(str(j.get("id", j.get("job_id"))) == str(job_id) for j in jobs)

        detail_resp = studio_server.get(f"/api/jobs/{job_id}")
        assert detail_resp.status == 200
        detail = detail_resp.json()
        assert str(detail.get("id", detail.get("job_id"))) == str(job_id)
        assert _job_succeeded(detail)
