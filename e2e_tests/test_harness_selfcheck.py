"""Self-verification test suite for all 7 E2E harness helper modules & baseline binary.

Every test in this module MUST pass 100% immediately against the prebuilt
`/home/antigravity/inferent/target/release/inferent` binary and local Chromium 159.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import struct
import urllib.request
from pathlib import Path

import pytest

from helpers.artifact_validator import (
    ALLOWED_EXTERNAL_SCRIPT_URL,
    validate_artifact_playwright,
    validate_artifact_static,
)
from helpers.binary import (
    INFB_FLAG_CACHE_ALIGNED_ROWS,
    INFB_FLAG_PAGE_ALIGNED_DATA,
    INFB_HEADER_SIZE,
    INFB_MAGIC,
    INFB_TENSOR_ENTRY_SIZE,
    INFB_VERSION,
    DType,
    find_inferent_bin,
    parse_infb_header,
    parse_info_output,
    parse_inspect_output,
    read_infb_metadata_json,
    run_cli,
    sha256_file,
)
from helpers.browser import VIEWPORTS, TrackedPage
from helpers.chromebook_sandbox import ChromebookSandbox
from helpers.gguf_builder import (
    GgmlType,
    align_up,
    build_hostile_gguf,
    build_llama_gguf,
    build_minimal_valid_gguf,
    build_mixed_quant_gguf,
    build_qwen2_gguf,
    build_qwen3_gguf,
    dequantize_tensor,
    encode_tensor,
)
from helpers.mock_hf_server import HfRepoFile, MockHfServer
from helpers.studio_server import StudioServer, parse_sse_lines

pytestmark = pytest.mark.selfcheck


def _build_synthetic_infb_with_metadata(path: Path, meta_obj: dict[str, object]) -> Path:
    """Pack a spec-compliant INF1 v1 file with 64B-padded 1D U8 JSON metadata tensor."""
    raw_json = json.dumps(meta_obj, separators=(",", ":")).encode("utf-8")
    logical_len = len(raw_json)
    padded_stride = align_up(logical_len, 64)
    padded_payload = raw_json + b"\x00" * (padded_stride - logical_len)

    data_offset = 4096
    total_size = data_offset + padded_stride
    flags = INFB_FLAG_CACHE_ALIGNED_ROWS | INFB_FLAG_PAGE_ALIGNED_DATA

    header = struct.pack(
        "<4sIIIQQIIff16s",
        INFB_MAGIC,
        INFB_VERSION,
        1,
        flags,
        data_offset,
        total_size,
        64,
        2,
        0.85,
        0.5,
        b"\x00" * 16,
    )
    name_bytes = b"__inferent.arch.json".ljust(64, b"\x00")
    entry = struct.pack(
        "<64sII4QQQIf",
        name_bytes,
        int(DType.U8),
        1,
        logical_len,
        0,
        0,
        0,
        data_offset,
        padded_stride,
        padded_stride,
        1.0,
    )
    pad_to_data = b"\x00" * (data_offset - INFB_HEADER_SIZE - INFB_TENSOR_ENTRY_SIZE)
    path.write_bytes(header + entry + pad_to_data + padded_payload)
    return path


def _compliant_genui_html(font_px: int = 14, redraw_on_theme: bool = True) -> str:
    redraw_js = (
        """
        function drawCanvas() {
            const c = document.getElementById("lab-canvas");
            const ctx = c.getContext("2d");
            const cs = getComputedStyle(document.documentElement);
            const bg = cs.getPropertyValue("--card").trim() || "#161b22";
            const fg = cs.getPropertyValue("--chart-1").trim() || "#58a6ff";
            const accent = cs.getPropertyValue("--chart-2").trim() || "#3fb950";
            ctx.fillStyle = bg;
            ctx.fillRect(0, 0, c.width, c.height);
            ctx.fillStyle = fg;
            ctx.fillRect(10, 10, 80, 40);
            ctx.fillStyle = accent;
            ctx.fillRect(110, 20, 60, 30);
        }
        drawCanvas();
        window.addEventListener("themechange", () => drawCanvas());
        """
        if redraw_on_theme
        else """
        const c = document.getElementById("lab-canvas");
        const ctx = c.getContext("2d");
        ctx.fillStyle = "#112233";
        ctx.fillRect(0, 0, c.width, c.height);
        ctx.fillStyle = "#44aa88";
        ctx.fillRect(10, 10, 80, 40);
        window.addEventListener("themechange", () => {});
        """
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Inferent Selfcheck Artifact</title>
<script src="{ALLOWED_EXTERNAL_SCRIPT_URL}"></script>
<style>
  body {{
    background: var(--background);
    color: var(--foreground);
    font-size: {font_px}px;
  }}
  .panel {{
    background: var(--card);
    border: 1px solid var(--border);
    color: var(--muted-foreground);
  }}
  .btn {{
    background: var(--primary);
    color: var(--foreground);
  }}
  .bar {{
    color: var(--chart-1);
  }}
</style>
</head>
<body>
  <main class="panel">
    <h1>Inferent Studio Artifact</h1>
    <p class="bar">Live SNN telemetry ready</p>
    <button class="btn">Step</button>
    <canvas id="lab-canvas" width="240" height="80"></canvas>
  </main>
  <script>{redraw_js}</script>
</body>
</html>
"""


def test_selfcheck_binary_discovery_and_info_cli() -> None:
    bin_path = find_inferent_bin()
    assert bin_path.is_file()
    assert os.access(bin_path, os.X_OK)

    res = run_cli(["info"], bin_path=bin_path).assert_ok("inferent info")
    parsed = parse_info_output(res.stdout)
    assert parsed["simd_backend"] in {"avx512", "avx2", "neon", "scalar"}
    assert parsed["cache_line_bytes"] == 64
    assert parsed["page_size_bytes"] >= 4096
    assert "1.58-bit ternary" in parsed["packing"]


def test_selfcheck_infb_parser_validates_baseline_init_weights(tmp_path: Path) -> None:
    out_infb = tmp_path / "weights.infb"
    run_cli(
        [
            "init-weights",
            "--out",
            out_infb,
            "--layers",
            "2",
            "--dim",
            "128",
            "--format",
            "infb",
            "--seed",
            "42",
            "--page-aligned",
        ]
    ).assert_ok("init-weights infb")

    infb = parse_infb_header(out_infb, validate_strict=True)
    assert infb.header.magic == b"INF1"
    assert infb.header.version == 1
    assert infb.header.flags == (INFB_FLAG_CACHE_ALIGNED_ROWS | INFB_FLAG_PAGE_ALIGNED_DATA)
    assert infb.header.reserved == b"\x00" * 16
    assert infb.header.data_section_offset % 4096 == 0
    assert infb.header.tensor_count == 2
    assert len(infb.tensor_list) == 2
    for entry in infb.tensor_list:
        assert entry.data_offset % 64 == 0
        assert entry.row_stride_bytes % 64 == 0
        assert entry.dtype is DType.Bit1_58
        assert entry.dims == (128, 128)


def test_selfcheck_infb_metadata_json_reader_handles_64b_padding(tmp_path: Path) -> None:
    meta = {
        "architecture": "llama",
        "hidden_dim": 64,
        "num_layers": 2,
        "synthetic_micro_model": True,
    }
    infb_path = _build_synthetic_infb_with_metadata(tmp_path / "meta_padded.infb", meta)
    infb = parse_infb_header(infb_path, validate_strict=True)
    entry = infb.tensors["__inferent.arch.json"]
    assert entry.row_stride_bytes % 64 == 0
    assert entry.byte_len > entry.dims[0]  # Confirms trailing NUL padding is present

    decoded = read_infb_metadata_json(infb_path, "__inferent.arch.json")
    assert decoded == meta


def test_selfcheck_infb_parser_rejects_bad_reserved_and_misaligned_offset(
    tmp_path: Path,
) -> None:
    good = _build_synthetic_infb_with_metadata(tmp_path / "good.infb", {"ok": True})
    raw = bytearray(good.read_bytes())

    bad_reserved = tmp_path / "bad_reserved.infb"
    mut1 = bytearray(raw)
    mut1[50] = 0xAA
    bad_reserved.write_bytes(mut1)
    with pytest.raises(ValueError, match="reserved"):
        parse_infb_header(bad_reserved, validate_strict=True)

    bad_offset = tmp_path / "bad_offset.infb"
    mut2 = bytearray(raw)
    # data_offset inside entry 0 sits at header(64) + 104 = 168
    struct.pack_into("<Q", mut2, 64 + 104, 4096 + 16)
    bad_offset.write_bytes(mut2)
    with pytest.raises(ValueError, match="64B aligned"):
        parse_infb_header(bad_offset, validate_strict=True)


def test_selfcheck_mock_hf_server_200_and_206_range_resume(
    mock_hf_server: MockHfServer,
) -> None:
    payload = bytes(i % 251 for i in range(4096))
    reg = mock_hf_server.register_model("m.gguf", payload)
    assert reg.size == 4096

    with urllib.request.urlopen(mock_hf_server.model_url("m.gguf"), timeout=5) as resp:
        assert resp.status == 200
        assert resp.headers.get("Accept-Ranges") == "bytes"
        assert resp.read() == payload

    conn = http.client.HTTPConnection(mock_hf_server.host, mock_hf_server.port, timeout=5)
    try:
        conn.request("GET", "/models/m.gguf", headers={"Range": "bytes=100-199"})
        r206 = conn.getresponse()
        body206 = r206.read()
        assert r206.status == 206
        assert r206.getheader("Content-Range") == "bytes 100-199/4096"
        assert body206 == payload[100:200]

        conn.request("GET", "/models/m.gguf", headers={"Range": "bytes=99999-"})
        r416 = conn.getresponse()
        r416.read()
        assert r416.status == 416
    finally:
        conn.close()

    assert "bytes=100-199" in mock_hf_server.range_headers_for("/models/m.gguf")


def test_selfcheck_mock_hf_server_no_range_returns_200_full_body(
    mock_hf_server: MockHfServer,
) -> None:
    payload = b"ABCDEFGH" * 256
    mock_hf_server.register_model("norng.gguf", payload)

    conn = http.client.HTTPConnection(mock_hf_server.host, mock_hf_server.port, timeout=5)
    try:
        conn.request("GET", "/no-range/norng.gguf", headers={"Range": "bytes=100-"})
        resp = conn.getresponse()
        body = resp.read()
        assert resp.status == 200
        assert resp.getheader("Accept-Ranges") == "none"
        assert body == payload
    finally:
        conn.close()


def test_selfcheck_mock_hf_server_slow_stream_clean_client_abort() -> None:
    with MockHfServer(slow_chunk_bytes=512, slow_delay_s=0.05) as srv:
        payload = bytes(i % 256 for i in range(16384))
        srv.register_model("slow.gguf", payload)

        conn = http.client.HTTPConnection(srv.host, srv.port, timeout=5)
        conn.request("GET", "/slow/slow.gguf")
        resp = conn.getresponse()
        assert resp.status == 200
        first_chunk = resp.read(512)
        assert first_chunk == payload[:512]
        # Abort mid-stream
        conn.close()

        # Server must stay responsive afterward
        with urllib.request.urlopen(srv.model_url("slow.gguf"), timeout=5) as ok_resp:
            assert ok_resp.status == 200
            assert ok_resp.read() == payload


def test_selfcheck_mock_hf_server_corrupt_mismatches_sha256(
    mock_hf_server: MockHfServer,
) -> None:
    payload = b"GGUF" + bytes(range(256)) * 4
    reg = mock_hf_server.register_model("good.gguf", payload)

    with urllib.request.urlopen(mock_hf_server.corrupt_url("good.gguf"), timeout=5) as resp:
        assert resp.status == 200
        corrupt_bytes = resp.read()

    assert len(corrupt_bytes) == reg.size
    assert hashlib.sha256(corrupt_bytes).hexdigest() != reg.sha256


def test_selfcheck_mock_hf_server_redirects_and_ssrf_trap_counter(
    mock_hf_server: MockHfServer,
) -> None:
    payload = b"redirected-payload-1234"
    mock_hf_server.register_model("r.gguf", payload)

    # Verify 302 chain hops without auto-following
    conn = http.client.HTTPConnection(mock_hf_server.host, mock_hf_server.port, timeout=5)
    try:
        conn.request("GET", "/redirect/3/models/r.gguf")
        r1 = conn.getresponse()
        r1.read()
        assert r1.status == 302
        assert r1.getheader("Location") == "/redirect/2/models/r.gguf"

        conn.request("GET", "/redirect/1/models/r.gguf")
        r2 = conn.getresponse()
        r2.read()
        assert r2.status == 302
        assert r2.getheader("Location") == "/models/r.gguf"

        conn.request("GET", "/redirect-ssrf")
        r3 = conn.getresponse()
        r3.read()
        assert r3.status == 302
        assert r3.getheader("Location") == mock_hf_server.ssrf_trap_url()
    finally:
        conn.close()

    # Auto-following redirects reaches final payload
    with urllib.request.urlopen(
        mock_hf_server.redirect_url(3, "models/r.gguf"), timeout=5
    ) as final_resp:
        assert final_resp.status == 200
        assert final_resp.read() == payload

    assert mock_hf_server.ssrf_hits == 0
    with urllib.request.urlopen(mock_hf_server.ssrf_trap_url(), timeout=5) as trap_resp:
        assert trap_resp.status == 200
        assert trap_resp.read() == b"SSRF_TRAP_HIT"
    assert mock_hf_server.ssrf_hits == 1

    mock_hf_server.reset_logs()
    assert mock_hf_server.ssrf_hits == 0
    assert mock_hf_server.requests == []


def test_selfcheck_mock_hf_server_status_codes_and_hf_api_blobs(
    mock_hf_server: MockHfServer,
) -> None:
    for code in (404, 429, 503):
        conn = http.client.HTTPConnection(mock_hf_server.host, mock_hf_server.port, timeout=5)
        try:
            conn.request("GET", f"/status/{code}")
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            assert resp.status == code
            assert str(code) in body["error"]
        finally:
            conn.close()

    mock_hf_server.register_hf_repo(
        "org",
        "demo",
        [
            HfRepoFile("model-q8_0.gguf", 1048576, lfs_sha256="a" * 64),
            HfRepoFile("tiny-nolfs.gguf", 4096, lfs_sha256=None),
            HfRepoFile("README.md", 512, lfs_sha256=None),
        ],
        gated=False,
    )
    mock_hf_server.register_hf_repo(
        "org",
        "secret",
        [HfRepoFile("gated.gguf", 2048, lfs_sha256="b" * 64)],
        gated=True,
    )

    with urllib.request.urlopen(mock_hf_server.hf_api_url("org", "demo") + "?blobs=true", timeout=5) as r:
        data = json.loads(r.read().decode("utf-8"))
    assert data["gated"] is False
    assert len(data["siblings"]) == 3
    assert data["siblings"][0]["lfs"]["sha256"] == "a" * 64
    assert data["siblings"][1]["lfs"] is None

    with urllib.request.urlopen(mock_hf_server.hf_api_url("org", "secret"), timeout=5) as r2:
        gated_data = json.loads(r2.read().decode("utf-8"))
    assert gated_data["gated"] is True


def test_selfcheck_gguf_builder_minimal_passes_baseline_inferent_inspect(
    tmp_path: Path,
) -> None:
    # Includes F32, F16, Q4_0, Q8_0, Q2_K, TQ1_0, TQ2_0, and InferentBit1_58!
    gguf_path = build_minimal_valid_gguf(
        tmp_path / "baseline_all_9.gguf",
        alignment=64,
        layers=2,
        dim=64,
        include_q8_0=True,
        include_f32=True,
        include_f16=True,
        include_q4_0=True,
        include_k_and_ternary=True,
    )
    res = run_cli(["inspect", "--strict", gguf_path]).assert_ok(
        "prebuilt inferent inspect --strict on synthetic GGUF"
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
        "embd.f16.weight",
        "proj.q4_0.weight",
        "proj.q8_0.weight",
        "proj.q2_k.weight",
        "proj.tq1_0.weight",
        "proj.tq2_0.weight",
    }.issubset(names)


def test_selfcheck_ggml_encode_dequant_roundtrip_accuracy() -> None:
    vals = [math.sin(i * 0.13) * 1.4 for i in range(256)]

    # Floating-point and standard block quants
    tolerances: list[tuple[GgmlType, float]] = [
        (GgmlType.F32, 1e-6),
        (GgmlType.F16, 2e-3),
        (GgmlType.BF16, 2e-2),
        (GgmlType.Q8_0, 2e-2),
        (GgmlType.Q8_1, 2e-2),
        (GgmlType.Q8_K, 2e-2),
        (GgmlType.Q6_K, 0.08),
        (GgmlType.Q5_0, 0.10),
        (GgmlType.Q5_1, 0.10),
        (GgmlType.Q5_K, 0.12),
        (GgmlType.Q4_0, 0.20),
        (GgmlType.Q4_1, 0.20),
        (GgmlType.Q4_K, 0.25),
        (GgmlType.Q3_K, 0.35),
        (GgmlType.Q2_K, 0.65),
    ]
    for gtype, max_err in tolerances:
        raw = encode_tensor(vals, gtype)
        decoded = dequantize_tensor(raw, gtype, len(vals))
        assert len(decoded) == len(vals)
        err = max(abs(a - b) for a, b in zip(vals, decoded))
        assert err <= max_err, f"{gtype.name} roundtrip max_err={err:.4f} > {max_err}"

    # Native ternary formats: exact trit recovery on {-1, 0, +1} pattern
    trit_vals = [float((i % 3) - 1) for i in range(256)]
    for ternary_type in (
        GgmlType.TQ1_0,
        GgmlType.TQ2_0,
        GgmlType.I2_S,
        GgmlType.INFERENT_BIT1_58,
    ):
        raw = encode_tensor(trit_vals, ternary_type)
        decoded = dequantize_tensor(raw, ternary_type, len(trit_vals))
        assert len(decoded) == 256
        # Verify exact sign preservation across every single element
        for idx, (expected, got) in enumerate(zip(trit_vals, decoded)):
            if expected == 0.0:
                assert abs(got) < 1e-6, f"{ternary_type.name}[{idx}]: expected 0, got {got}"
            elif expected > 0:
                assert got > 0.0, f"{ternary_type.name}[{idx}]: expected >0, got {got}"
            else:
                assert got < 0.0, f"{ternary_type.name}[{idx}]: expected <0, got {got}"


def test_selfcheck_gguf_builder_arch_presets_llama_qwen2_qwen3_mixed(
    tmp_path: Path,
) -> None:
    presets = [
        build_llama_gguf(tmp_path / "llama_std.gguf", num_kv_heads=2, tied_embeddings=False),
        build_llama_gguf(
            tmp_path / "llama_omitted_kv_tied.gguf",
            num_kv_heads=None,
            tied_embeddings=True,
            tokenizer_model="gpt2",
        ),
        build_qwen2_gguf(tmp_path / "qwen2.gguf"),
        build_qwen3_gguf(tmp_path / "qwen3.gguf", head_dim=32),
        build_mixed_quant_gguf(tmp_path / "mixed.gguf"),
    ]
    for path in presets:
        raw = path.read_bytes()
        magic, version, tensor_count, kv_count = struct.unpack_from("<4sIQQ", raw, 0)
        assert magic == b"GGUF"
        assert version == 3
        assert tensor_count >= 16
        assert kv_count >= 12
        assert len(raw) > 4096


def test_selfcheck_gguf_builder_hostile_variants_rejected_by_baseline_inspect(
    tmp_path: Path,
) -> None:
    for variant in (
        "bad_magic",
        "bad_version",
        "huge_kv_count",
        "huge_tensor_count",
        "overlapping_spans",
        "truncated_payload",
        "unknown_ggml_type",
        "duplicate_tensor_name",
    ):
        path = build_hostile_gguf(tmp_path / f"{variant}.gguf", variant)  # type: ignore[arg-type]
        res = run_cli(["inspect", path])
        assert res.returncode > 0, (
            f"Hostile variant {variant!r} must exit cleanly with code > 0, "
            f"got rc={res.returncode}, stdout={res.stdout!r}, stderr={res.stderr!r}"
        )


def test_selfcheck_studio_server_ssrf_env_isolation_and_sse_parser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INFERENT_ALLOW_LOOPBACK_DOWNLOADS", "1")
    monkeypatch.setenv("INFERENT_HF_API_BASE", "http://127.0.0.1:9999")

    strict_srv = StudioServer(
        models_dir=tmp_path / "m",
        data_dir=tmp_path / "d",
        allow_loopback_downloads=False,
    )
    strict_env = strict_srv.build_env()
    assert "INFERENT_ALLOW_LOOPBACK_DOWNLOADS" not in strict_env
    assert "INFERENT_HF_API_BASE" not in strict_env

    optin_srv = StudioServer(
        models_dir=tmp_path / "m",
        data_dir=tmp_path / "d",
        allow_loopback_downloads=True,
        hf_api_base="http://127.0.0.1:12345",
    )
    optin_env = optin_srv.build_env()
    assert optin_env["INFERENT_ALLOW_LOOPBACK_DOWNLOADS"] == "1"
    assert optin_env["INFERENT_HF_API_BASE"] == "http://127.0.0.1:12345"

    sse_lines = [
        b": heartbeat comment\n",
        b"event: token\n",
        b"id: 1\n",
        b'data: {"text": "Hello"}\n',
        b"\n",
        b"event: telemetry\n",
        b'data: {"spike_rate": 0.12}\n',
        b"\n",
        b"event: done\n",
        b'data: {"finish_reason": "stop"}\n',
        b"\n",
    ]
    events = parse_sse_lines(sse_lines)
    assert [e.event for e in events] == ["token", "telemetry", "done"]
    assert events[0].id == "1"
    assert events[0].json()["text"] == "Hello"
    assert events[1].json()["spike_rate"] == pytest.approx(0.12)

    # Verify early-stop callback
    stopped = parse_sse_lines(sse_lines, on_event=lambda ev: ev.event != "telemetry")
    assert [e.event for e in stopped] == ["token", "telemetry"]


@pytest.mark.playwright
def test_selfcheck_playwright_chromium_159_dom_and_canvas_readback(
    page: TrackedPage,
) -> None:
    page.page.set_content(
        """<!DOCTYPE html><html><body>
        <canvas id="c" width="120" height="60"></canvas>
        <script>
          const ctx = document.getElementById("c").getContext("2d");
          ctx.fillStyle = "#101820";
          ctx.fillRect(0, 0, 120, 60);
          ctx.fillStyle = "#00ff88";
          ctx.fillRect(10, 10, 40, 30);
        </script></body></html>"""
    )
    before = page.assert_canvas_non_blank("#c")
    assert before["width"] == 120 and before["height"] == 60

    page.page.evaluate(
        """() => {
            const ctx = document.getElementById("c").getContext("2d");
            ctx.fillStyle = "#ff4466";
            ctx.fillRect(60, 15, 45, 30);
        }"""
    )
    after = page.assert_canvas_non_blank("#c")
    page.assert_canvas_changed(before, after)
    page.assert_no_errors()


@pytest.mark.playwright
def test_selfcheck_playwright_captures_pageerror_and_console_error(
    page: TrackedPage,
) -> None:
    page.page.set_content(
        """<!DOCTYPE html><html><body><script>
          console.error("synthetic-console-boom");
          setTimeout(() => { throw new Error("synthetic-uncaught-boom"); }, 10);
        </script></body></html>"""
    )
    page.page.wait_for_timeout(150)

    assert any("synthetic-console-boom" in r.text for r in page.console_errors)
    assert any("synthetic-uncaught-boom" in e for e in page.pageerrors)
    with pytest.raises(AssertionError, match="pageerrors"):
        page.assert_no_errors()


@pytest.mark.playwright
def test_selfcheck_playwright_resilient_locators_and_viewports(
    page: TrackedPage,
) -> None:
    page.page.set_content(
        """<!DOCTYPE html><html><body style="margin:0;overflow-x:hidden;">
        <header>
          <select aria-label="Active Model"><option value="m1">Model 1</option></select>
          <button>Model Hub</button>
          <button>Telemetry</button>
          <button>Parameters</button>
          <button>Theme</button>
        </header>
        <aside><button>New Chat</button></aside>
        <main>
          <canvas width="100" height="40"></canvas>
          <textarea aria-label="Message prompt"></textarea>
          <button>Send</button>
          <button>Stop</button>
        </main>
        </body></html>"""
    )
    assert page.chat_input().is_visible()
    assert page.send_button().is_visible()
    assert page.stop_button().is_visible()
    assert page.new_chat_button().is_visible()
    assert page.model_switcher().is_visible()
    assert page.model_hub_tab().is_visible()
    assert page.telemetry_toggle().is_visible()
    assert page.params_toggle().is_visible()
    assert page.spike_canvas().is_visible()
    assert page.theme_toggle().is_visible()

    for preset in VIEWPORTS:
        page.set_viewport(preset)
        page.assert_no_horizontal_overflow()
    page.assert_no_errors()


def test_selfcheck_chromebook_sandbox_isolation_and_shims(
    chromebook_sandbox: ChromebookSandbox,
) -> None:
    chromebook_sandbox.install_fake_rustc("1.63.0")
    chromebook_sandbox.install_browser_launcher_shims(
        include_garcon=True, include_xdg_open=True
    )

    probe_script = chromebook_sandbox.root / "probe.sh"
    probe_script.write_text(
        '#!/usr/bin/env bash\n'
        'set -euo pipefail\n'
        'echo "HOME=$HOME"\n'
        'echo "XDG=$XDG_DATA_HOME"\n'
        'rustc --version\n'
        'garcon-url-handler "http://127.0.0.1:7860"\n',
        encoding="utf-8",
    )
    res = chromebook_sandbox.run_script(probe_script).assert_ok("sandbox probe")
    assert f"HOME={chromebook_sandbox.home}" in res.stdout
    assert f"XDG={chromebook_sandbox.xdg_data_home}" in res.stdout
    assert "rustc 1.63.0" in res.stdout
    assert "garcon-url-handler http://127.0.0.1:7860" in chromebook_sandbox.read_log(
        "browser_launch.log"
    )

    # Verify strip_system_launchers removes system xdg-open/garcon-url-handler
    empty_sb = ChromebookSandbox(chromebook_sandbox.root / "no_launchers")
    check_script = empty_sb.root / "check_launchers.sh"
    check_script.write_text(
        '#!/usr/bin/env bash\n'
        'command -v xdg-open && echo FOUND_XDG || echo NO_XDG\n'
        'command -v garcon-url-handler && echo FOUND_GARCON || echo NO_GARCON\n',
        encoding="utf-8",
    )
    stripped = empty_sb.run_script(check_script, strip_system_launchers=True).assert_ok()
    assert "NO_XDG" in stripped.stdout
    assert "NO_GARCON" in stripped.stdout


def test_selfcheck_artifact_validator_static_positive_and_negative() -> None:
    good_html = _compliant_genui_html()
    good_res = validate_artifact_static(good_html, is_raw_html=True)
    assert good_res.passed is True, f"Expected compliant HTML to pass: {good_res.errors}"
    assert good_res.has_themechange_listener is True
    assert good_res.disallowed_urls == []

    # 1. Disallowed CDN
    bad_cdn = good_html.replace(
        ALLOWED_EXTERNAL_SCRIPT_URL, "https://cdn.jsdelivr.net/npm/bad.js"
    )
    res_cdn = validate_artifact_static(bad_cdn, is_raw_html=True)
    assert res_cdn.passed is False and res_cdn.disallowed_urls

    # 2. :root color override
    bad_root = good_html.replace("body {", ":root { --background: #000; }\n  body {")
    res_root = validate_artifact_static(bad_root, is_raw_html=True)
    assert res_root.passed is False and "--background" in res_root.root_color_overrides

    # 3. Hardcoded Tailwind surface classes
    for cls in ("bg-slate-900", "text-white"):
        bad_cls = good_html.replace('class="panel"', f'class="panel {cls}"')
        res_cls = validate_artifact_static(bad_cls, is_raw_html=True)
        assert res_cls.passed is False and cls in res_cls.forbidden_surface_classes

    # 4. Forbidden IDE var prefix
    bad_ide = good_html.replace("var(--card)", "var(--vscode-editor-background)")
    res_ide = validate_artifact_static(bad_ide, is_raw_html=True)
    assert res_ide.passed is False and res_ide.forbidden_var_prefixes

    # 5. Forbidden <agent-embed>
    bad_embed = good_html.replace("</main>", "<agent-embed></agent-embed></main>")
    res_embed = validate_artifact_static(bad_embed, is_raw_html=True)
    assert res_embed.passed is False and res_embed.has_agent_embed is True

    # 6. Missing themechange listener
    bad_tc = good_html.replace("themechange", "resize")
    res_tc = validate_artifact_static(bad_tc, is_raw_html=True)
    assert res_tc.passed is False and res_tc.has_themechange_listener is False


@pytest.mark.playwright
def test_selfcheck_artifact_validator_playwright_themechange_and_font_floor(
    page: TrackedPage,
    tmp_path: Path,
) -> None:
    good_file = tmp_path / "good_artifact.html"
    good_file.write_text(_compliant_genui_html(font_px=14, redraw_on_theme=True), encoding="utf-8")
    good_audit = validate_artifact_playwright(page, good_file)
    assert good_audit.passed is True, f"Good artifact failed: {good_audit.errors}"
    assert good_audit.min_computed_font_px is not None and good_audit.min_computed_font_px >= 12.0
    assert good_audit.canvas_redrew_on_themechange is True

    small_font_file = tmp_path / "small_font.html"
    small_font_file.write_text(
        _compliant_genui_html(font_px=9, redraw_on_theme=True), encoding="utf-8"
    )
    small_audit = validate_artifact_playwright(page, small_font_file)
    assert small_audit.passed is False
    assert any("font size" in e.lower() for e in small_audit.errors)

    static_canvas_file = tmp_path / "static_canvas.html"
    static_canvas_file.write_text(
        _compliant_genui_html(font_px=14, redraw_on_theme=False), encoding="utf-8"
    )
    static_audit = validate_artifact_playwright(page, static_canvas_file)
    assert static_audit.passed is False
    assert static_audit.canvas_redrew_on_themechange is False
