"""Tier 1 isolated feature tests for F31-F33 (/generative_ui artifact, security hardening, zero-fake integrity & baseline regression)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

from helpers.artifact_validator import (
    validate_artifact_playwright,
    validate_artifact_static,
)
from helpers.binary import (
    EXPECTED_C_ABI_SYMBOLS,
    run_cli,
)
from helpers.browser import TrackedPage
from helpers.gguf_builder import build_hostile_gguf
from helpers.mock_hf_server import MockHfServer
from helpers.studio_server import StudioServer


def _nm_inferent_symbols(flag: str, lib_path: Path) -> set[str]:
    proc = subprocess.run(
        ["nm", flag, "--defined-only", str(lib_path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    found: set[str] = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[2].startswith("inferent_"):
            found.add(parts[2])
    return found


def _header_inferent_symbols(header_path: Path) -> set[str]:
    raw = header_path.read_text(encoding="utf-8")
    no_block = re.sub(r"/\*.*?\*/", "", raw, flags=re.DOTALL)
    no_line = re.sub(r"//[^\n]*", "", no_block)
    return set(re.findall(r"\b(inferent_[a-z0-9_]+)\s*\(", no_line))


def _extract_telemetry(payload: dict[str, Any]) -> dict[str, Any]:
    if isinstance(payload.get("telemetry"), dict):
        return payload["telemetry"]
    if isinstance(payload.get("metrics"), dict):
        return payload["metrics"]
    return payload


def _extract_text(payload: dict[str, Any]) -> str:
    for key in ("text", "response", "content", "output"):
        if isinstance(payload.get(key), str):
            return payload[key]
    raise AssertionError(f"Missing response text in payload: {payload!r}")


# ===========================================================================
# F31: /generative_ui Standalone Interactive HTML Artifact
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f31
@pytest.mark.generative_ui
class TestF31GenerativeUiStandaloneArtifact:
    def test_f31_artifact_exists_and_passes_static_csp_and_token_audit(
        self, genui_artifact_path: Path
    ) -> None:
        assert genui_artifact_path.is_file(), f"Missing /generative_ui artifact at {genui_artifact_path}"
        audit = validate_artifact_static(genui_artifact_path, is_raw_html=False)
        assert audit.passed is True, f"Static /generative_ui audit failed: {audit.errors}"
        assert audit.disallowed_urls == []
        assert audit.root_color_overrides == []
        assert audit.forbidden_surface_classes == []
        assert audit.forbidden_var_prefixes == []
        assert audit.has_agent_embed is False
        assert audit.has_themechange_listener is True

    @pytest.mark.playwright
    def test_f31_artifact_renders_in_playwright_with_min_12px_and_themechange_canvas(
        self, genui_artifact_path: Path, page: TrackedPage
    ) -> None:
        assert genui_artifact_path.is_file(), f"Missing /generative_ui artifact at {genui_artifact_path}"
        audit = validate_artifact_playwright(page, genui_artifact_path)
        assert audit.passed is True, f"Playwright /generative_ui audit failed: {audit.errors}"
        assert audit.min_computed_font_px is not None and audit.min_computed_font_px >= 12.0
        assert audit.canvas_redrew_on_themechange is True

    @pytest.mark.playwright
    def test_f31_artifact_disconnected_shows_honest_offline_preview_banner(
        self, genui_artifact_path: Path, page: TrackedPage
    ) -> None:
        assert genui_artifact_path.is_file(), f"Missing /generative_ui artifact at {genui_artifact_path}"
        page.page.goto(genui_artifact_path.resolve().as_uri(), wait_until="domcontentloaded")
        page.page.wait_for_timeout(500)
        body = page.page.locator("body").inner_text()
        assert re.search(r"offline(\s+studio)?\s+preview|disconnected|offline", body, re.I), (
            f"Disconnected artifact must display honest Offline Preview banner; got:\n{body[:800]}"
        )
        assert "inferent gui" in body.lower()
        assert page.pageerrors == []

    @pytest.mark.playwright
    def test_f31_artifact_offline_lif_and_ternary_lab_computes_real_math(
        self, genui_artifact_path: Path, page: TrackedPage
    ) -> None:
        assert genui_artifact_path.is_file(), f"Missing /generative_ui artifact at {genui_artifact_path}"
        page.page.goto(genui_artifact_path.resolve().as_uri(), wait_until="domcontentloaded")
        page.page.wait_for_timeout(400)

        before_stats = page.canvas_pixel_stats("canvas")
        sliders = page.page.locator('input[type="range"]')
        assert sliders.count() >= 1, "Artifact offline LIF/1.58-bit lab must expose interactive sliders"

        sliders.first.evaluate(
            """(el) => {
                const next = Number(el.value) === Number(el.max) ? Number(el.min) : Number(el.max);
                el.value = String(next);
                el.dispatchEvent(new Event("input", { bubbles: true }));
                el.dispatchEvent(new Event("change", { bubbles: true }));
            }"""
        )
        page.page.wait_for_timeout(250)
        after_stats = page.canvas_pixel_stats("canvas")
        page.assert_canvas_changed(before_stats, after_stats)
        assert page.pageerrors == []

    @pytest.mark.playwright
    def test_f31_artifact_connects_live_over_localhost_cors_bridge(
        self, genui_artifact_path: Path, studio_server: StudioServer, page: TrackedPage
    ) -> None:
        assert genui_artifact_path.is_file(), f"Missing /generative_ui artifact at {genui_artifact_path}"
        page.page.goto(genui_artifact_path.resolve().as_uri(), wait_until="domcontentloaded")
        page.page.wait_for_timeout(300)

        url_input = (
            page.page.locator('[data-testid="backend-url-input"]')
            .or_(page.page.locator('input[type="url"]'))
            .or_(page.page.get_by_placeholder(re.compile(r"127\.0\.0\.1|localhost|7860|endpoint", re.I)))
            .first
        )
        url_input.wait_for(state="visible", timeout=5000)
        url_input.fill(studio_server.base_url)

        connect_btn = (
            page.page.locator('[data-testid="connect-backend-button"]')
            .or_(page.page.get_by_role("button", name=re.compile(r"connect|sync|check", re.I)))
            .first
        )
        connect_btn.click()

        page.page.wait_for_function(
            """() => /connected|live/i.test(document.body.innerText) &&
                     /(avx512|avx2|neon|scalar)/i.test(document.body.innerText)""",
            timeout=10000,
        )
        assert page.pageerrors == []


# ===========================================================================
# F32: Security & Hardening
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f32
@pytest.mark.security
class TestF32SecurityAndHardening:
    def test_f32_path_traversal_blocked_on_model_delete_import_and_conversation(
        self, studio_server: StudioServer, models_dir: Path, data_dir: Path
    ) -> None:
        # Test BOTH raw `../../` and URL-encoded `..%2F..%2F` traversal paths
        for del_path in (
            "/api/models/../../etc/passwd",
            "/api/models/..%2F..%2Fetc%2Fpasswd",
        ):
            r = studio_server.delete(del_path)
            assert r.status in (400, 403, 404), (
                f"Traversal DELETE {del_path} must be rejected (400/403/404), got {r.status}"
            )

        for bad_name in ("../escape.gguf", "..%2Fescape.gguf", "../../escape.gguf"):
            r = studio_server.upload_raw(
                "/api/models/import", b"GGUF\x03\x00\x00\x00" + b"\x00" * 32, filename=bad_name
            )
            assert r.status in (400, 403), (
                f"Traversal import X-Filename={bad_name!r} must be rejected (400/403), got {r.status}"
            )
        assert not (models_dir.parent / "escape.gguf").exists()

        for conv_path in (
            "/api/conversations/../../etc/passwd",
            "/api/conversations/..%2F..%2Fetc%2Fpasswd",
        ):
            r = studio_server.get(conv_path)
            assert r.status in (400, 403, 404), (
                f"Traversal GET {conv_path} must be rejected (400/403/404), got {r.status}"
            )
            assert "root:x:0:0" not in r.text

        assert studio_server.get("/api/health").status == 200

    def test_f32_ssrf_blocks_loopback_and_private_ips_in_default_mode(
        self, studio_server: StudioServer, mock_hf_server: MockHfServer
    ) -> None:
        # studio_server runs with strict default allow_loopback_downloads=False!
        ssrf_urls = [
            mock_hf_server.ssrf_trap_url(),
            "https://169.254.169.254/latest/meta-data/",
            "https://10.0.0.1/model.gguf",
        ]
        for url in ssrf_urls:
            r = studio_server.post("/api/models/download", {"url": url, "filename": "ssrf.gguf"})
            assert r.status in (400, 403), f"SSRF URL {url!r} must return 400/403, got {r.status}: {r.text}"
        assert mock_hf_server.ssrf_hits == 0, (
            f"Default strict studio_server MUST NOT contact loopback SSRF trap (hits={mock_hf_server.ssrf_hits})"
        )

    def test_f32_ssrf_blocks_non_https_schemes_file_and_ftp(
        self, studio_server: StudioServer
    ) -> None:
        for bad_url in ("file:///etc/passwd", "ftp://example.com/model.gguf"):
            r = studio_server.post(
                "/api/models/download", {"url": bad_url, "filename": "scheme.gguf"}
            )
            assert r.status in (400, 403), (
                f"Non-HTTPS URL {bad_url!r} must return 400/403, got {r.status}: {r.text}"
            )

    def test_f32_cors_preflight_and_localhost_binding_headers(
        self, studio_server: StudioServer
    ) -> None:
        assert studio_server.host == "127.0.0.1"
        opt = studio_server.options(
            "/api/health",
            headers={
                "Origin": "null",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )
        assert opt.status in (200, 204)
        assert opt.header("access-control-allow-origin") is not None
        methods = (opt.header("access-control-allow-methods") or "").upper()
        for m in ("GET", "POST", "DELETE", "OPTIONS"):
            assert m in methods, f"CORS Allow-Methods missing {m}: {methods!r}"
        allow_hdrs = (opt.header("access-control-allow-headers") or "").lower()
        assert "content-type" in allow_hdrs

        health = studio_server.get("/api/health")
        assert health.status == 200
        assert health.header("access-control-allow-origin") is not None

    @pytest.mark.playwright
    def test_f32_markdown_renderer_escapes_script_xss_payloads(
        self, studio_server: StudioServer, page: TrackedPage
    ) -> None:
        xss_payload = (
            '<script>window.__xss=1</script>'
            '<img src=x onerror="window.__xss=2">'
            '[bad](javascript:window.__xss=3)'
        )
        resp = studio_server.post(
            "/api/conversations",
            {
                "title": "XSS Probe",
                "messages": [
                    {"role": "user", "content": "test"},
                    {"role": "assistant", "content": xss_payload},
                ],
            },
        )
        assert resp.status in (200, 201)

        page.goto(studio_server.base_url)
        page.page.get_by_text("XSS Probe").first.click()
        page.page.wait_for_timeout(400)

        executed = page.page.evaluate("() => Boolean(window.__xss)")
        assert executed is False, "XSS payload executed inside ChatGPT message renderer!"

        bad_nodes = page.page.evaluate(
            """() => ({
                scriptsInMain: document.querySelectorAll("main script").length,
                jsLinks: document.querySelectorAll('a[href^="javascript:"]').length
            })"""
        )
        assert bad_nodes["scriptsInMain"] == 0, f"Injected <script> found in DOM: {bad_nodes}"
        assert bad_nodes["jsLinks"] == 0, f"Unsafe javascript: href rendered in DOM: {bad_nodes}"
        page.assert_no_errors()

    def test_f32_hostile_malformed_gguf_rejected_without_crash(
        self, inferent_bin: Path, studio_server: StudioServer, tmp_path: Path
    ) -> None:
        for variant in ("huge_kv_count", "overlapping_spans"):
            hostile = build_hostile_gguf(tmp_path / f"{variant}.gguf", variant)  # type: ignore[arg-type]
            cli_res = run_cli(
                ["convert", hostile, "--out", tmp_path / f"{variant}.infb"],
                bin_path=inferent_bin,
            )
            assert cli_res.returncode > 0, (
                f"Hostile GGUF {variant!r} must exit cleanly >0 (not crash), got {cli_res.returncode}"
            )
            imp = studio_server.upload_raw(
                "/api/models/import", hostile.read_bytes(), filename=f"{variant}.gguf"
            )
            assert imp.status in (400, 422), (
                f"Hostile GGUF upload {variant!r} must return 400/422, got {imp.status}"
            )
        assert studio_server.get("/api/health").status == 200


# ===========================================================================
# F33: Zero-Fake Integrity, Regression & Baseline Parity
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f33
class TestF33ZeroFakeIntegrityAndRegression:
    @pytest.mark.baseline
    def test_f33_baseline_five_original_cli_subcommands_preserved(
        self, inferent_bin: Path
    ) -> None:
        res = run_cli(["--help"], bin_path=inferent_bin).assert_ok("inferent --help")
        for subcmd in ("info", "init-weights", "inspect", "run", "bench"):
            assert re.search(rf"^\s+{re.escape(subcmd)}\b", res.stdout, re.MULTILINE), (
                f"Baseline subcommand {subcmd!r} missing from `inferent --help`:\n{res.stdout}"
            )

    @pytest.mark.baseline
    def test_f33_baseline_c_abi_14_symbols_exact_parity_so_a_and_header(
        self, repo_root: Path, artifact_dir: Path
    ) -> None:
        expected = set(EXPECTED_C_ABI_SYMBOLS)
        so_syms = _nm_inferent_symbols("-D", artifact_dir / "libinferent.so")
        a_syms = _nm_inferent_symbols("-g", artifact_dir / "libinferent.a")
        h_syms = _header_inferent_symbols(
            repo_root / "crates" / "inferent-ffi" / "include" / "inferent.h"
        )
        assert so_syms == expected, f"libinferent.so symbol drift: {so_syms ^ expected}"
        assert a_syms == expected, f"libinferent.a symbol drift: {a_syms ^ expected}"
        assert h_syms == expected, f"inferent.h symbol drift: {h_syms ^ expected}"

    @pytest.mark.baseline
    def test_f33_baseline_deterministic_run_identical_across_invocations(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        infb = tmp_path / "det.infb"
        run_cli(
            [
                "init-weights",
                "--out",
                infb,
                "--layers",
                "2",
                "--dim",
                "64",
                "--format",
                "infb",
                "--seed",
                "42",
            ],
            bin_path=inferent_bin,
        ).assert_ok()

        r1 = run_cli(["run", infb, "--steps", "6", "--strict"], bin_path=inferent_bin).assert_ok()
        r2 = run_cli(["run", infb, "--steps", "6", "--strict"], bin_path=inferent_bin).assert_ok()
        assert r1.stdout == r2.stdout
        assert "Summary: 6 steps" in r1.stdout

    def test_f33_chat_responses_are_genuine_transformer_outputs_not_prompt_echo(
        self, inferent_bin: Path, micro_infb_model: Path
    ) -> None:
        p1 = "ALPHA_UNIQUE_PROBE_98765"
        p2 = "BETA_OTHER_PROBE_12345"
        r1 = run_cli(
            ["chat", micro_infb_model, "--prompt", p1, "--temp", "0.0", "--max-tokens", "10", "--json"],
            bin_path=inferent_bin,
        ).assert_ok().json()
        r2 = run_cli(
            ["chat", micro_infb_model, "--prompt", p2, "--temp", "0.0", "--max-tokens", "10", "--json"],
            bin_path=inferent_bin,
        ).assert_ok().json()

        t1 = _extract_text(r1)
        t2 = _extract_text(r2)
        assert p1 not in t1, f"Model response verbatim-echoed prompt probe {p1!r}: {t1!r}"
        assert p2 not in t2, f"Model response verbatim-echoed prompt probe {p2!r}: {t2!r}"

        for payload in (r1, r2):
            tel = _extract_telemetry(payload)
            assert int(tel["ternary_add_subs"]) > 0
            assert float(tel["prefill_tok_s"]) > 0.0

    def test_f33_snn_telemetry_responds_genuinely_to_lif_threshold_change(
        self, inferent_bin: Path, micro_infb_model: Path
    ) -> None:
        low_th = run_cli(
            [
                "chat",
                micro_infb_model,
                "--prompt",
                "Hello spiking physics",
                "--max-tokens",
                "8",
                "--temp",
                "0.0",
                "--snn-mode",
                "strict",
                "--lif-threshold",
                "0.05",
                "--json",
            ],
            bin_path=inferent_bin,
        ).assert_ok().json()
        high_th = run_cli(
            [
                "chat",
                micro_infb_model,
                "--prompt",
                "Hello spiking physics",
                "--max-tokens",
                "8",
                "--temp",
                "0.0",
                "--snn-mode",
                "strict",
                "--lif-threshold",
                "5.0",
                "--json",
            ],
            bin_path=inferent_bin,
        ).assert_ok().json()

        tel_low = _extract_telemetry(low_th)
        tel_high = _extract_telemetry(high_th)
        assert (
            float(tel_high["spike_rate"]) < float(tel_low["spike_rate"])
            or float(tel_high["sparsity_ratio"]) > float(tel_low["sparsity_ratio"])
        ), (
            f"Higher LIF threshold (5.0 vs 0.05) must reduce spike_rate or increase sparsity_ratio; "
            f"low={tel_low!r}, high={tel_high!r}"
        )
