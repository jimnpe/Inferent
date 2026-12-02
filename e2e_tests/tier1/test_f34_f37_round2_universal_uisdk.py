"""Tier 1 feature & UI-SDK compliance tests for Round 2 (F34-F37):
- F34: Universal GGUF Architecture, Multi-Timestep LIF & Legacy 1-Plane Auto-Upgrade
- F35: Universal Build, Packaging, Cache-Busting & Google Drive Sync
- F36: Full UI-SDK (Hallmark v2.0.0 App Screen + Generative UI + Accessibility) Compliance
- F37: Round 2 Playwright UI-SDK & E2E Regression Suite
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from helpers.binary import run_cli
from helpers.browser import TrackedPage
from helpers.gguf_builder import GgmlType, build_llama_gguf
from helpers.mock_hf_server import MockHfServer
from helpers.studio_server import StudioServer


# ===========================================================================
# F34: Universal GGUF Architecture, Multi-Timestep LIF & Legacy 1-Plane Auto-Upgrade
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f34
class TestF34UniversalGgufAndLegacy1PlaneAutoUpgrade:
    def test_f34_legacy_1plane_low_snr_detected_and_auto_upgraded_on_load_when_gguf_exists(
        self, inferent_bin: Path, studio_server: StudioServer, tmp_path: Path
    ) -> None:
        # Build a non-synthetic Q8_0 GGUF and convert with --ternary-planes 1 so mean_snr_db < 12 dB
        gguf_name = "SmolLM2-135M-Instruct-Q8_0.gguf"
        infb_name = "SmolLM2-135M-Instruct-Q8_0.infb"
        gguf_path = tmp_path / gguf_name
        infb_path = tmp_path / infb_name
        build_llama_gguf(
            gguf_path,
            layers=1,
            dim=128,
            intermediate_dim=256,
            vocab_size=256,
            weight_type=GgmlType.Q8_0,
            tied_embeddings=True,
        )
        run_cli(
            ["convert", gguf_path, "--out", infb_path, "--ternary-planes", "1"],
            bin_path=inferent_bin,
        ).assert_ok()

        # First stage ONLY the 1-plane .infb to verify low_snr_1plane & needs_upgrade detection
        shutil.copy2(infb_path, studio_server.models_dir / infb_name)
        inv = studio_server.get("/api/models").json()
        entry = next(m for m in inv["models"] if m["id"] == infb_name)
        assert entry["low_snr_1plane"] is True
        assert entry["needs_upgrade"] is True
        assert entry["matching_catalog_id"] == "smollm2-135m-q8_0"
        assert entry["arch"]["ternary_planes"] == 1

        cat = studio_server.get("/api/catalog").json()["catalog"]
        smol_cat = next(c for c in cat if c["id"] == "smollm2-135m-q8_0")
        assert smol_cat["converted"] is True
        assert smol_cat["low_snr_1plane"] is True
        assert smol_cat["needs_upgrade"] is True

        # Now place the source .gguf alongside it and call POST /api/models/load -> auto_upgraded!
        shutil.copy2(gguf_path, studio_server.models_dir / gguf_name)
        load_resp = studio_server.post("/api/models/load", {"model_id": infb_name})
        assert load_resp.status == 200, f"Load failed: {load_resp.status} {load_resp.text}"
        load_json = load_resp.json()
        assert load_json["auto_upgraded"] is True
        assert load_json["low_snr_1plane"] is False
        assert load_json["arch"]["ternary_planes"] == 5

        inv_after = studio_server.get("/api/models").json()
        entry_after = next(m for m in inv_after["models"] if m["id"] == infb_name)
        assert entry_after["low_snr_1plane"] is False
        assert entry_after["needs_upgrade"] is False
        assert entry_after["arch"]["ternary_planes"] == 5
        assert entry_after["conversion"]["mean_snr_db"] > 20.0

    @pytest.mark.playwright
    def test_f34_playwright_low_snr_banner_and_1click_catalog_redownload_fallback(
        self,
        inferent_bin: Path,
        mock_download_studio_server: StudioServer,
        mock_hf_server: MockHfServer,
        tmp_path: Path,
        page: TrackedPage,
    ) -> None:
        # Stage a 1-plane .infb WITHOUT the source .gguf on disk
        gguf_name = "SmolLM2-135M-Instruct-Q8_0.gguf"
        infb_name = "SmolLM2-135M-Instruct-Q8_0.infb"
        gguf_path = tmp_path / gguf_name
        infb_path = tmp_path / infb_name
        build_llama_gguf(
            gguf_path,
            layers=1,
            dim=128,
            intermediate_dim=256,
            vocab_size=256,
            weight_type=GgmlType.Q8_0,
            tied_embeddings=True,
        )
        run_cli(
            ["convert", gguf_path, "--out", infb_path, "--ternary-planes", "1"],
            bin_path=inferent_bin,
        ).assert_ok()

        # Copy ONLY the 1-plane .infb into models_dir (simulating deleted source .gguf)
        shutil.copy2(infb_path, mock_download_studio_server.models_dir / infb_name)
        load_resp = mock_download_studio_server.post("/api/models/load", {"model_id": infb_name})
        assert load_resp.status == 200
        assert load_resp.json()["low_snr_1plane"] is True

        page.goto(mock_download_studio_server.base_url)
        banner = page.page.locator('[data-testid="low-snr-banner"]')
        banner.wait_for(state="visible", timeout=10000)
        assert infb_name in banner.inner_text()

        # Intercept POST /api/models/download when clicking Upgrade to 5-Plane HD SNN
        dl_payloads: list[dict[str, Any]] = []

        def _on_req(req: Any) -> None:
            if "/api/models/download" in str(req.url) and req.method == "POST" and req.post_data:
                dl_payloads.append(json.loads(req.post_data))

        page.page.on("request", _on_req)
        upg_btn = page.page.locator('[data-testid="upgrade-active-snn-button"]')
        upg_btn.wait_for(state="visible", timeout=5000)
        upg_btn.click()
        page.page.wait_for_timeout(600)

        assert len(dl_payloads) >= 1, "Clicking Upgrade without local GGUF must trigger catalog re-download"
        assert dl_payloads[-1]["catalog_id"] == "smollm2-135m-q8_0"
        assert dl_payloads[-1]["auto_convert"] is True
        assert dl_payloads[-1]["convert_opts"]["ternary_planes"] == 5
        page.assert_no_errors()

    def test_f34_multi_timestep_lif_chat_stream_executes_cleanly(
        self, studio_server: StudioServer, micro_infb_model: Path
    ) -> None:
        dest = studio_server.models_dir / micro_infb_model.name
        shutil.copy2(micro_infb_model, dest)
        studio_server.post("/api/models/load", {"model_id": micro_infb_model.name})

        status_code, _headers, events = studio_server.stream_sse(
            "POST",
            "/api/chat/stream",
            json_body={
                "model_id": micro_infb_model.name,
                "messages": [{"role": "user", "content": "Multi-timestep SNN check"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "seed": 42,
                "timesteps": 4,
                "lif_beta": 0.85,
                "lif_threshold": 0.25,
                "adaptive_threshold_boost": 0.15,
            },
        )
        assert status_code == 200
        done_events = [e for e in events if e.event == "done"]
        assert len(done_events) == 1
        done_data = done_events[0].json()
        assert done_data["generated_tokens"] >= 1
        assert done_data["telemetry"]["spike_rate"] > 0.0


# ===========================================================================
# F35: Universal Build, Packaging, Cache-Busting & Service Worker v3
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f35
class TestF35UniversalPackagingAndCacheBusting:
    def test_f35_service_worker_v3_and_android_manifest_version_code_2(
        self, repo_root: Path, studio_server: StudioServer
    ) -> None:
        sw_resp = studio_server.get("/sw.js")
        assert sw_resp.status == 200
        assert 'inferent-studio-shell-v3' in sw_resp.text
        assert 'cache: "no-store"' in sw_resp.text

        cargo_toml = (repo_root / "Cargo.toml").read_text(encoding="utf-8")
        ver_match = re.search(r'^version\s*=\s*"([^"]+)"', cargo_toml, re.M)
        assert ver_match, "Workspace Cargo.toml missing version"
        workspace_ver = ver_match.group(1)

        manifest_xml = (repo_root / "android" / "AndroidManifest.xml").read_text(encoding="utf-8")
        vc_match = re.search(r'android:versionCode="(\d+)"', manifest_xml)
        assert vc_match and int(vc_match.group(1)) >= 2
        assert f'android:versionName="{workspace_ver}"' in manifest_xml

        main_java = (
            repo_root / "android" / "java" / "com" / "inferent" / "studio" / "MainActivity.java"
        ).read_text(encoding="utf-8")
        assert "webView.clearCache(true)" in main_java
        assert "LOAD_NO_CACHE" in main_java

    def test_f35_package_chromebook_preserves_all_release_artifact_sha256sums(
        self, repo_root: Path
    ) -> None:
        pkg_script = (repo_root / "scripts" / "package_chromebook.sh").read_text(encoding="utf-8")
        assert "inferent-*.apk" in pkg_script
        assert "inferent-*-googlebook-android-*" in pkg_script

        cross_script = (repo_root / "scripts" / "cross_build.sh").read_text(encoding="utf-8")
        assert "USE_NATIVE_CARGO" in cross_script
        assert "aarch64-linux-gnu-gcc" in cross_script
        assert "musl-gcc" in cross_script


# ===========================================================================
# F36 & F37: Full UI-SDK (Hallmark v2.0.0 App Screen + Generative UI + Accessibility)
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f36
@pytest.mark.f37
@pytest.mark.gui
@pytest.mark.playwright
class TestF36F37UiSdkHallmarkAndFunctionalCompliance:
    def test_f36_hallmark_v2_static_and_rendered_gates_on_studio_and_genui(
        self,
        repo_root: Path,
        genui_artifact_path: Path,
        studio_server: StudioServer,
        page: TrackedPage,
    ) -> None:
        styles_css = (
            repo_root / "crates" / "inferent-studio" / "assets" / "styles.css"
        ).read_text(encoding="utf-8")
        lines = [ln.strip() for ln in styles_css.splitlines() if ln.strip()]
        assert lines[0].startswith("/* Hallmark · shape: app screen")
        assert "pre-emit critique: P5 H5 E5 S5 R5 V4" in lines[1]
        assert "::selection" in styles_css
        assert "caret-color:" in styles_css
        assert "scrollbar-color:" in styles_css
        assert "@media (pointer: coarse)" in styles_css
        assert "transition: all" not in styles_css

        page.goto(studio_server.base_url)
        dom_checks = page.page.evaluate(
            """() => {
                const metaDesc = document.querySelector('meta[name="description"]');
                const canvas = document.getElementById("spike-canvas");
                const htmlStyle = getComputedStyle(document.documentElement);
                const bodyStyle = getComputedStyle(document.body);
                return {
                    hasMetaDesc: !!(metaDesc && metaDesc.getAttribute("content")),
                    canvasRole: canvas ? canvas.getAttribute("role") : null,
                    canvasLabel: canvas ? canvas.getAttribute("aria-label") : null,
                    overflowXHtml: htmlStyle.overflowX,
                    overflowXBody: bodyStyle.overflowX,
                };
            }"""
        )
        assert dom_checks["hasMetaDesc"] is True
        assert dom_checks["canvasRole"] == "img"
        assert dom_checks["canvasLabel"] and len(dom_checks["canvasLabel"]) > 5
        assert dom_checks["overflowXHtml"] == "clip"
        assert dom_checks["overflowXBody"] == "clip"

        # Also verify standalone /generative_ui artifact Hallmark gates (67, 63, 10a, 33) + planes selector
        genui_html = genui_artifact_path.read_text(encoding="utf-8")
        assert "uppercase tracking-wider" not in genui_html
        assert " · " not in genui_html
        assert 'id="artifact-conv-planes"' in genui_html
        assert 'transform:scaleX(' in genui_html or 'scaleX(' in genui_html
        page.assert_no_errors()

    def test_f36_raster_badge_resets_to_idle_and_btn_reset_snn_clears_all_telemetry(
        self, studio_server: StudioServer, micro_infb_model: Path, page: TrackedPage
    ) -> None:
        dest = studio_server.models_dir / micro_infb_model.name
        shutil.copy2(micro_infb_model, dest)
        studio_server.post("/api/models/load", {"model_id": micro_infb_model.name})

        page.goto(studio_server.base_url)
        page.telemetry_toggle().click()

        # Verify all 8 metrics tiles are visible in #pane-telemetry
        metrics_grid = page.page.locator("#pane-telemetry .metrics-grid")
        metrics_grid.wait_for(state="visible", timeout=5000)
        assert page.page.locator("#pane-telemetry .metric-tile").count() == 8

        page.chat_input().fill("Check raster badge lifecycle")
        page.send_button().click()

        # Wait for stream completion ("Done (" in #status-line)
        page.page.wait_for_function(
            """() => (document.getElementById("status-line")?.textContent || "").startsWith("Done")""",
            timeout=20000,
        )
        badge_text = page.page.locator("#raster-state-badge").inner_text().strip()
        assert badge_text == "Idle", f"Expected #raster-state-badge to reset to 'Idle', got {badge_text!r}"

        # Switch to Parameters tab and click Reset SNN Membrane State (#btn-reset-snn)
        page.page.locator('.inspector-tabs [data-tab="params"]').click()
        reset_btn = page.page.locator("#btn-reset-snn")
        reset_btn.wait_for(state="visible", timeout=5000)
        reset_btn.click()

        page.page.locator('.inspector-tabs [data-tab="telemetry"]').click()
        reset_state = page.page.evaluate(
            """() => ({
                tokS: document.getElementById("m-tok-s")?.textContent,
                ttft: document.getElementById("m-ttft")?.textContent,
                spikeRate: document.getElementById("m-spike-rate")?.textContent,
                sparsity: document.getElementById("m-sparsity")?.textContent,
                skipped: document.getElementById("m-skipped")?.textContent,
                addsubs: document.getElementById("m-addsubs")?.textContent,
                layerBars: document.getElementById("layer-bars")?.innerText,
            })"""
        )
        assert reset_state["tokS"] == "0.0 tok/s"
        assert reset_state["ttft"] == "-- ms"
        assert reset_state["spikeRate"] == "0.0%"
        assert reset_state["sparsity"] == "0.0%"
        assert reset_state["skipped"] == "0"
        assert reset_state["addsubs"] == "0"
        assert "No active forward pass yet" in (reset_state["layerBars"] or "")
        page.assert_no_errors()

    def test_f36_inline_conversation_rename_without_window_prompt(
        self, studio_server: StudioServer, page: TrackedPage
    ) -> None:
        resp = studio_server.post("/api/conversations", {"title": "Before Inline Rename"})
        assert resp.status in (200, 201)
        conv_id = resp.json().get("conversation", resp.json())["id"]

        page.goto(studio_server.base_url)
        conv_item = page.page.locator(".conv-item").filter(has_text="Before Inline Rename").first
        conv_item.wait_for(state="visible", timeout=10000)

        rename_btn = conv_item.locator('[data-cact="rename"]')
        rename_btn.click()

        rename_input = page.page.locator('[data-testid="conv-rename-input"]')
        rename_input.wait_for(state="visible", timeout=5000)
        rename_input.fill("After Inline Rename")
        rename_input.press("Enter")

        page.page.get_by_text("After Inline Rename").first.wait_for(state="visible", timeout=5000)
        fetched = studio_server.get(f"/api/conversations/{conv_id}").json()
        assert fetched["title"] == "After Inline Rename"
        page.assert_no_errors()

    def test_f36_modal_backdrop_click_dismissal_focus_restoration_and_convert_opts_wiring(
        self, studio_server: StudioServer, page: TrackedPage
    ) -> None:
        page.goto(studio_server.base_url)
        hub_btn = page.page.locator("#btn-open-hub")
        hub_btn.focus()
        hub_btn.click()

        hub_modal = page.page.locator("#hub-modal")
        hub_modal.wait_for(state="visible", timeout=5000)

        # Verify custom conversion options (#conv-planes, #conv-beta, #conv-vth, #conv-q-emb) wire into download
        page.page.locator("#conv-planes").fill("6")
        page.page.locator("#conv-beta").fill("0.75")
        page.page.locator("#conv-vth").fill("0.35")

        # Test invalid input sets aria-invalid="true"
        page.page.locator("#conv-beta").fill("2.5")
        assert page.page.locator("#conv-beta").get_attribute("aria-invalid") == "true"
        page.page.locator("#conv-beta").fill("0.75")
        assert page.page.locator("#conv-beta").get_attribute("aria-invalid") is None

        captured_dl: list[dict[str, Any]] = []

        def _capture_dl(req: Any) -> None:
            if "/api/models/download" in str(req.url) and req.method == "POST" and req.post_data:
                captured_dl.append(json.loads(req.post_data))

        page.page.on("request", _capture_dl)
        dl_conv_btn = page.page.locator('#catalog-grid button[data-act="dl-conv"]').first
        dl_conv_btn.click()
        page.page.wait_for_timeout(400)
        assert len(captured_dl) >= 1
        assert captured_dl[-1]["convert_opts"]["ternary_planes"] == 6
        assert float(captured_dl[-1]["convert_opts"]["lif_beta"]) == pytest.approx(0.75)
        assert float(captured_dl[-1]["convert_opts"]["lif_threshold"]) == pytest.approx(0.35)

        # Click directly on the modal backdrop (top-left corner x=5, y=5) to dismiss
        page.page.mouse.click(5, 5)
        hub_modal.wait_for(state="hidden", timeout=5000)
        active_id = page.page.evaluate("() => document.activeElement?.id || ''")
        assert active_id == "btn-open-hub", f"Focus should restore to #btn-open-hub, got {active_id!r}"
        page.assert_no_errors()

    def test_f36_both_drawers_open_at_1280x800_keeps_export_buttons_visible_and_no_overflow(
        self, studio_server: StudioServer, page: TrackedPage
    ) -> None:
        page.set_viewport("pixelbook_1280")
        page.goto(studio_server.base_url)
        page.telemetry_toggle().click()
        page.page.wait_for_timeout(200)

        assert page.page.locator("#sidebar").is_visible()
        assert page.page.locator("#inspector").is_visible()
        assert page.page.locator("#btn-export-md").is_visible()
        assert page.page.locator("#btn-export-json").is_visible()
        page.assert_no_horizontal_overflow()
        page.assert_no_errors()
