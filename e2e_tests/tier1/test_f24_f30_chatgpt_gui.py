"""Tier 1 isolated feature tests for F24-F30 (ChatGPT Chromebook PWA GUI & REST conversations/params)."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest

from helpers.binary import run_cli
from helpers.browser import TrackedPage
from helpers.mock_hf_server import HfRepoFile, MockHfServer
from helpers.studio_server import StudioServer


def _stage_and_load_model(
    studio_server: StudioServer,
    infb_path: Path,
    dest_name: str | None = None,
    *,
    load: bool = True,
) -> str:
    target_name = dest_name or infb_path.name
    dest = studio_server.models_dir / target_name
    shutil.copy2(infb_path, dest)
    models = studio_server.get("/api/models").json()["models"]
    entry = next(
        m
        for m in models
        if target_name in str(m.get("id", "")) or str(m.get("filename", "")) == target_name
    )
    model_id = str(entry["id"])
    if load:
        resp = studio_server.post("/api/models/load", {"model_id": model_id})
        assert resp.status == 200, f"Failed to load {model_id}: {resp.status} {resp.text}"
    return model_id


def _create_conversation(
    studio_server: StudioServer,
    *,
    title: str,
    messages: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {"title": title}
    if messages is not None:
        body["messages"] = messages
    resp = studio_server.post("/api/conversations", body)
    assert resp.status in (200, 201), f"Create conversation failed: {resp.status} {resp.text}"
    data = resp.json()
    return data.get("conversation", data)


# ===========================================================================
# F24: Responsive ChatGPT-Style Layout & Chromebook Viewports
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f24
@pytest.mark.gui
@pytest.mark.playwright
class TestF24ResponsiveChatGptLayout:
    def test_f24_gui_loads_zero_errors_and_zero_external_cdns(
        self, studio_server: StudioServer, page: TrackedPage
    ) -> None:
        external_requests: list[str] = []

        def _track_req(req: Any) -> None:
            url = str(req.url)
            if url.startswith(("http://", "https://")):
                host = urlparse(url).hostname or ""
                if host not in ("127.0.0.1", "localhost", "::1"):
                    external_requests.append(url)

        page.page.on("request", _track_req)
        resp = page.goto(studio_server.base_url)
        assert resp is not None and resp.status == 200
        assert external_requests == [], f"Embedded GUI must be zero-CDN; fetched {external_requests}"
        page.assert_no_errors()

    def test_f24_chromebook_1366x768_layout_renders_without_overflow(
        self, studio_server: StudioServer, page: TrackedPage
    ) -> None:
        page.set_viewport("chromebook_1366")
        page.goto(studio_server.base_url)
        page.chat_input().wait_for(state="visible", timeout=10000)
        assert page.new_chat_button().is_visible()
        page.assert_no_horizontal_overflow()
        page.assert_no_errors()

    def test_f24_pixelbook_1280x800_and_split_768_responsive_layouts(
        self, studio_server: StudioServer, page: TrackedPage
    ) -> None:
        page.goto(studio_server.base_url)
        for preset in ("pixelbook_1280", "split_768"):
            page.set_viewport(preset)
            page.page.wait_for_timeout(150)
            page.assert_no_horizontal_overflow()
            assert page.chat_input().is_visible(), f"Composer not visible at {preset}"
        page.assert_no_errors()

    def test_f24_theme_toggle_persists_across_page_reload(
        self, studio_server: StudioServer, page: TrackedPage
    ) -> None:
        page.goto(studio_server.base_url)

        def _theme_state() -> dict[str, Any]:
            return page.page.evaluate(
                """() => ({
                    attr: document.documentElement.getAttribute("data-theme") || "",
                    cls: document.documentElement.className || "",
                    bg: getComputedStyle(document.body).backgroundColor,
                    storage: Object.assign({}, window.localStorage)
                })"""
            )

        before = _theme_state()
        toggle = page.theme_toggle()
        toggle.wait_for(state="visible", timeout=10000)
        toggle.click()
        page.page.wait_for_timeout(150)
        after = _theme_state()
        assert (after["attr"], after["cls"], after["bg"]) != (
            before["attr"],
            before["cls"],
            before["bg"],
        ), f"Theme toggle did not change theme state: before={before}, after={after}"

        page.page.reload(wait_until="networkidle")
        reloaded = _theme_state()
        assert (reloaded["attr"], reloaded["cls"], reloaded["bg"]) == (
            after["attr"],
            after["cls"],
            after["bg"],
        ), f"Toggled theme did not persist after reload: after={after}, reloaded={reloaded}"
        page.assert_no_errors()

    def test_f24_static_assets_styles_css_and_app_js_served_embedded(
        self, studio_server: StudioServer
    ) -> None:
        css = studio_server.get("/styles.css")
        assert css.status == 200
        assert "text/css" in (css.header("content-type") or "").lower()
        assert len(css.body) > 100

        js = studio_server.get("/app.js")
        assert js.status == 200
        assert "javascript" in (js.header("content-type") or "").lower()
        assert len(js.body) > 100


# ===========================================================================
# F25: Conversation Sidebar (CRUD, Search, Export, Persistence)
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f25
@pytest.mark.gui
class TestF25ConversationSidebarCrudExport:
    def test_f25_api_conversation_create_list_get_patch_delete_crud(
        self, studio_server: StudioServer
    ) -> None:
        created = _create_conversation(studio_server, title="Initial Chat")
        conv_id = str(created["id"])

        listed = studio_server.get("/api/conversations")
        assert listed.status == 200
        raw_list = listed.json()
        convs = raw_list if isinstance(raw_list, list) else raw_list.get("conversations", [])
        assert any(str(c["id"]) == conv_id for c in convs)

        fetched = studio_server.get(f"/api/conversations/{conv_id}")
        assert fetched.status == 200
        assert fetched.json().get("title") == "Initial Chat"

        patched = studio_server.patch(f"/api/conversations/{conv_id}", {"title": "Renamed Chat"})
        assert patched.status == 200
        assert studio_server.get(f"/api/conversations/{conv_id}").json().get("title") == "Renamed Chat"

        deleted = studio_server.delete(f"/api/conversations/{conv_id}")
        assert deleted.status == 200
        assert studio_server.get(f"/api/conversations/{conv_id}").status == 404

    def test_f25_api_conversation_persists_to_disk_as_json(
        self, studio_server: StudioServer, data_dir: Path
    ) -> None:
        _create_conversation(studio_server, title="Chromebook Notes")
        conv_dir = data_dir / "conversations"
        json_files = list(conv_dir.glob("*.json")) if conv_dir.is_dir() else list(data_dir.rglob("*.json"))
        assert json_files, f"Expected persisted conversation JSON file under {data_dir}"
        contents = [f.read_text(encoding="utf-8") for f in json_files]
        assert any("Chromebook Notes" in c for c in contents)

    def test_f25_api_conversation_export_markdown_and_json(
        self, studio_server: StudioServer
    ) -> None:
        conv = _create_conversation(
            studio_server,
            title="Export Topic",
            messages=[
                {"role": "user", "content": "Explain 1.58-bit weights"},
                {"role": "assistant", "content": "Ternary weights use {-1, 0, +1}."},
            ],
        )
        conv_id = str(conv["id"])

        md_resp = studio_server.get(f"/api/conversations/{conv_id}/export?format=md")
        assert md_resp.status == 200
        assert "Export Topic" in md_resp.text or "1.58-bit" in md_resp.text

        json_resp = studio_server.get(f"/api/conversations/{conv_id}/export?format=json")
        assert json_resp.status == 200
        exported = json_resp.json()
        assert str(exported.get("id")) == conv_id
        assert isinstance(exported.get("messages"), list) and len(exported["messages"]) >= 2

    @pytest.mark.playwright
    def test_f25_playwright_sidebar_new_chat_and_switch(
        self, studio_server: StudioServer, page: TrackedPage
    ) -> None:
        _create_conversation(
            studio_server,
            title="Alpha Discussion",
            messages=[{"role": "user", "content": "Alpha message body"}],
        )
        _create_conversation(
            studio_server,
            title="Beta Discussion",
            messages=[{"role": "user", "content": "Beta message body"}],
        )
        page.goto(studio_server.base_url)

        alpha = page.page.get_by_text("Alpha Discussion").first
        beta = page.page.get_by_text("Beta Discussion").first
        alpha.wait_for(state="visible", timeout=10000)
        beta.wait_for(state="visible", timeout=10000)

        alpha.click()
        page.page.get_by_text("Alpha message body").first.wait_for(state="visible", timeout=5000)

        beta.click()
        page.page.get_by_text("Beta message body").first.wait_for(state="visible", timeout=5000)

        page.new_chat_button().click()
        page.assert_no_errors()

    @pytest.mark.playwright
    def test_f25_playwright_sidebar_search_filters_conversations(
        self, studio_server: StudioServer, page: TrackedPage
    ) -> None:
        _create_conversation(studio_server, title="Quantum SNN")
        _create_conversation(studio_server, title="Recipe Notes")
        page.goto(studio_server.base_url)

        search = (
            page.page.locator('[data-testid="conversation-search"]')
            .or_(page.page.get_by_role("searchbox"))
            .or_(page.page.get_by_placeholder(re.compile(r"search", re.I)))
            .first
        )
        search.wait_for(state="visible", timeout=10000)
        search.fill("Quantum")
        page.page.wait_for_timeout(150)

        assert page.page.get_by_text("Quantum SNN").first.is_visible()
        assert not page.page.get_by_text("Recipe Notes").first.is_visible()
        page.assert_no_errors()


# ===========================================================================
# F26: Message Thread, XSS-Safe Markdown/Code Rendering, Streaming & Actions
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f26
@pytest.mark.gui
@pytest.mark.playwright
class TestF26MessageThreadMarkdownAndActions:
    def test_f26_send_message_streams_assistant_bubble_and_telemetry_pill(
        self, studio_server: StudioServer, micro_infb_model: Path, page: TrackedPage
    ) -> None:
        _stage_and_load_model(studio_server, micro_infb_model)
        page.goto(studio_server.base_url)

        page.chat_input().fill("Hello SNN")
        page.send_button().click()

        page.page.get_by_text("Hello SNN").first.wait_for(state="visible", timeout=10000)
        assistant_msg = (
            page.page.locator('[data-testid="message-assistant"], [data-role="assistant"], .message-assistant')
            .last
        )
        assistant_msg.wait_for(state="visible", timeout=20000)
        page.page.wait_for_function(
            """() => {
                const els = document.querySelectorAll('[data-testid="message-assistant"], [data-role="assistant"], .message-assistant');
                if (!els.length) return false;
                return (els[els.length - 1].innerText || "").trim().length > 0;
            }""",
            timeout=20000,
        )
        body_text = page.page.locator("body").inner_text().lower()
        assert re.search(r"tok/s|sparsity|ttft|spike", body_text), (
            f"Expected telemetry pill text in UI after streaming turn; got:\n{body_text[:1000]}"
        )
        page.assert_no_errors()

    def test_f26_markdown_headings_lists_and_fenced_code_with_copy_button(
        self, studio_server: StudioServer, page: TrackedPage
    ) -> None:
        md_content = (
            "# SNN Overview\n\n"
            "- Ternary weights\n"
            "- Event-driven spikes\n\n"
            "```rust\n"
            "fn main() { println!(\"inferent\"); }\n"
            "```\n"
        )
        _create_conversation(
            studio_server,
            title="Markdown Demo",
            messages=[
                {"role": "user", "content": "Show Rust example"},
                {"role": "assistant", "content": md_content},
            ],
        )
        page.goto(studio_server.base_url)
        page.page.get_by_text("Markdown Demo").first.click()

        page.page.locator("pre code").first.wait_for(state="visible", timeout=10000)
        assert page.page.locator("h1, h2").filter(has_text="SNN Overview").first.is_visible()
        assert page.page.locator("ul li").filter(has_text="Ternary weights").first.is_visible()
        assert "fn main()" in page.page.locator("pre code").first.inner_text()
        copy_btn = page.page.get_by_role("button", name=re.compile(r"copy", re.I)).first
        assert copy_btn.is_visible()
        page.assert_no_errors()

    def test_f26_assistant_message_exposes_copy_and_regenerate_actions(
        self, studio_server: StudioServer, micro_infb_model: Path, page: TrackedPage
    ) -> None:
        _stage_and_load_model(studio_server, micro_infb_model)
        page.goto(studio_server.base_url)
        page.chat_input().fill("Prompt for regenerate")
        page.send_button().click()

        regen_btn = (
            page.page.locator('[data-testid="regenerate-button"]')
            .or_(page.page.get_by_role("button", name=re.compile(r"regenerate", re.I)))
            .first
        )
        regen_btn.wait_for(state="visible", timeout=20000)
        copy_btn = page.page.get_by_role("button", name=re.compile(r"copy", re.I)).first
        assert copy_btn.is_visible()

        stream_hits: list[str] = []
        page.page.on("request", lambda r: stream_hits.append(r.url) if "/api/chat/stream" in r.url else None)
        regen_btn.click()
        page.page.wait_for_timeout(1500)
        assert len(stream_hits) >= 1, "Clicking Regenerate must trigger a fresh /api/chat/stream request"
        page.assert_no_errors()

    def test_f26_user_message_edit_and_resend_updates_thread(
        self, studio_server: StudioServer, micro_infb_model: Path, page: TrackedPage
    ) -> None:
        _stage_and_load_model(studio_server, micro_infb_model)
        page.goto(studio_server.base_url)
        page.chat_input().fill("Original user prompt")
        page.send_button().click()

        edit_btn = (
            page.page.locator('[data-testid="edit-message-button"]')
            .or_(page.page.get_by_role("button", name=re.compile(r"\bedit\b", re.I)))
            .first
        )
        edit_btn.wait_for(state="visible", timeout=20000)
        edit_btn.click()

        editor = (
            page.page.locator('[data-testid="edit-message-input"]')
            .or_(page.page.locator("main textarea").first)
            .first
        )
        editor.wait_for(state="visible", timeout=5000)
        editor.fill("Edited user prompt")

        resend_btn = (
            page.page.locator('[data-testid="resend-button"]')
            .or_(page.page.get_by_role("button", name=re.compile(r"save|resend|submit|send", re.I)))
            .first
        )
        resend_btn.click()
        page.page.get_by_text("Edited user prompt").first.wait_for(state="visible", timeout=15000)
        page.assert_no_errors()

    def test_f26_stop_button_visible_and_clickable_during_streaming(
        self, inferent_bin: Path, studio_server: StudioServer, tmp_path: Path, page: TrackedPage
    ) -> None:
        # Use a slightly larger micro-LLM (4 layers x 128 dim) so streaming lasts long enough to click Stop
        gguf = tmp_path / "stop_micro.gguf"
        infb = tmp_path / "stop_micro.infb"
        run_cli(
            ["init-llm", "--out", gguf, "--layers", "4", "--dim", "128", "--vocab", "512"],
            bin_path=inferent_bin,
        ).assert_ok()
        run_cli(["convert", gguf, "--out", infb], bin_path=inferent_bin).assert_ok()
        _stage_and_load_model(studio_server, infb)

        stop_requests: list[str] = []
        page.page.on("request", lambda r: stop_requests.append(r.url) if "/api/chat/stop" in r.url else None)

        page.goto(studio_server.base_url)
        page.chat_input().fill("Write a long explanation of spiking neural networks.")
        page.send_button().click()

        stop_btn = page.stop_button()
        stop_btn.wait_for(state="visible", timeout=10000)
        stop_btn.click()
        page.send_button().wait_for(state="visible", timeout=10000)
        assert len(stop_requests) >= 1, "Clicking Stop button must invoke POST /api/chat/stop"
        assert page.chat_input().is_enabled()
        page.assert_no_errors()


# ===========================================================================
# F27: Header Model Switcher & Dedicated Model Hub / SNN Converter UI
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f27
@pytest.mark.gui
@pytest.mark.playwright
class TestF27ModelSwitcherAndModelHubUi:
    def test_f27_model_hub_displays_curated_catalog_with_ram_badges(
        self, studio_server: StudioServer, page: TrackedPage
    ) -> None:
        page.goto(studio_server.base_url)
        page.model_hub_tab().click()

        page.page.get_by_text(re.compile(r"SmolLM2-135M", re.I)).first.wait_for(
            state="visible", timeout=10000
        )
        hub_text = page.page.locator("body").inner_text()
        assert re.search(r"Qwen2\.5-0\.5B|Qwen3-0\.6B|TinyLlama", hub_text, re.I)
        assert re.search(r"recommended|fits|tight|exceeds", hub_text, re.I)
        page.assert_no_errors()

    def test_f27_model_hub_offline_micro_llm_button_generates_and_converts(
        self, studio_server: StudioServer, models_dir: Path, page: TrackedPage
    ) -> None:
        page.goto(studio_server.base_url)
        page.model_hub_tab().click()

        gen_btn = (
            page.page.locator('[data-testid="generate-micro-button"]')
            .or_(page.page.get_by_role("button", name=re.compile(r"micro[- ]?llm|generate.*micro", re.I)))
            .first
        )
        gen_btn.wait_for(state="visible", timeout=10000)
        gen_btn.click()

        page.page.wait_for_function(
            """async () => {
                const r = await fetch("/api/models");
                const j = await r.json();
                return (j.models || []).some(m => String(m.id || m.filename || "").endsWith(".infb"));
            }""",
            timeout=30000,
        )
        assert list(models_dir.glob("*.infb")), "Offline micro-LLM button must produce a converted .infb"
        page.assert_no_errors()

    def test_f27_header_model_switcher_hot_swaps_active_model(
        self, studio_server: StudioServer, micro_infb_model: Path, page: TrackedPage
    ) -> None:
        id1 = _stage_and_load_model(studio_server, micro_infb_model, "model_one.infb", load=True)
        id2 = _stage_and_load_model(studio_server, micro_infb_model, "model_two.infb", load=False)

        page.goto(studio_server.base_url)
        switcher = page.model_switcher()
        switcher.wait_for(state="visible", timeout=10000)
        switcher.select_option(value=id2)

        page.page.wait_for_function(
            """async (expectedId) => {
                const r = await fetch("/api/health");
                const j = await r.json();
                return j.loaded === true && j.active_model_id === expectedId;
            }""",
            arg=id2,
            timeout=15000,
        )
        assert id1 != id2
        assert studio_server.get("/api/health").json()["active_model_id"] == id2
        page.assert_no_errors()

    def test_f27_model_hub_shows_conversion_analytics_and_disk_usage(
        self, studio_server: StudioServer, micro_infb_model: Path, page: TrackedPage
    ) -> None:
        _stage_and_load_model(studio_server, micro_infb_model, "analytics_demo.infb", load=False)
        page.goto(studio_server.base_url)
        page.model_hub_tab().click()

        page.page.get_by_text(re.compile(r"analytics_demo", re.I)).first.wait_for(
            state="visible", timeout=10000
        )
        text = page.page.locator("body").inner_text()
        assert re.search(r"KB|MB|GB|MiB|KiB|bytes|disk|storage", text, re.I)
        page.assert_no_errors()

    def test_f27_model_hub_custom_hf_repo_resolve_and_cleanup_controls(
        self,
        mock_download_studio_server: StudioServer,
        mock_hf_server: MockHfServer,
        micro_infb_model: Path,
        page: TrackedPage,
    ) -> None:
        mock_hf_server.register_hf_repo(
            "org",
            "demo",
            [HfRepoFile("resolved-chromebook-q8_0.gguf", 65536, lfs_sha256="9" * 64)],
            gated=False,
        )
        _stage_and_load_model(mock_download_studio_server, micro_infb_model, "cleanup_target.infb", load=False)

        page.goto(mock_download_studio_server.base_url)
        page.model_hub_tab().click()

        repo_input = (
            page.page.locator('[data-testid="hf-repo-input"]')
            .or_(page.page.get_by_placeholder(re.compile(r"owner\/repo|hugging|repo", re.I)))
            .or_(page.page.get_by_label(re.compile(r"repo|hugging", re.I)))
            .first
        )
        repo_input.wait_for(state="visible", timeout=10000)
        repo_input.fill("org/demo")

        resolve_btn = (
            page.page.locator('[data-testid="hf-resolve-button"]')
            .or_(page.page.get_by_role("button", name=re.compile(r"resolve|fetch|inspect repo", re.I)))
            .first
        )
        resolve_btn.click()

        page.page.get_by_text("resolved-chromebook-q8_0.gguf").first.wait_for(
            state="visible", timeout=10000
        )
        del_btn = page.page.get_by_role("button", name=re.compile(r"delete|remove", re.I)).first
        assert del_btn.is_visible()
        page.assert_no_errors()


# ===========================================================================
# F28: System Prompt, Sampling & SNN LIF Parameters Panel
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f28
@pytest.mark.gui
class TestF28SystemPromptSamplingAndLifPanel:
    @pytest.mark.playwright
    def test_f28_playwright_params_panel_opens_and_displays_sampling_and_lif_controls(
        self, studio_server: StudioServer, page: TrackedPage
    ) -> None:
        page.goto(studio_server.base_url)
        page.params_toggle().click()
        page.page.wait_for_timeout(200)

        panel_text = page.page.locator("body").inner_text().lower()
        for kw in ("system", "temperature", "top", "seed", "beta", "threshold"):
            assert kw in panel_text, f"Parameters panel missing control label {kw!r}"
        page.assert_no_errors()

    @pytest.mark.playwright
    def test_f28_playwright_adjusting_system_prompt_and_seed_applies_to_chat_request(
        self, studio_server: StudioServer, micro_infb_model: Path, page: TrackedPage
    ) -> None:
        _stage_and_load_model(studio_server, micro_infb_model)
        captured_bodies: list[dict[str, Any]] = []

        def _capture_stream(req: Any) -> None:
            if "/api/chat/stream" in str(req.url) and req.method == "POST":
                raw = req.post_data
                if raw:
                    captured_bodies.append(json.loads(raw))

        page.page.on("request", _capture_stream)
        page.goto(studio_server.base_url)
        page.params_toggle().click()

        sys_input = (
            page.page.locator('[data-testid="system-prompt-input"]')
            .or_(page.page.get_by_label(re.compile(r"system prompt", re.I)))
            .or_(page.page.get_by_placeholder(re.compile(r"system", re.I)))
            .first
        )
        sys_input.wait_for(state="visible", timeout=10000)
        sys_input.fill("Be terse.")

        seed_input = (
            page.page.locator('[data-testid="seed-input"]')
            .or_(page.page.get_by_label(re.compile(r"\bseed\b", re.I)))
            .first
        )
        seed_input.fill("42")

        temp_input = (
            page.page.locator('[data-testid="temperature-input"]')
            .or_(page.page.get_by_label(re.compile(r"temperature", re.I)))
            .first
        )
        temp_input.fill("0")

        page.chat_input().fill("Hello params")
        page.send_button().click()
        page.page.wait_for_timeout(1500)

        assert captured_bodies, "No POST /api/chat/stream request was captured"
        req_json = captured_bodies[-1]
        assert req_json.get("system") == "Be terse."
        assert int(req_json.get("seed")) == 42
        assert float(req_json.get("temperature")) == pytest.approx(0.0)
        page.assert_no_errors()

    @pytest.mark.playwright
    def test_f28_playwright_switching_snn_mode_hybrid_to_strict_persists_in_request(
        self, studio_server: StudioServer, micro_infb_model: Path, page: TrackedPage
    ) -> None:
        _stage_and_load_model(studio_server, micro_infb_model)
        captured: list[dict[str, Any]] = []

        def _capture(req: Any) -> None:
            if "/api/chat/stream" in str(req.url) and req.method == "POST" and req.post_data:
                captured.append(json.loads(req.post_data))

        page.page.on("request", _capture)
        page.goto(studio_server.base_url)
        page.params_toggle().click()

        mode_select = (
            page.page.locator('[data-testid="snn-mode-select"]')
            .or_(page.page.get_by_label(re.compile(r"snn mode|execution mode", re.I)))
            .first
        )
        mode_select.wait_for(state="visible", timeout=10000)
        mode_select.select_option(value="strict")

        page.chat_input().fill("Strict spike test")
        page.send_button().click()
        page.page.wait_for_timeout(1500)

        assert captured, "No /api/chat/stream request sent"
        assert str(captured[-1].get("snn_mode", "")).lower() == "strict"
        page.assert_no_errors()

    def test_f28_api_load_applies_custom_lif_beta_and_threshold(
        self, studio_server: StudioServer, micro_infb_model: Path
    ) -> None:
        model_id = _stage_and_load_model(studio_server, micro_infb_model, load=False)
        resp = studio_server.post(
            "/api/models/load",
            {
                "model_id": model_id,
                "lif_beta": 0.72,
                "lif_threshold": 0.65,
                "snn_mode": "hybrid",
            },
        )
        assert resp.status == 200, f"Custom LIF load failed: {resp.status} {resp.text}"
        body = resp.json()
        tel_or_cfg = body.get("telemetry", body.get("lif", body))
        serialized = json.dumps(body)
        assert "0.72" in serialized or float(tel_or_cfg.get("lif_beta", 0.0)) == pytest.approx(0.72, abs=1e-3)
        assert "0.65" in serialized or float(tel_or_cfg.get("lif_threshold", 0.0)) == pytest.approx(0.65, abs=1e-3)

    def test_f28_api_rejects_out_of_range_lif_parameters(
        self, studio_server: StudioServer, micro_infb_model: Path
    ) -> None:
        model_id = _stage_and_load_model(studio_server, micro_infb_model, load=False)
        bad_beta = studio_server.post(
            "/api/models/load", {"model_id": model_id, "lif_beta": 1.5}
        )
        assert bad_beta.status in (400, 422), f"Expected 400/422 for lif_beta=1.5, got {bad_beta.status}"

        bad_thresh = studio_server.post(
            "/api/models/load", {"model_id": model_id, "lif_threshold": -0.1}
        )
        assert bad_thresh.status in (400, 422), f"Expected 400/422 for lif_threshold=-0.1, got {bad_thresh.status}"


# ===========================================================================
# F29: Live SNN Telemetry & <canvas> Spike Raster Visualizer Drawer
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f29
@pytest.mark.gui
@pytest.mark.playwright
class TestF29LiveSnnTelemetryAndSpikeCanvas:
    def test_f29_telemetry_drawer_shows_honest_idle_state_before_inference(
        self, studio_server: StudioServer, page: TrackedPage
    ) -> None:
        page.goto(studio_server.base_url)
        page.telemetry_toggle().click()
        page.page.wait_for_timeout(200)
        text = page.page.locator("body").inner_text()
        assert re.search(r"idle|send a message|no active|waiting", text, re.I), (
            f"Telemetry drawer must show honest idle empty state before inference; got:\n{text[:800]}"
        )
        page.assert_no_errors()

    def test_f29_spike_raster_canvas_renders_non_blank_pixels_during_chat(
        self, studio_server: StudioServer, micro_infb_model: Path, page: TrackedPage
    ) -> None:
        _stage_and_load_model(studio_server, micro_infb_model)
        page.goto(studio_server.base_url)
        page.telemetry_toggle().click()
        page.spike_canvas().wait_for(state="visible", timeout=10000)

        page.chat_input().fill("Trigger spike raster")
        page.send_button().click()
        page.page.wait_for_timeout(2500)

        stats = page.assert_canvas_non_blank('canvas[data-testid="spike-canvas"], canvas')
        assert stats["unique_colors"] >= 2
        page.assert_no_errors()

    def test_f29_spike_raster_canvas_updates_across_turns(
        self, studio_server: StudioServer, micro_infb_model: Path, page: TrackedPage
    ) -> None:
        _stage_and_load_model(studio_server, micro_infb_model)
        page.goto(studio_server.base_url)
        page.telemetry_toggle().click()
        page.spike_canvas().wait_for(state="visible", timeout=10000)

        before = page.canvas_pixel_stats('canvas[data-testid="spike-canvas"], canvas')
        page.chat_input().fill("First telemetry turn")
        page.send_button().click()
        page.page.wait_for_timeout(2500)
        after = page.canvas_pixel_stats('canvas[data-testid="spike-canvas"], canvas')

        page.assert_canvas_changed(before, after)
        page.assert_no_errors()

    def test_f29_telemetry_drawer_displays_numeric_readouts_from_real_stream(
        self, studio_server: StudioServer, micro_infb_model: Path, page: TrackedPage
    ) -> None:
        _stage_and_load_model(studio_server, micro_infb_model)
        page.goto(studio_server.base_url)
        page.telemetry_toggle().click()

        page.chat_input().fill("Show numeric readouts")
        page.send_button().click()
        page.page.wait_for_timeout(2500)

        text = page.page.locator("body").inner_text()
        assert re.search(r"\d+(\.\d+)?\s*tok/s", text, re.I)
        assert re.search(r"ttft", text, re.I)
        assert re.search(r"sparsity|spike", text, re.I)
        assert re.search(r"avx512|avx2|neon|scalar", text, re.I)
        page.assert_no_errors()

    def test_f29_telemetry_drawer_renders_per_layer_sparsity_visualization(
        self, studio_server: StudioServer, micro_infb_model: Path, page: TrackedPage
    ) -> None:
        _stage_and_load_model(studio_server, micro_infb_model)
        page.goto(studio_server.base_url)
        page.telemetry_toggle().click()

        page.chat_input().fill("Layer bars probe")
        page.send_button().click()
        page.page.wait_for_timeout(2500)

        text = page.page.locator("body").inner_text()
        assert re.search(r"layer\s*0|L0", text, re.I) and re.search(r"layer\s*1|L1", text, re.I), (
            f"Expected per-layer telemetry indicators for 2-layer model; got:\n{text[:1000]}"
        )
        page.assert_no_errors()


# ===========================================================================
# F30: Keyboard Shortcuts, Empty States & Guided First-Run Onboarding
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f30
@pytest.mark.gui
@pytest.mark.playwright
class TestF30KeyboardShortcutsAndOnboarding:
    def test_f30_zero_model_first_run_shows_guided_onboarding_options(
        self, studio_server: StudioServer, page: TrackedPage
    ) -> None:
        page.goto(studio_server.base_url)
        body_text = page.page.locator("body").inner_text()
        assert re.search(r"SmolLM2-135M", body_text, re.I), (
            "Zero-model first-run onboarding must offer curated SmolLM2-135M starter download"
        )
        assert re.search(r"micro[- ]?llm|offline", body_text, re.I), (
            "Zero-model first-run onboarding must offer instant offline Micro-LLM option"
        )
        page.assert_no_errors()

    def test_f30_enter_sends_and_shift_enter_inserts_newline(
        self, studio_server: StudioServer, micro_infb_model: Path, page: TrackedPage
    ) -> None:
        _stage_and_load_model(studio_server, micro_infb_model)
        page.goto(studio_server.base_url)

        inp = page.chat_input()
        inp.click()
        page.page.keyboard.type("Line1")
        page.page.keyboard.press("Shift+Enter")
        page.page.keyboard.type("Line2")
        assert inp.input_value() == "Line1\nLine2"

        page.page.keyboard.press("Enter")
        page.page.wait_for_timeout(500)
        assert inp.input_value().strip() == ""
        page.page.get_by_text("Line1").first.wait_for(state="visible", timeout=10000)
        page.assert_no_errors()

    def test_f30_ctrl_k_opens_search_or_new_chat_shortcut(
        self, studio_server: StudioServer, page: TrackedPage
    ) -> None:
        page.goto(studio_server.base_url)
        page.page.evaluate("() => { if (document.activeElement) document.activeElement.blur(); }")
        assert page.page.evaluate("() => document.activeElement?.tagName") == "BODY"

        page.page.keyboard.press("Control+k")
        page.page.wait_for_timeout(150)
        active_tag = page.page.evaluate(
            "() => ({ tag: document.activeElement?.tagName, type: document.activeElement?.getAttribute('type') || '' })"
        )
        assert (
            active_tag["tag"] in ("INPUT", "TEXTAREA")
            or page.page.locator('[role="dialog"]').is_visible()
        ), f"Ctrl+K did not focus search/composer or open command dialog (active={active_tag})"
        page.assert_no_errors()

    def test_f30_ctrl_slash_opens_keyboard_shortcuts_help_modal(
        self, studio_server: StudioServer, page: TrackedPage
    ) -> None:
        page.goto(studio_server.base_url)
        page.page.keyboard.press("Control+/")
        dialog = (
            page.page.locator('[data-testid="shortcuts-modal"]')
            .or_(page.page.get_by_role("dialog"))
            .first
        )
        dialog.wait_for(state="visible", timeout=5000)
        dlg_text = dialog.inner_text()
        assert "Enter" in dlg_text and "Shift" in dlg_text and "Escape" in dlg_text
        page.page.keyboard.press("Escape")
        dialog.wait_for(state="hidden", timeout=5000)
        page.assert_no_errors()

    def test_f30_escape_closes_open_drawer_or_modal(
        self, studio_server: StudioServer, page: TrackedPage
    ) -> None:
        page.goto(studio_server.base_url)
        page.params_toggle().click()
        drawer = (
            page.page.locator('[data-testid="params-drawer"], [data-testid="inspector-drawer"]')
            .or_(page.page.locator('[data-testid="system-prompt-input"]'))
            .or_(page.page.get_by_label(re.compile(r"system prompt", re.I)))
            .first
        )
        drawer.wait_for(state="visible", timeout=5000)
        page.page.keyboard.press("Escape")
        drawer.wait_for(state="hidden", timeout=5000)
        page.assert_no_errors()
