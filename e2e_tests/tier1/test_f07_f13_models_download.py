"""Tier 1 isolated feature tests for F7-F13 (Catalog, Downloads, Auto-Convert, HF Resolver, Micro-LLM, SHA-256, Storage)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from helpers.binary import (
    parse_infb_header,
    read_infb_metadata_json,
    run_cli,
    sha256_file,
)
from helpers.gguf_builder import build_llama_gguf
from helpers.mock_hf_server import HfRepoFile, MockHfServer
from helpers.studio_server import SseEvent, StudioServer


def _unwrap_list(payload: Any, keys: tuple[str, ...]) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for k in keys:
            if isinstance(payload.get(k), list):
                return payload[k]
    raise AssertionError(f"Expected list or dict with one of {keys}, got {type(payload).__name__}: {payload!r}")


def _job_succeeded(job: dict[str, Any]) -> bool:
    st = str(job.get("status", job.get("state", ""))).lower()
    return st in {"completed", "succeeded", "ready", "done"}


def _job_failed(job: dict[str, Any]) -> bool:
    st = str(job.get("status", job.get("state", ""))).lower()
    return st in {"failed", "error"}


def _job_cancelled(job: dict[str, Any]) -> bool:
    st = str(job.get("status", job.get("state", ""))).lower()
    return st in {"cancelled", "canceled"}


# ===========================================================================
# F7: Curated Chromebook-Ready GGUF Catalog
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f7
class TestF07CuratedChromebookCatalog:
    def test_f07_cli_models_catalog_json_lists_verified_models(
        self, inferent_bin: Path
    ) -> None:
        res = run_cli(["models", "catalog", "--json"], bin_path=inferent_bin).assert_ok(
            "inferent models catalog --json"
        )
        entries = _unwrap_list(res.json(), ("catalog", "models", "items"))
        ids = {str(e["id"]).lower() for e in entries}
        expected_ids = {
            "smollm2-135m-q8_0",
            "smollm2-360m-q8_0",
            "qwen2.5-0.5b-q4_0",
            "qwen3-0.6b-q8_0",
            "tinyllama-1.1b-q4_0",
            "stories-15m-q8_0",
            "tinystories-656k-q8_0",
        }
        missing = expected_ids - ids
        assert not missing, f"Curated catalog missing verified IDs: {sorted(missing)} (got {sorted(ids)})"

    def test_f07_api_catalog_returns_complete_model_metadata(
        self, studio_server: StudioServer
    ) -> None:
        resp = studio_server.get("/api/catalog")
        assert resp.status == 200
        entries = _unwrap_list(resp.json(), ("catalog", "models", "items"))
        assert len(entries) >= 7
        for item in entries:
            assert item.get("id")
            assert item.get("name")
            assert item.get("repo")
            assert str(item.get("filename", "")).endswith(".gguf")
            assert str(item.get("url", "")).startswith("https://")
            assert int(item["size_bytes"]) > 0
            lic = str(item.get("license", "")).lower()
            assert "apache" in lic or "mit" in lic, f"Unexpected license {lic!r} for {item['id']}"
            assert item.get("ram_fit") or item.get("fit") or item.get("ram_badge")

    def test_f07_catalog_contains_verified_lfs_sha256_digests(
        self, studio_server: StudioServer
    ) -> None:
        resp = studio_server.get("/api/catalog")
        assert resp.status == 200
        entries = {
            str(e["id"]).lower(): e
            for e in _unwrap_list(resp.json(), ("catalog", "models", "items"))
        }
        smol = entries["smollm2-135m-q8_0"]
        assert int(smol["size_bytes"]) == 144811360
        smol_hash = str(smol.get("sha256") or smol.get("expected_sha256") or "").lower()
        assert smol_hash == "5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83"

        stories = entries["stories-15m-q8_0"]
        stories_hash = str(stories.get("sha256") or stories.get("expected_sha256") or "").lower()
        assert stories_hash == "2eda49203f2f044f3dddf29a7dd7cc861ef5a0340f518a19613d73ba6d9c06b6"

    def test_f07_catalog_works_completely_offline(self, inferent_bin: Path) -> None:
        res = run_cli(
            ["models", "catalog", "--json"],
            bin_path=inferent_bin,
            env={
                "HTTP_PROXY": "http://127.0.0.1:1",
                "HTTPS_PROXY": "http://127.0.0.1:1",
                "NO_PROXY": "",
            },
            timeout=5.0,
        ).assert_ok("offline catalog")
        assert res.duration_s < 4.0
        entries = _unwrap_list(res.json(), ("catalog", "models", "items"))
        assert len(entries) >= 7

    def test_f07_catalog_tracks_local_downloaded_and_converted_status(
        self, studio_server: StudioServer
    ) -> None:
        resp = studio_server.get("/api/catalog")
        assert resp.status == 200
        entries = _unwrap_list(resp.json(), ("catalog", "models", "items"))
        assert entries
        for item in entries:
            assert item.get("downloaded", False) is False
            assert item.get("converted", False) is False


# ===========================================================================
# F8: One-Click Streaming Download (Progress, Speed, ETA, Cancel, Resume)
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f8
class TestF08StreamingDownload:
    def test_f08_api_download_from_mock_server_completes_with_sse_progress(
        self,
        mock_download_studio_server: StudioServer,
        mock_hf_server: MockHfServer,
        models_dir: Path,
        tmp_path: Path,
    ) -> None:
        src = build_llama_gguf(tmp_path / "src.gguf", layers=1, dim=64, vocab_size=256)
        reg = mock_hf_server.register_model_file("tiny.gguf", src)

        resp = mock_download_studio_server.post(
            "/api/models/download",
            {
                "url": mock_hf_server.model_url("tiny.gguf"),
                "filename": "tiny.gguf",
                "expected_sha256": reg.sha256,
            },
        )
        assert resp.status == 202, f"Expected 202, got {resp.status}: {resp.text}"
        job_id = resp.json()["job_id"]

        final_job, events = mock_download_studio_server.wait_for_job(job_id, timeout=30.0)
        assert _job_succeeded(final_job), f"Download job did not succeed: {final_job}"
        assert len(events) >= 1

        dest = models_dir / "tiny.gguf"
        assert dest.is_file()
        assert sha256_file(dest) == reg.sha256
        assert not (models_dir / "tiny.gguf.part").exists()

    def test_f08_api_download_follows_http_302_redirects(
        self,
        mock_download_studio_server: StudioServer,
        mock_hf_server: MockHfServer,
        models_dir: Path,
        tmp_path: Path,
    ) -> None:
        src = build_llama_gguf(tmp_path / "redir.gguf", layers=1, dim=64, vocab_size=256)
        reg = mock_hf_server.register_model_file("redir.gguf", src)

        resp = mock_download_studio_server.post(
            "/api/models/download",
            {
                "url": mock_hf_server.redirect_url(3, "models/redir.gguf"),
                "filename": "redir.gguf",
                "expected_sha256": reg.sha256,
            },
        )
        assert resp.status == 202
        final_job, _ = mock_download_studio_server.wait_for_job(resp.json()["job_id"], timeout=30.0)
        assert _job_succeeded(final_job), f"Redirect download failed: {final_job}"
        assert sha256_file(models_dir / "redir.gguf") == reg.sha256
        assert len(mock_hf_server.requests_for("/redirect/")) == 3
        assert len(mock_hf_server.requests_for("/models/redir.gguf")) >= 1

    def test_f08_api_download_resumes_existing_part_file_via_http_206(
        self,
        mock_download_studio_server: StudioServer,
        mock_hf_server: MockHfServer,
        models_dir: Path,
        tmp_path: Path,
    ) -> None:
        src = build_llama_gguf(tmp_path / "resumed.gguf", layers=1, dim=64, vocab_size=256)
        reg = mock_hf_server.register_model_file("resumed.gguf", src)
        half = reg.size // 2
        (models_dir / "resumed.gguf.part").write_bytes(reg.data[:half])

        resp = mock_download_studio_server.post(
            "/api/models/download",
            {
                "url": mock_hf_server.model_url("resumed.gguf"),
                "filename": "resumed.gguf",
                "expected_sha256": reg.sha256,
            },
        )
        assert resp.status == 202
        final_job, _ = mock_download_studio_server.wait_for_job(resp.json()["job_id"], timeout=30.0)
        assert _job_succeeded(final_job), f"Resumed download failed: {final_job}"

        ranges = mock_hf_server.range_headers_for("/models/resumed.gguf")
        assert any(f"bytes={half}-" in r for r in ranges), f"Expected Range: bytes={half}-, got {ranges}"
        assert sha256_file(models_dir / "resumed.gguf") == reg.sha256

    def test_f08_api_download_cancel_stops_slow_stream_and_cleans_part(
        self,
        inferent_bin: Path,
        models_dir: Path,
        data_dir: Path,
        studio_server_factory: Any,
        tmp_path: Path,
    ) -> None:
        with MockHfServer(slow_chunk_bytes=4096, slow_delay_s=0.12) as slow_srv:
            src = build_llama_gguf(tmp_path / "slow.gguf", layers=2, dim=128, vocab_size=256)
            raw = src.read_bytes()
            if len(raw) < 262144:
                raw = raw + b"\x00" * (262144 - len(raw))
            slow_srv.register_model("slow.gguf", raw)

            srv = studio_server_factory(
                models_dir=models_dir,
                data_dir=data_dir,
                allow_loopback_downloads=True,
                hf_api_base=slow_srv.base_url,
            )
            resp = srv.post(
                "/api/models/download",
                {"url": slow_srv.slow_url("slow.gguf"), "filename": "slow.gguf"},
            )
            assert resp.status == 202
            job_id = resp.json()["job_id"]

            cancelled_sent = False

            def _cancel_on_first_progress(ev: SseEvent) -> bool:
                nonlocal cancelled_sent
                if not cancelled_sent:
                    cancelled_sent = True
                    c_resp = srv.post(f"/api/jobs/{job_id}/cancel")
                    assert c_resp.status in (200, 202)
                return False

            srv.stream_sse(
                "GET",
                f"/api/jobs/{job_id}/events",
                timeout=15.0,
                on_event=_cancel_on_first_progress,
            )
            if not cancelled_sent:
                srv.post(f"/api/jobs/{job_id}/cancel")

            final_job, _ = srv.wait_for_job(job_id, timeout=15.0)
            assert _job_cancelled(final_job), f"Expected cancelled job, got {final_job}"
            assert not (models_dir / "slow.gguf").exists()
            assert not (models_dir / "slow.gguf.part").exists()

    def test_f08_cli_download_url_saves_verified_gguf_and_json_report(
        self,
        inferent_bin: Path,
        mock_hf_server: MockHfServer,
        models_dir: Path,
        tmp_path: Path,
    ) -> None:
        src = build_llama_gguf(tmp_path / "cli_dl.gguf", layers=1, dim=64, vocab_size=256)
        reg = mock_hf_server.register_model_file("cli_dl.gguf", src)

        res = run_cli(
            ["download", mock_hf_server.model_url("cli_dl.gguf"), "--out-dir", models_dir, "--json"],
            bin_path=inferent_bin,
            env={"INFERENT_ALLOW_LOOPBACK_DOWNLOADS": "1"},
        ).assert_ok("inferent download")
        report = res.json()
        assert isinstance(report, dict)
        dest = models_dir / "cli_dl.gguf"
        assert dest.is_file()
        assert sha256_file(dest) == reg.sha256

    def test_f08_fifo_queue_runs_sequentially_deduplicates_and_cancels_queued_instantly(
        self,
        models_dir: Path,
        data_dir: Path,
        studio_server_factory: Any,
        tmp_path: Path,
    ) -> None:
        import time

        with MockHfServer(slow_chunk_bytes=8192, slow_delay_s=0.05) as slow_srv:
            f1 = build_llama_gguf(tmp_path / "q1.gguf", layers=1, dim=64, vocab_size=256)
            f2 = build_llama_gguf(tmp_path / "q2.gguf", layers=1, dim=64, vocab_size=256)
            f3 = build_llama_gguf(tmp_path / "q3.gguf", layers=1, dim=64, vocab_size=256)
            raw1 = f1.read_bytes()
            if len(raw1) < 131072:
                raw1 = raw1 + b"\x00" * (131072 - len(raw1))
            r1 = slow_srv.register_model("q1.gguf", raw1)
            r2 = slow_srv.register_model_file("q2.gguf", f2)
            r3 = slow_srv.register_model_file("q3.gguf", f3)

            srv = studio_server_factory(
                models_dir=models_dir,
                data_dir=data_dir,
                allow_loopback_downloads=True,
                hf_api_base=slow_srv.base_url,
            )

            j1_resp = srv.post(
                "/api/models/download",
                {"url": slow_srv.slow_url("q1.gguf"), "filename": "q1.gguf", "expected_sha256": r1.sha256},
            )
            assert j1_resp.status == 202
            j1_id = j1_resp.json()["job_id"]

            # Duplicate request for q1.gguf must deduplicate to the same active job.
            dup_resp = srv.post(
                "/api/models/download",
                {"url": slow_srv.slow_url("q1.gguf"), "filename": "q1.gguf", "expected_sha256": r1.sha256},
            )
            assert dup_resp.status == 202
            assert dup_resp.json()["job_id"] == j1_id
            assert dup_resp.json().get("deduplicated") is True

            # Enqueue q2 (to be cancelled while queued) and q3 (to run after q1).
            j2_resp = srv.post(
                "/api/models/download",
                {"url": slow_srv.model_url("q2.gguf"), "filename": "q2.gguf", "expected_sha256": r2.sha256},
            )
            j3_resp = srv.post(
                "/api/models/download",
                {"url": slow_srv.model_url("q3.gguf"), "filename": "q3.gguf", "expected_sha256": r3.sha256},
            )
            assert j2_resp.status == 202 and j3_resp.status == 202
            j2_id = j2_resp.json()["job_id"]
            j3_id = j3_resp.json()["job_id"]
            assert j2_resp.json()["job"]["status"] == "queued"
            assert j3_resp.json()["job"]["status"] == "queued"

            # Cancelling queued job j2 must transition immediately (< 500ms) to cancelled.
            t0 = time.monotonic()
            c2 = srv.post(f"/api/jobs/{j2_id}/cancel")
            elapsed = time.monotonic() - t0
            assert c2.status == 200
            assert _job_cancelled(c2.json()), f"Expected instant cancel for queued job, got {c2.json()}"
            assert elapsed < 0.5, f"Queued job cancel took too long: {elapsed:.3f}s"

            # Wait for j1 and j3 to both finish cleanly in FIFO order.
            j1_final, _ = srv.wait_for_job(j1_id, timeout=20.0)
            j3_final, _ = srv.wait_for_job(j3_id, timeout=20.0)
            assert _job_succeeded(j1_final), f"j1 failed: {j1_final}"
            assert _job_succeeded(j3_final), f"j3 failed: {j3_final}"
            assert not (models_dir / "q2.gguf").exists()
            assert sha256_file(models_dir / "q1.gguf") == r1.sha256
            assert sha256_file(models_dir / "q3.gguf") == r3.sha256

    def test_f08_cancel_stalled_download_completes_quickly(
        self,
        models_dir: Path,
        data_dir: Path,
        studio_server_factory: Any,
        tmp_path: Path,
    ) -> None:
        import time

        # Simulate a severely stalled upstream socket (3s per tiny chunk).
        with MockHfServer(slow_chunk_bytes=1024, slow_delay_s=3.0) as stalled_srv:
            stalled_srv.register_model("stalled.gguf", b"G" * 65536)
            srv = studio_server_factory(
                models_dir=models_dir,
                data_dir=data_dir,
                allow_loopback_downloads=True,
                hf_api_base=stalled_srv.base_url,
            )
            resp = srv.post(
                "/api/models/download",
                {"url": stalled_srv.slow_url("stalled.gguf"), "filename": "stalled.gguf"},
            )
            assert resp.status == 202
            job_id = resp.json()["job_id"]
            time.sleep(0.25)

            t0 = time.monotonic()
            c_resp = srv.post(f"/api/jobs/{job_id}/cancel")
            assert c_resp.status == 200
            final_job, _ = srv.wait_for_job(job_id, timeout=5.0)
            elapsed = time.monotonic() - t0
            assert _job_cancelled(final_job), f"Expected cancelled, got {final_job}"
            assert elapsed < 2.5, f"Stalled socket cancel should abort fast, took {elapsed:.2f}s"

    def test_f08_multiplexed_jobs_sse_and_material_icons_asset(
        self,
        mock_download_studio_server: StudioServer,
    ) -> None:
        # Vendored Google Material Icons Round font must be served locally (zero CDN).
        font_resp = mock_download_studio_server.get("/material-icons-round.woff2")
        assert font_resp.status == 200
        assert len(font_resp.body) > 100_000
        assert font_resp.body[:4] == b"wOF2"

        # Single multiplexed /api/jobs/events SSE stream must emit initial `jobs` snapshot.
        received: list[SseEvent] = []

        def _stop_on_first(ev: SseEvent) -> bool:
            received.append(ev)
            return False

        mock_download_studio_server.stream_sse(
            "GET",
            "/api/jobs/events",
            timeout=5.0,
            on_event=_stop_on_first,
        )
        assert received, "Expected initial jobs snapshot from /api/jobs/events"
        assert received[0].event == "jobs"
        assert isinstance(received[0].json().get("jobs"), list)


# ===========================================================================
# F9: One-Click "Download -> Auto-Convert -> Chat" Pipeline
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f9
class TestF09DownloadAutoConvertPipeline:
    def test_f09_api_download_with_auto_convert_produces_ready_infb(
        self,
        mock_download_studio_server: StudioServer,
        mock_hf_server: MockHfServer,
        models_dir: Path,
        tmp_path: Path,
    ) -> None:
        src = build_llama_gguf(tmp_path / "auto.gguf", layers=1, dim=64, vocab_size=256)
        reg = mock_hf_server.register_model_file("auto.gguf", src)

        resp = mock_download_studio_server.post(
            "/api/models/download",
            {
                "url": mock_hf_server.model_url("auto.gguf"),
                "filename": "auto.gguf",
                "expected_sha256": reg.sha256,
                "auto_convert": True,
            },
        )
        assert resp.status == 202
        final_job, _ = mock_download_studio_server.wait_for_job(resp.json()["job_id"], timeout=60.0)
        assert _job_succeeded(final_job), f"Auto-convert pipeline failed: {final_job}"

        infb_files = list(models_dir.glob("*.infb"))
        assert len(infb_files) >= 1, f"Expected converted .infb in {models_dir}"
        parse_infb_header(infb_files[0], validate_strict=True)

        listing = mock_download_studio_server.get("/api/models").json()["models"]
        formats = {str(m.get("format", "")).lower() for m in listing}
        assert "gguf" in formats and ("infb" in formats or "inf1" in formats)

    def test_f09_auto_convert_sse_emits_ordered_pipeline_stages(
        self,
        mock_download_studio_server: StudioServer,
        mock_hf_server: MockHfServer,
        tmp_path: Path,
    ) -> None:
        src = build_llama_gguf(tmp_path / "stages.gguf", layers=1, dim=64, vocab_size=256)
        reg = mock_hf_server.register_model_file("stages.gguf", src)

        resp = mock_download_studio_server.post(
            "/api/models/download",
            {
                "url": mock_hf_server.model_url("stages.gguf"),
                "filename": "stages.gguf",
                "expected_sha256": reg.sha256,
                "auto_convert": True,
            },
        )
        assert resp.status == 202
        final_job, events = mock_download_studio_server.wait_for_job(resp.json()["job_id"], timeout=60.0)
        assert _job_succeeded(final_job)
        stages_seen = [
            str(ev.json().get("stage", ev.json().get("status", ev.event))).lower()
            for ev in events
            if ev.data.strip().startswith("{")
        ]
        joined = " ".join(stages_seen)
        assert "download" in joined, f"Expected download stage in SSE events: {stages_seen}"
        assert "convert" in joined, f"Expected convert stage in SSE events: {stages_seen}"

    def test_f09_auto_convert_respects_custom_convert_opts(
        self,
        mock_download_studio_server: StudioServer,
        mock_hf_server: MockHfServer,
        models_dir: Path,
        tmp_path: Path,
    ) -> None:
        src = build_llama_gguf(tmp_path / "opts.gguf", layers=1, dim=64, vocab_size=256)
        reg = mock_hf_server.register_model_file("opts.gguf", src)

        resp = mock_download_studio_server.post(
            "/api/models/download",
            {
                "url": mock_hf_server.model_url("opts.gguf"),
                "filename": "opts.gguf",
                "expected_sha256": reg.sha256,
                "auto_convert": True,
                "convert_opts": {"lif_beta": 0.77, "lif_threshold": 0.62},
            },
        )
        assert resp.status == 202
        final_job, _ = mock_download_studio_server.wait_for_job(resp.json()["job_id"], timeout=60.0)
        assert _job_succeeded(final_job)

        infb_files = list(models_dir.glob("*.infb"))
        assert infb_files
        infb = parse_infb_header(infb_files[0], validate_strict=True)
        assert infb.header.lif_beta == pytest.approx(0.77, abs=1e-4)
        assert infb.header.lif_threshold == pytest.approx(0.62, abs=1e-4)

    def test_f09_cli_download_with_convert_flag_produces_strict_infb(
        self,
        inferent_bin: Path,
        mock_hf_server: MockHfServer,
        models_dir: Path,
        tmp_path: Path,
    ) -> None:
        src = build_llama_gguf(tmp_path / "pipe.gguf", layers=1, dim=64, vocab_size=256)
        mock_hf_server.register_model_file("pipe.gguf", src)

        run_cli(
            [
                "download",
                mock_hf_server.model_url("pipe.gguf"),
                "--out-dir",
                models_dir,
                "--convert",
                "--json",
            ],
            bin_path=inferent_bin,
            env={"INFERENT_ALLOW_LOOPBACK_DOWNLOADS": "1"},
        ).assert_ok("inferent download --convert")

        infb_files = list(models_dir.glob("*.infb"))
        assert len(infb_files) >= 1
        run_cli(["inspect", "--strict", infb_files[0]], bin_path=inferent_bin).assert_ok(
            "inspect --strict on download --convert output"
        )

    def test_f09_auto_converted_model_loads_directly_into_chat_runtime(
        self,
        mock_download_studio_server: StudioServer,
        mock_hf_server: MockHfServer,
        tmp_path: Path,
    ) -> None:
        src = build_llama_gguf(tmp_path / "loadable.gguf", layers=1, dim=64, vocab_size=256)
        reg = mock_hf_server.register_model_file("loadable.gguf", src)

        resp = mock_download_studio_server.post(
            "/api/models/download",
            {
                "url": mock_hf_server.model_url("loadable.gguf"),
                "filename": "loadable.gguf",
                "expected_sha256": reg.sha256,
                "auto_convert": True,
            },
        )
        assert resp.status == 202
        final_job, _ = mock_download_studio_server.wait_for_job(resp.json()["job_id"], timeout=60.0)
        assert _job_succeeded(final_job)

        models = mock_download_studio_server.get("/api/models").json()["models"]
        infb_models = [m for m in models if str(m.get("id", "")).endswith(".infb") or str(m.get("format", "")).lower() in ("infb", "inf1")]
        assert infb_models, f"No converted .infb model found in {models}"
        model_id = infb_models[0]["id"]

        load_resp = mock_download_studio_server.post("/api/models/load", {"model_id": model_id})
        assert load_resp.status == 200, f"Load failed: {load_resp.text}"
        loaded = load_resp.json()
        assert loaded["model_id"] == model_id
        assert isinstance(loaded.get("arch"), dict)

        health = mock_download_studio_server.get("/api/health").json()
        assert health["loaded"] is True
        assert health["active_model_id"] == model_id


# ===========================================================================
# F10: Custom HF Repo Resolver, Direct HTTPS URL & Local .gguf Import
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f10
class TestF10HfResolverDirectUrlAndImport:
    def test_f10_api_hf_resolve_lists_gguf_files_sizes_and_lfs_sha256(
        self, mock_download_studio_server: StudioServer, mock_hf_server: MockHfServer
    ) -> None:
        mock_hf_server.register_hf_repo(
            "owner",
            "demo-gguf",
            [
                HfRepoFile("demo-q8_0.gguf", 2048000, lfs_sha256="1" * 64),
                HfRepoFile("demo-tiny.gguf", 4096, lfs_sha256=None),
                HfRepoFile("README.md", 1234, lfs_sha256=None),
            ],
            gated=False,
        )
        resp = mock_download_studio_server.get("/api/hf/resolve?repo=owner/demo-gguf")
        assert resp.status == 200, f"HF resolve failed: {resp.text}"
        body = resp.json()
        files = _unwrap_list(body, ("files", "gguf_files", "items"))
        names = [str(f.get("filename") or f.get("rfilename")) for f in files]
        assert "demo-q8_0.gguf" in names
        assert "demo-tiny.gguf" in names
        assert "README.md" not in names

        by_name = {str(f.get("filename") or f.get("rfilename")): f for f in files}
        assert int(by_name["demo-q8_0.gguf"]["size"]) == 2048000
        sha_val = by_name["demo-q8_0.gguf"].get("sha256") or by_name["demo-q8_0.gguf"].get("lfs_sha256")
        assert sha_val == "1" * 64
        if isinstance(body, dict) and "gated" in body:
            assert body["gated"] is False

    def test_f10_api_hf_resolve_flags_gated_repo_honestly(
        self, mock_download_studio_server: StudioServer, mock_hf_server: MockHfServer
    ) -> None:
        mock_hf_server.register_hf_repo(
            "org",
            "gated-model",
            [HfRepoFile("secret-q8_0.gguf", 8192, lfs_sha256="2" * 64)],
            gated=True,
        )
        resp = mock_download_studio_server.get("/api/hf/resolve?repo=org/gated-model")
        assert resp.status in (200, 403)
        body = resp.json()
        assert body.get("gated") is True or "gated" in resp.text.lower()

    def test_f10_api_import_local_gguf_raw_upload_succeeds(
        self, studio_server: StudioServer, models_dir: Path, tmp_path: Path
    ) -> None:
        gguf = build_llama_gguf(tmp_path / "upload.gguf", layers=1, dim=64, vocab_size=256)
        raw = gguf.read_bytes()

        resp = studio_server.upload_raw("/api/models/import", raw, filename="local_upload.gguf")
        assert resp.status == 201, f"Import failed: {resp.status} {resp.text}"
        assert (models_dir / "local_upload.gguf").is_file()
        assert sha256_file(models_dir / "local_upload.gguf") == sha256_file(gguf)

        models = studio_server.get("/api/models").json()["models"]
        assert any("local_upload.gguf" in str(m.get("id", "")) or "local_upload.gguf" in str(m.get("filename", "")) for m in models)

    def test_f10_api_import_validates_gguf_magic_header(
        self, studio_server: StudioServer, models_dir: Path, tmp_path: Path
    ) -> None:
        bad_resp = studio_server.upload_raw(
            "/api/models/import", b"NOT_A_GGUF_FILE_PAYLOAD_12345678", filename="fake.gguf"
        )
        assert bad_resp.status in (400, 422), f"Expected 400/422 for non-GGUF upload, got {bad_resp.status}"
        assert not (models_dir / "fake.gguf").exists()

        valid = build_llama_gguf(tmp_path / "ok.gguf", layers=1, dim=64, vocab_size=256)
        ok_resp = studio_server.upload_raw("/api/models/import", valid.read_bytes(), filename="ok.gguf")
        assert ok_resp.status == 201

    def test_f10_api_download_accepts_direct_url_with_custom_filename(
        self,
        mock_download_studio_server: StudioServer,
        mock_hf_server: MockHfServer,
        models_dir: Path,
        tmp_path: Path,
    ) -> None:
        src = build_llama_gguf(tmp_path / "raw.gguf", layers=1, dim=64, vocab_size=256)
        reg = mock_hf_server.register_model_file("raw.gguf", src)

        resp = mock_download_studio_server.post(
            "/api/models/download",
            {
                "url": mock_hf_server.model_url("raw.gguf"),
                "filename": "renamed_direct.gguf",
                "expected_sha256": reg.sha256,
            },
        )
        assert resp.status == 202
        final_job, _ = mock_download_studio_server.wait_for_job(resp.json()["job_id"], timeout=30.0)
        assert _job_succeeded(final_job)
        assert (models_dir / "renamed_direct.gguf").is_file()
        assert sha256_file(models_dir / "renamed_direct.gguf") == reg.sha256


# ===========================================================================
# F11: Offline Built-In Micro-LLM GGUF Generator
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f11
class TestF11OfflineMicroLlmGenerator:
    def test_f11_cli_init_llm_generates_valid_gguf_v3_offline(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        out_gguf = tmp_path / "micro.gguf"
        run_cli(
            ["init-llm", "--out", out_gguf, "--layers", "2", "--dim", "64", "--vocab", "256"],
            bin_path=inferent_bin,
        ).assert_ok("inferent init-llm")
        raw = out_gguf.read_bytes()
        assert raw[:4] == b"GGUF"
        assert int.from_bytes(raw[4:8], "little") == 3
        run_cli(["inspect", out_gguf], bin_path=inferent_bin).assert_ok("inspect micro.gguf")

    def test_f11_cli_init_llm_converts_and_tags_synthetic_micro_model_true(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        out_gguf = tmp_path / "micro.gguf"
        out_infb = tmp_path / "micro.infb"
        run_cli(
            ["init-llm", "--out", out_gguf, "--layers", "2", "--dim", "64", "--vocab", "256"],
            bin_path=inferent_bin,
        ).assert_ok()
        run_cli(["convert", out_gguf, "--out", out_infb], bin_path=inferent_bin).assert_ok()

        arch = read_infb_metadata_json(out_infb, "__inferent.arch.json")
        assert arch["synthetic_micro_model"] is True
        assert arch["num_layers"] == 2
        assert arch["hidden_dim"] == 64
        assert arch["vocab_size"] == 256

    def test_f11_api_generate_micro_creates_gguf_in_models_dir(
        self, studio_server: StudioServer, models_dir: Path
    ) -> None:
        resp = studio_server.post(
            "/api/models/generate-micro",
            {"name": "micro_test", "layers": 2, "dim": 64, "vocab": 256, "auto_convert": False},
        )
        assert resp.status in (201, 202), f"generate-micro failed: {resp.status} {resp.text}"
        ggufs = list(models_dir.glob("*.gguf"))
        assert len(ggufs) >= 1
        models = studio_server.get("/api/models").json()["models"]
        assert any("micro_test" in str(m.get("id", "")) for m in models)

    def test_f11_api_generate_micro_with_auto_convert_produces_ready_infb(
        self, studio_server: StudioServer, models_dir: Path
    ) -> None:
        resp = studio_server.post(
            "/api/models/generate-micro",
            {"name": "micro_auto", "layers": 2, "dim": 64, "vocab": 256, "auto_convert": True},
        )
        assert resp.status in (201, 202), f"generate-micro auto_convert failed: {resp.text}"
        body = resp.json()
        if body.get("job_id"):
            final_job, _ = studio_server.wait_for_job(body["job_id"], timeout=60.0)
            assert _job_succeeded(final_job)
        infbs = list(models_dir.glob("*.infb"))
        assert len(infbs) >= 1
        parse_infb_header(infbs[0], validate_strict=True)

    def test_f11_init_llm_is_deterministic_and_runs_offline(
        self, inferent_bin: Path, tmp_path: Path
    ) -> None:
        p1 = tmp_path / "m1.gguf"
        p2 = tmp_path / "m2.gguf"
        offline_env = {"HTTP_PROXY": "http://127.0.0.1:1", "HTTPS_PROXY": "http://127.0.0.1:1"}
        run_cli(
            ["init-llm", "--out", p1, "--layers", "2", "--dim", "64", "--vocab", "256"],
            bin_path=inferent_bin,
            env=offline_env,
        ).assert_ok()
        run_cli(
            ["init-llm", "--out", p2, "--layers", "2", "--dim", "64", "--vocab", "256"],
            bin_path=inferent_bin,
            env=offline_env,
        ).assert_ok()
        assert p1.stat().st_size == p2.stat().st_size > 1024
        assert sha256_file(p1) == sha256_file(p2)


# ===========================================================================
# F12: SHA-256 Integrity Verification
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f12
class TestF12Sha256IntegrityVerification:
    def test_f12_download_verifies_matching_sha256_and_marks_verified(
        self,
        mock_download_studio_server: StudioServer,
        mock_hf_server: MockHfServer,
        models_dir: Path,
        tmp_path: Path,
    ) -> None:
        src = build_llama_gguf(tmp_path / "v.gguf", layers=1, dim=64, vocab_size=256)
        reg = mock_hf_server.register_model_file("v.gguf", src)

        resp = mock_download_studio_server.post(
            "/api/models/download",
            {
                "url": mock_hf_server.model_url("v.gguf"),
                "filename": "v.gguf",
                "expected_sha256": reg.sha256,
            },
        )
        assert resp.status == 202
        final_job, _ = mock_download_studio_server.wait_for_job(resp.json()["job_id"], timeout=30.0)
        assert _job_succeeded(final_job)
        assert sha256_file(models_dir / "v.gguf") == reg.sha256
        models = mock_download_studio_server.get("/api/models").json()["models"]
        job_text = str(final_job).lower()
        assert reg.sha256 in job_text or any(
            str(m.get("sha256", "")).lower() == reg.sha256 for m in models
        )
        assert final_job.get("verified") is True or "verified" in job_text or any(
            m.get("verified") is True for m in models
        )

    def test_f12_download_rejects_corrupt_sha256_and_removes_part(
        self,
        mock_download_studio_server: StudioServer,
        mock_hf_server: MockHfServer,
        models_dir: Path,
        tmp_path: Path,
    ) -> None:
        src = build_llama_gguf(tmp_path / "bad.gguf", layers=1, dim=64, vocab_size=256)
        reg = mock_hf_server.register_model_file("bad.gguf", src)

        resp = mock_download_studio_server.post(
            "/api/models/download",
            {
                "url": mock_hf_server.corrupt_url("bad.gguf"),
                "filename": "bad.gguf",
                "expected_sha256": reg.sha256,
            },
        )
        assert resp.status == 202
        final_job, _ = mock_download_studio_server.wait_for_job(resp.json()["job_id"], timeout=30.0)
        assert _job_failed(final_job), f"Corrupt SHA-256 download must fail: {final_job}"
        assert "sha" in str(final_job).lower() or "hash" in str(final_job).lower() or "checksum" in str(final_job).lower()
        assert not (models_dir / "bad.gguf").exists()
        assert not (models_dir / "bad.gguf.part").exists()

    def test_f12_download_without_upstream_hash_labels_unverified_honestly(
        self,
        mock_download_studio_server: StudioServer,
        mock_hf_server: MockHfServer,
        models_dir: Path,
        tmp_path: Path,
    ) -> None:
        src = build_llama_gguf(tmp_path / "nolfs.gguf", layers=1, dim=64, vocab_size=256)
        reg = mock_hf_server.register_model_file("nolfs.gguf", src)

        resp = mock_download_studio_server.post(
            "/api/models/download",
            {"url": mock_hf_server.model_url("nolfs.gguf"), "filename": "nolfs.gguf"},
        )
        assert resp.status == 202
        final_job, _ = mock_download_studio_server.wait_for_job(resp.json()["job_id"], timeout=30.0)
        assert _job_succeeded(final_job)
        assert sha256_file(models_dir / "nolfs.gguf") == reg.sha256

        models = mock_download_studio_server.get("/api/models").json()["models"]
        combined_text = (str(final_job) + " " + str(models)).lower()
        assert (
            "unverified_no_upstream_hash" in combined_text
            or final_job.get("verified") is False
            or any(m.get("verified") is False for m in models)
        ), f"Download without upstream SHA-256 must be labeled unverified: job={final_job}"

    def test_f12_resumed_download_computes_full_file_sha256(
        self,
        mock_download_studio_server: StudioServer,
        mock_hf_server: MockHfServer,
        models_dir: Path,
        tmp_path: Path,
    ) -> None:
        src = build_llama_gguf(tmp_path / "res_ok.gguf", layers=1, dim=64, vocab_size=256)
        reg = mock_hf_server.register_model_file("res_ok.gguf", src)
        prefix_len = (reg.size * 2) // 5
        (models_dir / "res_ok.gguf.part").write_bytes(reg.data[:prefix_len])

        resp = mock_download_studio_server.post(
            "/api/models/download",
            {
                "url": mock_hf_server.model_url("res_ok.gguf"),
                "filename": "res_ok.gguf",
                "expected_sha256": reg.sha256,
            },
        )
        assert resp.status == 202
        final_job, _ = mock_download_studio_server.wait_for_job(resp.json()["job_id"], timeout=30.0)
        assert _job_succeeded(final_job)
        assert sha256_file(models_dir / "res_ok.gguf") == reg.sha256

    def test_f12_resumed_download_with_corrupted_prefix_fails_sha256(
        self,
        mock_download_studio_server: StudioServer,
        mock_hf_server: MockHfServer,
        models_dir: Path,
        tmp_path: Path,
    ) -> None:
        src = build_llama_gguf(tmp_path / "res_bad.gguf", layers=1, dim=64, vocab_size=256)
        reg = mock_hf_server.register_model_file("res_bad.gguf", src)
        prefix = bytearray(reg.data[: (reg.size * 2) // 5])
        prefix[0] ^= 0xFF
        (models_dir / "res_bad.gguf.part").write_bytes(bytes(prefix))

        resp = mock_download_studio_server.post(
            "/api/models/download",
            {
                "url": mock_hf_server.model_url("res_bad.gguf"),
                "filename": "res_bad.gguf",
                "expected_sha256": reg.sha256,
            },
        )
        assert resp.status == 202
        final_job, _ = mock_download_studio_server.wait_for_job(resp.json()["job_id"], timeout=30.0)
        assert _job_failed(final_job), f"Corrupted .part prefix must fail full-file SHA-256: {final_job}"
        assert not (models_dir / "res_bad.gguf").exists()


# ===========================================================================
# F13: Model Storage Management & Cleanup
# ===========================================================================


@pytest.mark.tier1
@pytest.mark.f13
class TestF13ModelStorageManagement:
    def test_f13_api_models_lists_gguf_and_infb_with_disk_accounting(
        self, studio_server: StudioServer, models_dir: Path, inferent_bin: Path
    ) -> None:
        gguf = models_dir / "store_test.gguf"
        infb = models_dir / "store_test.infb"
        run_cli(
            ["init-llm", "--out", gguf, "--layers", "1", "--dim", "64", "--vocab", "256"],
            bin_path=inferent_bin,
        ).assert_ok()
        run_cli(["convert", gguf, "--out", infb], bin_path=inferent_bin).assert_ok()

        resp = studio_server.get("/api/models")
        assert resp.status == 200
        body = resp.json()
        assert body["models_dir"]
        assert int(body["free_disk_bytes"]) > 0
        expected_min = gguf.stat().st_size + infb.stat().st_size
        assert int(body["used_bytes"]) >= expected_min
        assert "active_model_id" in body
        assert len(body["models"]) >= 2

    def test_f13_api_delete_source_gguf_preserves_converted_infb(
        self, studio_server: StudioServer, models_dir: Path, inferent_bin: Path
    ) -> None:
        gguf = models_dir / "keep_infb.gguf"
        infb = models_dir / "keep_infb.infb"
        run_cli(
            ["init-llm", "--out", gguf, "--layers", "1", "--dim", "64", "--vocab", "256"],
            bin_path=inferent_bin,
        ).assert_ok()
        run_cli(["convert", gguf, "--out", infb], bin_path=inferent_bin).assert_ok()

        models = studio_server.get("/api/models").json()["models"]
        gguf_entry = next(m for m in models if "keep_infb.gguf" in str(m.get("id", "")) or str(m.get("filename", "")) == "keep_infb.gguf")
        infb_entry = next(m for m in models if "keep_infb.infb" in str(m.get("id", "")) or str(m.get("filename", "")) == "keep_infb.infb")

        del_resp = studio_server.delete(f"/api/models/{gguf_entry['id']}")
        assert del_resp.status == 200
        assert del_resp.json().get("deleted") == gguf_entry["id"]
        assert not gguf.exists()
        assert infb.is_file()

        load_resp = studio_server.post("/api/models/load", {"model_id": infb_entry["id"]})
        assert load_resp.status == 200

    def test_f13_api_delete_infb_reclaims_disk_space(
        self, studio_server: StudioServer, models_dir: Path, inferent_bin: Path
    ) -> None:
        gguf = models_dir / "reclaim.gguf"
        infb = models_dir / "reclaim.infb"
        run_cli(
            ["init-llm", "--out", gguf, "--layers", "1", "--dim", "64", "--vocab", "256"],
            bin_path=inferent_bin,
        ).assert_ok()
        run_cli(["convert", gguf, "--out", infb], bin_path=inferent_bin).assert_ok()

        before = studio_server.get("/api/models").json()
        infb_entry = next(m for m in before["models"] if "reclaim.infb" in str(m.get("id", "")) or str(m.get("filename", "")) == "reclaim.infb")

        del_resp = studio_server.delete(f"/api/models/{infb_entry['id']}")
        assert del_resp.status == 200
        assert not infb.exists()

        after = studio_server.get("/api/models").json()
        assert int(after["used_bytes"]) < int(before["used_bytes"])

    def test_f13_cli_models_list_and_rm_manage_store(
        self, inferent_bin: Path, models_dir: Path
    ) -> None:
        gguf = models_dir / "cli_store.gguf"
        run_cli(
            ["init-llm", "--out", gguf, "--layers", "1", "--dim", "64", "--vocab", "256"],
            bin_path=inferent_bin,
        ).assert_ok()

        list1 = run_cli(
            ["models", "list", "--json", "--models-dir", models_dir], bin_path=inferent_bin
        ).assert_ok()
        entries1 = _unwrap_list(list1.json(), ("models", "items"))
        target = next(e for e in entries1 if "cli_store.gguf" in str(e.get("id", "")) or str(e.get("filename", "")) == "cli_store.gguf")

        run_cli(
            ["models", "rm", str(target["id"]), "--models-dir", models_dir], bin_path=inferent_bin
        ).assert_ok("inferent models rm")
        assert not gguf.exists()

        list2 = run_cli(
            ["models", "list", "--json", "--models-dir", models_dir], bin_path=inferent_bin
        ).assert_ok()
        entries2 = _unwrap_list(list2.json(), ("models", "items"))
        assert all(str(e.get("id")) != str(target["id"]) for e in entries2)

    def test_f13_api_delete_missing_model_returns_404(self, studio_server: StudioServer) -> None:
        resp = studio_server.delete("/api/models/nonexistent-model-id.infb")
        assert resp.status == 404
        assert resp.json()
