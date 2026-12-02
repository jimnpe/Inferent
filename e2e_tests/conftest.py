"""Shared pytest fixtures for Inferent Engine opaque-box E2E tests (Tiers 1-4)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Iterator

_E2E_DIR = str(Path(__file__).resolve().parent)
if _E2E_DIR not in sys.path:
    sys.path.insert(0, _E2E_DIR)

import pytest

from helpers.artifact_validator import find_genui_artifact
from helpers.binary import REPO_ROOT, find_artifact_dir, find_inferent_bin, run_cli
from helpers.browser import PlaywrightSession, TrackedPage
from helpers.chromebook_sandbox import ChromebookSandbox
from helpers.mock_hf_server import MockHfServer
from helpers.studio_server import StudioServer


# ---------------------------------------------------------------------------
# Session-scoped fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def inferent_bin() -> Path:
    return find_inferent_bin()


@pytest.fixture(scope="session")
def artifact_dir() -> Path:
    return find_artifact_dir()


@pytest.fixture(scope="session")
def genui_artifact_path() -> Path:
    return find_genui_artifact()


@pytest.fixture(scope="session")
def playwright_session() -> Iterator[PlaywrightSession]:
    session = PlaywrightSession(headless=True)
    session.start()
    try:
        yield session
    finally:
        session.stop()


# ---------------------------------------------------------------------------
# Function-scoped fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def models_dir(tmp_path: Path) -> Path:
    d = tmp_path / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture()
def data_dir(tmp_path: Path) -> Path:
    d = tmp_path / "data"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture()
def mock_hf_server() -> Iterator[MockHfServer]:
    server = MockHfServer()
    server.start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture()
def studio_server(
    inferent_bin: Path,
    models_dir: Path,
    data_dir: Path,
) -> Iterator[StudioServer]:
    """Strict production SSRF policy `inferent gui` server (loopback downloads forbidden)."""
    server = StudioServer(
        bin_path=inferent_bin,
        models_dir=models_dir,
        data_dir=data_dir,
        allow_loopback_downloads=False,
        hf_api_base=None,
    )
    server.start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture()
def mock_download_studio_server(
    inferent_bin: Path,
    models_dir: Path,
    data_dir: Path,
    mock_hf_server: MockHfServer,
) -> Iterator[StudioServer]:
    """Opt-in loopback-enabled `inferent gui` server wired to `mock_hf_server`."""
    server = StudioServer(
        bin_path=inferent_bin,
        models_dir=models_dir,
        data_dir=data_dir,
        allow_loopback_downloads=True,
        hf_api_base=mock_hf_server.base_url,
    )
    server.start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture()
def studio_server_factory(
    inferent_bin: Path,
    tmp_path: Path,
) -> Iterator[Callable[..., StudioServer]]:
    """Spawn additional or restarted `StudioServer` instances with guaranteed teardown."""
    spawned: list[StudioServer] = []

    def _spawn(
        *,
        models_dir: Path | None = None,
        data_dir: Path | None = None,
        allow_loopback_downloads: bool = False,
        hf_api_base: str | None = None,
        extra_env: dict[str, str] | None = None,
        port: int | None = None,
        startup_timeout: float = 15.0,
        start: bool = True,
        **kwargs: Any,
    ) -> StudioServer:
        idx = len(spawned)
        m_dir = models_dir if models_dir is not None else (tmp_path / f"models_{idx}")
        d_dir = data_dir if data_dir is not None else (tmp_path / f"data_{idx}")
        m_dir.mkdir(parents=True, exist_ok=True)
        d_dir.mkdir(parents=True, exist_ok=True)
        srv = StudioServer(
            bin_path=inferent_bin,
            models_dir=m_dir,
            data_dir=d_dir,
            port=port,
            allow_loopback_downloads=allow_loopback_downloads,
            hf_api_base=hf_api_base,
            extra_env=extra_env,
            startup_timeout=startup_timeout,
            **kwargs,
        )
        spawned.append(srv)
        if start:
            srv.start()
        return srv

    try:
        yield _spawn
    finally:
        for srv in reversed(spawned):
            srv.stop()


@pytest.fixture()
def page(playwright_session: PlaywrightSession) -> Iterator[TrackedPage]:
    tracked = playwright_session.new_page(viewport="chromebook_1366", color_scheme="dark")
    try:
        yield tracked
    finally:
        tracked.close()


@pytest.fixture()
def chromebook_sandbox(tmp_path: Path) -> ChromebookSandbox:
    return ChromebookSandbox(tmp_path / "sandbox")


@pytest.fixture()
def micro_infb_model(tmp_path: Path, inferent_bin: Path) -> Path:
    """Generate an offline micro-LLM GGUF via `init-llm` and convert it to `.infb`."""
    gguf_path = tmp_path / "micro_fixture.gguf"
    infb_path = tmp_path / "micro_fixture.infb"
    run_cli(
        [
            "init-llm",
            "--out",
            gguf_path,
            "--layers",
            "2",
            "--dim",
            "64",
            "--vocab",
            "256",
        ],
        bin_path=inferent_bin,
        check=True,
    )
    run_cli(
        ["convert", gguf_path, "--out", infb_path],
        bin_path=inferent_bin,
        check=True,
    )
    return infb_path
