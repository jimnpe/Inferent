"""Playwright headless Chromium 159 harness with automatic Python 3.12 site-packages bridge.

Enables bare `pytest` (running inside `/opt/pipx/venvs/pytest`, CPython 3.12) to import
`playwright.sync_api` installed in `/opt/pyenv/versions/3.12.*/lib/python3.12/site-packages`
without installing packages or modifying any virtual environment.
"""

from __future__ import annotations

import glob
import importlib
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

VIEWPORTS: dict[str, tuple[int, int]] = {
    "chromebook_1366": (1366, 768),
    "pixelbook_1280": (1280, 800),
    "desktop_1920": (1920, 1080),
    "split_768": (768, 1024),
}


def _discover_matching_site_packages() -> list[str]:
    major, minor = sys.version_info[:2]
    candidates: list[str] = []

    pyenv_pattern = f"/opt/pyenv/versions/{major}.{minor}.*/lib/python{major}.{minor}/site-packages"
    for match in sorted(glob.glob(pyenv_pattern), reverse=True):
        if Path(match).is_dir() and match not in candidates:
            candidates.append(match)

    py3 = shutil.which("python3")
    if py3:
        try:
            proc = subprocess.run(
                [
                    py3,
                    "-c",
                    "import json, site, sys; "
                    "print(json.dumps({'ver': list(sys.version_info[:2]), "
                    "'paths': list(site.getsitepackages()) + [site.getusersitepackages()]}))",
                ],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                info = json.loads(proc.stdout.strip())
                if info.get("ver") == [major, minor]:
                    for p in info.get("paths", []):
                        if isinstance(p, str) and Path(p).is_dir() and p not in candidates:
                            candidates.append(p)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    return candidates


def _ensure_playwright_importable() -> Any:
    """Import `playwright.sync_api`, bridging matching CPython 3.12 site-packages if needed."""
    try:
        import playwright.sync_api as sync_api

        return sync_api
    except ModuleNotFoundError:
        pass

    added: list[str] = []
    for sp in _discover_matching_site_packages():
        if sp not in sys.path:
            sys.path.append(sp)
            added.append(sp)

    if added:
        importlib.invalidate_caches()
        try:
            import playwright.sync_api as sync_api

            return sync_api
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                f"Playwright not found even after bridging site-packages {added!r}"
            ) from exc

    raise ModuleNotFoundError(
        "playwright.sync_api is not installed in the active Python environment and no matching "
        f"CPython {sys.version_info[0]}.{sys.version_info[1]} site-packages containing it was found."
    )


@dataclass(frozen=True)
class ConsoleRecord:
    """Single browser console event recorded by `TrackedPage`."""

    msg_type: str
    text: str
    location: str


class TrackedPage:
    """Playwright page wrapper with automatic error tracking, canvas readback & resilient locators."""

    def __init__(self, page: Any, context: Any) -> None:
        self.page = page
        self.context = context
        self.pageerrors: list[str] = []
        self.console_errors: list[ConsoleRecord] = []
        self.console_all: list[ConsoleRecord] = []
        self.failed_requests: list[tuple[str, str]] = []

        self.page.on("pageerror", self._on_pageerror)
        self.page.on("console", self._on_console)
        self.page.on("requestfailed", self._on_requestfailed)

    def _on_pageerror(self, error: Any) -> None:
        self.pageerrors.append(str(error))

    def _on_console(self, msg: Any) -> None:
        loc_info = msg.location if isinstance(msg.location, dict) else {}
        loc_str = ""
        if loc_info.get("url"):
            loc_str = f"{loc_info.get('url')}:{loc_info.get('lineNumber', 0)}"
        rec = ConsoleRecord(msg_type=str(msg.type), text=str(msg.text), location=loc_str)
        self.console_all.append(rec)
        if rec.msg_type == "error":
            self.console_errors.append(rec)

    def _on_requestfailed(self, request: Any) -> None:
        failure = request.failure
        reason = failure if isinstance(failure, str) else str(failure or "unknown")
        self.failed_requests.append((str(request.url), reason))

    def goto(self, url: str, *, wait_until: str = "networkidle", timeout: float = 30000) -> Any:
        self.failed_requests.clear()
        try:
            resp = self.page.goto(url, wait_until=wait_until, timeout=timeout)
        except Exception as exc:
            if "ERR_ABORTED" in str(exc):
                self.page.wait_for_timeout(150)
                self.failed_requests.clear()
                resp = self.page.goto(url, wait_until=wait_until, timeout=timeout)
            else:
                raise
        if self.failed_requests:
            self.page.wait_for_timeout(150)
            self.failed_requests.clear()
            resp = self.page.goto(url, wait_until=wait_until, timeout=timeout)
        return resp

    def set_viewport(self, preset_or_size: str | tuple[int, int]) -> None:
        if isinstance(preset_or_size, str):
            if preset_or_size not in VIEWPORTS:
                raise ValueError(
                    f"Unknown viewport preset {preset_or_size!r}; expected one of {list(VIEWPORTS)}"
                )
            w, h = VIEWPORTS[preset_or_size]
        else:
            w, h = preset_or_size
        self.page.set_viewport_size({"width": int(w), "height": int(h)})

    def clear_errors(self) -> None:
        self.pageerrors.clear()
        self.console_errors.clear()
        self.failed_requests.clear()

    def assert_no_errors(self, *, allow_console_patterns: Sequence[str] = ()) -> None:
        compiled = [re.compile(pat, re.IGNORECASE) for pat in allow_console_patterns]
        unexpected_console = [
            rec
            for rec in self.console_errors
            if not any(rx.search(rec.text) for rx in compiled)
        ]
        if self.pageerrors or unexpected_console:
            parts: list[str] = []
            if self.pageerrors:
                parts.append(f"Uncaught pageerrors ({len(self.pageerrors)}): {self.pageerrors!r}")
            if unexpected_console:
                msgs = [f"[{r.location}] {r.text}" for r in unexpected_console]
                parts.append(f"Unexpected console.error ({len(msgs)}): {msgs!r}")
            raise AssertionError("\n".join(parts))

    def assert_no_horizontal_overflow(self, tolerance_px: int = 2) -> None:
        metrics = self.page.evaluate(
            """() => ({
                scrollWidth: Math.ceil(document.documentElement.scrollWidth),
                innerWidth: Math.ceil(window.innerWidth),
                bodyScrollWidth: document.body ? Math.ceil(document.body.scrollWidth) : 0
            })"""
        )
        max_scroll = max(int(metrics["scrollWidth"]), int(metrics["bodyScrollWidth"]))
        inner_w = int(metrics["innerWidth"])
        if max_scroll > inner_w + tolerance_px:
            raise AssertionError(
                f"Horizontal overflow detected: scrollWidth={max_scroll}px > "
                f"innerWidth={inner_w}px + tolerance={tolerance_px}px"
            )

    def canvas_pixel_stats(self, selector: str = "canvas") -> dict[str, int]:
        """Read `<canvas>` RGBA pixels and return non-blank/color-diversity/checksum stats."""
        stats = self.page.evaluate(
            """(sel) => {
                const canvas = document.querySelector(sel);
                if (!canvas) {
                    throw new Error("Canvas element not found for selector: " + sel);
                }
                const w = canvas.width;
                const h = canvas.height;
                if (w <= 0 || h <= 0) {
                    return {
                        width: w,
                        height: h,
                        total_pixels: 0,
                        non_transparent_pixels: 0,
                        unique_colors: 0,
                        checksum: 0
                    };
                }
                let data;
                try {
                    const ctx = canvas.getContext("2d");
                    if (ctx) {
                        data = ctx.getImageData(0, 0, w, h).data;
                    }
                } catch (_e) {
                    data = null;
                }
                if (!data) {
                    const off = document.createElement("canvas");
                    off.width = w;
                    off.height = h;
                    const octx = off.getContext("2d");
                    octx.drawImage(canvas, 0, 0);
                    data = octx.getImageData(0, 0, w, h).data;
                }
                let nonTransparent = 0;
                const colors = new Set();
                let hash = 2166136261 >>> 0;
                for (let i = 0; i < data.length; i += 4) {
                    const r = data[i];
                    const g = data[i + 1];
                    const b = data[i + 2];
                    const a = data[i + 3];
                    if (a > 0) nonTransparent++;
                    if (colors.size < 4096) {
                        colors.add(((r << 24) | (g << 16) | (b << 8) | a) >>> 0);
                    }
                    hash ^= r; hash = Math.imul(hash, 16777619) >>> 0;
                    hash ^= g; hash = Math.imul(hash, 16777619) >>> 0;
                    hash ^= b; hash = Math.imul(hash, 16777619) >>> 0;
                    hash ^= a; hash = Math.imul(hash, 16777619) >>> 0;
                }
                return {
                    width: w,
                    height: h,
                    total_pixels: w * h,
                    non_transparent_pixels: nonTransparent,
                    unique_colors: colors.size,
                    checksum: hash >>> 0
                };
            }""",
            selector,
        )
        return {k: int(v) for k, v in stats.items()}

    def assert_canvas_non_blank(self, selector: str = "canvas") -> dict[str, int]:
        stats = self.canvas_pixel_stats(selector)
        if (
            stats["width"] <= 0
            or stats["height"] <= 0
            or stats["non_transparent_pixels"] <= 0
            or stats["unique_colors"] < 2
        ):
            raise AssertionError(
                f"Canvas {selector!r} appears blank or single-color: {stats!r}"
            )
        return stats

    def assert_canvas_changed(
        self, before: Mapping[str, int], after: Mapping[str, int]
    ) -> None:
        if before.get("checksum") == after.get("checksum"):
            raise AssertionError(
                f"Canvas pixels did not change: before={dict(before)!r}, after={dict(after)!r}"
            )

    # ------------------------------------------------------------------
    # Resilient ARIA / role / label + optional data-testid locators (§3.6)
    # ------------------------------------------------------------------

    def chat_input(self) -> Any:
        return (
            self.page.locator('textarea[data-testid="chat-input"]')
            .or_(self.page.get_by_role("textbox", name=re.compile(r"message|prompt|ask|chat", re.I)))
            .or_(self.page.locator("textarea").last)
            .first
        )

    def send_button(self) -> Any:
        return (
            self.page.locator('[data-testid="send-button"]')
            .or_(self.page.get_by_role("button", name=re.compile(r"\bsend\b", re.I)))
            .first
        )

    def stop_button(self) -> Any:
        return (
            self.page.locator('[data-testid="stop-button"]')
            .or_(self.page.get_by_role("button", name=re.compile(r"\bstop\b", re.I)))
            .first
        )

    def new_chat_button(self) -> Any:
        return (
            self.page.locator('[data-testid="new-chat-button"]')
            .or_(self.page.get_by_role("button", name=re.compile(r"new chat", re.I)))
            .first
        )

    def model_switcher(self) -> Any:
        return (
            self.page.locator('[data-testid="model-switcher"]')
            .or_(self.page.get_by_role("combobox", name=re.compile(r"model", re.I)))
            .or_(self.page.locator("select").first)
            .first
        )

    def model_hub_tab(self) -> Any:
        return (
            self.page.locator('[data-testid="model-hub-tab"]')
            .or_(self.page.get_by_role("tab", name=re.compile(r"model hub|models", re.I)))
            .or_(self.page.get_by_role("button", name=re.compile(r"model hub|models", re.I)))
            .first
        )

    def telemetry_toggle(self) -> Any:
        return (
            self.page.locator('[data-testid="telemetry-toggle"]')
            .or_(self.page.get_by_role("button", name=re.compile(r"telemetry|spike|inspector", re.I)))
            .first
        )

    def params_toggle(self) -> Any:
        return (
            self.page.locator('[data-testid="params-toggle"]')
            .or_(self.page.get_by_role("button", name=re.compile(r"parameters|settings|params|lif", re.I)))
            .first
        )

    def spike_canvas(self) -> Any:
        return (
            self.page.locator('canvas[data-testid="spike-canvas"]')
            .or_(self.page.locator("canvas").first)
            .first
        )

    def theme_toggle(self) -> Any:
        return (
            self.page.locator('[data-testid="theme-toggle"]')
            .or_(self.page.get_by_role("button", name=re.compile(r"theme|dark|light", re.I)))
            .first
        )

    def close(self) -> None:
        try:
            self.context.close()
        except Exception:
            pass


class PlaywrightSession:
    """Session-scoped headless Chromium manager for Playwright E2E tests."""

    def __init__(self, *, headless: bool = True) -> None:
        self._headless = headless
        self._pw: Any = None
        self._browser: Any = None

    def start(self) -> "PlaywrightSession":
        if self._browser is not None:
            return self
        sync_api = _ensure_playwright_importable()
        self._pw = sync_api.sync_playwright().start()
        self._browser = self._pw.chromium.launch(
            headless=self._headless,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        return self

    def stop(self) -> None:
        browser = self._browser
        pw = self._pw
        self._browser = None
        self._pw = None
        if browser is not None:
            try:
                browser.close()
            except Exception:
                pass
        if pw is not None:
            try:
                pw.stop()
            except Exception:
                pass

    def __enter__(self) -> "PlaywrightSession":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    @property
    def browser_version(self) -> str:
        if self._browser is None:
            raise RuntimeError("PlaywrightSession has not been started")
        return str(self._browser.version)

    def new_page(
        self,
        *,
        viewport: str | tuple[int, int] = "chromebook_1366",
        color_scheme: Literal["dark", "light"] = "dark",
    ) -> TrackedPage:
        if self._browser is None:
            self.start()
        if isinstance(viewport, str):
            w, h = VIEWPORTS[viewport]
        else:
            w, h = viewport
        context = self._browser.new_context(
            viewport={"width": int(w), "height": int(h)},
            color_scheme=color_scheme,
        )
        page = context.new_page()
        return TrackedPage(page=page, context=context)
