"""Static and live Playwright compliance validator for `/generative_ui` HTML artifacts.

Enforces all Generative UI rules from PROJECT.md § Interface Contracts #6 and TEST_INFRA.md §3.7:
- External assets strictly limited to gstatic Tailwind CSS script.
- Semantic CSS variables (`--background`, `--card`, `--border`, `--foreground`,
  `--muted-foreground`, `--primary`, `--chart-*`) used; zero `:root`/`html` overrides.
- Zero hardcoded Tailwind surface classes (`bg-slate-*`, `bg-gray-*`, `bg-zinc-*`,
  `bg-neutral-*`, `bg-stone-*`, `text-white`, `bg-white`, `bg-black`).
- Zero `--vscode-*` / `--app-*` CSS variables and zero `<agent-embed>` tags.
- Live `themechange` listener present and redraws `<canvas>` cleanly; minimum 12px font size.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from helpers.browser import TrackedPage

DEFAULT_ARTIFACT_PATH: Path = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/"
    "jetski_remote_agents_3p_devbox/9d2d4f4c-8c16-402a-9438-f7bff48ab82d/"
    "inferent_chromebook_studio.html"
)

ALLOWED_EXTERNAL_SCRIPT_URL: str = (
    "https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"
)

REQUIRED_SEMANTIC_TOKENS: tuple[str, ...] = (
    "--background",
    "--card",
    "--border",
    "--foreground",
    "--muted-foreground",
    "--primary",
)

_SEMANTIC_COLOR_VAR_RE = re.compile(
    r"(--(?:background|card|card-foreground|popover|popover-foreground|primary|"
    r"primary-foreground|secondary|secondary-foreground|muted|muted-foreground|"
    r"accent|accent-foreground|destructive|destructive-foreground|border|input|"
    r"ring|chart-\d+))\s*:",
    re.IGNORECASE,
)

_FORBIDDEN_SURFACE_CLASS_RE = re.compile(
    r"\b(?:bg-(?:slate|gray|zinc|neutral|stone)-\d{2,3}|text-white|bg-white|bg-black)\b"
)

_FORBIDDEN_VAR_PREFIX_RE = re.compile(r"--(?:vscode|app)-[a-zA-Z0-9_-]*")

_CSS_URL_RE = re.compile(
    r"""(?:@import\s+(?:url\()?\s*|url\(\s*)['"]?((?:https?:)?//[^'"\)\s]+)['"]?""",
    re.IGNORECASE,
)

_VAR_REF_RE = re.compile(r"var\(\s*(--[a-zA-Z0-9_-]+)")
_CHART_VAR_RE = re.compile(r"^--chart-\d+$")
_THEMECHANGE_RE = re.compile(
    r"""addEventListener\s*\(\s*['"]themechange['"]|onthemechange\b""",
    re.IGNORECASE,
)
_ROOT_RULE_RE = re.compile(r"([^{}]+)\{([^{}]*)\}", re.DOTALL)


@dataclass
class ArtifactAuditResult:
    """Structured compliance audit report for a `/generative_ui` HTML artifact."""

    path: Path
    passed: bool
    external_urls: list[str]
    disallowed_urls: list[str]
    semantic_tokens_found: set[str]
    missing_semantic_tokens: set[str]
    root_color_overrides: list[str]
    forbidden_surface_classes: list[str]
    forbidden_var_prefixes: list[str]
    has_themechange_listener: bool
    has_agent_embed: bool
    min_computed_font_px: float | None = None
    canvas_redrew_on_themechange: bool | None = None
    errors: list[str] = field(default_factory=list)


def find_genui_artifact() -> Path:
    """Resolve the standalone `/generative_ui` HTML artifact path."""
    override = os.environ.get("INFERENT_GENUI_ARTIFACT")
    if override:
        return Path(override)
    return DEFAULT_ARTIFACT_PATH


class _ArtifactHtmlParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.external_urls: list[str] = []
        self.style_blocks: list[str] = []
        self.script_blocks: list[str] = []
        self.inline_styles: list[str] = []
        self.class_attrs: list[str] = []
        self.has_agent_embed: bool = False
        self._cur_tag: str | None = None
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t == "agent-embed":
            self.has_agent_embed = True

        if t in ("script", "img", "iframe", "source", "audio", "video"):
            src = attr_map.get("src", "").strip()
            if src.startswith(("http://", "https://", "//")):
                self.external_urls.append(src)
        if t == "link":
            href = attr_map.get("href", "").strip()
            if href.startswith(("http://", "https://", "//")):
                self.external_urls.append(href)

        cls = attr_map.get("class", "").strip()
        if cls:
            self.class_attrs.append(cls)
        st = attr_map.get("style", "").strip()
        if st:
            self.inline_styles.append(st)

        if t in ("style", "script"):
            self._cur_tag = t
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == self._cur_tag:
            text = "".join(self._buf)
            if t == "style":
                self.style_blocks.append(text)
            elif t == "script":
                self.script_blocks.append(text)
            self._cur_tag = None
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._cur_tag is not None:
            self._buf.append(data)


def _strip_css_comments(css: str) -> str:
    return re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)


def _strip_js_comments(js: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", "", js, flags=re.DOTALL)
    # Only strip line comments outside URLs (`http://`, `https://`)
    return re.sub(r"(?<!:)(?<!['\"])//[^\n]*", "", no_block)


def _selector_targets_root_or_html(selector_str: str) -> bool:
    for sel in selector_str.split(","):
        s = sel.strip().lower()
        if re.search(r"(^|[\s>+~])(:root|html)\b", s):
            return True
    return False


def validate_artifact_static(
    html_or_path: Path | str,
    *,
    is_raw_html: bool = False,
) -> ArtifactAuditResult:
    """Statically audit a `/generative_ui` HTML file or raw HTML string."""
    if is_raw_html:
        path = Path("<inline_html>")
        raw_html = str(html_or_path)
    else:
        path = Path(html_or_path)
        if not path.is_file():
            return ArtifactAuditResult(
                path=path,
                passed=False,
                external_urls=[],
                disallowed_urls=[],
                semantic_tokens_found=set(),
                missing_semantic_tokens=set(REQUIRED_SEMANTIC_TOKENS),
                root_color_overrides=[],
                forbidden_surface_classes=[],
                forbidden_var_prefixes=[],
                has_themechange_listener=False,
                has_agent_embed=False,
                errors=[f"Artifact file does not exist: {path}"],
            )
        raw_html = path.read_text(encoding="utf-8", errors="replace")

    parser = _ArtifactHtmlParser()
    parser.feed(raw_html)
    parser.close()

    errors: list[str] = []

    # 1. External URL allowlist check
    external_urls = list(parser.external_urls)
    cleaned_styles = [_strip_css_comments(s) for s in parser.style_blocks]
    for css in cleaned_styles:
        for m in _CSS_URL_RE.finditer(css):
            external_urls.append(m.group(1))
    disallowed_urls = [u for u in external_urls if u != ALLOWED_EXTERNAL_SCRIPT_URL]
    if disallowed_urls:
        errors.append(
            f"Disallowed external asset URLs (only {ALLOWED_EXTERNAL_SCRIPT_URL!r} allowed): "
            f"{disallowed_urls!r}"
        )

    # 2. Semantic CSS tokens usage (var(--...) across CSS, inline styles, and JS)
    cleaned_scripts = [_strip_js_comments(s) for s in parser.script_blocks]
    combined_css_and_js = "\n".join(cleaned_styles + parser.inline_styles + cleaned_scripts)
    tokens_found = set(_VAR_REF_RE.findall(combined_css_and_js))
    # Also accept JS getPropertyValue('--token') references
    for m in re.finditer(r"getPropertyValue\s*\(\s*['\"](--[a-zA-Z0-9_-]+)['\"]\s*\)", combined_css_and_js):
        tokens_found.add(m.group(1))

    missing_tokens = set(REQUIRED_SEMANTIC_TOKENS) - tokens_found
    if missing_tokens:
        errors.append(f"Missing required semantic CSS tokens: {sorted(missing_tokens)!r}")
    if not any(_CHART_VAR_RE.match(tok) for tok in tokens_found):
        errors.append("Missing semantic chart color token (`--chart-1`..`--chart-6`)")

    # 3. Zero :root / html semantic color overrides
    root_overrides: list[str] = []
    for css in cleaned_styles:
        for m in _ROOT_RULE_RE.finditer(css):
            selector_str, body = m.group(1), m.group(2)
            if _selector_targets_root_or_html(selector_str):
                for vm in _SEMANTIC_COLOR_VAR_RE.finditer(body):
                    root_overrides.append(vm.group(1))
    if root_overrides:
        errors.append(
            f"Semantic color tokens must NOT be overridden in :root/html CSS: {sorted(set(root_overrides))!r}"
        )

    # 4. Zero hardcoded Tailwind surface utility classes
    forbidden_classes: set[str] = set()
    for cls in parser.class_attrs:
        for fm in _FORBIDDEN_SURFACE_CLASS_RE.finditer(cls):
            forbidden_classes.add(fm.group(0))
    for js in cleaned_scripts:
        for fm in _FORBIDDEN_SURFACE_CLASS_RE.finditer(js):
            forbidden_classes.add(fm.group(0))
    if forbidden_classes:
        errors.append(
            f"Forbidden hardcoded Tailwind surface classes detected: {sorted(forbidden_classes)!r}"
        )

    # 5. Zero --vscode-* / --app-* prefixes
    forbidden_vars = sorted(set(_FORBIDDEN_VAR_PREFIX_RE.findall(combined_css_and_js)))
    if forbidden_vars:
        errors.append(f"Forbidden IDE CSS variables detected: {forbidden_vars!r}")

    # 6. Zero <agent-embed>
    if parser.has_agent_embed:
        errors.append("Forbidden <agent-embed> tag found in standalone artifact")

    # 7. themechange listener present
    all_js = "\n".join(cleaned_scripts)
    has_themechange = bool(_THEMECHANGE_RE.search(all_js))
    if not has_themechange:
        errors.append("Missing `themechange` event listener for live theme synchronization")

    return ArtifactAuditResult(
        path=path,
        passed=(len(errors) == 0),
        external_urls=external_urls,
        disallowed_urls=disallowed_urls,
        semantic_tokens_found=tokens_found,
        missing_semantic_tokens=missing_tokens,
        root_color_overrides=sorted(set(root_overrides)),
        forbidden_surface_classes=sorted(forbidden_classes),
        forbidden_var_prefixes=forbidden_vars,
        has_themechange_listener=has_themechange,
        has_agent_embed=parser.has_agent_embed,
        errors=errors,
    )


_DARK_THEME_VARS: dict[str, str] = {
    "--background": "#0d1117",
    "--card": "#161b22",
    "--card-foreground": "#f0f6fc",
    "--border": "#30363d",
    "--foreground": "#f0f6fc",
    "--muted": "#21262d",
    "--muted-foreground": "#8b949e",
    "--primary": "#58a6ff",
    "--primary-foreground": "#0d1117",
    "--secondary": "#21262d",
    "--secondary-foreground": "#c9d1d9",
    "--accent": "#1f6feb",
    "--accent-foreground": "#f0f6fc",
    "--destructive": "#f85149",
    "--destructive-foreground": "#ffffff",
    "--chart-1": "#58a6ff",
    "--chart-2": "#3fb950",
    "--chart-3": "#d29922",
    "--chart-4": "#f85149",
    "--chart-5": "#bc8cff",
    "--chart-6": "#39c5cf",
}

_LIGHT_THEME_VARS: dict[str, str] = {
    "--background": "#ffffff",
    "--card": "#f6f8fa",
    "--card-foreground": "#1f2328",
    "--border": "#d0d7de",
    "--foreground": "#1f2328",
    "--muted": "#eaeef2",
    "--muted-foreground": "#656d76",
    "--primary": "#0969da",
    "--primary-foreground": "#ffffff",
    "--secondary": "#eaeef2",
    "--secondary-foreground": "#1f2328",
    "--accent": "#ddf4ff",
    "--accent-foreground": "#0969da",
    "--destructive": "#cf222e",
    "--destructive-foreground": "#ffffff",
    "--chart-1": "#0969da",
    "--chart-2": "#1a7f37",
    "--chart-3": "#9a6700",
    "--chart-4": "#cf222e",
    "--chart-5": "#8250df",
    "--chart-6": "#1b7c83",
}


def validate_artifact_playwright(
    tracked_page: TrackedPage,
    artifact_path: Path | str,
    *,
    inject_theme_vars: bool = True,
    min_font_px: float = 12.0,
) -> ArtifactAuditResult:
    """Run static + live headless Chromium compliance audit on `/generative_ui` HTML artifact."""
    path = Path(artifact_path).resolve()
    result = validate_artifact_static(path, is_raw_html=False)
    if not path.is_file():
        return result

    page = tracked_page.page
    tracked_page.clear_errors()
    blocked_external: list[str] = []

    def _route_guard(route: Any) -> None:
        url = str(route.request.url)
        if (
            url.startswith("file://")
            or url.startswith("data:")
            or url.startswith("blob:")
            or url.startswith("http://127.0.0.1:")
            or url.startswith("http://localhost:")
            or url == ALLOWED_EXTERNAL_SCRIPT_URL
        ):
            route.continue_()
        else:
            blocked_external.append(url)
            route.abort("blockedbyclient")

    page.route("**/*", _route_guard)

    if inject_theme_vars:
        init_css = " ".join(f"{k}: {v};" for k, v in _DARK_THEME_VARS.items())
        root_rule = f":root {{ {init_css} }}"
        page.add_init_script(
            f"""() => {{
                const style = document.createElement("style");
                style.id = "__e2e_host_theme_vars";
                style.textContent = {root_rule!r};
                (document.head || document.documentElement).appendChild(style);
            }}"""
        )

    try:
        page.goto(path.as_uri(), wait_until="domcontentloaded", timeout=30000)
        page.wait_for_timeout(300)

        if blocked_external:
            result.disallowed_urls.extend(blocked_external)
            result.errors.append(
                f"Runtime attempted disallowed external network requests: {blocked_external!r}"
            )

        # Verify minimum computed font size >= min_font_px across visible text elements
        min_font = page.evaluate(
            """() => {
                let minPx = Infinity;
                const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
                let node;
                while ((node = walker.nextNode())) {
                    if (!node.nodeValue || !node.nodeValue.trim()) continue;
                    const el = node.parentElement;
                    if (!el) continue;
                    const tag = el.tagName.toLowerCase();
                    if (tag === "script" || tag === "style" || tag === "noscript") continue;
                    const cs = getComputedStyle(el);
                    if (cs.display === "none" || cs.visibility === "hidden" || parseFloat(cs.opacity) === 0) continue;
                    const rect = el.getBoundingClientRect();
                    if (rect.width <= 0 || rect.height <= 0) continue;
                    const fs = parseFloat(cs.fontSize);
                    if (!Number.isNaN(fs) && fs < minPx) {
                        minPx = fs;
                    }
                }
                return Number.isFinite(minPx) ? minPx : null;
            }"""
        )
        result.min_computed_font_px = float(min_font) if min_font is not None else None
        if result.min_computed_font_px is None:
            result.errors.append("No visible text nodes rendered in artifact")
        elif result.min_computed_font_px + 0.01 < min_font_px:
            result.errors.append(
                f"Computed font size {result.min_computed_font_px:.2f}px < minimum {min_font_px:.1f}px"
            )

        # Verify <canvas> presence and live redraw upon themechange event
        has_canvas = bool(page.locator("canvas").count() > 0)
        if not has_canvas:
            result.canvas_redrew_on_themechange = False
            result.errors.append("Artifact contains no <canvas> element for live visualization")
        else:
            before = tracked_page.canvas_pixel_stats("canvas")
            light_css = " ".join(f"{k}: {v};" for k, v in _LIGHT_THEME_VARS.items())
            page.evaluate(
                """(cssRule) => {
                    let st = document.getElementById("__e2e_host_theme_vars");
                    if (!st) {
                        st = document.createElement("style");
                        st.id = "__e2e_host_theme_vars";
                        (document.head || document.documentElement).appendChild(st);
                    }
                    st.textContent = cssRule;
                    document.documentElement.classList.remove("dark");
                    document.documentElement.classList.add("light");
                    document.documentElement.setAttribute("data-theme", "light");
                    window.dispatchEvent(new CustomEvent("themechange", { detail: { theme: "light" } }));
                    document.dispatchEvent(new CustomEvent("themechange", { detail: { theme: "light" } }));
                }""",
                f":root {{ {light_css} }}",
            )
            page.wait_for_timeout(200)
            after = tracked_page.canvas_pixel_stats("canvas")
            redrew = (
                after["non_transparent_pixels"] > 0
                and after["checksum"] != before["checksum"]
            )
            result.canvas_redrew_on_themechange = redrew
            if not redrew:
                result.errors.append(
                    f"Canvas did not redraw visibly on `themechange`: before={before!r}, after={after!r}"
                )

        # Check uncaught pageerrors & unexpected console.error
        if tracked_page.pageerrors:
            result.errors.append(f"Uncaught pageerrors: {tracked_page.pageerrors!r}")
        offline_allowed = re.compile(
            r"127\.0\.0\.1|localhost|ERR_CONNECTION_REFUSED|Failed to fetch|NetworkError|gstatic",
            re.IGNORECASE,
        )
        bad_console = [
            r.text for r in tracked_page.console_errors if not offline_allowed.search(r.text)
        ]
        if bad_console:
            result.errors.append(f"Unexpected console.error messages: {bad_console!r}")
    finally:
        try:
            page.unroute("**/*", _route_guard)
        except Exception:
            pass

    result.passed = len(result.errors) == 0
    return result
