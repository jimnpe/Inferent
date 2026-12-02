# E2E Test Infrastructure & Specification — Inferent Engine

> **Owner**: E2E Testing Track (`sub_orch_e2e`)  
> **Scope**: Opaque-box, requirement-driven 4-tier E2E test suite at `/home/antigravity/inferent/e2e_tests/` covering all 33 features (`F1`–`F33` in `PROJECT.md`) and all 18 empirical edge cases (`EC1`–`EC18`).

---

## 1. Test Philosophy

1. **Strictly Opaque-Box & Requirement-Driven**:
   - Every test exercises Inferent strictly through public end-user surfaces:
     - Compiled `inferent` binary (`INFERENT_BIN`, defaulting to `/home/antigravity/inferent/target/release/inferent`, falling back to `target/debug/inferent`).
     - CLI subcommands (`info`, `init-weights`, `inspect`, `run`, `bench`, `doctor`, `models`, `download`, `init-llm`, `convert`, `chat`, `gui`/`serve`).
     - Localhost HTTP/1.1 REST + SSE + CORS API (`http://127.0.0.1:<ephemeral_port>`).
     - Real headless Chromium (`Playwright 1.65.2` + Chromium 159) rendering the embedded ChatGPT PWA served by `inferent gui` and the standalone `/generative_ui` HTML artifact.
     - Chromebook shell scripts (`scripts/chromebook_build.sh`, `chromebook_install.sh`, `package_chromebook.sh`, `cross_build.sh`, `verify_artifacts.sh`, `verify_determinism.sh`) run inside sandboxed `HOME=<tmp>` environments.
   - **Zero Internal Rust Crate Coupling**: `e2e_tests/` NEVER imports, links, or compiles Rust crate internals from `crates/`.
2. **Progressive Testability**:
   - Tier 1 verifies each individual feature `F1`–`F33` in isolation without depending on more complex features for verification (e.g., CLI conversion verified by binary header parsing & `inferent inspect --strict`; API endpoints verified directly via HTTP/SSE before Playwright UI).
   - Tier 2 stresses boundary, corner, failure, and security conditions for each feature `F1`–`F33` + all 18 empirical edge cases.
   - Tier 3 verifies cross-feature pairwise interactions across subsystems.
   - Tier 4 executes realistic, full-stack Chromebook end-to-end workloads including real public ungated Hugging Face GGUFs, multi-turn Playwright ChatGPT sessions, artifact/determinism verification gates, and `/generative_ui` live CORS bridging.
3. **Zero-Fake & Zero-Skip Integrity**:
   - Every test makes concrete, falsifiable assertions against real program output, real binary files, real HTTP/SSE streams, real DOM/Canvas state, or real script outputs.
   - **Zero** vacuous `assert True`, **zero** silent `except: pass`, **zero** unconditional `pytest.skip(...)` hiding unimplemented features, and **zero** fake Python engines pretending to be Inferent.
4. **Resilient GUI Locators**:
   - Playwright tests prefer accessible ARIA roles, accessible labels, semantic HTML elements (`<textarea>`, `<canvas>`, `<main>`, `<aside>`, `role="button"`, `role="dialog"`, `role="alert"`), and text regex matchers.
   - Optional semantic `data-testid` conventions are documented in §3.6 and composed via `.or(...)` fallbacks so GUI tests never rely on brittle CSS class chains or XPath indices.
   - Every Playwright test asserts **zero uncaught `pageerror`** and **zero unexpected `console.error`** events during normal flows.

---

## 2. Complete Feature Inventory & Coverage Matrix (`F1`–`F33`)

Every feature in `PROJECT.md § Feature Inventory` maps to dedicated Tier 1 (`>=5`), Tier 2 (`>=5`), Tier 3 (pairwise), and Tier 4 (real-world) tests:

| ID | Feature | Primary Interface Surface | Tier 1 Target (`>=5`) | Tier 2 Target (`>=5`) | Edge Cases Covered |
|---|---|---|---|---|---|
| **F1** | Native Crostini Build (`x86_64` & `aarch64`) | `scripts/chromebook_build.sh`, `.cargo/config.toml`, `inferent info` | >=5 (`test_f01_f06_chromebook.py`) | >=5 (`test_f01_f06_chromebook.py`) | EC10 (no `target-cpu=native`), low-RAM `<4GiB`, `rustc >= 1.87` check |
| **F2** | Chromebook Cross-Compilation Matrix | `Cross.toml`, `scripts/cross_build.sh`, `.github/workflows/build-matrix.yml` | >=5 | >=5 | EC11 (musl/glibc targets, `-p inferent-cli --bin inferent` on musl) |
| **F3** | Zero-Dependency Portable Binary Isolation & Determinism | `scripts/verify_artifacts.sh` (Gates 1–4), `scripts/verify_determinism.sh`, `Cargo.lock` | >=5 (`@baseline` subset) | >=5 | EC11 (no `openssl-sys`/`aws-lc-sys`, cross-arch `readelf -d`, `--bin-only`) |
| **F4** | One-Command Chromebook Installer & Packaging | `scripts/chromebook_install.sh`, `scripts/package_chromebook.sh`, `README-CHROMEBOOK.md` | >=5 | >=5 | Sandboxed `HOME`, `--uninstall`, `--prefix`, tarball + `SHA256SUMS` |
| **F5** | ChromeOS App Launcher `.desktop` & Installable PWA | `.desktop`, `/manifest.webmanifest`, `/sw.js`, `/icon.svg` | >=5 | >=5 | Missing `garcon-url-handler`/`xdg-open` URL fallback, PWA manifest fields |
| **F6** | Chromebook Hardware Diagnostics | `inferent doctor [--json]`, `GET /api/system/info` | >=5 | >=5 | EC10 (SIMD report), RAM fit tiers, invalid `--models-dir` |
| **F7** | Curated Chromebook-Ready GGUF Catalog | `inferent models catalog`, `GET /api/catalog` | >=5 | >=5 | Offline catalog availability, exact catalog IDs/sizes/LFS SHA-256, RAM badges |
| **F8** | One-Click Streaming Download (Progress, Speed, ETA, Cancel, Resume) | `inferent download`, `POST /api/models/download`, `GET /api/jobs/{id}/events`, `POST /api/jobs/{id}/cancel` | >=5 | >=5 | EC12 (HTTP 206 resume, HTTP 200 truncate fallback), EC15 (cancel `.part` cleanup), 404/5xx/redirects |
| **F9** | One-Click "Download → Auto-Convert → Chat" Pipeline | `POST /api/models/download` (`auto_convert: true`), `inferent download --convert` | >=5 | >=5 | Failure at convert stage preserves valid `.gguf`, chained SSE state transitions |
| **F10** | Custom HF Repo Resolver, Direct HTTPS URL & Local `.gguf` Import | `GET /api/hf/resolve?repo=...`, `POST /api/models/import`, direct URL | >=5 | >=5 | Gated 401/403 repos, invalid repo format, non-GGUF upload magic rejection |
| **F11** | Offline Built-In Micro-LLM GGUF Generator | `inferent init-llm`, `POST /api/models/generate-micro` | >=5 | >=5 | `synthetic_micro_model: true` tag, invalid dims/layers/vocab, unwritable path |
| **F12** | SHA-256 Integrity Verification | Download SHA-256 check, catalog/LFS verification | >=5 | >=5 | EC13 (non-LFS `<10MB` `unverified_no_upstream_hash`), corrupt digest `.part` quarantine |
| **F13** | Model Storage Management & Cleanup | `inferent models list/rm`, `GET /api/models`, `DELETE /api/models/{id}` | >=5 | >=5 | 404 unknown ID, 409 busy/loaded model deletion guard, disk accounting |
| **F14** | Full GGUF v2/v3 Metadata & Multi-Quant Parser | `inferent inspect`, `inferent convert` on multi-quant GGUFs | >=5 (`@baseline` subset) | >=5 | EC1 (`Q5_0`/`Q4_1`/`Q4_K`/`Q6_K`/`BF16`), EC2 (omitted `head_count_kv`), EC7 (non-UTF-8 token bytes), EC14 (hostile GGUF) |
| **F15** | Genuine GGML Block Dequantizer (`f32`) | Conversion & numerical fidelity across GGML block formats | >=5 | >=5 | EC1 (all GGML types), misaligned block dims, truncated tensor payload |
| **F16** | Absmean 1.58-Bit Ternary Quantization & Selective Tensor Policy | `inferent convert` (`--quantize-embeddings`, `--quantize-lm-head`), `.infb` tensor dtypes | >=5 | >=5 | EC3 (tied embd), EC4 (Qwen2 F32 biases preserved), EC8 (zero-variance/NaN/Inf tensor) |
| **F17** | Streaming `INF1` v1 Writer with Embedded Metadata | `.infb` binary structure (`INF1` v1 header, 64B/4096B alignment, `__inferent.*.json`, `inferent inspect --strict`) | >=5 (`@baseline` subset) | >=5 | EC6 (32B GGUF -> strict 64B/4096B `.infb`), EC9 (streaming O(1 tensor)), reserved `[48..64]==0`, >64B name rejection |
| **F18** | Live Per-Tensor Conversion Progress, Analytics, Cancel & CLI/GUI Parity | `inferent convert [--json]`, `POST /api/models/convert`, SSE progress & cancel | >=5 | >=5 | EC15 (cancel removes `.infb.tmp`, preserves `.gguf`), authentic SNR/cosine/sparsity stats |
| **F19** | Embedded Pure-Rust Tokenizer (GPT-2 BPE & SentencePiece) | CLI/API tokenization & streaming decode on GPT-2 BPE and SentencePiece models | >=5 | >=5 | EC7 (split multi-byte UTF-8 emoji/CJK), `<0xHH>` byte fallback, unknown chars |
| **F20** | Chat Template Formatter & Context Window Manager | ChatML, Zephyr, Llama-3, Llama-2, Generic/Raw formatting & stop tokens | >=5 | >=5 | EC17 (context overflow oldest-turn truncation preserving system prompt), missing template fallback |
| **F21** | Genuine Zero-Copy Spiking Transformer Forward Pass | `inferent chat`, `POST /api/chat/stream`, `inferent run` / `bench` | >=5 (`@baseline` subset) | >=5 | EC2, EC3 (tied embd), EC4 (Qwen2 biases), EC5 (Qwen3 `head_dim` + QK-Norm), Hybrid vs Strict SNN modes |
| **F22** | Configurable Sampler & Deterministic Seed | `--temp`, `--top-p`, `--top-k`, `--repeat-penalty`, `--max-tokens`, `--seed` | >=5 | >=5 | Greedy `temp=0.0` determinism, identical seed reproducibility, degenerate `top_p`/`top_k`/NaN bounds |
| **F23** | Token-by-Token Streaming, Atomic Cancellation & Real-Time SNN Telemetry | `POST /api/chat/stream` SSE (`token`/`telemetry`/`done`), `POST /api/chat/stop`, CLI streaming | >=5 | >=5 | EC15 (1-token stop latency, `finish_reason: "cancelled"`), non-zero authentic telemetry metrics |
| **F24** | Responsive ChatGPT-Style Layout & Chromebook Viewports | Playwright against `GET /` on `inferent gui` | >=5 | >=5 | 1366×768, 1280×800, 1920×1080, 768px split viewports; dark/light theme persistence; 0 external CDNs |
| **F25** | Conversation Sidebar (CRUD, Search, Export, Persistence) | `/api/conversations*` + Playwright Sidebar UI | >=5 | >=5 | Corrupted conversation JSON isolation, path traversal conv IDs, MD & JSON export formats |
| **F26** | Message Thread, XSS-Safe Markdown/Code Rendering, Streaming & Actions | Playwright Chat Thread (bubbles, code Copy, Stop, Copy, Regenerate, Edit & resend) | >=5 | >=5 | EC16 (XSS `<script>`, `<img onerror>`, `javascript:` links blocked), EC17 (empty/whitespace ignored) |
| **F27** | Header Model Switcher & Dedicated Model Hub / SNN Converter UI | Playwright Header Switcher + Model Hub / Converter view | >=5 | >=5 | Hot-swap model, error banners on bad input/network, disk usage & cleanup controls |
| **F28** | System Prompt, Sampling & SNN LIF Parameters Panel | Playwright Parameters Drawer + API validation | >=5 | >=5 | Out-of-range LIF `beta` (`<=0` or `>1`), `threshold <= 0`, NaN rejection (client + server) |
| **F29** | Live SNN Telemetry & `<canvas>` Spike Raster Visualizer Drawer | Playwright Telemetry Drawer + `<canvas>` pixel/draw inspection | >=5 | >=5 | Honest Idle empty state (zero fabricated spikes), live non-blank spike raster during inference |
| **F30** | Keyboard Shortcuts, Empty States & Guided First-Run Onboarding | Playwright Keyboard (`Enter`, `Shift+Enter`, `Escape`, `Ctrl+K`, `Ctrl+/`) & 0-model UI | >=5 | >=5 | EC17 (0-model guided onboarding offering SmolLM2-135M + Offline Micro-LLM) |
| **F31** | `/generative_ui` Standalone Interactive HTML Artifact | Static validator + Playwright against `inferent_chromebook_studio.html` | >=5 | >=5 | EC18 (CSP allowlist, semantic tokens, no `:root` overrides/hardcoded surface classes, `>=12px`, `themechange` canvas redraw, honest Offline Preview + live JS LIF/1.58-bit lab) |
| **F32** | Security & Hardening | All HTTP/CLI file paths, download URLs, server binding, uploads, Markdown | >=5 | >=5 | EC14 (path traversal, null bytes, symlinks, SSRF `file://`/`ftp://`/`127.0.0.1`/RFC1918/`169.254.169.254`/`::1`/redirects), EC16 (XSS), `127.0.0.1` default bind |
| **F33** | Zero-Fake Integrity, Regression, Full E2E & Baseline Parity | Baseline 5 CLI subcommands, 14 C-ABI symbols, zero-fake reply verification | >=5 (`@baseline` subset) | >=5 | Non-echo authentic transformer outputs, real spike metrics vary with LIF params, zero stub/dummy behavior |

---

## 3. Test Architecture & Shared Fixtures

### 3.1 Directory Layout
```text
e2e_tests/
├── pytest.ini                      # testpaths, pythonpath, --strict-markers -ra, all tier/category/f1..f33 markers (no third-party plugin keys)
├── conftest.py                     # Session/function fixtures (binary, mock server, studio server, factory, Playwright, sandbox, micro_infb_model)
├── test_harness_selfcheck.py       # 21 self-verifying tests for all 7 helpers & baseline binary (100% PASS)
├── helpers/
│   ├── __init__.py
│   ├── binary.py                   # INFERENT_BIN discovery, subprocess CLI runner, INF1 binary inspector
│   ├── mock_hf_server.py           # Local loopback HTTP server (206 Range, 200 fallback, slow, corrupt, redirect, SSRF trap, HF API)
│   ├── gguf_builder.py             # Pure-Python GGUF v3 binary builder (all GGML types + arch variants + hostile GGUFs)
│   ├── studio_server.py            # `inferent gui` ephemeral-port server manager + HTTP/SSE client
│   ├── browser.py                  # Playwright Chromium 159 helpers, console/pageerror collectors, resilient locators
│   ├── chromebook_sandbox.py       # Sandboxed HOME/XDG/PATH environment for Chromebook script testing
│   └── artifact_validator.py       # Static + Playwright validator for `/generative_ui` HTML artifact
├── tier1/                          # >= 165 isolated feature coverage tests (>= 5 per F1–F33)
├── tier2/                          # >= 165 boundary, corner, edge-case & security tests (>= 5 per F1–F33)
├── tier3/                          # >= 35 cross-feature pairwise interaction tests
└── tier4/                          # >= 18 real-world end-to-end Chromebook application scenarios
```

### 3.2 Mock Loopback Download Server & SSRF Isolation Contract
- `MockHfServer` (`e2e_tests/helpers/mock_hf_server.py`) binds an ephemeral port on `127.0.0.1:0` in a background thread (`ThreadingHTTPServer`).
- Supported routes:
  - `/models/<name>.gguf` — full HTTP 200 + `Accept-Ranges: bytes` + HTTP 206 `Range: bytes=start-end` partial resume.
  - `/no-range/<name>.gguf` — ignores `Range` header and returns HTTP 200 full body (tests EC12 truncate-and-restart).
  - `/slow/<name>.gguf` — streams chunks slowly with configurable delay so mid-download cancellation can be tested deterministically (tests EC15).
  - `/corrupt/<name>.gguf` — serves bytes that mismatch the advertised SHA-256 (tests F12 quarantine).
  - `/redirect/<hops>/<target>` — HTTP 302 redirect chain (tests up to 5 hops & >5 redirect loop rejection).
  - `/redirect-ssrf` — HTTP 302 redirect to `http://127.0.0.1:<port>/ssrf-trap` or `http://169.254.169.254/latest/meta-data/` (tests F32 redirect SSRF guard).
  - `/ssrf-trap` — increments `server.ssrf_hits` and returns 200; security tests assert `server.ssrf_hits == 0`!
  - `/status/<code>` — returns deterministic 401/403/404/429/500/503 responses.
  - `/api/models/<owner>/<repo>` — returns Hugging Face API `?blobs=true` JSON with `siblings`, `lfs.sha256` (or `lfs: null` for non-LFS `<10MB`), `gated` flag, and `size`.
- **SSRF Isolation Rule**:
  - Default `studio_server` fixture runs `inferent gui` with **zero** loopback overrides (strict production F32 SSRF policy). All F32 security tests run against this default fixture and verify `127.0.0.1`, RFC1918, `169.254.169.254`, `::1`, `file://`, `ftp://`, and SSRF redirects are blocked with HTTP `400`/`403` and `ssrf_hits == 0`.
  - Dedicated `mock_download_studio_server` fixture passes opt-in test environment variables (`INFERENT_ALLOW_LOOPBACK_DOWNLOADS=1`, `INFERENT_HF_API_BASE=http://127.0.0.1:<port>`) ONLY for deterministic offline download-protocol tests (F8/F9/F10/F12) when not using live HF.

### 3.3 Synthetic GGUF v3 Binary Builder Contract
- `e2e_tests/helpers/gguf_builder.py` constructs exact, spec-compliant GGUF v3 binary files in pure Python (`struct`), supporting:
  - Tensor GGML types: `F32 (0)`, `F16 (1)`, `Q4_0 (2)`, `Q4_1 (3)`, `Q5_0 (6)`, `Q8_0 (8)`, `Q4_K (12)`, `Q6_K (14)`, `BF16 (30)` (plus `TQ1_0=34`, `TQ2_0=35`, `I2_S=36` fixtures where needed).
  - Architecture presets:
    - `llama` (standard MHA or GQA, optional omitted `head_count_kv`, untied or tied embeddings, SentencePiece or GPT-2 BPE tokenizer)
    - `qwen2` (with `blk.{i}.attn_{q,k,v}.bias` `F32` tensors, GPT-2 BPE `qwen2`, ChatML)
    - `qwen3` (explicit `head_dim != hidden_dim / num_heads`, `blk.{i}.attn_{q,k}_norm.weight` `F32`, tied embeddings)
  - Edge-case builders: 32-byte non-64B alignment, non-UTF-8 byte sequence inside `tokenizer.ggml.tokens`, zero-variance all-zero / NaN / Inf tensors, and hostile malformed GGUFs (bad magic, unsupported version 99, `metadata_kv_count = 2**64 - 1`, overlapping tensor spans, truncated data section, >64B tensor name).

### 3.4 `INF1` v1 Independent Binary Inspector
- `e2e_tests/helpers/binary.py` includes a pure-Python `parse_infb_header(path)` helper validating the frozen 64-byte `INF1` v1 header (`magic == b"INF1"`, `version == 1`, `flags & ~0x3 == 0`, `reserved[48:64] == b"\x00" * 16`, `data_section_offset % 4096 == 0`, `total_file_size == actual_size`) and 128-byte tensor directory entries (64B-aligned `data_offset`, 64B-aligned `row_stride_bytes` for `Bit1_58`, UTF-8 names `<= 64` bytes, metadata tensor JSON extraction for `__inferent.{arch,tokenizer,conversion}.json`).

### 3.5 Playwright & Studio Server Lifecycle
- `StudioServer` starts `inferent gui --host 127.0.0.1 --port <free_port> --models-dir <tmp_models> --data-dir <tmp_data> --no-open`, polls `GET /api/health` until ready (with clear diagnostic stderr dump on startup failure), and terminates cleanly on teardown.
- `browser.py` wraps Playwright Chromium (`headless=True`), attaching `page.on("pageerror", ...)` and `page.on("console", ...)` listeners, providing viewport helpers (`1366x768`, `1280x800`, `1920x1080`, `768x1024`), and canvas pixel readback (`toDataURL` / `getImageData` non-blank check).

### 3.6 Resilient GUI Locator Conventions
Playwright helpers locate UI controls using semantic ARIA roles, labels, placeholders, and text patterns first, with optional `data-testid` fallbacks via Playwright `.or(...)`:
- Chat input: `textarea[data-testid="chat-input"]` OR `page.get_by_role("textbox", name=/message|prompt|ask|chat/i)` OR `page.locator("textarea").last`
- Send button: `[data-testid="send-button"]` OR `page.get_by_role("button", name=/send/i)`
- Stop button: `[data-testid="stop-button"]` OR `page.get_by_role("button", name=/stop/i)`
- New Chat button: `[data-testid="new-chat-button"]` OR `page.get_by_role("button", name=/new chat/i)`
- Model switcher: `[data-testid="model-switcher"]` OR `page.get_by_role("combobox", name=/model/i)` OR `page.locator("select").first`
- Model Hub tab/button: `[data-testid="model-hub-tab"]` OR `page.get_by_role("button", name=/model hub|models/i)` OR `page.get_by_role("tab", name=/model hub|models/i)`
- Parameters / Telemetry drawer toggles: `[data-testid="telemetry-toggle"]` / `[data-testid="params-toggle"]` OR `page.get_by_role("button", name=/telemetry|spike|parameters|settings|inspector/i)`
- Spike raster canvas: `canvas[data-testid="spike-canvas"]` OR `page.locator("canvas").first`
- Theme toggle: `[data-testid="theme-toggle"]` OR `page.get_by_role("button", name=/theme|dark|light/i)`

### 3.7 `/generative_ui` Standalone HTML Artifact Contract
- Artifact path: `/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/9d2d4f4c-8c16-402a-9438-f7bff48ab82d/inferent_chromebook_studio.html` (overrideable via `INFERENT_GENUI_ARTIFACT` env var).
- Validated both statically (`artifact_validator.py`) and live in Playwright Chromium:
  - Only external script/link URL allowed: `https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js`.
  - Semantic CSS variables (`--background`, `--card`, `--border`, `--foreground`, `--muted-foreground`, `--primary`, `--chart-1..6`) used; zero local `:root` color overrides; zero hardcoded `bg-slate-*`/`bg-gray-*`/`bg-zinc-*`/`text-white` surface utilities; zero `--vscode-*`/`--app-*`.
  - Minimum computed font size `>= 12px` on visible text.
  - Live `themechange` event listener redraws `<canvas>` without clearing simulation state.
  - Honest "Offline Studio Preview" banner + functional JS LIF & 1.58-bit ternary lab when disconnected; live CORS connection to `inferent gui` when connected.

### 3.8 Python 3.12 Runtime Bridge & Stdlib-Only Rule (Verified)
- `pytest 9.2.0` runs from `/opt/pipx/venvs/pytest/bin/python` (CPython `3.12.3`) with **zero** third-party packages or `pytest11` plugins (`pytest.ini` intentionally omits `timeout` and `asyncio_mode`).
- `playwright 1.65.2` + Chromium `159.0.8154.6` (`/opt/ms-playwright`) are installed under `/opt/pyenv/versions/3.12.16/lib/python3.12/site-packages`.
- `e2e_tests/helpers/browser.py::_ensure_playwright_importable()` transparently bridges matching CPython `3.12.*` `site-packages` into `sys.path` on lazy import so bare `pytest -v e2e_tests/...` launches headless Chromium 159 without installing packages or mutating venvs.
- **100% Stdlib Rule**: All other 6 helpers (`binary.py`, `mock_hf_server.py`, `gguf_builder.py`, `studio_server.py`, `chromebook_sandbox.py`, and static `artifact_validator.py`) use Python stdlib exclusively (zero `requests`, `httpx`, `urllib3`, or Rust crate imports).

### 3.9 Exact Baseline Prebuilt Binary Quirks (`@pytest.mark.baseline` Anchor)
- **Binary resolution order**: `INFERENT_BIN` -> `target/release/inferent` -> `target/debug/inferent`.
- **Clap `--page-aligned` quirk**: `inferent init-weights` defines `--page-aligned` as a `SetTrue` boolean flag defaulting to `true`. Passing `--page-aligned=false` fails with exit code `2` (never pass `=false`).
- **`MappedWeights::open_strict` semantics**: Enforces 64-byte alignment on mmap base and every tensor `data_offset` (`data_offset % 64 == 0`); does NOT fail solely on `all_rows_64B=false` for GGUFs. A 32B-aligned GGUF whose tensor offset falls at `mod 64 == 32` fails `inspect --strict` (EC6).
- **`INF1` v1 64B-padded metadata JSON**: Under `INFB_FLAG_CACHE_ALIGNED_ROWS` (`bit 0`), 1D `DType::U8` metadata tensors (`__inferent.{arch,tokenizer,conversion}.json`) have `row_stride_bytes = align_up(dims[0], 64)` with trailing NUL padding. `InfbFile.read_metadata_json()` slices `raw[data_offset : data_offset + entry.dims[0]]` before `json.loads()`.
- **Baseline GGML types accepted today** (9 types): `F32(0)`, `F16(1)`, `Q4_0(2)`, `Q8_0(8)`, `Q2_K(10)`, `I8(24)`, `TQ1_0(34)`, `TQ2_0(35)`, `InferentBit1_58(100)`. M1 adds the remaining 11 types (`Q4_1=3`, `Q5_0=6`, `Q5_1=7`, `Q8_1=9`, `Q3_K=11`, `Q4_K=12`, `Q5_K=13`, `Q6_K=14`, `Q8_K=15`, `BF16=30`, `I2_S=36`) and raw-byte tolerant non-UTF-8 token metadata (EC7). `helpers/gguf_builder.py` implements encoders + reference pure-Python dequantizers for all 20 types.

### 3.10 Finalized Helper Module Exports & `conftest.py` Fixtures (E2/E3 Reuse Contract)
- **`helpers.binary`**: `REPO_ROOT`, `CACHE_LINE_SIZE`, `MIN_PAGE_SIZE`, `INFB_MAGIC`, `INFB_VERSION`, `INFB_HEADER_SIZE`, `INFB_TENSOR_ENTRY_SIZE`, `INFB_TENSOR_NAME_MAX_BYTES`, `INFB_FLAG_CACHE_ALIGNED_ROWS`, `INFB_FLAG_PAGE_ALIGNED_DATA`, `INFB_KNOWN_FLAGS_MASK`, `EXPECTED_C_ABI_SYMBOLS` (14 symbols), `ALLOWED_CORE_RUNTIME_RE`, `DType`, `CliResult`, `InfbHeader`, `InfbTensorEntry`, `InfbFile`, `find_inferent_bin()`, `find_artifact_dir()`, `sha256_file()`, `run_cli(args, *, bin_path, env, inherit_env=True, cwd, timeout, stdin_text, check)`, `parse_infb_header(path, *, validate_strict=True)`, `read_infb_metadata_json(path, tensor_name)`, `parse_info_output()`, `parse_inspect_output()`, `parse_run_output()`, `parse_bench_output()`.
- **`helpers.mock_hf_server`**: `RecordedRequest`, `RegisteredModel`, `HfRepoFile`, `MockHfServer(host, port, slow_chunk_bytes, slow_delay_s)` (`register_model`, `register_model_file`, `register_hf_repo`, `set_ssrf_redirect_target`, `reset_logs`, `model_url`, `no_range_url`, `slow_url`, `corrupt_url`, `redirect_url`, `redirect_ssrf_url`, `ssrf_trap_url`, `status_url`, `hf_api_url`, `requests_for`, `range_headers_for`, `ssrf_hits`).
- **`helpers.gguf_builder`**: `GgmlType` (all 20 IDs + `block_geometry()`), `GgufValueType` (0..=12), `GgufTensorSpec`, `GgufBuilder`, `align_up`, `encode_{f32,f16,bf16,i8,q4_0,q4_1,q5_0,q5_1,q8_0,q8_1,q2_k,q3_k,q4_k,q5_k,q6_k,q8_k,tq1_0,tq2_0,i2_s,inferent_bit1_58}`, `encode_tensor()`, `dequantize_tensor()`, `build_minimal_valid_gguf()`, `build_llama_gguf()`, `build_qwen2_gguf()`, `build_qwen3_gguf()`, `build_mixed_quant_gguf()`, `build_zero_or_nan_gguf()`, `build_hostile_gguf()` (9 variants).
- **`helpers.studio_server`**: `HttpResponse`, `SseEvent`, `find_free_port()`, `parse_sse_lines(line_iter, *, max_events, on_event)`, `StudioServer` (`build_env`, `start`, `stop`, `read_logs`, `request`, `get`, `post`, `patch`, `delete`, `options`, `upload_raw`, `stream_sse`, `wait_for_job`).
- **`helpers.browser`**: `VIEWPORTS`, `ConsoleRecord`, `TrackedPage` (`goto`, `set_viewport`, `clear_errors`, `assert_no_errors`, `assert_no_horizontal_overflow`, `canvas_pixel_stats`, `assert_canvas_non_blank`, `assert_canvas_changed`, plus all 10 resilient locators), `PlaywrightSession`, `_ensure_playwright_importable()`.
- **`helpers.chromebook_sandbox`**: `ChromebookSandbox` (`home`, `xdg_data_home`, `xdg_config_home`, `xdg_cache_home`, `bin_dir`, `logs_dir`, `install_shim`, `install_browser_launcher_shims`, `install_fake_rustc`, `install_fake_cargo`, `env(..., strip_system_launchers=False)`, `read_log`, `run_script`).
- **`helpers.artifact_validator`**: `DEFAULT_ARTIFACT_PATH`, `ALLOWED_EXTERNAL_SCRIPT_URL`, `REQUIRED_SEMANTIC_TOKENS`, `ArtifactAuditResult`, `find_genui_artifact()`, `validate_artifact_static()`, `validate_artifact_playwright()`.
- **`conftest.py` fixtures**: Session-scoped `repo_root`, `inferent_bin`, `artifact_dir`, `genui_artifact_path`, `playwright_session`; function-scoped `models_dir`, `data_dir`, `mock_hf_server`, `studio_server` (strict SSRF default), `mock_download_studio_server` (opt-in loopback), `studio_server_factory`, `page`, `chromebook_sandbox`, `micro_infb_model`.

---

## 4. Real-World Tier 4 Chromebook Scenarios (`>= 18` Scenarios)

1. **T4-01**: Fresh Chromebook Zero-Model Onboarding -> Generate Offline Micro-LLM -> Convert to `.infb` -> Strict Inspect -> Multi-Turn Playwright ChatGPT Streaming + Telemetry.
2. **T4-02**: Real Public Ungated HF Model (`raincandy-u/TinyStories-656K-Q8_0-GGUF`, 749 KB, non-LFS) Download -> Non-LFS SHA-256 Honest Labeling -> 1.58-Bit `.infb` Conversion -> `inferent inspect --strict` -> CLI & GUI Chat.
3. **T4-03**: Real Public Ungated HF Model (`ggml-org-dev/stories15M`, `stories15M-q8_0.gguf`, 25.4 MiB, verified LFS SHA-256, omitted `head_count_kv`) Download -> SHA-256 Verify -> Convert -> Strict Inspect -> CLI Chat + Telemetry.
4. **T4-04**: Flagship Chromebook Starter (`unsloth/SmolLM2-135M-Instruct-GGUF`, `SmolLM2-135M-Instruct-Q8_0.gguf`, 138.1 MiB, verified LFS SHA-256, tied embeddings, GPT-2 BPE ChatML) Full Pipeline -> Download -> SHA-256 -> Convert -> Playwright ChatGPT Session + Spike Raster + Export + Source `.gguf` Cleanup.
5. **T4-05**: Mixed-Quant Real Chromebook Model Format (`Q4_K_M`-style `Q5_0`+`Q4_K`+`Q6_K`+`Q8_0`+`F32` + `Q4_1` non-256 dims) End-to-End Conversion -> Alignment Audit -> Inference.
6. **T4-06**: Qwen2.5 Architecture Workload (Q/K/V `F32` biases, untied LM head, ChatML, GQA) End-to-End Conversion -> Bias Preservation Audit -> Chat Streaming.
7. **T4-07**: Qwen3 Architecture Workload (explicit `head_dim != dim/heads`, QK-Norm `F32`, tied embeddings) End-to-End Conversion -> Strict Inspect -> Chat Streaming.
8. **T4-08**: Hybrid Spiking-Gated vs Strict Event-Driven Spike-Only Mode Comparative Telemetry Session (verifying authentic spike rate, skipped zero ops, ternary add/subs respond to LIF `beta`/`threshold`/`snn_mode`).
9. **T4-09**: Full Playwright ChatGPT UX Workflow (multi-turn thread, fenced code block Copy, Regenerate, Edit & resend, conversation rename/search, server restart persistence, Markdown & JSON export).
10. **T4-10**: Multi-Viewport Chromebook Responsive Audit (`1366x768`, `1280x800` Pixelbook, `1920x1080`, `768px` split) + Light/Dark Theme Persistence + PWA Manifest & Service Worker Check.
11. **T4-11**: Full Chromebook Build, Install, Package & Uninstall Lifecycle (`chromebook_build.sh`, `chromebook_install.sh`, `package_chromebook.sh`, `.desktop`, SVG icon, `SHA256SUMS`, `--uninstall`) in Sandboxed `HOME`.
12. **T4-12**: Chromebook Cross-Compilation Matrix & Verification Script Suite (`Cross.toml` validation, `cross_build.sh --dry-run --chromebook`, `build-matrix.yml` syntax/targets, `bash -n` on all scripts).
13. **T4-13**: Cloud Build Plan Binary Isolation & C-ABI Parity Gate (`scripts/verify_artifacts.sh` Gates 1–4: 14 C-ABI symbols across `libinferent.so`/`libinferent.a`, core-only `ldd` allowlist, zero `openssl-sys`/`aws-lc-sys` in `Cargo.lock`, SHA-256 manifest).
14. **T4-14**: Deterministic Build Verification (`scripts/verify_determinism.sh` + `.cargo/config.toml` no-native-CPU invariant + `Dockerfile.deterministic` asset hermeticity).
15. **T4-15**: `/generative_ui` Standalone HTML Artifact Dual-Mode Scenario (static CSP/semantic-token audit + Offline Preview + interactive JS LIF/ternary lab + `themechange` canvas redraw + live localhost CORS bridge to running `inferent gui`).
16. **T4-16**: Interrupted Network & Recovery Scenario (HTTP 206 partial resume + HTTP 200 fallback + corrupt SHA-256 quarantine + clean retry -> convert -> chat).
17. **T4-17**: Hostile Security Hardening Session (SSRF `127.0.0.1`/`169.254.169.254`/`file://`/redirect trap + path traversal + symlink escape + malformed GGUF + XSS Markdown payload against live `inferent gui` verifying server stays healthy and uncorrupted).
18. **T4-18**: Multi-Model Storage Lifecycle & Deterministic Reproducibility Session (install multiple models, hot-swap active model, reclaim disk by deleting `.gguf` while keeping `.infb`, verify greedy `temp=0.0` + fixed `--seed` determinism across CLI and HTTP SSE).

---

## 5. Coverage Thresholds & Verification Rules

| Tier | Directory | Minimum Count | Requirement |
|---|---|---|---|
| **Self-Check** | `e2e_tests/test_harness_selfcheck.py` | >= 15 (Actual: **21**) | 100% PASS immediately during E2E Track |
| **Tier 1** | `e2e_tests/tier1/` | **>= 165** (Actual: **167**) | >= 5 isolated happy-path tests per feature (`F1`–`F33`); **16** `@baseline` tests 100% PASS immediately |
| **Tier 2** | `e2e_tests/tier2/` | **>= 165** | >= 5 boundary/corner/security tests per feature (`F1`–`F33`); covers all 18 edge cases (`EC1`–`EC18`) |
| **Tier 3** | `e2e_tests/tier3/` | **>= 35** | Cross-feature pairwise interaction tests |
| **Tier 4** | `e2e_tests/tier4/` | **>= 18** | Realistic Chromebook end-to-end workloads |
| **Total (T1–T4)** | `e2e_tests/tier{1,2,3,4}/` | **>= 383** | 0 collection/syntax/import errors; 0 vacuous tests; 0 unconditional skips |

### 5.1 Implemented Tier 1 File-to-Feature Matrix (E1 — 167 Tests across F1–F33)

| Module (`e2e_tests/tier1/`) | Features Covered | Collected Tests | Per-Feature Counts | `@baseline` Tests |
|---|---|---:|---|---:|
| `test_f01_f06_chromebook.py` | F1–F6 | **30** | F1=5, F2=5, F3=5, F4=5, F5=5, F6=5 | 8 (F1=2, F2=2, F3=4) |
| `test_f07_f13_models_download.py` | F7–F13 | **35** | F7=5, F8=5, F9=5, F10=5, F11=5, F12=5, F13=5 | 0 |
| `test_f14_f18_converter_infb.py` | F14–F18 | **25** | F14=5, F15=5, F16=5, F17=5, F18=5 | 3 (F14=2, F17=1) |
| `test_f19_f23_runtime_snn.py` | F19–F23 | **26** | F19=5, F20=5, F21=6, F22=5, F23=5 | 2 (F21=2) |
| `test_f24_f30_chatgpt_gui.py` | F24–F30 | **35** | F24=5, F25=5, F26=5, F27=5, F28=5, F29=5, F30=5 | 0 |
| `test_f31_f33_genui_security_integrity.py` | F31–F33 | **16** | F31=5, F32=6, F33=5 | 3 (F33=3) |
| **Total Tier 1** | **F1–F33 (all 33)** | **167** | **Every feature F1–F33 `>= 5` (min=5, max=6)** | **16 (100% PASS)** |

### Canonical Verification Commands
- **E2E Track Verification (while M1–M5 build in parallel)**:
  ```bash
  pytest --collect-only -q e2e_tests/
  pytest --collect-only -q e2e_tests/tier1/
  pytest --collect-only -q e2e_tests/tier2/
  pytest --collect-only -q e2e_tests/tier3/
  pytest --collect-only -q e2e_tests/tier4/
  pytest -v e2e_tests/test_harness_selfcheck.py
  pytest -v -m baseline e2e_tests/tier1/
  ```
- **M6 Full Acceptance Verification (after M1–M5 + `TEST_READY.md`)**:
  ```bash
  pytest -v e2e_tests/tier1/
  pytest -v e2e_tests/tier2/
  pytest -v e2e_tests/tier3/
  pytest -v e2e_tests/tier4/
  ```
