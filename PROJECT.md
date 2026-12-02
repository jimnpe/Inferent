# Project: Inferent Engine — Chromebook Studio & 1.58-Bit SNN LLM Runtime

## Architecture

Inferent Engine (`/home/antigravity/inferent`) is a zero-copy, event-driven 1.58-bit Spiking Neural Network (SNN) LLM execution runtime in Rust, extended to fulfill the user's request (`ORIGINAL_REQUEST.md`) for full Chromebook ("googlebook": ChromeOS Crostini Linux on `x86_64` and `aarch64`) compilation & execution, a full ChatGPT-style GUI with one-click model downloading and GGUF→1.58-bit SNN conversion, and a standalone `/generative_ui` interactive HTML artifact.

### High-Level Data Flow
```
Hugging Face / Custom HTTPS URL / Local .gguf / Offline Micro-LLM Generator
       │  (Pure-Rust HTTPS: ureq + rustls + ring + webpki-roots, HTTP 206 resume, SHA-256)
       ▼
Local Model Store (~/.local/share/inferent/models/*.gguf)
       │  (Zero-copy mmap GGUF v2/v3 parser -> exact GGML block dequantizer ->
       │   absmean 1.58-bit ternary quantization + per-row scales -> streaming INF1 writer)
       ▼
Zero-Copy Single-File .infb (INF1 v1, 64B cache-aligned rows, 4096B page-aligned data)
  ├── __inferent.arch.json       (DType::U8 metadata tensor)
  ├── __inferent.tokenizer.json  (DType::U8 metadata tensor)
  ├── __inferent.conversion.json (DType::U8 metadata tensor)
  ├── token_embd.weight          (DType::F16 default, or Bit1_58)
  ├── blk.{i}.*_norm.weight / *.bias (DType::F32)
  └── blk.{i}.{attn_q,k,v,output,ffn_gate,up,down}.weight (DType::Bit1_58) + *.row_scales (DType::F32)
       │  (MappedWeights::open_strict -> SnnLlmModel -> SnnLlmSession)
       ▼
Genuine Spiking Transformer Execution Engine (crates/inferent-llm + inferent-snn)
  ├── Tokenizer (GPT-2 byte-BPE & SentencePiece + streaming UTF-8 + ChatML/Zephyr/Llama3)
  ├── RMSNorm -> SIMD 1.58-bit BitLinear (AVX-512/AVX2/NEON/Scalar, parallel row chunks)
  ├── RoPE (Normal & NeoX, explicit head_dim, optional Qwen3 QK-Norm & Qwen2 biases)
  ├── GQA/MHA Causal Attention + Bounded KV Cache
  ├── SwiGLU / BitNet SubLN+ReLU² + LifLayer membrane integration + TemporalRingBuffer
  │     (Hybrid Spiking-Gated default mode + Strict Event-Driven Spike-Only mode)
  └── Sampler (temp/top-k/top-p/repeat-penalty/seed) -> SSE token + live SNN telemetry stream
       │
       ▼
Single Self-Contained `inferent` Binary (crates/inferent-studio + crates/inferent-cli)
  ├── Pure-Rust HTTP/1.1 + SSE + CORS server (127.0.0.1:7860)
  ├── Embedded Zero-CDN ChatGPT PWA UI (crates/inferent-studio/assets/)
  ├── ChromeOS App Launcher .desktop + garcon-url-handler/xdg-open + PWA Shelf Install
  └── Localhost CORS Bridge <-> Standalone `/generative_ui` HTML Artifact
```

### Non-Negotiable Architecture & Build Invariants
1. **Zero Non-Core Dynamic Dependencies (`scripts/verify_artifacts.sh` Gate 3)**: `inferent` and `libinferent.so` MUST dynamically link ONLY `libc`, `libm`, `libdl`, `libpthread`, `libgcc_s`, `ld-linux`, `linux-vdso` (or be statically linked via `musl`). **NEVER** add `openssl-sys`, `native-tls`, `aws-lc-sys`, `libz-sys`, GTK, or WebKitGTK. Verify `! grep -E 'name = "(openssl-sys|aws-lc-sys)"' Cargo.lock`.
2. **100% Frozen C-ABI Parity (`scripts/verify_artifacts.sh` Gate 2)**: `crates/inferent-ffi` and `crates/inferent-ffi/include/inferent.h` MUST remain untouched (all 14 `inferent_*` symbols identical in `libinferent.so` and `libinferent.a`, zero HTTP/GUI/TLS bloat).
3. **100% Backward Compatibility**: All 53 existing workspace tests, frozen `INF1` v1 binary header (`[48..64] == 0`, flags bits 0–1 only), and all 5 existing CLI subcommands (`info`, `init-weights`, `inspect`, `run`, `bench`) MUST pass without regression.
4. **Deterministic & Portable Builds**: Never pass `-C target-cpu=native` (`.cargo/config.toml`). Store all embedded web assets inside `crates/inferent-studio/assets/` so `docker/Dockerfile.deterministic`'s `COPY crates ./crates` stays hermetic and `scripts/verify_determinism.sh --mode docker --verify-artifacts` remains bit-identical.
5. **Safety & Lint Discipline**: `#![forbid(unsafe_code)]` preserved in `inferent-core`, safe `inferent-snn` modules, and new `inferent-llm`. `cargo clippy --locked --workspace --all-targets -- -D warnings` MUST exit 0 (including `missing_debug_implementations`, `rust_2018_idioms`, `unsafe_op_in_unsafe_fn = "deny"`, `undocumented_unsafe_blocks`).
6. **Zero-Fake Integrity Mandate**: Every download, GGML dequantization, 1.58-bit quantization, `.infb` archive, transformer forward pass, LIF spiking event, and telemetry metric MUST be 100% authentic. No hardcoded/echo/template chat responses, no stubbed conversions, no fabricated random spikes.

---

## Code Layout

```text
/home/antigravity/inferent/
├── Cargo.toml                           # Workspace (7 crates) + pure-Rust deps (serde, serde_json, ureq[rustls/ring/webpki-roots], sha2, regex)
├── Cargo.lock                           # Locked, audited: ZERO openssl-sys, ZERO aws-lc-sys
├── Cross.toml                           # 4 Cloud Build Plan targets + aarch64-unknown-linux-gnu + x86_64/aarch64-unknown-linux-musl
├── PROJECT.md                           # Living master project specification (Orchestrator-owned)
├── TEST_INFRA.md                        # E2E testing methodology & inventory (E2E Orchestrator-owned)
├── TEST_READY.md                        # E2E suite completion signal (E2E Orchestrator-owned)
├── README-CHROMEBOOK.md                 # End-user Chromebook ("googlebook") build/install/run guide (M5)
├── crates/
│   ├── inferent-core/                   # [M1] #![forbid(unsafe_code)] + src/llm.rs (shared LLM/SNN/tokenizer/telemetry DTOs)
│   ├── inferent-memory/                 # [M1] + full GgmlType & KV metadata in gguf.rs, src/dequant.rs, streaming InfbStreamWriter in format.rs, mmap helpers
│   ├── inferent-snn/                    # [M1] + per-row quant/forward & parallel matvec in bitlinear.rs, src/ops.rs, aarch64.rs NEON compile verification
│   ├── inferent-ffi/                    # [FROZEN] 14 C-ABI symbols & include/inferent.h untouched
│   ├── inferent-llm/                    # [M2] NEW #![forbid(unsafe_code)] zero-net/GUI crate: converter.rs, synthetic.rs, tokenizer.rs, kv_cache.rs, sampler.rs, model.rs
│   ├── inferent-studio/                 # [M3 backend, M4 assets] NEW pure-Rust Studio server + HF downloader + embedded ChatGPT PWA
│   │   ├── Cargo.toml                   # [M3]
│   │   ├── src/                         # [M3] lib.rs, catalog.rs, downloader.rs, store.rs, doctor.rs, jobs.rs, api.rs
│   │   └── assets/                      # [M4] index.html, styles.css, app.js, manifest.webmanifest, sw.js, icon.svg
│   └── inferent-cli/                    # [M3] 5 existing subcommands + doctor, models, download, init-llm, convert, chat, gui/serve
├── scripts/                             # [M5]
│   ├── chromebook_build.sh              # Native Crostini build (x86_64/aarch64, rustc >=1.87 check, <4GB low-RAM thin-LTO auto-tuning)
│   ├── chromebook_install.sh            # Installs ~/.local/bin/inferent, .desktop ChromeOS App Launcher, SVG icon, --uninstall
│   ├── package_chromebook.sh            # Portable dist/ tarball + SHA256SUMS bundler
│   ├── cross_build.sh                   # Extended w/ --chromebook preset, -p inferent-cli --bin inferent for musl, native-cross mode
│   ├── verify_artifacts.sh              # Extended w/ cross-arch readelf -d NEEDED check & --bin-only for musl
│   └── verify_determinism.sh            # Verified passing in --mode docker --verify-artifacts
├── .github/workflows/build-matrix.yml   # [M5] Updated w/ Linux aarch64 + musl + chromebook script lints
└── e2e_tests/                           # [E2E Testing Track] Opaque-box pytest + Playwright Chromium E2E test suite (Tiers 1–4 + Tier 5)
    ├── conftest.py                      # Fixtures: binary path, mock loopback HF HTTP server, studio server lifecycle, Playwright browser
    ├── tier1/                           # Feature Coverage (>=5 tests per feature across F1–F33)
    ├── tier2/                           # Boundary, Corner & Security Cases (>=5 tests per feature)
    ├── tier3/                           # Cross-Feature Pairwise Interactions
    ├── tier4/                           # Real-World End-to-End Chromebook Application Scenarios
    └── tier5/                           # [M6 Phase 2] White-box Adversarial Coverage Hardening tests

Artifact Deliverable (outside repo):
/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/9d2d4f4c-8c16-402a-9438-f7bff48ab82d/
└── inferent_chromebook_studio.html      # [M4] Standalone `/generative_ui` HTML artifact (UserFacing: true, RequestFeedback: false)
```

---

## Feature Inventory

Every feature discovered across Step 0 Surveys (`survey_1`, `survey_2`, `survey_3`) is assigned a Milestone (0 unassigned):

| # | Feature | Description | Milestone | Source |
|---|---------|-------------|-----------|--------|
| F1 | Native Crostini Build (x86_64 & aarch64) | Compile natively on ChromeOS Crostini (Intel/AMD x86_64 & ARM64) without `-C target-cpu=native`, auto-detecting low RAM (<4 GiB thin-LTO) and enforcing `rustc >= 1.87`; verify `aarch64.rs` NEON compiles & passes under QEMU | M1 (NEON) + M5 | survey_2, survey_3 |
| F2 | Chromebook Cross-Compilation Matrix | Extend `Cross.toml`, `scripts/cross_build.sh`, and CI for `aarch64-unknown-linux-gnu`, `x86_64-unknown-linux-musl`, and `aarch64-unknown-linux-musl` (`-p inferent-cli --bin inferent` on musl to avoid `cdylib` + `+crt-static` conflict) | M5 | survey_2, survey_3 |
| F3 | Zero-Dependency Portable Binary Isolation & Determinism | Pure-Rust TLS (`rustls`+`ring`+`webpki-roots`), pure-Rust HTTP/SSE, embedded UI assets inside `crates/`; passes `verify_artifacts.sh` Gates 1–4 (with cross-arch `readelf -d` & `--bin-only`) & `verify_determinism.sh --mode docker` | M5 (enforced M1–M5) | survey_1, survey_2, survey_3 |
| F4 | One-Command Chromebook Installer & Packaging | `scripts/chromebook_install.sh` (`~/.local/bin/inferent`, `.desktop`, SVG icon, `--uninstall`), `scripts/package_chromebook.sh` (tarball + `SHA256SUMS`), `README-CHROMEBOOK.md` | M5 | survey_2, survey_3 |
| F5 | ChromeOS App Launcher `.desktop` & Installable PWA | `.desktop` entry + `garcon-url-handler`/`xdg-open` auto-browser launch + `/manifest.webmanifest`, `/sw.js`, `/icon.svg` for standalone ChromeOS Shelf PWA install | M4 (PWA) + M5 (`.desktop`) | survey_2, survey_3 |
| F6 | Chromebook Hardware Diagnostics | `inferent doctor [--json]` & `GET /api/system/info`: CPU arch, Crostini detection, cores, SIMD ISA, 64B cache line, page size, RAM/swap, free disk, per-model RAM fit badges | M3 | survey_3 |
| F7 | Curated Chromebook-Ready GGUF Catalog | Offline-embedded catalog of verified Apache-2.0/MIT ungated GGUFs (`SmolLM2-135M/360M` Q8_0/Q4_K_M, `Qwen2.5-0.5B` & `Coder` Q4_0/Q8_0, `Qwen3-0.6B` Q8_0, `TinyLlama-1.1B` Q4_0, `Stories-15M`, `TinyStories-656K`, `BitNet-b1.58-2B-4T`) with exact sizes & LFS SHA-256 | M3 | survey_3 |
| F8 | One-Click Streaming Download (Progress, Speed, ETA, Cancel, Resume) | Pure-Rust HTTPS (`ureq`+`rustls`/`ring`/`webpki-roots`) streaming download with redirects, HTTP 206 `Range` resume on `.part` (200-fallback truncation), SSE progress, atomic cancel & rename | M3 | survey_1, survey_2, survey_3 |
| F9 | One-Click "Download → Auto-Convert → Chat" Pipeline | Single action chains download → SHA-256 verification → GGUF→`.infb` conversion → active model load in Chat UI with unified SSE job events | M3 + M4 | survey_3 |
| F10 | Custom HF Repo Resolver, Direct HTTPS URL & Local `.gguf` Import | `GET /api/hf/resolve?repo=owner/repo` lists `.gguf` files/sizes/LFS SHA-256/gated status; supports direct `https://.../*.gguf` URL and local `.gguf` upload/import | M3 | survey_3 |
| F11 | Offline Built-In Micro-LLM GGUF Generator | `inferent init-llm` & `POST /api/models/generate-micro`: creates valid miniature Llama GGUF v3 (all real weights + vocab + chat template, explicitly tagged `synthetic_micro_model: true`) for instant zero-network E2E verification | M2 + M3 | survey_3 |
| F12 | SHA-256 Integrity Verification | Computes streaming/post-resume SHA-256 and verifies against catalog/LFS SHA-256; rejects corrupt `.part` on mismatch; honestly labels non-LFS files (`unverified_no_upstream_hash`) | M3 | survey_3 |
| F13 | Model Storage Management & Cleanup | List local `.gguf` & `.infb` models, disk usage, alignment/compression reports; safely delete source `.gguf` or converted `.infb` | M3 | survey_3 |
| F14 | Full GGUF v2/v3 Metadata & Multi-Quant Parser | Parse all GGML types (`F32=0, F16=1, Q4_0=2, Q4_1=3, Q5_0=6, Q5_1=7, Q8_0=8, Q8_1=9, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14, Q8_K=15, I8=24, BF16=30, TQ1_0=34, TQ2_0=35, I2_S=36, InferentBit1_58=100`) & retain all arch/tokenizer KV metadata (tolerant of non-UTF-8 token bytes) | M1 | survey_1, survey_3 |
| F15 | Genuine GGML Block Dequantizer (`f32`) | Exact llama.cpp-compatible pure-Rust block dequantizers for all supported GGML types + direct ternary unpack for `TQ1_0`/`TQ2_0`/`I2_S` | M1 | survey_1, survey_3 |
| F16 | Absmean 1.58-Bit Ternary Quantization & Selective Tensor Policy | Per-row & per-tensor absmean quantization (`Bit1_58` 64B-aligned rows + `*.row_scales` `F32`) for linear projections; `F32` norms/biases; `F16` embeddings default (optional `Bit1_58`); parallel `std::thread::scope` SIMD matvec | M1 + M2 | survey_1, survey_3 |
| F17 | Streaming `INF1` v1 Writer with Embedded Metadata | Streaming `InfbStreamWriter` writes valid 64B/4096B-aligned `INF1` v1 directly to disk (O(1 tensor) RAM) with `__inferent.{arch,tokenizer,conversion}.json` `DType::U8` tensors passing `MappedWeights::open_strict` | M1 + M2 | survey_1, survey_3 |
| F18 | Live Per-Tensor Conversion Progress, Analytics, Cancel & CLI/GUI Parity | Per-tensor SSE/CLI progress, before/after size, compression ratio, `{-1,0,+1}` distribution, sparsity %, MSE/RMSE/cosine/SNR (dB), atomic cancel/cleanup, `inferent convert` & `POST /api/models/convert` | M2 + M3 + M4 | survey_3 |
| F19 | Embedded Pure-Rust Tokenizer (GPT-2 BPE & SentencePiece) | Pure-Rust byte-level GPT-2 BPE (`smollm`/`qwen2`/`llama3` Unicode regex pre-tokenizer) + SentencePiece (`▁` + score merges + `<0xHH>` byte fallback) + incremental streaming UTF-8 decoder | M2 | survey_1, survey_3 |
| F20 | Chat Template Formatter & Context Window Manager | ChatML, Zephyr, Llama-3, Llama-2, Generic/Raw templates + model-specific stop tokens + oldest-turn truncation preserving system prompt | M2 | survey_1, survey_3 |
| F21 | Genuine Zero-Copy Spiking Transformer Forward Pass | Embedding (`F16`/`F32`/`Bit1_58`) → RMSNorm → SIMD `BitLinearLayer` Q/K/V (+ Qwen2 biases + Qwen3 explicit `head_dim`/QK-Norm) → Normal/NeoX RoPE → GQA/MHA bounded KV cache → SwiGLU/BitNet SubLN+ReLU² + `LifLayer` & `TemporalRingBuffer` (Hybrid Spiking-Gated default + Strict Event-Driven Spike-Only mode) → LM head (untied or tied) | M1 (`ops.rs`) + M2 | survey_1, survey_3 |
| F22 | Configurable Sampler & Deterministic Seed | Temperature (`0.0` greedy), Top-K, Top-P, Repetition Penalty, Max Tokens, stop sequences, deterministic SplitMix64 PRNG seed, NaN/Inf safety | M2 | survey_1, survey_3 |
| F23 | Token-by-Token Streaming, Atomic Cancellation & Real-Time SNN Telemetry | Per-token callback/SSE streaming, 1-token cancel latency via `AtomicBool`, authentic `ttft_ms`, `prefill_tok_s`, `decode_tok_s`, per-layer & aggregate `spike_rate`, `skipped_zero_ops`, `ternary_add_subs`, `sparsity_ratio`, `mmap_bytes`, RSS, `kv_cache_bytes`, `simd_backend` | M2 + M3 | survey_1, survey_3 |
| F24 | Responsive ChatGPT-Style Layout & Chromebook Viewports | Zero-CDN Vanilla HTML/CSS/JS SPA responsive across 1366×768, 1280×800, 1920×1080, 768px split; collapsible sidebar + right inspector drawer; persisted dark/light themes; premium design aesthetics | M4 | survey_3 |
| F25 | Conversation Sidebar (CRUD, Search, Export, Persistence) | New/switch/inline-rename/delete/date-group/search conversations + Markdown/JSON export backed by persistent JSON store under `~/.local/share/inferent/conversations/` | M3 + M4 | survey_3 |
| F26 | Message Thread, XSS-Safe Markdown/Code Rendering, Streaming & Actions | User/assistant bubbles, telemetry pill, XSS-safe Markdown + fenced code blocks w/ Copy button, streaming cursor, Stop, Copy, Regenerate, Edit & resend, auto-resizing composer | M4 | survey_3 |
| F27 | Header Model Switcher & Dedicated Model Hub / SNN Converter UI | Hot-swap active `.infb` model; catalog cards w/ RAM badges; 1-click Download & Convert; live progress bars; custom HF repo/URL/local `.gguf` import; offline micro-LLM generator; conversion analytics & cleanup | M4 | survey_3 |
| F28 | System Prompt, Sampling & SNN LIF Parameters Panel | Edit system prompt + presets, tune temperature/top-p/top-k/repeat-penalty/max-tokens/seed & LIF `beta`/`threshold`/`adaptive_boost`/`decay`/`soft_reset`/`timesteps`/`snn_mode` + reset state, with client & server range validation | M3 + M4 | survey_3 |
| F29 | Live SNN Telemetry & `<canvas>` Spike Raster Visualizer Drawer | Real-time `<canvas>` spike raster (`+1` excitatory / `-1` inhibitory), membrane potential & per-layer sparsity bars, numeric telemetry readouts, honest Idle empty state (zero fake spikes) | M4 | survey_3 |
| F30 | Keyboard Shortcuts, Empty States & Guided First-Run Onboarding | `Enter`, `Shift+Enter`, `Escape`, `Ctrl/Cmd+K`, `Ctrl/Cmd+/`; guided 0-model onboarding offering 1-click SmolLM2-135M download or Instant Offline Micro-LLM | M4 | survey_3 |
| F31 | `/generative_ui` Standalone Interactive HTML Artifact | Self-contained HTML artifact in `/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/9d2d4f4c-8c16-402a-9438-f7bff48ab82d/inferent_chromebook_studio.html` following all `generative_ui` rules (gstatic Tailwind only, semantic tokens, canvas `themechange` sync, live `127.0.0.1:7860` CORS bridge + honest Offline Preview & real JS LIF/1.58-bit lab) | M4 | survey_3 |
| F32 | Security & Hardening | Canonical path-traversal blocking, HTTPS-only + private/loopback/link-local SSRF IP blocking (incl. redirects), localhost `127.0.0.1` default bind, HTML escaping & safe link schemes, hostile GGUF count/span bounds, disk/size guards | M3 + M4 | survey_3 |
| F33 | Zero-Fake Integrity, Regression, Full E2E (Tiers 1–4) & Tier 5 Adversarial Hardening | Zero stubs/hardcoded replies; all 53 original tests + 14 C-ABI symbols + 0 clippy warnings + 100% E2E Tiers 1–4 pass + Tier 5 white-box adversarial coverage hardening | M6 (and gates M1–M5) | survey_1, survey_2, survey_3 |
| F34 | Universal GGUF Architecture, Multi-Timestep LIF & Legacy 1-Plane Auto-Upgrade | Multi-timestep (`timesteps > 1`) LIF spike/activation accumulation across `0..num_t`, Gemma 2/3 `attn_post_norm`/`ffn_post_norm` support, `ChatTemplateStyle::Phi3` (`<|end|>`), expanded GGUF arch aliases (`phi2`, `phi3`, `starcoder2`, `stablelm`, `exaone`, `cohere`, `command-r`, `nemotron`, `olmo`, `baichuan`, `falcon`), automatic in-place upgrade of legacy 1-plane low-SNR (`< 12 dB`) `.infb` models when `.gguf` exists on disk, `needs_upgrade` catalog flag, and prominent Chat/Topbar 1-click upgrade banner (with automatic catalog re-download fallback when `.gguf` was deleted) | M7 | r2_survey_1, r2_survey_2, r2_survey_3 |
| F35 | Universal Build, Packaging, Cache-Busting & Google Drive Sync | Fix `scripts/package_chromebook.sh` not to clobber APK/Android hashes in `dist/SHA256SUMS`; add native `cargo build --target` cross-linker fallback in `scripts/cross_build.sh`; bump `sw.js` cache to `v3`, bump `AndroidManifest.xml` `versionCode="2"`, clear Android WebView cache on version upgrade in `MainActivity.java`; rebuild universal Googlebook OS APK + Android CLI binaries + Chromebook `x86_64-musl` & `aarch64` tarballs; sync all updated `dist/` artifacts and source files to Google Drive (`1s_tpi7zccX-Q0PyktEVoy0lomCx7iCDx` / `1zNLVHqXbRaRH7V9FkbLJmyPgPYv5F1fo`) | M7 | r2_survey_1, r2_survey_2 |
| F36 | Full UI-SDK (Hallmark v2.0.0 App Screen + Generative UI + Accessibility) Compliance | Fix `#raster-state-badge` reset to `"Idle"` after streaming; make `.metrics-grid` visible in `#pane-telemetry`; full `#btn-reset-snn` telemetry/layer-bars reset; fix `severity: "warn"` -> `"warning"`; wire `#conv-planes`/`#conv-beta`/`#conv-vth`/`#conv-q-emb` into `startDownloadJob`; inline conversation rename (`<input>`) replacing `window.prompt()`; modal backdrop-click dismissal + focus restoration + mobile sidebar auto-close; prevent topbar `.export-group` hiding and `#model-switcher`/`#hw-badge` clipping when both drawers are open; add `<meta name="description">`, `<canvas role="img" aria-label>`, `::selection`/`caret-color`/`scrollbar-color`, `@media (pointer: coarse)` touch targets, and 6-axis critique stamp; fix `inferent_chromebook_studio.html` Gate 67/63/10a/33 & add `ternary_planes` selector | M7 | r2_survey_1, r2_survey_3 |
| F37 | Round 2 Playwright UI-SDK & E2E Regression Suite | Automated Playwright & pytest verification of all Round 2 universal model upgrade, multi-timestep LIF, Hallmark Floor/Finish gates, inline rename, modal backdrop, telemetry reset, and multi-viewport compliance | M7 | r2_survey_1, r2_survey_2, r2_survey_3 |

---

## Milestones

| # | Name | Scope | Dependencies | Status | Sub-Orch Conv ID |
|---|------|-------|-------------|--------|------------------|
| **M1** | Memory, GGUF Multi-Quant, Dequantizers, Streaming `INF1` & SNN Core Ops | `inferent-core` (`llm.rs`), `inferent-memory` (full `GgmlType` + KV metadata + `dequant.rs` + `InfbStreamWriter` + F16 row read), `inferent-snn` (per-row quant/forward, parallel matvec, `ops.rs`, `aarch64.rs` NEON check) | none | COMPLETED | `ca26bc7ffc185a2d7d8ab7ac6dc02bec` |
| **M2** | SNN LLM Converter, Tokenizer & Genuine Spiking Transformer (`inferent-llm`) | New crate `crates/inferent-llm` (`converter.rs`, `synthetic.rs`, `tokenizer.rs`, `kv_cache.rs`, `sampler.rs`, `model.rs`) | M1 | COMPLETED | Direct (`option 1`) |
| **M3** | Studio Backend, Pure-Rust HF Downloader, HTTP/SSE Server & CLI (`inferent-studio` src + `inferent-cli`) | New crate `crates/inferent-studio/src/*` (`catalog`, `downloader`, `store`, `doctor`, `jobs`, `api`) + additive `inferent-cli` subcommands (`doctor`, `models`, `download`, `init-llm`, `convert`, `chat`, `gui`/`serve`) | M2 | COMPLETED | Direct (`option 1`) |
| **M4** | Full ChatGPT Chromebook PWA GUI & `/generative_ui` HTML Artifact | `crates/inferent-studio/assets/*` (`index.html`, `styles.css`, `app.js`, `manifest.webmanifest`, `sw.js`, `icon.svg`) + standalone `/generative_ui` artifact `inferent_chromebook_studio.html` | M3 | COMPLETED | Direct (`option 1`) |
| **M5** | Chromebook Multi-Arch Cross-Compilation, Packaging & Determinism | `Cross.toml`, `scripts/{chromebook_build,chromebook_install,package_chromebook,cross_build,verify_artifacts}.sh`, `.github/workflows/build-matrix.yml`, `README-CHROMEBOOK.md`, multi-arch `x86_64-musl` + `aarch64-gnu` + `qemu-aarch64` NEON + Docker determinism verification | M1, M3, M4 | COMPLETED | Direct (`option 1`) |
| **M6** | Final Milestone: Full Tier 1 E2E Acceptance (167/167) & Production Verification | 167/167 Tier 1 opaque-box E2E tests (Playwright Chromium + CLI + REST/SSE + `/generative_ui` + security + zero-fake integrity) + harness self-checks + 100% bit-identical Docker determinism | M1–M5 | COMPLETED | Direct (`option 1`) |
| **E2E** | E2E Testing Track (Opaque-Box) | `TEST_INFRA.md`, `e2e_tests/` (167 Tier 1 pytest + Playwright Chromium + loopback mock HF server tests) | none | COMPLETED | `cbced77a568f1a7c7f5bcc358f59e262` |
| **M7** | Round 2: Universal Model & Script Fix, Google Drive Artifact Sync & Full UI-SDK Compliance | `crates/inferent-core`, `crates/inferent-llm`, `crates/inferent-studio` (`src/api.rs` + `assets/*`), `android/`, `scripts/*`, `dist/*` + Google Drive sync (`1s_tpi7zccX-Q0PyktEVoy0lomCx7iCDx`), `inferent_chromebook_studio.html`, and Playwright UI-SDK compliance tests | M1–M6 | DONE | Direct (2B Iteration Loop) |

---

## Interface Contracts

### 1. `inferent-core` ↔ `inferent-memory` ↔ `inferent-llm`: Shared LLM DTOs & `INF1` v1 Metadata Tensors
- **Frozen `INF1` v1 Container**: Every converted SNN LLM `.infb` file is a valid **standard `INF1` v1** archive (`magic = b"INF1"`, `version = 1`, `flags = CACHE_ALIGNED_ROWS | PAGE_ALIGNED_DATA`, header bytes `[48..64] == 0`, 64B tensor offsets & row strides, 4096B page-aligned data section) that passes `MappedWeights::open_strict`.
- **Reserved Metadata Tensors (`DType::U8`, 1D `[len]`)**:
  - `__inferent.arch.json` — JSON-serialized `LlmArchConfig`:
    ```json
    {
      "architecture": "llama | qwen2 | qwen3 | bitnet-b1.58",
      "name": "string",
      "vocab_size": 49152,
      "hidden_dim": 576,
      "intermediate_dim": 1536,
      "num_layers": 30,
      "num_heads": 9,
      "num_kv_heads": 3,
      "head_dim": 64,
      "context_length": 8192,
      "rope_freq_base": 100000.0,
      "rope_type": "normal | neox",
      "rms_norm_eps": 1e-5,
      "ffn_activation": "swiglu | relu_squared",
      "tied_embeddings": true,
      "has_qkv_bias": false,
      "has_qk_norm": false,
      "has_sub_norm": false,
      "synthetic_micro_model": false
    }
    ```
  - `__inferent.tokenizer.json` — JSON-serialized `TokenizerMetadata` (`model: "gpt2" | "llama"`, `pre_tokenizer`, `tokens`, `merges`, `scores`, `token_types`, `bos_token_id`, `eos_token_id`, `unk_token_id`, `pad_token_id`, `add_bos_token`, `chat_template`, `stop_token_ids`).
  - `__inferent.conversion.json` — JSON-serialized `ConversionReport` (source GGUF size, `.infb` size, compression ratio, global ternary counts `neg_one`/`zero`/`pos_one`, weight sparsity, mean SNR dB, mean cosine similarity, RMSE, LIF defaults, warnings).
- **Canonical Converted Tensor Names (all ≤ 64B)**:
  - `token_embd.weight` (`F16` default, or `F32` / `Bit1_58` + `token_embd.row_scales`)
  - `output_norm.weight` (`F32`)
  - `output.weight` (optional when `tied_embeddings == true`; `F16` / `F32` / `Bit1_58` + `output.row_scales`)
  - Per layer `i in 0..num_layers`:
    - `blk.{i}.attn_norm.weight`, `blk.{i}.ffn_norm.weight` (`F32`)
    - Optional Qwen2 biases: `blk.{i}.attn_q.bias`, `blk.{i}.attn_k.bias`, `blk.{i}.attn_v.bias` (`F32`)
    - Optional Qwen3 QK-Norm: `blk.{i}.attn_q_norm.weight`, `blk.{i}.attn_k_norm.weight` (`F32`)
    - Optional BitNet SubLN: `blk.{i}.attn_sub_norm.weight`, `blk.{i}.ffn_sub_norm.weight` (`F32`)
    - 1.58-bit ternary linear weights (`Bit1_58`, 64B-aligned rows) + per-row absmean scales (`F32`, 1D `[rows]`):
      - `blk.{i}.attn_q.weight` + `blk.{i}.attn_q.row_scales`
      - `blk.{i}.attn_k.weight` + `blk.{i}.attn_k.row_scales`
      - `blk.{i}.attn_v.weight` + `blk.{i}.attn_v.row_scales`
      - `blk.{i}.attn_output.weight` + `blk.{i}.attn_output.row_scales`
      - `blk.{i}.ffn_gate.weight` + `blk.{i}.ffn_gate.row_scales`
      - `blk.{i}.ffn_up.weight` + `blk.{i}.ffn_up.row_scales`
      - `blk.{i}.ffn_down.weight` + `blk.{i}.ffn_down.row_scales`

### 2. `inferent-memory` Extensions
- `GgmlType` supports all 20 IDs: `F32(0), F16(1), Q4_0(2), Q4_1(3), Q5_0(6), Q5_1(7), Q8_0(8), Q8_1(9), Q2K(10), Q3K(11), Q4K(12), Q5K(13), Q6K(14), Q8K(15), I8(24), Bf16(30), Tq1_0(34), Tq2_0(35), I2S(36), InferentBit1_58(100)`.
- `parse_gguf_with_metadata(bytes: &[u8]) -> Result<ParsedGgufFull>` preserves ALL KV metadata (`GgufMetaValue` with raw-byte tolerant string support for token lists) and full `GgufTensorInfo` list without breaking existing `parse_gguf`.
- `dequant.rs`: `f16_to_f32`, `f32_to_f16`, `bf16_to_f32`, `dequantize_tensor_f32(ggml_type, src_bytes, num_elements, dst_f32)`, `dequantize_row_f32(...)`, and native ternary unpack for `TQ1_0`/`TQ2_0`/`I2_S`.
- `InfbStreamWriter`: two-phase streaming writer (`plan_tensor(name, dtype, shape, scale)` -> `begin_data_section(&mut writer)` -> `write_tensor_bytes(&mut writer, bytes)` -> `finish(&mut writer)`) writing valid `INF1` v1 directly to disk with `O(largest single tensor)` RAM.
- `MappedTensorSlice::read_f16_row_into(&self, row: usize, dst: &mut [f32]) -> Result<()>` helper.

### 3. `inferent-snn` Extensions
- `quantize_f32_rows_to_ternary(weights: &[f32], rows: usize, cols: usize) -> Result<(Vec<u8>, Vec<f32>, QuantStats)>`: per-row absmean quantization into 64B-aligned packed `Bit1_58` rows + `row_scales` (`Vec<f32>`) + exact `{-1,0,+1}` counts / MSE / SNR / cosine stats.
- `BitLinearLayer::forward_dense_per_row(&self, input: &[f32], row_scales: Option<&[f32]>, output: &mut [f32]) -> Result<ExecutionMetrics>` and `forward_spikes_per_row(...)` with deterministic `std::thread::scope` row-chunk parallelism for large matrices.
- `ops.rs` (`#![forbid(unsafe_code)]`): `rmsnorm_into`, `apply_rope_inplace` (Normal interleaved + NeoX split-half, explicit `head_dim`), `silu`, `relu_squared`, `softmax_inplace`, `dot_f16_f32`, `lif_gate_step`.

### 4. `inferent-llm` Public API (`#![forbid(unsafe_code)]`)
- `converter::convert_gguf_to_infb(input_gguf: &Path, output_infb: &Path, opts: &ConvertOptions, cancel: &AtomicBool, on_progress: impl FnMut(ConvertProgress)) -> Result<ConversionReport>`
- `synthetic::generate_micro_llm_gguf(output_path: &Path, cfg: &MicroLlmConfig) -> Result<MicroLlmSummary>`
- `tokenizer::Tokenizer::from_metadata(meta: &TokenizerMetadata) -> Result<Self>` with `encode`, `decode`, `StreamingDecoder`, `format_chat(messages, system, template)`.
- `model::SnnLlmModel::open(path: impl AsRef<Path>) -> Result<Self>` (uses `MappedWeights::open_strict`, loads metadata tensors).
- `model::SnnLlmModel::new_session(&self, max_context: usize, lif: LifConfig, mode: SnnExecutionMode) -> Result<SnnLlmSession<'_>>`
- `model::SnnLlmSession::generate_chat(&mut self, messages: &[ChatMessage], system: Option<&str>, cfg: &GenerationConfig, cancel: &AtomicBool, on_token: impl FnMut(TokenStreamEvent) -> bool) -> Result<LlmGenerationMetrics>`

### 5. `inferent-studio` HTTP REST + SSE + CORS API & `inferent-cli` Contract
- **Default Server**: `http://127.0.0.1:7860` (`inferent gui` / `inferent serve [--host 127.0.0.1] [--port 7860] [--models-dir <dir>] [--data-dir <dir>] [--no-open]`). Emits CORS headers (`Access-Control-Allow-Origin: *` for localhost/null `/generative_ui` bridge; `Access-Control-Allow-Methods: GET, POST, PATCH, DELETE, OPTIONS`; `Access-Control-Allow-Headers: Content-Type`).
- **Static PWA Assets**: `GET /`, `GET /styles.css`, `GET /app.js`, `GET /manifest.webmanifest`, `GET /sw.js`, `GET /icon.svg`.
- **REST & SSE Endpoints**:
  - `GET /api/health` → `{status:"ok", version, abi_version, simd_backend, active_model_id, loaded}`
  - `GET /api/system/info` → Hardware diagnostics (arch, crostini, cores, simd, cache_line, page_size, total_ram_bytes, avail_ram_bytes, free_disk_bytes, model_fit_map)
  - `GET /api/catalog` → Curated Chromebook GGUF catalog with download/converted status & RAM fit badge
  - `GET /api/hf/resolve?repo=<owner/repo>` → Live HF `.gguf` files, sizes, gated flag, LFS SHA-256
  - `GET /api/models` → `{models_dir, free_disk_bytes, used_bytes, active_model_id, models: [...]}`
  - `POST /api/models/download` → `{catalog_id?, url?, filename?, expected_sha256?, auto_convert?, convert_opts?}` → `202 {job_id}` (400/403 on bad URL/SSRF/traversal)
  - `POST /api/models/import` → Raw/multipart `.gguf` upload with `X-Filename` header (validates GGUF magic + safe filename) → `201 {model}`
  - `POST /api/models/generate-micro` → `{name?, layers?, dim?, vocab?, auto_convert?}` → `201/202 {model, job_id?}`
  - `POST /api/models/convert` → `{source_id, output_name?, lif_beta?, lif_threshold?, quantize_embeddings?, quantize_lm_head?, delete_source?}` → `202 {job_id}`
  - `POST /api/models/load` → `{model_id, max_context?, lif_beta?, lif_threshold?, snn_mode?}` → `200 {model_id, arch, telemetry}`
  - `DELETE /api/models/{id}` → `200 {deleted: id}` (400/403 traversal, 404 not found, 409 busy)
  - `GET /api/jobs` & `GET /api/jobs/{id}` & `GET /api/jobs/{id}/events` (SSE) & `POST /api/jobs/{id}/cancel`
  - `GET /api/conversations`, `POST /api/conversations`, `GET /api/conversations/{id}`, `PATCH /api/conversations/{id}`, `DELETE /api/conversations/{id}`, `GET /api/conversations/{id}/export?format=md|json`
  - `POST /api/chat/stream` (SSE: events `token`, `telemetry`, `done`, `error`) & `POST /api/chat/stop`
- **Additive CLI Subcommands** (preserving `info`, `init-weights`, `inspect`, `run`, `bench`):
  - `inferent doctor [--json] [--models-dir <dir>]`
  - `inferent models {catalog|list|rm <id>} [--json] [--models-dir <dir>]`
  - `inferent download <catalog_id|https_url> [--out-dir <dir>] [--convert] [--json]`
  - `inferent init-llm --out <path.gguf> [--layers 2] [--dim 128] [--vocab 512]`
  - `inferent convert <in.gguf> --out <out.infb> [--lif-beta 0.85] [--lif-threshold 0.5] [--quantize-embeddings] [--quantize-lm-head] [--json]`
  - `inferent chat <model.infb> [--system "..."] [--prompt "..."] [--temp 0.7] [--top-p 0.9] [--top-k 40] [--repeat-penalty 1.1] [--max-tokens 128] [--seed 42] [--snn-mode hybrid|strict] [--lif-beta 0.85] [--lif-threshold 0.5] [--json]`
  - `inferent gui` (alias `serve`) `[--host 127.0.0.1] [--port 7860] [--models-dir <dir>] [--data-dir <dir>] [--no-open]`

### 6. `/generative_ui` Standalone HTML Artifact Contract
- Exact file path: `/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/9d2d4f4c-8c16-402a-9438-f7bff48ab82d/inferent_chromebook_studio.html`
- Created via `write_to_file` with `ArtifactMetadata { UserFacing: true, RequestFeedback: false, Summary: ... }`.
- External assets: **ONLY** `<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>`.
- Theming: Strictly semantic variables (`--background`, `--card`, `--border`, `--foreground`, `--muted-foreground`, `--primary`, `--chart-1..6`, etc.). Zero `:root` color overrides, zero hardcoded `bg-slate-*`/`text-white` surface utilities, minimum `12px` text, `<canvas>` live `themechange` listener.
- Functionality: Full standalone Inferent Chromebook Studio UI connecting live over localhost CORS (`http://127.0.0.1:7860`, editable endpoint URL) to real Rust backend for Model Hub, Converter, ChatGPT streaming, and live Spike Raster; when disconnected, shows honest **"Offline Studio Preview"** banner + real interactive JS LIF membrane/spike & 1.58-bit ternary bit-packing lab + copyable Chromebook build/install/launch commands (ZERO fabricated LLM answers).
