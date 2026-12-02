# Running Inferent SNN Studio on Chromebook ("Googlebook")

Inferent Engine compiles and runs natively inside **ChromeOS Linux (Crostini)** on both **Intel/AMD (`x86_64`, AVX2/AVX-512)** and **ARM64 (`aarch64`, NEON)** Chromebooks with **zero external runtime shared libraries** (no OpenSSL, no GTK, no WebKitGTK, no Python required).

---

## 1. Enable Linux (Crostini) on Your Chromebook
1. Open ChromeOS **Settings → About ChromeOS → Developers → Linux development environment**.
2. Click **Turn on** and allocate at least **10 GB** of disk space (recommended if downloading 0.5B–2B models).
3. Open the **Terminal** app.

---

## 2. Install Rust & Build Natively
```bash
# Install Rust (>= 1.87)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"

# Build Inferent natively (auto-detects x86_64 or aarch64 and low-RAM <= 4 GiB Chromebooks)
./scripts/chromebook_build.sh
```

> **4 GB Chromebook tip:** `scripts/chromebook_build.sh` automatically detects `<= 4 GiB` RAM and enables thin LTO + `-j 2` so compilation succeeds without running out of memory. You can also force it manually with `./scripts/chromebook_build.sh --low-memory`.

---

## 3. One-Command Install (CLI + ChromeOS App Launcher)
```bash
./scripts/chromebook_install.sh
```
This installs:
- `~/.local/bin/inferent` — self-contained binary with embedded ChatGPT PWA UI
- `~/.local/share/applications/inferent.desktop` — adds **Inferent SNN Studio** directly to your ChromeOS App Launcher
- `~/.local/share/icons/hicolor/scalable/apps/inferent.svg` — vector app icon

To uninstall cleanly at any time:
```bash
./scripts/chromebook_install.sh --uninstall
```

---

## 4. Launch the ChatGPT-Style GUI & Install as a ChromeOS Shelf PWA
Launch from the **ChromeOS App Launcher** or from Terminal:
```bash
inferent gui
```
1. Chrome automatically opens **`http://127.0.0.1:7860`** via `garcon-url-handler` (or `xdg-open`).
2. Click Chrome's **Install Inferent** icon in the address bar to pin **Inferent SNN Studio** as a standalone window on your **ChromeOS Shelf**.
3. Inside the GUI:
   - Open **Models & Converter** → pick a curated model (e.g., **SmolLM2 135M Instruct** for instant speed on any Chromebook) and click **Download & Convert** (or click **Instant Offline Micro-LLM** to test completely offline).
   - Switch to **Chat** to stream tokens with live **LIF Spike Raster**, **Sparsity Skip %**, and **tok/s** telemetry.

---

## 5. Useful CLI Commands
```bash
# Check Chromebook CPU arch, SIMD ISA (AVX2/AVX-512/NEON), RAM, disk, and model RAM fit
inferent doctor

# Browse curated Chromebook-ready models
inferent models catalog

# One-command download + convert to 1.58-bit SNN .infb
inferent download smollm2-135m-q8_0 --convert

# Instant offline synthetic micro-LLM round-trip
inferent init-llm --out micro.gguf
inferent convert micro.gguf --out micro.infb
inferent chat micro.infb --prompt "Hello from Chromebook!"
```

---

## 6. Cross-Compiling Portable Chromebook Binaries (From Any Linux Host)
```bash
# Preview all 4 Chromebook targets (x86_64/aarch64 gnu & static musl)
./scripts/cross_build.sh --chromebook --dry-run

# Bundle a portable tarball + SHA256SUMS for copying to a Chromebook
./scripts/package_chromebook.sh --binary target/release/inferent
```
