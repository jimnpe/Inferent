#!/usr/bin/env bash
# Native ChromeOS Linux (Crostini) builder for Inferent Engine (x86_64 & aarch64).
# Detects host architecture, verifies rustc >= 1.87, auto-tunes thin LTO on <4 GiB Chromebooks,
# and builds a portable, zero-external-dependency `inferent` binary with runtime SIMD dispatch.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

LOW_MEMORY=false
BUILD_WORKSPACE=false

usage() {
    cat <<'EOF'
Usage: scripts/chromebook_build.sh [OPTIONS]

Build Inferent Engine natively inside ChromeOS Linux (Crostini) on x86_64 or aarch64.

Options:
  --low-memory     Force low-RAM build tuning (thin LTO, limited parallel jobs).
  --workspace      Build full workspace including C-ABI libraries (default: inferent CLI + Studio).
  -h, --help       Show this help message and exit.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --low-memory)
            LOW_MEMORY=true
            shift
            ;;
        --workspace)
            BUILD_WORKSPACE=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: Unknown option '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
done

ARCH="$(uname -m)"
case "${ARCH}" in
    x86_64|amd64)
        SIMD_NOTE="Runtime AVX-512 / AVX2 / Scalar dispatch"
        ;;
    aarch64|arm64)
        SIMD_NOTE="AArch64 NEON acceleration"
        ;;
    *)
        SIMD_NOTE="Portable scalar fallback (${ARCH})"
        ;;
esac

if ! command -v rustc >/dev/null 2>&1 || ! command -v cargo >/dev/null 2>&1; then
    echo "Error: Rust toolchain (rustc/cargo) not found on PATH." >&2
    echo "Install rustup on your Chromebook via:" >&2
    echo "  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh" >&2
    exit 1
fi

RUSTC_VER_RAW="$(rustc --version)"
RUSTC_VER="$(printf '%s' "${RUSTC_VER_RAW}" | awk '{print $2}')"
RUSTC_MAJOR="$(printf '%s' "${RUSTC_VER}" | cut -d. -f1)"
RUSTC_MINOR="$(printf '%s' "${RUSTC_VER}" | cut -d. -f2)"

if [[ "${RUSTC_MAJOR}" -lt 1 ]] || { [[ "${RUSTC_MAJOR}" -eq 1 ]] && [[ "${RUSTC_MINOR}" -lt 87 ]]; }; then
    echo "Error: Inferent Chromebook build requires rustc >= 1.87 (found ${RUSTC_VER})." >&2
    echo "Run: rustup update stable" >&2
    exit 1
fi

# Auto-detect <= 4 GiB Chromebooks from /proc/meminfo unless explicitly forced
TOTAL_RAM_MIB=0
if [[ -r /proc/meminfo ]]; then
    MEM_KIB="$(awk '/^MemTotal:/ {print $2; exit}' /proc/meminfo || echo 0)"
    TOTAL_RAM_MIB="$((MEM_KIB / 1024))"
    if [[ "${TOTAL_RAM_MIB}" -gt 0 && "${TOTAL_RAM_MIB}" -le 4200 ]]; then
        LOW_MEMORY=true
    fi
fi

echo "=== Inferent Chromebook Native Build ==="
echo "Architecture : ${ARCH} (${SIMD_NOTE})"
echo "Rustc        : ${RUSTC_VER_RAW}"
echo "Total RAM    : ${TOTAL_RAM_MIB} MiB"
echo "Low-RAM Mode : ${LOW_MEMORY}"

# Never set -C target-cpu=native so the binary remains portable and deterministic.
export CARGO_INCREMENTAL=0
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1700000000}"

CARGO_ARGS=(build --release --locked)
if [[ "${BUILD_WORKSPACE}" == "true" ]]; then
    CARGO_ARGS+=(--workspace)
else
    CARGO_ARGS+=(-p inferent-cli --bin inferent)
fi

if [[ "${LOW_MEMORY}" == "true" ]]; then
    echo "Applying Chromebook low-memory profile (lto=thin, jobs=2, codegen-units=2)..."
    export CARGO_PROFILE_RELEASE_LTO=thin
    export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=2
    CARGO_ARGS+=(--config 'profile.release.lto="thin"' -j 2)
fi

(
    cd "${REPO_ROOT}"
    cargo "${CARGO_ARGS[@]}"
)

echo "Build complete: ${REPO_ROOT}/target/release/inferent"
