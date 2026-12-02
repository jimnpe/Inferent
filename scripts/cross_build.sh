#!/usr/bin/env bash
# Sequential cross-compilation driver for Project Inferent Engine.
# Implements Section 4 (Cross-Compilation Pipeline) of the Inferent Cloud Build Plan.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DEFAULT_TARGETS=(
    "x86_64-unknown-linux-gnu"
    "x86_64-pc-windows-msvc"
    "x86_64-apple-darwin"
    "aarch64-apple-darwin"
)

CHROMEBOOK_TARGETS=(
    "x86_64-unknown-linux-gnu"
    "aarch64-unknown-linux-gnu"
    "x86_64-unknown-linux-musl"
    "aarch64-unknown-linux-musl"
)

DRY_RUN=false
INSTALL_CROSS=false
MANIFEST_OUT=""
TARGETS=("${DEFAULT_TARGETS[@]}")

usage() {
    cat <<'EOF'
Usage: scripts/cross_build.sh [OPTIONS]

Build Inferent Engine release artifacts across the Build Plan target matrix using `cross`
with deterministic compilation flags and SHA-256 verification output.

Options:
  --all                    Build all 4 Build Plan matrix targets (default):
                             x86_64-unknown-linux-gnu
                             x86_64-pc-windows-msvc
                             x86_64-apple-darwin
                             aarch64-apple-darwin
  --chromebook             Build all 4 Chromebook Crostini Linux targets:
                             x86_64-unknown-linux-gnu
                             aarch64-unknown-linux-gnu
                             x86_64-unknown-linux-musl
                             aarch64-unknown-linux-musl
  --targets "<list>"       Space- or comma-separated list of target triples to build.
  --dry-run                Print deterministic environment and commands without running builds.
  --install-cross          Install `cross` via git if not already available on PATH.
  --manifest-out <path>    Write generated SHA-256 checksums to <path>.
  -h, --help               Show this help message and exit.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --all)
            TARGETS=("${DEFAULT_TARGETS[@]}")
            shift
            ;;
        --chromebook)
            TARGETS=("${CHROMEBOOK_TARGETS[@]}")
            shift
            ;;
        --targets)
            if [[ $# -lt 2 ]]; then
                echo "Error: --targets requires an argument" >&2
                exit 2
            fi
            raw_targets="${2//,/ }"
            # shellcheck disable=SC2206
            TARGETS=(${raw_targets})
            shift 2
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --install-cross)
            INSTALL_CROSS=true
            shift
            ;;
        --manifest-out)
            if [[ $# -lt 2 ]]; then
                echo "Error: --manifest-out requires a file path" >&2
                exit 2
            fi
            MANIFEST_OUT="$2"
            shift 2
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

if [[ ${#TARGETS[@]} -eq 0 ]]; then
    echo "Error: No targets specified" >&2
    exit 2
fi

if [[ ! -f "${REPO_ROOT}/Cross.toml" ]]; then
    echo "Error: Cross.toml not found in ${REPO_ROOT}" >&2
    exit 1
fi

# Deterministic build controls propagated into cross containers via Cross.toml [build.env]
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1700000000}"
export CARGO_INCREMENTAL=0
export TZ=UTC
export LC_ALL=C
export LANG=C

CARGO_HOME_RESOLVED="${CARGO_HOME:-${HOME}/.cargo}"
RUSTUP_HOME_RESOLVED="${RUSTUP_HOME:-${HOME}/.rustup}"

DEFAULT_RUSTFLAGS="--remap-path-prefix=/project=/inferent --remap-path-prefix=${REPO_ROOT}=/inferent --remap-path-prefix=/cargo=/cargo --remap-path-prefix=${CARGO_HOME_RESOLVED}=/cargo --remap-path-prefix=${RUSTUP_HOME_RESOLVED}=/rustup -C debuginfo=0 -C strip=debuginfo"
export RUSTFLAGS="${RUSTFLAGS:-${DEFAULT_RUSTFLAGS}}"

TARGET_BASE="${CARGO_TARGET_DIR:-${REPO_ROOT}/target}"

echo "=== Inferent Cross-Compilation Pipeline ==="
echo "Repo root         : ${REPO_ROOT}"
echo "Cross config      : ${REPO_ROOT}/Cross.toml"
echo "Targets           : ${TARGETS[*]}"
echo "SOURCE_DATE_EPOCH : ${SOURCE_DATE_EPOCH}"
echo "CARGO_INCREMENTAL : ${CARGO_INCREMENTAL}"
echo "TZ / LC_ALL       : ${TZ} / ${LC_ALL}"
echo "RUSTFLAGS         : ${RUSTFLAGS}"
echo "Dry run           : ${DRY_RUN}"
echo ""

# Phase 1: Toolchain & Environment Prep
if [[ "${INSTALL_CROSS}" == "true" ]]; then
    if [[ "${DRY_RUN}" == "true" ]]; then
        echo "[dry-run] cargo install cross --git https://github.com/cross-rs/cross"
    elif ! command -v cross >/dev/null 2>&1; then
        echo "[phase 1] Installing cross from https://github.com/cross-rs/cross ..."
        cargo install cross --git https://github.com/cross-rs/cross
    else
        echo "[phase 1] cross already installed: $(cross --version | head -n 1)"
    fi
fi

USE_NATIVE_CARGO=false
if [[ "${DRY_RUN}" == "false" ]]; then
    CONTAINER_ENGINE="${CROSS_CONTAINER_ENGINE:-docker}"
    if command -v cross >/dev/null 2>&1 \
        && command -v "${CONTAINER_ENGINE}" >/dev/null 2>&1 \
        && "${CONTAINER_ENGINE}" info >/dev/null 2>&1; then
        USE_NATIVE_CARGO=false
    else
        # Check if all requested targets can be built via native host cargo + installed cross-linkers.
        can_native=true
        for t in "${TARGETS[@]}"; do
            case "${t}" in
                x86_64-unknown-linux-gnu)
                    ;;
                x86_64-unknown-linux-musl)
                    command -v musl-gcc >/dev/null 2>&1 || can_native=false
                    ;;
                aarch64-unknown-linux-gnu)
                    command -v aarch64-linux-gnu-gcc >/dev/null 2>&1 || can_native=false
                    ;;
                aarch64-unknown-linux-musl)
                    command -v aarch64-linux-gnu-gcc >/dev/null 2>&1 || can_native=false
                    ;;
                *)
                    can_native=false
                    ;;
            esac
        done
        if [[ "${can_native}" == "true" ]]; then
            echo "[phase 1] Using native host cargo cross-compilation (musl-gcc / aarch64-linux-gnu-gcc)."
            USE_NATIVE_CARGO=true
        else
            if ! command -v cross >/dev/null 2>&1; then
                echo "Error: 'cross' is not installed or not on PATH." >&2
                echo "Install it via:" >&2
                echo "  cargo install cross --git https://github.com/cross-rs/cross" >&2
                echo "Or re-run this script with --install-cross." >&2
                exit 1
            fi
            if ! command -v "${CONTAINER_ENGINE}" >/dev/null 2>&1; then
                echo "Error: Container engine '${CONTAINER_ENGINE}' not found on PATH." >&2
                exit 1
            fi
            echo "Error: Container engine '${CONTAINER_ENGINE}' daemon is not reachable." >&2
            exit 1
        fi
    fi
fi

# Phases 2-4: Sequential target builds
step=1
for target in "${TARGETS[@]}"; do
    echo "[step ${step}/${#TARGETS[@]}] Target: ${target}"
    builder_bin="cross"
    if [[ "${USE_NATIVE_CARGO}" == "true" ]]; then
        builder_bin="cargo"
    fi
    if [[ "${target}" == *-musl ]]; then
        # musl static binaries skip cdylib crates to avoid crt-static + cdylib linker conflict.
        cmd=("${builder_bin}" build --target "${target}" --release --locked -p inferent-cli --bin inferent)
    else
        cmd=("${builder_bin}" build --target "${target}" --release --locked --workspace)
    fi
    if [[ "${DRY_RUN}" == "true" ]]; then
        echo "[dry-run] (cd \"${REPO_ROOT}\" && ${cmd[*]})"
    else
        (
            cd "${REPO_ROOT}"
            if [[ "${USE_NATIVE_CARGO}" == "true" && "${target}" == "aarch64-unknown-linux-gnu" ]]; then
                CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
                CC_aarch64_unknown_linux_gnu=aarch64-linux-gnu-gcc \
                "${cmd[@]}"
            elif [[ "${USE_NATIVE_CARGO}" == "true" && "${target}" == "x86_64-unknown-linux-musl" ]]; then
                CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER=musl-gcc \
                CC_x86_64_unknown_linux_musl=musl-gcc \
                "${cmd[@]}"
            else
                "${cmd[@]}"
            fi
        )
    fi
    step=$((step + 1))
done

# Phase 5: Parity & Artifact Checksums
echo ""
echo "[checksum] Computing SHA-256 digests for inferent* and libinferent* artifacts ..."

if [[ "${DRY_RUN}" == "true" ]]; then
    for target in "${TARGETS[@]}"; do
        echo "[dry-run] sha256sum ${TARGET_BASE}/${target}/release/{inferent*,libinferent*} (excluding *.d, *.rlib)"
    done
    if [[ -n "${MANIFEST_OUT}" ]]; then
        echo "[dry-run] Write SHA-256 manifest to ${MANIFEST_OUT}"
    fi
    echo ""
    echo "[dry-run] Complete. No commands were executed."
    exit 0
fi

ARTIFACTS=()
for target in "${TARGETS[@]}"; do
    rel_dir="${TARGET_BASE}/${target}/release"
    if [[ ! -d "${rel_dir}" ]]; then
        echo "Error: Expected release directory not found: ${rel_dir}" >&2
        exit 1
    fi

    while IFS= read -r -d '' file; do
        case "${file}" in
            *.d|*.rlib|*.rmeta) continue ;;
        esac
        ARTIFACTS+=("${file}")
    done < <(find "${rel_dir}" -maxdepth 1 -type f \( -name 'inferent' -o -name 'inferent.*' -o -name 'libinferent.*' \) -print0 | LC_ALL=C sort -z)
done

if [[ ${#ARTIFACTS[@]} -eq 0 ]]; then
    echo "Error: No compiled inferent* or libinferent* artifacts found under ${TARGET_BASE}." >&2
    exit 1
fi

CHECKSUM_OUTPUT="$(
    cd "${REPO_ROOT}"
    for art in "${ARTIFACTS[@]}"; do
        rel_path="${art#"${REPO_ROOT}/"}"
        sha256sum "${rel_path}"
    done
)"

echo "${CHECKSUM_OUTPUT}"

if [[ -n "${MANIFEST_OUT}" ]]; then
    mkdir -p "$(dirname "${MANIFEST_OUT}")"
    printf '%s\n' "${CHECKSUM_OUTPUT}" > "${MANIFEST_OUT}"
    echo ""
    echo "SHA-256 manifest written to: ${MANIFEST_OUT}"
fi

echo ""
echo "Cross-compilation pipeline completed successfully for ${#TARGETS[@]} target(s)."
