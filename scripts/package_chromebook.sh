#!/usr/bin/env bash
# Bundles a self-contained portable Chromebook distribution tarball + SHA256SUMS.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BIN_SRC="${REPO_ROOT}/target/release/inferent"
OUT_DIR="${REPO_ROOT}/dist"
ARCH_LABEL="$(uname -m)"
VERSION="$(awk -F'"' '/^version =/{print $2; exit}' "${REPO_ROOT}/Cargo.toml")"
VERSION="${VERSION:-0.2.2}"

usage() {
    cat <<'EOF'
Usage: scripts/package_chromebook.sh [OPTIONS]

Create a portable ChromeOS Crostini distribution tarball and SHA256SUMS.

Options:
  --binary <path>   Path to compiled `inferent` binary (default: target/release/inferent).
  --out-dir <dir>   Output directory for tarball and SHA256SUMS (default: dist/).
  --arch <label>    Target architecture label (default: uname -m).
  -h, --help        Show this help message and exit.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --binary|--bin)
            BIN_SRC="$2"
            shift 2
            ;;
        --out-dir|--output-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        --arch)
            ARCH_LABEL="$2"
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

if [[ ! -f "${BIN_SRC}" ]]; then
    echo "Error: Binary not found: ${BIN_SRC}" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"
BUNDLE_NAME="inferent-${VERSION}-chromebook-${ARCH_LABEL}"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

STAGE_DIR="${WORK_DIR}/${BUNDLE_NAME}"
mkdir -p "${STAGE_DIR}"

install -m 0755 "${BIN_SRC}" "${STAGE_DIR}/inferent"
install -m 0755 "${REPO_ROOT}/scripts/chromebook_install.sh" "${STAGE_DIR}/chromebook_install.sh"
cp "${REPO_ROOT}/README-CHROMEBOOK.md" "${STAGE_DIR}/README-CHROMEBOOK.md"
cp "${REPO_ROOT}/crates/inferent-studio/assets/icon.svg" "${STAGE_DIR}/icon.svg"

TARBALL="${OUT_DIR}/${BUNDLE_NAME}.tar.gz"
tar -C "${WORK_DIR}" -czf "${TARBALL}" "${BUNDLE_NAME}"

(
    cd "${OUT_DIR}"
    shopt -s nullglob
    FILES=(inferent-*.apk inferent-*.tar.gz inferent-*-googlebook-android-*)
    if [[ ${#FILES[@]} -gt 0 ]]; then
        sha256sum "${FILES[@]}" > SHA256SUMS
    fi
)

echo "Packaged Chromebook bundle:"
echo "  Tarball   : ${TARBALL}"
echo "  Checksums : ${OUT_DIR}/SHA256SUMS"
cat "${OUT_DIR}/SHA256SUMS"
