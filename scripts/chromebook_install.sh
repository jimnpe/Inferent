#!/usr/bin/env bash
# Installs Inferent Studio into ~/.local/bin/inferent with ChromeOS App Launcher
# (.desktop) and scalable SVG icon integration, or cleanly uninstalls with --uninstall.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

UNINSTALL=false
BIN_SRC=""
PREFIX="${HOME}/.local"

usage() {
    cat <<'EOF'
Usage: scripts/chromebook_install.sh [OPTIONS]

Install Inferent Engine & Chromebook Studio into ~/.local with ChromeOS App Launcher integration.

Options:
  --binary <path>   Explicit path to compiled `inferent` binary
                    (default: ./inferent or <repo>/target/release/inferent).
  --prefix <dir>    Install prefix (default: ~/.local).
  --uninstall       Remove installed binary, .desktop launcher, and SVG icon.
  -h, --help        Show this help message and exit.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --binary|--bin)
            if [[ $# -lt 2 ]]; then
                echo "Error: $1 requires a path argument" >&2
                exit 2
            fi
            BIN_SRC="$2"
            shift 2
            ;;
        --prefix)
            if [[ $# -lt 2 ]]; then
                echo "Error: --prefix requires a directory path" >&2
                exit 2
            fi
            PREFIX="$2"
            shift 2
            ;;
        --uninstall)
            UNINSTALL=true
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

BIN_DIR="${PREFIX}/bin"
APP_DIR="${PREFIX}/share/applications"
ICON_DIR="${PREFIX}/share/icons/hicolor/scalable/apps"

BIN_DST="${BIN_DIR}/inferent"
DESKTOP_DST="${APP_DIR}/inferent.desktop"
ICON_DST="${ICON_DIR}/inferent.svg"

if [[ "${UNINSTALL}" == "true" ]]; then
    echo "Uninstalling Inferent Studio from ${PREFIX} ..."
    rm -f "${BIN_DST}" "${DESKTOP_DST}" "${ICON_DST}"
    echo "Uninstall complete."
    exit 0
fi

if [[ -z "${BIN_SRC}" ]]; then
    if [[ -x "${SCRIPT_DIR}/inferent" ]]; then
        BIN_SRC="${SCRIPT_DIR}/inferent"
    elif [[ -x "${REPO_ROOT}/target/release/inferent" ]]; then
        BIN_SRC="${REPO_ROOT}/target/release/inferent"
    else
        echo "Error: Compiled 'inferent' binary not found. Run ./scripts/chromebook_build.sh first or pass --binary <path>." >&2
        exit 1
    fi
fi

if [[ ! -f "${BIN_SRC}" ]]; then
    echo "Error: Binary path does not exist: ${BIN_SRC}" >&2
    exit 1
fi

mkdir -p "${BIN_DIR}" "${APP_DIR}" "${ICON_DIR}"
install -m 0755 "${BIN_SRC}" "${BIN_DST}"

# Install SVG icon
ICON_SRC=""
if [[ -f "${REPO_ROOT}/crates/inferent-studio/assets/icon.svg" ]]; then
    ICON_SRC="${REPO_ROOT}/crates/inferent-studio/assets/icon.svg"
elif [[ -f "${SCRIPT_DIR}/icon.svg" ]]; then
    ICON_SRC="${SCRIPT_DIR}/icon.svg"
fi

if [[ -n "${ICON_SRC}" ]]; then
    cp "${ICON_SRC}" "${ICON_DST}"
else
    cat > "${ICON_DST}" <<'SVG'
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" fill="none">
  <rect width="128" height="128" rx="28" fill="#0f172a"/>
  <path d="M22 72 H42 L52 34 L64 94 L76 48 L86 72 H106" stroke="#10b981" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
SVG
fi

# Create ChromeOS App Launcher desktop entry
cat > "${DESKTOP_DST}" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Inferent SNN Studio
GenericName=Local 1.58-Bit SNN LLM Chat
Comment=Zero-copy 1.58-bit Spiking Neural Network LLM Chat & Converter
Exec=${BIN_DST} gui --host 127.0.0.1 --port 7860
Icon=inferent
Terminal=false
Categories=Development;Science;Utility;
Keywords=LLM;AI;SNN;BitNet;Chat;
StartupNotify=true
EOF
chmod 0644 "${DESKTOP_DST}"

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "${APP_DIR}" >/dev/null 2>&1 || true
fi

echo "Installed Inferent Studio successfully:"
echo "  Binary   : ${BIN_DST}"
echo "  Launcher : ${DESKTOP_DST}"
echo "  Icon     : ${ICON_DST}"
echo ""
echo "Ensure ~/.local/bin is in PATH, then run: inferent gui"
