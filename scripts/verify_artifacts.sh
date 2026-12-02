#!/usr/bin/env bash
# Automated binary sanity verification for Project Inferent Engine release artifacts.
# Enforces Build Plan Section 4 Verification Standard (+ cross-arch readelf & --bin-only musl mode):
#   1. Artifact existence & non-empty size (inferent, and libinferent.so + libinferent.a unless --bin-only)
#   2. Exported C-ABI symbol consistency across libinferent.so and libinferent.a
#   3. Dynamic dependency isolation audit via readelf -d (NEEDED) / ldd (core system runtimes only)
#   4. Deterministic SHA-256 manifest emission

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ARTIFACT_DIR="${CARGO_TARGET_DIR:-${REPO_ROOT}/target}/release"
EXPECTED_SYMBOLS=(
    "inferent_version"
    "inferent_active_simd_backend"
    "inferent_cache_line_size"
    "inferent_page_size"
    "inferent_last_error"
    "inferent_engine_open"
    "inferent_engine_close"
    "inferent_engine_layer_count"
    "inferent_engine_input_dim"
    "inferent_engine_output_dim"
    "inferent_engine_is_cache_aligned"
    "inferent_engine_reset"
    "inferent_engine_step"
    "inferent_engine_step_spikes"
)
MANIFEST_OUT=""
BIN_ONLY=false
POSITIONAL_DIR_SET=false

usage() {
    cat <<'EOF'
Usage: scripts/verify_artifacts.sh [ARTIFACT_DIR] [OPTIONS]

Run automated release artifact verification gates on Inferent Linux binaries:
  1. Existence & non-zero size check for inferent (and libinferent.so, libinferent.a unless --bin-only)
  2. Exported `inferent_*` C-ABI symbol consistency between libinferent.so & libinferent.a
  3. Dynamic dependency isolation check (`readelf -d` NEEDED / `ldd`) allowing only core system runtimes
  4. SHA-256 digest report

Options:
  --dir <path>                  Directory containing built release artifacts.
  --bin-only                    Verify only the `inferent` CLI binary (e.g., static musl builds).
  --expected-symbols "<list>"   Space- or comma-separated required C-ABI symbols.
  --manifest-out <path>         Write SHA-256 manifest to <path>.
  -h, --help                    Show this help message and exit.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dir)
            ARTIFACT_DIR="$2"
            shift 2
            ;;
        --bin-only)
            BIN_ONLY=true
            shift
            ;;
        --expected-symbols)
            raw_syms="${2//,/ }"
            # shellcheck disable=SC2206
            EXPECTED_SYMBOLS=(${raw_syms})
            shift 2
            ;;
        --manifest-out)
            MANIFEST_OUT="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "Error: Unknown option '$1'" >&2
            usage >&2
            exit 2
            ;;
        *)
            if [[ "${POSITIONAL_DIR_SET}" == "true" ]]; then
                echo "Error: Unexpected extra positional argument '$1'" >&2
                exit 2
            fi
            ARTIFACT_DIR="$1"
            POSITIONAL_DIR_SET=true
            shift
            ;;
    esac
done

for tool in nm sha256sum awk comm sort; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "Error: Required verification tool '${tool}' not found on PATH." >&2
        exit 1
    fi
done

ARTIFACT_DIR="$(cd "${ARTIFACT_DIR}" 2>/dev/null && pwd || printf '%s' "${ARTIFACT_DIR}")"
BIN_FILE="${ARTIFACT_DIR}/inferent"
SO_FILE="${ARTIFACT_DIR}/libinferent.so"
A_FILE="${ARTIFACT_DIR}/libinferent.a"

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

echo "=== Inferent Artifact Verification ==="
echo "Artifact directory : ${ARTIFACT_DIR}"
echo "Binary-only mode   : ${BIN_ONLY}"
echo ""

# Gate 1: Artifact existence & non-zero size
echo "[gate 1/4] Checking artifact existence and sizes ..."
CHECK_FILES=("${BIN_FILE}")
if [[ "${BIN_ONLY}" == "false" ]]; then
    CHECK_FILES+=("${SO_FILE}" "${A_FILE}")
fi

for path in "${CHECK_FILES[@]}"; do
    if [[ ! -f "${path}" ]]; then
        echo "FAIL: Missing required artifact: ${path}" >&2
        exit 1
    fi
    if [[ ! -s "${path}" ]]; then
        echo "FAIL: Artifact is empty (0 bytes): ${path}" >&2
        exit 1
    fi
    size_bytes="$(wc -c < "${path}" | tr -d ' ')"
    printf "  OK  %-16s (%s bytes)\n" "$(basename "${path}")" "${size_bytes}"
done

if [[ ! -x "${BIN_FILE}" ]]; then
    echo "FAIL: CLI binary is not executable: ${BIN_FILE}" >&2
    exit 1
fi
echo ""

# Gate 2: C-ABI export symbol consistency
if [[ "${BIN_ONLY}" == "true" ]]; then
    echo "[gate 2/4] Skipping C-ABI library symbol parity (--bin-only mode)."
else
    echo "[gate 2/4] Verifying C-ABI export symbol consistency ..."
    SO_SYMS="${WORK_DIR}/so_symbols.txt"
    A_SYMS="${WORK_DIR}/a_symbols.txt"

    nm -D --defined-only "${SO_FILE}" \
        | awk 'NF >= 3 && $2 ~ /^[A-Z]$/ && $3 ~ /^inferent_/ { sub(/@.*/, "", $3); print $3 }' \
        | LC_ALL=C sort -u > "${SO_SYMS}"

    nm -g --defined-only "${A_FILE}" \
        | awk 'NF >= 3 && $2 ~ /^[A-Z]$/ && $3 ~ /^inferent_/ { sub(/@.*/, "", $3); print $3 }' \
        | LC_ALL=C sort -u > "${A_SYMS}"

    if [[ ! -s "${SO_SYMS}" ]] || [[ ! -s "${A_SYMS}" ]]; then
        echo "FAIL: Missing exported 'inferent_*' symbols in dynamic or static library." >&2
        exit 1
    fi

    sym_failures=0
    for sym in "${EXPECTED_SYMBOLS[@]}"; do
        if ! grep -Fxq "${sym}" "${SO_SYMS}"; then
            echo "FAIL: Required symbol '${sym}' missing from ${SO_FILE}" >&2
            sym_failures=$((sym_failures + 1))
        fi
        if ! grep -Fxq "${sym}" "${A_SYMS}"; then
            echo "FAIL: Required symbol '${sym}' missing from ${A_FILE}" >&2
            sym_failures=$((sym_failures + 1))
        fi
    done

    ONLY_IN_SO="$(comm -23 "${SO_SYMS}" "${A_SYMS}")"
    ONLY_IN_A="$(comm -13 "${SO_SYMS}" "${A_SYMS}")"
    if [[ -n "${ONLY_IN_SO}" ]]; then
        echo "FAIL: Symbols in libinferent.so but missing from libinferent.a:" >&2
        printf '%s\n' "${ONLY_IN_SO}" | sed 's/^/  - /' >&2
        sym_failures=$((sym_failures + 1))
    fi
    if [[ -n "${ONLY_IN_A}" ]]; then
        echo "FAIL: Symbols in libinferent.a but missing from libinferent.so:" >&2
        printf '%s\n' "${ONLY_IN_A}" | sed 's/^/  - /' >&2
        sym_failures=$((sym_failures + 1))
    fi
    if [[ ${sym_failures} -gt 0 ]]; then
        exit 1
    fi
    echo "  OK  Symbol sets match identically across libinferent.so and libinferent.a ($(wc -l < "${SO_SYMS}") symbols)"
fi
echo ""

# Gate 3: Dynamic dependency isolation audit (works for native & cross-arch ELF via readelf -d NEEDED)
echo "[gate 3/4] Auditing dynamic library dependencies ..."
ALLOWED_RUNTIME_REGEX='^(linux-vdso\.so(\.[0-9]+)*|libc\.so(\.[0-9]+)*|libm\.so(\.[0-9]+)*|libdl\.so(\.[0-9]+)*|libpthread\.so(\.[0-9]+)*|libgcc_s\.so(\.[0-9]+)*|ld-linux(-[A-Za-z0-9_-]+)*\.so(\.[0-9]+)*)$'

audit_elf_deps() {
    local target_path="$1"
    local target_name
    target_name="$(basename "${target_path}")"

    # Prefer readelf -d (works identically for native x86_64 AND foreign aarch64 ELFs + static musl).
    if command -v readelf >/dev/null 2>&1; then
        if ! readelf -h "${target_path}" >/dev/null 2>&1; then
            echo "FAIL: ${target_name} is not a valid ELF binary." >&2
            return 1
        fi
        local dyn_out
        dyn_out="$(readelf -d "${target_path}" 2>&1 || true)"
        local needed_libs
        needed_libs="$(printf '%s\n' "${dyn_out}" | awk '/\(NEEDED\)/ { gsub(/^.*\[/, ""); gsub(/\].*$/, ""); print }')"
        if [[ -z "${needed_libs}" ]]; then
            echo "  OK  ${target_name}: statically linked (0 NEEDED dynamic dependencies)"
            return 0
        fi
        local violations=0
        local deps=()
        while IFS= read -r lib; do
            [[ -z "${lib}" ]] && continue
            local base
            base="$(basename "${lib}")"
            deps+=("${base}")
            if [[ ! "${base}" =~ ${ALLOWED_RUNTIME_REGEX} ]]; then
                echo "FAIL: ${target_name} links unexpected non-core shared library: ${base}" >&2
                violations=$((violations + 1))
            fi
        done <<< "${needed_libs}"
        if [[ ${violations} -gt 0 ]]; then
            return 1
        fi
        echo "  OK  ${target_name}: only core system runtimes (${deps[*]})"
        return 0
    fi

    # Fallback to ldd if readelf is unavailable.
    local ldd_out
    ldd_out="$(ldd "${target_path}" 2>&1 || true)"
    if printf '%s\n' "${ldd_out}" | grep -qE '(not a dynamic executable|statically linked)'; then
        echo "  OK  ${target_name}: statically linked"
        return 0
    fi
    local violations=0
    while IFS= read -r line; do
        local token lib_base
        token="$(printf '%s' "${line}" | awk '{print $1}')"
        [[ -z "${token}" ]] && continue
        lib_base="$(basename "${token}")"
        if [[ ! "${lib_base}" =~ ${ALLOWED_RUNTIME_REGEX} ]]; then
            echo "FAIL: ${target_name} links unexpected non-core shared library: ${lib_base}" >&2
            violations=$((violations + 1))
        fi
    done <<< "${ldd_out}"
    [[ ${violations} -eq 0 ]]
}

audit_elf_deps "${BIN_FILE}"
if [[ "${BIN_ONLY}" == "false" ]]; then
    audit_elf_deps "${SO_FILE}"
fi
echo ""

# Gate 4: Deterministic SHA-256 manifest
echo "[gate 4/4] Computing SHA-256 digests ..."
MANIFEST_CONTENT="$(
    cd "${ARTIFACT_DIR}"
    if [[ "${BIN_ONLY}" == "true" ]]; then
        sha256sum inferent
    else
        sha256sum inferent libinferent.so libinferent.a
    fi
)"
echo "${MANIFEST_CONTENT}"

if [[ -n "${MANIFEST_OUT}" ]]; then
    mkdir -p "$(dirname "${MANIFEST_OUT}")"
    printf '%s\n' "${MANIFEST_CONTENT}" > "${MANIFEST_OUT}"
    echo "SHA-256 manifest written to: ${MANIFEST_OUT}"
fi

echo ""
echo "PASS: All artifact verification gates succeeded."
