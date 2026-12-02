#!/usr/bin/env bash
# Bit-level build determinism verifier for Project Inferent Engine.
# Executes two clean, independent builds and asserts 100% bit-identical SHA-256
# digests for `inferent`, `libinferent.so`, and `libinferent.a`.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODE="docker"
WORK_BASE=""
KEEP_ARTIFACTS=""
RUN_VERIFY_ARTIFACTS=false
DOCKERFILE="${REPO_ROOT}/docker/Dockerfile.deterministic"

ARTIFACTS=("inferent" "libinferent.so" "libinferent.a")

usage() {
    cat <<'EOF'
Usage: scripts/verify_determinism.sh [OPTIONS]

Perform two completely independent clean release builds and assert bit-level
identical SHA-256 hashes for inferent, libinferent.so, and libinferent.a.

Options:
  --mode <docker|local>   Build isolation mode (default: docker).
                          docker: Two --no-cache builds of docker/Dockerfile.deterministic.
                          local:  Two clean Cargo builds in separate target directories
                                  with identical deterministic env and RUSTFLAGS.
  --work-dir <path>       Optional base directory for temporary build workspaces.
  --keep-artifacts <dir>  Copy verified bit-identical artifacts to <dir> on success.
  --verify-artifacts      Also run scripts/verify_artifacts.sh on verified outputs.
  -h, --help              Show this help message and exit.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            if [[ $# -lt 2 ]]; then
                echo "Error: --mode requires 'docker' or 'local'" >&2
                exit 2
            fi
            MODE="$2"
            shift 2
            ;;
        --work-dir)
            if [[ $# -lt 2 ]]; then
                echo "Error: --work-dir requires a directory path" >&2
                exit 2
            fi
            WORK_BASE="$2"
            shift 2
            ;;
        --keep-artifacts)
            if [[ $# -lt 2 ]]; then
                echo "Error: --keep-artifacts requires a directory path" >&2
                exit 2
            fi
            KEEP_ARTIFACTS="$2"
            shift 2
            ;;
        --verify-artifacts)
            RUN_VERIFY_ARTIFACTS=true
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

case "${MODE}" in
    docker|local) ;;
    *)
        echo "Error: Invalid --mode '${MODE}'. Expected 'docker' or 'local'." >&2
        exit 2
        ;;
esac

if [[ -n "${WORK_BASE}" ]]; then
    mkdir -p "${WORK_BASE}"
    WORK_DIR="$(mktemp -d "${WORK_BASE}/inferent-det.XXXXXX")"
else
    WORK_DIR="$(mktemp -d)"
fi

RUN1_DIR="${WORK_DIR}/run1"
RUN2_DIR="${WORK_DIR}/run2"
mkdir -p "${RUN1_DIR}" "${RUN2_DIR}"

DOCKER_TAGS=()
DOCKER_CONTAINERS=()

cleanup() {
    if [[ ${#DOCKER_CONTAINERS[@]} -gt 0 ]]; then
        for cid in "${DOCKER_CONTAINERS[@]}"; do
            docker rm -f "${cid}" >/dev/null 2>&1 || true
        done
    fi
    if [[ ${#DOCKER_TAGS[@]} -gt 0 ]]; then
        for tag in "${DOCKER_TAGS[@]}"; do
            docker rmi -f "${tag}" >/dev/null 2>&1 || true
        done
    fi
    rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

echo "=== Inferent Bit-Level Determinism Verification ==="
echo "Mode      : ${MODE}"
echo "Repo root : ${REPO_ROOT}"
echo "Work dir  : ${WORK_DIR}"
echo ""

if [[ "${MODE}" == "docker" ]]; then
    if ! command -v docker >/dev/null 2>&1; then
        echo "Error: docker CLI not found on PATH." >&2
        exit 1
    fi
    if ! docker info >/dev/null 2>&1; then
        echo "Error: Docker daemon is not reachable." >&2
        exit 1
    fi
    if [[ ! -f "${DOCKERFILE}" ]]; then
        echo "Error: Deterministic Dockerfile not found: ${DOCKERFILE}" >&2
        exit 1
    fi

    run_docker_build() {
        local run_idx="$1"
        local out_dir="$2"
        local tag="inferent-det-verify-run${run_idx}:$$"
        DOCKER_TAGS+=("${tag}")

        echo "[run ${run_idx}/2] Building clean isolated Docker image (${tag}) with --no-cache ..."
        docker build \
            --no-cache \
            --pull=false \
            -f "${DOCKERFILE}" \
            -t "${tag}" \
            "${REPO_ROOT}"

        local cid
        cid="$(docker create "${tag}")"
        DOCKER_CONTAINERS+=("${cid}")

        docker cp "${cid}:/out/." "${out_dir}/"
        docker rm -f "${cid}" >/dev/null
    }

    run_docker_build 1 "${RUN1_DIR}"
    echo ""
    run_docker_build 2 "${RUN2_DIR}"
else
    if ! command -v cargo >/dev/null 2>&1; then
        echo "Error: cargo not found on PATH." >&2
        exit 1
    fi

    export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1700000000}"
    export CARGO_INCREMENTAL=0
    export TZ=UTC
    export LC_ALL=C
    export LANG=C
    export CARGO_TERM_COLOR=never

    CARGO_HOME_RESOLVED="${CARGO_HOME:-${HOME}/.cargo}"
    RUSTUP_HOME_RESOLVED="${RUSTUP_HOME:-${HOME}/.rustup}"
    export RUSTFLAGS="--remap-path-prefix=${REPO_ROOT}=/inferent --remap-path-prefix=${CARGO_HOME_RESOLVED}=/cargo --remap-path-prefix=${RUSTUP_HOME_RESOLVED}=/rustup -C debuginfo=0 -C strip=debuginfo"

    echo "SOURCE_DATE_EPOCH : ${SOURCE_DATE_EPOCH}"
    echo "CARGO_INCREMENTAL : ${CARGO_INCREMENTAL}"
    echo "RUSTFLAGS         : ${RUSTFLAGS}"
    echo ""

    run_local_build() {
        local run_idx="$1"
        local out_dir="$2"
        local target_dir="${WORK_DIR}/target-run${run_idx}"
        mkdir -p "${target_dir}"

        echo "[run ${run_idx}/2] Building clean workspace into ${target_dir} ..."
        (
            cd "${REPO_ROOT}"
            CARGO_TARGET_DIR="${target_dir}" cargo build --release --locked --workspace
        )

        for art in "${ARTIFACTS[@]}"; do
            cp "${target_dir}/release/${art}" "${out_dir}/${art}"
        done
    }

    run_local_build 1 "${RUN1_DIR}"
    echo ""
    run_local_build 2 "${RUN2_DIR}"
fi

echo ""
echo "=== Comparing Artifact SHA-256 Digests (Run 1 vs Run 2) ==="

mismatches=0
for art in "${ARTIFACTS[@]}"; do
    f1="${RUN1_DIR}/${art}"
    f2="${RUN2_DIR}/${art}"

    if [[ ! -f "${f1}" || ! -f "${f2}" ]]; then
        echo "FAIL: Missing artifact '${art}' in run1 or run2 output." >&2
        mismatches=$((mismatches + 1))
        continue
    fi

    h1="$(sha256sum "${f1}" | awk '{ print $1 }')"
    h2="$(sha256sum "${f2}" | awk '{ print $1 }')"

    echo "Artifact : ${art}"
    echo "  Run 1  : ${h1}"
    echo "  Run 2  : ${h2}"

    if [[ "${h1}" != "${h2}" ]] || ! cmp -s "${f1}" "${f2}"; then
        echo "  Status : MISMATCH (non-deterministic build detected!)" >&2
        cmp "${f1}" "${f2}" || true
        mismatches=$((mismatches + 1))
    else
        echo "  Status : BIT-IDENTICAL"
    fi
done

if [[ ${mismatches} -gt 0 ]]; then
    echo ""
    echo "FAIL: ${mismatches} artifact(s) differed between independent builds." >&2
    exit 1
fi

if [[ -n "${KEEP_ARTIFACTS}" ]]; then
    mkdir -p "${KEEP_ARTIFACTS}"
    for art in "${ARTIFACTS[@]}"; do
        cp "${RUN1_DIR}/${art}" "${KEEP_ARTIFACTS}/${art}"
    done
    (cd "${KEEP_ARTIFACTS}" && sha256sum "${ARTIFACTS[@]}" > SHA256SUMS)
    echo ""
    echo "Verified artifacts saved to: ${KEEP_ARTIFACTS}"
fi

if [[ "${RUN_VERIFY_ARTIFACTS}" == "true" ]]; then
    echo ""
    "${SCRIPT_DIR}/verify_artifacts.sh" "${RUN1_DIR}"
fi

echo ""
echo "PASS: 100% bit-level determinism verified across all ${#ARTIFACTS[@]} production artifacts (${MODE} mode)."
