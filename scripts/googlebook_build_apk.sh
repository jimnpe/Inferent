#!/usr/bin/env bash
# Builds a universal signed 16 KB page-aligned Android APK for Googlebook OS
# (Intel Core Ultra x86_64 + Qualcomm Snapdragon ARM64 arm64-v8a), plus
# standalone Android CLI binaries, with zero OpenSSL or Gradle network downloads.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ANDROID_HOME="${ANDROID_HOME:-/opt/android-sdk}"
API_LEVEL="${INFERENT_ANDROID_API:-35}"
COMPILE_SDK="${INFERENT_ANDROID_COMPILE_SDK:-36}"
BUILD_TOOLS_VER="${INFERENT_ANDROID_BUILD_TOOLS:-35.0.0}"
OUT_DIR="${REPO_ROOT}/dist"
VERSION="$(awk -F'"' '/^version =/{print $2; exit}' "${REPO_ROOT}/Cargo.toml")"
VERSION="${VERSION:-0.2.2}"
KEYSTORE="${INFERENT_KEYSTORE:-${HOME}/.android/inferent-debug.keystore}"
KEY_ALIAS="${INFERENT_KEY_ALIAS:-inferent}"
KEY_PASS="${INFERENT_KEY_PASS:-inferent-googlebook-debug}"
BUILD_CLI="true"
SYNC_GDRIVE="false"
GDRIVE_APK_ID="${INFERENT_GDRIVE_APK_ID:-1zNLVHqXbRaRH7V9FkbLJmyPgPYv5F1fo}"
GDRIVE_SHA_ID="${INFERENT_GDRIVE_SHA_ID:-1B47H3QwpedhRooT2wLcyZWT4XVkEAcT-}"

usage() {
    cat <<'EOF'
Usage: scripts/googlebook_build_apk.sh [OPTIONS]

Build a universal signed 16 KB page-aligned Android APK for Googlebook OS
(supports both Snapdragon ARM64 arm64-v8a and Intel x86_64 Googlebooks).

Options:
  --out-dir <dir>       Output directory (default: dist/)
  --keystore <path>     Path to signing keystore (default: ~/.android/inferent-debug.keystore)
  --skip-cli            Build only the APK (skip standalone Android CLI binaries)
  --sync-gdrive         Upload rebuilt APK and SHA256SUMS to Google Drive via gdrive CLI
  -h, --help            Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        --keystore)
            KEYSTORE="$2"
            shift 2
            ;;
        --skip-cli)
            BUILD_CLI="false"
            shift
            ;;
        --sync-gdrive)
            SYNC_GDRIVE="true"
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

# Locate latest installed Android NDK under $ANDROID_HOME/ndk
if [[ -n "${ANDROID_NDK_HOME:-}" && -d "${ANDROID_NDK_HOME}" ]]; then
    NDK_HOME="${ANDROID_NDK_HOME}"
else
    NDK_HOME="$(ls -1d "${ANDROID_HOME}"/ndk/* 2>/dev/null | sort -V | tail -n 1 || true)"
fi
if [[ -z "${NDK_HOME}" || ! -d "${NDK_HOME}" ]]; then
    echo "Error: Android NDK not found under ${ANDROID_HOME}/ndk. Install with: sdkmanager 'ndk;28.2.13676358'" >&2
    exit 1
fi

TOOLCHAIN="${NDK_HOME}/toolchains/llvm/prebuilt/linux-x86_64/bin"
BUILD_TOOLS="${ANDROID_HOME}/build-tools/${BUILD_TOOLS_VER}"
ANDROID_JAR="${ANDROID_HOME}/platforms/android-${COMPILE_SDK}/android.jar"

for tool in \
    "${TOOLCHAIN}/aarch64-linux-android${API_LEVEL}-clang" \
    "${TOOLCHAIN}/x86_64-linux-android${API_LEVEL}-clang" \
    "${TOOLCHAIN}/llvm-ar" \
    "${TOOLCHAIN}/llvm-readelf" \
    "${BUILD_TOOLS}/aapt2" \
    "${BUILD_TOOLS}/d8" \
    "${BUILD_TOOLS}/zipalign" \
    "${BUILD_TOOLS}/apksigner" \
    "${ANDROID_JAR}"; do
    if [[ ! -e "${tool}" ]]; then
        echo "Error: Required Android SDK/NDK tool missing: ${tool}" >&2
        exit 1
    fi
done

echo "=== Inferent Googlebook OS (Android) Universal APK Builder ==="
echo "Android SDK   : ${ANDROID_HOME}"
echo "Android NDK   : ${NDK_HOME}"
echo "Build-Tools   : ${BUILD_TOOLS_VER} (compileSdk=${COMPILE_SDK}, nativeAPI=${API_LEVEL})"
echo "Output Dir    : ${OUT_DIR}"

mkdir -p "${OUT_DIR}"

# 1. Cross-compile native Rust JNI shared libraries with 16 KB ELF page alignment
build_android_target() {
    local rust_target="$1"
    local cc_bin="$2"
    local env_target="${rust_target//-/_}"
    local env_target_upper
    env_target_upper="$(echo "${env_target}" | tr '[:lower:]' '[:upper:]')"

    echo ""
    echo "[rust] Building libinferent_android.so (${rust_target}, 16 KB page-aligned) ..."
    env \
        "CC_${env_target}=${cc_bin}" \
        "AR_${env_target}=${TOOLCHAIN}/llvm-ar" \
        "CARGO_TARGET_${env_target_upper}_LINKER=${cc_bin}" \
        "CARGO_TARGET_${env_target_upper}_AR=${TOOLCHAIN}/llvm-ar" \
        "RUSTFLAGS=-C link-arg=-Wl,-z,max-page-size=16384" \
        cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" \
            --locked --release --target "${rust_target}" -p inferent-android

    if [[ "${BUILD_CLI}" == "true" ]]; then
        echo "[rust] Building standalone Android CLI inferent (${rust_target}, 16 KB page-aligned) ..."
        env \
            "CC_${env_target}=${cc_bin}" \
            "AR_${env_target}=${TOOLCHAIN}/llvm-ar" \
            "CARGO_TARGET_${env_target_upper}_LINKER=${cc_bin}" \
            "CARGO_TARGET_${env_target_upper}_AR=${TOOLCHAIN}/llvm-ar" \
            "RUSTFLAGS=-C link-arg=-Wl,-z,max-page-size=16384" \
            cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" \
                --locked --release --target "${rust_target}" -p inferent-cli --bin inferent
    fi
}

build_android_target "aarch64-linux-android" "${TOOLCHAIN}/aarch64-linux-android${API_LEVEL}-clang"
build_android_target "x86_64-linux-android" "${TOOLCHAIN}/x86_64-linux-android${API_LEVEL}-clang"

ARM64_SO="${REPO_ROOT}/target/aarch64-linux-android/release/libinferent_android.so"
X86_64_SO="${REPO_ROOT}/target/x86_64-linux-android/release/libinferent_android.so"

# 2. Audit 16 KB ELF page alignment and zero non-Bionic dynamic dependencies
audit_android_so() {
    local so_path="$1"
    local label="$2"
    echo "[audit] Verifying 16 KB ELF LOAD alignment & pure Bionic deps for ${label} ..."
    local phdrs
    phdrs="$("${TOOLCHAIN}/llvm-readelf" -lW "${so_path}")"
    # Verify every PT_LOAD segment has alignment >= 0x4000 (16384 bytes)
    python3 - "${so_path}" "${phdrs}" <<'PY'
import sys
so_path, text = sys.argv[1], sys.argv[2]
loads = [line for line in text.splitlines() if line.strip().startswith("LOAD")]
assert loads, f"No PT_LOAD segments found in {so_path}"
for line in loads:
    align_tok = line.strip().split()[-1]
    align = int(align_tok, 16) if align_tok.startswith("0x") else int(align_tok)
    assert align >= 16384, f"{so_path}: PT_LOAD alignment {align} < 16384 ({line})"
print(f"  OK  {so_path}: {len(loads)} PT_LOAD segments all >= 16 KB aligned")
PY

    local needed
    needed="$("${TOOLCHAIN}/llvm-readelf" -d "${so_path}" | awk -F'[][]' '/\(NEEDED\)/ {print $2}')"
    for dep in ${needed}; do
        case "${dep}" in
            libc.so|libm.so|libdl.so|liblog.so)
                ;;
            *)
                echo "Error: Forbidden non-Bionic dependency '${dep}' in ${so_path}" >&2
                exit 1
                ;;
        esac
    done
    echo "  OK  ${label}: pure Android Bionic deps (${needed//$'\n'/ })"
}

audit_android_so "${ARM64_SO}" "arm64-v8a/libinferent_android.so"
audit_android_so "${X86_64_SO}" "x86_64/libinferent_android.so"

# 3. Compile Android resources, Java sources, and DEX bytecode
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

mkdir -p "${WORK_DIR}/res_flat" "${WORK_DIR}/gen" "${WORK_DIR}/classes" "${WORK_DIR}/dex" "${WORK_DIR}/stage/lib/arm64-v8a" "${WORK_DIR}/stage/lib/x86_64"

echo ""
echo "[android] Compiling resources with aapt2 ..."
"${BUILD_TOOLS}/aapt2" compile \
    --dir "${REPO_ROOT}/android/res" \
    -o "${WORK_DIR}/res_flat/resources.zip"

echo "[android] Linking base APK & generating R.java ..."
"${BUILD_TOOLS}/aapt2" link \
    -I "${ANDROID_JAR}" \
    --manifest "${REPO_ROOT}/android/AndroidManifest.xml" \
    --java "${WORK_DIR}/gen" \
    -o "${WORK_DIR}/base.apk" \
    "${WORK_DIR}/res_flat/resources.zip"

echo "[android] Compiling Java sources (JDK 11 bytecode) ..."
find "${REPO_ROOT}/android/java" "${WORK_DIR}/gen" -name '*.java' > "${WORK_DIR}/sources.list"
javac \
    --release 11 \
    -classpath "${ANDROID_JAR}" \
    -d "${WORK_DIR}/classes" \
    @"${WORK_DIR}/sources.list"

echo "[android] Converting bytecode to classes.dex with d8 (min-api 26) ..."
CLASS_FILES=()
while IFS= read -r -d '' cf; do
    CLASS_FILES+=("${cf}")
done < <(find "${WORK_DIR}/classes" -name '*.class' -print0)

"${BUILD_TOOLS}/d8" \
    --release \
    --min-api 26 \
    --lib "${ANDROID_JAR}" \
    --output "${WORK_DIR}/dex" \
    "${CLASS_FILES[@]}"

# 4. Assemble universal APK with uncompressed 16 KB-aligned native libraries
cp "${WORK_DIR}/base.apk" "${WORK_DIR}/unaligned.apk"
cp "${WORK_DIR}/dex/classes.dex" "${WORK_DIR}/stage/classes.dex"
cp "${ARM64_SO}" "${WORK_DIR}/stage/lib/arm64-v8a/libinferent_android.so"
cp "${X86_64_SO}" "${WORK_DIR}/stage/lib/x86_64/libinferent_android.so"

echo "[android] Packaging classes.dex and uncompressed arm64-v8a + x86_64 native libraries ..."
(
    cd "${WORK_DIR}/stage"
    # Store classes.dex deflated and .so libraries strictly UNCOMPRESSED (-0) for extractNativeLibs=false
    zip -q -u "${WORK_DIR}/unaligned.apk" classes.dex
    zip -q -0 -u "${WORK_DIR}/unaligned.apk" \
        lib/arm64-v8a/libinferent_android.so \
        lib/x86_64/libinferent_android.so
)

echo "[android] Aligning APK with 16 KB native library page alignment (zipalign -P 16 4) ..."
"${BUILD_TOOLS}/zipalign" -f -P 16 4 "${WORK_DIR}/unaligned.apk" "${WORK_DIR}/aligned.apk"
"${BUILD_TOOLS}/zipalign" -c -P 16 4 "${WORK_DIR}/aligned.apk"

# 5. Sign & verify APK (v2 + v3 signature schemes)
mkdir -p "$(dirname "${KEYSTORE}")"
if [[ ! -f "${KEYSTORE}" ]]; then
    echo "[android] Generating local signing keystore at ${KEYSTORE} ..."
    keytool -genkeypair -v \
        -keystore "${KEYSTORE}" \
        -storepass "${KEY_PASS}" \
        -keypass "${KEY_PASS}" \
        -alias "${KEY_ALIAS}" \
        -keyalg RSA \
        -keysize 2048 \
        -validity 10000 \
        -dname "CN=Inferent Studio, OU=Googlebook OS, O=Inferent, L=Local, ST=CA, C=US" >/dev/null 2>&1
fi

FINAL_APK="${OUT_DIR}/inferent-${VERSION}-googlebook-universal.apk"
echo "[android] Signing APK with apksigner (v2/v3) ..."
"${BUILD_TOOLS}/apksigner" sign \
    --v1-signing-enabled false \
    --v2-signing-enabled true \
    --v3-signing-enabled true \
    --ks "${KEYSTORE}" \
    --ks-pass "pass:${KEY_PASS}" \
    --key-pass "pass:${KEY_PASS}" \
    --ks-key-alias "${KEY_ALIAS}" \
    --out "${FINAL_APK}" \
    "${WORK_DIR}/aligned.apk"

echo "[android] Verifying final APK signature and 16 KB zip alignment ..."
"${BUILD_TOOLS}/apksigner" verify --verbose --print-certs "${FINAL_APK}"
"${BUILD_TOOLS}/zipalign" -c -P 16 4 "${FINAL_APK}"

if [[ "${BUILD_CLI}" == "true" ]]; then
    install -m 0755 \
        "${REPO_ROOT}/target/aarch64-linux-android/release/inferent" \
        "${OUT_DIR}/inferent-${VERSION}-googlebook-android-arm64-v8a"
    install -m 0755 \
        "${REPO_ROOT}/target/x86_64-linux-android/release/inferent" \
        "${OUT_DIR}/inferent-${VERSION}-googlebook-android-x86_64"
fi

# Refresh dist/SHA256SUMS across all release artifacts
(
    cd "${OUT_DIR}"
    shopt -s nullglob
    FILES=(inferent-*.apk inferent-*.tar.gz inferent-*-googlebook-android-*)
    if [[ ${#FILES[@]} -gt 0 ]]; then
        sha256sum "${FILES[@]}" > SHA256SUMS
    fi
)

echo ""
echo "PASS: Googlebook OS (Android) universal APK ready:"
ls -lh "${FINAL_APK}"
cat "${OUT_DIR}/SHA256SUMS"

if [[ "${SYNC_GDRIVE}" == "true" ]]; then
    if command -v gdrive >/dev/null 2>&1; then
        echo ""
        echo "[gdrive] Syncing universal APK and SHA256SUMS to Google Drive ..."
        gdrive mutate update "${GDRIVE_APK_ID}" "${FINAL_APK}"
        gdrive mutate update "${GDRIVE_SHA_ID}" "${OUT_DIR}/SHA256SUMS"
        echo "[gdrive] Sync complete."
    else
        echo "Warning: --sync-gdrive requested, but 'gdrive' CLI is not on PATH." >&2
    fi
fi
