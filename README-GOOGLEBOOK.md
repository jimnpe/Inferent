# Inferent 1.58-Bit SNN Studio on Googlebook (Googlebook OS / Android)

Inferent compiles natively for **Googlebook OS** (Google's Android-based laptop OS, codenamed *Aluminium OS*) as a **universal signed Android APK** supporting **both** Googlebook CPU architectures out of the box:

- **Qualcomm Snapdragon X1 Elite (`arm64-v8a` / `aarch64`)** — ARM64 NEON SIMD 1.58-bit ternary BitLinear kernels
- **Intel Core Ultra "Panther Lake" (`x86_64`)** — AVX2 / AVX-512 SIMD 1.58-bit ternary BitLinear kernels
- **16 KB Page-Size Ready** — Both native `.so` libraries (`libinferent_android.so`) and the APK ZIP layout are verified 16 KB page-aligned (`-Wl,-z,max-page-size=16384`, `zipalign -P 16 4`, `android:extractNativeLibs="false"`) for Android 15/16/17 & Googlebook OS
- **Zero OpenSSL / C-TLS Dependencies** — Uses pure-Rust `rustls` + `ring` + `webpki-roots` linking **only** Android Bionic (`libc.so`, `libm.so`, `libdl.so`)
- **Desktop Windowing & Native Integrations** — Freeform resizable Googlebook OS window (`1280×820dp` default), full keyboard/mouse/trackpad support, foreground service for uninterrupted Hugging Face downloads & GGUF→SNN conversions, native Android Files `.gguf` picker, and scoped-storage Downloads export

---

## 1. Quick Install on Your Googlebook (Prebuilt APK)

The universal APK is built at:
- `dist/inferent-0.1.0-googlebook-universal.apk`

### Option A — Sideload Directly on Googlebook OS
1. Copy `dist/inferent-0.1.0-googlebook-universal.apk` to your Googlebook's **Downloads** folder (via Quick Share, USB, or Google Drive).
2. Open the **Files** app on your Googlebook and click `inferent-0.1.0-googlebook-universal.apk`.
3. Allow installing from Files when prompted, then tap **Install**.
4. Open **Inferent SNN Studio** from your Googlebook app drawer or pin it to your taskbar.

### Option B — Install via ADB (USB or Wireless Debugging)
```bash
adb install -r dist/inferent-0.1.0-googlebook-universal.apk
adb shell am start -n com.inferent.studio/.MainActivity
```

---

## 2. Build the Googlebook OS APK from Source

Requires Rust (`aarch64-linux-android`, `x86_64-linux-android`), Android SDK (`platforms;android-36`, `build-tools;35.0.0`), Android NDK r28+ (`ndk;28.2.13676358`), and JDK 17/21:

```bash
./scripts/googlebook_build_apk.sh
```

This single command:
1. Cross-compiles `libinferent_android.so` for both `arm64-v8a` and `x86_64` with 16 KB ELF page alignment.
2. Audits `PT_LOAD` alignment (`>= 16384`) and pure Bionic dynamic library links via `llvm-readelf`.
3. Compiles Android resources (`aapt2`), Java sources (`javac`), and `classes.dex` (`d8`).
4. Packages uncompressed `.so` files, runs `zipalign -P 16 4`, signs with `apksigner` (v2/v3), and verifies the final APK signature.
5. Also outputs standalone Android CLI binaries (`dist/inferent-0.1.0-googlebook-android-arm64-v8a` and `dist/inferent-0.1.0-googlebook-android-x86_64`) for `adb shell` / terminal usage.

---

## 3. Using the App on Googlebook OS

1. **One-Click Download & Convert**: Open **Model Hub**, pick a model sized for your Googlebook's 16–32 GB RAM (e.g., `SmolLM2-135M`, `Qwen2.5-0.5B`, `Qwen3-0.6B`, `TinyLlama-1.1B`, or `BitNet-b1.58-2B-4T`), and click **Download & Convert**.
2. **Import Local `.gguf` Models**: Open **Model Hub → Import Local .gguf File** to launch Googlebook OS's native Android Files picker.
3. **Instant Offline Micro-LLM**: Test the entire SNN conversion + spiking chat + live spike raster pipeline offline in 1 second with **Generate Instant Micro-LLM**.
4. **Live SNN Telemetry & LIF Controls**: Click **SNN Telemetry** for the real-time `<canvas>` excitatory/inhibitory spike raster and **Parameters** to tune temperature, seed, `Hybrid` vs `Strict` spiking mode, and LIF `beta` / `V_th`.

---

## 4. Optional: Running the Standalone Android CLI via `adb shell`

```bash
# Pick arm64-v8a (Snapdragon Googlebook) or x86_64 (Intel Googlebook):
adb push dist/inferent-0.1.0-googlebook-android-arm64-v8a /data/local/tmp/inferent
adb shell chmod +x /data/local/tmp/inferent
adb shell /data/local/tmp/inferent doctor
adb shell /data/local/tmp/inferent info
```
