package com.inferent.studio;

/**
 * JNI bridge to the native pure-Rust Inferent 1.58-bit SNN Studio runtime
 * ({@code libinferent_android.so}), compiled for both Googlebook OS ABIs
 * ({@code arm64-v8a} NEON and {@code x86_64} AVX2/AVX-512) with 16 KB ELF alignment.
 */
public final class InferentNative {
    static {
        System.loadLibrary("inferent_android");
    }

    private InferentNative() {}

    /**
     * Starts (or reuses) the in-process pure-Rust HTTP/SSE Studio server bound to
     * {@code 127.0.0.1:0}.
     *
     * @param modelsDir Absolute writable directory for downloaded {@code .gguf} and converted {@code .infb} models.
     * @param dataDir   Absolute writable directory for conversation history and studio metadata.
     * @return Bound localhost TCP port (&gt; 0), or {@code -1} on failure (check {@link #nativeGetLastError()}).
     */
    public static native int nativeStartServer(String modelsDir, String dataDir);

    /** Signals graceful shutdown of the in-process Rust Studio server. */
    public static native void nativeStopServer();

    /** Returns the detected runtime SIMD backend ({@code "neon"}, {@code "avx2"}, {@code "avx512"}, or {@code "scalar"}). */
    public static native String nativeGetSimdBackend();

    /** Returns the last native startup error message, or an empty string if none. */
    public static native String nativeGetLastError();

    /** Returns the Inferent Engine semantic version string. */
    public static native String nativeGetVersion();
}
