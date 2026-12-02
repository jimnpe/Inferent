# Inferent

> **Note:** This project was **vibecoded**. Community contributions—especially around **security, stability, and functionality**—are always welcome!

**Inferent** (`v0.2.2`) is a pure-Rust, zero-copy, event-driven **1.58-bit Spiking Neural Network (SNN)** LLM runtime, GGUF-to-`.infb` converter, and embedded **Inferent Studio** web UI, targeting Linux/Chromebook (`x86_64` / `aarch64`) and Googlebook OS / Android (`arm64-v8a` + `x86_64`, 16 KB page-aligned).

---

## How Inferent Works

```mermaid
flowchart TB
    subgraph Ingest["1. Model Ingestion & Conversion (inferent-memory + inferent-llm)"]
        GGUF["GGUF v2/v3 Model\n(F16, BF16, Q4_K..Q8_K, I2_S, TQ1_0, TQ2_0, Q1_0)"]
        Dequant["GGML Dequantizer / Native Ternary Unpacker\n(Exact I2_S scale preservation, Q1_0 g128, NeoX/Normal RoPE)"]
        Quant["1.58-bit Ternary Quantizer\n({-1, 0, +1} 2-bit packed, 64B cache-aligned rows)"]
        INFB[(".infb (INF1 v1) Archive\n__inferent.arch.json + __inferent.tokenizer.json + Weights")]
        GGUF --> Dequant --> Quant --> INFB
    end

    subgraph Runtime["2. Zero-Copy SNN Runtime (inferent-snn + inferent-llm)"]
        Mmap["Zero-Copy mmap (memmap2)\n4096B / 16KB page-aligned"]
        Tok["Embedded Tokenizer\n(GPT-2 Byte-BPE / SentencePiece + ChatML/Llama3/BitNet/Gemma/Phi3)"]
        Attn["Attention Block\nRMSNorm + Q/K/V BitLinear + RoPE (Normal/NeoX) + GQA KV Cache"]
        SNN["Event-Driven SNN FFN\nGate/Up BitLinear -> Activation -> LIF Membrane -> Sparse Spikes -> Down BitLinear"]
        Sampler["Sampler & Streaming UTF-8 Decoder\n(Temp, Top-K, Top-P, Min-P, Repeat Penalty)"]
        INFB --> Mmap --> Attn --> SNN --> Sampler
        Tok --> Attn
    end

    subgraph SIMD["3. Hardware Acceleration"]
        AVX2["x86_64 AVX2"]
        NEON["aarch64 NEON"]
        Scalar["Portable Scalar Fallback"]
    end
    SNN --> SIMD

    subgraph Surfaces["4. User & Platform Surfaces"]
        CLI["inferent CLI\n(chat, convert, doctor, bench, models, gui)"]
        Studio["Inferent Studio PWA\n(Brushed-Metal / Dark Graphite UI, Model Hub, Live SNN Telemetry)"]
        FFI["C-ABI FFI (14 symbols)\nlibinferent.so / libinferent.a"]
        Android["Googlebook OS / Android APK\n(JNI + Foreground Service + WebView)"]
        Sampler --> CLI
        Sampler --> Studio
        Runtime --> FFI --> Android
    end
```

---

## Workspace Crates

| Crate | Purpose |
| :--- | :--- |
| `inferent-core` | Shared types, `LlmArchitecture`, `RopeType`, `FfnActivation`, `QuantStats`, error & layout contracts |
| `inferent-memory` | Zero-copy `mmap`, `INF1` v1 reader/writer, GGUF v2/v3 parser, and 21 GGML dequantizers (including `I2_S`, `TQ1_0`, `TQ2_0`, `Q1_0`) |
| `inferent-snn` | `BitLinear` 1.58-bit ternary layers, `LIF` spiking neurons, temporal ring buffer, and `AVX2`/`NEON`/scalar SIMD kernels |
| `inferent-llm` | GGUF-to-`.infb` converter, transformer + SNN forward pass, KV cache, BPE/SentencePiece tokenizer, sampler |
| `inferent-ffi` | C-ABI (`14` exported symbols) static & shared libraries (`libinferent.a`, `libinferent.so`) |
| `inferent-studio` | Embedded HTTP/SSE server, Model Hub, Hugging Face resolver, resumable downloader, and PWA assets |
| `inferent-cli` | `inferent` binary (`convert`, `chat`, `run`, `bench`, `doctor`, `models`, `download`, `gui`) |
| `inferent-android` | JNI bridge for the Googlebook OS / Android universal APK |

---

## Quickstart

### Build & Test
```bash
cargo test --locked --workspace
cargo build --locked --workspace --release
```

### Convert & Chat
```bash
# Convert any supported GGUF model to 64B-aligned .infb
./target/release/inferent convert --out model.infb model.gguf

# Run interactive or single-prompt chat
./target/release/inferent chat model.infb --prompt "Hello! What is 2+2?" --max-tokens 64

# Launch Inferent Studio web UI (http://127.0.0.1:7860)
./target/release/inferent gui
```

### Platform Packaging
- **Chromebook / Linux**: see [README-CHROMEBOOK.md](README-CHROMEBOOK.md) and `./scripts/package_chromebook.sh`
- **Googlebook OS / Android**: see [README-GOOGLEBOOK.md](README-GOOGLEBOOK.md) and `./scripts/googlebook_build_apk.sh`

---

## Contributing

Because this project was vibecoded, there are rough edges. Pull requests, issues, and security/stability audits are warmly welcomed—whether it's hardening unsafe/FFI boundaries, adding tests, optimizing SIMD kernels, or improving UI ergonomics.

## License

Dual-licensed under `Apache-2.0 OR MIT`.
