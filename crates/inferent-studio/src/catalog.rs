//! Curated offline-embedded catalog of verified Apache-2.0 / MIT ungated GGUF models
//! sized specifically for ChromeOS Crostini Chromebooks (4 GiB – 16 GiB RAM).

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// Memory fit classification relative to detected host available RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RamFit {
    /// Easily fits in available RAM with comfortable headroom.
    Recommended,
    /// Fits, though close to available RAM or benefits from swap.
    Tight,
    /// Exceeds available RAM and may OOM on this Chromebook.
    TooLarge,
}

/// Curated GGUF model catalog entry embedded offline inside the `inferent` binary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CatalogEntry {
    /// Stable short identifier (used by CLI `inferent download <id>` and GUI).
    pub id: String,
    /// Human-readable display title.
    pub name: String,
    /// Parameter count label (e.g., `"135M"`, `"0.5B"`, `"2B"`).
    pub params: String,
    /// Architecture family (`llama`, `qwen2`, `qwen3`, `bitnet-b1.58`).
    pub architecture: String,
    /// Source GGUF quantization label.
    pub quantization: String,
    /// License identifier (`Apache-2.0`, `MIT`).
    pub license: String,
    /// Hugging Face repository (`owner/repo`).
    pub repo: String,
    /// Target GGUF filename inside the repository.
    pub filename: String,
    /// Direct HTTPS download URL.
    pub url: String,
    /// Alias of `url` for UI clients.
    pub download_url: String,
    /// Exact GGUF download size in bytes.
    pub size_bytes: u64,
    /// Alias of `size_bytes`.
    pub gguf_size_bytes: u64,
    /// Estimated converted 1.58-bit SNN `.infb` size in bytes.
    pub est_snn_size_bytes: u64,
    /// Recommended minimum system RAM in MiB for comfortable SNN chat.
    pub min_ram_mib: u64,
    /// Optional verified upstream Git LFS SHA-256 digest (lowercase hex).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Alias of `sha256`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_sha256: Option<String>,
    /// Concise Chromebook recommendation summary.
    pub description: String,
    /// Whether this model is highlighted for first-run Chromebook onboarding.
    pub recommended_starter: bool,
}

/// Evaluates whether a model fits on a host with `total_ram_bytes` and `avail_ram_bytes`.
pub fn evaluate_ram_fit(min_ram_mib: u64, total_ram_bytes: u64, avail_ram_bytes: u64) -> RamFit {
    let needed_bytes = min_ram_mib.saturating_mul(1024 * 1024);
    let effective_budget = avail_ram_bytes.max(total_ram_bytes / 2);
    if needed_bytes == 0 || effective_budget >= needed_bytes.saturating_mul(5) / 4 {
        RamFit::Recommended
    } else if total_ram_bytes >= needed_bytes {
        RamFit::Tight
    } else {
        RamFit::TooLarge
    }
}

#[allow(clippy::too_many_arguments)]
fn entry(
    id: &str,
    name: &str,
    params: &str,
    architecture: &str,
    quantization: &str,
    license: &str,
    repo: &str,
    filename: &str,
    url: &str,
    size_bytes: u64,
    est_snn_size_bytes: u64,
    min_ram_mib: u64,
    sha256: Option<&str>,
    description: &str,
    recommended_starter: bool,
) -> CatalogEntry {
    let sha = sha256.map(ToOwned::to_owned);
    CatalogEntry {
        id: id.into(),
        name: name.into(),
        params: params.into(),
        architecture: architecture.into(),
        quantization: quantization.into(),
        license: license.into(),
        repo: repo.into(),
        filename: filename.into(),
        url: url.into(),
        download_url: url.into(),
        size_bytes,
        gguf_size_bytes: size_bytes,
        est_snn_size_bytes,
        min_ram_mib,
        sha256: sha.clone(),
        expected_sha256: sha,
        description: description.into(),
        recommended_starter,
    }
}

/// Returns the curated catalog of verified ungated Chromebook-ready GGUF models.
pub fn curated_catalog() -> Vec<CatalogEntry> {
    vec![
        entry(
            "smollm2-135m-q8_0",
            "SmolLM2-135M Instruct",
            "135M",
            "llama",
            "Q8_0",
            "Apache-2.0",
            "bartowski/SmolLM2-135M-Instruct-GGUF",
            "SmolLM2-135M-Instruct-Q8_0.gguf",
            "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf",
            144_811_360,
            58_000_000,
            512,
            Some("5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83"),
            "Ultra-fast starter chat model for any Googlebook; converts to ~58 MB 1.58-bit SNN.",
            true,
        ),
        entry(
            "smollm2-360m-q8_0",
            "SmolLM2-360M Instruct (Q8_0)",
            "360M",
            "llama",
            "Q8_0",
            "Apache-2.0",
            "bartowski/SmolLM2-360M-Instruct-GGUF",
            "SmolLM2-360M-Instruct-Q8_0.gguf",
            "https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q8_0.gguf",
            386_405_280,
            145_000_000,
            1024,
            Some("c004ac34cce45e03e4452bca472535bc371fcb0d07ae560bba2c57ce4a284b7b"),
            "High-fidelity 360M starter model for Googlebook OS with ChatML.",
            true,
        ),
        entry(
            "smollm2-360m-q4_k_m",
            "SmolLM2-360M Instruct (Q4_K_M)",
            "360M",
            "llama",
            "Q4_K_M",
            "Apache-2.0",
            "bartowski/SmolLM2-360M-Instruct-GGUF",
            "SmolLM2-360M-Instruct-Q4_K_M.gguf",
            "https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q4_K_M.gguf",
            270_590_880,
            135_000_000,
            1024,
            Some("2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2"),
            "Compact download 360M model with balanced quality and speed.",
            false,
        ),
        entry(
            "qwen2.5-0.5b-q4_0",
            "Qwen2.5-0.5B Instruct",
            "0.5B",
            "qwen2",
            "Q4_0",
            "Apache-2.0",
            "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
            "qwen2.5-0.5b-instruct-q4_0.gguf",
            "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf",
            428_730_208,
            210_000_000,
            1536,
            Some("7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed"),
            "Strong multilingual and reasoning assistant (NeoX RoPE + QKV biases).",
            false,
        ),
        entry(
            "qwen2.5-coder-0.5b-q8_0",
            "Qwen2.5-Coder-0.5B Instruct",
            "0.5B",
            "qwen2",
            "Q8_0",
            "Apache-2.0",
            "Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF",
            "qwen2.5-coder-0.5b-instruct-q8_0.gguf",
            "https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-0.5b-instruct-q8_0.gguf",
            675_710_848,
            215_000_000,
            1536,
            Some("e1a77721fa97d412f121878223eec81fb4ae6f271e18f922d746711f67b344d1"),
            "Code-focused 0.5B assistant for offline coding help on Googlebook OS.",
            false,
        ),
        entry(
            "qwen3-0.6b-q8_0",
            "Qwen3-0.6B",
            "0.6B",
            "qwen3",
            "Q8_0",
            "Apache-2.0",
            "Qwen/Qwen3-0.6B-GGUF",
            "Qwen3-0.6B-Q8_0.gguf",
            "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf",
            639_446_688,
            255_000_000,
            2048,
            Some("9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
            "Qwen3 architecture with explicit head_dim and per-head QK-Norm.",
            false,
        ),
        entry(
            "tinyllama-1.1b-q4_0",
            "TinyLlama-1.1B Chat v1.0",
            "1.1B",
            "llama",
            "Q4_0",
            "Apache-2.0",
            "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
            "tinyllama-1.1b-chat-v1.0.Q4_0.gguf",
            "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_0.gguf",
            637_699_456,
            340_000_000,
            2560,
            Some("da3087fb14aede55fde6eb81a0e55e886810e43509ec82ecdc7aa5d62a03b556"),
            "1.1B Llama chat model with SentencePiece tokenizer and Zephyr template.",
            false,
        ),
        entry(
            "stories-15m-q8_0",
            "Stories-15M (Q8_0)",
            "15M",
            "llama",
            "Q8_0",
            "MIT",
            "ggml-org/models",
            "stories15M-q8_0.gguf",
            "https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories15M-q8_0.gguf",
            26_671_328,
            9_000_000,
            256,
            Some("2eda49203f2f044f3dddf29a7dd7cc861ef5a0340f518a19613d73ba6d9c06b6"),
            "15M storytelling checkpoint for instant verified download and smoke tests.",
            false,
        ),
        entry(
            "tinystories-656k-q8_0",
            "TinyStories-656K Micro (Q8_0)",
            "656K",
            "llama",
            "Q8_0",
            "MIT",
            "ggml-org/models",
            "stories260K.gguf",
            "https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf",
            1_185_376,
            900_000,
            128,
            Some("270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d"),
            "Sub-2 MB miniature Llama checkpoint for instant smoke tests.",
            false,
        ),
        entry(
            "bitnet-b1.58-2b-4t",
            "BitNet-b1.58-2B-4T (Native 1.58-Bit)",
            "2B",
            "bitnet-b1.58",
            "I2_S",
            "MIT",
            "microsoft/BitNet-b1.58-2B-4T-gguf",
            "ggml-model-i2_s.gguf",
            "https://huggingface.co/microsoft/BitNet-b1.58-2B-4T-gguf/resolve/main/ggml-model-i2_s.gguf",
            1_187_801_280,
            690_000_000,
            4096,
            Some("4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162"),
            "Microsoft native 1.58-bit ternary BitNet LLM with SubLN and ReLU^2; ideal for 16 GB+ Googlebooks.",
            false,
        ),
    ]
}

/// Looks up a curated catalog entry by exact `id`.
pub fn find_catalog_entry(id: &str) -> Option<CatalogEntry> {
    curated_catalog().into_iter().find(|e| e.id == id)
}
