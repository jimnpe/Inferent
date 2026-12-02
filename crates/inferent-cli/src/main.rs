//! CLI runner, hardware diagnostics (`doctor`), model catalog/downloader,
//! GGUF → 1.58-bit SNN `.infb` converter, spiking chat REPL/single-turn runner,
//! benchmark harness, and embedded Chromebook Studio PWA server (`gui`/`serve`).

use core::ffi::CStr;
use std::fs::File;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use inferent::{inferent_version, InferentEngine};
use inferent_core::{
    ChatMessage, ConvertOptions, ExecutionMetrics, GenerationConfig, InferentError, LifConfig,
    LlmArchitecture, Result, SnnExecutionMode, TensorShape, TensorSliceView, TernaryWeight,
    CACHE_LINE_SIZE,
};
use inferent_llm::{
    convert_gguf_to_infb, generate_micro_llm_gguf, MicroLlmConfig, SnnLlmModel,
};
use inferent_memory::{
    page_size, write_synthetic_gguf, GgmlType, GgufTensorSpec, InfbModelConfig, InfbTensorInput,
    InfbWriter, MappedWeights, SyntheticGgufConfig,
};
use inferent_snn::encode_input_spikes;
use inferent_studio::store::default_data_dir;
use inferent_studio::{
    collect_system_info, curated_catalog, download_file_with_resume, find_catalog_entry,
    DownloadOptions, ModelStore, StudioConfig, StudioServer,
};
use serde_json::json;

#[derive(Debug, Parser)]
#[command(
    name = "inferent",
    version,
    about = "Inferent Engine: zero-copy, event-driven 1.58-bit SNN LLM runtime & Chromebook Studio"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum WeightFormat {
    /// Inferent custom 64-byte / page-aligned binary format (`.infb`, magic `INF1`).
    Infb,
    /// Synthetic GGUF v3 archive carrying native 1.58-bit ternary tensors.
    Gguf,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliSnnMode {
    Hybrid,
    Strict,
}

impl From<CliSnnMode> for SnnExecutionMode {
    fn from(value: CliSnnMode) -> Self {
        match value {
            CliSnnMode::Hybrid => Self::Hybrid,
            CliSnnMode::Strict => Self::Strict,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliArch {
    Llama,
    Qwen2,
    Qwen3,
    Bitnet,
}

impl From<CliArch> for LlmArchitecture {
    fn from(value: CliArch) -> Self {
        match value {
            CliArch::Llama => Self::Llama,
            CliArch::Qwen2 => Self::Qwen2,
            CliArch::Qwen3 => Self::Qwen3,
            CliArch::Bitnet => Self::BitNetB1_58,
        }
    }
}

#[derive(Debug, Subcommand)]
enum ModelsAction {
    /// Show the curated offline Chromebook-ready GGUF catalog with RAM fit badges.
    Catalog {
        #[arg(long, default_value_t = false)]
        json: bool,
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },
    /// List local downloaded `.gguf` and converted `.infb` models.
    List {
        #[arg(long, default_value_t = false)]
        json: bool,
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },
    /// Delete a local `.gguf` or `.infb` model safely from the models directory.
    Rm {
        /// Model filename ID inside `models_dir`.
        id: String,
        #[arg(long, default_value_t = false)]
        json: bool,
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Print runtime capabilities, cache/page alignment, FFI ABI version, and active SIMD backend.
    Info,

    /// Generate a deterministic, aligned 1.58-bit ternary weight archive (`.infb` or `.gguf`).
    InitWeights {
        /// Output file path.
        #[arg(short, long)]
        out: PathBuf,
        /// Number of stacked BitLinear + LIF layers.
        #[arg(short, long, default_value_t = 4)]
        layers: usize,
        /// Hidden dimension (square `[dim, dim]` per layer).
        #[arg(short, long, default_value_t = 256)]
        dim: usize,
        /// Archive format (`infb` or `gguf`).
        #[arg(short, long, value_enum, default_value_t = WeightFormat::Infb)]
        format: WeightFormat,
        /// Deterministic PRNG seed for ternary weight synthesis.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Align data section start to 4096-byte page boundary (`.infb` only).
        #[arg(long, default_value_t = true)]
        page_aligned: bool,
    },

    /// Zero-copy mmap a weight archive and audit header metadata, bounds, and 64-byte alignment.
    Inspect {
        /// Path to `.infb` or `.gguf` weight archive.
        weights: PathBuf,
        /// Enforce strict 64-byte cache-line alignment on base and every tensor.
        #[arg(long, default_value_t = false)]
        strict: bool,
    },

    /// Execute an event-driven SNN + BitLinear 1.58-bit forward sequence over mapped weights.
    Run {
        /// Path to `.infb` or `.gguf` weight archive.
        weights: PathBuf,
        /// Number of discrete temporal steps to execute.
        #[arg(short, long, default_value_t = 8)]
        steps: usize,
        /// Temporal ring buffer window size (minimal KV-cache footprint).
        #[arg(long, default_value_t = 16)]
        temporal_window: usize,
        /// Enforce strict 64-byte cache-line alignment when mapping weights.
        #[arg(long, default_value_t = false)]
        strict: bool,
        /// Encode input activations into sparse spikes prior to Layer 0.
        #[arg(long, default_value_t = false)]
        sparse_input: bool,
        /// Spike encoding threshold when `--sparse-input` is active.
        #[arg(long, default_value_t = 0.75)]
        input_threshold: f32,
    },

    /// Benchmark zero-copy event-driven throughput and synaptic sparsity skipping.
    Bench {
        /// Path to `.infb` or `.gguf` weight archive.
        weights: PathBuf,
        /// Measured steps.
        #[arg(short, long, default_value_t = 200)]
        steps: usize,
        /// Warmup steps excluded from timing.
        #[arg(long, default_value_t = 20)]
        warmup: usize,
        /// Enforce strict 64-byte cache-line alignment when mapping weights.
        #[arg(long, default_value_t = false)]
        strict: bool,
    },

    /// Inspect Chromebook/Linux hardware, Crostini detection, SIMD ISA, RAM, disk, and model fit.
    Doctor {
        #[arg(long, default_value_t = false)]
        json: bool,
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },

    /// Manage curated catalog and local downloaded/converted models.
    Models {
        #[command(subcommand)]
        action: ModelsAction,
    },

    /// Download a GGUF model by curated catalog ID or direct HTTPS URL (with HTTP 206 resume & SHA-256).
    Download {
        /// Catalog ID (e.g. `smollm2-135m-q8_0`) or direct `https://.../*.gguf` URL.
        source: String,
        /// Destination models directory (defaults to `~/.local/share/inferent/models`).
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Optional override output filename (must end with `.gguf`).
        #[arg(long)]
        filename: Option<String>,
        /// Optional expected lowercase hex SHA-256 digest for verification.
        #[arg(long)]
        sha256: Option<String>,
        /// Automatically convert downloaded `.gguf` into a 1.58-bit SNN `.infb` archive.
        #[arg(long, default_value_t = false)]
        convert: bool,
        /// Emit machine-readable JSON result.
        #[arg(long, default_value_t = false)]
        json: bool,
    },

    /// Generate an offline synthetic miniature GGUF v3 LLM for instant zero-network verification.
    InitLlm {
        /// Output `.gguf` path.
        #[arg(short, long)]
        out: PathBuf,
        /// Model name stored in `general.name`.
        #[arg(long, default_value = "Inferent-Micro-SNN")]
        name: String,
        /// Transformer layer count.
        #[arg(short, long, default_value_t = 2)]
        layers: usize,
        /// Hidden dimension (must be divisible by 8).
        #[arg(short, long, default_value_t = 128)]
        dim: usize,
        /// Vocabulary size (`>= 260`).
        #[arg(long, default_value_t = 512)]
        vocab: usize,
        /// Transformer architecture variant.
        #[arg(long, value_enum, default_value_t = CliArch::Llama)]
        arch: CliArch,
        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Emit machine-readable JSON summary.
        #[arg(long, default_value_t = false)]
        json: bool,
    },

    /// Convert any supported GGUF v2/v3 LLM into a strictly 64B/4096B aligned 1.58-bit SNN `.infb`.
    Convert {
        /// Input `.gguf` path.
        input: PathBuf,
        /// Output `.infb` path.
        #[arg(short, long)]
        out: PathBuf,
        /// Default LIF decay `beta` in `(0.0, 1.0]`.
        #[arg(long, default_value_t = 0.85)]
        lif_beta: f32,
        /// Default LIF firing threshold `V_th` (`> 0.0`).
        #[arg(long, default_value_t = 0.5)]
        lif_threshold: f32,
        /// Quantize `token_embd.weight` to 1.58-bit ternary instead of `F16`.
        #[arg(long, default_value_t = false)]
        quantize_embeddings: bool,
        /// Quantize untied `output.weight` LM head to 1.58-bit ternary instead of `F16`.
        #[arg(long, default_value_t = false)]
        quantize_lm_head: bool,
        /// Balanced-ternary residual planes (`1..=6`; omit for Auto: 5-plane HD for dense GGUFs, 1-plane for native ternary).
        #[arg(long, value_parser = clap::value_parser!(u8).range(1..=6))]
        ternary_planes: Option<u8>,
        /// Emit machine-readable JSON [`ConversionReport`].
        #[arg(long, default_value_t = false)]
        json: bool,
    },

    /// Chat with a converted 1.58-bit SNN `.infb` model (single prompt or interactive REPL).
    Chat {
        /// Path to converted `.infb` SNN model.
        model: PathBuf,
        /// Optional system prompt.
        #[arg(long)]
        system: Option<String>,
        /// Single prompt for non-interactive execution (omit for interactive REPL).
        #[arg(short, long)]
        prompt: Option<String>,
        /// Sampling temperature (`0.0` = deterministic greedy).
        #[arg(long, default_value_t = 0.7)]
        temp: f32,
        /// Nucleus sampling top-p in `(0.0, 1.0]`.
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,
        /// Top-k cutoff (`0` = disabled).
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        /// Repetition penalty (`>= 1.0`).
        #[arg(long, default_value_t = 1.1)]
        repeat_penalty: f32,
        /// Maximum generated tokens.
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// SNN execution mode (`hybrid` or `strict`).
        #[arg(long, value_enum, default_value_t = CliSnnMode::Hybrid)]
        snn_mode: CliSnnMode,
        /// LIF decay `beta`.
        #[arg(long, default_value_t = 0.85)]
        lif_beta: f32,
        /// LIF firing threshold `V_th`.
        #[arg(long, default_value_t = 0.2)]
        lif_threshold: f32,
        /// LIF integration timesteps per token.
        #[arg(long, default_value_t = 1)]
        timesteps: usize,
        /// Emit machine-readable JSON output + telemetry.
        #[arg(long, default_value_t = false)]
        json: bool,
    },

    /// Launch the embedded ChatGPT-style Inferent Chromebook Studio PWA server (`http://127.0.0.1:7860`).
    #[command(alias = "serve")]
    Gui {
        /// Bind interface (defaults to localhost `127.0.0.1`).
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Listen port.
        #[arg(short, long, default_value_t = 7860)]
        port: u16,
        /// Models directory (`~/.local/share/inferent/models` by default).
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Studio data directory (`~/.local/share/inferent` by default).
        #[arg(long)]
        data_dir: Option<PathBuf>,
        /// Do not auto-open the system browser (`garcon-url-handler` / `xdg-open`).
        #[arg(long, default_value_t = false)]
        no_open: bool,
    },
}

/// Simple deterministic SplitMix64 generator.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_ternary(&mut self) -> TernaryWeight {
        match self.next_u64() & 0b11 {
            0 | 1 => TernaryWeight::Zero,
            2 => TernaryWeight::PosOne,
            _ => TernaryWeight::NegOne,
        }
    }
}

fn resolve_models_dir(override_dir: Option<PathBuf>) -> PathBuf {
    override_dir.unwrap_or_else(|| default_data_dir().join("models"))
}

fn synthesize_weights(
    out: &Path,
    layers: usize,
    dim: usize,
    format: WeightFormat,
    seed: u64,
    page_aligned: bool,
) -> Result<usize> {
    let mut rng = SplitMix64(seed);
    let scale = 1.0 / (dim as f32).sqrt().max(1.0);

    match format {
        WeightFormat::Infb => {
            let mut writer = InfbWriter::new(InfbModelConfig {
                hidden_dim: dim as u32,
                layer_count: layers as u32,
                lif_beta: 0.85,
                lif_threshold: 0.5,
                cache_aligned_rows: true,
                page_aligned_data: page_aligned,
            });

            for l in 0..layers {
                let mut weights = Vec::with_capacity(dim * dim);
                for _ in 0..(dim * dim) {
                    weights.push(rng.next_ternary());
                }
                let tensor = InfbTensorInput::from_ternary_weights(
                    format!("layers.{l}.bitlinear.weight"),
                    dim,
                    dim,
                    &weights,
                    scale,
                    true,
                )?;
                writer.add_tensor(tensor)?;
            }

            writer.write_to_path(out)
        }
        WeightFormat::Gguf => {
            let shape = TensorShape::matrix(dim, dim)?;
            let mut packed_layers = Vec::with_capacity(layers);
            let mut names = Vec::with_capacity(layers);

            for l in 0..layers {
                let mut row_bytes = Vec::new();
                for _r in 0..dim {
                    let mut row = Vec::with_capacity(dim);
                    for _c in 0..dim {
                        row.push(rng.next_ternary());
                    }
                    row_bytes.extend_from_slice(&inferent_snn::pack_ternary_row(&row));
                }
                names.push(format!("layers.{l}.bitlinear.weight"));
                packed_layers.push(row_bytes);
            }

            let specs: Vec<GgufTensorSpec<'_>> = names
                .iter()
                .zip(packed_layers.iter())
                .map(|(name, data)| GgufTensorSpec {
                    name: name.as_str(),
                    ggml_type: GgmlType::InferentBit1_58,
                    shape,
                    data: data.as_slice(),
                })
                .collect();

            let cfg = SyntheticGgufConfig {
                version: inferent_memory::GGUF_VERSION_3,
                alignment: Some(CACHE_LINE_SIZE as u32),
                architecture: "bitnet",
                hidden_dim: Some(dim as u32),
                layer_count: Some(layers as u32),
                extra_metadata: Vec::new(),
            };
            let bytes = write_synthetic_gguf(&cfg, &specs)?;
            let mut file = File::create(out)?;
            file.write_all(&bytes)?;
            file.flush()?;
            Ok(bytes.len())
        }
    }
}

fn try_open_browser(url: &str) {
    // Prefer ChromeOS Crostini's `garcon-url-handler`, falling back to `xdg-open`.
    for cmd in ["garcon-url-handler", "xdg-open"] {
        if std::process::Command::new(cmd).arg(url).spawn().is_ok() {
            return;
        }
    }
}

fn run_cli(cli: Cli) -> Result<()> {
    match cli.command {
        Commands::Info => {
            // SAFETY: `inferent_version()` returns a static NUL-terminated UTF-8 string.
            let ffi_ver = unsafe { CStr::from_ptr(inferent_version()) }
                .to_str()
                .unwrap_or("unknown");
            println!(
                "Inferent Engine v{} (FFI ABI v{ffi_ver})",
                env!("CARGO_PKG_VERSION")
            );
            println!(
                "Active SIMD backend : {}",
                inferent_snn::active_simd_backend().as_str()
            );
            println!("Cache line alignment: {} bytes", CACHE_LINE_SIZE);
            println!("OS page size        : {} bytes", page_size());
            println!("BitLinear packing   : 1.58-bit ternary {{-1, 0, +1}} (4 weights/byte)");
        }
        Commands::InitWeights {
            out,
            layers,
            dim,
            format,
            seed,
            page_aligned,
        } => {
            let written = synthesize_weights(&out, layers, dim, format, seed, page_aligned)?;
            println!(
                "Synthesized {:?} 1.58-bit weights -> {} ({} layers x [{}x{}], {} bytes)",
                format,
                out.display(),
                layers,
                dim,
                dim,
                written
            );
        }
        Commands::Inspect { weights, strict } => {
            let mapped = if strict {
                MappedWeights::open_strict(&weights)?
            } else {
                MappedWeights::open(&weights)?
            };
            let meta = mapped.metadata();
            let report = mapped.alignment_report();

            println!("Archive       : {}", weights.display());
            println!("Format        : {} v{}", meta.format, meta.version);
            println!(
                "File Size     : {} bytes (zero-copy mmap)",
                meta.file_size_bytes
            );
            println!(
                "Model         : hidden_dim={}, layers={}, lif_beta={:.3}, lif_v_th={:.3}",
                meta.hidden_dim, meta.layer_count, meta.lif_beta, meta.lif_threshold
            );
            println!(
                "Alignment     : base_64B={}, base_page={}, all_tensors_64B={}, all_rows_64B={}, page_size={}",
                report.base_cache_aligned,
                report.base_page_aligned,
                report.all_cache_aligned(),
                report.all_rows_cache_aligned(),
                report.os_page_size
            );
            println!("Tensors ({}):", meta.tensor_count);
            for desc in mapped.descriptors() {
                let slice = mapped.tensor(&desc.name)?;
                println!(
                    "  - {:<32} dtype={:<8} shape={:?} offset={:#x} stride={}B scale={:.4} aligned64={}",
                    desc.name,
                    desc.dtype.name(),
                    desc.shape.dims(),
                    desc.data_offset,
                    desc.row_stride_bytes,
                    desc.scale,
                    slice.is_cache_aligned()
                );
            }
        }
        Commands::Run {
            weights,
            steps,
            temporal_window,
            strict,
            sparse_input,
            input_threshold,
        } => {
            let mut engine = InferentEngine::open(&weights, strict, temporal_window)?;
            let in_dim = engine.input_dim();
            let out_dim = engine.output_dim();
            let mut input = vec![0.0f32; in_dim];
            let mut output = vec![0.0f32; out_dim];
            let mut input_spikes = Vec::with_capacity(in_dim);
            let mut total_metrics = ExecutionMetrics::default();

            println!(
                "Running Inferent Engine: layers={}, in={}, out={}, simd={}, cache_aligned={}",
                engine.layer_count(),
                in_dim,
                out_dim,
                engine.active_backend().as_str(),
                engine.is_cache_aligned()
            );

            for t in 0..steps {
                for (i, slot) in input.iter_mut().enumerate() {
                    let phase = ((t * 17 + i * 31) % 360) as f32 * core::f32::consts::PI / 180.0;
                    let val = phase.sin();
                    *slot = if val.abs() > 0.65 { val } else { 0.0 };
                }

                let metrics = if sparse_input {
                    encode_input_spikes(&input, input_threshold, t as u32, &mut input_spikes)?;
                    engine.step_spikes_into(&input_spikes, &mut output)?
                } else {
                    engine.step_into(&input, &mut output)?
                };

                total_metrics.total_synapses += metrics.total_synapses;
                total_metrics.active_spikes += metrics.active_spikes;
                total_metrics.skipped_zero_ops += metrics.skipped_zero_ops;
                total_metrics.ternary_add_subs += metrics.ternary_add_subs;

                let l2: f32 = output.iter().map(|v| v * v).sum::<f32>().sqrt();
                println!(
                    "  step {:>3}: spikes_out={:<4} active_total={:<5} skipped={:<8} sparsity={:>5.1}% out_l2={:.4}",
                    t,
                    engine.last_emitted_spikes().len(),
                    metrics.active_spikes,
                    metrics.skipped_zero_ops,
                    metrics.sparsity_ratio() * 100.0,
                    l2
                );
            }

            println!(
                "Summary: {} steps | total_synapses={} | skipped_zero_ops={} ({:.2}% sparsity) | temporal_ring_bytes={}",
                steps,
                total_metrics.total_synapses,
                total_metrics.skipped_zero_ops,
                total_metrics.sparsity_ratio() * 100.0,
                engine.temporal_buffer().memory_footprint_bytes()
            );
        }
        Commands::Bench {
            weights,
            steps,
            warmup,
            strict,
        } => {
            let mut engine = InferentEngine::open(&weights, strict, 16)?;
            let in_dim = engine.input_dim();
            let out_dim = engine.output_dim();
            let input: Vec<f32> = (0..in_dim)
                .map(|i| {
                    if i % 4 == 0 {
                        1.0
                    } else if i % 7 == 0 {
                        -1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            let mut output = vec![0.0f32; out_dim];

            for _ in 0..warmup {
                let _ = engine.step_into(&input, &mut output)?;
            }
            engine.reset();

            let mut total_synapses = 0u64;
            let mut total_skipped = 0u64;
            let mut total_add_subs = 0u64;

            let start = Instant::now();
            for _ in 0..steps {
                let m = engine.step_into(&input, &mut output)?;
                total_synapses += m.total_synapses;
                total_skipped += m.skipped_zero_ops;
                total_add_subs += m.ternary_add_subs;
            }
            let elapsed = start.elapsed();
            let secs = elapsed.as_secs_f64().max(1e-9);

            println!(
                "Benchmark ({} steps, {} warmup) | simd={} | layers={} | dim={}",
                steps,
                warmup,
                engine.active_backend().as_str(),
                engine.layer_count(),
                out_dim
            );
            println!("  Elapsed             : {:.3} ms", secs * 1000.0);
            println!(
                "  Throughput          : {:.1} steps/sec",
                (steps as f64) / secs
            );
            println!(
                "  Effective Synapses  : {:.2} M ops/sec (skip ratio {:.2}%)",
                (total_synapses as f64) / (secs * 1e6),
                if total_synapses > 0 {
                    (total_skipped as f64) * 100.0 / (total_synapses as f64)
                } else {
                    0.0
                }
            );
            println!("  Ternary Add/Subs    : {}", total_add_subs);
        }
        Commands::Doctor { json: as_json, models_dir } => {
            let mdir = resolve_models_dir(models_dir);
            let info = collect_system_info(&mdir);
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&info).unwrap_or_else(|_| "{}".into())
                );
            } else {
                println!("Inferent Doctor — Chromebook / Linux Diagnostics");
                println!("  Version      : {}", info.version);
                println!("  Architecture : {} ({})", info.arch, info.os);
                println!("  Crostini     : {}", info.crostini_detected);
                println!("  CPU Cores    : {}", info.cpu_cores);
                println!("  SIMD ISA     : {}", info.simd_backend);
                println!(
                    "  Alignment    : {}B cache line / {}B page",
                    info.cache_line_bytes, info.page_size_bytes
                );
                println!(
                    "  RAM          : {:.2} GiB total / {:.2} GiB available (swap {:.2} GiB)",
                    (info.total_ram_bytes as f64) / 1_073_741_824.0,
                    (info.avail_ram_bytes as f64) / 1_073_741_824.0,
                    (info.swap_total_bytes as f64) / 1_073_741_824.0
                );
                println!(
                    "  Free Disk    : {:.2} GiB ({})",
                    (info.free_disk_bytes as f64) / 1_073_741_824.0,
                    info.models_dir
                );
                println!("  Catalog Fit  :");
                for (id, fit) in &info.model_fit_map {
                    println!("    - {:<26} {:?}", id, fit);
                }
            }
        }
        Commands::Models { action } => match action {
            ModelsAction::Catalog {
                json: as_json,
                models_dir,
            } => {
                let mdir = resolve_models_dir(models_dir);
                let sys = collect_system_info(&mdir);
                let catalog = curated_catalog();
                if as_json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&json!({
                            "catalog": catalog,
                            "model_fit_map": sys.model_fit_map
                        }))
                        .unwrap_or_else(|_| "{}".into())
                    );
                } else {
                    println!("Curated Chromebook-Ready GGUF Catalog ({} models):", catalog.len());
                    for entry in &catalog {
                        let fit = sys.model_fit_map.get(&entry.id);
                        println!(
                            "  - {:<24} {:<6} {:<7} {:<10} GGUF ~{}MB -> SNN ~{}MB | Fit: {:?}",
                            entry.id,
                            entry.params,
                            entry.quantization,
                            entry.license,
                            entry.gguf_size_bytes / 1_000_000,
                            entry.est_snn_size_bytes / 1_000_000,
                            fit
                        );
                    }
                }
            }
            ModelsAction::List {
                json: as_json,
                models_dir,
            } => {
                let store = ModelStore::new(resolve_models_dir(models_dir))?;
                let inv = store.list_inventory(None)?;
                if as_json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&inv).unwrap_or_else(|_| "{}".into())
                    );
                } else {
                    println!(
                        "Local Models in {} ({} files, {} bytes used):",
                        inv.models_dir,
                        inv.models.len(),
                        inv.used_bytes
                    );
                    for m in &inv.models {
                        println!(
                            "  - {:<36} {:?} {:>10} bytes aligned64={} [{}]",
                            m.id, m.format, m.size_bytes, m.cache_aligned, m.integrity_status
                        );
                    }
                }
            }
            ModelsAction::Rm {
                id,
                json: as_json,
                models_dir,
            } => {
                let store = ModelStore::new(resolve_models_dir(models_dir))?;
                store.delete_model(&id)?;
                if as_json {
                    println!("{}", json!({ "deleted": id }));
                } else {
                    println!("Deleted model '{id}'");
                }
            }
        },
        Commands::Download {
            source,
            out_dir,
            filename,
            sha256,
            convert,
            json: as_json,
        } => {
            let dest_dir = resolve_models_dir(out_dir);
            let (url, fname, expected_sha) = if let Some(entry) = find_catalog_entry(&source) {
                let default_fname = entry
                    .filename
                    .rsplit('/')
                    .next()
                    .unwrap_or(&entry.filename)
                    .to_owned();
                (
                    entry.download_url,
                    filename.unwrap_or(default_fname),
                    sha256.or(entry.expected_sha256),
                )
            } else {
                let default_fname = source
                    .split('?')
                    .next()
                    .unwrap_or(&source)
                    .rsplit('/')
                    .next()
                    .unwrap_or("model.gguf")
                    .to_owned();
                (source, filename.unwrap_or(default_fname), sha256)
            };

            let cancel = AtomicBool::new(false);
            let dl = download_file_with_resume(
                &DownloadOptions {
                    url,
                    dest_dir: dest_dir.clone(),
                    filename: fname,
                    expected_sha256: expected_sha,
                    allow_loopback_override: None,
                },
                &cancel,
                |p| {
                    if !as_json {
                        eprint!(
                            "\rDownloading: {:.1}% ({} bytes, {:.1} MB/s)   ",
                            p.fraction * 100.0,
                            p.bytes_downloaded,
                            p.speed_bps / 1_000_000.0
                        );
                    }
                },
            )?;
            if !as_json {
                eprintln!();
            }

            let mut conversion_report = None;
            let mut infb_path_opt = None;
            if convert {
                let out_name = format!(
                    "{}.infb",
                    dl.filename
                        .trim_end_matches(".gguf")
                        .trim_end_matches(".GGUF")
                );
                let out_path = dest_dir.join(&out_name);
                let report = convert_gguf_to_infb(
                    &dl.path,
                    &out_path,
                    &ConvertOptions::default(),
                    &cancel,
                    |p| {
                        if !as_json {
                            eprint!(
                                "\rConverting tensor {}/{} ({:.1}%): {:<36}",
                                p.tensor_index + 1,
                                p.total_tensors,
                                p.fraction * 100.0,
                                p.tensor_name
                            );
                        }
                    },
                )?;
                if !as_json {
                    eprintln!();
                }
                conversion_report = Some(report);
                infb_path_opt = Some(out_path);
            }

            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "download": dl,
                        "converted_path": infb_path_opt,
                        "conversion": conversion_report
                    }))
                    .unwrap_or_else(|_| "{}".into())
                );
            } else {
                println!(
                    "Downloaded {} ({} bytes, SHA-256: {}, {})",
                    dl.path.display(),
                    dl.bytes,
                    dl.sha256,
                    dl.integrity_status
                );
                if let Some(ref p) = infb_path_opt {
                    println!("Converted to 1.58-bit SNN: {}", p.display());
                }
            }
        }
        Commands::InitLlm {
            out,
            name,
            layers,
            dim,
            vocab,
            arch,
            seed,
            json: as_json,
        } => {
            let cfg = MicroLlmConfig {
                name,
                architecture: arch.into(),
                num_layers: layers,
                hidden_dim: dim,
                intermediate_dim: dim * 2,
                num_heads: 4,
                num_kv_heads: 2,
                vocab_size: vocab,
                context_length: 256,
                tied_embeddings: true,
                seed,
            };
            let summary = generate_micro_llm_gguf(&out, &cfg)?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&summary).unwrap_or_else(|_| "{}".into())
                );
            } else {
                println!(
                    "Synthesized offline micro-LLM GGUF -> {} ({} layers, dim={}, vocab={}, {} bytes, synthetic_micro_model=true)",
                    summary.path.display(),
                    summary.num_layers,
                    summary.hidden_dim,
                    summary.vocab_size,
                    summary.file_bytes
                );
            }
        }
        Commands::Convert {
            input,
            out,
            lif_beta,
            lif_threshold,
            quantize_embeddings,
            quantize_lm_head,
            ternary_planes,
            json: as_json,
        } => {
            let opts = ConvertOptions {
                lif_beta,
                lif_threshold,
                quantize_embeddings,
                quantize_lm_head,
                per_row_scales: true,
                page_aligned_data: true,
                ternary_planes,
            };
            let cancel = AtomicBool::new(false);
            let report = convert_gguf_to_infb(&input, &out, &opts, &cancel, |p| {
                if !as_json {
                    eprint!(
                        "\rConverting {}/{} ({:.1}%): {:<36}",
                        p.tensor_index + 1,
                        p.total_tensors,
                        p.fraction * 100.0,
                        p.tensor_name
                    );
                }
            })?;
            if !as_json {
                eprintln!();
            }
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".into())
                );
            } else {
                println!(
                    "Converted {} -> {}",
                    input.display(),
                    out.display()
                );
                println!(
                    "  Size        : {} -> {} bytes ({:.2}x compression)",
                    report.source_bytes, report.output_bytes, report.compression_ratio
                );
                println!(
                    "  Ternary     : -1={} | 0={} | +1={} ({:.2}% sparsity)",
                    report.neg_one,
                    report.zero,
                    report.pos_one,
                    report.weight_sparsity * 100.0
                );
                println!(
                    "  Quality     : RMSE={:.5} | Cosine={:.4} | SNR={}",
                    report.rmse,
                    report.mean_cosine_similarity,
                    report
                        .mean_snr_db
                        .map(|v| format!("{v:.2} dB"))
                        .unwrap_or_else(|| "N/A".into())
                );
            }
        }
        Commands::Chat {
            model: model_path,
            system,
            prompt,
            temp,
            top_p,
            top_k,
            repeat_penalty,
            max_tokens,
            seed,
            snn_mode,
            lif_beta,
            lif_threshold,
            timesteps,
            json: as_json,
        } => {
            let model = SnnLlmModel::open(&model_path)?;
            let lif = LifConfig {
                beta: lif_beta,
                base_threshold: lif_threshold,
                ..LifConfig::default()
            };
            let mode: SnnExecutionMode = snn_mode.into();
            let gen_cfg = GenerationConfig {
                temperature: temp,
                top_p,
                top_k,
                repeat_penalty,
                max_tokens,
                seed,
                snn_mode: mode,
                lif,
                timesteps,
                ..GenerationConfig::default()
            };
            gen_cfg.validate()?;

            let ctx = model.arch().context_length.min(2048);
            let mut session = model.new_session(ctx, lif, mode)?;
            let cancel = AtomicBool::new(false);

            if let Some(user_prompt) = prompt {
                let mut reply = String::new();
                let mut token_ids = Vec::new();
                let metrics = session.generate_chat(
                    &[ChatMessage::user(user_prompt)],
                    system.as_deref(),
                    &gen_cfg,
                    &cancel,
                    |ev| {
                        token_ids.push(ev.token_id);
                        reply.push_str(&ev.text);
                        if !as_json {
                            print!("{}", ev.text);
                            let _ = io::stdout().flush();
                        }
                        true
                    },
                )?;
                if as_json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&json!({
                            "text": reply,
                            "token_ids": token_ids,
                            "prompt_tokens": metrics.prompt_tokens,
                            "generated_tokens": metrics.generated_tokens,
                            "finish_reason": metrics.finish_reason,
                            "telemetry": {
                                "ttft_ms": metrics.ttft_ms,
                                "prefill_tok_s": metrics.prefill_tok_s,
                                "decode_tok_s": metrics.decode_tok_s,
                                "spike_rate": metrics.spike_rate,
                                "sparsity_ratio": metrics.sparsity_ratio,
                                "skipped_zero_ops": metrics.execution.skipped_zero_ops,
                                "total_synapses": metrics.execution.total_synapses,
                                "ternary_add_subs": metrics.execution.ternary_add_subs,
                                "active_spikes": metrics.execution.active_spikes,
                                "mmap_bytes": metrics.mmap_bytes,
                                "kv_cache_bytes": metrics.kv_cache_bytes,
                                "rss_bytes": metrics.rss_bytes,
                                "simd_backend": metrics.simd_backend.as_str(),
                                "snn_mode": metrics.snn_mode.as_str(),
                                "layers": metrics.layer_telemetry,
                            },
                            "metrics": metrics,
                        }))
                        .unwrap_or_else(|_| "{}".into())
                    );
                } else {
                    println!();
                    eprintln!(
                        "[inferent] {} tok @ {:.1} tok/s | spike_rate={:.1}% | sparsity={:.1}% | simd={}",
                        metrics.generated_tokens,
                        metrics.decode_tok_s,
                        metrics.spike_rate * 100.0,
                        metrics.sparsity_ratio * 100.0,
                        metrics.simd_backend.as_str()
                    );
                }
            } else {
                // Interactive multi-turn REPL.
                println!(
                    "Inferent SNN Chat ({} · {}L · simd={}). Type /exit to quit.",
                    model.arch().name,
                    model.arch().num_layers,
                    model.simd_backend().as_str()
                );
                let stdin = io::stdin();
                let mut history: Vec<ChatMessage> = Vec::new();
                loop {
                    print!("\nYou> ");
                    io::stdout().flush()?;
                    let mut line = String::new();
                    if stdin.lock().read_line(&mut line)? == 0 {
                        break;
                    }
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if trimmed == "/exit" || trimmed == "/quit" {
                        break;
                    }
                    history.push(ChatMessage::user(trimmed));
                    print!("SNN> ");
                    io::stdout().flush()?;
                    let mut reply = String::new();
                    let metrics = session.generate_chat(
                        &history,
                        system.as_deref(),
                        &gen_cfg,
                        &cancel,
                        |ev| {
                            reply.push_str(&ev.text);
                            print!("{}", ev.text);
                            let _ = io::stdout().flush();
                            true
                        },
                    )?;
                    println!(
                        "\n  ({:.1} tok/s · spike {:.1}% · skip {:.1}%)",
                        metrics.decode_tok_s,
                        metrics.spike_rate * 100.0,
                        metrics.sparsity_ratio * 100.0
                    );
                    history.push(ChatMessage::assistant(reply));
                }
            }
        }
        Commands::Gui {
            host,
            port,
            models_dir,
            data_dir,
            no_open,
        } => {
            let ddir = data_dir.unwrap_or_else(default_data_dir);
            let mdir = models_dir.unwrap_or_else(|| ddir.join("models"));
            if host.trim().is_empty() {
                return Err(InferentError::InvalidConfig("host must not be empty".into()));
            }
            let server = StudioServer::bind(StudioConfig {
                host,
                port,
                models_dir: mdir,
                data_dir: ddir,
            })?;
            let url = server.base_url();
            println!("Inferent Chromebook Studio listening on {url}");
            println!("Open {url} in Chrome (or click the address bar install icon for ChromeOS Shelf PWA)");
            io::stdout().flush()?;
            if !no_open {
                try_open_browser(&url);
            }
            server.run()?;
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run_cli(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn cli_end_to_end_infb_and_gguf_roundtrip() {
        let dir = TempDir::new().expect("tempdir");

        let infb_path = dir.path().join("model.infb");
        let infb_bytes =
            synthesize_weights(&infb_path, 3, 128, WeightFormat::Infb, 7, true).expect("init infb");
        assert!(infb_bytes > 4096);

        run_cli(Cli {
            command: Commands::Inspect {
                weights: infb_path.clone(),
                strict: true,
            },
        })
        .expect("inspect strict infb");

        run_cli(Cli {
            command: Commands::Run {
                weights: infb_path.clone(),
                steps: 4,
                temporal_window: 8,
                strict: true,
                sparse_input: false,
                input_threshold: 0.75,
            },
        })
        .expect("run infb");

        run_cli(Cli {
            command: Commands::Run {
                weights: infb_path,
                steps: 4,
                temporal_window: 8,
                strict: true,
                sparse_input: true,
                input_threshold: 0.5,
            },
        })
        .expect("run sparse infb");

        let gguf_path = dir.path().join("model.gguf");
        synthesize_weights(&gguf_path, 2, 256, WeightFormat::Gguf, 13, false).expect("init gguf");
        run_cli(Cli {
            command: Commands::Inspect {
                weights: gguf_path.clone(),
                strict: true,
            },
        })
        .expect("inspect strict 64B-aligned gguf");

        run_cli(Cli {
            command: Commands::Bench {
                weights: gguf_path,
                steps: 10,
                warmup: 2,
                strict: true,
            },
        })
        .expect("bench gguf");
    }

    #[test]
    fn cli_init_llm_convert_and_chat_pipeline() {
        let dir = TempDir::new().expect("tempdir");
        let gguf = dir.path().join("micro.gguf");
        let infb = dir.path().join("micro.infb");

        run_cli(Cli {
            command: Commands::InitLlm {
                out: gguf.clone(),
                name: "cli-micro".into(),
                layers: 2,
                dim: 64,
                vocab: 320,
                arch: CliArch::Llama,
                seed: 42,
                json: true,
            },
        })
        .expect("init-llm");

        run_cli(Cli {
            command: Commands::Convert {
                input: gguf,
                out: infb.clone(),
                lif_beta: 0.85,
                lif_threshold: 0.2,
                quantize_embeddings: false,
                quantize_lm_head: false,
                ternary_planes: None,
                json: true,
            },
        })
        .expect("convert");

        run_cli(Cli {
            command: Commands::Chat {
                model: infb,
                system: Some("Be brief.".into()),
                prompt: Some("hello".into()),
                temp: 0.0,
                top_p: 0.9,
                top_k: 40,
                repeat_penalty: 1.1,
                max_tokens: 4,
                seed: 42,
                snn_mode: CliSnnMode::Hybrid,
                lif_beta: 0.85,
                lif_threshold: 0.1,
                timesteps: 1,
                json: true,
            },
        })
        .expect("chat");
    }
}
