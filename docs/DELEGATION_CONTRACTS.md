# Inferent Engine — Multi-Agent Task Delegation Contracts

This document defines the architectural boundaries, frozen type contracts, binary layouts, and verification gates governing the three specialized Inferent cloud subagents.

## 1. Workspace Topology & Strict File Ownership

```text
inferent/
├── Cargo.toml                 (Orchestrator — FROZEN during parallel agent runs)
├── Cargo.lock                 (Orchestrator — FROZEN during parallel agent runs)
├── .cargo/config.toml         (Orchestrator / Cloud DevOps coordination)
├── Cross.toml                 (Owned by: Cloud DevOps Agent)
├── crates/
│   ├── inferent-core/         (Orchestrator — FROZEN shared types, errors, bit-packing & trait contracts)
│   ├── inferent-memory/       (Owned by: Core Memory Agent)
│   ├── inferent-snn/          (Owned by: SNN & Math Agent)
│   ├── inferent-ffi/          (Orchestrator — dynamic/static library facade & C ABI)
│   └── inferent-cli/          (Orchestrator — CLI runner)
├── docker/                    (Owned by: Cloud DevOps Agent)
├── scripts/                   (Owned by: Cloud DevOps Agent)
└── .github/workflows/         (Owned by: Cloud DevOps Agent)
```

### Parallel Isolation Rules
1. No subagent may modify files outside its owned paths.
2. No subagent may modify root `Cargo.toml`, `Cargo.lock`, or `crates/inferent-core/**`.
3. During parallel runs, each subagent MUST isolate its Cargo build output via `CARGO_TARGET_DIR` (e.g., `target/agent-memory`, `target/agent-snn`, `target/agent-devops`) to eliminate lock contention.
4. All public contracts exported from `inferent-memory` (`MappedTensorSlice<'a>`) and `inferent-snn` must preserve backward compatibility with the frozen scaffolding interfaces.

---

## 2. Frozen Binary & Data Representation Contracts

### 2.1 BitLinear 1.58-Bit Ternary Packing
- Allowed ternary weights: `{-1, 0, +1}`.
- Packing density: **4 weights per byte** (`WEIGHTS_PER_BYTE = 4`, 2 bits per weight).
- Bit encoding (LSB-first within each byte):
  - `0b00` -> `0` (`TernaryWeight::Zero`)
  - `0b01` -> `+1` (`TernaryWeight::PosOne`)
  - `0b10` -> `-1` (`TernaryWeight::NegOne`)
  - `0b11` -> Reserved / padding (ignored / treated as `0` during padded tail decoding; rejected in strict decode mode).
- Weight index `k` (`0..cols`) within a row resides at:
  - Byte index: `k / 4`
  - Bit shift: `(k % 4) * 2`
  - 2-bit code: `(byte >> ((k % 4) * 2)) & 0b11`
- Packed row byte length: `packed_bytes = (cols + 3) / 4`.
- Cache-aligned row stride: `row_stride_bytes = align_up(packed_bytes, 64)` when stored with 64-byte cache-line alignment. Every row starts on a 64-byte boundary for optimal SIMD loads without cache-line splits.

### 2.2 Cache & Page Alignment Invariants
- `CACHE_LINE_SIZE = 64` bytes (`#[repr(align(64))]` via `CacheAligned<T>`).
- `MIN_PAGE_SIZE = 4096` bytes; OS page size queried dynamically at runtime for page-alignment validators.
- All zero-copy tensor payloads in custom `.infb` files start at offsets that are multiples of `64` bytes relative to the mmap base (which the OS guarantees is page-aligned, hence also 64-byte aligned).

### 2.3 Custom Binary Weight Format (`.infb`, Magic `"INF1"`)
All multi-byte integers are little-endian:
- **Header (64 bytes, 64-byte aligned)**:
  - `[0..4]`: Magic `b"INF1"`
  - `[4..8]`: Format version `u32` (`1`)
  - `[8..12]`: Tensor count `u32`
  - `[12..16]`: Flags `u32` (bit 0 = cache-aligned rows)
  - `[16..24]`: Data section start offset `u64` (aligned to 64 bytes, or 4096 bytes when page-aligned flag bit 1 is set)
  - `[24..32]`: Total expected file size `u64`
  - `[32..36]`: Model hidden dim `u32`
  - `[36..40]`: Layer count `u32`
  - `[40..44]`: LIF decay `beta` (`f32` bits)
  - `[44..48]`: LIF threshold `v_th` (`f32` bits)
  - `[48..64]`: Reserved zero bytes (16 bytes)
- **Tensor Directory** (immediately follows header, `tensor_count` entries, each fixed 128 bytes):
  - `[0..64]`: UTF-8 NUL-padded tensor name
  - `[64..68]`: `dtype` tag `u32` (`0 = Bit1_58`, `1 = F32`, `2 = F16`, `3 = I8`, `4 = U8`)
  - `[68..72]`: `rank` `u32` (`1..=4`)
  - `[72..104]`: `dims` `[u64; 4]`
  - `[104..112]`: `data_offset` `u64` (absolute offset from file start, verified >= `data_section_offset` and aligned to 64 bytes)
  - `[112..120]`: `byte_len` `u64`
  - `[120..124]`: `row_stride_bytes` `u32`
  - `[124..128]`: `scale` (`f32` bits, per-tensor absmean scale factor $\gamma$ for BitLinear 1.58-bit dequantization)
- **Data Section**: Starts at `data_section_offset`, zero-copy mapped directly via `memmap2::Mmap`.

### 2.4 GGUF v2/v3 Zero-Copy Parser Contract
- Validates magic `b"GGUF"` and version `2` or `3`.
- Parses `tensor_count`, `metadata_kv_count`, metadata KV entries (including `general.alignment`, defaulting to `32`, with optional strict 64-byte alignment check).
- Parses tensor info table (`name`, `n_dims`, `dims`, `ggml_type`, `offset`), computes aligned `tensor_data_offset`, and validates every tensor's `[offset .. offset + byte_len]` bounds against mapped file length without allocating weight buffers.

---

## 3. Agent Deliverables & Acceptance Criteria

### Agent 1: Core Memory Agent (`crates/inferent-memory`)
- **Primary Contract**: `MappedTensorSlice<'a>` implementing `inferent_core::TensorSliceView`:
  - Zero-copy, zero-allocation lifetime-bound slice over mmap'd memory (`&'a [u8]`).
  - Safe checked row access (`row_bytes(row) -> Result<&'a [u8]>`), typed read-only aligned views (`as_f32_slice()`), alignment inspection (`is_cache_aligned()`, `is_page_aligned()`), and safe borrowed test constructor (`from_borrowed(...)`).
- **Deliverables**:
  1. `alignment.rs`: OS page-size query, `AlignmentReport`, `validate_cache_alignment`, `validate_page_alignment`, `CacheLineBuffer` (`#[repr(align(64))]`), checked range/offset math.
  2. `mmap.rs`: `MappedWeights` backed by `memmap2::Mmap`, `MappedTensorSlice<'a>`, safe `open()` / `open_strict()` with explicit `SAFETY` documentation for `Mmap::map` and file-size/bounds validation.
  3. `gguf.rs`: Zero-copy GGUF v2/v3 reader + minimal synthetic GGUF builder helper for unit tests.
  4. `format.rs`: Custom `.infb` (`INF1`) zero-copy reader + deterministic aligned writer (`InfbWriter`) so CLI and tests can synthesize realistic 1.58-bit models.
- **Verification**: Unit tests covering valid files, truncated files, invalid magic, misaligned offsets, overlapping/out-of-bounds tensor spans, GGUF v2/v3 parsing, `.infb` round-trip, and zero-copy pointer identity checks.

### Agent 2: SNN & Math Agent (`crates/inferent-snn`)
- **Primary Contract**: Consumes `&MappedTensorSlice<'_>` (or `impl TensorSliceView`) directly with zero raw pointer dereferences outside audited `unsafe` SIMD intrinsic blocks.
- **Deliverables**:
  1. `bitlinear.rs`: Pack/unpack utilities for 1.58-bit ternary weights (4 weights/byte, 64-byte aligned rows), `BitLinearLayer` wrapping a `MappedTensorSlice<'a>` (or `TensorSliceView`) with scale factor $\gamma$.
  2. `simd/`:
     - Runtime feature detection selecting `Avx512` (when compiled on `x86_64` and CPU supports `avx512f` + `avx512bw`), `Avx2` (when CPU supports `avx2`), `Neon` (on `aarch64`), or `Scalar` fallback.
     - Both dense ternary matvec (`y = scale * W * x`) AND event-driven sparse spike-driven accumulation (`y_i += polarity * w_{i,j}` executing strictly for active non-zero spikes, skipping zero-state inputs completely).
     - Strict parity tests proving SIMD outputs match scalar reference bit-for-bit (or within `1e-5` floating tolerance for scaled outputs).
  3. `lif.rs`: Cache-aligned `LifLayer` (`#[repr(align(64))]` state) implementing Leaky Integrate-and-Fire dynamics:
     - $V_t = \beta V_{t-1} + I_t$
     - Dynamic voltage threshold $V_{th}$ (adaptive threshold increment on spike + decay back toward baseline $V_{th,0}$)
     - Positive/negative ternary spike emission (`SpikeEvent`) when $|V_t| \ge V_{th}$, followed by soft or hard reset.
  4. `temporal.rs`: `TemporalRingBuffer` — fixed-capacity, ring-buffered temporal state representation with minimal KV-cache footprint (zero per-step heap allocations after init).
  5. `runtime.rs`: `SnnEngine` combining multi-layer `BitLinear` + `LifLayer` + `TemporalRingBuffer` in an event-driven temporal loop returning outputs + `ExecutionMetrics` (reporting active spikes, skipped zero ops, sparsity ratio, and active SIMD backend).
- **Verification**: Unit tests covering ternary packing/unpacking, SIMD vs scalar numerical parity, zero-spike sparsity skipping (verifying `skipped_zero_ops`), LIF membrane decay & adaptive threshold firing, ring buffer wrap-around, and end-to-end multi-layer execution over a `MappedTensorSlice`.

### Agent 3: Cloud DevOps Agent (`Cross.toml`, `docker/`, `scripts/`, `.github/`)
- **Deliverables**:
  1. `Cross.toml` matching the Build Plan target matrix (`x86_64-pc-windows-msvc`, `x86_64-unknown-linux-gnu`, `x86_64-apple-darwin`, `aarch64-apple-darwin`, default `x86_64-unknown-linux-gnu`).
  2. `docker/Dockerfile.deterministic`: Isolated Rust compilation container enforcing `SOURCE_DATE_EPOCH`, `CARGO_INCREMENTAL=0`, `--remap-path-prefix`, and `--locked` for bit-identical binaries.
  3. `docker/Dockerfile.cross-env`: Containerized `cross` toolchain setup with pinned build args.
  4. `docker/.dockerignore` / root `.dockerignore` excluding `target/` and `.git/`.
  5. `scripts/cross_build.sh`: Sequential cross-compilation driver matching Build Plan Section 4 (`cross build --target ... --release` + `sha256sum`), supporting single-target or full-matrix execution.
  6. `scripts/verify_artifacts.sh`: Automated binary sanity checks:
     - Verifies exported C-ABI symbols (`inferent_*`) exist consistently in `libinferent.so` and `libinferent.a`.
     - Audits dynamic library dependencies via `ldd` (asserting ONLY core system runtimes: `libc`, `libm`, `libdl`, `libpthread`, `libgcc_s`, `ld-linux`, `linux-vdso`).
     - Emits SHA-256 manifest.
  7. `scripts/verify_determinism.sh`: Executes two independent isolated builds and asserts 100% bit-level identical SHA-256 hashes for both `inferent` and `libinferent.so`.
  8. `.github/workflows/build-matrix.yml`: CI workflow running the cross-compilation matrix and verification gates.
- **Verification**: Validate `Cross.toml` syntax, validate shell scripts with `bash -n`, build the deterministic Docker image (using the host Docker daemon), and verify `verify_artifacts.sh` and `verify_determinism.sh` execute cleanly!
