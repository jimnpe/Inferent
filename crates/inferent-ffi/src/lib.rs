//! Dynamic (`cdylib`) and static (`staticlib`) library facade exposing both the
//! safe Rust [`InferentEngine`] runtime and the C-compatible ABI for the Inferent
//! zero-copy, event-driven 1.58-bit SNN LLM engine.

use core::ffi::{c_char, CStr};
use std::cell::RefCell;
use std::ffi::CString;
use std::path::Path;

use inferent_core::{
    DType, ExecutionMetrics, InferentError, LifConfig, ModelMetadata, Result, SimdBackend,
    SpikeEvent, TensorSliceView, CACHE_LINE_SIZE,
};
use inferent_memory::{AlignmentReport, MappedWeights};
use inferent_snn::{BitLinearLayer, LifLayer, TemporalRingBuffer};

/// Static NUL-terminated semantic version string returned via FFI.
static VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

/// Status code returned on successful C-ABI calls.
pub const INFERENT_OK: i32 = 0;
/// Status code returned when a required pointer argument is null.
pub const INFERENT_ERR_NULL_PTR: i32 = -1;
/// Status code returned when an invalid UTF-8 string or parameter is supplied.
pub const INFERENT_ERR_INVALID_ARG: i32 = -2;
/// Status code returned when runtime execution or I/O returns an [`InferentError`].
pub const INFERENT_ERR_RUNTIME: i32 = -3;

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

fn set_last_error(message: impl Into<String>) {
    let raw = message.into().replace('\0', " ");
    let cstr = CString::new(raw)
        .unwrap_or_else(|_| CString::new("inferent internal error").expect("static string"));
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = Some(cstr);
    });
}

/// Safe, zero-copy Rust facade owning a memory-mapped weight archive and persistent
/// cache-line-aligned SNN execution state.
///
/// Weight tensors are borrowed directly from [`MappedWeights`] on every step without
/// copying payloads or introducing self-referential `unsafe` pointers.
#[derive(Debug)]
pub struct InferentEngine {
    weights: MappedWeights,
    layer_indices: Vec<usize>,
    lif_layers: Vec<LifLayer>,
    temporal_buffer: TemporalRingBuffer,
    current_buf: Vec<f32>,
    spikes_a: Vec<SpikeEvent>,
    spikes_b: Vec<SpikeEvent>,
    step_counter: u32,
    input_dim: usize,
    output_dim: usize,
    backend: SimdBackend,
}

impl InferentEngine {
    /// Opens an `.infb` (`INF1`) or `.gguf` weight archive via zero-copy `memmap2`
    /// and initializes all 1.58-bit `BitLinear` + `LIF` layers.
    pub fn open(
        path: impl AsRef<Path>,
        strict_alignment: bool,
        temporal_window: usize,
    ) -> Result<Self> {
        let weights = if strict_alignment {
            MappedWeights::open_strict(path)?
        } else {
            MappedWeights::open(path)?
        };
        Self::from_mapped_weights(weights, temporal_window)
    }

    /// Builds an [`InferentEngine`] from an already-mapped [`MappedWeights`] archive.
    pub fn from_mapped_weights(weights: MappedWeights, temporal_window: usize) -> Result<Self> {
        let meta = weights.metadata().clone();
        let lif_cfg = LifConfig {
            beta: if meta.lif_beta > 0.0 && meta.lif_beta <= 1.0 {
                meta.lif_beta
            } else {
                LifConfig::default().beta
            },
            base_threshold: if meta.lif_threshold > 0.0 {
                meta.lif_threshold
            } else {
                LifConfig::default().base_threshold
            },
            ..LifConfig::default()
        };

        let mut layer_indices = Vec::new();
        for (idx, desc) in weights.descriptors().iter().enumerate() {
            if desc.dtype == DType::Bit1_58 && desc.shape.rank() == 2 {
                layer_indices.push(idx);
            }
        }

        if layer_indices.is_empty() {
            return Err(InferentError::InvalidFormat(
                "weight archive contains no 2D Bit1_58 weight layers".into(),
            ));
        }

        let backend = inferent_snn::active_simd_backend();
        let mut lif_layers = Vec::with_capacity(layer_indices.len());
        let mut max_width = 0usize;

        for (pos, &tensor_idx) in layer_indices.iter().enumerate() {
            let slice = weights.tensor_by_index(tensor_idx)?;
            let layer = BitLinearLayer::with_backend(slice, backend)?;
            if pos > 0 {
                let prev_slice = weights.tensor_by_index(layer_indices[pos - 1])?;
                let prev_out = prev_slice.shape().rows();
                if layer.cols() != prev_out {
                    return Err(InferentError::DimensionMismatch(format!(
                        "BitLinear layer {pos} ('{}') expects {} inputs, but previous layer outputs {prev_out}",
                        slice.name(),
                        layer.cols()
                    )));
                }
            }
            max_width = max_width.max(layer.rows());
            lif_layers.push(LifLayer::new(layer.rows(), lif_cfg)?);
        }

        let first_slice = weights.tensor_by_index(layer_indices[0])?;
        let last_slice = weights.tensor_by_index(layer_indices[layer_indices.len() - 1])?;
        let input_dim = first_slice.shape().cols();
        let output_dim = last_slice.shape().rows();
        let temporal_buffer = TemporalRingBuffer::new(temporal_window.max(1), output_dim)?;

        Ok(Self {
            weights,
            layer_indices,
            lif_layers,
            temporal_buffer,
            current_buf: vec![0.0; max_width],
            spikes_a: Vec::with_capacity(max_width),
            spikes_b: Vec::with_capacity(max_width),
            step_counter: 0,
            input_dim,
            output_dim,
            backend,
        })
    }

    /// Underlying model metadata parsed from the mapped archive header.
    #[inline]
    pub fn metadata(&self) -> &ModelMetadata {
        self.weights.metadata()
    }

    /// Alignment diagnostic report for the mapped weight archive.
    #[inline]
    pub fn alignment_report(&self) -> AlignmentReport {
        self.weights.alignment_report()
    }

    /// Underlying mapped weight archive.
    #[inline]
    pub fn weights(&self) -> &MappedWeights {
        &self.weights
    }

    /// Number of executable 1.58-bit BitLinear + LIF layers.
    #[inline]
    pub fn layer_count(&self) -> usize {
        self.layer_indices.len()
    }

    /// Expected input feature width for Layer 0.
    #[inline]
    pub fn input_dim(&self) -> usize {
        self.input_dim
    }

    /// Output neuron width of the final layer.
    #[inline]
    pub fn output_dim(&self) -> usize {
        self.output_dim
    }

    /// Active runtime SIMD backend.
    #[inline]
    pub fn active_backend(&self) -> SimdBackend {
        self.backend
    }

    /// Monotonic discrete timestep counter.
    #[inline]
    pub fn step_count(&self) -> u32 {
        self.step_counter
    }

    /// Returns `true` if all mapped weight tensors and LIF state buffers are 64-byte aligned.
    pub fn is_cache_aligned(&self) -> bool {
        self.weights.alignment_report().all_cache_aligned()
            && self.lif_layers.iter().all(LifLayer::is_cache_aligned)
    }

    /// Bounded temporal ring buffer tracking recent output spike history.
    #[inline]
    pub fn temporal_buffer(&self) -> &TemporalRingBuffer {
        &self.temporal_buffer
    }

    /// Emitted output spikes from the most recent step (zero-copy slice).
    #[inline]
    pub fn last_emitted_spikes(&self) -> &[SpikeEvent] {
        &self.spikes_a
    }

    /// Resets LIF membrane potentials, dynamic thresholds, temporal window, and step counter
    /// without releasing pre-allocated scratch memory.
    pub fn reset(&mut self) {
        for lif in &mut self.lif_layers {
            lif.reset();
        }
        self.temporal_buffer.reset();
        self.current_buf.fill(0.0);
        self.spikes_a.clear();
        self.spikes_b.clear();
        self.step_counter = 0;
    }

    /// Executes one event-driven forward step from continuous `input` into `output`
    /// with zero per-step heap allocations.
    pub fn step_into(&mut self, input: &[f32], output: &mut [f32]) -> Result<ExecutionMetrics> {
        if input.len() != self.input_dim {
            return Err(InferentError::DimensionMismatch(format!(
                "input length {} does not match engine input_dim {}",
                input.len(),
                self.input_dim
            )));
        }
        if output.len() != self.output_dim {
            return Err(InferentError::DimensionMismatch(format!(
                "output length {} does not match engine output_dim {}",
                output.len(),
                self.output_dim
            )));
        }

        let timestamp = self.step_counter;
        let mut metrics = ExecutionMetrics {
            backend_id: self.backend as u32,
            ..ExecutionMetrics::default()
        };

        // Layer 0: Dense multiplication-free BitLinear projection -> LIF spikes.
        let slice0 = self.weights.tensor_by_index(self.layer_indices[0])?;
        let layer0 = BitLinearLayer::with_backend(slice0, self.backend)?;
        let out0 = layer0.rows();
        let m0 = layer0.forward_dense(input, &mut self.current_buf[..out0])?;
        accumulate_metrics(&mut metrics, m0);

        let fired0 =
            self.lif_layers[0].step(&self.current_buf[..out0], timestamp, &mut self.spikes_a)?;
        metrics.active_spikes = metrics.active_spikes.saturating_add(fired0 as u64);

        // Layers 1..L: Strictly event-driven sparse spike propagation.
        for pos in 1..self.layer_indices.len() {
            let slice = self.weights.tensor_by_index(self.layer_indices[pos])?;
            let layer = BitLinearLayer::with_backend(slice, self.backend)?;
            let out_dim = layer.rows();
            let mi = layer.forward_spikes(&self.spikes_a, &mut self.current_buf[..out_dim])?;
            accumulate_metrics(&mut metrics, mi);

            let fired = self.lif_layers[pos].step(
                &self.current_buf[..out_dim],
                timestamp,
                &mut self.spikes_b,
            )?;
            metrics.active_spikes = metrics.active_spikes.saturating_add(fired as u64);
            core::mem::swap(&mut self.spikes_a, &mut self.spikes_b);
        }

        self.temporal_buffer.push_frame(timestamp, &self.spikes_a)?;
        self.step_counter = self.step_counter.wrapping_add(1);
        output.copy_from_slice(&self.current_buf[..self.output_dim]);
        Ok(metrics)
    }

    /// Executes one purely event-driven sparse spike step across ALL layers (including Layer 0).
    pub fn step_spikes_into(
        &mut self,
        input_spikes: &[SpikeEvent],
        output: &mut [f32],
    ) -> Result<ExecutionMetrics> {
        if output.len() != self.output_dim {
            return Err(InferentError::DimensionMismatch(format!(
                "output length {} does not match engine output_dim {}",
                output.len(),
                self.output_dim
            )));
        }

        let timestamp = self.step_counter;
        let mut metrics = ExecutionMetrics {
            backend_id: self.backend as u32,
            ..ExecutionMetrics::default()
        };

        let slice0 = self.weights.tensor_by_index(self.layer_indices[0])?;
        let layer0 = BitLinearLayer::with_backend(slice0, self.backend)?;
        let out0 = layer0.rows();
        let m0 = layer0.forward_spikes(input_spikes, &mut self.current_buf[..out0])?;
        accumulate_metrics(&mut metrics, m0);

        let fired0 =
            self.lif_layers[0].step(&self.current_buf[..out0], timestamp, &mut self.spikes_a)?;
        metrics.active_spikes = metrics.active_spikes.saturating_add(fired0 as u64);

        for pos in 1..self.layer_indices.len() {
            let slice = self.weights.tensor_by_index(self.layer_indices[pos])?;
            let layer = BitLinearLayer::with_backend(slice, self.backend)?;
            let out_dim = layer.rows();
            let mi = layer.forward_spikes(&self.spikes_a, &mut self.current_buf[..out_dim])?;
            accumulate_metrics(&mut metrics, mi);

            let fired = self.lif_layers[pos].step(
                &self.current_buf[..out_dim],
                timestamp,
                &mut self.spikes_b,
            )?;
            metrics.active_spikes = metrics.active_spikes.saturating_add(fired as u64);
            core::mem::swap(&mut self.spikes_a, &mut self.spikes_b);
        }

        self.temporal_buffer.push_frame(timestamp, &self.spikes_a)?;
        self.step_counter = self.step_counter.wrapping_add(1);
        output.copy_from_slice(&self.current_buf[..self.output_dim]);
        Ok(metrics)
    }
}

#[inline]
fn accumulate_metrics(acc: &mut ExecutionMetrics, delta: ExecutionMetrics) {
    acc.total_synapses = acc.total_synapses.saturating_add(delta.total_synapses);
    acc.skipped_zero_ops = acc.skipped_zero_ops.saturating_add(delta.skipped_zero_ops);
    acc.ternary_add_subs = acc.ternary_add_subs.saturating_add(delta.ternary_add_subs);
}

/// Opaque C-ABI handle wrapping an owned [`InferentEngine`].
#[derive(Debug)]
pub struct InferentEngineHandle {
    engine: InferentEngine,
}

/// Returns a pointer to a static NUL-terminated semantic version string.
#[no_mangle]
pub extern "C" fn inferent_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

/// Returns the active runtime SIMD backend identifier (`0=scalar, 1=neon, 2=avx2, 3=avx512`).
#[no_mangle]
pub extern "C" fn inferent_active_simd_backend() -> u32 {
    inferent_snn::active_simd_backend() as u32
}

/// Returns the CPU cache-line alignment invariant in bytes (`64`).
#[no_mangle]
pub extern "C" fn inferent_cache_line_size() -> usize {
    CACHE_LINE_SIZE
}

/// Returns the detected OS virtual memory page size in bytes.
#[no_mangle]
pub extern "C" fn inferent_page_size() -> usize {
    inferent_memory::page_size()
}

/// Returns the most recent thread-local error message as a NUL-terminated C string,
/// or NULL if the last FFI call succeeded.
#[no_mangle]
pub extern "C" fn inferent_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| match &*slot.borrow() {
        Some(msg) => msg.as_ptr(),
        None => core::ptr::null(),
    })
}

/// Opens a weight archive via zero-copy `memmap2` and returns an opaque engine handle.
///
/// # Safety
/// `weights_path` must be either NULL or a valid pointer to a NUL-terminated UTF-8 string.
#[no_mangle]
pub unsafe extern "C" fn inferent_engine_open(
    weights_path: *const c_char,
    strict_alignment: bool,
    temporal_window: usize,
) -> *mut InferentEngineHandle {
    clear_last_error();
    if weights_path.is_null() {
        set_last_error("weights_path must not be null");
        return core::ptr::null_mut();
    }

    // SAFETY: Caller guarantees `weights_path` points to a valid NUL-terminated C string.
    let c_str = unsafe { CStr::from_ptr(weights_path) };
    let path_str = match c_str.to_str() {
        Ok(s) => s,
        Err(err) => {
            set_last_error(format!("weights_path is not valid UTF-8: {err}"));
            return core::ptr::null_mut();
        }
    };

    match InferentEngine::open(path_str, strict_alignment, temporal_window) {
        Ok(engine) => Box::into_raw(Box::new(InferentEngineHandle { engine })),
        Err(err) => {
            set_last_error(err.to_string());
            core::ptr::null_mut()
        }
    }
}

/// Closes and frees an engine handle created by [`inferent_engine_open`].
///
/// # Safety
/// `handle` must be either NULL or a live pointer previously returned by
/// [`inferent_engine_open`] that has not yet been closed.
#[no_mangle]
pub unsafe extern "C" fn inferent_engine_close(handle: *mut InferentEngineHandle) {
    if !handle.is_null() {
        // SAFETY: Handle was allocated via `Box::into_raw` in `inferent_engine_open`.
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// Returns the number of BitLinear + LIF layers, or `0` if `handle` is NULL.
///
/// # Safety
/// `handle` must be NULL or a valid live engine handle pointer.
#[no_mangle]
pub unsafe extern "C" fn inferent_engine_layer_count(handle: *const InferentEngineHandle) -> usize {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `handle` is a valid non-null pointer.
    unsafe { (*handle).engine.layer_count() }
}

/// Returns the expected input feature width, or `0` if `handle` is NULL.
///
/// # Safety
/// `handle` must be NULL or a valid live engine handle pointer.
#[no_mangle]
pub unsafe extern "C" fn inferent_engine_input_dim(handle: *const InferentEngineHandle) -> usize {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `handle` is a valid non-null pointer.
    unsafe { (*handle).engine.input_dim() }
}

/// Returns the output neuron width, or `0` if `handle` is NULL.
///
/// # Safety
/// `handle` must be NULL or a valid live engine handle pointer.
#[no_mangle]
pub unsafe extern "C" fn inferent_engine_output_dim(handle: *const InferentEngineHandle) -> usize {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `handle` is a valid non-null pointer.
    unsafe { (*handle).engine.output_dim() }
}

/// Returns `true` if all mapped weight tensors and LIF buffers are 64-byte aligned.
///
/// # Safety
/// `handle` must be NULL or a valid live engine handle pointer.
#[no_mangle]
pub unsafe extern "C" fn inferent_engine_is_cache_aligned(
    handle: *const InferentEngineHandle,
) -> bool {
    if handle.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees `handle` is a valid non-null pointer.
    unsafe { (*handle).engine.is_cache_aligned() }
}

/// Resets internal LIF and temporal state on the engine handle.
///
/// # Safety
/// `handle` must be NULL or a valid exclusively-borrowed engine handle pointer.
#[no_mangle]
pub unsafe extern "C" fn inferent_engine_reset(handle: *mut InferentEngineHandle) -> i32 {
    clear_last_error();
    if handle.is_null() {
        set_last_error("engine handle must not be null");
        return INFERENT_ERR_NULL_PTR;
    }
    // SAFETY: Caller guarantees exclusive mutable access to live handle.
    unsafe { (*handle).engine.reset() };
    INFERENT_OK
}

/// Executes one event-driven SNN forward step from `input_ptr[..input_len]` into
/// `output_ptr[..output_len]`, optionally writing telemetry to `metrics_out`.
///
/// # Safety
/// - `handle` must be a valid exclusively-borrowed pointer returned by [`inferent_engine_open`].
/// - `input_ptr` must be valid for reads of `input_len` `f32` elements.
/// - `output_ptr` must be valid for writes of `output_len` `f32` elements and non-overlapping
///   with `input_ptr`.
/// - `metrics_out` must be NULL or valid for writing one [`ExecutionMetrics`].
#[no_mangle]
pub unsafe extern "C" fn inferent_engine_step(
    handle: *mut InferentEngineHandle,
    input_ptr: *const f32,
    input_len: usize,
    output_ptr: *mut f32,
    output_len: usize,
    metrics_out: *mut ExecutionMetrics,
) -> i32 {
    clear_last_error();
    if handle.is_null() || input_ptr.is_null() || output_ptr.is_null() {
        set_last_error("handle, input_ptr, and output_ptr must not be null");
        return INFERENT_ERR_NULL_PTR;
    }

    // SAFETY: Caller guarantees valid non-overlapping input/output slices and exclusive handle.
    let engine = unsafe { &mut (*handle).engine };
    // SAFETY: Caller guarantees `input_ptr` is readable for `input_len` elements.
    let input = unsafe { core::slice::from_raw_parts(input_ptr, input_len) };
    // SAFETY: Caller guarantees `output_ptr` is writable for `output_len` elements.
    let output = unsafe { core::slice::from_raw_parts_mut(output_ptr, output_len) };

    match engine.step_into(input, output) {
        Ok(metrics) => {
            if !metrics_out.is_null() {
                // SAFETY: Caller guarantees `metrics_out` is valid for writing `ExecutionMetrics`.
                unsafe { metrics_out.write(metrics) };
            }
            INFERENT_OK
        }
        Err(err) => {
            set_last_error(err.to_string());
            INFERENT_ERR_RUNTIME
        }
    }
}

/// Executes one purely event-driven sparse spike forward step across all layers.
///
/// # Safety
/// - `handle` must be a valid exclusively-borrowed pointer returned by [`inferent_engine_open`].
/// - If `spikes_len > 0`, `spikes_ptr` must be valid for reads of `spikes_len` [`SpikeEvent`]s.
/// - `output_ptr` must be valid for writes of `output_len` `f32` elements.
/// - `metrics_out` must be NULL or valid for writing one [`ExecutionMetrics`].
#[no_mangle]
pub unsafe extern "C" fn inferent_engine_step_spikes(
    handle: *mut InferentEngineHandle,
    spikes_ptr: *const SpikeEvent,
    spikes_len: usize,
    output_ptr: *mut f32,
    output_len: usize,
    metrics_out: *mut ExecutionMetrics,
) -> i32 {
    clear_last_error();
    if handle.is_null() || output_ptr.is_null() || (spikes_len > 0 && spikes_ptr.is_null()) {
        set_last_error("handle, output_ptr, and non-empty spikes_ptr must not be null");
        return INFERENT_ERR_NULL_PTR;
    }

    // SAFETY: Caller guarantees exclusive mutable access to live handle.
    let engine = unsafe { &mut (*handle).engine };
    let spikes = if spikes_len == 0 {
        &[]
    } else {
        // SAFETY: Caller guarantees `spikes_ptr` is valid for `spikes_len` elements.
        unsafe { core::slice::from_raw_parts(spikes_ptr, spikes_len) }
    };
    // SAFETY: Caller guarantees `output_ptr` is writable for `output_len` elements.
    let output = unsafe { core::slice::from_raw_parts_mut(output_ptr, output_len) };

    match engine.step_spikes_into(spikes, output) {
        Ok(metrics) => {
            if !metrics_out.is_null() {
                // SAFETY: Caller guarantees `metrics_out` is valid for writing `ExecutionMetrics`.
                unsafe { metrics_out.write(metrics) };
            }
            INFERENT_OK
        }
        Err(err) => {
            set_last_error(err.to_string());
            INFERENT_ERR_RUNTIME
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inferent_core::TernaryWeight;
    use inferent_memory::{InfbModelConfig, InfbTensorInput, InfbWriter};
    use tempfile::NamedTempFile;

    fn write_test_model(layers: usize, dim: usize) -> NamedTempFile {
        let mut writer = InfbWriter::new(InfbModelConfig {
            hidden_dim: dim as u32,
            layer_count: layers as u32,
            lif_beta: 0.85,
            lif_threshold: 0.4,
            cache_aligned_rows: true,
            page_aligned_data: true,
        });

        for l in 0..layers {
            let mut weights = Vec::with_capacity(dim * dim);
            for r in 0..dim {
                for c in 0..dim {
                    let v = match (r + c + l) % 3 {
                        0 => TernaryWeight::PosOne,
                        1 => TernaryWeight::Zero,
                        _ => TernaryWeight::NegOne,
                    };
                    weights.push(v);
                }
            }
            let tensor = InfbTensorInput::from_ternary_weights(
                format!("layers.{l}.bitlinear.weight"),
                dim,
                dim,
                &weights,
                0.25,
                true,
            )
            .expect("pack ternary layer");
            writer.add_tensor(tensor).expect("stage tensor");
        }

        let file = NamedTempFile::new().expect("temp file");
        writer.write_to_path(file.path()).expect("write infb");
        file
    }

    #[test]
    fn ffi_c_abi_lifecycle_and_zero_spike_sparsity() {
        let model = write_test_model(3, 64);
        let c_path = CString::new(model.path().to_str().expect("utf8 path")).expect("cstr");

        // SAFETY: Passing valid NUL-terminated path string to C-ABI function.
        let handle = unsafe { inferent_engine_open(c_path.as_ptr(), true, 8) };
        assert!(!handle.is_null(), "expected valid engine handle");
        assert!(inferent_last_error().is_null());

        // SAFETY: `handle` is a live handle returned by `inferent_engine_open`.
        unsafe {
            assert_eq!(inferent_engine_layer_count(handle), 3);
            assert_eq!(inferent_engine_input_dim(handle), 64);
            assert_eq!(inferent_engine_output_dim(handle), 64);
            assert!(inferent_engine_is_cache_aligned(handle));
            assert_eq!(inferent_cache_line_size(), 64);
            assert!(inferent_page_size() >= 4096);

            // Step 1: Dense input into multi-layer event-driven runtime.
            let input = vec![1.0f32; 64];
            let mut output = vec![0.0f32; 64];
            let mut metrics = ExecutionMetrics::default();
            let rc = inferent_engine_step(
                handle,
                input.as_ptr(),
                input.len(),
                output.as_mut_ptr(),
                output.len(),
                &mut metrics,
            );
            assert_eq!(rc, INFERENT_OK);
            assert_eq!(metrics.total_synapses, 3 * 64 * 64);
            assert_eq!(metrics.backend_id, inferent_active_simd_backend());

            // Step 2: Zero-spike sparse step must skip 100% of Layer 0 ops.
            assert_eq!(inferent_engine_reset(handle), INFERENT_OK);
            let mut sparse_metrics = ExecutionMetrics::default();
            let rc_sparse = inferent_engine_step_spikes(
                handle,
                core::ptr::null(),
                0,
                output.as_mut_ptr(),
                output.len(),
                &mut sparse_metrics,
            );
            assert_eq!(rc_sparse, INFERENT_OK);
            assert_eq!(sparse_metrics.skipped_zero_ops, 3 * 64 * 64);
            assert_eq!(sparse_metrics.ternary_add_subs, 0);
            assert!((sparse_metrics.sparsity_ratio() - 1.0).abs() < 1e-12);

            inferent_engine_close(handle);
        }
    }

    #[test]
    fn ffi_rejects_null_pointers_and_records_last_error() {
        // SAFETY: Explicitly testing NULL safety contract of FFI functions.
        unsafe {
            let handle = inferent_engine_open(core::ptr::null(), true, 4);
            assert!(handle.is_null());
            let err_ptr = inferent_last_error();
            assert!(!err_ptr.is_null());
            let msg = CStr::from_ptr(err_ptr).to_str().expect("utf8 error");
            assert!(msg.contains("null"));

            assert_eq!(
                inferent_engine_reset(core::ptr::null_mut()),
                INFERENT_ERR_NULL_PTR
            );
            inferent_engine_close(core::ptr::null_mut());
        }
    }

    #[test]
    fn ffi_version_matches_cargo_pkg_version() {
        // SAFETY: `inferent_version` returns a static NUL-terminated C string.
        let version = unsafe { CStr::from_ptr(inferent_version()) }
            .to_str()
            .expect("utf8 version");
        assert_eq!(version, env!("CARGO_PKG_VERSION"));
    }
}
