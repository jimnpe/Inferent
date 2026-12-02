#ifndef INFERENT_H
#define INFERENT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque handle to an open zero-copy Inferent SNN execution engine. */
typedef struct InferentEngineHandle InferentEngineHandle;

/** Runtime SIMD backend identifiers returned by inferent_active_simd_backend(). */
typedef enum InferentSimdBackend {
    INFERENT_SIMD_SCALAR = 0,
    INFERENT_SIMD_NEON   = 1,
    INFERENT_SIMD_AVX2   = 2,
    INFERENT_SIMD_AVX512 = 3,
} InferentSimdBackend;

/** Discrete spike event matching inferent_core::SpikeEvent (#[repr(C)]). */
typedef struct InferentSpikeEvent {
    uint32_t index;
    int8_t polarity;
    uint32_t timestamp;
} InferentSpikeEvent;

/** Per-step telemetry matching inferent_core::ExecutionMetrics (#[repr(C)]). */
typedef struct InferentExecutionMetrics {
    uint64_t total_synapses;
    uint64_t active_spikes;
    uint64_t skipped_zero_ops;
    uint64_t ternary_add_subs;
    uint32_t backend_id;
} InferentExecutionMetrics;

/** Returns a static NUL-terminated semantic version string. */
const char *inferent_version(void);

/** Returns the active runtime SIMD backend identifier (InferentSimdBackend). */
uint32_t inferent_active_simd_backend(void);

/** Returns the CPU cache-line alignment invariant in bytes (64). */
size_t inferent_cache_line_size(void);

/** Returns the detected OS virtual memory page size in bytes. */
size_t inferent_page_size(void);

/**
 * Returns the last thread-local error string (NUL-terminated), or NULL if none.
 * Valid until the next FFI call on the same thread.
 */
const char *inferent_last_error(void);

/**
 * Opens an `.infb` (INF1) or `.gguf` 1.58-bit weight file via zero-copy mmap
 * and initializes an event-driven SNN execution engine.
 *
 * Returns NULL on failure (query inferent_last_error() for details).
 */
InferentEngineHandle *inferent_engine_open(
    const char *weights_path,
    bool strict_alignment,
    size_t temporal_window
);

/** Closes and frees an engine handle. Safe to call with NULL. */
void inferent_engine_close(InferentEngineHandle *handle);

/** Returns the number of BitLinear + LIF layers, or 0 if handle is NULL. */
size_t inferent_engine_layer_count(const InferentEngineHandle *handle);

/** Returns the expected input feature width, or 0 if handle is NULL. */
size_t inferent_engine_input_dim(const InferentEngineHandle *handle);

/** Returns the output neuron width, or 0 if handle is NULL. */
size_t inferent_engine_output_dim(const InferentEngineHandle *handle);

/** Returns true if all mapped weight tensors and LIF buffers are 64-byte aligned. */
bool inferent_engine_is_cache_aligned(const InferentEngineHandle *handle);

/**
 * Resets all LIF membrane potentials, dynamic thresholds, and temporal ring buffer state.
 * Returns 0 on success, negative status code on error.
 */
int32_t inferent_engine_reset(InferentEngineHandle *handle);

/**
 * Executes one event-driven SNN + BitLinear forward step.
 *
 * Writes final layer synaptic currents into `output_ptr[0..output_len]` and, if
 * `metrics_out` is non-NULL, populates per-step sparsity and SIMD telemetry.
 *
 * Returns 0 on success, negative status code on error.
 */
int32_t inferent_engine_step(
    InferentEngineHandle *handle,
    const float *input_ptr,
    size_t input_len,
    float *output_ptr,
    size_t output_len,
    InferentExecutionMetrics *metrics_out
);

/**
 * Executes one purely event-driven sparse spike step (skipping zero-state inputs
 * even on Layer 0).
 *
 * Returns 0 on success, negative status code on error.
 */
int32_t inferent_engine_step_spikes(
    InferentEngineHandle *handle,
    const InferentSpikeEvent *spikes_ptr,
    size_t spikes_len,
    float *output_ptr,
    size_t output_len,
    InferentExecutionMetrics *metrics_out
);

#ifdef __cplusplus
}
#endif

#endif /* INFERENT_H */
