#ifndef POCKETNPU_H
#define POCKETNPU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque stateful inference session handle (supports out-of-core bundles, streaming, and embeddings). */
typedef struct PocketNpuSession PocketNpuSession;

/**
 * Streaming token callback invoked for each generated UTF-8 piece.
 * Return 0 to continue generation, or any non-zero value to request graceful cancellation.
 */
typedef int (*pocketnpu_token_cb)(const char* token_utf8, void* user_data);

/**
 * Return static NUL-terminated PocketNPU library version string.
 * Caller MUST NOT pass this pointer to pocketnpu_free_string().
 */
const char* pocketnpu_version(void);

/**
 * Return thread-local copy of the last C API error string (or NULL if no error recorded).
 * Caller MUST free any non-NULL pointer with pocketnpu_free_string().
 */
char* pocketnpu_last_error_copy(void);

/**
 * Probe cross-platform hardware (CPU topology, ISA flags across ARM/x86/RISC-V, RAM/swap,
 * storage mounts, thermal, and GPU/DSP/NPU runtimes). Free with pocketnpu_free_string().
 */
char* pocketnpu_hw_report_json(void);

/**
 * Enumerate verified, probe-only, and unsupported execution backends on the current host.
 * Caller MUST free the returned pointer with pocketnpu_free_string().
 */
char* pocketnpu_backends_json(void);

/**
 * Inspect a single model path OR multi-component GGUF bundle JSON descriptor without loading
 * full weights into RAM (`GGUF`, `SafeTensors`, `ONNX`). Free with pocketnpu_free_string().
 */
char* pocketnpu_inspect_model_json(const char* config_json_or_path_utf8);

/**
 * Execute live CPU quantized parity checks and SIMD throughput microbenchmarks (`quick != 0` runs fast sweep).
 * Caller MUST free the returned pointer with pocketnpu_free_string().
 */
char* pocketnpu_bench_quant_json(uint8_t quick);

/**
 * Execute live Vulkan 1.1 compute shader parity checks and CPU-vs-Vulkan crossover sweep,
 * returning a heap-allocated NUL-terminated JSON bundle (`text`, `json_pretty`, `report`).
 * Caller MUST free the returned pointer with pocketnpu_free_string().
 */
char* pocketnpu_bench_vulkan_json(void);

/**
 * Run single-shot streaming inference on a mapped GGUF model (or synthetic self-test when
 * gguf_path_utf8 is NULL or empty) and return a heap-allocated NUL-terminated JSON bundle.
 * Caller MUST free the returned pointer with pocketnpu_free_string().
 */
char* pocketnpu_generate_json(
    const char* gguf_path_utf8,
    const char* prompt_utf8,
    uint32_t max_tokens,
    uint32_t context_len,
    float temperature
);

/**
 * Open a reusable stateful `PocketNpuSession*` from JSON `config_json_utf8`
 * (`{"paths":[...],"mmproj_path":"...","mtp_path":"...","exp_store_path":"...","profile":"automatic",...}`).
 * Returns NULL on failure (inspect via pocketnpu_last_error_copy()).
 */
PocketNpuSession* pocketnpu_session_open(const char* config_json_utf8);

/**
 * Run a stateful generation turn (`{"prompt":"...", "raw":true, "max_tokens":64, "temperature":0.0, ...}`)
 * and return telemetry JSON. Caller MUST free with pocketnpu_free_string().
 */
char* pocketnpu_session_generate_json(PocketNpuSession* session, const char* request_json_utf8);

/**
 * Run a streaming generation turn invoking `callback(token_utf8, user_data)` per emitted piece.
 * Returns telemetry JSON. Caller MUST free with pocketnpu_free_string().
 */
char* pocketnpu_session_generate_stream(
    PocketNpuSession* session,
    const char* request_json_utf8,
    pocketnpu_token_cb callback,
    void* user_data
);

/** Request lock-free cancellation for an in-flight generation call on `session`. */
void pocketnpu_session_cancel(PocketNpuSession* session);

/**
 * Extract dense/hybrid hidden-state embedding JSON (`{"dims":...,"normalized":...,"embedding":[...]}`)
 * for `input_utf8`. Caller MUST free with pocketnpu_free_string().
 */
char* pocketnpu_session_embed_json(
    PocketNpuSession* session,
    const char* input_utf8,
    uint8_t normalize
);

/**
 * Query live session telemetry (`profile`, `memory_mode`, `tensor_store`, `host_available_mib`).
 * Caller MUST free with pocketnpu_free_string().
 */
char* pocketnpu_session_metrics_json(PocketNpuSession* session);

/** Destroy and reclaim all memory owned by `session` (safe no-op when NULL). */
void pocketnpu_session_free(PocketNpuSession* session);

/**
 * Free a heap-allocated string previously returned by PocketNPU C API functions.
 * Safe no-op when ptr is NULL.
 */
void pocketnpu_free_string(char* ptr);

#ifdef __cplusplus
}
#endif

#endif /* POCKETNPU_H */
