# PocketNPU Public Engine API & SDK Specification (`POCKETNPU_ENGINE_API.md`)

**Version:** `0.1.0-alpha.5`  
**C Header:** [include/pocketnpu.h](include/pocketnpu.h) | **Rust C ABI:** [c_api.rs](crates/pocketnpu-jni/src/c_api.rs) | **Python SDK:** [pocketnpu.py](python/pocketnpu.py)  
**HTTP Server:** [serve.rs](crates/pocketnpu-cli/src/serve.rs) | **CLI:** [main.rs](crates/pocketnpu-cli/src/main.rs) | **Android Java SDK:** `android/engine` (`pocketnpu-engine.jar`)

---

## 1. Stable C / C++ ABI (`include/pocketnpu.h`)

All returned `char*` strings MUST be freed via `pocketnpu_free_string(ptr)` (except `pocketnpu_version()`, which returns static memory). Thread-local failures record diagnostics retrievable via `pocketnpu_last_error_copy()`.

| Function | Signature / Role | Thread Safety & Lifetime |
|---|---|---|
| `pocketnpu_version` | `const char* pocketnpu_version(void)` | Static C string; do not free. |
| `pocketnpu_last_error_copy` | `char* pocketnpu_last_error_copy(void)` | Thread-local error copy (`NULL` when clear); free non-`NULL`. |
| `pocketnpu_hw_report_json` | `char* pocketnpu_hw_report_json(void)` | Cross-platform CPU/RAM/storage/thermal/accelerator probe JSON. |
| `pocketnpu_backends_json` | `char* pocketnpu_backends_json(void)` | Lists `VerifiedExecution`, `HardwarePresentProbeOnly`, and `Unsupported` backends. |
| `pocketnpu_inspect_model_json` | `char* pocketnpu_inspect_model_json(const char* config_or_path)` | Inspects GGUF bundle JSON, single GGUF path, `.safetensors`, or `.onnx` without full-RAM load. |
| `pocketnpu_bench_quant_json` | `char* pocketnpu_bench_quant_json(uint8_t quick)` | Executes quantized parity checks & SIMD GOPS suite. |
| `pocketnpu_bench_vulkan_json` | `char* pocketnpu_bench_vulkan_json(void)` | Runs Vulkan 1.1 parity & `M=1..256` CPU-vs-GPU sweep. |
| `pocketnpu_generate_json` | `char* pocketnpu_generate_json(path, prompt, max_tok, ctx, temp)` | Legacy single-shot GGUF (or synthetic self-test when `path == NULL`) generator. |
| `pocketnpu_session_open` | `PocketNpuSession* pocketnpu_session_open(const char* cfg_json)` | Opens persistent stateful dense/hybrid session (`NULL` on error). |
| `pocketnpu_session_generate_json` | `char* pocketnpu_session_generate_json(sess, req_json)` | Turn generation reusing prefix KV state (`{"generation": ..., "schedule": ..., "bundle": ...}`). |
| `pocketnpu_session_generate_stream` | `char* pocketnpu_session_generate_stream(sess, req_json, cb, user_data)` | Invokes `pocketnpu_token_cb(piece, user_data)` per UTF-8 piece; non-zero return triggers cooperative cancel. |
| `pocketnpu_session_cancel` | `void pocketnpu_session_cancel(PocketNpuSession* sess)` | Lock-free cancellation (`AtomicBool`) interruptible from another thread. |
| `pocketnpu_session_embed_json` | `char* pocketnpu_session_embed_json(sess, input_utf8, normalize)` | Extracts L2-normalized dense or hybrid hidden-state embeddings (`{"dims":..., "embedding":[...]}`). |
| `pocketnpu_session_metrics_json` | `char* pocketnpu_session_metrics_json(PocketNpuSession* sess)` | Returns live `SessionMetricsSnapshot` (`profile`, `memory_mode`, `tensor_store`, `host_available_mib`). |
| `pocketnpu_session_free` / `pocketnpu_free_string` | Destructors | Safe no-ops on `NULL`. |

---

## 2. Zero-Dependency Python SDK (`python/pocketnpu.py`)

Verified live on Windows `x86_64` against `pocketnpu_jni.dll` (`5,497,344 B`):
- `PocketNPU(lib_path=None)`: `version()`, `last_error()`, `hw_report()`, `backends()`, `inspect_model(...)`, `bench_quant(quick=True)`, `bench_vulkan()`, `open_session(config)`, `generate(...)`.
- `PocketNPUSession`: Context manager supporting `generate(..., on_token=cb)` (returning `False` cancels cleanly mid-stream, verified `len: 2, stop: cancelled`), `embed(text, normalize=True)`, `metrics()`, `cancel()`, `close()`.

---

## 3. CLI, OpenAI HTTP Server & Android Java Engine SDK

- **CLI Subcommands (`pocketnpu`):** `hw-report`, `backends`, `plan`, `bench`, `inspect`, `run`, `embed`, `image`, `serve`, `version`.
- **OpenAI HTTP API (`serve.rs`, Bearer-gated):**
  - `GET /health` -> `200 OK`
  - `GET /v1/models` -> Bearer-authenticated model list (`401` unauthenticated)
  - `POST /v1/chat/completions` & `POST /v1/completions` (streaming SSE + non-streaming)
  - `POST /v1/embeddings` -> Bearer-authenticated L2-normalized embedding vector endpoint (unit-tested `200 OK` & non-empty vector)
- **Android Engine (`android/engine` -> `pocketnpu-engine.jar`, `60,757 B`):**
  14 pure engine Java classes (`PocketNpuNative`, `PocketNpuEngine`, `BundleSpec`, `BundleSource`, `BundleInspectResult`, `OperatingProfile`, `MtpPolicy`, `EngineTurnRequest`, `EngineTurnResult`, `EngineCallbacks`, `HardwareDiagnostics`, `StorageInspector`, `VisionPreprocessor`, `LocalOpenAiServer`) with verified zero `com.pocketnpu.app` / `android.widget.*` imports (`PocketNpuAndroidTests`).
