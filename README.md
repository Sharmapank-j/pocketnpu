# PocketNPU

ARM-first local inference for GGUF models, written in Rust. Run the engine from the command line, try it in the Android chat app, or integrate it through the [Android SDK](android/engine), [C API](include/pocketnpu.h) or [Python bindings](python/pocketnpu.py).

[Download alpha.7](https://github.com/Sharmapank-j/pocketnpu/releases/tag/v0.1.0-alpha.7) · [Device benchmarks](#alpha7-android-measurements) · [Model compatibility](POCKETNPU_MODEL_COMPATIBILITY.md) · [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE)

## Downloads

| Platform | Artifact | First step |
| --- | --- | --- |
| Android 10+ ARM64 | Debug-signed preview APK | Install and select a compatible local GGUF file |
| Android ARM64 | CLI ZIP | Extract, copy the binary to a writable executable directory and run `./pocketnpu version` |
| Windows x64 | CLI ZIP | Extract and run `.\pocketnpu.exe version` in PowerShell |
| Android SDK | [ARM64 AAR](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.0-alpha.7/pocketnpu-engine-0.1.0-alpha.7.aar) | Copy to `app/libs` and add `implementation(files("libs/pocketnpu-engine-0.1.0-alpha.7.aar"))` |
| Linux x86-64 | [CLI container](https://github.com/Sharmapank-j/pocketnpu/pkgs/container/pocketnpu) | Run `docker run --rm ghcr.io/sharmapank-j/pocketnpu:0.1.0-alpha.7 version` |

Verify the AAR with its companion `.sha256` file and the other downloads with `SHA256SUMS` on the release page. Language model weights are supplied separately.

## GitHub Packages

The Linux image runs as a non-root user. Mount a readable model directory with `-v "$PWD/models:/models:ro"` or [build locally](Dockerfile).

Android projects using GitHub Packages can resolve `com.pocketnpu:pocketnpu-engine:0.1.0-alpha.7` from `https://maven.pkg.github.com/sharmapank-j/pocketnpu` with GitHub package read access. The standalone AAR above includes the same Java and JNI libraries and requires no GitHub login. Choose one integration method to avoid duplicate classes.

## Release status

This is an experimental inference engine. The full 35B checkpoint still needs end-to-end validation. The 8.01 GiB test used a generated 12-layer fixture. The historical benchmark report includes earlier builds and different workloads. A consistent speed advantage over llama.cpp has yet to be demonstrated.

Dense chat uses classifier labels for photos. The experimental hybrid pipeline supports compatible vision projectors. Hardware detection alone does not enable accelerated model execution.

## Alpha.7 Android measurements

On 13 December 2026 the POCO X4 Pro ran the same Medimind v2 Q5_K_M GGUF with both engines. Each row shows the median of two runs per engine, alternating execution order after warm-up. Both used greedy sampling, raw prompts, F16 KV and a 256-token context. PocketNPU used its scheduler. llama.cpp used two performance cores and automatic Flash Attention.

| Input → requested output tokens | PocketNPU decode (tok/s) | llama.cpp decode (tok/s) | PocketNPU / llama.cpp wall time (s) | Matching text |
|---|---:|---:|---:|---:|
| 5 → 32 | 7.64 | 9.55 | 5.33 / 6.51 | 2/2 |
| 5 → 128 | 6.98 | 8.53 | 19.47 / 18.48 | 0/2 |
| 97 → 16 | 6.67 | 8.77 | 8.71 / 9.12 | 0/2 |

Wall time includes process startup, model loading and ADB. CPU frequency limits varied from 1.52 to 2.21 GHz. The longer cases generated different text, so these timings do not establish numerical parity. The [comparison script](scripts/android_compare.py) records commands, hashes, output and device conditions.

Model SHA-256, PocketNPU CLI SHA-256 and llama-completion SHA-256, respectively.

```
c9d54f3d91224aa2390cc9cb1ac4a9a76c63b7717841128fed689fe33248a84e
2d9d70ba0d315fe1b5014380b18ef40df11993764bbdb358bd64d2cc16bddb8b
dadf6f1e0bff4b72621878cd1a966addb843cb7952cd9a4fc83f0ed4341ad296
```

## Core Engine Highlights (`0.1.0-alpha.7`)

- **Cross-Platform Runtime (`pocketnpu-hw`, `backend.rs`, `graph.rs`, `distributed.rs`):**
  - Probes ARM64 ISA (`neon`, `fp16`, `dotprod`, `i8mm`, `sve`), `x86_64` CPUID (`sse42`, `avx2`, `fma`, `f16c`, `avx512*`), RISC-V (`rvv`), Windows/Linux/macOS memory & mounts, thermals, and dynamic accelerators (`Vulkan`, `OpenCL`, `CUDA`, `ROCm`, `Metal`, `OpenVINO`, `Qualcomm QNN`).
  - Explicitly distinguishes **`VerifiedExecution`**, **`HardwarePresentProbeOnly`**, and **`Unsupported`** — never faking unavailable GPU/NPU acceleration.
- **Multi-Target SIMD Kernels (`kernels.rs`, `kernels_iq.rs`, `kernels_x86.rs`):**
  - **ARM64 DotProd (`vdotq_s32`):** `Q4_0`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`–`Q6_K`, `IQ4_NL`, `IQ4_XS` (`53.41 GFLOPS` `M=32` `Q4_K` on SM6375 big cores).
  - **`x86_64` AVX2 + FMA:** Runtime-detected `f32`, `rmsnorm`, `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K` (`47.35 GOPS` `M=1`, `49.07 GFLOPS` `M=32` on i5-13450HX).
- **Multi-Component GGUF & Extensible Format Support (`bundle.rs`, `model_format.rs`, `gguf.rs`):**
  - Auto-pairs primary models, `split.no`/`split.count` shards, `mmproj`, embedded/external `MTP`, and `PLE`/Engram tables; flags redundant external MTP; inspect SafeTensors & ONNX headers safely without loading weights into RAM.
- **Out-of-Core `>RAM` Inference & Expert Caching (`storage_provider.rs`, `expert_store.rs`, `tensor_store.rs`, `hybrid_moe.rs`):**
  - Executes `8.01 GiB` `qwen4exp` + `1.664 GiB mmproj-F32` on a `5.31 GiB` POCO X4 Pro at `241.4–421.0 MiB` `peak_VmHWM` (`0 KiB` ZRAM swap) using 4 KiB-aligned `.pnpu-exp` stores, LRU/LFU `ExpertCachePool`, predictive prefetch, sequential phased ViT unload, and `MtpPolicy::Auto`.
- **Unified Interfaces (`pocketnpu-cli`, `serve.rs`, `pocketnpu.h`, `pocketnpu.py`, `pocketnpu-engine.jar`):**
  - CLI (`hw-report`, `backends`, `plan`, `bench`, `inspect`, `run`, `embed`, `image`, `serve`, `version`), Bearer-gated OpenAI HTTP endpoints (including `/v1/embeddings`), stateful streaming/cancellable C ABI & Python SDK, and UI-free Android Engine JAR.

---

## Quick Verification & Build Commands

### Rust Workspace & Python SDK (`Windows` / `Linux` / `macOS`)
```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --target aarch64-linux-android -p pocketnpu-hw -p pocketnpu-core -p pocketnpu-jni -p pocketnpu-cli --all-targets -- -D warnings
cargo test --workspace
cargo build --release -p pocketnpu-jni -p pocketnpu-cli
python python/pocketnpu.py
```

Run a local smoke test with `cargo run --release -p pocketnpu-cli -- run --self-test --max-tokens 8`. For real inference supply `--model model.gguf --prompt "Hello"` in place of `--self-test`. Optional checkpoint tests use `POCKETNPU_TEST_MTP` and `POCKETNPU_TEST_MMPROJ`.

### Android Engine JAR + Signed APK + Regression Tests (`scripts/build_android_apk.ps1`)
```powershell
# Windows with JDK 17+, Android SDK platform 35, build-tools 35 or 36 and the Android NDK
rustup target add aarch64-linux-android
powershell -ExecutionPolicy Bypass -File scripts/build_android_apk.ps1
```
Run `android/tests/PocketNpuAndroidTests.java` against `pocketnpu-engine.jar` (`--host` on desktop JVM and via `d8` + `app_process` on Android).

---

## Core Engine Engineering Deliverables (Section 27)

- [POCKETNPU_ENGINE_AUDIT.md](POCKETNPU_ENGINE_AUDIT.md)
- [POCKETNPU_ENGINE_ARCHITECTURE.md](POCKETNPU_ENGINE_ARCHITECTURE.md)
- [POCKETNPU_BACKEND_SPECIFICATION.md](POCKETNPU_BACKEND_SPECIFICATION.md)
- [POCKETNPU_MEMORY_ARCHITECTURE.md](POCKETNPU_MEMORY_ARCHITECTURE.md)
- [POCKETNPU_STORAGE_STREAMING.md](POCKETNPU_STORAGE_STREAMING.md)
- [POCKETNPU_MODEL_COMPATIBILITY.md](POCKETNPU_MODEL_COMPATIBILITY.md)
- [POCKETNPU_HARDWARE_COMPATIBILITY.md](POCKETNPU_HARDWARE_COMPATIBILITY.md)
- [POCKETNPU_SECURITY_REPORT.md](POCKETNPU_SECURITY_REPORT.md)
- [POCKETNPU_BENCHMARK_REPORT.md](POCKETNPU_BENCHMARK_REPORT.md)
- [POCKETNPU_35B_FEASIBILITY.md](POCKETNPU_35B_FEASIBILITY.md)
- [POCKETNPU_ENGINE_API.md](POCKETNPU_ENGINE_API.md)
- [POCKETNPU_DEVELOPMENT_ROADMAP.md](POCKETNPU_DEVELOPMENT_ROADMAP.md)

## Third-Party Notices

The bundled SqueezeNet 1.1 fallback classifier uses TorchVision's ImageNet-1K SqueezeNet 1.1 weights converted to FP16. See [crates/pocketnpu-core/assets/NOTICE.txt](crates/pocketnpu-core/assets/NOTICE.txt) and [android/app/src/main/res/raw/vision_notice.txt](android/app/src/main/res/raw/vision_notice.txt).
