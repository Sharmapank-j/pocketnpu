# PocketNPU

[![Engine and app checks](https://github.com/Sharmapank-j/pocketnpu/actions/workflows/ci.yml/badge.svg)](https://github.com/Sharmapank-j/pocketnpu/actions/workflows/ci.yml)

**Run GGUF language models locally on ARM64 Android, Windows and Linux.**

PocketNPU is an independent Rust inference engine with portable CPU paths and specialized ARM64 and x86-64 kernels. Try the Android chat app, run the CLI, or integrate the engine through the [Android SDK](android/engine), [C API](include/pocketnpu.h) or [Python bindings](python/pocketnpu.py).

[Release v0.1.1](https://github.com/Sharmapank-j/pocketnpu/releases/tag/v0.1.1) Â· [Development benchmarks](docs/MEDIMIND-20261222-r16.md) Â· [Model compatibility](POCKETNPU_MODEL_COMPATIBILITY.md) Â· [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE)

## Android app

**[Download the chat app for Android 10+ ARM64](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.1/pocketnpu-app-0.1.1-android-arm64.apk)** Â· [APK checksum](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.1/pocketnpu-app-0.1.1-android-arm64.apk.sha256) Â· [App source and setup](android/app)

The sideload APK includes the inference engine. Select a local GGUF model after installation. The APK retains the Alpha.7 signing certificate for in-place updates.

## Engine downloads

| Platform | Run the CLI | Integrate the engine |
| --- | --- | --- |
| Android ARM64 | [CLI ZIP](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.1/pocketnpu-engine-0.1.1-android-arm64-cli.zip) | [AAR](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.1/pocketnpu-engine-0.1.1.aar) Â· [SDK ZIP](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.1/pocketnpu-engine-0.1.1-android-arm64-sdk.zip) Â· [Setup](android/engine) |
| Windows x64 | [CLI ZIP](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.1/pocketnpu-engine-0.1.1-windows-x64-cli.zip) | [C and Python SDK ZIP](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.1/pocketnpu-engine-0.1.1-windows-x64-sdk.zip) Â· [Setup](docs/WINDOWS-SDK.md) |
| Linux x86-64 | [Container](https://github.com/Sharmapank-j/pocketnpu/pkgs/container/pocketnpu) | `docker run --rm ghcr.io/sharmapank-j/pocketnpu:0.1.1 version` |

[All SHA-256 checksums](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.1/SHA256SUMS) Â· [AAR checksum](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.1/pocketnpu-engine-0.1.1.aar.sha256) Â· [Separate app and engine builds](docs/RELEASING.md)

## Try the CLI

Open PowerShell in the extracted Windows CLI folder. The self-test checks token generation with a small built-in model. Its output is synthetic.

```powershell
.\pocketnpu.exe run --self-test --max-tokens 8
```

To generate a reply, replace `model.gguf` with the path to your model.

```powershell
.\pocketnpu.exe run --model "model.gguf" --prompt "What is the capital of France?" --max-tokens 32
```

On Android, use `./pocketnpu` in place of `.\pocketnpu.exe`.

## GitHub Packages

The Linux image runs as a non-root user. Mount a readable model directory with `-v "$PWD/models:/models:ro"` or [build locally](Dockerfile).

Android projects using GitHub Packages can resolve `com.pocketnpu:pocketnpu-engine:0.1.1` from `https://maven.pkg.github.com/sharmapank-j/pocketnpu` with GitHub package read access. The standalone AAR above includes the same Java and JNI libraries and requires no GitHub login. Choose one integration method to avoid duplicate classes.

## Release status

This is an experimental inference engine. The full 35B checkpoint still needs end-to-end validation. The 8.01 GiB test used a generated 12-layer fixture. The historical benchmark report includes earlier builds and different workloads. A consistent speed advantage over llama.cpp has yet to be demonstrated.

Dense chat uses classifier labels for photos. The experimental hybrid pipeline supports compatible vision projectors. Hardware detection alone does not enable accelerated model execution.

## Engine measurements

The [R16 development comparison](docs/MEDIMIND-20261222-r16.md) tested MediMind v2 Q5_K_M on CPU. Rates are median tokens per second across three rotating rounds. The downloads above remain at v0.1.1.

| Workload | PocketNPU R16 | llama.cpp | Relative speed |
| --- | ---: | ---: | ---: |
| Windows decode, 220 tokens | 27.40 | 25.41 | +7.8% |
| POCO decode, 201 tokens | 11.89 | 11.26 | +5.6% |
| Windows prefill, 97 tokens | 307.87 | 305.13 | +0.9% |
| POCO prefill, 97 tokens | 36.29 | 31.83 | +14.0% |

R16 led llama.cpp by 7.8% on Windows and 5.6% on the POCO for sustained CPU decoding. Both fell short of the 20–30% target. Windows reported no performance limits in the samples. The POCO lowered its CPU ceiling during both the main comparison and a repeat with longer breaks. Text and decode steps matched llama.cpp within each platform. Long continuations differed across platforms.

In a separate two-pair POCO check after cooling, all 76 samples showed the full CPU ceiling. R16 led by 4.5% at 11.77 versus 11.26 tokens/s.

See the [development status](docs/audit/CURRENT_STATUS.md), [implementation and test report](docs/audit/IMPLEMENTATION_REPORT.md) and [update workflow](AGENTS.md).

## Engine features

- **CPU kernels** use ARM64 DotProd and x86-64 AVX2/FMA for supported quantization formats, including Q4_K, Q5_K and Q6_K.
- **Model inspection** identifies GGUF shards, vision projectors and companion files. PocketNPU also reads SafeTensors and ONNX headers for inspection.
- **Memory management** streams model data from storage and caches experts for experimental mixture-of-experts inference.
- **Hardware reports** distinguish detected accelerators from verified execution backends. Run `pocketnpu hw-report` to inspect your device.
- **Application interfaces** support local generation, embeddings and streaming. The HTTP server exposes OpenAI-compatible endpoints.

## Build and test

<details>
<summary>Rust workspace and Python bindings</summary>

```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release -p pocketnpu-jni -p pocketnpu-cli
python python/pocketnpu.py
```

Run a local smoke test with `cargo run --release -p pocketnpu-cli -- run --self-test --max-tokens 8`. For real inference supply `--model model.gguf --prompt "Hello"` in place of `--self-test`. Optional checkpoint tests use `POCKETNPU_TEST_MTP` and `POCKETNPU_TEST_MMPROJ`.

</details>

<details>
<summary>Android engine AAR, signed APK and regression tests</summary>

```powershell
# Windows with JDK 17+, Android SDK platform 35, build-tools 35 or 36 and the Android NDK
rustup target add aarch64-linux-android
cargo clippy --target aarch64-linux-android -p pocketnpu-hw -p pocketnpu-core -p pocketnpu-jni -p pocketnpu-cli --all-targets -- -D warnings
powershell -ExecutionPolicy Bypass -File scripts/build_android_apk.ps1
```
Run `android/tests/PocketNpuAndroidTests.java` against `android/build/app/pocketnpu-engine.jar` (`--host` on desktop JVM and via `d8` + `app_process` on Android).

</details>

## Third-Party Notices

The bundled SqueezeNet 1.1 fallback classifier uses TorchVision's ImageNet-1K SqueezeNet 1.1 weights converted to FP16. See [crates/pocketnpu-core/assets/NOTICE.txt](crates/pocketnpu-core/assets/NOTICE.txt).
