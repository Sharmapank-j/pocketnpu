# PocketNPU

**Run GGUF language models locally on ARM64 Android, Windows and Linux.**

PocketNPU is an ARM-first inference engine written in Rust. Try the Android chat app, run the CLI, or integrate the engine through the [Android SDK](android/engine), [C API](include/pocketnpu.h) or [Python bindings](python/pocketnpu.py).

[Release v0.1.0](https://github.com/Sharmapank-j/pocketnpu/releases/tag/v0.1.0) · [Benchmarks](docs/MEDIMIND-MATRIX-20261217.md) · [Model compatibility](POCKETNPU_MODEL_COMPATIBILITY.md) · [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE)

## Android app

**[Download the chat app for Android 10+ ARM64](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.0/pocketnpu-app-0.1.0-android-arm64.apk)** · [APK checksum](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.0/pocketnpu-app-0.1.0-android-arm64.apk.sha256) · [App source and setup](android/app)

The sideload APK includes the inference engine. Select a local GGUF model after installation. The APK retains the Alpha.7 signing certificate for in-place updates.

## Engine downloads

| Platform | Run the CLI | Integrate the engine |
| --- | --- | --- |
| Android ARM64 | [CLI ZIP](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.0/pocketnpu-engine-0.1.0-android-arm64-cli.zip) | [AAR](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.0/pocketnpu-engine-0.1.0.aar) · [SDK ZIP](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.0/pocketnpu-engine-0.1.0-android-arm64-sdk.zip) · [Setup](android/engine) |
| Windows x64 | [CLI ZIP](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.0/pocketnpu-engine-0.1.0-windows-x64-cli.zip) | [C and Python SDK ZIP](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.0/pocketnpu-engine-0.1.0-windows-x64-sdk.zip) · [Setup](docs/WINDOWS-SDK.md) |
| Linux x86-64 | [Container](https://github.com/Sharmapank-j/pocketnpu/pkgs/container/pocketnpu) | `docker run --rm ghcr.io/sharmapank-j/pocketnpu:0.1.0 version` |

[All SHA-256 checksums](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.0/SHA256SUMS) · [AAR checksum](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.0/pocketnpu-engine-0.1.0.aar.sha256) · [Separate app and engine builds](docs/RELEASING.md)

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

Android projects using GitHub Packages can resolve `com.pocketnpu:pocketnpu-engine:0.1.0` from `https://maven.pkg.github.com/sharmapank-j/pocketnpu` with GitHub package read access. The standalone AAR above includes the same Java and JNI libraries and requires no GitHub login. Choose one integration method to avoid duplicate classes.

## Release status

This is an experimental inference engine. The full 35B checkpoint still needs end-to-end validation. The 8.01 GiB test used a generated 12-layer fixture. The historical benchmark report includes earlier builds and different workloads. A consistent speed advantage over llama.cpp has yet to be demonstrated.

Dense chat uses classifier labels for photos. The experimental hybrid pipeline supports compatible vision projectors. Hardware detection alone does not enable accelerated model execution.

## Current engine measurements

The [17 December Windows and POCO comparison](docs/MEDIMIND-MATRIX-20261217.md) covers the latest development kernels, the 128-token repeated test and a longer Windows output difference. The [earlier Q5_K report](docs/MEDIMIND-Q5-20261217.md) records the previous numerical fixes. These measurements apply to development builds.

## Alpha.7 Android measurements

On 13 December 2026 the POCO X4 Pro ran the same Medimind v2 Q5_K_M GGUF with both engines. Each row shows the median of two runs per engine, alternating execution order after warm-up. Both used greedy sampling, raw prompts, F16 KV and a 256-token context. PocketNPU used its scheduler. llama.cpp used two performance cores and automatic Flash Attention.

| Input → requested output tokens | PocketNPU decode (tok/s) | llama.cpp decode (tok/s) | PocketNPU / llama.cpp wall time (s) | Matching text |
|---|---:|---:|---:|---:|
| 5 → 32 | 7.64 | 9.55 | 5.33 / 6.51 | 2/2 |
| 5 → 128 | 6.98 | 8.53 | 19.47 / 18.48 | 0/2 |
| 97 → 16 | 6.67 | 8.77 | 8.71 / 9.12 | 0/2 |

Wall time includes process startup, model loading and ADB. CPU frequency limits varied from 1.52 to 2.21 GHz. The longer cases generated different text, so these timings do not establish numerical parity. The [comparison script](scripts/android_compare.py) records commands, hashes, output and device conditions.

<details>
<summary>SHA-256 hashes of the model and benchmark binaries</summary>

In order, the hashes identify the Medimind GGUF, PocketNPU CLI and llama-completion used for these measurements.

```
c9d54f3d91224aa2390cc9cb1ac4a9a76c63b7717841128fed689fe33248a84e
2d9d70ba0d315fe1b5014380b18ef40df11993764bbdb358bd64d2cc16bddb8b
dadf6f1e0bff4b72621878cd1a966addb843cb7952cd9a4fc83f0ed4341ad296
```

</details>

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
