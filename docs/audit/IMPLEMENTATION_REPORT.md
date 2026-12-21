# R13 implementation and verification

| Area | Previous behavior | Changes and evidence |
| --- | --- | --- |
| ARM64 | Repeated weight expansion and activation traffic dominated feed-forward work. | `kernels.rs`, `kernels/stripes.rs`, `transformer.rs`, `pool.rs` and `scheduler.rs` prepare and dispatch grouped weights subject to resource checks. Earlier POCO CLI measurements show a 39.9% sustained decode gain over the rerun R12 baseline. |
| x86-64 | Quantized rows repeated minimum corrections. | `kernels_x86.rs` combines corrections for pairs of rows. Windows sustained decode rose 6.2% over R12. The short decode control fell 0.2%. |
| Generation | Single-step generation supplied the control. | `runner.rs`, `runner/lookup.rs`, `runtime.rs` and `sampler.rs` add bounded lookup, reporting and sampling changes. [R12](../MEDIMIND-20261220-r12.md) documents the repetitive-text case. R13 measurements disable lookup. |
| Packaging | The main release profile optimizes for speed. | `Cargo.toml` adds an opt-in compact profile. The default stays unchanged. See the size check below. |
| Android | Refreshes repeated the last result in history. A configured cache budget overstated memory in use. | `EngineScreen.java` and `EngineTurnResult.java` separate actual costs from limits and report setup time. `PocketNpuAndroidTests.java` checks parsing. See the [follow-up device checks](../design/ANDROID_UI_SPECIFICATION.md) for the updated screens. |
| Validation and delivery | Separate comparison scripts and desktop Java tests with assertions disabled. | `scripts/*compare*.py` add three-way checks and regression tests. `.github/workflows/ci.yml` runs discovery and enables Java assertions. `scripts/update_android.ps1` checks the signed package and engine before device replacement. |

## Measured Windows build sizes

Use `cargo build --locked --profile compact -p pocketnpu-cli`. This profile optimizes for size and uses full link-time optimization. It retains the CLI features and unwind behavior. The local Windows CLI decreased from 6,134,272 to 5,117,952 bytes (16.6%). These figures exclude the model and runtime allocations.

Both builds generated the same 220 token IDs, text and EOS stop on the R13 MediMind sustained prompt with greedy decoding. The compact self-test also passed. This single check does not establish compact throughput or parity for all model types. The app still uses the release profile.

## Checks completed locally

- 133 Rust tests, seven Python comparison tests, Rust formatting, Clippy on Windows and the ARM64 Android target, and the CLI self-test passed.
- The [R13 evidence](../MEDIMIND-20261220-r13.md) records 12 targeted Android tests and earlier real-device CLI runs. Device-side app testing is a separate step.
- Java assertions passed in host mode and in the additional parsing suite with a desktop JSON implementation. The signed APK, packaged AAR and native library passed the pre-install checks.

Use the [project workflow](../../AGENTS.md) for later updates. See the [gap analysis](GAP_ANALYSIS.md) for validation still needed before release.

## POCO update verification · 21 December 2026

The signed ARM64 development APK from [the R13 source update](https://github.com/Sharmapank-j/pocketnpu/commit/55069ea961a1a7fa9258a70d471afa2b8f6e1e5c) replaced the previous app in place on the POCO X4 Pro. The original install timestamp remained intact. Android reported version 0.1.1, code 9. The installed APK matched the local SHA-256 digest `5812c34d40854b1582df6210ad8add2cf862611cd3de744b7233815d044af9a4`. The public release assets were unchanged.

Android reported a successful cold activity start in 1,239 ms. This measures app launch only. The isolated `scripts/test_android_chat.ps1` check loaded the installed Java code and matching native library with MediMind v2 Q5_K_M. The engine returned 32 tokens and 32 streamed pieces. A second update check found the same APK and skipped installation. The application remained in the foreground.

The check used an isolated session to avoid changing saved chats. It did not verify the contents of existing conversations, dashboard rendering, accessibility or sustained in-app performance. The [source commit checks](https://github.com/Sharmapank-j/pocketnpu/actions/runs/50801365711) passed for Linux, Windows and the Android SDK and app.
