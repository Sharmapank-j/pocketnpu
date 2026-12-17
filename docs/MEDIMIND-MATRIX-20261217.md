# Medimind matrix and feed-forward measurements, 17 December 2026

The new kernels improved PocketNPU's own throughput. They did not establish a substantial sustained decode lead over llama.cpp. Five-token Windows prefill was faster, while the 97-token Windows prompt remains a major bottleneck. Keep the longer-generation mismatch open.

## Repeated decoding

Four extra pairs used the same five input tokens and 128 output tokens in fresh processes with alternating order. All eight pairs across both devices matched trimmed reference text and completed the same number of steps. These are repeated independent generations, so this measures throughput under repeated use with process restarts. It does not simulate one uninterrupted multi-turn session.

| Device | PocketNPU runs, tok/s | llama.cpp runs, tok/s | Medians, tok/s | Gap |
| --- | --- | --- | --- | ---: |
| Windows | 25.22 / 25.83 / 25.34 / 26.11 | 25.24 / 26.12 / 25.58 / 25.80 | 25.59 / 25.69 | -0.4% |
| POCO | 8.33 / 7.80 / 7.75 / 7.69 | 9.06 / 8.39 / 8.32 / 8.19 | 7.77 / 8.36 | -7.0% |

A short ARM unit-test run took place during the POCO repeated series. Treat its timing as approximate. The original paired suite below ran separately from the device tests. Windows repeated medians were within 1% of the reference. The POCO trailed by about 7%.

## Matched CPU workloads

Each cell lists PocketNPU first, then llama.cpp. Rates are tokens per second and gaps are relative to llama.cpp. All 12 pairs across these workloads matched on prompt length, requested decode length and trimmed text. Wall seconds include startup, model loading, in-process warm-up when enabled and ADB on Android.

| Device | Case | Prefill | Gap | Decode | Gap | Wall seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Windows | short_32 | 109.90 / 85.09 | +29.2% | 23.22 / 24.72 | -6.1% | 2.16 / 2.23 |
| Windows | short_128 | 101.15 / 88.82 | +13.9% | 23.43 / 25.25 | -7.2% | 6.28 / 5.99 |
| Windows | inventory_16 | 173.08 / 289.25 | -40.2% | 26.19 / 27.16 | -3.6% | 1.85 / 1.75 |
| POCO | short_32 | 19.96 / 23.08 | -13.5% | 11.44 / 11.42 | +0.2% | 3.71 / 5.35 |
| POCO | short_128 | 16.49 / 21.11 | -21.9% | 8.93 / 9.57 | -6.6% | 15.28 / 16.33 |
| POCO | inventory_16 | 29.01 / 27.79 | +4.4% | 9.24 / 9.53 | -3.1% | 5.72 / 7.96 |

Two alternating pairs per case are a snapshot. The short cases share one five-token prompt, so their prefill rates are especially sensitive to timing noise. Inventory uses 97 input tokens. The POCO CPU 6 maximum fell from 2.208 GHz to 1.517 GHz over the full suite. These are sampled ceilings. Actual clock speeds were not recorded.

### Longer output and stopping behavior

The additional 224-token request did not produce equal full workloads. The benchmark keeps its decode ratio unset in these cases.

- Windows returned 224 tokens in PocketNPU. The reference reported 220 decode steps and ended early. The first 649 characters matched before the responses diverged. The previous PocketNPU executable produced the same 224 token IDs as this build. The apparent 26.53 versus 25.41 tok/s difference cannot establish a speed win.
- On POCO the two full responses agreed for 923 characters. PocketNPU stopped at EOS after 201 tokens. The reference reported 201 decode steps and printed an extra end-of-text marker. The harness retains this display difference. Rates were 8.18 and 8.62 tok/s respectively.

## Comparison with the previous PocketNPU build

The prior baseline was the local release at [f59130d](https://github.com/Sharmapank-j/pocketnpu/commit/f59130dabd6bd4697da37b2d21913603152bc79b). Direct trials alternated builds and preserved all output IDs for each case. Read each row independently from the paired suite above.

| Device | Case | Runs per version | Prefill tok/s | Change | Decode tok/s | Change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Windows | short_32 | 2 | 83.39 to 113.51 | +36.1% | 22.90 to 24.46 | +6.8% |
| Windows | inventory_16 | 2 | 128.34 to 171.66 | +33.7% | 25.71 to 27.02 | +5.1% |
| POCO | short_32 | 4 | 19.68 to 19.82 | +0.7% | 11.05 to 11.47 | +3.8% |

POCO CPU 6 was capped at 2.208 GHz throughout the direct comparisons. Two alternatives with finer-grained work sharing or different scale unpacking slowed decode to about 10.5 to 10.6 tok/s. Neither was retained.

## Implementation and validation

- x86-64 uses AVX2 for full activation blocks, precomputes 16- and 32-element sums, and reuses aligned inputs across weight rows. AVX-VNNI folds the signed word multiply and accumulation when supported. AVX2 remains available on compatible older CPUs. The extra scratch block costs 320 bytes per 256 activation values on top of the general buffer.
- ARM64 writes single-token Q5_K activations straight into the compact format for eligible unmixed projections, shares the result between feed-forward gate and up weights, and dispatches Q6_K once per contiguous row range. Long Q6_K rows skip next-row prefetch. Static assignment remains on the two performance cores.
- The workspace passed 117 host tests. Tests cover scalar rounding, tail blocks, exact VNNI and AVX2 projection agreement and differing batch sizes. The POCO ran 30 selected ARM64 tests with 60 filtered out. Both Clippy targets passed with warnings denied. Formatting and whitespace checks passed.
- The signed development APK replaced the existing installation in place. The package retained its original install timestamp. A cold launch succeeded. The chat smoke test verified the installed APK hash, loaded its Java classes and corresponding JNI library in a separate Android process, and streamed 32 Medimind tokens. The test avoids user chat history and does not exercise the visible chat controls. CLI benchmarks exclude UI costs.

## Reproduction

Use the same Medimind v2 Q5_K_M GGUF, raw prompts, context 256, greedy sampling, repetition penalty 1 and F16 KV. GPU offload was disabled. Both suites warmed each engine in an extra eight-token process. The Windows reference also used its normal in-process warm-up. The Android reference used no in-process warm-up. Compare within each platform.

- Windows ran on the Core i5-13450HX with llama.cpp 9ae73e68f. Run `python scripts/windows_compare.py --model MODEL --threads 6 --cpu-mask 555 --reference-warmup --sustained --pairs 2 --output windows.json`.
- POCO X4 Pro used the existing Android llama-completion build. Run `python scripts/android_compare.py --serial DEVICE --model MODEL --pocketnpu ENGINE --llama REFERENCE --threads 2 --cpu-mask c0 --sustained --pairs 2 --output poco.json`. Supply device-side paths for the binaries and GGUF.
- To reproduce the repeated series use `--case short_128 --pairs 4` with a new output filename. To check an installed local APK use `scripts/test_android_chat.ps1 -DeviceId DEVICE -Model /sdcard/Download/medimind-v2-q5_k_m.gguf` after building and installing it with the project script.
- SHA-256 for the model is `c9d54f3d91224aa2390cc9cb1ac4a9a76c63b7717841128fed689fe33248a84e`. The Windows and Android CLIs were `1fea4156268483dd934e6500a1c183e6ad5f227cc21e9cafd3c9e460462cea51` and `f7dba766a6d4410aee2ba4b86825fcf054080e1f1092c6decb8208bb74f4eaf9`. The local APK was `f510e64d2e0ec70c0d5a0687267cf80d68abd9c6f58a4ca33d71fffa9cc97963`. Raw device logs, local binaries, model weights and signing keys are excluded from Git.

## Remaining work

1. Trace the first differing Windows generation step with a shared prefix and compare attention, normalization and logits around the transition. Keep the 224-token case in regression coverage.
2. Profile weight reuse and activation packing in larger Windows prefill tiles. The 97-token prefill rate remains about 40% below the reference.
3. Measure sustained decode over longer matched token sequences at comparable device temperatures. Profile memory bandwidth and core stalls before changing prefetch or worker policy again.
