# Medimind vocabulary projection and short prompts, 17 December 2026

Short prompts improved on both devices. PocketNPU still trails the tested llama.cpp builds in median decode throughput. The largest measured time cost in the POCO decode loop is the feed-forward network.

## Before and after the changes

These are direct measurements of two PocketNPU builds using the same model. Each row preserved all generated token IDs. The short 32-token cases used reversed order in the second pair. The other Windows results are single observations. Compare each row internally because device load varied between experiments.

| Workload | Runs per build | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: | ---: |
| POCO short_32 | 2 | 17.77 to 20.18 (+13.5%) | 11.12 to 11.17 (+0.4%) |
| Windows short_32 | 2 | 33.14 to 41.76 (+26.0%) | 19.44 to 20.08 (+3.3%) |
| Windows short_128 | 1 | 32.13 to 42.90 (+33.5%) | 17.10 to 20.84 (+21.9%) |
| Windows inventory_16 | 1 | 41.65 to 46.94 (+12.7%) | 15.89 to 19.98 (+25.7%) |

On POCO, both short-prompt builds ran with a sampled 2.208 GHz CPU 6 ceiling. The small decode difference falls within observed run variation. A separate trial extending the five-row calculation to Q6 and changing scale unpacking was inconclusive under changing CPU limits. That experiment was dropped.

## Final CPU comparisons

Each cell shows PocketNPU followed by llama.cpp. The gap uses median decode throughput relative to llama.cpp. Each workload used two alternating pairs in fresh processes. Both short cases use the same five-token input, with 32 or 128 output tokens. Inventory uses a 97-token prompt and 16 output tokens. All prompt counts and decode step counts matched. Decode excludes the first generated token. Wall time includes startup, loading and any in-process warm-up, plus ADB on Android.

| Device | Case | Prefill tok/s | Decode tok/s | Decode gap | Wall seconds | Text matches |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| POCO | short_32 | 17.07 / 15.80 | 8.81 / 9.06 | -2.8% | 4.72 / 6.73 | 2/2 |
| POCO | short_128 | 14.11 / 15.29 | 6.98 / 7.15 | -2.4% | 19.50 / 21.59 | 2/2 |
| POCO | inventory_16 | 21.89 / 22.84 | 5.25 / 7.53 | -30.3% | 8.45 / 9.62 | 2/2 |
| Windows | short_32 | 38.63 / 85.93 | 18.60 / 24.30 | -23.5% | 2.51 / 2.22 | 0/2 |
| Windows | short_128 | 42.28 / 83.25 | 19.21 / 27.12 | -29.1% | 7.47 / 5.63 | 0/2 |
| Windows | inventory_16 | 45.89 / 292.01 | 17.62 / 29.02 | -39.3% | 3.73 / 1.68 | 2/2 |

The POCO CPU 6 maximum fell from 2.208 to 1.517 GHz. Its final inventory decode rates varied from 6.54 to 3.96 tok/s, so the magnitude of that gap is uncertain. These are measured changing conditions. The cooler before/after test above cannot be compared directly with these runs.

The Windows CPU reference was explicitly restricted with --device none --no-op-offload --no-kv-offload and zero GPU layers. Its in-process warm-up was enabled because first-use costs varied considerably with that warm-up disabled. Android used the earlier protocol with --no-warmup. Each platform ran an extra eight-token process per engine before measuring. Compare engines within a platform.

## Correctness

All six POCO pairs agreed on trimmed displayed text. Windows agreed on inventory twice. On the shared short prompt Windows PocketNPU generated “United States” where Windows llama.cpp generated “Germany” at character offset 92. Longer generation continued from those different prefixes. This also occurred with the earlier Windows PocketNPU build. The exact source of the Windows divergence remains unresolved. Text agreement alone cannot establish equal logits or factual accuracy.

## What changed

- ARM Q5_K prefill now processes a trailing fifth activation alongside a four-row tile. Both paths share unpacked weights. The tail retains single-row reduction order.
- Large ARM Q6_K vocabulary projection requests the next row in advance when it lies inside the worker range. Greedy sampling without an active repetition penalty tracks eight independent maxima while rejecting nonfinite scores. Ties retain the lowest token ID.
- Windows AVX2 Q5_K and Q6_K kernels share weight unpacking across four prompt rows and reduce integer dot products once per block. The Windows scheduler selects one logical processor per performance core on supported hybrid systems. On this machine the six workers used logical processors 0, 2, 4, 6, 8 and 10. The calling thread's original affinity is restored after inference.
- The benchmark harness for Windows is scripts/windows_compare.py. The Android CLI hash on the device matched the release binary rebuilt from the final tree.

## Where to optimize next

Two diagnostic POCO runs with 23 decode steps each spent about 14 ms per token projecting 1,536 hidden values onto the 151,936-row Q6_K vocabulary. The feed-forward gate, up and down path took about 65 ms per token. The full step averaged about 90 ms. In the diagnostic run with eight cores for both the head and feed-forward path, decoding dropped from about 11.14 to 7.07 tok/s. The two performance cores remain the decode default.

Prioritize feed-forward work. Measure cache misses and memory bandwidth for Q5_K gate/up and the down projection before choosing a new weight layout. Separately compare Windows layer outputs at the first divergent position with a shared forced prefix. Repeat at stable CPU limits and with additional prompts before claiming a speed win.

## Validation and reproduction

113 host tests and 28 selected on-device tests passed. Host and Android Clippy passed with warnings denied. Formatting and whitespace checks passed. The tests cover the two CLI builds. No app or release was installed or published.

The POCO X4 Pro 5G used Android 13, Snapdragon 695 and llama.cpp 616c931e4 with two decode threads and mask c0. PocketNPU can use the wider pool for long prefill. The Windows Core i5-13450HX used llama.cpp 9ae73e68f with six threads and mask 555. Both platforms used raw prompts, greedy sampling, repetition penalty 1, context 256 and F16 KV.

Use scripts/android_compare.py with --threads 2 --cpu-mask c0 --pairs 2. For scripts/windows_compare.py use --threads 6 --cpu-mask 555 --pairs 2 --reference-warmup. Supply the relevant model and executable paths and choose a new output file. The local logs contain exact commands.

- docs/medimind-poco-20261217-r4.json and docs/medimind-windows-20261217-cpu.json contain the final measurements.
- docs/dec17-v20.json and docs/dec17-windows-before.json contain direct before/after checks.
- docs/dec17-v19-profile.json contains per-stage timings in microseconds.
- The Windows test copy of the GGUF sits under target/medimind-round4 and is excluded from Git.

SHA-256 values

| Artifact | Hash |
| --- | --- |
| Medimind v2 Q5_K_M on both devices | c9d54f3d91224aa2390cc9cb1ac4a9a76c63b7717841128fed689fe33248a84e |
| Android PocketNPU | da161874506fea0b4685532f28791e30f2d1572261e10bf3d2da626bb7c98472 |
| Android llama.cpp | dadf6f1e0bff4b72621878cd1a966addb843cb7952cd9a4fc83f0ed4341ad296 |
| Windows PocketNPU | 340a17f443bc8a20d833e58f194e7ad54c0f8b19e0f5c47844951cac6a7dbc92 |
| Windows llama.cpp executable | 1bf799cdb8be627b95f495ba955d5f7af555ca573bd0c04611c03a72b791af2b |
