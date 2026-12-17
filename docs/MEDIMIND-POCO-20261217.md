# Medimind v2 Q5_K_M on the POCO X4 Pro

Measured 16-17 December 2026 on 2201116PI, Android 13, Snapdragon 695. The original checkout was 8d865e8. This comparison uses local development builds of the Rust CLI. The Android app and previously published artifacts were unchanged.

## Results

The baseline used one pair per case. The updated build used two alternating pairs after warm-up. Times are medians. The last two timing columns list PocketNPU first. Decode rates exclude the first token. Wall time includes ADB, process startup and model loading.

| Case | Baseline tok/s | Updated tok/s | llama.cpp tok/s | Ratio | Prefill tok/s | Wall seconds | Matching text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short_32 | 4.33 | 10.46 | 11.43 | 91.5% | 15.34 / 23.13 | 4.21 / 5.31 | 2/2 |
| short_128 | 3.94 | 7.89 | 8.92 | 88.5% | 12.66 / 18.80 | 17.50 / 17.62 | 0/2 |
| inventory_16 | 3.57 | 7.92 | 8.75 | 90.6% | 17.99 / 24.31 | 8.35 / 8.83 | 2/2 |

All pairs matched prompt counts and completed the requested decode steps. Both engines used the same GGUF, raw prompts, greedy sampling, a repetition penalty of 1, a 256-token context and F16 KV. PocketNPU selected cores 6 and 7. llama.cpp 616c931e4 used two threads, mask c0, CPU only and automatic Flash Attention. CPU frequency limits varied from 1.517 to 2.208 GHz during the paired runs. The before/after ratio includes device conditions. Two repeats cannot establish sustained superiority.

## Output checks

The 32-token and inventory responses matched after stripping surrounding whitespace. The reference inventory continuation omitted "unopened" and the updated engine now agrees. For 128 tokens the original first difference was at character offset 216, Italy versus Germany. The updated engine first differs at offset 249, where it adds "both". The reference CLI supplies displayed text. These checks do not establish identical logits or token IDs. Both continuations contain factual errors, so text agreement alone is insufficient for assessing answer quality.

## Engine changes and follow-up

Thermal zone reads took 190-310 ms in standalone device checks. A worker now samples during inference and retains the hottest pending decision. The same cooldown thresholds apply, with a synchronous fallback if samples become stale. On SM6375, single-row Q5_K and large Q6_K projections now dispatch once per contiguous row range. In a separate 32-token comparison, the median went from 10.41 to 10.77 tok/s with the same displayed output. The expert cache worker also releases its reference while idle. Medimind uses the dense path and does not benchmark expert caching. The ARM attention loop consumes half-precision cache entries directly. Batch and single-row floating-point reductions use the same ordering. Midpoint rounding and tiny half-precision values have regression coverage.

The largest remaining targets are Q5_K feed-forward projection and Q6_K vocabulary projection. Compare both engines on the same forced token prefix at the first differing word and measure the top two logit margins. Profile prefill separately and repeat with matched CPU limits. Do not infer general model accuracy or throughput from these prompts.

## Reproduction

Use scripts/android_compare.py with the POCO paths in the local measurement files. The baseline is docs/dec16-base.json and the paired results are docs/medimind-poco-20261217-final.json. Raw results contain local device paths and remain outside Git.

SHA-256 hashes in model, updated CLI and llama.cpp order

```
c9d54f3d91224aa2390cc9cb1ac4a9a76c63b7717841128fed689fe33248a84e
2f97c3a3b25289e2d09a5a8e429576749395ae7a223e05ffd4e161498e9e65c1
dadf6f1e0bff4b72621878cd1a966addb843cb7952cd9a4fc83f0ed4341ad296
```
