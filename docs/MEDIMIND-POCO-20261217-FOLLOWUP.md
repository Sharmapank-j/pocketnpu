# Medimind on the POCO X4 Pro, follow-up on 17 December 2026

The previous 128-token difference at character 249 is resolved in both repetitions. All 539 characters of the trimmed response now agree. Long-prompt processing improved, while decoding remains about 3–4% behind llama.cpp. Fresh processes finished sooner with PocketNPU. Those times include startup, model loading and the ADB round trip.

## Paired measurements

The table shows PocketNPU first in each pair of numbers. Each row uses two runs per engine with reversed order after warm-up. Rates are median tokens per second. The number in each case name is the output length. Short prompts contain 5 tokens and the inventory prompt contains 97. Both engines completed equal prompt and decode counts in each comparison. The first generated token comes from prefill.

| Case | llama.cpp prompt threads | Prefill | Decode | Wall seconds | Matching text |
| --- | ---: | ---: | ---: | ---: | ---: |
| short_32 | 2 | 17.56 / 23.30 | 11.11 / 11.57 | 4.01 / 5.29 | 2/2 |
| short_128 | 2 | 17.51 / 22.08 | 10.90 / 11.36 | 12.86 / 13.87 | 2/2 |
| inventory_16 | 2 | 32.79 / 31.52 | 10.92 / 11.27 | 5.27 / 6.82 | 2/2 |
| inventory_16 | 8 | 32.74 / 12.02 | 10.91 / 11.29 | 5.27 / 11.82 | 2/2 |

For the main comparison llama.cpp ran on cores 6 and 7 with two threads. PocketNPU used those cores for decode and short prompts. With at least 32 new prompt tokens, the SM6375 path can schedule work across all eight eligible cores. The last row also gives llama.cpp eight prompt threads with separate strict CPU masks for prefill and decode. Its two-thread configuration was faster, so use the two-thread rows to judge competitiveness. The small lead on inventory prefill needs additional runs. No evidence here establishes a general throughput win.

The model was Medimind v2 Q5_K_M on 2201116PI running Android 13. Both engines used raw prompts, greedy sampling, repetition penalty 1, context 256, F16 KV and CPU execution. The reference was llama.cpp 616c931e4 with automatic Flash Attention. The sampled CPU 6 maximum remained 2.208 GHz throughout the paired runs. The phone could still change its operating frequency below that ceiling.

## Same-device comparison with the previous PocketNPU build

Two runs of each binary in old, new, new, old order. New processes used the same file, context and sampling parameters as above.

| Case | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| short_32 | 16.44 → 17.42 (+6.0%) | 10.83 → 11.10 (+2.5%) |
| inventory_16 | 23.83 → 32.69 (+37.2%) | 10.70 → 10.92 (+2.0%) |

## Output checks

The earlier build inserted “both” before “France” at generated token 62. A diagnostic run measured a 0.123 logit lead for that choice. The new ARM path keeps queries in FP32, widens partial key scores after each group of 64 elements, and updates softmax online for short batches. It also aligns Q8 scaling, grouped Q5 reductions, Q6 fused prompt accumulation, RMS normalization, rotary position encoding and SiLU rounding. The 64-element reduction was the last correction before the full continuation agreed.

Each of the following prompts ran once per engine after the implementation was frozen.

- **list** — Complete the sequence with the next six numbers: 2, 4, 8, 16,
- **summary** — A library has two reading rooms. The west room closes at five, and the east room closes at seven. Which room stays open later? Answer in one sentence.

| Prompt | Input tokens | PocketNPU output tokens | llama.cpp decode steps | Matching text |
| --- | ---: | ---: | ---: | ---: |
| list | 22 / 22 | 32 | 31 | Yes |
| summary | 33 / 33 | 48 | 47 | Yes |

Each additional response used one fewer decode step than the number of generated tokens. The reference CLI provides displayed text. Equality compares UTF-8 strings after trimming surrounding whitespace. It does not imply identical logits, token IDs, or factual accuracy. Some model answers contain factual errors.

## Performance changes and limits

Four consecutive prompt activations share unpacked Q5_K and Q6_K weights. The engine processes groups of up to eight weight rows per tile to reduce cache traffic. Dynamic scheduling spreads longer prompts across unequal cores. During decode it reduces the activation sums for Q5_K minimum correction once per token per projection batch. Using eight cores on a five-token prompt and a separate Q6 centering experiment both failed to improve their respective timings and were dropped. Thermal controls remain enabled.

The next priority is the five-token prefill path. Profile the single remaining row after a four-token tile, then measure Q5 feed-forward and Q6 vocabulary projections separately at fixed process lifetime. Compare more model sizes, prompts, cache lengths and sustained sessions before claiming an advantage. These tests cover the Android CLI. The app and published release binaries were unchanged.

## Verification and reproduction

111 host tests and 26 selected ARM64 tests passed. Host and Android Clippy passed with warnings denied. Formatting and whitespace checks passed.

Run scripts/android_compare.py with the connected device serial, the same model and executable paths, --threads 2 --cpu-mask c0 --pairs 2 and a new --output file. For the extra prefill configuration add --case inventory_16 --batch-mask ff. Local logs are docs/medimind-poco-20261217-r3.json, docs/medimind-poco-20261217-r3-wide.json and docs/dec17-engine-extra.json. They contain the actual commands. Earlier measurements are in [the first comparison](MEDIMIND-POCO-20261217.md).

SHA-256 values in order of model, PocketNPU CLI, llama.cpp binary and trimmed 128-token output

```
c9d54f3d91224aa2390cc9cb1ac4a9a76c63b7717841128fed689fe33248a84e
776c97f5ec85a46584d9cf04325d95d65d1e9582ecaa5a6123aac4f892c80394
dadf6f1e0bff4b72621878cd1a966addb843cb7952cd9a4fc83f0ed4341ad296
7ef42a17d526941319faf39b2320c17d0a275f213fff14aface6c9926105ae5a
```
