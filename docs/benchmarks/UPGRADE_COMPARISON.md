# MediMind upgrade comparison

## R18 · 28 December 2026

Sustained decoding versus llama.cpp measured +6.7% on Windows and +15.3% on the POCO. The warm-device test allowed starts through 41 °C and was set to stop at 42 °C. The phone reduced its CPU ceiling. Windows 97-token prefill changed by +6.9% versus R17 over three rounds. All eight Qwen reference tokens matched in the three configurations tested on both platforms.

See the [llm.asm comparison, precision costs and thermal limits](../MEDIMIND-20261228-r18.md) and [measurements](../medimind-20261228-r18.json).

## R17 · 27 December 2026

R17 led llama.cpp in sustained CPU decoding by 1.7% on Windows and 6.0% on the POCO. The 97-token prefill gain over llama.cpp was 7.5% on Windows and 19.8% on the POCO. Against e8797ff, Windows prefill fell 4.7% and sustained decode changed by less than 0.5% on both platforms. The POCO retained its full CPU 6 ceiling across 219 samples with breaks between runs.

See the [method, regressions and checks](../MEDIMIND-20261227-r17.md) and [per-run measurements](../medimind-20261227-r17.json).

## R16 · 22 December 2026

R16 led llama.cpp by 7.8% on Windows and 5.6% on the POCO for sustained CPU decoding. Both fell short of the 20–30% target. Windows reported no performance limits in the samples. The POCO lowered its CPU ceiling during both the main comparison and a repeat with longer breaks. Compared with R15, Windows prefill improved by 8.9% on a 97-token prompt. Long-request weight preparation on the POCO fell from 619 to 486 ms.

Two further POCO pairs reversed the engine order after cooling. PocketNPU reached 11.77 tokens/s against 11.26 for llama.cpp (+4.5%). The CPU 6 ceiling held at 2.208 GHz across all 76 samples.

See the [comparison, stage profiles and HTTP checks](../MEDIMIND-20261222-r16.md) and [per-run measurements](../medimind-20261222-r16.json).

## R15 · 22 December 2026

R15 led llama.cpp by 4.8% on Windows and 5.5% on the POCO for sustained CPU decoding. Both sustained medians fell short of the 20–30% target. The POCO CPU ceiling fell during the first sustained round. After an interruption, the remaining rounds ran from a cooler starting temperature. This comparison cannot establish a throttle-free lead.

See the [platform comparison and protocol](../MEDIMIND-20261222-r15.md) and [per-run measurements](../medimind-20261222-r15.json).

## R14 · 22 December 2026

See the [protocol and results](../MEDIMIND-20261222-r14.md) and [per-run measurements](../medimind-20261222-r14.json). Each value is the median of three runs on the same machine. The R13 column is a fresh measurement.

| CPU workload, median tokens/s | R13 | R14 | llama.cpp |
| --- | ---: | ---: | ---: |
| POCO decode, 201 tokens | 11.80 | 11.84 | 11.22 |
| Windows decode, 220 tokens | 25.26 | 26.23 | 25.45 |
| POCO prefill, 97 tokens | 37.02 | 36.88 | 31.75 |
| Windows prefill, 97 tokens | 283.64 | 296.17 | 294.33 |

The main comparison had stable sampled CPU limits. R14 led llama.cpp by 5.6% on POCO and 3.1% on Windows for sustained decoding. Both fell short of the target. Cooling and the large change in reference throughput make the earlier percentages unsuitable for tracking engine gains.

## R13 · 20 December 2026

Use the [R13 protocol and observations](../MEDIMIND-20261220-r13.md) and [per-run evidence](../medimind-20261220-r13.json) together. The [earlier lookup experiment](../MEDIMIND-20261220-r12.md) used a different configuration. The R12 column below is the baseline rerun in the R13 experiment.

| CPU workload, median tokens/s | R12 | R13 | llama.cpp |
| --- | ---: | ---: | ---: |
| POCO decode, 201 tokens | 7.60 | 10.64 | 7.70 |
| Windows decode, 220 tokens | 25.14 | 26.71 | 24.91 |
| Windows prefill, 97 tokens | 273.91 | 283.48 | 298.83 |

Three runs per workload rotated execution order. All nine comparison groups across the three decode workloads, including the Windows short control, matched reference text and decode count on the same platform. Cross-platform continuations differed. The 38.2% POCO lead came with a first-token latency increase from 317 to 1,303 ms and changing CPU limits. The Windows 7.2% lead falls short of the 20–30% target. No app-level or throttle-free performance claim follows from these measurements.
