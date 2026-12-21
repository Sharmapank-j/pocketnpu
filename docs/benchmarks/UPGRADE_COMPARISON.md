# MediMind upgrade comparison

Use the [R13 protocol and observations](../MEDIMIND-20261220-r13.md) and [per-run evidence](../medimind-20261220-r13.json) together. The [earlier lookup experiment](../MEDIMIND-20261220-r12.md) used a different configuration. The R12 column below is the baseline rerun in the R13 experiment.

| CPU workload, median tokens/s | R12 | R13 | llama.cpp |
| --- | ---: | ---: | ---: |
| POCO decode, 201 tokens | 7.60 | 10.64 | 7.70 |
| Windows decode, 220 tokens | 25.14 | 26.71 | 24.91 |
| Windows prefill, 97 tokens | 273.91 | 283.48 | 298.83 |

Three runs per workload rotated execution order. All nine comparison groups across the three decode workloads, including the Windows short control, matched reference text and decode count on the same platform. Cross-platform continuations differed. The 38.2% POCO lead came with a first-token latency increase from 317 to 1,303 ms and changing CPU limits. The Windows 7.2% lead falls short of the 20–30% target. No app-level or throttle-free performance claim follows from these measurements.
