# Gaps against the independent runtime goal

| Priority | Evidence | Acceptance test still needed |
| --- | --- | --- |
| P0 · output parity | R13 matched R12 token IDs within each tested platform. Windows and Android still diverge. Reference comparisons cover trimmed text and length. | Freeze the tokenizer, prompt bytes, context, sampler and weights. Compare per-step IDs and the first divergent logits before changing arithmetic. |
| P0 · memory and heat | R13 spent 1.03 s and 982.5 MiB preparing weights on the POCO. The CPU ceiling fell during each run. | Measure peak resident memory, memory pressure, early-stop costs and cold/warm latency over repeated chats. Check fallback under constrained budgets and retain OS thermal controls. |
| P0 · app and local API | The UI builds and telemetry parses on desktop. This does not exercise Android lifecycle or browser policy. | Complete the [device checklist](../design/ANDROID_UI_SPECIFICATION.md) and [server review](../security/SECURITY_ASSESSMENT.md). |
| P1 · Windows | Decode was 7.2% ahead of the reference. The 97-token prefill was 5.1% behind. | Profile prefill and decode separately. Retest on longer prompts and additional models before selecting a default. |
| P1 · memory-backed execution | Storage providers, tensor stores and routed experts exist. A generated fixture cannot establish real checkpoint behavior. | For a licensed checkpoint record bytes read, resident memory, cache hits, eviction, latency, reference output and recovery after interrupted reads. |
| P2 · portability | Format inspection, graph plans and backend detection cover more combinations than measured execution. | Require one real model, reference output, measured transfers and a fallback test for each new backend or format. |

No validation in this pass establishes arbitrary ONNX or SafeTensors generation, general multimodal chat, full 35B execution or distributed speedups. See the [compatibility notes](../../POCKETNPU_MODEL_COMPATIBILITY.md) for model-specific limits.
