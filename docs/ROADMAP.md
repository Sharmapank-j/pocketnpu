# Development priorities after R13

1. **Verify chat and dashboard behavior.** The POCO update, installed digest and isolated chat check passed. Complete the remaining [Android checklist](design/ANDROID_UI_SPECIFICATION.md) without changing existing chats. Record first-token time and peak memory for a real chat.
2. **Resolve output differences.** Capture tokenizer and first-divergence evidence across ARM64 and x86-64. Preserve repeatable sampling and keep exact fallback tests in CI.
3. **Reduce preparation cost.** Test smaller weight subsets and runtime reuse on short and long requests. Reject changes that gain decode speed by exceeding the memory budget or disabling thermal controls.
4. **Improve Windows prefill.** Compare tiled matrix operations on identical prompts with matched CPU placement. Track sustained throughput, latency, power and output together.
5. **Validate more workloads.** Gate storage-backed MoE, multimodal generation and accelerator work on real weights and reference checks. Measure end-to-end transfer and fallback costs.
6. **Prepare a release candidate.** Resolve the [server and input handling review](security/SECURITY_ASSESSMENT.md), verify SDK compatibility, check artifact provenance and repeat the signed upgrade on supported devices. Publish only after separate release approval.
