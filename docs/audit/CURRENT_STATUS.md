# PocketNPU development status · R13

This assessment covers the source tree after v0.1.1. The download links on the front page still point to that release. R13 describes an engine experiment and is not a release number.

| Area | Evidence and scope | Status |
| --- | --- | --- |
| Local CPU inference | The Rust CLI generated MediMind v2 Q5_K_M continuations on Windows x64 and a POCO X4 Pro. See the [comparison](../benchmarks/UPGRADE_COMPARISON.md). | Verified for the measured inputs |
| Android integration | A signed ARM64 APK and standalone AAR contain identical native code. Host tests exercise SDK parsing and app separation. | Verified packaging, in-place POCO update, launch and isolated MediMind streaming |
| Runtime planning | Core graph, hardware, scheduling, storage and execution components are separate. See the [runtime map](../architecture/UNIFIED_RUNTIME.md). | Implemented, broader execution unvalidated |
| Large models | A generated 12-layer, 8.01 GiB fixture exercises a limited path. It supplies no evidence of full pretrained 35B inference quality. | Experimental, full validation blocked on weights and execution resources |
| GPU, NPU and multi-device | Vulkan kernels and scheduling plans exist. This comparison used CPU only. | Experimental, no verified end-to-end acceleration |
| Integrations | Android Java/JNI, C header, Python wrapper and local API server remain in the tree. | Android SDK host checks verified, broader client compatibility unvalidated |

Read the [implementation report](IMPLEMENTATION_REPORT.md), [remaining gaps](GAP_ANALYSIS.md), [security assessment](../security/SECURITY_ASSESSMENT.md) and [roadmap](../ROADMAP.md) before choosing a release candidate. The outstanding UI, memory, correctness and security checks preclude declaring this a production release.
