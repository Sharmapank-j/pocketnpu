# Runtime map

The independent Rust runtime shares model and execution code across front ends. The CLI reference benchmark invokes llama.cpp as a separate process. The runtime does not require that executable.

1. The CLI and JNI front ends accept model and generation options. Android chat uses the Java SDK. The C declarations and Python wrapper expose integration paths outside the app.
2. In `crates/pocketnpu-core/src`, `model_format.rs` and GGUF handling inspect inputs. `storage_provider.rs`, `tensor_store.rs` and `expert_store.rs` handle different backing stores. Model recognition alone is insufficient for inference.
3. `graph.rs` describes dense and hybrid layouts. `pocketnpu-hw` provides hardware information. `scheduler.rs` and `pool.rs` govern CPU work. A planned graph or a distributed schedule is not proof that a backend executed the model.
4. `runtime.rs`, `runner.rs`, `transformer.rs` and `sampler.rs` drive generation. The optional greedy lookup in `runner/lookup.rs` verifies draft choices against the target. Leave lookup disabled for the R13 comparison.
5. `kernels.rs` selects eligible CPU paths. `kernels/stripes.rs` supports a prepared four-row ARM64 layout. `kernels_x86.rs` contains x86-specific paths. Fallback keeps the original mapped weights available. The runtime reports preparation bytes and time separately.

## Limits of the prepared layout

The measured automatic path targets long raw requests on a two-core SM6375 DOTPROD pool. It checks output capacity, thermal state and memory before preparing weights. The extra layout has a 1 GiB ceiling, separate from the mapping and KV cache. Reusing a runtime can amortize setup. A new process starts cold. Set `POCKETNPU_ARM_STRIPES=0` for the fallback comparison.

## Next integration boundary

Before assigning more work to Vulkan or a device accelerator, record actual operator coverage, transfer time, memory ownership, cancellation and reference tolerances. Compare the complete turn against the existing CPU path. Keep the same output and stop criteria across clients.
