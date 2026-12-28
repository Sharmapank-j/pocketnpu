# Streaming, offline cache and offload verification

Development build tested on 28 December 2026. The published v0.1.1 downloads are unchanged.

## Running offline

Use the same model URL and cache directory used when the blocks were populated. For example, in PowerShell with the CLI on PATH, set `$modelUrl` to the original URL and `$cache` to that directory.

```powershell
pocketnpu inspect --model $modelUrl --cache-dir $cache --offline --json
pocketnpu plan --model $modelUrl --cache-dir $cache --offline --json
pocketnpu run --model $localGguf --offline --raw --prompt "The capital of France is" --max-tokens 16
```

Use a local GGUF path in `$localGguf` for dense generation. Inspecting a cached header proves only that the blocks needed for inspection exist. A sparse cache can still lack weights needed during inference. The dense path requires a memory-mappable file. A missing, incompatible or incomplete cache fails locally. Refill missing blocks with the source available before switching back to offline operation.

For the HTTP server use `--profile offline-only`. The engine now checks offline policy before connecting to a remote model or sidecar. An explicit ban on remote streaming also applies before discovery. Existing offline cache files open read-only. Cache hits copy just the requested slice. Active expert buffers survive a cache trim and oversized simultaneous expert requests return an error instead of waiting for pinned slots.

## Device and streaming checks

- Run `pocketnpu hw-report --json` to check accessible CPU IDs, Vulkan device, compute queue family and shader limits. Run `pocketnpu plan --profile battery-saver --json` to see scheduled worker counts. Hardware capability and a recommendation to use a device are separate decisions.
- The POCO X4 Pro exposed CPU IDs 0, 1, 2, 3, 6 and 7 at the time of the test. Restricting only the CLI process to 6 and 7 produced exactly those IDs in both pools. The Adreno 619 had a compute queue. The device policy kept inference on CPU. No system thermal settings were changed.
- A local range server served the Qwen metadata in seven requests. The offline checks made zero further requests and preserved the cache bytes. Inspection and planning succeeded again with the server stopped. Removing a block from the temporary index caused a local missing-block error in inspection, planning and generation.
- The HTTP server cancels generation when a stream write fails. On Windows, closing a client after its first piece of a 256-token request allowed a subsequent health check to complete in 43 ms. Three new responses streamed 12 pieces each and completed with the expected end marker. Their text matched the same prompts with Vulkan requested.
- Synthetic speculative decoding tests cover incremental output, rejected drafts, early cancellation and cache boundaries. Expert streaming and trim tests used synthetic mixtures of experts. The real Qwen and MediMind generation checks used dense models.

## Windows prefill trial

The Windows machine had a Core i5-13450HX and an RTX 3050 Laptop GPU. Vulkan remains opt-in with `--vulkan-prefill`. The CLI and server defer Vulkan initialization until a supported projection is offered. A first Q8_0 trial times a serial CPU projection and a GPU projection including weight upload. If the GPU fails or exceeds the CPU time by more than the larger of 50% and 0.5 ms, the session uses CPU. The CPU timing sample is discarded. When one projection declines, the full fused group is recomputed on the normal CPU path to preserve model precision.

The table shows single-run prefill times in milliseconds on Qwen2.5-0.5B Q8_0, with a raw prompt repeating the word `apple`, F16 KV, context 512, greedy sampling, repeat penalty 1 and four output tokens. Each row used a fresh process. The before column used the same development build before the timing guard. All four token IDs matched the CPU run at every length.

| Prompt tokens | Vulkan requested before guard | Vulkan requested with guard | CPU only with final build |
| ---: | ---: | ---: | ---: |
| 32 | 2,088 | 173 | 87 |
| 64 | 6,308 | 240 | 150 |
| 128 | 16,827 | 475 | 258 |
| 256 | 38,440 | 680 | 509 |

The guard selected CPU in all four runs. CPU only avoided trial overhead and was the fastest option on this machine. A cold sample can be noisy and is specific to the model, hardware and driver. F32 uses the capability and fallback checks without a Q8 timing trial. MediMind Q5_K_M uses CPU for K-quant projections.

## Verification scope

- Windows passed 179 default Rust tests, two additional real-model checks, 12 Python tests, formatting and Clippy for Windows and Android. Qwen matched the eight reference tokens with one and four CPU workers using F16 KV and four workers using Q8_0 KV. Two RGB inputs produced distinct projector embeddings.
- The POCO passed 143 ARM64 engine tests, including the real-model checks. The signed APK and SDK shared the verified native library. The installed APK matched the candidate hash and launched successfully. Both candidate and installed app checks passed isolated history, MCP fixture, tool validation, retrieval, photo and chat tests. MediMind streamed seven pieces for seven generated tokens.
- For the 16-token raw France prompt above, Windows and the POCO matched all token IDs. The final short runs reported 25.13 and 11.27 decode tokens per second respectively, with zero reported thermal events. These runs do not establish sustained thermal behavior or a performance lead over llama.cpp.
