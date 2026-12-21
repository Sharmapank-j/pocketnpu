# Android acceptance checklist

Use a device containing the previous signed app and an existing chat. Keep user content on the device. Record pass or fail and the build digest for each check.

1. Verify the APK and AAR with `scripts/update_android.ps1 -VerifyOnly`. Apply the signed update using an authorized device ID. Confirm the installed hash and launch.
2. Reopen chat history, model selection and settings. Verify that existing data remains available. Open a new chat, send a short prompt, cancel generation and retry.
3. Open the engine screen after one completed turn. Wait through several refreshes. The history count must stay constant until a second response arrives.
4. Compare cache budget, prepared weight bytes, setup time and thermal events with the same turn's SDK values. Separate GPU availability from the active path.
5. Switch tabs and background and resume the app repeatedly. Check for duplicate refreshes, stale state, clipping with large text and unusable keyboard focus.
6. With a local model, run the isolated chat smoke test. Check the API server's stopped state and explicit start/stop controls without sharing credentials.

The R13 CLI measurements do not time this flow. The SDK parser tests run on a desktop JVM. Hardware interaction and accessibility sign-off require the application itself.

## UI and interaction checks · 21 December 2026

The updated Android app uses the existing Java UI and signed package. The installed development APK matched SHA-256 `9018a096ccc721ff5ff19f8680b60ed9772829ac102ab67e338bede4c7196bcc`. It cold-started on the POCO X4 Pro and passed the installed-code test using MediMind v2 Q5_K_M, with 32 generated tokens and 32 streamed pieces.

| Area | Device evidence | Remaining coverage |
| --- | --- | --- |
| Chat | On the first UI build a prompt sent from the composer returned the requested “OK”. Regenerate produced a distinct branch and kept the original. Only the two temporary test chats were removed. | Check photo reattachment, long conversations, cancellation during prefill and process recreation. |
| History | The final APK passed an isolated SQLite test of prefix copies, first-turn regeneration, invalid branch rejection, source preservation, rename, search, export and deletion. | Verify concurrent activity recreation and very large histories. |
| Models | Checked list, grid and active model details. The final grid gives the model name its own line below status and favorite controls. | Test interrupted network storage and additional split-file bundles. |
| Engine | Available RAM and process memory are separately readable. Live hardware data is separate from last-turn statistics. | Verify sustained chat behavior under memory pressure. |
| Server | The first UI build started the authenticated loopback listener, returned HTTP 200 on the health route and stopped it. LAN access remained off. | Check authenticated remote integration separately. |
| Settings | Inspected the AMOLED layout and navigation. | Test all themes, TalkBack, enlarged text and landscape on supported Android versions. |

Run `scripts/test_android_chat.ps1 -DeviceId <serial> -Model <absolute-device-gguf-path>` after the installed APK matches the local build. The tests run in a separate Android process. The history check creates its own temporary database. It uses the installed storage implementation and never opens the user's database. A MIUI theme-file diagnostic appeared during SQLite initialization on this phone. Both checks completed successfully.

These checks do not establish universal compatibility with third-party tools, microphones, file providers or remote services.

## POCO feature verification · 21 December 2026

PocketNPU 0.1.1 (9) was verified on a POCO X4 Pro with MediMind v2 Q5_K_M. The signed candidate and installed APK both passed the isolated Android checks. The installed APK matched SHA-256 `aade285b7256500243a5a6161e31d8915956049d1d5d1836dab9f502a98378f2`. This was an in-place development update using the existing signer.

| Check | Verified behavior | Scope |
| --- | --- | --- |
| Chat and history | Generated 32 tokens with 32 streamed pieces. Edit, branch, regenerate, rollback, rename, search, export and deletion passed. | The history tests used a temporary database. |
| MCP | Negotiation, session headers, paginated discovery, streamed events, structured results, failure replies, mismatched IDs and session shutdown passed on Windows and Android. | The tests ran a loopback server. No remote service credentials were used. |
| Documents and memory | Given two test files, retrieval selected the matching section and MediMind returned `ORCHID`. Unrelated queries, deletion, empty input, source labels and inclusion of memory and tool results passed. | A small synthetic collection exercises local text search. |
| Android actions | Checked app selection, maps, web search, email drafts, calendar inserts and sharing. The calendar request now supplies the event MIME type. The device's share chooser wrapped the expected text. | Validated intent contents and handler availability without sending content or inserting events. |
| Photos | Generated PNGs exercised decoding, RGB layout, invalid input and distinct classifier results. MediMind used the top SqueezeNet label in its answer. | MediMind received object labels. This check does not measure recognition accuracy. |
| Multimodal engine | On ARM64, the real Qwen projector produced four 2,048-value tokens for each of two 64 × 64 inputs. Both outputs were finite and differed (L1 distance 173.37). Tiny dense and hybrid model fixtures exercised generation with image tokens. | The corresponding pretrained Qwen text weights were unavailable. A full pretrained vision chat remains unverified. |

The installed build cold-started in 1.269 seconds on one run. In landscape, the navigation moved to a side rail and the composer fit on one row. The Memory, Document search and MCP entries were visible in Settings. An empty MCP URL showed a persistent inline error. Android's device connection service restarted during some attempts. The complete installed suite passed in a single subsequent run.

For the sample request “Show Central Park on a map”, an isolated run of the installed planner produced `find_place` with the value `Central Park` and built `geo:0,0?q=Central%20Park`. The foreground app changed during the separate interactive check. The final review dialog was not visually confirmed. No external action was submitted by the test.

Run `scripts/test_android_chat.ps1 -DeviceId <serial> -Model <device-gguf-path> -Candidate` before installation. Repeat without `-Candidate` after installation to check the installed APK digest and execute its code. For the opt-in ARM64 projector test, set `POCKETNPU_TEST_MMPROJ` to the path of a compatible local projector and run the ignored test `real_qwen_projector_encodes_two_distinct_inputs`. The default CI run does not need model files.
