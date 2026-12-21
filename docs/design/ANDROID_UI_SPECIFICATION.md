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
