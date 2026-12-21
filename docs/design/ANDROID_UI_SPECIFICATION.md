# Android acceptance checklist

Use a device containing the previous signed app and an existing chat. Keep user content on the device. Record pass or fail and the build digest for each check.

1. Verify the APK and AAR with `scripts/update_android.ps1 -VerifyOnly`. Apply the signed update using an authorized device ID. Confirm the installed hash and launch.
2. Reopen chat history, model selection and settings. Verify that existing data remains available. Open a new chat, send a short prompt, cancel generation and retry.
3. Open the engine screen after one completed turn. Wait through several refreshes. The history count must stay constant until a second response arrives.
4. Compare cache budget, prepared weight bytes, setup time and thermal events with the same turn's SDK values. Separate GPU availability from the active path.
5. Switch tabs and background and resume the app repeatedly. Check for duplicate refreshes, stale state, clipping with large text and unusable keyboard focus.
6. With a local model, run the isolated chat smoke test. Check the API server's stopped state and explicit start/stop controls without sharing credentials.

The R13 CLI measurements do not time this flow. The SDK parser tests run on a desktop JVM. Hardware interaction and accessibility sign-off require the application itself.
