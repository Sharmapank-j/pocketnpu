# Release layout

The [chat client](../android/app) owns screens, icons, Android permissions and its launcher. The [Android SDK](../android/engine) owns the Java bridge and consumer rules. The Rust engine embeds the classifier and labels from `crates/pocketnpu-core/assets`. That folder is also the canonical source of its third-party notice. The SDK and client carry the same notice and native engine.

## Packaging on Windows

Use Python 3.11+, JDK 17+, SDK platform 35, Android build-tools 35 or 36, an NDK, Rust for Windows x64 GNU and the ARM64 Android target. Configure the Android linker for the CLI. Set the workspace version, lockfile, Android manifest version and MCP client version together. Increment the app version code.

```powershell
$env:RUSTFLAGS = "--remap-path-prefix=$HOME=/build"
cargo build --release --locked -p pocketnpu-cli -p pocketnpu-jni
cargo build --release --locked --target aarch64-linux-android -p pocketnpu-cli
powershell -ExecutionPolicy Bypass -File scripts/build_android_engine.ps1
powershell -ExecutionPolicy Bypass -File scripts/build_android_apk.ps1 -EngineAar android/build/engine/pocketnpu-engine-0.1.1.aar
python scripts/package_release.py
```

Check the APK signer with apksigner before publishing. The existing sideload signing certificate SHA-256 is `03761b2c4bb747ed373d9d678e2444632f207954185b2d1fc03d5e90b1d87b22`. A newly generated local key cannot update that app. Keep signing material private.

The packaging step validates the two Android payloads and writes to `target/distributions/v0.1.1/`.

- `app/` contains the signed APK and its checksum.
- `engine/` contains the AAR, its checksum, two SDK ZIPs and two CLI ZIPs.
- The root contains SHA256SUMS and NOTICE.txt. Checksums use flat filenames for GitHub's release downloads.

The v0.1.0 and v0.1.1 APKs contain Windows separators in four metadata entries. Verification accepts either spelling only for these releases and compares the contents with the canonical AAR entries. New builds write portable ZIP paths directly. Keep previously published files and hashes unchanged.

## GitHub release

1. Push the versioned source to main. Check the Linux, Windows and Android jobs in Engine and app checks. Pull requests run the same checks with read-only repository access. The Windows runner creates a disposable test signing key. Its APK stays on that runner.
2. Run `python scripts/verify_release.py target/distributions/v0.1.1 0.1.1` locally. Verify the APK certificate above. Create the version tag on the tested commit and stage all ten files as flat downloads on a draft GitHub release. Exclude keys, local models and build directories.
3. Check uploaded sizes and SHA-256 digests against the staged files, then publish the draft. Publication triggers both package workflows. The container workflow checks the version, runs the CLI self-test and pushes the same image. The Android workflow validates the ten downloads, signer and bundled engine before publishing the AAR to GitHub Packages.
4. Check both workflows and the public download links. For a failed job, rerun that job or dispatch its workflow from main with the existing tag for the container, or the bare version and verified AAR SHA-256 for Android. Check for an existing package version before retrying.
