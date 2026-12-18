# Release layout

The [chat client](../android/app) owns screens, icons, Android permissions and its launcher. The [Android SDK](../android/engine) owns the Java bridge and consumer rules. The Rust engine embeds the classifier and labels from `crates/pocketnpu-core/assets`. That folder is also the canonical source of its third-party notice. The SDK and client carry the same notice and native engine.

## Packaging on Windows

Use Python 3.11+, JDK 17+, SDK platform 35, Android build-tools 35 or 36, an NDK, Rust for Windows x64 GNU and the ARM64 Android target. Configure the Android linker for the CLI. Set the workspace version, lockfile, Android manifest version and MCP client version together. Increment the app version code.

```powershell
$env:RUSTFLAGS = "--remap-path-prefix=$HOME=/build"
cargo build --release --locked -p pocketnpu-cli -p pocketnpu-jni
cargo build --release --locked --target aarch64-linux-android -p pocketnpu-cli
powershell -ExecutionPolicy Bypass -File scripts/build_android_engine.ps1
powershell -ExecutionPolicy Bypass -File scripts/build_android_apk.ps1 -EngineAar android/build/engine/pocketnpu-engine-0.1.0.aar
python scripts/package_release.py
```

Check the APK signer with apksigner before publishing. The existing sideload signing certificate SHA-256 is `03761b2c4bb747ed373d9d678e2444632f207954185b2d1fc03d5e90b1d87b22`. A newly generated local key cannot update that app. Keep signing material private.

The packaging step validates the two Android payloads and writes to `target/distributions/v0.1.0/`.

- `app/` contains the signed APK and its checksum.
- `engine/` contains the AAR, its checksum, two SDK ZIPs and two CLI ZIPs.
- The root contains SHA256SUMS and NOTICE.txt. Checksums use flat filenames for GitHub's release downloads.

Upload only those files to the corresponding GitHub tag. A version tag triggers the CLI container workflow. After the AAR is public, dispatch the Android SDK workflow with the version and AAR digest. Check both package jobs and the public download digests.
