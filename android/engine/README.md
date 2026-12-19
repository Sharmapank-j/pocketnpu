# PocketNPU Android engine SDK

[Standalone AAR](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.1/pocketnpu-engine-0.1.1.aar) · [AAR checksum](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.1/pocketnpu-engine-0.1.1.aar.sha256)

Use Android 10 or newer on ARM64. The SDK contains Java classes under `com.pocketnpu.engine`, the Rust JNI library, consumer rules and notices. It contains no chat UI, launcher activity or GGUF language model. The host app owns model selection, permissions and lifecycle.

Copy the AAR into your module's `libs` directory. In the module's Gradle Kotlin build file, add

```kotlin
dependencies {
    implementation(files("libs/pocketnpu-engine-0.1.1.aar"))
}
```

For GitHub Packages, use `com.pocketnpu:pocketnpu-engine:0.1.1` with package read access to `https://maven.pkg.github.com/sharmapank-j/pocketnpu`. Choose only one dependency source.

Create `PocketNpuEngine(applicationContext)` in the host and call `shutdown()` when finished. The SDK ZIP also contains the C header. The shared library is in the AAR at `jni/arm64-v8a/libpocketnpu_jni.so`.

## Build from source

With Rust, the aarch64-linux-android target, Java 17+, Android SDK platform 35 and an Android NDK on Windows, run `powershell -ExecutionPolicy Bypass -File scripts/build_android_engine.ps1` at the repository root. The standalone build writes `android/build/engine/pocketnpu-engine-0.1.1.aar` and does not compile the chat client.
