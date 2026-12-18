# PocketNPU Android app

[Install the ARM64 APK](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.0/pocketnpu-app-0.1.0-android-arm64.apk) · [Verify SHA-256](https://github.com/Sharmapank-j/pocketnpu/releases/download/v0.1.0/pocketnpu-app-0.1.0-android-arm64.apk.sha256)

The chat client runs on Android 10 or later. Open the app and choose a compatible local GGUF file. The APK includes the engine. Model weights for chat are separate.

Version 0.1.0 uses the same package and signing identity as the public Alpha.7 APK. To keep local chats, install the update over the existing app. If Android reports a signing conflict with a custom build, back up your data before changing installations.

## Build

UI resources and Android permissions belong to this module. The app packages Java classes, native code and licenses from the engine AAR. From the repository root on Windows with the Android SDK and JDK installed, run

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_android_apk.ps1 -EngineAar android/build/engine/pocketnpu-engine-0.1.0.aar
```

Omit the AAR argument to build the SDK from source first. The output is `android/build/app/pocketnpu-app-arm64.apk`. A fresh checkout generates a local signing key for development. Only builds signed by the original key can update the published APK.
