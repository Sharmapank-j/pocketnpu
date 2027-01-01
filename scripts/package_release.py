"""Stage allowlisted app and engine files for GitHub Releases using Python 3.11+."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["package"]["version"]
DIST = ROOT / "target" / "distributions" / f"v{VERSION}"
APP = DIST / "app"
ENGINE = DIST / "engine"
BUILD = ROOT / "android" / "build"
ANDROID = ROOT / "target" / "aarch64-linux-android" / "release"
WINDOWS = ROOT / "target" / "release"
LICENSES = {
    "NOTICE.txt": ROOT / "crates/pocketnpu-core/assets/NOTICE.txt",
    "LICENSE-MIT": ROOT / "LICENSE-MIT",
    "LICENSE-APACHE": ROOT / "LICENSE-APACHE",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def checksum(file):
    return f"{sha256(file.read_bytes()).hexdigest()}  {file.name}\n"


def bundle(suffix, files):
    path = ENGINE / f"pocketnpu-engine-{VERSION}-{suffix}.zip"
    with zipfile.ZipFile(path, "w") as output:
        for name, source in sorted({**LICENSES, **files}.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = (0o100755 if name == "pocketnpu" else 0o100644) << 16
            output.writestr(info, source.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(path) as archive:
        require(archive.testzip() is None, f"Bad ZIP {path}")
    return path


def main():
    APP.mkdir(parents=True, exist_ok=True)
    ENGINE.mkdir(parents=True, exist_ok=True)
    apk = APP / f"pocketnpu-app-{VERSION}-android-arm64.apk"
    aar = ENGINE / f"pocketnpu-engine-{VERSION}.aar"
    shutil.copyfile(BUILD / "app/pocketnpu-app-arm64.apk", apk)
    shutil.copyfile(BUILD / "engine" / aar.name, aar)
    with zipfile.ZipFile(apk) as app, zipfile.ZipFile(aar) as sdk:
        require(all("\\" not in member.orig_filename for member in app.infolist()
                    if member.orig_filename.startswith("assets/")), "Nonportable APK asset path")
        require(app.testzip() is None and sdk.testzip() is None, "Corrupt APK or AAR")
        require("classes.dex" in app.namelist() and "classes.dex" not in sdk.namelist(), "Unexpected DEX layout")
        require("proguard.txt" in sdk.namelist(), "Missing JNI consumer rules")
        with zipfile.ZipFile(BytesIO(sdk.read("classes.jar"))) as jar:
            classes = [n for n in jar.namelist() if n.endswith(".class")]
            require("com/pocketnpu/engine/PocketNpuNative.class" in classes, "Missing Java bridge")
            require(all(n.startswith("com/pocketnpu/engine/") for n in classes), "App code in SDK")
        lib = sdk.read("jni/arm64-v8a/libpocketnpu_jni.so")
        require(lib == app.read("lib/arm64-v8a/libpocketnpu_jni.so"), "APK/SDK engine mismatch")
        require(lib == (ANDROID / "libpocketnpu_jni.so").read_bytes(), "Stale Android library")
        for z in [app, sdk]:
            require(z.read("assets/pocketnpu/VERSION").decode().strip() == VERSION, "Stale Android build")
            for name, source in LICENSES.items():
                require(z.read("assets/pocketnpu/" + name) == source.read_bytes(), "Missing license")
    exe = WINDOWS / "pocketnpu.exe"
    require(subprocess.check_output([str(exe), "version"], text=True).strip() == f"pocketnpu {VERSION}",
            "Stale Windows CLI")
    assets = [apk, aar]
    for os_name, binary in [("android-arm64", ANDROID / "pocketnpu"), ("windows-x64", exe)]:
        assets.append(bundle(os_name + "-cli", {
            binary.name: binary,
            "README.md": ROOT / "docs/CLI.md",
        }))
    assets.append(bundle("android-arm64-sdk", {
        aar.name: aar,
        "README.md": ROOT / "android/engine/README.md",
        "include/pocketnpu.h": ROOT / "include/pocketnpu.h",
    }))
    assets.append(bundle("windows-x64-sdk", {
        "pocketnpu_jni.dll": WINDOWS / "pocketnpu_jni.dll",
        "libpocketnpu_jni.dll.a": WINDOWS / "libpocketnpu_jni.dll.a",
        "include/pocketnpu.h": ROOT / "include/pocketnpu.h",
        "pocketnpu.py": ROOT / "python/pocketnpu.py",
        "README.md": ROOT / "docs/WINDOWS-SDK.md",
    }))
    for suffix, rel_path in [
        ("linux-x64-cli", ROOT / "target/x86_64-unknown-linux-musl/release/pocketnpu"),
        ("linux-arm64-cli", ROOT / "target/aarch64-unknown-linux-gnu/release/pocketnpu"),
        ("macos-arm64-cli", ROOT / "target/aarch64-apple-darwin/release/pocketnpu"),
    ]:
        if rel_path.is_file():
            assets.append(bundle(suffix, {
                rel_path.name: rel_path,
                "README.md": ROOT / "docs/CLI.md",
            }))
    for file in (apk, aar):
        file.with_name(file.name + ".sha256").write_text(checksum(file), encoding="ascii", newline="\n")
    notice = DIST / "NOTICE.txt"
    shutil.copyfile(LICENSES["NOTICE.txt"], notice)
    assets.append(notice)
    manifest = "".join(checksum(f) for f in sorted(assets))
    (DIST / "SHA256SUMS").write_text(manifest, encoding="ascii", newline="\n")
    print(manifest)


if __name__ == "__main__":
    main()
