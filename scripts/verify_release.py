"""Verify the complete, flat GitHub download set or a staged distribution."""
import hashlib
from pathlib import Path
import re
import sys
import zipfile


def verify(directory, version):
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(-[a-zA-Z0-9.]+)?", version):
        raise ValueError("Invalid version")
    prefix = f"pocketnpu-engine-{version}"
    apk = f"pocketnpu-app-{version}-android-arm64.apk"
    aar = prefix + ".aar"
    bundles = [f"{prefix}-{platform}-{kind}.zip"
               for platform in ("android-arm64", "windows-x64") for kind in ("cli", "sdk")]
    names = [apk, aar, "NOTICE.txt", *bundles]
    expected = set(names + ["SHA256SUMS", apk + ".sha256", aar + ".sha256"])
    paths = [p for p in directory.rglob("*") if p.is_file()]
    files = {p.name: p for p in paths}
    if set(files) != expected or len(paths) != len(expected):
        raise ValueError(f"Unexpected or duplicate downloads {set(files) ^ expected}")

    def line(name):
        with files[name].open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() + "  " + name + "\n"

    manifest = files["SHA256SUMS"].read_text("ascii").splitlines(keepends=True)
    if sorted(manifest) != sorted(map(line, names)):
        raise ValueError("Release checksum mismatch")
    for name in (apk, aar):
        if files[name + ".sha256"].read_text("ascii") != line(name):
            raise ValueError(f"Checksum mismatch for {name}")
    for name in bundles + [apk, aar]:
        with zipfile.ZipFile(files[name]) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"Corrupt archive {name}")
    with zipfile.ZipFile(files[apk]) as app, zipfile.ZipFile(files[aar]) as sdk:
        # The original Windows AAPT2 builds used a backslash in APK
        # metadata only. Match exact raw entry names on both Windows and
        # Linux. Reject duplicate aliases and require canonical AAR paths.
        for name in ("VERSION", "NOTICE.txt", "LICENSE-APACHE", "LICENSE-MIT"):
            path = "assets/pocketnpu/" + name
            accepted = {path}
            if version in ("0.1.0", "0.1.1"):
                accepted.add("assets/pocketnpu\\" + name)
            app_entries = [z for z in app.infolist() if z.orig_filename in accepted]
            sdk_entries = [z for z in sdk.infolist() if z.orig_filename == path]
            if len(app_entries) != 1 or len(sdk_entries) != 1:
                raise ValueError(f"Missing or ambiguous Android metadata {name}")
            payload = sdk.read(sdk_entries[0])
            if app.read(app_entries[0]) != payload:
                raise ValueError(f"Android metadata mismatch {name}")
            if name == "VERSION" and payload.decode("ascii").strip() != version:
                raise ValueError("Android version mismatch")
        if app.read("lib/arm64-v8a/libpocketnpu_jni.so") != sdk.read("jni/arm64-v8a/libpocketnpu_jni.so"):
            raise ValueError("Android engine mismatch")
    with zipfile.ZipFile(files[prefix + "-android-arm64-sdk.zip"]) as bundle:
        if bundle.read(aar) != files[aar].read_bytes():
            raise ValueError("SDK contains a different AAR")
    print(f"Verified {len(files)} files for PocketNPU {version}")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), sys.argv[2])
