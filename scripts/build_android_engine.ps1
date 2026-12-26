# Build the reusable Android SDK without compiling the chat app.
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\android_build_common.ps1"
$ndkRoot = $env:ANDROID_NDK_HOME
if (-not $ndkRoot) {
    $ndkRoot = Get-ChildItem -LiteralPath "$sdkRoot\ndk" -Directory |
        Where-Object { $_.Name -match '^\d+(\.\d+){1,3}$' } |
        Sort-Object { [version]$_.Name } -Descending |
        Select-Object -First 1 -ExpandProperty FullName
}
$compiler = "$ndkRoot\toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android29-clang.cmd"
if (-not (Test-Path -LiteralPath $compiler)) { throw "Set ANDROID_NDK_HOME to a Windows Android NDK installation." }
Push-Location $repoRoot
try {
    $previousLinker = $env:CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER
    $env:CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER = $compiler
    cargo build --locked --release --target aarch64-linux-android -p pocketnpu-jni
    if ($LASTEXITCODE -ne 0) { throw "cargo build pocketnpu-jni failed" }
} finally {
    $env:CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER = $previousLinker
    Pop-Location
}

$soPath = "$repoRoot\target\aarch64-linux-android\release\libpocketnpu_jni.so"
if (-not (Test-Path $soPath)) { throw "Expected .so not found at $soPath" }


$engineDir = "$repoRoot\android\engine\src\main"
$stage = New-PocketStage engine
try {
    $aar = "$stage\library"
    $classes = "$stage\classes"
    $lib = "$aar\jni\arm64-v8a"
    $notices = "$aar\assets\pocketnpu"
    New-Item -ItemType Directory -Force -Path $classes,$lib,$notices | Out-Null
    $sources = Get-ChildItem -LiteralPath "$engineDir\java" -Recurse -Filter *.java | ForEach-Object { $_.FullName }
    & javac -encoding UTF-8 --release 11 -cp $androidJar -d $classes $sources
    if ($LASTEXITCODE) { throw "Engine Java compilation failed" }
    & jar cf "$aar\classes.jar" -C $classes .
    if ($LASTEXITCODE) { throw "Engine JAR creation failed" }
    Copy-Item -LiteralPath $soPath -Destination $lib
    Copy-Item -LiteralPath "$engineDir\AndroidManifest.xml","$engineDir\proguard.txt" -Destination $aar
    Copy-Item -LiteralPath "$repoRoot\crates\pocketnpu-core\assets\NOTICE.txt","$repoRoot\LICENSE-MIT","$repoRoot\LICENSE-APACHE" -Destination $notices
    Set-Content "$notices\VERSION" -Value $version -Encoding Ascii
    $engineOutDir = "$repoRoot\android\build\engine"
    New-Item -ItemType Directory -Force -Path $engineOutDir | Out-Null
    Get-ChildItem -LiteralPath $engineOutDir -Filter "pocketnpu-engine-*.aar" -ErrorAction SilentlyContinue | Remove-Item -Force
    $output = "$engineOutDir\pocketnpu-engine-$version.aar"
    & jar --create --no-manifest --file "$stage\engine.aar" -C $aar .
    if ($LASTEXITCODE) { throw "AAR creation failed" }
    Copy-Item -LiteralPath "$stage\engine.aar" -Destination $output -Force
    Write-Host "Built $output"
} finally {
    Remove-PocketStage $stage engine
}
