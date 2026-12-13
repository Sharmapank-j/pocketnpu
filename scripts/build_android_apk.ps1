<#
.SYNOPSIS
    Builds `libpocketnpu_jni.so` (aarch64-linux-android), packages, aligns, and signs `PocketNPU` Android APK,
    and optionally installs/launches it via ADB.
#>
param(
    [switch]$Install,
    [switch]$Launch,
    [string]$DeviceId = ""
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path "$PSScriptRoot\..").Path
$env:Path = "$env:USERPROFILE\.cargo\bin;" + $env:Path

$sdkRoot = if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { "$env:LOCALAPPDATA\Android\Sdk" }
$ndkRoot = $env:ANDROID_NDK_HOME
if (-not $ndkRoot) {
    $ndkRoot = Get-ChildItem -LiteralPath "$sdkRoot\ndk" -Directory |
        Where-Object { $_.Name -match '^\d+(\.\d+){1,3}$' } |
        Sort-Object { [version]$_.Name } -Descending |
        Select-Object -First 1 -ExpandProperty FullName
}
$compiler = "$ndkRoot\toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android29-clang.cmd"
if (-not (Test-Path -LiteralPath $compiler)) { throw "Set ANDROID_NDK_HOME to a Windows Android NDK installation." }
$androidJar = "$sdkRoot\platforms\android-35\android.jar"
$buildTools = @("36.0.0", "35.0.0", "34.0.0") |
    ForEach-Object { "$sdkRoot\build-tools\$_" } |
    Where-Object { Test-Path $_ } |
    Select-Object -First 1
if (-not $buildTools) { throw "No Android SDK build-tools found under $sdkRoot\build-tools" }
$aapt2 = "$buildTools\aapt2.exe"
$d8 = "$buildTools\d8.bat"
$zipalign = "$buildTools\zipalign.exe"
$apksigner = "$buildTools\apksigner.bat"

foreach ($tool in @($androidJar, $aapt2, $d8, $zipalign, $apksigner)) {
    if (-not (Test-Path $tool)) {
        throw "Required Android SDK tool/file not found: $tool"
    }
}

Write-Host "==> [1/6] Building native JNI shared library (aarch64-linux-android release)..."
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

$buildDir = "$repoRoot\android\build"
$genDir = "$buildDir\gen"
$objDir = "$buildDir\obj"
$dexDir = "$buildDir\dex"
if (Test-Path -LiteralPath $buildDir) {
    foreach ($path in @("$repoRoot\android", $buildDir)) {
        $item = Get-Item -LiteralPath $path -Force
        if ($item.FullName -ne $path -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Unexpected Android build path: $path"
        }
    }
    Remove-Item -LiteralPath $buildDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $genDir, $objDir, $dexDir | Out-Null

$appDir = "$repoRoot\android\app\src\main"
$engineDir = "$repoRoot\android\engine\src\main"
$manifest = "$appDir\AndroidManifest.xml"
$resDir = "$appDir\res"
$engineObjDir = "$buildDir\engine_obj"
$engineJar = "$buildDir\pocketnpu-engine.jar"
New-Item -ItemType Directory -Force -Path $engineObjDir | Out-Null

Write-Host "==> [2/7] Compiling resources and linking base APK (aapt2)..."
$resZip = "$buildDir\res.zip"
$baseApk = "$buildDir\base.apk"
& $aapt2 compile --dir $resDir -o $resZip
if ($LASTEXITCODE -ne 0) { throw "aapt2 compile failed" }
& $aapt2 link -o $baseApk -I $androidJar --manifest $manifest --java $genDir -R $resZip --auto-add-overlay
if ($LASTEXITCODE -ne 0) { throw "aapt2 link failed" }

Write-Host "==> [3/7] Compiling standalone Engine component (com.pocketnpu.engine -> pocketnpu-engine.jar)..."
$engineJavaFiles = Get-ChildItem -Path "$engineDir\java" -Recurse -Filter *.java | ForEach-Object { $_.FullName }
& javac --release 11 -cp $androidJar -d $engineObjDir $engineJavaFiles
if ($LASTEXITCODE -ne 0) { throw "javac engine failed" }
& jar cf $engineJar -C $engineObjDir .
if ($LASTEXITCODE -ne 0) { throw "jar engine failed" }

Write-Host "==> [4/7] Compiling App component (com.pocketnpu.app against pocketnpu-engine.jar)..."
$appJavaFiles = @(
    Get-ChildItem -Path $genDir -Recurse -Filter *.java | ForEach-Object { $_.FullName }
    Get-ChildItem -Path "$appDir\java" -Recurse -Filter *.java | ForEach-Object { $_.FullName }
)
& javac --release 11 -cp "$androidJar;$engineJar" -d $objDir $appJavaFiles
if ($LASTEXITCODE -ne 0) { throw "javac app failed" }

Write-Host "==> [5/7] Translating Engine + App bytecode to DEX (d8)..."
$classFiles = @(
    Get-ChildItem -Path $engineObjDir -Recurse -Filter *.class | ForEach-Object { $_.FullName }
    Get-ChildItem -Path $objDir -Recurse -Filter *.class | ForEach-Object { $_.FullName }
)
& $d8 --lib $androidJar --min-api 29 --output $dexDir $classFiles
if ($LASTEXITCODE -ne 0) { throw "d8 failed" }

Write-Host "==> [6/7] Bundling classes.dex and lib/arm64-v8a/libpocketnpu_jni.so..."
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$unalignedApk = "$buildDir\pocketnpu-unaligned.apk"
Copy-Item $baseApk $unalignedApk -Force
$zip = [System.IO.Compression.ZipFile]::Open($unalignedApk, [System.IO.Compression.ZipArchiveMode]::Update)
try {
    [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
        $zip, "$dexDir\classes.dex", "classes.dex", [System.IO.Compression.CompressionLevel]::Optimal
    ) | Out-Null
    [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
        $zip, $soPath, "lib/arm64-v8a/libpocketnpu_jni.so", [System.IO.Compression.CompressionLevel]::NoCompression
    ) | Out-Null
} finally {
    $zip.Dispose()
}

$alignedApk = "$buildDir\pocketnpu-aligned.apk"
& $zipalign -p -f 4 $unalignedApk $alignedApk
if ($LASTEXITCODE -ne 0) { throw "zipalign failed" }

Write-Host "==> [6/6] Signing and verifying APK (apksigner)..."
$keystore = "$repoRoot\android\debug.keystore"
if (-not (Test-Path $keystore)) {
    & keytool -genkeypair -v -keystore $keystore -storepass android -alias androiddebugkey -keypass android `
        -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=PocketNPU Debug,O=PocketNPU,C=US" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "keytool failed" }
}

$finalApk = "$buildDir\pocketnpu-app-arm64.apk"
& $apksigner sign --ks $keystore --ks-key-alias androiddebugkey --ks-pass pass:android --key-pass pass:android --out $finalApk $alignedApk
if ($LASTEXITCODE -ne 0) { throw "apksigner sign failed" }
& $apksigner verify $finalApk
if ($LASTEXITCODE -ne 0) { throw "apksigner verify failed" }

Write-Host "Built and signed APK: $finalApk"

if ($Install -or $Launch) {
    $adbArgs = if ($DeviceId) { @("-s", $DeviceId) } else { @() }
    & adb @adbArgs install -r $finalApk
    if ($LASTEXITCODE -ne 0) { throw "adb install failed" }
    if ($Launch) {
        & adb @adbArgs shell am start -n "com.pocketnpu.app/.MainActivity"
        if ($LASTEXITCODE -ne 0) { throw "adb am start failed" }
    }
}
