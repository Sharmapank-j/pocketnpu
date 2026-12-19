# Assemble the Android chat client using only the standalone engine AAR.
param(
    [switch]$Install,
    [switch]$Launch,
    [string]$DeviceId = "",
    [string]$EngineAar
)
$ErrorActionPreference = "Stop"
. "$PSScriptRoot\android_build_common.ps1"
if (!$EngineAar) {
    & "$PSScriptRoot\build_android_engine.ps1"
    $EngineAar = "$repoRoot\android\build\engine\pocketnpu-engine-$version.aar"
}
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


$appDir = "$repoRoot\android\app\src\main"
$manifest = "$appDir\AndroidManifest.xml"
$resDir = "$appDir\res"
$buildDir = New-PocketStage app
$appOut = "$repoRoot\android\build\app"
try {
    $genDir = "$buildDir\gen"
    $objDir = "$buildDir\obj"
    $dexDir = "$buildDir\dex"
    $assets = "$buildDir\assets\pocketnpu"
    New-Item -ItemType Directory -Force -Path $genDir,$objDir,$dexDir,$assets | Out-Null
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $engineJar = "$buildDir\pocketnpu-engine.jar"
    $soPath = "$buildDir\libpocketnpu_jni.so"
    $archive = [System.IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $EngineAar).Path)
    try {
        # Extract an allowlist only, never paths supplied by the archive.
        [System.IO.Compression.ZipFileExtensions]::ExtractToFile($archive.GetEntry("classes.jar"), $engineJar)
        [System.IO.Compression.ZipFileExtensions]::ExtractToFile($archive.GetEntry("jni/arm64-v8a/libpocketnpu_jni.so"), $soPath)
        foreach ($name in @("VERSION","NOTICE.txt","LICENSE-APACHE","LICENSE-MIT")) {
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($archive.GetEntry("assets/pocketnpu/$name"), "$assets\$name")
        }
    } finally { $archive.Dispose() }
    if ((Get-Content -LiteralPath "$assets\VERSION" -Raw).Trim() -ne $version) { throw "Engine version mismatch" }
    if (!(Select-String -LiteralPath $manifest -SimpleMatch ('android:versionName="' + $version + '"'))) { throw "App version mismatch" }
    $resZip = "$buildDir\res.zip"
    $baseApk = "$buildDir\base.apk"
    & $aapt2 compile --dir $resDir -o $resZip
    if ($LASTEXITCODE -ne 0) { throw "aapt2 compile failed" }
    & $aapt2 link -o $baseApk -I $androidJar --manifest $manifest --java $genDir -R $resZip --auto-add-overlay
    if ($LASTEXITCODE -ne 0) { throw "aapt2 link failed" }

    $appJavaFiles = @(
        Get-ChildItem -Path $genDir -Recurse -Filter *.java | ForEach-Object { $_.FullName }
        Get-ChildItem -Path "$appDir\java" -Recurse -Filter *.java | ForEach-Object { $_.FullName }
    )
    & javac -encoding UTF-8 --release 11 -cp "$androidJar;$engineJar" -d $objDir $appJavaFiles
    if ($LASTEXITCODE -ne 0) { throw "javac app failed" }


    $classFiles = Get-ChildItem -LiteralPath $objDir -Recurse -Filter *.class | ForEach-Object { $_.FullName }
    & $d8 --lib $androidJar --min-api 29 --output $dexDir $engineJar $classFiles
    if ($LASTEXITCODE) { throw "d8 failed" }
    $unalignedApk = "$buildDir\pocketnpu-unaligned.apk"
    Copy-Item $baseApk $unalignedApk -Force
    $zip = [System.IO.Compression.ZipFile]::Open($unalignedApk, [System.IO.Compression.ZipArchiveMode]::Update)
    try {
        # AAPT2 on Windows can write backslashes in nested asset names.
        # Use the same portable entry names as the standalone AAR.
        foreach ($name in @("VERSION","NOTICE.txt","LICENSE-APACHE","LICENSE-MIT")) {
            [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                $zip, "$assets\$name", "assets/pocketnpu/$name", [System.IO.Compression.CompressionLevel]::Optimal
            ) | Out-Null
        }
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
    & $zipalign -P 16 -f 4 $unalignedApk $alignedApk
    if ($LASTEXITCODE -ne 0) { throw "zipalign failed" }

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


    Copy-Item -LiteralPath $engineJar,$finalApk -Destination $appOut -Force
    $finalApk = "$appOut\pocketnpu-app-arm64.apk"
} finally {
    Remove-PocketStage $buildDir app
}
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
