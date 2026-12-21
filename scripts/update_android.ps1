# Verify an existing signed build, then optionally replace PocketNPU in place.
[CmdletBinding(DefaultParameterSetName = 'Check')]
param(
    [Parameter(ParameterSetName = 'Check')][switch]$VerifyOnly,
    [Parameter(Mandatory, ParameterSetName = 'Device')]
    [ValidatePattern('^[a-zA-Z0-9_.:-]+$')][string]$DeviceId,
    [Parameter(ParameterSetName = 'Device')][switch]$Launch
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\android_build_common.ps1"
$apk = "$repoRoot\android\build\app\pocketnpu-app-arm64.apk"
$aar = "$repoRoot\android\build\engine\pocketnpu-engine-$version.aar"
$lib = "$repoRoot\target\aarch64-linux-android\release\libpocketnpu_jni.so"
$tools = @('36.0.0','35.0.0','34.0.0') | ForEach-Object { "$sdkRoot\build-tools\$_" } |
    Where-Object { Test-Path -LiteralPath "$_\apksigner.bat" } | Select-Object -First 1
if (!$tools) { throw 'Android build tools are required.' }
$cert = '03761b2c4bb747ed373d9d678e2444632f207954185b2d1fc03d5e90b1d87b22'
$signatures = & "$tools\apksigner.bat" verify --print-certs $apk
if ($LASTEXITCODE -or !($signatures -contains "Signer #1 certificate SHA-256 digest: $cert")) {
    throw 'Signature mismatch. Use the existing PocketNPU sideload key.'
}
$badging = & "$tools\aapt2.exe" dump badging $apk
if ($LASTEXITCODE -or !$badging -or $badging[0] -notmatch "^package: name='com\.pocketnpu\.app' versionCode='(\d+)' versionName='([^']+)'") {
    throw 'Unexpected application package.'
}
$code = [long]$Matches[1]
if ($Matches[2] -ne $version) { throw 'APK and workspace versions differ.' }
Add-Type -AssemblyName System.IO.Compression.FileSystem
function Get-PocketLibraryHash([string]$archivePath, [string]$entryName) {
    $zip = [IO.Compression.ZipFile]::OpenRead($archivePath)
    try {
        $entries = @($zip.Entries | Where-Object { $_.FullName -ceq $entryName })
        if ($entries.Count -ne 1) { throw "Expected a single $entryName" }
        $stream = $entries[0].Open()
        try { (Get-FileHash -InputStream $stream -Algorithm SHA256).Hash }
        finally { $stream.Dispose() }
    } finally { $zip.Dispose() }
}
$engine = (Get-FileHash -LiteralPath $lib).Hash
if ((Get-PocketLibraryHash $apk 'lib/arm64-v8a/libpocketnpu_jni.so') -ne $engine -or
    (Get-PocketLibraryHash $aar 'jni/arm64-v8a/libpocketnpu_jni.so') -ne $engine) {
    throw 'The local JNI build, APK and AAR do not contain the same engine.'
}
$hash = (Get-FileHash -LiteralPath $apk).Hash
Write-Host "Verified PocketNPU $version ($code) | APK $hash | JNI $engine"
if (!$DeviceId) { return }

function Invoke-PocketAdb {
    $result = & adb -s $DeviceId @args
    if ($LASTEXITCODE) { throw "Device command failed ($($args[0])). Existing app data must be retained." }
    $result
}
function Get-PocketInstalledHash {
    $path = Invoke-PocketAdb shell pm path com.pocketnpu.app | Select-Object -First 1
    if (!$path) { return '' }
    if ($path -notmatch '^package:(/data/app/[a-zA-Z0-9_./=~-]+/base\.apk)$') { throw 'Unexpected package path.' }
    $digest = Invoke-PocketAdb shell sha256sum $Matches[1]
    return ($digest -split '\s+')[0]
}
if ((Invoke-PocketAdb get-state) -ne 'device') { throw 'Connect and authorize the target device.' }
if ((Get-PocketInstalledHash) -ne $hash) {
    # Android enforces existing signer and downgrade checks. Never uninstall or clear data.
    $install = Invoke-PocketAdb install -r $apk
    if (!($install -contains 'Success')) { throw "Installation failed. $install" }
    if ((Get-PocketInstalledHash) -ne $hash) { throw 'Installed APK does not match the local build.' }
}
Write-Host 'Installed PocketNPU matches the verified APK.'
if ($Launch) {
    $start = Invoke-PocketAdb shell am start -W -n com.pocketnpu.app/.MainActivity
    if (!($start -match '^Status: ok')) { throw "Could not confirm launch. $start" }
    $start
}
