# Exercise the installed APK's Java and native code without writing to the user's chats.
param(
    [Parameter(Mandatory)][string]$DeviceId,
    [Parameter(Mandatory)][ValidatePattern('^/[a-zA-Z0-9_./-]+$')][string]$Model
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot\..").Path
$sdk = if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { "$env:LOCALAPPDATA\Android\Sdk" }
$tools = Get-ChildItem -LiteralPath "$sdk\build-tools" -Directory |
    Where-Object { $_.Name -match '^\d+\.\d+\.\d+$' } |
    Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
$jar = "$sdk\platforms\android-35\android.jar"
$build = "$root\android\build\app"
$out = "$root\target\android-chat-smoke"
New-Item -ItemType Directory -Path $out -Force | Out-Null
function Invoke-PocketDevice {
    & adb -s $DeviceId @args
    if ($LASTEXITCODE) { throw "Android device command failed" }
}

$apk = (Invoke-PocketDevice shell pm path com.pocketnpu.app | Select-Object -First 1) -replace '^package:', ''
if ($apk -notmatch '^/data/app/[a-zA-Z0-9_./=~-]+/base\.apk$') { throw "Unexpected package path" }
$hash = (Invoke-PocketDevice shell sha256sum $apk).Split(' ')[0]
if ($hash -ne (Get-FileHash "$build\pocketnpu-app-arm64.apk").Hash) { throw "Installed APK differs from local build" }

& javac -encoding UTF-8 --release 11 -cp "$jar;$build\pocketnpu-engine.jar" -d $out "$root\android\tests\DeviceChatSmoke.java" `
    "$root\android\tests\DeviceHistorySmoke.java" "$root\android\app\src\main\java\com\pocketnpu\app\ChatStorage.java"
if ($LASTEXITCODE) { throw "Could not compile chat smoke test" }
& "$($tools.FullName)\d8.bat" --min-api 29 --lib $jar --classpath "$build\pocketnpu-engine.jar" --output $out "$out\com\pocketnpu\tests\DeviceChatSmoke.class" `
    "$out\com\pocketnpu\app\DeviceHistorySmoke.class"
if ($LASTEXITCODE) { throw "Could not create test DEX" }

Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::OpenRead("$build\pocketnpu-app-arm64.apk")
try {
    $entry = $zip.GetEntry("lib/arm64-v8a/libpocketnpu_jni.so")
    [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, "$out\libpocketnpu_jni.so", $true)
} finally {
    $zip.Dispose()
}

$remote = Invoke-PocketDevice shell mktemp -d /data/local/tmp/pnpu-chat-XXXXXX
if ($remote -notmatch '^/data/local/tmp/pnpu-chat-[a-zA-Z0-9]{6}$') { throw "Unexpected test directory" }
try {
    Invoke-PocketDevice push "$out\classes.dex" "$out\libpocketnpu_jni.so" "$remote/"
    # Only inject test classes. Use the installed APK for ChatStorage and the engine.
    Invoke-PocketDevice shell "chmod 444 $remote/classes.dex && CLASSPATH=$remote/classes.dex:$apk app_process /system/bin com.pocketnpu.app.DeviceHistorySmoke $remote"
    Invoke-PocketDevice shell "CLASSPATH=$remote/classes.dex:$apk app_process -Djava.library.path=$remote /system/bin com.pocketnpu.tests.DeviceChatSmoke $Model $remote"
} finally {
    # Only the two test files and the empty, unique temporary directory are removed.
    Invoke-PocketDevice shell rm -f "$remote/classes.dex" "$remote/libpocketnpu_jni.so"
    Invoke-PocketDevice shell rmdir $remote
}
