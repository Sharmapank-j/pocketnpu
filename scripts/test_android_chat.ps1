# Exercise the installed APK or a signed candidate without writing to the user's chats.
param(
    [Parameter(Mandatory)][string]$DeviceId,
    [switch]$Candidate,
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
    if ($LASTEXITCODE) {
        $testName = if ($args[1] -match 'com\.pocketnpu\.(?:tests|app)\.(Device\w+Smoke)') {
            $Matches[1]
        } else { $args[0] }
        throw "Android step $testName failed with exit code $LASTEXITCODE"
    }
}

$localApk = "$build\pocketnpu-app-arm64.apk"
if ($Candidate) {
    & "$root\scripts\update_android.ps1" -VerifyOnly
} else {
    $apk = (Invoke-PocketDevice shell pm path com.pocketnpu.app | Select-Object -First 1) -replace '^package:', ''
    if ($apk -notmatch '^/data/app/[a-zA-Z0-9_./=~-]+/base\.apk$') { throw "Unexpected package path" }
    $hash = (Invoke-PocketDevice shell sha256sum $apk).Split(' ')[0]
    if ($hash -ne (Get-FileHash $localApk).Hash) { throw "Installed APK differs from local build" }
}

$app = "$root\android\app\src\main\java\com\pocketnpu\app"
$tests = "$root\android\tests"
$inputs = @(
    "$tests\DeviceChatSmoke.java", "$tests\DeviceHistorySmoke.java",
    "$tests\DeviceMcpSmoke.java", "$tests\DeviceFeatureSmoke.java",
    "$app\ChatStorage.java", "$app\McpConnection.java", "$app\ToolRequest.java", "$app\TurnContext.java"
)
& javac -encoding UTF-8 --release 11 -cp "$jar;$build\pocketnpu-engine.jar" -d $out @inputs
if ($LASTEXITCODE) { throw "Could not compile device tests" }
# Never package the compiled copies of app classes. Resolve them from the APK under test.
$checks = @(
    "$out\com\pocketnpu\tests\DeviceChatSmoke.class",
    "$out\com\pocketnpu\app\DeviceHistorySmoke.class",
    "$out\com\pocketnpu\app\DeviceMcpSmoke.class",
    "$out\com\pocketnpu\app\DeviceFeatureSmoke.class"
)
& "$($tools.FullName)\d8.bat" --min-api 29 --lib $jar --classpath "$build\pocketnpu-engine.jar" --output $out @checks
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
    if ($Candidate) {
        $apk = "$remote/candidate.apk"
        Invoke-PocketDevice push $localApk $apk
        Invoke-PocketDevice shell chmod 444 $apk
        if ((Invoke-PocketDevice shell sha256sum $apk).Split(' ')[0] -ne (Get-FileHash $localApk).Hash) {
            throw "Candidate transfer mismatch"
        }
    }
    Invoke-PocketDevice shell "chmod 444 $remote/classes.dex && CLASSPATH=$remote/classes.dex:$apk app_process /system/bin com.pocketnpu.app.DeviceHistorySmoke $remote"
    Invoke-PocketDevice shell "CLASSPATH=$remote/classes.dex:$apk app_process /system/bin com.pocketnpu.app.DeviceMcpSmoke"
    Invoke-PocketDevice shell "CLASSPATH=$remote/classes.dex:$apk app_process -Djava.library.path=$remote /system/bin com.pocketnpu.app.DeviceFeatureSmoke $Model $remote"
    Invoke-PocketDevice shell "CLASSPATH=$remote/classes.dex:$apk app_process -Djava.library.path=$remote /system/bin com.pocketnpu.tests.DeviceChatSmoke $Model $remote"
} finally {
    if ($Candidate) { Invoke-PocketDevice shell rm -f "$remote/candidate.apk" }
    Invoke-PocketDevice shell rm -f "$remote/classes.dex" "$remote/libpocketnpu_jni.so"
    Invoke-PocketDevice shell rmdir $remote
}
