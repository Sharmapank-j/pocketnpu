# Shared settings and isolated temporary staging for Android builds.
$repoRoot = (Resolve-Path "$PSScriptRoot\..").Path
$env:Path = "$env:USERPROFILE\.cargo\bin;" + $env:Path
$sdkRoot = if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { "$env:LOCALAPPDATA\Android\Sdk" }
$androidJar = "$sdkRoot\platforms\android-35\android.jar"
$versionLine = Select-String -Path "$repoRoot\Cargo.toml" -Pattern '^version = "([^"]+)"$'
$version = $versionLine.Matches[0].Groups[1].Value
if ($version -notmatch '^[0-9]+\.[0-9]+\.[0-9]+(-[a-zA-Z0-9.]+)?$') { throw "Invalid workspace version" }
$env:RUSTFLAGS = "$env:RUSTFLAGS --remap-path-prefix=$env:USERPROFILE=/build".Trim()

function New-PocketStage([ValidateSet("engine","app")][string]$Component) {
    $path = "$repoRoot\android\build\$Component"
    foreach ($dir in @("$repoRoot\android","$repoRoot\android\build",$path)) {
        if (!(Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir | Out-Null }
        $item = Get-Item -LiteralPath $dir -Force
        if ($item.FullName -ne $dir -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            throw "Unexpected build path $dir"
        }
    }
    $stage = Join-Path $path ("work-" + [guid]::NewGuid().ToString("N"))
    (New-Item -ItemType Directory -Path $stage).FullName
}

function Remove-PocketStage([string]$Stage, [ValidateSet("engine","app")][string]$Component) {
    $path = (Resolve-Path -LiteralPath $Stage).Path
    if ((Split-Path $path -Parent) -ne "$repoRoot\android\build\$Component" -or
        (Split-Path $path -Leaf) -notmatch '^work-[0-9a-f]{32}$' -or
        ((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Invalid staging directory"
    }
    Remove-Item -LiteralPath $path -Recurse -Force
}
