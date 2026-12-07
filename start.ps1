param(
    [switch]$Build,
    [switch]$Test
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Refresh-ToolPath {
    $userPath = [System.Environment]::GetEnvironmentVariable("Path", "User")
    $machinePath = [System.Environment]::GetEnvironmentVariable("Path", "Machine")
    $combined = @($userPath, $machinePath, $env:Path) | Where-Object { $_ }
    $env:Path = ($combined -join ";")

    foreach ($dir in @(
        "$env:USERPROFILE\.cargo\bin",
        "$env:ProgramFiles\CMake\bin",
        "$env:ProgramFiles\nodejs",
        "$env:ProgramFiles\LLVM\bin"
    )) {
        if ((Test-Path $dir) -and ($env:Path -notlike "*$dir*")) {
            $env:Path = "$dir;$env:Path"
        }
    }
}

function Ensure-WinGetTool {
    param(
        [string]$CommandName,
        [string]$PackageId,
        [string]$DisplayName,
        [string]$OverrideArgs = ""
    )
    if (Get-Command $CommandName -ErrorAction SilentlyContinue) {
        return
    }
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if (-not $winget) {
        Write-Error "Missing '$CommandName'. Install $DisplayName, restart PowerShell, and re-run .\start.ps1."
        exit 1
    }
    Write-Host "Installing $DisplayName via winget..."
    $installArgs = @("install", "-e", "--id", $PackageId, "--accept-package-agreements", "--accept-source-agreements")
    if ($OverrideArgs) {
        $installArgs += @("--override", $OverrideArgs)
    }
    & $winget.Source @installArgs
    Refresh-ToolPath
}

function Has-VcTools {
    if (Get-Command cl.exe -ErrorAction SilentlyContinue) {
        return $true
    }
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $installPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if ($installPath) {
            return $true
        }
    }
    return $false
}

Refresh-ToolPath

if (-not (Has-VcTools)) {
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        Write-Host "Installing Visual Studio 2022 C++ Build Tools via winget..."
        & $winget.Source install -e --id Microsoft.VisualStudio.2022.BuildTools `
            --accept-package-agreements --accept-source-agreements `
            --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
        Refresh-ToolPath
    }
    else {
        Write-Error "Missing Visual Studio C++ Build Tools. Install Visual Studio Build Tools ('Desktop development with C++'), then re-run .\start.ps1."
        exit 1
    }
}

Ensure-WinGetTool -CommandName "node" -PackageId "OpenJS.NodeJS.LTS" -DisplayName "Node.js LTS"
Ensure-WinGetTool -CommandName "cmake" -PackageId "Kitware.CMake" -DisplayName "CMake"
Ensure-WinGetTool -CommandName "cargo" -PackageId "Rustlang.Rustup" -DisplayName "Rust (rustup)"

if ((Get-Command rustup-init -ErrorAction SilentlyContinue) -and (-not (Get-Command cargo -ErrorAction SilentlyContinue))) {
    Write-Host "Completing Rust toolchain setup..."
    & rustup-init -y
    Refresh-ToolPath
}

foreach ($cmd in @("node", "npm", "cargo", "cmake")) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) {
        Write-Error "Tool '$cmd' is installed or missing from PATH. Close and reopen PowerShell, then re-run .\start.ps1."
        exit 1
    }
}

if (-not (Test-Path "node_modules\.bin\tauri.cmd")) {
    Write-Host "Installing JavaScript dependencies..."
    npm install
}

if ($Test) {
    Write-Host "Running TableSide AI tests & build check..."
    npm test
    exit $LASTEXITCODE
}

if ($Build) {
    Write-Host "Building native TableSide AI installer..."
    npm run tauri build
    exit $LASTEXITCODE
}

Write-Host "Starting TableSide AI..."
npm run tauri dev
