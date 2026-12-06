param(
    [switch]$Build,
    [switch]$Test
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

foreach ($cmd in @("node", "npm", "cargo", "cmake")) {
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) {
        Write-Error "Missing required tool '$cmd'. Install Node.js 18+, Rust (https://rustup.rs), CMake, and Visual Studio C++ Build Tools, then re-run .\start.ps1."
        exit 1
    }
}

if (-not (Test-Path "node_modules")) {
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
