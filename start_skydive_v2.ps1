[CmdletBinding(PositionalBinding=$false)]
param(
    [switch]$Execute,
    [switch]$Admin,
    [switch]$AutoConfirm,
    [switch]$NoMic,
    [switch]$Tts,
    [switch]$NoTts,
    [switch]$NoOverlay,
    [switch]$NoPrewarm,
    [switch]$NoBrain,
    [ValidateSet("auto","fast","deep")][string]$BrainMode = "auto",
    [string]$RemoteUrl,
    [string]$RemoteToken
)

$ErrorActionPreference = "Stop"
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator
)
if ($Admin -and -not $isAdmin) {
    $q = { param($s) '"' + ($s -replace '"', '\"') + '"' }
    $fwd = @("-NoExit", "-ExecutionPolicy", "Bypass", "-File", (& $q $MyInvocation.MyCommand.Path))
    if ($Execute) { $fwd += "-Execute" }
    if ($AutoConfirm) { $fwd += "-AutoConfirm" }
    if ($NoMic) { $fwd += "-NoMic" }
    if ($Tts) { $fwd += "-Tts" }
    if ($NoTts) { $fwd += "-NoTts" }
    if ($NoOverlay) { $fwd += "-NoOverlay" }
    if ($NoPrewarm) { $fwd += "-NoPrewarm" }
    if ($NoBrain) { $fwd += "-NoBrain" }
    if ($BrainMode -ne "auto") { $fwd += @("-BrainMode", $BrainMode) }
    if ($RemoteUrl) { $fwd += @("-RemoteUrl", (& $q $RemoteUrl)) }
    if ($RemoteToken) { $fwd += @("-RemoteToken", (& $q $RemoteToken)) }
    Write-Host "[SkyDive-v2] Elevating to Administrator (required for clicking elevated apps like Task Manager)..." -ForegroundColor Cyan
    Start-Process -FilePath "powershell.exe" -Verb RunAs -ArgumentList $fwd
    return
}
if ($Execute) {
    if ($isAdmin) {
        Write-Host "[SkyDive-v2] MODE: LIVE EXECUTE (Admin / UIPI unlocked)" -ForegroundColor Green
    } else {
        Write-Host "[SkyDive-v2] MODE: LIVE EXECUTE (Standard user; pass -Admin to click inside elevated apps like Task Manager)" -ForegroundColor Green
    }
} else {
    Write-Host "[SkyDive-v2] MODE: DRY-RUN SIMULATION (no real input; pass -Execute to enable control)" -ForegroundColor Yellow
}
$previousProxy = $env:NO_PROXY
$SupPy = Join-Path $PSScriptRoot "engine_v2\supervisor.py"
$PythonExe = $env:SKYDIVE_PYTHON
if (-not $PythonExe -or -not (Test-Path $PythonExe)) {
    $envLocal = Join-Path $PSScriptRoot ".env.local"
    if (Test-Path $envLocal) {
        foreach ($line in Get-Content $envLocal -ErrorAction SilentlyContinue) {
            if ($line -match '^\s*SKYDIVE_PYTHON\s*=\s*(.+)$') {
                $cand = $Matches[1].Trim().Trim('"').Trim("'")
                if ($cand -and (Test-Path $cand)) { $PythonExe = $cand; break }
            }
        }
    }
}
if (-not $PythonExe -or -not (Test-Path $PythonExe)) {
    $localVenv = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    if (Test-Path $localVenv) { $PythonExe = $localVenv }
}
if (-not $PythonExe -or -not (Test-Path $PythonExe)) {
    $PythonExe = (Get-Command python).Source
}

$supArgs = @("-u", $SupPy, "--brain-mode", $BrainMode.ToLowerInvariant())
if ($AutoConfirm) { $supArgs += "--auto-confirm" }
if ($Execute) { $supArgs += "--execute" }
if ($NoMic) { $supArgs += "--no-mic" }
if ($NoOverlay) { $supArgs += "--no-overlay" }
if ($Tts) { $supArgs += "--tts" }
if ($NoTts) { $supArgs += "--no-tts" }
if ($NoPrewarm) { $supArgs += "--no-prewarm" }
if ($NoBrain) { $supArgs += "--no-brain" }

if ($RemoteUrl) { $supArgs += @("--remote-url", $RemoteUrl) }
$previousToken = $env:SKYDIVE_REMOTE_TOKEN
try {
    $env:NO_PROXY = "127.0.0.1,localhost"
    if ($RemoteToken) { $env:SKYDIVE_REMOTE_TOKEN = $RemoteToken }
    & $PythonExe @supArgs
} finally {
    $env:NO_PROXY = $previousProxy
    $env:SKYDIVE_REMOTE_TOKEN = $previousToken
}
