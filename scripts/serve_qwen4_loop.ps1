# Start the native Windows Looped-Qwen4 server (Unsloth b13171 mix + loop v2.2).
# Runs with LLAMA_QSA_COMPACT_INDEXER=1, MoE GPU cache, and an RSS trim watchdog.
#
# Examples:
#   powershell -File scripts\serve_qwen4_loop.ps1                 # IQ2_XXS, loop 3 (default), 150k ctx
#   powershell -File scripts\serve_qwen4_loop.ps1 -Profile iq1    # IQ1_S, loop 2 (default)
#   powershell -File scripts\serve_qwen4_loop.ps1 -Profile iq1 -VisionLong # IQ1_S, loop 2 + 150k vision
#   powershell -File scripts\serve_qwen4_loop.ps1 -Profile iq2 -Loop 1 -VisionLong # IQ2_XXS, no loop + tuned 150k vision
param(
    [ValidateSet("iq2", "iq1")]
    [string]$Profile = "iq2",
    [ValidateSet(0, 1, 2, 3)]
    [int]$Loop = 0,
    [int]$Ctx = 163840,
    [int]$Port = 0,
    [int]$CacheMiB = 0,
    [switch]$Vision,
    [switch]$VisionLong,
    [switch]$Mmproj,
    [double]$TrimAboveMB = 5000
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if ($Port -le 0) { $Port = if ($env:HIKARI_LLAMA_PORT) { [int]$env:HIKARI_LLAMA_PORT } else { 8765 } }
$py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "project venv not found: $py" }
$cli = Join-Path $PSScriptRoot "qwen4_loop.py"
$pyArgs = @($cli, "start", "--profile", $Profile, "--ctx", "$Ctx", "--port", "$Port", "--trim-above-mb", "$TrimAboveMB")
if ($Loop -gt 0) { $pyArgs += @("--loop", "$Loop") }
if ($CacheMiB -gt 0) { $pyArgs += @("--cache-mib", "$CacheMiB") }
if ($Mmproj -or $Vision) { $pyArgs += "--mmproj" }
if ($VisionLong) { $pyArgs += "--vision-long" }
& $py @pyArgs
exit $LASTEXITCODE
