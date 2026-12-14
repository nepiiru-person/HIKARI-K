# Run benchmark suites. Examples:
#   powershell -File scripts\run_bench.ps1 -Suite needle
#   powershell -File scripts\run_bench.ps1 -Suite humaneval,mbpp,gsm8k,agentic
param(
    [string]$Suite = "needle",
    [string]$Extra = ""
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONPATH = "$Root\src"
$env:HF_HOME = "$Root\datasets\hf_cache"
$argsList = @("-m", "hikari.bench.run_all", "--suite", $Suite)
if ($Extra) { $argsList += @("--extra", $Extra) }
& .\.venv\Scripts\python.exe @argsList
