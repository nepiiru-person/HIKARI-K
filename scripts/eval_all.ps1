# Evaluate HIKARI. Run after scripts\serve.ps1.
param(
    [string]$Suite = "needle,humaneval,mbpp,gsm8k,agentic"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONPATH = "$Root\src"
$env:HF_HOME = "$Root\datasets\hf_cache"

try {
    $h = Invoke-WebRequest -Uri "http://127.0.0.1:8765/health" -TimeoutSec 5
    if ($h.StatusCode -ne 200) { throw "server unhealthy" }
} catch {
    throw "llama-server is not running. Start it with scripts\serve.ps1"
}

& .\.venv\Scripts\python.exe -m hikari.bench.run_all --suite $Suite
