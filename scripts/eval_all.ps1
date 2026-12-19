# Evaluate HIKARI. Run after scripts\serve.ps1.
param(
    [string]$Suite = "needle,humaneval,mbpp,gsm8k,agentic",
    [int]$Port = 0
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONPATH = "$Root\src"
$env:HF_HOME = "$Root\datasets\hf_cache"
if ($Port -le 0) { $Port = if ($env:HIKARI_LLAMA_PORT) { [int]$env:HIKARI_LLAMA_PORT } else { 8765 } }
$env:HIKARI_BASE_URL = "http://127.0.0.1:$Port"

try {
    $h = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 5
    if ($h.StatusCode -ne 200) { throw "server unhealthy" }
} catch {
    throw "llama-server is not running on port $Port. Start it with scripts\serve.ps1 -Port $Port"
}

& .\.venv\Scripts\python.exe -m hikari.bench.run_all --suite $Suite
