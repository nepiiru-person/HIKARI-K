# Start llama-server for short/medium-context benchmarks (HumanEval, MBPP, agent).
# Long-context proof (262k) uses scripts\serve.ps1 instead.
param(
    [int]$Ctx = 16384,
    [int]$Parallel = 1
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "0"
if (-not (Test-Path "logs")) { New-Item -ItemType Directory -Path logs | Out-Null }

$args = @(
    "-m", "models\qwen35-4b\Qwen3.5-4B-Q4_K_M.gguf",
    "--host", "127.0.0.1", "--port", "8765",
    "--ctx-size", "$Ctx",
    "-ngl", "99",
    "--device", "CUDA0",
    "--load-mode", "none",
    "--flash-attn", "on",
    "--cache-type-k", "q8_0",
    "--cache-type-v", "q8_0",
    "--batch-size", "1024",
    "--ubatch-size", "256",
    "--threads", "4",
    "--parallel", "$Parallel",
    "--ctx-checkpoints", "0",
    "--cache-ram", "0",
    "--jinja",
    "--metrics",
    "--no-webui"
)
$p = Start-Process -FilePath ".\vendor\llama\llama-server.exe" -ArgumentList $args `
    -RedirectStandardOutput "logs\server_eval.out.log" -RedirectStandardError "logs\server_eval.err.log" `
    -PassThru -WindowStyle Hidden
$p.Id | Out-File -Encoding ascii logs\server.pid
Write-Host "llama-server (eval) PID $($p.Id), ctx=$Ctx, parallel=$Parallel"
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Seconds 2
    try {
        $h = Invoke-WebRequest -Uri "http://127.0.0.1:8765/health" -TimeoutSec 2
        if ($h.StatusCode -eq 200) { Write-Host "ready: $($h.Content)"; break }
    } catch { }
}
