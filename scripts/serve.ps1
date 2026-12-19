# Start llama-server with the measured 262k configuration (single GPU).
param(
    [int]$Port = 0
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if ($Port -le 0) { $Port = if ($env:HIKARI_LLAMA_PORT) { [int]$env:HIKARI_LLAMA_PORT } else { 8765 } }
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "0"
if (-not (Test-Path "logs")) { New-Item -ItemType Directory -Path logs | Out-Null }

$args = @(
    "-m", "models\qwen35-4b\Qwen3.5-4B-Q4_K_M.gguf",
    "--host", "127.0.0.1", "--port", "$Port",
    "--ctx-size", "262144",
    "-ngl", "99",
    "--device", "CUDA0",
    "--load-mode", "none",
    "--flash-attn", "on",
    "--cache-type-k", "q4_0",
    "--cache-type-v", "q4_0",
    "--batch-size", "512",
    "--ubatch-size", "128",
    "--threads", "4",
    "--parallel", "1",
    "--ctx-checkpoints", "0",
    "--cache-ram", "0",
    "--jinja",
    "--metrics",
    "--no-webui"
)
$p = Start-Process -FilePath ".\vendor\llama\llama-server.exe" -ArgumentList $args `
    -RedirectStandardOutput "logs\server.out.log" -RedirectStandardError "logs\server.err.log" `
    -PassThru -WindowStyle Hidden
$p.Id | Out-File -Encoding ascii logs\server.pid
Write-Host "llama-server PID $($p.Id), port=$Port; waiting for health..."
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Seconds 2
    try {
        $h = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
        if ($h.StatusCode -eq 200) { Write-Host "ready: $($h.Content)"; break }
    } catch { }
}
