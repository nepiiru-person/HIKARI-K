# Start llama-server with Ornith 1.5 9B (MIT).
# Default is the 131k / 8GB profile. For agent work you can use:
#   powershell -File scripts\serve_ornith.ps1 -Ctx 32768 -Batch 512 -Ubatch 128
param(
    [int]$Ctx = 131072,
    [int]$Batch = 256,
    [int]$Ubatch = 64
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "0"
if (-not (Test-Path "logs")) { New-Item -ItemType Directory -Path logs | Out-Null }

$args = @(
    "-m", "models\ornith-15-9b\Ornith-1.5-9B-Q4_K_M.gguf",
    "--host", "127.0.0.1", "--port", "8765",
    "--ctx-size", "$Ctx",
    "-ngl", "99",
    "--device", "CUDA0",
    "--load-mode", "none",
    "--flash-attn", "on",
    "--cache-type-k", "q4_0",
    "--cache-type-v", "q4_0",
    "--batch-size", "$Batch",
    "--ubatch-size", "$Ubatch",
    "--threads", "4",
    "--parallel", "1",
    "--ctx-checkpoints", "0",
    "--cache-ram", "0",
    "--jinja",
    "--metrics",
    "--no-webui"
)
$p = Start-Process -FilePath ".\vendor\llama\llama-server.exe" -ArgumentList $args `
    -RedirectStandardOutput "logs\server_ornith.out.log" -RedirectStandardError "logs\server_ornith.err.log" `
    -PassThru -WindowStyle Hidden
$p.Id | Out-File -Encoding ascii logs\server.pid
Write-Host "Ornith 1.5 9B PID $($p.Id), ctx=$Ctx, batch=$Batch, ubatch=$Ubatch"
for ($i = 0; $i -lt 90; $i++) {
    Start-Sleep -Seconds 2
    try {
        $h = Invoke-WebRequest -Uri "http://127.0.0.1:8765/health" -TimeoutSec 2
        if ($h.StatusCode -eq 200) { Write-Host "ready: $($h.Content)"; break }
    } catch { }
}
