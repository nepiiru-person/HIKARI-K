# Start Qwen4-35B-A3B with a Q4/Q3 profile, after a memory preflight.
# On an 8GB VRAM + 4GB RAM machine this intentionally refuses: Q4 needs ~38GB
# and Q3 needs ~31GB resident. Use -Force only on hardware that actually fits.
param(
    [ValidateSet("Q4", "Q3")]
    [string]$Quant = "Q4",
    [int]$Ctx = 131072,
    [int]$Port = 0,
    [switch]$Force
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if ($Port -le 0) { $Port = if ($env:HIKARI_LLAMA_PORT) { [int]$env:HIKARI_LLAMA_PORT } else { 8765 } }
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "0"

$profile = if ($Quant -eq "Q4") { "qwen4-35b-a3b-q4" } else { "qwen4-35b-a3b-q3" }
$model = "models\qwen4-35b-a3b\Qwen4-35B-A3B-$($Quant)_K_M.gguf"
if (-not (Test-Path $model)) {
    Write-Host "Model not downloaded: $model"
    Write-Host "Download the Apache-2.0 GGUF from https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF"
    Write-Host "  Q4_K_M ~35.5GB / Q3_K_M ~28.5GB"
    exit 2
}

& .\.venv\Scripts\python.exe scripts\check_model_fit.py --profile $profile --ctx $Ctx --ram 4 --vram 8
if ($LASTEXITCODE -ne 0 -and -not $Force) {
    Write-Host "Refusing to start: this model does not fit 8GB VRAM + 4GB RAM."
    Write-Host "See docs\11_QWEN4_FEASIBILITY.md. Use -Force only after changing hardware."
    exit 1
}

$args = @(
    "-m", $model,
    "--host", "127.0.0.1", "--port", "$Port",
    "--ctx-size", "$Ctx",
    "-ngl", "99",
    "--device", "CUDA0",
    "--load-mode", "mmap",
    "--lazy-mode", "auto",
    "--flash-attn", "on",
    "--cache-type-k", "q4_0",
    "--cache-type-v", "q4_0",
    "--batch-size", "128",
    "--ubatch-size", "32",
    "--threads", "4",
    "--parallel", "1",
    "--ctx-checkpoints", "0",
    "--cache-ram", "0",
    "--jinja", "--metrics", "--no-webui"
)
$p = Start-Process -FilePath ".\vendor\llama\llama-server.exe" -ArgumentList $args `
    -RedirectStandardOutput "logs\server_qwen4.out.log" -RedirectStandardError "logs\server_qwen4.err.log" `
    -PassThru -WindowStyle Hidden
$p.Id | Out-File -Encoding ascii logs\server.pid
Write-Host "Qwen4 $Quant PID $($p.Id), ctx=$Ctx, port=$Port"
