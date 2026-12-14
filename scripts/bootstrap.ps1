# Bootstrap everything inside P:\AI Program\AI
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

New-Item -ItemType Directory -Force -Path vendor, models, datasets, results, logs | Out-Null

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    uv venv --python 3.12 .venv
}
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

$LlamaTag = "b13023"
$Base = "https://github.com/ggml-org/llama.cpp/releases/download/$LlamaTag"
if (-not (Test-Path "vendor\llama\llama-server.exe")) {
    curl.exe -L -o vendor\llama-cuda.zip "$Base/llama-$LlamaTag-bin-win-cuda-12.4-x64.zip"
    curl.exe -L -o vendor\cudart.zip "$Base/cudart-llama-bin-win-cuda-12.4-x64.zip"
    Expand-Archive -Path vendor\llama-cuda.zip -DestinationPath vendor\llama -Force
    Expand-Archive -Path vendor\cudart.zip -DestinationPath vendor\llama -Force
}

if (-not (Test-Path "models\qwen35-4b\Qwen3.5-4B-Q4_K_M.gguf")) {
    .\.venv\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; hf_hub_download('unsloth/Qwen3.5-4B-GGUF','Qwen3.5-4B-Q4_K_M.gguf',local_dir='models/qwen35-4b')"
}

Write-Host "Bootstrap complete. Run: powershell -File scripts\serve.ps1"
