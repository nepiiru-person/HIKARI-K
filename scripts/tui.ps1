# Start the HIKARI-K TUI (terminal dashboard).
param(
    [int]$Port = 0,
    [int]$LlamaPort = 0,
    [int]$OpenAiPort = 0,
    [switch]$Snapshot
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "project venv not found: $py" }
$env:PYTHONPATH = Join-Path $Root "src"
$env:PYTHONUTF8 = "1"
$argList = @("-m", "hikari.tui")
if ($Port -gt 0) { $argList += @("--gui-port", "$Port") }
if ($LlamaPort -gt 0) { $argList += @("--llama-port", "$LlamaPort") }
if ($OpenAiPort -gt 0) { $argList += @("--openai-port", "$OpenAiPort") }
if ($Snapshot) { $argList += "--snapshot" }
& $py @argList
exit $LASTEXITCODE
