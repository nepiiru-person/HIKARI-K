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
$envServer = $env:HIKARI_LLAMA_SERVER
$vendorServer = Join-Path $Root "vendor\llama-b13435\llama-server.exe"
$hasServer = ($envServer -and (Test-Path $envServer)) -or (Test-Path $vendorServer) -or (Test-Path (Join-Path $Root "vendor\llama\llama-server.exe"))
if (-not (Test-Path $py) -or -not $hasServer) {
    Write-Host "HIKARI-K first-time setup: running scripts\bootstrap.ps1 ..."
    & (Join-Path $PSScriptRoot "bootstrap.ps1")
    if (-not (Test-Path $py)) { throw "project venv not found after setup: $py" }
    $hasServer = ($envServer -and (Test-Path $envServer)) -or (Test-Path $vendorServer) -or (Test-Path (Join-Path $Root "vendor\llama\llama-server.exe"))
    if (-not $hasServer) {
        Write-Warning "llama-server.exe not found. Run scripts\bootstrap.ps1 or set HIKARI_LLAMA_SERVER."
    }
}
$env:PYTHONPATH = Join-Path $Root "src"
$env:PYTHONUTF8 = "1"
$argList = @("-m", "hikari.tui")
if ($Port -gt 0) { $argList += @("--gui-port", "$Port") }
if ($LlamaPort -gt 0) { $argList += @("--llama-port", "$LlamaPort") }
if ($OpenAiPort -gt 0) { $argList += @("--openai-port", "$OpenAiPort") }
if ($Snapshot) { $argList += "--snapshot" }
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $py @argList
$code = $LASTEXITCODE
$ErrorActionPreference = $prevEap
exit $code
