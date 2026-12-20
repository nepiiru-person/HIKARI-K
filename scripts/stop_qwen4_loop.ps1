# Stop the Looped-Qwen4 server and its RSS trim watchdog.
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "project venv not found: $py" }
& $py (Join-Path $PSScriptRoot "qwen4_loop.py") stop
exit $LASTEXITCODE
