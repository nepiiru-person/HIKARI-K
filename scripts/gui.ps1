# Start the HIKARI 262K local web GUI.
param(
    [int]$Port = 8770,
    [switch]$NoOpen
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONPATH = "$Root\src"
$args = @("-m", "hikari.gui", "--host", "127.0.0.1", "--port", "$Port")
if (-not $NoOpen) { $args += "--open" }
& .\.venv\Scripts\python.exe @args
