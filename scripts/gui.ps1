# Build (if needed) and start the HIKARI-K WPF desktop GUI.
param(
    [switch]$Rebuild,
    [int]$Port = 0,
    [int]$LlamaPort = 0,
    [int]$OpenAiPort = 0
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$exe = Join-Path $Root "desktop\Hikari.Desktop\bin\Release\net8.0-windows\Hikari.Desktop.exe"
if ($Rebuild -or -not (Test-Path $exe)) {
    Write-Host "Building Hikari.Desktop (WPF)..."
    dotnet build "desktop\Hikari.Desktop\Hikari.Desktop.csproj" -c Release --nologo | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "dotnet build failed" }
}
$argList = @()
if ($Port -gt 0) { $argList += "--gui-port"; $argList += "$Port" }
if ($LlamaPort -gt 0) { $argList += "--llama-port"; $argList += "$LlamaPort" }
if ($OpenAiPort -gt 0) { $argList += "--openai-port"; $argList += "$OpenAiPort" }
if ($argList.Count -gt 0) {
    Start-Process -FilePath $exe -WorkingDirectory $Root -ArgumentList $argList
} else {
    Start-Process -FilePath $exe -WorkingDirectory $Root
}
$portText = if ($Port -gt 0) { "$Port" } elseif ($env:HIKARI_GUI_PORT) { $env:HIKARI_GUI_PORT } else { "8770" }
$llamaText = if ($LlamaPort -gt 0) { "$LlamaPort" } elseif ($env:HIKARI_LLAMA_PORT) { $env:HIKARI_LLAMA_PORT } else { "8766" }
$openaiText = if ($OpenAiPort -gt 0) { "$OpenAiPort" } elseif ($env:HIKARI_OPENAI_PORT) { $env:HIKARI_OPENAI_PORT } else { "8765 (or saved GUI setting)" }
Write-Host "HIKARI-K WPF GUI started (API :$portText, OpenAI :$openaiText, llama :$llamaText)."
