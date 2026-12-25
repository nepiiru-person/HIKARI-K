# Legacy entry point: the desktop GUI was replaced by the TUI.
# Kept so existing commands such as `scripts\gui.ps1 -Port 8780` keep working.
param(
    [switch]$Rebuild,
    [int]$Port = 0,
    [int]$LlamaPort = 0,
    [int]$OpenAiPort = 0
)
$params = @{}
if ($Rebuild) { Write-Warning "-Rebuild is no longer needed; the TUI is Python-only." }
if ($Port -gt 0) { $params.Port = $Port }
if ($LlamaPort -gt 0) { $params.LlamaPort = $LlamaPort }
if ($OpenAiPort -gt 0) { $params.OpenAiPort = $OpenAiPort }
& (Join-Path $PSScriptRoot "tui.ps1") @params
exit $LASTEXITCODE
