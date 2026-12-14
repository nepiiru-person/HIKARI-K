# Stop the llama-server started by scripts\serve.ps1.
$Root = Split-Path -Parent $PSScriptRoot
$pidFile = Join-Path $Root "logs\server.pid"
if (Test-Path $pidFile) {
    $pidValue = Get-Content $pidFile | Select-Object -First 1
    try { taskkill /T /F /PID $pidValue | Out-Null; Write-Host "stopped $pidValue" }
    catch { Write-Host "process $pidValue already gone" }
    Remove-Item $pidFile -Force
} else {
    Write-Host "no pid file"
}
