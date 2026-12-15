# Build (if needed) and start the HIKARI-K WPF desktop GUI.
param([switch]$Rebuild)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$exe = Join-Path $Root "desktop\Hikari.Desktop\bin\Release\net8.0-windows\Hikari.Desktop.exe"
if ($Rebuild -or -not (Test-Path $exe)) {
    Write-Host "Building Hikari.Desktop (WPF)..."
    dotnet build "desktop\Hikari.Desktop\Hikari.Desktop.csproj" -c Release --nologo | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "dotnet build failed" }
}
Start-Process -FilePath $exe -WorkingDirectory $Root
Write-Host "HIKARI-K WPF GUI started."
