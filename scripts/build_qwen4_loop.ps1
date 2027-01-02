# Build the native Windows Looped-Qwen4 engine:
#   ggml-org/llama.cpp b13171 + Unsloth mix (SETHASH ed41b12) + Looped-Qwen4 patch.
#
# Prerequisites on this machine:
#   - Visual Studio 2026/18 Community with MSVC + CMake + Ninja (or CMake/Ninja in PATH)
#   - CUDA Toolkit 13.5 (supports the VS 18 host compiler and sm_75)
#     Pass -CudaRoot for a portable/extracted toolkit directory.
#
# Example:
#   powershell -ExecutionPolicy Bypass -File scripts\build_qwen4_loop.ps1 -Jobs 6
param(
    [string]$CudaRoot = "",
    [int]$Arch = 75,
    [int]$Jobs = 4,
    [string]$SourceDir = "",
    [string]$BuildDir = "",
    [switch]$Reconfigure,
    [switch]$SkipClone,
    [switch]$ConfigureOnly
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Patch = Join-Path $Root "patches\qwen4-mix-ed41b12-loop.patch"
$PatchExtra = Join-Path $Root "patches\qwen4-dflash2-adaptive-skip.patch"
$PatchIq4 = Join-Path $Root "patches\qwen4-moe-cache-iq4xs-partial-materialize.patch"
$BaseCommit = "88405c1afe4557e6e90e078650d94d61a3a568aa"
if (-not (Test-Path $Patch)) { throw "missing patch: $Patch" }
if (-not $SourceDir) { $SourceDir = Join-Path $Root ".build\qwen4-loop-src" }
if (-not $BuildDir) { $BuildDir = Join-Path $Root ".build\qwen4-loop-build" }

function Find-VsInstall {
    $vswhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $p = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($p) { return $p.Trim() }
    }
    foreach ($p in @("C:\Program Files\Microsoft Visual Studio\18\Community", "C:\Program Files\Microsoft Visual Studio\2022\Community")) {
        if (Test-Path $p) { return $p }
    }
    throw "Visual Studio with MSVC tools was not found"
}

$Vs = Find-VsInstall
$VcVars = Join-Path $Vs "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $VcVars)) { throw "vcvars64.bat not found: $VcVars" }
$Cmake = Join-Path $Vs "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
if (-not (Test-Path $Cmake)) { $Cmake = (Get-Command cmake -ErrorAction SilentlyContinue).Source }
$Ninja = Join-Path $Vs "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
if (-not (Test-Path $Ninja)) { $Ninja = (Get-Command ninja -ErrorAction SilentlyContinue).Source }
if (-not $Cmake) { throw "cmake not found (install the Visual Studio CMake component or add cmake to PATH)" }
if (-not $Ninja) { throw "ninja not found (install the Visual Studio CMake component or add ninja to PATH)" }

if (-not $CudaRoot) {
    if ($env:CUDA_PATH) { $CudaRoot = $env:CUDA_PATH }
    else {
        $candidates = @(
            "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5",
            "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4",
            (Join-Path $env:TEMP "opencode\cuda-13.5")
        )
        $CudaRoot = $candidates | Where-Object { Test-Path (Join-Path $_ "bin\nvcc.exe") } | Select-Object -First 1
    }
}
if (-not $CudaRoot -or -not (Test-Path (Join-Path $CudaRoot "bin\nvcc.exe"))) {
    throw "CUDA 13.5 toolkit not found. Set CUDA_PATH or pass -CudaRoot <dir containing bin\nvcc.exe>."
}
$CudaRoot = (Resolve-Path $CudaRoot).Path
$Nvcc = Join-Path $CudaRoot "bin\nvcc.exe"
$NvccFwd = $Nvcc -replace '\\', '/'
$CudaFwd = $CudaRoot -replace '\\', '/'

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $SourceDir), (Split-Path -Parent $BuildDir) | Out-Null
if (-not (Test-Path (Join-Path $SourceDir ".git"))) {
    if ($SkipClone) { throw "source tree missing: $SourceDir" }
    Write-Host "cloning llama.cpp b13171 ..."
    & git clone --quiet --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git $SourceDir
    if ($LASTEXITCODE -ne 0) { throw "git clone failed" }
}
$head = (& git -C $SourceDir rev-parse HEAD).Trim()
if ($head -ne $BaseCommit) { throw "base commit mismatch: $head != $BaseCommit" }

& git -C $SourceDir apply --quiet --reverse --check $Patch
$already = ($LASTEXITCODE -eq 0)
if (-not $already) {
    Write-Host "applying mix+loop patch ..."
    & git -C $SourceDir apply --quiet --whitespace=nowarn $Patch
    if ($LASTEXITCODE -ne 0) { throw "git apply failed" }
}
if (Test-Path $PatchExtra) {
    & git -C $SourceDir apply --quiet --reverse --check $PatchExtra
    $extraAlready = ($LASTEXITCODE -eq 0)
    if (-not $extraAlready) {
        Write-Host "applying DFlash2 adaptive-skip patch ..."
        & git -C $SourceDir apply --quiet --whitespace=nowarn $PatchExtra
        if ($LASTEXITCODE -ne 0) { throw "git apply (extra) failed" }
    }
}
if (Test-Path $PatchIq4) {
    & git -C $SourceDir apply --quiet --reverse --check $PatchIq4
    $iq4Already = ($LASTEXITCODE -eq 0)
    if (-not $iq4Already) {
        Write-Host "applying MoE cache IQ4_XS partial-materialize patch ..."
        & git -C $SourceDir apply --quiet --whitespace=nowarn $PatchIq4
        if ($LASTEXITCODE -ne 0) { throw "git apply (iq4) failed" }
    }
}
$patchBytes = (Get-FileHash $Patch -Algorithm SHA256).Hash
if (Test-Path $PatchExtra) {
    $patchBytes += ":" + (Get-FileHash $PatchExtra -Algorithm SHA256).Hash
}
if (Test-Path $PatchIq4) {
    $patchBytes += ":" + (Get-FileHash $PatchIq4 -Algorithm SHA256).Hash
}
$stamp = Join-Path $BuildDir "qwen4_loop_patch.sha256"
$needConfigure = $Reconfigure -or -not (Test-Path (Join-Path $BuildDir "CMakeCache.txt"))
if (-not $needConfigure -and (Test-Path $stamp)) {
    if ((Get-Content $stamp -Raw).Trim() -ne $patchBytes) { $needConfigure = $true }
} elseif (-not (Test-Path $stamp)) {
    $needConfigure = $true
}

$RunCmd = Join-Path $Root ".build\run_cmake.cmd"
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $RunCmd) | Out-Null
if ($needConfigure) {
    @"
@echo off
call "$VcVars"
if errorlevel 1 exit /b 1
set "CUDA_PATH=$CudaRoot"
set "PATH=$CudaRoot\bin;%PATH%"
"$Cmake" -S "$SourceDir" -B "$BuildDir" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$Arch -DGGML_NATIVE=ON ^
 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON ^
 -DBUILD_SHARED_LIBS=OFF ^
 -DCMAKE_CUDA_COMPILER=$NvccFwd -DCUDAToolkit_ROOT=$CudaFwd ^
 -DCMAKE_MAKE_PROGRAM="$Ninja"
"@ | Set-Content -Path $RunCmd -Encoding ascii
    Write-Host "configuring ..."
    & cmd.exe /c $RunCmd
    if ($LASTEXITCODE -ne 0) { throw "cmake configure failed" }
    New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
    $patchBytes | Set-Content -Path $stamp -Encoding ascii
}
if ($ConfigureOnly) {
    Write-Host "configure-only: done ($BuildDir)"
    exit 0
}

@"
@echo off
call "$VcVars"
if errorlevel 1 exit /b 1
set "CUDA_PATH=$CudaRoot"
set "PATH=$CudaRoot\bin;%PATH%"
"$Cmake" --build "$BuildDir" --target llama-server --parallel $Jobs
"@ | Set-Content -Path $RunCmd -Encoding ascii
Write-Host "building llama-server (-j $Jobs) ..."
& cmd.exe /c $RunCmd
if ($LASTEXITCODE -ne 0) { throw "cmake build failed" }

$Exe = Join-Path $BuildDir "bin\llama-server.exe"
if (-not (Test-Path $Exe)) { throw "build output missing: $Exe" }
$OutDir = Join-Path $Root "vendor\llama-qwen4-loop"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
Copy-Item $Exe (Join-Path $OutDir "llama-server.exe") -Force
foreach ($dll in @("cublas64_13.dll", "cublasLt64_13.dll", "cudart64_13.dll", "nvJitLink_130_0.dll")) {
    $src = @((Join-Path $CudaRoot "bin\x64\$dll"), (Join-Path $CudaRoot "bin\$dll")) | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($src) { Copy-Item $src (Join-Path $OutDir $dll) -Force }
}
Write-Host "built: $(Join-Path $OutDir 'llama-server.exe')"
& (Join-Path $OutDir "llama-server.exe") --version
