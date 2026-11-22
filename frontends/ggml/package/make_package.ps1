##
## Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
## Licensed under the MIT License.
##

<#
.SYNOPSIS
Builds a self-contained Windows package that runs GGUF models through llama.cpp
on the HIP EP ggml backend (ggml-hipep), and ONNX models through ONNX Runtime
and ONNX Runtime GenAI on the HIP EP plugin (hipgpu), on a machine without a
ROCm or Visual Studio install.

.EXAMPLE
.\make_package.ps1 -LlamaBin D:\llama.cpp\build-hipep-pkg\bin `
    -HipEpBin D:\build\hip-ep\bin -RocmBin C:\TheRock\build\bin -Zip
#>
param(
    # llama.cpp build (BUILD_SHARED_LIBS=ON) whose ggml-base the backend was built against.
    [Parameter(Mandatory)] [string] $LlamaBin,
    # hip-ep build output: ggml-hipep.dll, hipgpu.dll, onnxruntime.dll,
    # hip-onnx-runner.exe and custom_kernels_<arch>.dll.
    [Parameter(Mandatory)] [string] $HipEpBin,
    # TheRock ROCm SDK bin directory (amdhip64_7.dll, hipblaslt.dll, hipblaslt\library).
    [Parameter(Mandatory)] [string] $RocmBin,
    # ONNX Runtime GenAI distribution the hip-ep build used for oga-chat
    # (HIP_EP_OGA_DIR): the extracted Microsoft.ML.OnnxRuntimeGenAI NuGet package
    # or a release zip, plus a wheels\ folder of onnxruntime-genai, onnxruntime
    # and numpy wheels for offline Python installs.
    [Parameter(Mandatory)] [string] $OgaDir,
    # Optional ONNX Runtime to ship instead of the one in HipEpBin (an extracted
    # Microsoft.ML.OnnxRuntime NuGet package or release zip). Needed when the
    # OGA release requires a newer ONNX Runtime API than the hip-ep build's
    # (onnxruntime-genai 0.20 needs 1.32); the HIP EP plugin and runner work
    # with newer ONNX Runtime releases.
    [string] $OrtDir = "",
    [string] $Arch = "gfx1151",
    [string] $OutDir = (Join-Path (Get-Location) "dist"),
    [string] $Name = "",
    [switch] $Zip
)

$ErrorActionPreference = "Stop"

function Find-First([string] $Dir, [string[]] $Relative) {
    foreach ($r in $Relative) {
        $p = Join-Path $Dir $r
        if (Test-Path $p) { return $p }
    }
    throw "none of $($Relative -join ', ') under $Dir"
}

function Copy-Required([string] $Path, [string] $Dest) {
    if (-not (Test-Path $Path)) { throw "missing: $Path" }
    Copy-Item $Path $Dest -Recurse -Force
}

if (-not $Name) { $Name = "hipep-win-x64-$Arch-$(Get-Date -Format yyyyMMdd)" }
$root = Join-Path $OutDir $Name
$bin = Join-Path $root "bin"
if (Test-Path $root) { Remove-Item $root -Recurse -Force }
New-Item -ItemType Directory -Force $bin | Out-Null

# llama.cpp executables and every DLL of that build (ggml, llama, mtmd, the
# per-tool *-impl libraries).
$tools = "llama-cli", "llama-server", "llama-completion", "llama-bench",
         "llama-perplexity", "test-backend-ops"
foreach ($t in $tools) { Copy-Required (Join-Path $LlamaBin "$t.exe") $bin }
Get-ChildItem $LlamaBin -Filter *.dll | ForEach-Object { Copy-Item $_.FullName $bin }

# The ggml backend, the ONNX Runtime plugin EP with the ONNX Runtime it was
# built against and its runner, and the kernel library they share. The JIT
# loads custom_kernels_<arch>.dll from the directory of the loading DLL.
foreach ($f in "ggml-hipep.dll", "hipgpu.dll", "onnxruntime.dll",
               "hip-onnx-runner.exe", "custom_kernels_$Arch.dll") {
    Copy-Required (Join-Path $HipEpBin $f) $bin
}

if ($OrtDir) {
    $ortNative = Split-Path (Find-First $OrtDir "runtimes\win-x64\native\onnxruntime.dll", "lib\onnxruntime.dll")
    foreach ($dll in "onnxruntime.dll", "onnxruntime_providers_shared.dll") {
        if (Test-Path (Join-Path $ortNative $dll)) { Copy-Item (Join-Path $ortNative $dll) $bin -Force }
    }
}

# Python helpers for ONNX Runtime and ONNX Runtime GenAI.
Copy-Required (Join-Path $PSScriptRoot "python") $root

# ONNX Runtime GenAI (OGA): the runtime and oga-chat, the C/C++ SDK, and the
# Python wheels for an offline install.
Copy-Required (Join-Path $HipEpBin "oga-chat.exe") $bin
Copy-Item (Find-First $OgaDir "runtimes\win-x64\native\onnxruntime-genai.dll", "lib\onnxruntime-genai.dll") $bin
$sdk = Join-Path $root "sdk\onnxruntime-genai"
New-Item -ItemType Directory -Force (Join-Path $sdk "include"), (Join-Path $sdk "lib") | Out-Null
$ogaInclude = Find-First $OgaDir "build\native\include", "include"
Get-ChildItem $ogaInclude -Filter "ort_genai*.h" | ForEach-Object { Copy-Item $_.FullName (Join-Path $sdk "include") }
Copy-Item (Find-First $OgaDir "runtimes\win-x64\native\onnxruntime-genai.lib", "lib\onnxruntime-genai.lib") (Join-Path $sdk "lib")
$wheels = Join-Path $OgaDir "wheels"
if (-not (Get-ChildItem $wheels -Filter "onnxruntime_genai-*.whl" -ErrorAction SilentlyContinue)) {
    throw "no onnxruntime_genai wheels in $wheels"
}
New-Item -ItemType Directory -Force (Join-Path $root "python\wheels") | Out-Null
Get-ChildItem $wheels -Filter *.whl | ForEach-Object { Copy-Item $_.FullName (Join-Path $root "python\wheels") }

# ROCm runtime: the HIP runtime and its code-object manager, and hipBLASLt with
# the Tensile kernel data for the target architecture, which hipBLASLt finds in
# hipblaslt\library next to its DLL.
foreach ($dll in "amdhip64_7.dll", "hipblaslt.dll") {
    Copy-Required (Join-Path $RocmBin $dll) $bin
}
Get-ChildItem $RocmBin -Filter "amd_comgr*.dll" | ForEach-Object { Copy-Item $_.FullName $bin }
$tensile = Join-Path $RocmBin "hipblaslt\library\$Arch"
if (-not (Test-Path $tensile)) { throw "no hipBLASLt Tensile data for $Arch at $tensile" }
New-Item -ItemType Directory -Force (Join-Path $bin "hipblaslt\library") | Out-Null
Copy-Item $tensile (Join-Path $bin "hipblaslt\library\$Arch") -Recurse

# MSVC runtime, deployed app-locally so the target needs no redistributable.
$vsRoot = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" `
    -latest -products * -property installationPath
$redist = Get-ChildItem (Join-Path $vsRoot "VC\Redist\MSVC") -Directory |
    Where-Object { $_.Name -match '^\d' } | Sort-Object Name -Descending | Select-Object -First 1
if (-not $redist) { throw "no VC redistributable directory under $vsRoot" }
foreach ($sub in "Microsoft.VC*.CRT", "Microsoft.VC*.OpenMP") {
    $dir = Get-ChildItem (Join-Path $redist.FullName "x64") -Directory -Filter $sub | Select-Object -First 1
    if (-not $dir) { throw "missing $sub in $($redist.FullName)\x64" }
    Get-ChildItem $dir.FullName -Filter *.dll | ForEach-Object { Copy-Item $_.FullName $bin }
}

# Launchers: point ggml at the backend, put bin\ first on PATH, and offload to
# HIPEP0. Options given on the command line come later and override these.
$envCmd = @"
@echo off
rem Sets up this shell to run the llama.cpp tools in bin\ on the HIP EP backend.
set "HIPEP_ROOT=%~dp0"
set "PATH=%HIPEP_ROOT%bin;%PATH%"
set "GGML_BACKEND_PATH=%HIPEP_ROOT%bin\ggml-hipep.dll"
"@
Set-Content -Path (Join-Path $root "hipep-env.cmd") -Value $envCmd -Encoding Ascii

$defaults = @{
    "llama-cli"        = "-dev HIPEP0 -ngl 99 -fa on"
    "llama-server"     = "-dev HIPEP0 -ngl 99 -fa on"
    "llama-completion" = "-dev HIPEP0 -ngl 99 -fa on"
    "llama-perplexity" = "-dev HIPEP0 -ngl 99 -fa on"
    "llama-bench"      = "-dev HIPEP0 -ngl 99 -fa 1"
}
foreach ($t in $defaults.Keys) {
    $cmd = @"
@echo off
setlocal
call "%~dp0hipep-env.cmd"
"%HIPEP_ROOT%bin\$t.exe" $($defaults[$t]) %*
"@
    Set-Content -Path (Join-Path $root "$t.cmd") -Value $cmd -Encoding Ascii
}

$onnxRun = @"
@echo off
setlocal
call "%~dp0hipep-env.cmd"
"%HIPEP_ROOT%bin\hip-onnx-runner.exe" %*
"@
Set-Content -Path (Join-Path $root "onnx-run.cmd") -Value $onnxRun -Encoding Ascii

$ogaChat = @"
@echo off
setlocal
call "%~dp0hipep-env.cmd"
"%HIPEP_ROOT%bin\oga-chat.exe" %*
"@
Set-Content -Path (Join-Path $root "oga-chat.cmd") -Value $ogaChat -Encoding Ascii

$check = @"
@echo off
setlocal
call "%~dp0hipep-env.cmd"
"%HIPEP_ROOT%bin\llama-cli.exe" --list-devices
"@
Set-Content -Path (Join-Path $root "check-device.cmd") -Value $check -Encoding Ascii

Copy-Required (Join-Path $PSScriptRoot "README.md") $root

# Record what went in.
$hipEpRev = (git -C $PSScriptRoot rev-parse --short HEAD) 2>$null
$llamaSrc = (Get-Item $LlamaBin).Parent.Parent.FullName
$llamaRev = (git -C $llamaSrc describe --tags --always) 2>$null
$ortVersion = (Get-Item (Join-Path $bin "onnxruntime.dll")).VersionInfo.ProductVersion
$ogaVersion = (Get-Item (Join-Path $bin "onnxruntime-genai.dll")).VersionInfo.ProductVersion
@"
hip-ep commit:     $hipEpRev
llama.cpp:         $llamaRev
onnxruntime:       $ortVersion
onnxruntime-genai: $ogaVersion
GPU architecture:  $Arch
Built:             $(Get-Date -Format s)
"@ | Set-Content -Path (Join-Path $root "VERSION.txt") -Encoding Ascii

$size = (Get-ChildItem $root -Recurse -File | Measure-Object Length -Sum).Sum
Write-Host ("package: {0} ({1:N0} MB)" -f $root, ($size / 1MB))

if ($Zip) {
    $zipPath = "$root.zip"
    if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
    Compress-Archive -Path $root -DestinationPath $zipPath -CompressionLevel Optimal
    Write-Host ("zip:     {0} ({1:N0} MB)" -f $zipPath, ((Get-Item $zipPath).Length / 1MB))
}
