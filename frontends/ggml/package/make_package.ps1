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

When the llama.cpp build is a ROCm build (it has ggml-hip.dll), the GGUF tools
run on llama.cpp's ROCm backend by default and on HIP EP when GGML_HIPEP=1 is
set; that llama.cpp needs the routing patch in frontends\ggml\patches. With a
CPU-only llama.cpp build the GGUF tools always run on HIP EP.

.EXAMPLE
.\make_package.ps1 -LlamaBin D:\llama.cpp\build-hipep-pkg\bin `
    -HipEpBin D:\build\hip-ep\bin -RocmBin C:\TheRock\build\bin -Zip

.EXAMPLE
# llama.cpp ROCm build; its ROCm SDK provides the ROCm libraries.
.\make_package.ps1 -LlamaBin D:\llama.cpp\build-rocm-pkg\bin `
    -HipEpBin D:\build\hip-ep\bin `
    -RocmBin <sdk>\_rocm_sdk_core\bin, <sdk>\_rocm_sdk_libraries\bin -Zip
#>
param(
    # llama.cpp build (BUILD_SHARED_LIBS=ON) whose ggml-base the backend was built against.
    [Parameter(Mandatory)] [string] $LlamaBin,
    # hip-ep build output: ggml-hipep.dll, hipgpu.dll, onnxruntime.dll,
    # hip-onnx-runner.exe and custom_kernels_<arch>.dll.
    [Parameter(Mandatory)] [string] $HipEpBin,
    # ROCm SDK bin directories, searched in order: the HIP runtime, hipBLASLt
    # with hipblaslt\library, and for a llama.cpp ROCm build the libraries
    # ggml-hip uses (hipBLAS, rocBLAS with rocblas\library, ...). Use the SDK
    # that llama.cpp was built with: the process loads a single HIP runtime.
    [Parameter(Mandatory)] [string[]] $RocmBin,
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

function Find-Rocm([string] $FileName) {
    foreach ($dir in $RocmBin) {
        $p = Join-Path $dir $FileName
        if (Test-Path $p) { return $p }
    }
    return $null
}

$vsRoot = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" `
    -latest -products * -property installationPath
$dumpbin = Get-ChildItem (Join-Path $vsRoot "VC\Tools\MSVC\*\bin\Hostx64\x64\dumpbin.exe") |
    Select-Object -Last 1
if (-not $dumpbin) { throw "no dumpbin.exe under $vsRoot" }

function Get-Imports([string] $Path) {
    & $dumpbin.FullName /nologo /dependents $Path |
        ForEach-Object { $_.Trim() } |
        Where-Object { $_ -match '\.dll$' -and $_ -notmatch '^Dump of file' }
}

# Copies every DLL that the binaries in bin\ import and that is neither part of
# Windows nor the MSVC runtime (deployed below) from the RocmBin directories,
# until nothing is missing.
function Add-RocmImports {
    $system = Join-Path $env:SystemRoot "System32"
    do {
        $added = $false
        foreach ($f in Get-ChildItem $bin -File | Where-Object Extension -in ".dll", ".exe") {
            foreach ($dll in Get-Imports $f.FullName) {
                if (Test-Path (Join-Path $bin $dll)) { continue }
                if ($dll -match '^(api-ms-|ext-ms-|msvcp|vcruntime|vcomp|concrt)') { continue }
                $src = Find-Rocm $dll
                if ($src) {
                    Copy-Item $src $bin
                    $added = $true
                } elseif (-not (Test-Path (Join-Path $system $dll))) {
                    throw "$($f.Name) imports $dll, which is in no RocmBin directory"
                }
            }
        }
    } while ($added)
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

# ROCm runtime: the HIP runtime and, for a llama.cpp ROCm build, the libraries
# ggml-hip uses, found by following imports. A llama.cpp ROCm build directory
# may already hold a HIP runtime; it is the one llama.cpp was built against.
Add-RocmImports
# Loaded at run time by name: the HIP runtime's code-object manager, and
# hipBLASLt, which the HIP EP JIT loads as hipblaslt.dll or else
# libhipblaslt.dll (a llama.cpp ROCm build already brings the latter).
$hipDir = Split-Path (Find-Rocm "amdhip64_7.dll")
if (-not (Get-ChildItem $bin -Filter "amd_comgr*.dll")) {
    Get-ChildItem $hipDir -Filter "amd_comgr*.dll" | ForEach-Object { Copy-Item $_.FullName $bin }
}
if (-not (Test-Path (Join-Path $bin "hipblaslt.dll")) -and
    -not (Test-Path (Join-Path $bin "libhipblaslt.dll"))) {
    $hipblaslt = Find-Rocm "hipblaslt.dll"
    if (-not $hipblaslt) { $hipblaslt = Find-Rocm "libhipblaslt.dll" }
    if (-not $hipblaslt) { throw "no hipblaslt.dll or libhipblaslt.dll in $($RocmBin -join ', ')" }
    Copy-Item $hipblaslt $bin
}
Add-RocmImports

# Kernel data for the target architecture, which hipBLASLt and rocBLAS find in
# hipblaslt\library and rocblas\library next to their DLLs.
$kernelData = [ordered]@{ "hipblaslt.dll" = "hipblaslt"; "libhipblaslt.dll" = "hipblaslt"; "rocblas.dll" = "rocblas" }
foreach ($dll in $kernelData.Keys) {
    if (-not (Test-Path (Join-Path $bin $dll))) { continue }
    $lib = $kernelData[$dll]
    $data = Join-Path (Split-Path (Find-Rocm $dll)) "$lib\library\$Arch"
    if (-not (Test-Path $data)) { throw "no $lib kernel data for $Arch at $data" }
    if (Test-Path (Join-Path $bin "$lib\library\$Arch")) { continue }
    New-Item -ItemType Directory -Force (Join-Path $bin "$lib\library") | Out-Null
    Copy-Item $data (Join-Path $bin "$lib\library\$Arch") -Recurse
}

# MSVC runtime, deployed app-locally so the target needs no redistributable.
$redist = Get-ChildItem (Join-Path $vsRoot "VC\Redist\MSVC") -Directory |
    Where-Object { $_.Name -match '^\d' } | Sort-Object Name -Descending | Select-Object -First 1
if (-not $redist) { throw "no VC redistributable directory under $vsRoot" }
foreach ($sub in "Microsoft.VC*.CRT", "Microsoft.VC*.OpenMP") {
    $dir = Get-ChildItem (Join-Path $redist.FullName "x64") -Directory -Filter $sub | Select-Object -First 1
    if (-not $dir) { throw "missing $sub in $($redist.FullName)\x64" }
    Get-ChildItem $dir.FullName -Filter *.dll | ForEach-Object { Copy-Item $_.FullName $bin }
}
# A clang-built llama.cpp uses the LLVM OpenMP runtime, which the VC
# redistributable installs into System32 rather than shipping in VC\Redist.
$omp = "libomp140.x86_64.dll"
$usesOmp = Get-ChildItem $bin -File | Where-Object Extension -in ".dll", ".exe" |
    Where-Object { (Get-Imports $_.FullName) -contains $omp } | Select-Object -First 1
if ($usesOmp) { Copy-Required (Join-Path $env:SystemRoot "System32\$omp") $bin }

# Launchers put bin\ first on PATH and offload every layer. With a llama.cpp
# ROCm build the GPU backend follows GGML_HIPEP (ggml-hipep.dll is found next
# to the executables); otherwise they point ggml at the backend and select
# HIPEP0. Options given on the command line come later and override these.
$rocmLlama = Test-Path (Join-Path $LlamaBin "ggml-hip.dll")
if ($rocmLlama) {
    $envCmd = @"
@echo off
rem Sets up this shell to run the llama.cpp tools in bin\. They use the ROCm
rem backend, or the HIP EP backend when GGML_HIPEP=1 is set.
set "HIPEP_ROOT=%~dp0"
set "PATH=%HIPEP_ROOT%bin;%PATH%"
"@
    $device = ""
} else {
    $envCmd = @"
@echo off
rem Sets up this shell to run the llama.cpp tools in bin\ on the HIP EP backend.
set "HIPEP_ROOT=%~dp0"
set "PATH=%HIPEP_ROOT%bin;%PATH%"
set "GGML_BACKEND_PATH=%HIPEP_ROOT%bin\ggml-hipep.dll"
"@
    $device = "-dev HIPEP0 "
}
Set-Content -Path (Join-Path $root "hipep-env.cmd") -Value $envCmd -Encoding Ascii

$defaults = @{
    "llama-cli"        = "$($device)-ngl 99 -fa on"
    "llama-server"     = "$($device)-ngl 99 -fa on"
    "llama-completion" = "$($device)-ngl 99 -fa on"
    "llama-perplexity" = "$($device)-ngl 99 -fa on"
    "llama-bench"      = "$($device)-ngl 99 -fa 1"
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
$gguf = if ($rocmLlama) { "ROCm; HIP EP with GGML_HIPEP=1" } else { "HIP EP" }
@"
hip-ep commit:     $hipEpRev
llama.cpp:         $llamaRev
GGUF GPU backend:  $gguf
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
