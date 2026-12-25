param(
    [string]$Arch = "fat",       # "fat" (all 6 RDNA 4+3 archs) or single arch e.g. "gfx1201"
    [switch]$AuditArchs,         # Audit VGPR/SGPR spills across all 6 RDNA 4+3 archs
    [string]$OutExe = "",
    [string]$RocmRoot = "",
    [string]$RocmCore = "",
    [string]$RocmLibs = "",
    [string]$RocmHeaders = ""
)

$ErrorActionPreference = "Stop"
$srcDir  = $PSScriptRoot
$rootDir = Split-Path -Parent $srcDir
if ([string]::IsNullOrWhiteSpace($OutExe)) {
    $OutExe = Join-Path $rootDir "out\rdna_irodori.exe"
}

$incArgs = @()
$extraCompileArgs = @()
$tempArtifacts = @()
$clang = ""
$hipLib = ""
$rblasLib = ""
$hbltLib = ""

# 1. Unified _rocm_sdk_devel layout (-RocmRoot or ROCM_SDK_DEVEL / RDNA_ROCM_DEVEL)
$develRoot = $RocmRoot
if ([string]::IsNullOrWhiteSpace($develRoot)) {
    if ($env:ROCM_SDK_DEVEL) { $develRoot = $env:ROCM_SDK_DEVEL }
    elseif ($env:RDNA_ROCM_DEVEL) { $develRoot = $env:RDNA_ROCM_DEVEL }
}
if (-not [string]::IsNullOrWhiteSpace($develRoot) -and (Test-Path (Join-Path $develRoot "lib\llvm\bin\clang++.exe"))) {
    $clang    = Join-Path $develRoot "lib\llvm\bin\clang++.exe"
    $incArgs += ("-I" + (Join-Path $develRoot "include"))
    $hipLib   = Join-Path $develRoot "lib\amdhip64.lib"
    $rblasLib = Join-Path $develRoot "lib\rocblas.lib"
    $hbltLib  = Join-Path $develRoot "lib\libhipblaslt.dll.a"
} else {
    # 2. Split ROCm 10.2 wheel layout (_rocm_sdk_core + _rocm_sdk_libraries + standard ROCm headers)
    $core = if (-not [string]::IsNullOrWhiteSpace($RocmCore)) { $RocmCore } elseif ($env:RDNA_ROCM_CORE) { $env:RDNA_ROCM_CORE } else { "" }
    $libs = if (-not [string]::IsNullOrWhiteSpace($RocmLibs)) { $RocmLibs } elseif ($env:RDNA_ROCM_LIBS) { $env:RDNA_ROCM_LIBS } else { "" }
    $hdrs = if (-not [string]::IsNullOrWhiteSpace($RocmHeaders)) { $RocmHeaders } elseif ($env:ROCM_PATH) { $env:ROCM_PATH } elseif ($env:HIP_PATH_72) { $env:HIP_PATH_72.TrimEnd('\') } else { "C:\Program Files\AMD\ROCm\7.2" }

    if ([string]::IsNullOrWhiteSpace($core) -or -not (Test-Path (Join-Path $core "lib\llvm\bin\clang++.exe"))) {
        throw "ROCm 10.2 clang++ not found. Set -RocmRoot / ROCM_SDK_DEVEL, or set -RocmCore + -RocmLibs (RDNA_ROCM_CORE / RDNA_ROCM_LIBS)."
    }
    $clang = Join-Path $core "lib\llvm\bin\clang++.exe"
    $incArgs += ("-I" + (Join-Path $core "include"))
    if (-not [string]::IsNullOrWhiteSpace($hdrs) -and (Test-Path (Join-Path $hdrs "include"))) {
        $incArgs += ("-I" + (Join-Path $hdrs "include"))
    }
    $bitcode = Join-Path $core "lib\llvm\amdgcn\bitcode"
    if (Test-Path $bitcode) {
        $extraCompileArgs += "--rocm-path=$core"
        $extraCompileArgs += "--rocm-device-lib-path=$bitcode"
    }
    $hipLib   = Join-Path $core "lib\amdhip64.lib"
    $rblasLib = Join-Path $hdrs "lib\rocblas.lib"
    $hbltDll  = if (-not [string]::IsNullOrWhiteSpace($libs)) { Join-Path $libs "bin\libhipblaslt.dll" } else { "" }
    if ([string]::IsNullOrWhiteSpace($hbltDll) -or -not (Test-Path $hbltDll)) {
        throw "libhipblaslt.dll not found (set -RocmLibs or RDNA_ROCM_LIBS pointing to _rocm_sdk_libraries)."
    }
    $objdump = Join-Path $core "lib\llvm\bin\llvm-objdump.exe"
    $dlltool = Join-Path $core "lib\llvm\bin\llvm-dlltool.exe"
    $tmpId   = [guid]::NewGuid().ToString("N")
    $defPath = Join-Path ([System.IO.Path]::GetTempPath()) "irodori_hipblaslt_$tmpId.def"
    $hbltLib = Join-Path ([System.IO.Path]::GetTempPath()) "irodori_hipblaslt_$tmpId.dll.a"
    $tempArtifacts += @($defPath, $hbltLib)
    $defLines = [System.Collections.Generic.List[string]]::new()
    $defLines.Add("LIBRARY libhipblaslt.dll")
    $defLines.Add("EXPORTS")
    & $objdump -p $hbltDll | ForEach-Object {
        if ($_ -match '^\s+\d+\s+0x[0-9a-fA-F]+\s+(\S+)') {
            $defLines.Add("  $($Matches[1])")
        }
    }
    [System.IO.File]::WriteAllLines($defPath, $defLines)
    & $dlltool -m i386:x86-64 -d $defPath -l $hbltLib
    if ($LASTEXITCODE -ne 0) { throw "llvm-dlltool failed generating $hbltLib" }
}

$mainHip = Join-Path $srcDir "rdna_irodori.hip"
$allArchs = @("gfx1200", "gfx1201", "gfx1100", "gfx1101", "gfx1102", "gfx1103")

if (-not (Test-Path $clang)) {
    throw "ROCm clang++ not found at: $clang"
}

try {
if ($AuditArchs) {
    Write-Host "================ IRODORI RDNA 4 + RDNA 3 ZERO-SPILL ISA AUDIT ================" -ForegroundColor Cyan
    $tmpAsm = Join-Path ([System.IO.Path]::GetTempPath()) ("irodori_isa_audit_" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $tmpAsm | Out-Null
    $totalSpills = 0

    try {
        foreach ($a in $allArchs) {
            $asmFile = Join-Path $tmpAsm "rdna_irodori_$a.s"
            & $clang -O3 -std=c++20 -D_CRT_SECURE_NO_WARNINGS -Wno-ignored-attributes -Wno-implicit-const-int-float-conversion --cuda-device-only -S `
                "--offload-arch=$a" @extraCompileArgs @incArgs -I"$srcDir" -x hip "$mainHip" -o "$asmFile"
            if ($LASTEXITCODE -ne 0) {
                throw "Device ISA compilation failed for $a!"
            }
            $lines = Get-Content $asmFile
            $nKernels = 0
            $maxVgpr = 0
            $maxSgpr = 0
            $vgprSpills = 0
            $sgprSpills = 0
            $curKernel = ""
            $curVgprSpillFields = 0
            $curSgprSpillFields = 0
            $spillList = @()

            $verifyCurKernel = {
                if ($curKernel -ne "" -and ($curVgprSpillFields -ne 1 -or $curSgprSpillFields -ne 1)) {
                    throw "ISA Audit metadata anomaly on ${a} kernel '${curKernel}': vgpr_spill_fields=$curVgprSpillFields, sgpr_spill_fields=$curSgprSpillFields"
                }
            }

            foreach ($ln in $lines) {
                if ($ln -match "^\s*\.name:\s*(.+)$") {
                    & $verifyCurKernel
                    $curKernel = $Matches[1].Trim()
                    $curVgprSpillFields = 0
                    $curSgprSpillFields = 0
                    $nKernels++
                } elseif ($ln -match "^\s*\.vgpr_count:\s*(\d+)") {
                    $v = [int]$Matches[1]; if ($v -gt $maxVgpr) { $maxVgpr = $v }
                } elseif ($ln -match "^\s*\.sgpr_count:\s*(\d+)") {
                    $s = [int]$Matches[1]; if ($s -gt $maxSgpr) { $maxSgpr = $s }
                } elseif ($ln -match "^\s*\.vgpr_spill_count:\s*(\d+)") {
                    $curVgprSpillFields++
                    $sp = [int]$Matches[1]
                    if ($sp -gt 0) { $vgprSpills += $sp; $spillList += "${curKernel}(VGPR_Spill=$sp)" }
                } elseif ($ln -match "^\s*\.sgpr_spill_count:\s*(\d+)") {
                    $curSgprSpillFields++
                    $sp = [int]$Matches[1]
                    if ($sp -gt 0) { $sgprSpills += $sp; $spillList += "${curKernel}(SGPR_Spill=$sp)" }
                }
            }
            & $verifyCurKernel
            if ($nKernels -lt 15) {
                throw "ISA Audit parser anomaly for ${a}: parsed only $nKernels kernels!"
            }
            $gen = if ($a.StartsWith("gfx12")) { "RDNA 4" } else { "RDNA 3" }
            $status = if ($vgprSpills -eq 0 -and $sgprSpills -eq 0) { "PASS (ZERO SPILL)" } else { "FAIL ($($spillList -join ', '))" }
            Write-Host ("[{0}] {1,-7} | kernels={2,2} | max_VGPR={3,3} | max_SGPR={4,3} | VGPR_Spill={5} | SGPR_Spill={6} | {7}" -f `
                $gen, $a, $nKernels, $maxVgpr, $maxSgpr, $vgprSpills, $sgprSpills, $status)
            $totalSpills += ($vgprSpills + $sgprSpills)
        }
    } finally {
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $tmpAsm
    }
    if ($totalSpills -gt 0) {
        throw "ISA Audit FAILED: detected $totalSpills register spills across RDNA 4+3 targets!"
    }
    Write-Host "================ ALL 6 RDNA 4+3 TARGETS PASSED ZERO-SPILL AUDIT! ================" -ForegroundColor Green
}

$archFlags = @()
if ($Arch -eq "fat") {
    foreach ($a in $allArchs) { $archFlags += "--offload-arch=$a" }
    Write-Host "[BUILD] Compiling RDNA 4+3 Fat Binary ($($allArchs -join ', ')) -> $OutExe"
} else {
    $archFlags += "--offload-arch=$Arch"
    Write-Host "[BUILD] Compiling Single-Arch ($Arch) -> $OutExe"
}

$outDir = Split-Path -Parent $OutExe
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$t0 = Get-Date
& $clang -O3 -std=c++20 -D_CRT_SECURE_NO_WARNINGS -Wno-ignored-attributes -Wno-implicit-const-int-float-conversion @archFlags @extraCompileArgs `
    @incArgs -I"$srcDir" -x hip "$mainHip" `
    -x none "$hipLib" "$rblasLib" "$hbltLib" -lws2_32 -lshell32 -lnormaliz -o "$OutExe"

if ($LASTEXITCODE -ne 0) {
    throw "Compilation failed with exit code $LASTEXITCODE"
}
$dt = ((Get-Date) - $t0).TotalSeconds
$szMb = [math]::Round((Get-Item $OutExe).Length / 1MB, 2)
Write-Host ("[BUILD] SUCCESS: {0} ({1} MB) built in {2:F1}s" -f $OutExe, $szMb, $dt) -ForegroundColor Green
} finally {
    foreach ($tf in $tempArtifacts) {
        Remove-Item -Force -ErrorAction SilentlyContinue $tf
    }
}
