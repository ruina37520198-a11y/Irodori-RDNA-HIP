param(
    [string]$LlvmBin = "",
    [string]$VsDevBat = "",
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"

# Auto-detect clang++.exe & llvm-objdump.exe
if (-not $LlvmBin -and $env:LLVM_BIN) { $LlvmBin = $env:LLVM_BIN }
if (-not $LlvmBin) {
    $cmd = Get-Command clang++.exe -ErrorAction SilentlyContinue
    if ($cmd) { $LlvmBin = Split-Path -Parent $cmd.Source }
}
if (-not $LlvmBin) {
    $candidates = @(
        "C:\Program Files\LLVM\bin",
        $(if ($env:ROCM_PATH) { Join-Path $env:ROCM_PATH "lib\llvm\bin" } else { "" })
    ) | Where-Object { $_ -and (Test-Path (Join-Path $_ "clang++.exe")) }
    if ($candidates) { $LlvmBin = $candidates[0] }
}
if (-not $LlvmBin -or -not (Test-Path (Join-Path $LlvmBin "clang++.exe"))) {
    throw "clang++.exe not found. Pass -LlvmBin <path> or add LLVM bin to PATH."
}
$clang   = Join-Path $LlvmBin "clang++.exe"
$objdump = Join-Path $LlvmBin "llvm-objdump.exe"
if (-not (Test-Path $objdump)) {
    throw "llvm-objdump.exe not found in $LlvmBin (required for ISA isolation & DLL audits)."
}

# Auto-detect Visual Studio vcvars64.bat via vswhere.exe
if (-not $VsDevBat) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsInst = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if ($vsInst) {
            $cand = Join-Path $vsInst "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $cand) { $VsDevBat = $cand }
        }
    }
}
if (-not $VsDevBat -or -not (Test-Path $VsDevBat)) {
    throw "Visual Studio vcvars64.bat not found. Pass -VsDevBat <path> or install VS C++ Build Tools."
}

$srcDir  = $PSScriptRoot
if (-not $OutDir) { $OutDir = Join-Path (Split-Path -Parent $srcDir) "out" }
$objDir  = Join-Path $OutDir "obj"
$exe     = Join-Path $OutDir "irodori_cpu.exe"

New-Item -ItemType Directory -Force -Path $OutDir, $objDir | Out-Null

$common = "-O3 -std=c++20 -fno-char8_t -ffp-contract=fast -Wall -Wno-unused-function -D_CRT_SECURE_NO_WARNINGS"

# Isolated ISA Translation Units -> guarantees ZERO illegal instructions on any x86-64 CPU!
$units = @(
    @{ Name = "irodori_cpu";              Src = "irodori_cpu.cpp";              Flags = "-march=x86-64" },
    @{ Name = "ird_kernels_scalar";       Src = "ird_kernels_scalar.cpp";       Flags = "-march=x86-64" },
    @{ Name = "ird_kernels_avx2";         Src = "ird_kernels_avx2.cpp";         Flags = "-march=x86-64 -mavx2 -mfma -mf16c" },
    @{ Name = "ird_kernels_avx2_vnni";    Src = "ird_kernels_avx2_vnni.cpp";    Flags = "-march=x86-64 -mavx2 -mfma -mf16c -mavxvnni" },
    @{ Name = "ird_kernels_avx512_vnni";  Src = "ird_kernels_avx512_vnni.cpp";  Flags = "-march=x86-64 -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mfma -mf16c" },
    @{ Name = "ird_kernels_avx512_full";  Src = "ird_kernels_avx512_full.cpp";  Flags = "-march=x86-64 -mtune=znver4 -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512vnni -mavx512bf16 -mfma -mf16c" }
)

Write-Host "[BUILD] Compiling 6 ISA-isolated translation units -> $exe..."
$t0 = Get-Date

$compileCmds = @("`"$VsDevBat`" >nul")
$objs = @()
foreach ($u in $units) {
    $srcPath = Join-Path $srcDir $u.Src
    $objPath = Join-Path $objDir ($u.Name + ".obj")
    $objs += "`"$objPath`""
    $compileCmds += "`"$clang`" -c $common $($u.Flags) `"$srcPath`" -o `"$objPath`""
}
$linkLine = "`"$clang`" -O3 $($objs -join ' ') -o `"$exe`" -lws2_32 -lpsapi -lnormaliz -lshell32"
$compileCmds += $linkLine

$fullCmd = $compileCmds -join " && "
cmd /c $fullCmd
if ($LASTEXITCODE -ne 0) {
    throw "Compilation/linking failed with exit code $LASTEXITCODE"
}

$dt = ((Get-Date) - $t0).TotalSeconds
$fi = Get-Item $exe
Write-Host ("[OK] Built {0} ({1:N0} bytes) in {2:F2}s" -f $fi.FullName, $fi.Length, $dt)

# ============================================================================
# Automated ISA Isolation & Portable DLL Dependency Audit!
# ============================================================================
Write-Host "`n[AUDIT] Verifying ISA isolation across translation units..."

function Assert-NoPattern([string]$objName, [string]$pattern, [string]$desc) {
    $p = Join-Path $objDir ($objName + ".obj")
    $hits = & $objdump -d --no-show-raw-insn $p | Select-String -Pattern $pattern
    if ($hits) {
        $sample = ($hits | Select-Object -First 5 | ForEach-Object { $_.Line.Trim() }) -join "`n  "
        throw "ISA ISOLATION VIOLATION in $objName.obj ($desc):`n  $sample"
    }
    Write-Host "  [PASS] $objName.obj -> 0 forbidden instructions ($desc)"
}

Assert-NoPattern "irodori_cpu"             "\b(ymm|zmm|vpdpbusd|vdpbf16ps|vcvtne2ps2bf16)\b" "no AVX/AVX2/AVX-512 in base exe"
Assert-NoPattern "ird_kernels_scalar"      "\b(ymm|zmm|vpdpbusd|vdpbf16ps|vcvtne2ps2bf16)\b" "no AVX/AVX2/AVX-512 in scalar TU"
Assert-NoPattern "ird_kernels_avx2"        "\b(zmm|vpdpbusd|vdpbf16ps|vcvtne2ps2bf16)\b"     "no AVX-512/VNNI in AVX2_FMA TU"
Assert-NoPattern "ird_kernels_avx2_vnni"   "\b(zmm|vdpbf16ps|vcvtne2ps2bf16)\b"              "no AVX-512 in AVX2_VNNI TU"
Assert-NoPattern "ird_kernels_avx512_vnni" "\b(vdpbf16ps|vcvtne2ps2bf16)\b"                  "no AVX512_BF16 in AVX512_VNNI TU"

# Verify VEX (non-EVEX) vpdpbusd in AVX2_VNNI!
$vnniHits = & $objdump -d --no-show-raw-insn (Join-Path $objDir "ird_kernels_avx2_vnni.obj") | Select-String -Pattern "\bvpdpbusd\b"
if (-not $vnniHits) {
    throw "Expected VEX vpdpbusd instructions in ird_kernels_avx2_vnni.obj!"
}
$evexVnni = $vnniHits | Select-String -Pattern "\{evex\}"
if ($evexVnni) {
    throw "Found EVEX-encoded vpdpbusd in AVX2_VNNI TU (must be VEX for Intel 12-14th Gen)!"
}
Write-Host ("  [PASS] ird_kernels_avx2_vnni.obj -> {0} VEX vpdpbusd instructions verified (0 EVEX)" -f $vnniHits.Count)

# Verify DLL imports (ONLY standard Windows system DLLs!)
Write-Host "`n[AUDIT] Verifying portable DLL imports..."
$dlls = & $objdump -p $exe | Select-String "DLL Name:" | ForEach-Object { ($_.Line -split "DLL Name:\s*")[1].Trim() }
Write-Host ("  Imports: {0}" -f ($dlls -join ", "))
$allowed = @("KERNEL32.dll", "WS2_32.dll", "Normaliz.dll", "SHELL32.dll", "USER32.dll", "ADVAPI32.dll", "PSAPI.dll")
foreach ($d in $dlls) {
    if ($allowed -notcontains $d) {
        throw "Unexpected non-system DLL dependency: $d"
    }
}
Write-Host "  [PASS] 100% standalone portable Windows binary (ZERO external runtime DLLs!)"
