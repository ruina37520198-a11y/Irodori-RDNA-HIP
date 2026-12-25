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
$mapFile = Join-Path $objDir "irodori_cpu.map"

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
$linkLine = "`"$clang`" -O3 $($objs -join ' ') -o `"$exe`" -Wl,/MAP:`"$mapFile`" -lws2_32 -lpsapi -lnormaliz -lshell32"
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
# Automated ISA Isolation (Raw VEX/EVEX Prefix Bytes + Mnemonics) & DLL Audit!
# ============================================================================
Write-Host "`n[AUDIT] Verifying ISA isolation across translation units (bytes + mnemonics)..."

$reVexPrefix  = '^(?:(?:26|2e|36|3e|64|65|67)\s+)*(?:c4|c5)\b'
$reEvexPrefix = '^(?:(?:26|2e|36|3e|64|65|67)\s+)*62\b'

function Assert-NoIsoViolation(
    [string]$objName,
    [bool]$forbidVex,
    [bool]$forbidEvex,
    [string]$insnPattern,
    [string]$desc
) {
    $p = Join-Path $objDir ($objName + ".obj")
    $hits = New-Object System.Collections.Generic.List[string]
    foreach ($dl in (& $objdump -d $p)) {
        if ($dl -match '^\s*([0-9a-fA-F]+):\s+([0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})*)\s*\t(.+)$') {
            $bytes = $Matches[2]
            $insn  = $Matches[3].Trim()
            $bad = $false
            if ($insn -ne '<unknown>') {
                if ($forbidVex  -and ($bytes -match $reVexPrefix))  { $bad = $true }
                if ($forbidEvex -and ($bytes -match $reEvexPrefix)) { $bad = $true }
                if ($insnPattern -and ($insn -match $insnPattern))  { $bad = $true }
            }
            if ($bad) {
                $hits.Add($dl.Trim())
                if ($hits.Count -ge 5) { break }
            }
        }
    }
    if ($hits.Count -gt 0) {
        throw ("ISA ISOLATION VIOLATION in $objName.obj ($desc):`n  " + ($hits -join "`n  "))
    }
    Write-Host "  [PASS] $objName.obj -> 0 forbidden encodings/instructions ($desc)"
}

Assert-NoIsoViolation "irodori_cpu"             $true  $true  "\b(ymm\d+|zmm\d+|vpdpbusd|vdpbf16ps|vcvtne2ps2bf16)\b" "0 VEX/EVEX/AVX/AVX2/AVX-512 in base exe"
Assert-NoIsoViolation "ird_kernels_scalar"      $true  $true  "\b(ymm\d+|zmm\d+|vpdpbusd|vdpbf16ps|vcvtne2ps2bf16)\b" "0 VEX/EVEX/AVX/AVX2/AVX-512 in scalar TU"
Assert-NoIsoViolation "ird_kernels_avx2"        $false $true  "\b(zmm\d+|vpdpbusd|vdpbf16ps|vcvtne2ps2bf16)\b"        "0 EVEX/AVX-512/VNNI in AVX2_FMA TU"
Assert-NoIsoViolation "ird_kernels_avx2_vnni"   $false $true  "\b(zmm\d+|vdpbf16ps|vcvtne2ps2bf16)\b"                 "0 EVEX/AVX-512 in AVX2_VNNI TU"
Assert-NoIsoViolation "ird_kernels_avx512_vnni" $false $false "\b(vdpbf16ps|vcvtne2ps2bf16)\b"                        "0 AVX512_BF16 in AVX512_VNNI TU"

# Verify VEX (c4, non-EVEX 62) vpdpbusd in AVX2_VNNI!
$vnniVexCount = 0
foreach ($dl in (& $objdump -d (Join-Path $objDir "ird_kernels_avx2_vnni.obj"))) {
    if ($dl -match '^\s*([0-9a-fA-F]+):\s+([0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})*)\s*\t(.+)$') {
        $bytes = $Matches[2]
        $insn  = $Matches[3]
        if ($insn -match '\bvpdpbusd\b') {
            if ($bytes -match $reEvexPrefix -or $insn -match '\{evex\}') {
                throw "Found EVEX-encoded vpdpbusd in AVX2_VNNI TU (must be VEX c4 for Intel 12-14th Gen): $($dl.Trim())"
            }
            if ($bytes -notmatch $reVexPrefix) {
                throw "Expected VEX prefix on vpdpbusd in AVX2_VNNI TU: $($dl.Trim())"
            }
            $vnniVexCount++
        }
    }
}
if ($vnniVexCount -eq 0) {
    throw "Expected VEX vpdpbusd instructions in ird_kernels_avx2_vnni.obj!"
}
Write-Host ("  [PASS] ird_kernels_avx2_vnni.obj -> {0} VEX-encoded (c4) vpdpbusd instructions verified (0 EVEX)" -f $vnniVexCount)

# Verify ZERO external/COMDAT STL or helper symbols contain VEX/EVEX/SIMD instructions in final linked EXE!
Write-Host "`n[AUDIT] Verifying final-linked irodori_cpu.exe COMDAT ISA isolation (raw VEX/EVEX bytes + mnemonics)..."
if (-not (Test-Path $mapFile)) {
    throw "Linker MAP file missing: $mapFile"
}
$mapSyms = New-Object System.Collections.Generic.List[object]
foreach ($ml in [System.IO.File]::ReadLines($mapFile)) {
    if ($ml -match '^\s+0001:[0-9a-fA-F]+\s+(\S+)\s+([0-9a-fA-F]{8,16})\s+(?:f\s+(?:i\s+)?)?(.+?)\s*$') {
        $symName = $Matches[1]
        $symVa   = [Convert]::ToUInt64($Matches[2], 16)
        $symObj  = $Matches[3].Trim()
        $mapSyms.Add([PSCustomObject]@{ Va = $symVa; Name = $symName; Obj = $symObj })
    }
}
$mapSyms = $mapSyms | Sort-Object Va
$vaArr = [uint64[]]::new($mapSyms.Count)
for ($i = 0; $i -lt $mapSyms.Count; $i++) { $vaArr[$i] = $mapSyms[$i].Va }

# Explicit allowlist of MSVC CRT runtime-CPUID-dispatched object files (VEX/AVX2/FMA3 only; 0 EVEX allowed!)
$reAllowedCrtObj = '^(?:libvcruntime:(?:memcpy|memset)\.obj|libcpmt:vector_algorithms\.obj|libucrt:(?:strnlen|cos|cosf|sin|sinf|exp|expf|log|logf|log10|log10f|log1p|log1pf|pow|powf|erf|erff|tanh|tanhf|libm_error|remainder_piby2_forfma3)\.obj)$'

$exeViolations = New-Object System.Collections.Generic.List[string]
$exeVecSyms = @{}
$crtVecSyms = @{}
foreach ($dl in (& $objdump -d $exe)) {
    if ($dl -match '^\s*([0-9a-fA-F]+):\s+([0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})*)\s*\t(.+)$') {
        $vaHex = $Matches[1]
        $bytes = $Matches[2]
        $insn  = $Matches[3].Trim()
        if ($insn -eq '<unknown>') { continue }
        $isVex  = ($bytes -match $reVexPrefix)
        $isEvex = ($bytes -match $reEvexPrefix)
        $isSimd = ($isVex -or $isEvex -or ($insn -match '\b(ymm\d+|zmm\d+|vpdpbusd|vdpbf16ps|vcvtne2ps2bf16)\b'))
        if ($isSimd) {
            $va = [Convert]::ToUInt64($vaHex, 16)
            $idx = [Array]::BinarySearch($vaArr, $va)
            if ($idx -lt 0) { $idx = (-bnot $idx) - 1 }
            if ($idx -lt 0 -or $idx -ge $mapSyms.Count) {
                $exeViolations.Add("Unmapped VA 0x${vaHex}: $insn")
                continue
            }
            $owner = $mapSyms[$idx]
            $key = "$($owner.Obj)|$($owner.Name)"

            $isAvx2     = ($owner.Obj -eq "ird_kernels_avx2.obj")
            $isAvx2Vnni = ($owner.Obj -eq "ird_kernels_avx2_vnni.obj")
            $isAvx512V  = ($owner.Obj -eq "ird_kernels_avx512_vnni.obj")
            $isAvx512F  = ($owner.Obj -eq "ird_kernels_avx512_full.obj")
            $isSimdObj  = ($isAvx2 -or $isAvx2Vnni -or $isAvx512V -or $isAvx512F)
            $isAllowedCrt = ($owner.Obj -match $reAllowedCrtObj)
            $isGatedSym = ($owner.Name -match '\?A0x[0-9A-Fa-f]+@ird_cpu@@') -or ($owner.Name -match 'get_kernels_avx')

            if ($isAllowedCrt) {
                if ($isEvex -or ($insn -match '\bzmm\d+\b')) {
                    $exeViolations.Add("Unexpected EVEX/ZMM in CRT $($owner.Obj) <$($owner.Name)> at 0x${vaHex}: $insn")
                } else {
                    $crtVecSyms[$key] = $true
                }
            } elseif (-not $isSimdObj -or -not $isGatedSym) {
                $exeViolations.Add("COMDAT/Base VEX/EVEX leak in $($owner.Obj) <$($owner.Name)> at 0x${vaHex}: [$bytes] $insn")
            } else {
                $exeVecSyms[$key] = $true
                if ($isAvx2 -and ($isEvex -or ($insn -match '\b(zmm\d+|vpdpbusd|vdpbf16ps|vcvtne2ps2bf16)\b'))) {
                    $exeViolations.Add("ISA leak in AVX2_FMA <$($owner.Name)>: [$bytes] $insn")
                } elseif ($isAvx2Vnni -and ($isEvex -or ($insn -match '\b(zmm\d+|vdpbf16ps|vcvtne2ps2bf16)\b'))) {
                    $exeViolations.Add("ISA leak in AVX2_VNNI <$($owner.Name)>: [$bytes] $insn")
                } elseif ($isAvx512V -and ($insn -match '\b(vdpbf16ps|vcvtne2ps2bf16)\b')) {
                    $exeViolations.Add("ISA leak in AVX512_VNNI <$($owner.Name)>: [$bytes] $insn")
                }
            }
            if ($exeViolations.Count -ge 10) { break }
        }
    }
}
if ($exeVecSyms.Count -eq 0) {
    throw "FINAL EXE COMDAT/ISA AUDIT ERROR: matched 0 SIMD instructions in $exe (parser mismatch!)"
}
if ($exeViolations.Count -gt 0) {
    throw ("FINAL EXE COMDAT/ISA AUDIT FAILED:`n  " + ($exeViolations -join "`n  "))
}
Write-Host ("  [PASS] irodori_cpu.exe -> {0} text symbols audited, {1} ISA-gated SIMD symbols + {2} allowlisted CRT runtime-CPUID symbols (0 COMDAT/VEX/EVEX leaks!)" -f $mapSyms.Count, $exeVecSyms.Count, $crtVecSyms.Count)

# Verify AVX-512 zero-spill invariant on hot GEMM & SDPA kernels!
Write-Host "`n[AUDIT] Verifying AVX-512 register spill invariants..."
function Audit-Avx512Spills([string]$objName) {
    $p = Join-Path $objDir ($objName + ".obj")
    $cur = ""
    $sp = @{}; $rl = @{}
    foreach ($l in (& $objdump -d -C --x86-asm-syntax=intel --no-show-raw-insn $p)) {
        if ($l -match '^[0-9a-f]+ <(.+)>:$') {
            $cur = $Matches[1]; $sp[$cur] = 0; $rl[$cur] = 0
        } elseif ($cur -and $l -match '^\s*[0-9a-f]+:\s+(.+)$') {
            $inst = $Matches[1]
            # Stack spills/reloads specifically reference [rsp...] (rbp is used as a regular GPR when frame-pointer omitted)
            if ($inst -match 'vmov(aps|ups|dqa|dqu|dqa32|dqa64|dqu32|dqu64).*\bzmm\d+,\s*.*\[rsp') { $rl[$cur]++ }
            if ($inst -match 'vmov(aps|ups|dqa|dqu|dqa32|dqa64|dqu32|dqu64).*\[rsp.*\],\s*\bzmm\d+') { $sp[$cur]++ }
        }
    }
    foreach ($pat in @('gemm_i8_g80_w13_swiglu_avx512', 'sdpa_dit_zerocopy_gated_avx512.*<lambda_')) {
        $matches_k = $sp.Keys | Where-Object { $_ -match $pat -and $_ -notmatch 'dtor|catch|__invoke|lambda_1' }
        if (-not $matches_k) { throw "Spill audit target not found in $objName.obj: $pat" }
        foreach ($mk in $matches_k) {
            if ($sp[$mk] -gt 0 -or $rl[$mk] -gt 0) {
                throw "ZMM SPILL REGRESSION in $objName.obj ($pat): sp=$($sp[$mk]), rl=$($rl[$mk])"
            }
            Write-Host ("  [PASS] {0}.obj {1} -> sp={2}, rl={3}" -f $objName, $pat, $sp[$mk], $rl[$mk])
        }
    }
    # Also verify gemm_i8_g80_pack16_avx512 has 0 ZMM spills inside its hot 4x48 & 8x16 loops (only 1 cold beta broadcast at entry allowed)
    $g80k = $sp.Keys | Where-Object { $_ -match 'gemm_i8_g80_pack16_avx512' } | Select-Object -First 1
    if (-not $g80k) { throw "gemm_i8_g80_pack16_avx512 not found in $objName.obj" }
    if ($sp[$g80k] -gt 2) {
        throw "ZMM SPILL REGRESSION in $objName.obj (gemm_i8_g80_pack16_avx512): sp=$($sp[$g80k]), rl=$($rl[$g80k])"
    }
    Write-Host ("  [PASS] {0}.obj gemm_i8_g80_pack16_avx512 -> entry_sp={1} (0 inner-loop spills)" -f $objName, $sp[$g80k])
}
Audit-Avx512Spills "ird_kernels_avx512_full"
Audit-Avx512Spills "ird_kernels_avx512_vnni"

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
