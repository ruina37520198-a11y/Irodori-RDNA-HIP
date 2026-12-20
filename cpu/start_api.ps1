param(
    [ValidateSet("int8", "bf16")]
    [string]$Model = "int8",

    [ValidateSet("fast24k", "dacvae48k", "auto")]
    [string]$Decoder = "fast24k",

    [int]$Threads = 0,
    [int]$Port = 8099,
    [string]$HostAddr = "127.0.0.1",

    [ValidateSet("auto", "avx512", "avx512_vnni", "avx2_vnni", "avx2", "scalar")]
    [string]$Isa = "auto",

    [string]$RefWav = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Exe = Join-Path $Root "irodori_cpu.exe"
$WeightsDir = Join-Path $Root "weights"

$ModelFile = if ($Model -eq "bf16") {
    Join-Path $WeightsDir "Irodori_v5_Small_MF_BF16.icpu"
} else {
    Join-Path $WeightsDir "Irodori_v5_Small_MF_INT8_DIT.icpu"
}
$CodecFile = Join-Path $WeightsDir "Irodori_DualCodec_F32.ilfm"

foreach ($f in @($Exe, $ModelFile, $CodecFile)) {
    if (-not (Test-Path $f)) {
        throw "Required file not found: $f"
    }
}

$ArgList = @(
    "--model", $ModelFile,
    "--codec", $CodecFile,
    "--decoder", $Decoder,
    "--isa", $Isa,
    "--threads", "$Threads",
    "--api",
    "--host", $HostAddr,
    "--port", "$Port"
)

if ($RefWav -ne "") {
    if (-not (Test-Path $RefWav)) {
        throw "RefWav not found: $RefWav"
    }
    $ArgList += @("--ref-wav", $RefWav)
}

Write-Host "[START] Irodori-CPU v2.2 DualCodec | model=$Model | decoder=$Decoder | isa=$Isa | threads=$Threads | http://$HostAddr`:$Port"
& $Exe @ArgList
