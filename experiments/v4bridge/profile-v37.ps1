param(
    [int]$Device = 0,
    [string]$Ncu = "ncu.exe",
    [string[]]$Modes = @("SCAN32_4x2_CHUNK2_PRED","SCAN36_4x2_DUAL_FAST","SCAN37_4x2_EST253","SCAN37_4x2_MERSENNE","SCAN37_4x2_MERSENNE_RANGE","SCAN37_4x2_MERSENNE_EARLY","SCAN37_4x2_MERSENNE_MASKED","SCAN37_4x2_MERSENNE_C2","SCAN37_4x1_MERSENNE")
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (!(Get-Command $Ncu -ErrorAction SilentlyContinue)) { throw "Install NVIDIA Nsight Compute and add ncu.exe to PATH, or pass -Ncu full path." }
if (!(Test-Path fp8-engine.exe) -or !(Test-Path scan_job/params.bin)) { throw "Run in the extracted V37 OneClick package." }
$out = Join-Path $PSScriptRoot ("ncu-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
New-Item -ItemType Directory -Force $out | Out-Null
foreach ($mode in $Modes) {
    $dir = Join-Path $out $mode
    New-Item -ItemType Directory -Force $dir | Out-Null
    $kernel = if ($mode.StartsWith("SCAN37_")) { "ada_scan37" } elseif ($mode.StartsWith("SCAN36_")) { "ada_scan36" } elseif ($mode.StartsWith("SCAN35_")) { "ada_scan35" } elseif ($mode.StartsWith("SCAN34_")) { "ada_scan34" } elseif ($mode.StartsWith("SCAN32_")) { "ada_scan32" } else { "ada_scan22" }
    Write-Host "[NCU37] $mode -- static fixture; profiling is not mining throughput"
    & $Ncu --kernel-name-base demangled --kernel-name "regex:$kernel" --launch-count 1 --section InstructionStats --section SchedulerStats --section WarpStateStats --section Occupancy --section SourceCounters --force-overwrite --export (Join-Path $dir "profile") .\fp8-engine.exe --scan-worker scan_job $dir $Device $mode
    if ($LASTEXITCODE -ne 0) { throw "NCU failed for $mode (check GPU index, profiler permissions, and section availability)." }
}
Write-Host "[NCU37] Reports: $out"
