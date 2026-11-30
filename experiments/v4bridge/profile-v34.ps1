param(
    [int]$Device = 0,
    [string]$Ncu = "ncu.exe",
    [string[]]$Modes = @("SCAN32_4x2_CHUNK2_PRED","SCAN34_4x2_ROWPACK_CHUNK2","SCAN34_4x2_ROWPACK_CHUNK4","SCAN34_4x2_FP16_RADIX512_C2","SCAN34_4x2_HIGH8","SCAN34_4x2_HIGH9")
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (!(Get-Command $Ncu -ErrorAction SilentlyContinue)) { throw "Install NVIDIA Nsight Compute and add ncu.exe to PATH, or pass -Ncu full path." }
if (!(Test-Path fp8-engine.exe) -or !(Test-Path scan_job/params.bin)) { throw "Run in the extracted V34 OneClick package." }
$out = Join-Path $PSScriptRoot ("ncu-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
New-Item -ItemType Directory -Force $out | Out-Null
foreach ($mode in $Modes) {
    $dir = Join-Path $out $mode
    New-Item -ItemType Directory -Force $dir | Out-Null
    $kernel = if ($mode.StartsWith("SCAN34_")) { "ada_scan34" } elseif ($mode.StartsWith("SCAN32_")) { "ada_scan32" } else { "ada_scan22" }
    Write-Host "[NCU34] $mode -- static fixture; profiling is not mining throughput"
    & $Ncu --kernel-name-base demangled --kernel-name "regex:$kernel" --launch-count 1 --section InstructionStats --section SchedulerStats --section WarpStateStats --section Occupancy --section SourceCounters --force-overwrite --export (Join-Path $dir "profile") .\fp8-engine.exe --scan-worker scan_job $dir $Device $mode
    if ($LASTEXITCODE -ne 0) { throw "NCU failed for $mode (check GPU index, profiler permissions, and section availability)." }
}
Write-Host "[NCU34] Reports: $out"
