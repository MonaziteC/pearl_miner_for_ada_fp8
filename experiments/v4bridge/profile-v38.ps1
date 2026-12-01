param(
    [int]$Device = 0,
    [string]$Ncu = "ncu.exe",
    [string[]]$Modes = @("SCAN32_4x2_CHUNK2_PRED","SCAN32_4x2_CHUNK2","SCAN38_NATIVE_64x64_SYNC","SCAN38_NATIVE_64x64_ASYNC","SCAN38_NATIVE_64x128_ASYNC","SCAN38_NATIVE_160x256_ASYNC")
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (!(Get-Command $Ncu -ErrorAction SilentlyContinue)) { throw "Install NVIDIA Nsight Compute and add ncu.exe to PATH, or pass -Ncu full path." }
if (!(Test-Path fp8-engine.exe) -or !(Test-Path scan_job/params.bin)) { throw "Run in the extracted V38 OneClick package." }
$out = Join-Path $PSScriptRoot ("ncu-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
New-Item -ItemType Directory -Force $out | Out-Null
foreach ($mode in $Modes) {
    $dir = Join-Path $out $mode
    New-Item -ItemType Directory -Force $dir | Out-Null
    $kernel = if ($mode.StartsWith("SCAN38_")) { "ada_scan38" } elseif ($mode.StartsWith("SCAN32_")) { "ada_scan32" } else { throw "Unsupported V38 mode $mode" }
    Write-Host "[NCU38] $mode -- static fixture; profiling is not mining throughput"
    & $Ncu --kernel-name-base demangled --kernel-name "regex:$kernel" --launch-count 1 --section InstructionStats --section SchedulerStats --section WarpStateStats --section Occupancy --section SourceCounters --force-overwrite --export (Join-Path $dir "profile") .\fp8-engine.exe --scan-worker scan_job $dir $Device $mode
    if ($LASTEXITCODE -ne 0) {
        if ($mode.StartsWith("SCAN38_") -and (Test-Path (Join-Path $dir "profile.ncu-rep"))) { Write-Warning "Native candidate may have been rejected by exact gate; report retained. Inspect command output." }
        else { throw "NCU failed for $mode (check GPU index, profiler permissions, and section availability)." }
    }
}
Write-Host "[NCU38] Reports: $out"
