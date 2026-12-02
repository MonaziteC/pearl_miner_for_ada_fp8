param(
    [Parameter(Mandatory=$true)][string]$Exe,
    [string[]]$ExeArgs = @(),
    [string]$Output = "SCAN32_MODE18_V54"
)
$ErrorActionPreference = "Stop"
$ncu = Get-Command ncu.exe -ErrorAction SilentlyContinue
if (-not $ncu) { $ncu = Get-Command ncu -ErrorAction SilentlyContinue }
if (-not $ncu) { throw "Nsight Compute CLI (ncu.exe) not found. Install Nsight Compute and reopen PowerShell." }
if (-not (Test-Path -LiteralPath $Exe)) { throw "Test executable not found: $Exe" }
$ver = & $ncu.Source --version 2>&1
Write-Host "[V54_NCU] $($ver | Select-Object -First 1)"
$sectionText = (& $ncu.Source --list-sections 2>&1 | Out-String)
$wanted = @("SpeedOfLight","ComputeWorkloadAnalysis","InstructionStats","SchedulerStats","MemoryWorkloadAnalysis")
$sections = @($wanted | Where-Object { $sectionText -match [regex]::Escape($_) })
if ($sections.Count -eq 0) { throw "No expected Nsight Compute sections were found. Run: ncu --list-sections" }
$ncuArgs = @("--target-processes","all","--devices","0","--kernel-name-base","demangled","--kernel-name","regex:ada_scan32.*18","--launch-count","1","--replay-mode","kernel","--export",$Output,"--force-overwrite")
foreach ($section in $sections) { $ncuArgs += @("--section",$section) }
$ncuArgs += $Exe
$ncuArgs += $ExeArgs
Write-Host "[V54_NCU] Capturing first uninstrumented MODE18 launch on device 0."
Write-Host "[V54_NCU] Sections: $($sections -join ', ')"
& $ncu.Source @ncuArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "[V54_NCU] Report: $Output.ncu-rep"
