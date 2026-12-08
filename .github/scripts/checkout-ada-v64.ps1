$ErrorActionPreference = 'Stop'
$ciFiles = @(git diff --name-only 'HEAD^' HEAD | Sort-Object)
if ($LASTEXITCODE -ne 0 -or ($ciFiles -join ',') -ne '.github/scripts/checkout-ada-v64.ps1,.github/workflows/ada-v64-pipeline-win-once.yml') { throw 'CI wrapper changes other files' }
if ((git rev-parse 'HEAD^1^{tree}') -ne $env:INTEGRATION_TREE -or (git rev-parse 'HEAD~2^{tree}') -ne $env:GPU_TREE -or (git rev-parse 'HEAD^^^') -ne '0c6afcf9ee486d81b2a2eba54cb0045deb0f8b11') { throw 'Wrong integrated or GPU source tree/mirror parents' }
function Restore-GitCommit([string]$base64,[string]$expected,[string]$name) {
    $raw = Join-Path $env:RUNNER_TEMP "$name.commit"
    [IO.File]::WriteAllBytes($raw,[Convert]::FromBase64String($base64))
    $actual = git hash-object -t commit -w $raw
    if ($LASTEXITCODE -ne 0 -or $actual -ne $expected) { throw "Cannot reconstruct immutable $name source" }
}
Restore-GitCommit 'dHJlZSBkMzRmYzU4MzhjM2E5NWIwN2M1ZDM1MmY3NjA5ZDE0MzRkMWRkYzhiCnBhcmVudCAwYzZhZmNmOWVlNDg2ZDgxYjJhMmViYTU0Y2IwMDQ1ZGViMGY4YjExCmF1dGhvciBBc3RyYSBBZGEgRGV2ZWxvcG1lbnQgPGFzdHJhQHVzZXJzLm5vcmVwbHkuZ2l0aHViLmNvbT4gMTc5NjczOTc4MSAtMDgwMApjb21taXR0ZXIgQXN0cmEgQWRhIERldmVsb3BtZW50IDxhc3RyYUB1c2Vycy5ub3JlcGx5LmdpdGh1Yi5jb20+IDE3OTY3Mzk3ODEgLTA4MDAKCkFkYSBWNjQ6IHRyYW5zcG9ydCBleGFjdCByZXNpZGVudCBleHBvbmVudCBwbGFuZXMgaW50byBzaWduZWQzMyBzY2FuCg==' $env:GPU_SOURCE 'gpu'
Restore-GitCommit 'dHJlZSBmM2Y5Yjk1OTFlODQwMzc3Yzg0MjI0ZDQ5YjkwODgxNzViZjgxYzBkCnBhcmVudCBkNzdhYTAwOTUwNzlkYmIxNTQ4YmRjZDZlOTZlNjU1YTc0YzkzZGI0CmF1dGhvciBBc3RyYSBBZGEgRGV2ZWxvcG1lbnQgPGFzdHJhQHVzZXJzLm5vcmVwbHkuZ2l0aHViLmNvbT4gMTc5Njc0MDExNiAtMDgwMApjb21taXR0ZXIgQXN0cmEgQWRhIERldmVsb3BtZW50IDxhc3RyYUB1c2Vycy5ub3JlcGx5LmdpdGh1Yi5jb20+IDE3OTY3NDAxMTYgLTA4MDAKCkFkYSB2YWxpZGF0aW9uOiBwYWlyIGZyb3plbiBWNjQgRExMIHdpdGggY29tcGF0aWJsZSBwaXBlbGluZSBob3N0Cg==' $env:INTEGRATION_SOURCE 'integration'
git checkout --detach $env:INTEGRATION_SOURCE
if ($LASTEXITCODE -ne 0 -or (git rev-parse HEAD) -ne $env:INTEGRATION_SOURCE -or (git rev-parse 'HEAD^{tree}') -ne $env:INTEGRATION_TREE -or (git rev-parse HEAD^) -ne $env:GPU_SOURCE) { throw 'Wrong exact integrated checkout' }
if (git status --porcelain -uno) { throw 'Modified immutable source' }
Write-Output "V64_FROZEN_SOURCE integration=$env:INTEGRATION_SOURCE tree=$env:INTEGRATION_TREE gpu=$env:GPU_SOURCE host=$env:HOST_SOURCE"
