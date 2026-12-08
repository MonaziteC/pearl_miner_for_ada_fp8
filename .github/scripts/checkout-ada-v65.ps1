$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
function GitText {
    $output = & git @args
    if ($LASTEXITCODE -ne 0) { throw "Git failed: $args" }
    return $output
}
$wrapper = GitText rev-parse HEAD
if ($wrapper -ne $env:GITHUB_SHA) { throw 'Wrong workflow commit' }
$checked = GitText rev-parse "$wrapper^1"
if ($checked -ne $env:FROZEN_MIRROR) { throw "Wrong mirror parent: $checked" }
$checkedTree = GitText rev-parse "$checked^{tree}"
if ($checkedTree -ne $env:INTEGRATION_TREE) { throw "Wrong V65 source tree: $checkedTree" }
$paths = @(GitText diff --name-only $checked $wrapper | Sort-Object)
if (($paths -join ',') -ne '.github/scripts/checkout-ada-v65.ps1,.github/workflows/ada-v65-pipeline-win-once.yml') { throw 'The CI wrapper source delta has unexpected files' }
$null = GitText -c advice.detachedHead=false checkout --detach $checked
if ((GitText rev-parse HEAD) -ne $env:FROZEN_MIRROR -or (GitText rev-parse 'HEAD^{tree}') -ne $env:INTEGRATION_TREE) { throw 'Detached checkout mismatch' }
Write-Output "V65_FROZEN source=$env:INTEGRATION_SOURCE mirror=$checked tree=$checkedTree workflow=$wrapper"
exit 0
