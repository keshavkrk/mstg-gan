param([string] $Action, [string] $Root, [string] $Out = "outputs/a4000",
    [ValidateSet('original927','available472','fixture8')] [string] $Profile = 'original927',
    [ValidateSet('local_stats','qco_v1')] [string] $Texture = 'local_stats')
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$python = ".venv/Scripts/python.exe"
if (-not (Test-Path -LiteralPath $python)) { throw "Run setup.cmd first" }
if (-not $Action) { $Action = Read-Host "Choose weights, check, inspect, prepare, review, preview, approve, smoke, benchmark, monitor or demo" }
if ($Action -in 'run','phase','pilot','evaluate') { throw "Follow the explicit commands and approval gates in GPU_HANDOVER.md." }
if ($Action -eq 'monitor') {
    & $python -m tensorboard.main --logdir "$Out/checkpoints" --host 127.0.0.1
} elseif ($Action -eq 'demo') {
    & $python -m mstg demo --out $Out --baseline "$Out/checkpoints/baseline/best.pt"
} elseif ($Action -in 'weights','check') {
    & $python -m mstg $Action
} else {
    if (-not $Root) { $Root = (Read-Host "Path to the paired tilt_face directory").Trim('"') }
    $extra = @()
    if ($Action -eq 'approve') { $Action = 'prepare'; $extra = @('--approve-crops') }
    if ($Action -eq 'preview') { $Action = 'prepare'; $extra = @('--preview') }
    if ($Action -eq 'smoke') { $Action = 'benchmark'; $extra = @('--steps', '3') }
    & $python -m mstg $Action --profile $Profile --texture $Texture --root $Root --out $Out @extra
}
if ($LASTEXITCODE -ne 0) { throw "Command failed. Read the error above and GPU_HANDOVER.md." }
