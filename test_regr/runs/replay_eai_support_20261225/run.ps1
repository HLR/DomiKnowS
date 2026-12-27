$ErrorActionPreference = 'Stop'
$d = $PSScriptRoot
$before = Join-Path (Split-Path $d) 'replay_eai_actuation_20261225'
$repo = (Resolve-Path (Join-Path $d '../../..')).Path
$python = Join-Path $repo '.venv/Scripts/python.exe'
Push-Location $repo
try {
    & $python -m test_regr.runs.replay_eai_support_20261225.bind extended complete.json
    if ($LASTEXITCODE) {throw 'Failed to bind readings'}
    foreach ($tag in 'grasp','current') {
        $archive = if ($tag -eq 'grasp') {$before} else {$d}
        foreach ($mode in 'standalone','joint') {
            & $python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/$tag-$mode.jsonl" --domain eai --profile safety-integrated --eai-repaired-references --igibson-capabilities "$d/complete.json" --vh-validation calibrated-reconstruction --vh-reconstruction "$archive/calibrated-reconstruction.json" --vh-commands "$before/scripts13.json"
            if ($LASTEXITCODE) {throw "Failed $tag $mode"}
        }
    }
    & $python "$d/compare.py" grasp current
    if ($LASTEXITCODE) {throw 'Comparison failed'}
    & $python "$d/trials.py"
    if ($LASTEXITCODE) {throw 'Trial audit failed'}
    & $python "$d/audit.py"
    if ($LASTEXITCODE) {throw 'Diagnostics failed'}
} finally {
    Pop-Location
}
