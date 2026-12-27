$ErrorActionPreference = 'Stop'
$d = $PSScriptRoot
$before = Join-Path (Split-Path $d) 'replay_eai_controller_20261225'
$repo = (Resolve-Path (Join-Path $d '../../..')).Path
$python = Join-Path $repo '.venv/Scripts/python.exe'
Push-Location $repo
try {
    & $python "$d/bind.py"
    if ($LASTEXITCODE) {throw 'Failed to bind readings'}
    foreach ($tag in 'control','current') {
        $archive = if ($tag -eq 'control') {$before} else {$d}
        foreach ($mode in 'standalone','joint') {
            & $python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/$tag-$mode.jsonl" --domain eai --profile safety-integrated --eai-repaired-references --igibson-capabilities "$d/complete.json" --vh-validation calibrated-reconstruction --vh-reconstruction "$archive/calibrated-reconstruction.json" --vh-commands "$archive/scripts13.json"
            if ($LASTEXITCODE) {throw "Failed $tag $mode"}
        }
    }
    & $python "$d/compare.py" control current
    if ($LASTEXITCODE) {throw 'Comparison failed'}
    & $python "$d/trials.py"
    if ($LASTEXITCODE) {throw 'Trial audit failed'}
    & $python "$d/diagnostics.py"
    if ($LASTEXITCODE) {throw 'Diagnostics failed'}
} finally {
    Pop-Location
}
