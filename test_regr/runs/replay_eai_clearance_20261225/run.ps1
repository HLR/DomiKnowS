$ErrorActionPreference = 'Stop'
$d = $PSScriptRoot
$before = Join-Path (Split-Path $d) 'replay_eai_support_20261225'
$python = Join-Path (Split-Path $d) '.venv/Scripts/python.exe'
Push-Location (Split-Path $d)
try {
    foreach ($mode in 'standalone','joint') {
        & $python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/current-$mode.jsonl" --domain eai --profile safety-integrated --eai-repaired-references --igibson-capabilities "$before/complete.json" --vh-validation calibrated-reconstruction --vh-reconstruction "$d/calibrated-reconstruction.json" --vh-commands "$d/scripts13.json"
        if ($LASTEXITCODE) {throw "Failed $mode"}
    }
    & $python "$d/compare.py" current
    if ($LASTEXITCODE) {throw 'Comparison failed'}
    & $python "$d/audit.py"
    if ($LASTEXITCODE) {throw 'Trial audit failed'}
    & $python "$d/asset_audit.py"
    if ($LASTEXITCODE) {throw 'Asset audit failed'}
    & $python -m pytest -q "$d/test_measurements.py"
    if ($LASTEXITCODE) {throw 'Measurement tests failed'}
} finally {
    Pop-Location
}
