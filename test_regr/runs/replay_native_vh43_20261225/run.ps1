$ErrorActionPreference = 'Stop'
$d = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $d '../../..')).Path
$python = Join-Path $repo '.venv/Scripts/python.exe'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
Push-Location $repo
try {
    foreach ($script in 'audit_flasks','audit') {
        & $python "$d/$script.py"
        if ($LASTEXITCODE) {throw "Failed $script"}
    }
    $s = 'test_regr/JointEmbodiedAgentInterface/transfer/safety'
    & $python -m pytest -q -rs --tb=short "$d/test_receipts.py" "$s/test_safety_catalogue.py" "$s/test_stock_flask.py" "$s/test_vh43.py" "$s/test_vh_live_actions.py"
    if ($LASTEXITCODE) {throw 'Safety tests failed'}
    $profiles = [ordered]@{eai='calibrated-reconstruction.json';expanded='search/calibrated-reconstruction.json';final='rotated/calibrated-reconstruction.json'}
    foreach ($mode in 'standalone','joint') {
        foreach ($variant in $profiles.Keys) {
            $archive=Join-Path $d $profiles[$variant]
            & $python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/$variant-$mode.jsonl" --domain eai --profile safety-integrated --eai-repaired-references --igibson-capabilities test_regr/runs/replay_eai_support_20261225/complete.json --vh-validation calibrated-reconstruction --vh-reconstruction $archive --vh-commands "$d/scripts13.json"
            if ($LASTEXITCODE) {throw "EAI $mode $variant failed"}
        }
        & $python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/vlabench-$mode.jsonl" --domain vlabench --profile safety-integrated --replacement-root test_regr/runs/replay_instrumented_vla_20261224/replacements --vlabench-instruments test_regr/runs/replay_chemical_interaction_20261225/instruments.json
        if ($LASTEXITCODE) {throw "VLABench $mode failed"}
    }
    & $python "$d/compare.py"
    if ($LASTEXITCODE) {throw 'Comparison failed'}
} finally {
    Pop-Location
}
