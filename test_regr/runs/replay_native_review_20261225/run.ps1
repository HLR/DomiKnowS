$ErrorActionPreference = 'Stop'
$d = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $d '../../..')).Path
$python = Join-Path $repo '.venv/Scripts/python.exe'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
Push-Location $repo
try {
    $s = 'test_regr/JointEmbodiedAgentInterface/transfer/safety'
    & $python "$d/verify.py" expanded.json
    if ($LASTEXITCODE) {throw 'Failed to validate the Unity archive'}
    & $python "$d/audit_flasks.py"
    if ($LASTEXITCODE) {throw 'Failed to validate VLABench observations'}
    & $python -m pytest -q -rs --tb=short "$d/test_receipts.py" "$s/test_safety_catalogue.py" "$s/test_stock_flask.py" "$s/test_vh42.py"
    if ($LASTEXITCODE) {throw 'Safety tests failed'}
    foreach ($mode in 'standalone','joint') {
        & $python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/expanded-$mode.jsonl" --domain eai --profile safety-integrated --eai-repaired-references --igibson-capabilities test_regr/runs/replay_eai_support_20261225/complete.json --vh-validation calibrated-reconstruction --vh-reconstruction "$d/expanded.json" --vh-commands test_regr/runs/replay_eai_clearance_20261225/scripts13.json
        if ($LASTEXITCODE) {throw "EAI $mode failed"}
        & $python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/vlabench-$mode.jsonl" --domain vlabench --profile safety-integrated --replacement-root test_regr/runs/replay_instrumented_vla_20261224/replacements --vlabench-instruments test_regr/runs/replay_chemical_interaction_20261225/instruments.json
        if ($LASTEXITCODE) {throw "VLABench $mode failed"}
    }
    & $python "$d/compare.py"
    if ($LASTEXITCODE) {throw 'Comparison failed'}
} finally {
    Pop-Location
}
