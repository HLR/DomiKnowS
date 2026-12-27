param([ValidateSet("eai","vlabench")]$domain)
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$d="$PSScriptRoot/verified"
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES=''
$extra=if ($domain -eq 'eai') {"--eai-repaired-references --igibson-capabilities test_regr/runs/replay_eai_support_20261225/complete.json --vh-validation calibrated-reconstruction --vh-reconstruction test_regr/runs/replay_native_vh47_20261226/verified/final/calibrated-reconstruction.json --vh-commands test_regr/runs/replay_native_vh47_20261226/verified/vh47route/scripts13.json"} else {"--replacement-root test_regr/runs/replay_instrumented_vla_20261224/replacements --vlabench-instruments test_regr/runs/replay_chemical_interaction_20261225/instruments.json"}
foreach ($mode in 'standalone','joint') {
 $out="$d/final-$mode"
 (Start-Process (Join-Path $repo ".venv/Scripts/python.exe") -WorkingDirectory $repo -ArgumentList "-u -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode `"$out.jsonl`" --domain $domain --profile safety-integrated $extra" -WindowStyle Hidden -RedirectStandardOutput "$out.log" -RedirectStandardError "$out.err" -PassThru).Id
}









