param([ValidateSet("eai","vlabench")]$domain)
Set-Location (Split-Path $PSScriptRoot)
$d="$PSScriptRoot/verified"
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES=''
$extra=if ($domain -eq 'eai') {"--eai-repaired-references --igibson-capabilities replay_eai_support_20261225/complete.json --vh-validation calibrated-reconstruction --vh-reconstruction replay_native_vh47_20261226/verified/final/calibrated-reconstruction.json --vh-commands replay_native_vh47_20261226/verified/vh47route/scripts13.json"} else {"--replacement-root replay_instrumented_vla_20261224/replacements --vlabench-instruments replay_chemical_interaction_20261225/instruments.json"}
foreach ($mode in 'standalone','joint') {
 $out="$d/final-$mode"
 (Start-Process .venv/Scripts/python -ArgumentList "-u -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode `"$out.jsonl`" --domain $domain --profile safety-integrated $extra" -WindowStyle Hidden -RedirectStandardOutput "$out.log" -RedirectStandardError "$out.err" -PassThru).Id
}









