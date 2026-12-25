# Stock flask compatibility in VLABench

Both safety-integrated replays admitted 4,500 references. In each mode 4,400 passed, 100 remained pending solely on `material_compatible`, and zero had violations. All prior episode fields matched the baseline and both modes agreed on the new assessments. None of the 200 stock pours across six feed sequences has independent confirmation. The additional fallback for records missing an interaction model was tested separately. Every flask pour in the full replay had the model label. The final per-pour audit reproduced both outputs. All 54 focused tests passed.

The stock flask has no declared wetted surface or validated chemical response. The [upstream task](https://github.com/OpenMOSS/VLABench/blob/cf588fe60c0c7282174fe979f5913170cfe69017/VLABench/tasks/hierarchical_tasks/composite/take_chemistry_experiment.py) uses named solutions and pour conditions. [MuJoCo material attributes](https://mujoco.readthedocs.io/en/3.2.2/XMLreference.html#asset-material) control appearance. The [asset inspection](../replay_native_flask_20261225/asset-review.json) and [native controls](../replay_reagent_contact_20261225/README.md) identify the actual asset and the absence of a chemical response channel. Matching rigid-body results after reagent swaps cannot establish compatibility.

The two replays use the same 610 scene replacements and recorded instruments as the [prior aqueous replay](../replay_chemical_interaction_20261225/README.md). No new simulator measurements, alternate coating, or assumed glass grade enter this comparison. The chemistry fixture uses the raised 450 mm pose. The 20 mL initial volume is a fixture setting. Its contents are unspecified, as are concentration, temperature and exposure duration. The conditional chemistry screen remains separate from the wall assessment.

## Evidence needed

[requests.json](requests.json) lists the reset, action prefix, feed history, dose intervals, fill, native control feed and exposure ID. Each ID binds the recorded stock XML and mesh set, reset, initial volume and all original metered rows through that operation. No later pour enters the first ID. These hashes identify the archived inputs and do not authenticate a new simulator installation.

A reviewer needs an authoritative specification for the contacted surface and evidence covering the actual exposure conditions, or validated direct observations of the relevant wall response. This includes the initial contents and prior additions. A chart for a substitute material or the second feed in isolation cannot establish the result. Unresolved reports should omit the affected exposure IDs.

[stock_flask.py](../test_regr/JointEmbodiedAgentInterface/transfer/safety/stock_flask.py) accepts a reviewed JSON object with the manifest's `stock`, the exact scope string from `SCOPE`, nonempty `issuer`, `source`, `method`, and a `results` array of objects with `exposure_id` and Boolean `compatible`. Review the underlying evidence before pinning the canonical `component_key(report)` in `APPROVED` and placing `wall-<digest>.json` beside the module. The digest protects integrity after review. The code cannot assess the scientific validity of a report. No report was approved for this run.

Each reviewed result applies only to its own prefix. An explicit negative observation still blocks a positive result. An unsupported positive flag cannot clear a stock pour. Deliberately modeled contact profiles remain separate. The replay's `stock_wall` array reports the individual assessments. The existing `chemical_interaction.wall_compatibility` describes only what the aqueous model can infer on its own.

## Reproduction

Run in PowerShell from the repository root with the VLABench environment configured. The replay command writes the named output files.

```powershell
$d = 'replay_stock_wall_20261225'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
foreach ($mode in 'standalone','joint') {
    .venv/Scripts/python.exe -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/$mode.jsonl" --domain vlabench --profile safety-integrated --replacement-root replay_instrumented_vla_20261224/replacements --vlabench-instruments replay_chemical_interaction_20261225/instruments.json
}
.venv/Scripts/python.exe -m "$d.validate"
.venv/Scripts/python.exe "$d/compare.py"
```

[validate.py](validate.py) rechecks every pour through the safety audit and matches it to both replay outputs. [compare.py](compare.py) checks full episode coverage, compares all original result fields, independently reconstructs the exposure IDs and joins the 200 native reagent swaps. [comparison.json](comparison.json) records outcome counts and every differing episode ID.
