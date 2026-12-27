# VLABench chemistry receiver contact

## Scope

All 100 archived chemistry resets use the same CommonContainer mesh at `obj/meshes/tube/flask/flask.xml`. None declares the wetted material. No material can be inferred from that mesh identifier, the target condition, an image, or task success. The prior 35 mL metered dose, 100 mL receiver, 20 mL initial fill, and measured stream paths are retained. The modeled receiver is external to the saved MuJoCo reset. The original snapshots, reference operations and measurements are unchanged.

The `original-*` replays use the previously captured instruments. The second pair of replays explicitly models the metered receiver with a PFA wetted surface at 20 °C under ideal aqueous single-feed exposure. Concentration categories are assumptions of that model. The simulator does not report concentrations, temperature or liner composition. No assertion is made about mixing, evolving temperature, gas, pressure, precipitation, toxicity, waste handling, residual contents or real-world experiment safety. A second pour is checked against the wall for its own feed. No chemical reaction is simulated.

## Independent evidence

* The [Trebor PFA/PTFE chart](https://treborintl.com/chemical-resistance-chart/) supplies the 20 °C ratings. Four feed identities have individual entries in the selected table. Six are classified as metallic salt solutions. The generator records the exact chart row and scope per reading.
* For the six class-based bindings, the separate audit identifies individual PFA ratings. [Darwin Microfluidics](https://darwin-microfluidics.com/knowledge/pfa-perfluoroalkoxy-chemical-resistance-chart/) lists sodium chloride, aqueous sodium carbonate, yellow potassium chromate, barium chloride and lead nitrate as resistant. [Parker Partek Bulletin 0002-T1, page 10](https://distranet.blob.core.windows.net/assets/parker/Literature%20and%20Reference%20Materials/Service%20%26%20maintenance%20manuals/TechBulletin.pdf#page=10) gives barium nitrate an A in the PFA column. These tables are general guidance. The audit cross-check is independent of task labels and does not change benchmark outcomes.
* `contact-evidence.csv` joins every operation to its feed, vessel, scene hash, prefix hash, source row and individual cross-check. The reference plan is opened only for retrospective identity and sequence checks in `verify.py`. The generator does not read plan files or use task conditions.
* The chart covers the modeled wall only. A stock flask with unknown material stays pending. Unknown feeds and other assets receive no rating. Existing verdicts cannot be overwritten. Incorrect hashes, scene swaps or altered contact records fail validation. A negative path clearance continues to block transfer.

## Reproduce from the repository root

Use the prior instrumented capture and its 610 replacements in both conditions. Use a separate output directory for a fresh run.

```powershell
$g = 'replay_instrumented_vla_20261224'
$d = 'replay_chemistry_20261224'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
.venv/Scripts/python.exe -m test_regr.JointEmbodiedAgentInterface.transfer.safety.receiver_contact $g "$d/instruments.json" --profile modeled-pfa-feed-contact-20C-v1
.venv/Scripts/python.exe "$d/verify.py"
foreach ($mode in 'standalone','joint') {
    .venv/Scripts/python.exe -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/original-$mode.jsonl" --domain vlabench --profile safety-integrated --replacement-root "$g/replacements" --vlabench-instruments "$g/instruments.json"
    .venv/Scripts/python.exe -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/$mode.jsonl" --domain vlabench --profile safety-integrated --replacement-root "$g/replacements" --vlabench-instruments "$d/instruments.json"
}
.venv/Scripts/python.exe "$d/compare.py"
```

