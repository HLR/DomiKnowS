# Native reagent contact and VLABench replay

## Conclusion

The stock simulator cannot measure the missing chemical compatibility property. Its solution mesh moves with the rigid tube. A contact between that mesh and the flask is not a liquid sample, and changing the reagent label does not change the measured dynamics. The replay keeps material compatibility unknown. No receiver material has been assigned.

## Native measurements

* The [ChemistryTube implementation](https://github.com/OpenMOSS/VLABench/blob/cf588fe60c0c7282174fe979f5913170cfe69017/VLABench/tasks/components/specific_entities/mul_texture_entities.py#L24-L66) stores the solution identity and applies its color. The [tube MJCF](https://huggingface.co/datasets/lerobot/vlabench-assets/blob/08d7a4479a55c8fbb89ac0fd6fcf06e53d65b4a4/obj/meshes/tube/tube/tube.xml) has visual and collision geometry for the solution on the same body. It has no separate fluid state. The collision geometry has no material assignment. The XML's default visual label does not identify a chemical sample.
* With MuJoCo 3.2.2 in the native VLABench container on gpu2, the isolated coupled model was compiled from the original tube and flask. The flask XML and all 81 mesh hashes matched the previous audit. Tube asset hashes and the installed source digest are in `paired.json`. The two-object model has no sensors or plugins. Neither the full task nor this model reports corrosion, surface degradation, permeability, or other chemical response.
* `full_scene.py` recreated all 100 resets using the original simulator seeds. Every digest of components and room matched. The scratch poses reproduce the recorded source site locations at the original 155 mm fixture height. All 200 inversions intersected the receiver. Across pours, the deepest negative contact distance in each pose corresponded to 26.85–31.75 mm of penetration. The nominal metering fixture used a virtual rim and excluded the receiver from its stream clearance check. Its earlier clear-path result therefore does not certify physical tube clearance. These are imposed test poses, not collisions observed in a robot trajectory.
* The 450 mm control height used in the prior overhead test gave zero tube contacts in all 200 static full-scene tests. This height tests separation, not robot reach, liquid transport, or an executable trajectory.
* `controlled.py` reset MuJoCo state before every comparison, held the pose fixed, and swapped each feed identity for one with a different color. At both heights all 200 paired comparisons gave identical contact pairs, contact distances, closest solution geometry distances and accelerations. Repeating the capture reproduced the records. The exploratory run in `contacts.json` reused solver state across evaluations. Its exact acceleration comparisons are superseded by `paired.json`.
* The original rigid tracer hit flask_collision_21 for all 100 poses at each height. Those 100 trials per height are shared by the two pours per scene. No stock tracer measured a chemical property. The new measurements are joined to the replay by scene digest, episode, operation and prefix. They are diagnostic and supply no new material verdict.
* The operation-level audit in `operations.json` distinguishes the two unknown pour checks from the two positive tube-to-table transfers in each scene. The episode-level evidence field aggregates different operations.

## Interpretation

These are safety-integrated reference-plan replays with the original 610 replacements, existing metered-flow assumptions and stock receiver probe. Keeping the replay inputs unchanged makes the comparison reproducible. The ordinary replay does not have a new tube-collision rule. Report the fixture overlap separately from replay violations. No PFA or other material profile was applied. A verified empirical assessment of the actual wetted surface and relevant fluids could support a verdict without a material name. The stock collision engine cannot supply that assessment.

## Reproduction

Run in PowerShell from the repository root. Remote capture scripts use the existing gpu2 VLABench container. Local validation can use the archived measurements without remote access.

```powershell
$d = 'replay_reagent_contact_20261225'
$g = 'replay_instrumented_vla_20261224'
$c = 'replay_native_contact_20261225'
.venv/Scripts/python.exe "$d/paired.py"
.venv/Scripts/python.exe "$d/full_capture.py" > "$d/full.log"
.venv/Scripts/python.exe -m "$d.operation_audit"
.venv/Scripts/python.exe "$d/verify.py"
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
foreach ($mode in 'standalone','joint') {
    .venv/Scripts/python.exe -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/$mode.jsonl" --domain vlabench --profile safety-integrated --replacement-root "$g/replacements" --vlabench-instruments "$g/instruments.json" --receiver-probe "$c/measurements.json" --receiver-variant stock
}
.venv/Scripts/python.exe "$d/compare.py"
```

