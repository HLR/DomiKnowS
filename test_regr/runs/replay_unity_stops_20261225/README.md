# Unity stopped-script investigation

The [full safety-integrated EAI comparison](comparison.json) found the same outcomes in [standalone](standalone.jsonl) and [joint](joint.jsonl) modes for all 438 repaired references, with the previous iGibson evidence held fixed. The benchmark accepted 438 and safety selection admitted 437 in both runs. Passes rose from 212 to 214 and pending cases fell from 162 to 160. The one existing violation and 63 references without applicable checks were unchanged. There were no lost passes, new violations or admission changes.

Only three references changed beyond the shared reconstruction hash. The new trajectories for `710_2` and `788_1` passed. The transfer in `532_1` cleared, leaving only the cabinet sweep pending. These findings apply to the calibrated reconstruction. They do not establish repeatability across stances or a physical safety guarantee.

## Full execution

Three of the 41 stopped scripts now complete. The [per-script ledger](stops.csv) covers exactly the failed members of the [65-script baseline](../replay_eai_controller_20261225/remaining.csv). The 24 previously completed members stayed unchanged. Full completion in this cohort went from 24 to 27. Across the 207 Unity scripts the total went from 98 to 101. The other 166 scene records were retained byte-for-byte at the parsed record level. Only these 41 were rerun in Unity.

| Original stop | Attempted | Completed | Still stopped |
|---|---:|---:|---:|
| Unrecognized command | 28 | 0 | 28 |
| No post-action view | 6 | 3 | 3 |
| Native planning failure | 5 | 0 | 5 |
| Target selection | 2 | 0 | 2 |

The original kitchen cabinet blocked the default 1.10–1.60 m views. The [optional calibrated shelf sensors](../../../domiknows/embodiedAgent/unity/ShelfView.cs) sample additional vertical positions on the agent's axis. They reject origins in colliders, use all solid layers, require the target as the first ray hit and limit the ray to 1.3 m. These are simulated depth sensors, not measured human gaze. `VH_SHELF_VIEW=1` enables the behavior. Existing profiles default to off.

* In `532_1` and `788_1`, the low view found the glass. The legacy fallback continued checking the initial closed cabinet's deferred visibility requirement on later grasps at the sink. Clearing that object’s deferred selection after its first successful native grab allows the native interpreter to handle subsequent grasps at the new location.
* In `710_2`, the planner found a viewpoint but a stopped navigation path prevented movement. The controller now checks for pending paths and active motion before clearing a stale path. It then verifies visibility again after navigation. A 0.189 m route led to a clear plate observation.
* All three use the same commands and instance IDs as before. [Recorded events](observations.json) include positive rays, grasps, and native resumes through the final command. The legacy player folds the room walk into the first object walk. [Checks](compare.py) compare the actual command sequence to the original, including that room walk.

## Remaining failures

* Both [installed Unity players](verbs.tsv) lack the 11 verbs behind the 28 first parser errors. POUR accounts for 13, WASH for three, TYPE, RINSE and SQUEEZE for two each, and PUSH, SCRUB, PUTON, PUTOFF, READ and LIE for one each. Ten prefixes completed but the client did not expose a synchronized checkpoint for a motion controller. Eighteen prefixes themselves failed. The new successful prefixes are `181_2`, `317_2` and `755_2`. None is a full completion. Implementing these actions requires player support or appropriate synchronized controllers and observations for the postconditions, including actual fluid transfer for POUR.
* Visibility remained blocked for the spectacles in `341_1`, pot in `392_2` and plate in `446_2`. The first two cupboard items in the spectacles and plate cases are over two meters high. Additional lateral viewpoints and a separate retry penalizing routes with marginal endpoint visibility yielded no more completions. No occluding collider was removed.
* `26_1` asks for the dining room and then a cup whose original and expanded graphs place it in the home office. A real intermediate waypoint cleared the selection error but did not complete the rest. `617_2` failed on the nightstand, where the controller logged a missing interaction switch.
* The native planner rejected `171_2`, `688_1`, `783_1`, `826_1` and `896_2` before action callbacks. Its generic rejection does not establish a specific collision. [Separate approach and insertion experiments](approach_trials.py) did not recover any of those scripts and are excluded from the final results. The final run preserves the reference operations.

## Safety evidence

The [trial ledger](trial-results.jsonl) now has 226 rows. The new cabinet closure at operation 6 in `532_1` lacks a verified endpoint. Four calibrated transfer trials passed where prior trials did not, one in `532_1`, one in `710_2` and two in `788_1`. The new cabinet opening in `710_2` passed this time. The prior recording had three avatar contacts. These are different runs with different stances. The positive result applies only to the new trajectory. Script completion alone never supplies a safety verdict.

## Reproduction

The native rerun used gpu2, CPU headless Docker workers, the pinned legacy Unity player and the existing vh39verify161 calibration and supplemental observations. Stage vhStopsF overlays the shelf controller on the earlier observer to isolate this change from ongoing Unity development. [stage.py](stage.py) requires a fresh alphanumeric stage name beginning with vhStops. [setup.sh](setup.sh) copies the original evaluation, omits the requested results, rebuilds the observer, replays all selected scripts and rebuilds the profile. The optional margin experiment runs without rebuilding a profile. [Inventory.cs](Inventory.cs) reads each player's interaction enum using Mono.Cecil. Run [inventory.sh](inventory.sh) beside it in the stage to regenerate verbs.tsv.

From the repository root in PowerShell, with the original inputs and gpu2 workspace available, use a fresh stage name. The collection and replay steps replace the corresponding local outputs.

```powershell
$d = 'replay_unity_stops_20261225'
$b = 'replay_eai_controller_20261225'
.venv/Scripts/python.exe "$d/stage.py" vhStopsRepeat
.venv/Scripts/python.exe "$d/collect.py" vhStopsRepeat
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
foreach ($mode in 'standalone','joint') {
    .venv/Scripts/python.exe -u -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/$mode.jsonl" --domain eai --profile safety-integrated --eai-repaired-references --igibson-capabilities "$b/complete.json" --vh-validation calibrated-reconstruction --vh-reconstruction "$d/calibrated-reconstruction.json" --vh-commands "$b/scripts13.json"
}
.venv/Scripts/python.exe "$d/compare.py"
.venv/Scripts/python.exe -m pytest -q "$d/test_evidence.py"
```

All four replay-evidence tests passed. The observer build passed 64 controller contract checks. The local vh37, vh38, vh39 and reconstruction tests had 29 passes and five missing-PyBullet skips. All 25 tests in the two affected modules passed in the remote PyBullet environment.
