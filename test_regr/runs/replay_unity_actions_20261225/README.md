# Unity action recovery and EAI safety replay

## End-to-end results

The [joint replay](joint.jsonl) matched standalone on every reference after removing the mode label. The [comparison](comparison.json) found no lost passes, new violations or admission changes. Only `317_2` changed beyond the shared profile hash.

The [standalone replay](standalone.jsonl) accepted 438 of 438 repaired EAI references and admitted 437 after safety selection. The [baseline](../replay_unity_stops_20261225/standalone.jsonl) and updated run each had 214 safety passes, 160 pending, one existing violation and 63 without applicable checks. Pending references can be admitted.

The [trial ledger](trial-results.jsonl) grew from 226 to 229 entries. Three new transfer trials became available. The cup-to-sink transfer passed in `317_2`, leaving only the cabinet sweep pending. The pot-to-oven transfer in `1083_2` and the plate-to-rack transfer in `961_1` did not pass. All five recovered scripts still require safety evidence. The other missing checks are material compatibility and fit for `1083_2`, `746_1`, `961_1` and `392_2`, plus the freezer sweep for `392_2`.

## Unity execution

The [per-script ledger](actions.csv) covers all 38 unsuccessful scripts left by the [previous investigation](../replay_unity_stops_20261225/README.md). Five completed. That raises completion in the original 65-script cohort from 27 to 32 and across the 207 Unity scripts from 101 to 106. The other 169 stored results are unchanged. Only the 38 were rerun in Unity.

| Original stop | Completed | Selection | Planner | Visibility | Contact |
|---|---:|---:|---:|---:|---:|
| Parser rejected a command | 4 | 14 | 6 | 3 | 1 |
| Other | 1 | 2 | 5 | 2 | 0 |

All 28 parser errors cleared in the extended player. The stock parser's vocabulary is unchanged. The native planner still examines the whole native sequence before it runs any callbacks. Of the 24 remaining cases in this group, 23 stopped before any live tool started. For `397_1`, soap was placed on the held plate and the scrub tool could not establish contact. Neither rinse nor wipe ran. Selection failures across the 38 include five sinks and three water targets. The planner provides no specific cause in 11 cases. A timeout retry on `341_1` established that the cabinet obscures the spectacles.

| Script | Verified completion in the reconstruction |
|---|---|
| 1083_2 | Vegetable wash and a simulated 5 mL transfer to the pot, with a clear path, ten gravity parcels and balanced volume |
| 317_2 | Contact, modeled 5 mm press and retraction on faucet 232 |
| 392_2 | Clear side view of the cooking pot after a measured 4 cm pull of the food item |
| 746_1 | Native approach followed by simulated washing of the drinking glass |
| 961_1 | Modeled 1 mL squeeze, approach to the plate, three contact strokes and a rinse with drainage |

## Evidence limits

The [controller](../../../domiknows/embodiedAgent/unity/LiveActions.cs) runs inside Unity on fixed updates. It uses object IDs from the reconstructed plan, including existing proxies. The [binding code](../../../domiknows/embodiedAgent/unity/live_actions.py) retains an ordered obligation for every extended action. Missing, duplicate, reordered and failed endpoints invalidate completion. The [comparison](compare.py) checks raw endpoint values, command identities and final native resume markers against the [recorded observations](observations.json).

These are diagnostic tools. The liquid inventory, cleaning state, press and squeeze are local fixture models. Their scalar outputs do not establish persistent changes to stock Unity objects, physical flow, real cleanliness or safety. A press does not prove a faucet changed state. The rig cannot attest to keyboard input, wearable attachment, lying down or sleep. It rejects those operations if reached. A gaze check can only show visual alignment. There is no claim of general support for all verbs.

A side sensor requires a collision-free boom and the first solid ray hit on the correct object. The motion audit excludes callbacks shared with tools. Later native placements with shifted indices must reproduce the plan, preserve the original command and object IDs, and have a separate completed frame window and resume marker. The faucet script met those conditions. The dish rack was represented by a paper tray and did not match the original placement command. Its placement remains unverified.

## Reproduction

The [local tests](tests.log) recorded 66 passes and seven skips because PyBullet was unavailable locally. The separate remote trial process used PyBullet in direct mode. [retry.sh](retry.sh) and [windows.sh](windows.sh) document incremental reruns on the private pinned stage. The final replay uses the resulting profile, including the verified cup transfer.

The archived run used the pinned `vhStopsF` scene inputs on gpu2. [Stage provenance](stages.json) records the last full attempt per script across D, E, F, G and I, including failures. [Assembly](assemble.sh) combines these results and keeps the separate diagnostic prefixes from D. [Build logs](build.log) include the observer hashes. The side view was introduced in E and the final contact probe was retested on all five scripts that reached the tool controller in I. The historical stages are not one identical binary.

For a fresh run from the repository root with the same private simulator installation, use a unique stage name with `.venv/Scripts/python.exe replay_unity_actions_20261225/stage.py vhActionsNew` and then `.venv/Scripts/python.exe replay_unity_actions_20261225/collect.py vhActionsNew`. Running [run.ps1](run.ps1) uses the local archived reconstruction and reruns both EAI modes. The comparison holds the prior iGibson capability file and repaired references fixed to isolate Unity changes. Concurrent changes to other simulation profiles are outside this comparison.

