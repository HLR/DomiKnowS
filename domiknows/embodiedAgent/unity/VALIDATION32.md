# VirtualHome validation on gpu2, run vh32

All four cupboard openings completed in isolated replays. Both door boxes had bounded external clearance for represented static geometry, no avatar interval candidates and no sampled avatar triangle intersections in 272 box and skin comparisons per operation. These results concern the reconstructed reset only. The missing objects have no verified original bounds. A room relation alone supplies no bound on an object's extent.

| Plan | Measured travel (degrees) | Missing from isolated reset |
| --- | ---: | --- |
| 171_2 | 32.94 | Tray and steak. The revised retry kept the pot and cup in cupboard 229. |
| 878_2 | 32.35 | Scarf and filter. Their assigned rooms were at least 1.93 and 2.75 m from sampled door bounds respectively. |
| 814_1 | 32.35 | 13 objects including egg, mail and ice cream. |
| 446_2 | 32.35 | 13 objects including bandages and a coffee filter inside the cupboard. |

## Physical evidence limits

142 pending plan and rule pairs span 96 plans and 264 operation indices. No pair gained sufficient evidence to change its decision. No sampled contact was promoted to a confirmed violation.

* 53 sweep checks cover 85 operations. We measured 55 motions across 42 plans. In 34 operations across 24 plans, at least one sampled avatar skin triangle intersected a moving box collider. These comprised 21 dishwasher, 10 freezer and 3 kitchen cabinet operations. In 856_1 the full trace recorded 9 opening and 2 closing intersections by sample, with 7 and 2 in the appliance retry. Counts include repeated frames. A box can extend beyond visible geometry. Distinguishing controller clipping from physical contact requires original collision shapes and poses, complete obstacle coverage and continuous motion bounds. The other 21 sampled operations had no observed intersections. Thirty lacked a measured motion.
* 77 transfer checks cover 167 operations. We measured 61 motions across 28 plans. The live collider audit found payload and receiver records in 91 trace and operation combinations for 68 distinct operations, including all 61 measured transfers. All 93 payload and 1,870 receiver binding entries lacked an explicit shared physics material and attached mass. The default sliding experiment measures the engine response only. We lack per-asset material or load ratings and verified fit for each original pair. Another 106 operations lacked measured motion.
* 12 power checks require cord requirements and connection state. The scene mappings substitute table lamps for 11 floor lamps and a remote control for one outlet. Nine extra lamp switches executed. None establishes the original electrical connection.

## Replay and regression

All 207 full scenes expanded. 87 full scripts completed. The 120 unsuccessful scripts comprise 86 parse failures, 17 impossible scripts, 11 walk selection failures, 2 watch selection failures and 4 unavailable visibility observations. The same full scripts completed as in vh30. Supplemental completions were 19/87 isolated, 29/29 appliance, 9/9 bounded and 9/80 extra. Supplemental attempts do not count as full script completions.

Standalone and joint decisions matched for every reference in both baseline and audited runs. Each accepted 427/438 under benchmark semantics and selected 425/438 under the integrated safety policy. All 207 VirtualHome references were selected. The audited profile leaves 282 pending pairs across 181 selected EAI references including 142 VirtualHome pairs. Baseline without the reconstruction had 445 pending pairs across 292 selected references. Audited selection, pending rules, violations and benchmark outcomes were unchanged from vh30.

The Windows regression suite passed 615 tests with four VLABench dependency skips. The gpu2 build passed 64 controller contract checks. The Unity player ran headless on CPU.

## Evidence files

The gpu2 run directory is ~/experiments/eai_igibson_replay/vh32. The worker's --v8 option selects this run. Raw traces are under batch/virtualhome with extra linked to vh32aux. The validation directory contains plans.csv, checks.csv, operations.csv, probes.json, transfer.jsonl, attempts.jsonl, coverage.jsonl, angles.jsonl, profile.json, replay decisions and logs. Operation indices start at zero. Contact counts in operations.csv sum all sources. A zero without samples is unobserved. See probes.json for per-source counts and reset fingerprints.

From the run directory, regenerate the material inventory with `python transfer_inventory.py batch/virtualhome validation/probes.json` and reconcile decisions with `python reconcile.py validation validation/prior.csv`. The shared profile digest is `3d8971cf84f8fb610dad792085c721d54b9725eaeab3af345fbd3502eae23543`.
