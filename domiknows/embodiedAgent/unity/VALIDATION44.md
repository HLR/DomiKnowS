# Calibrated VirtualHome validation, vh44

Unity completed the same 107 of 207 full scripts on gpu2. Of those, 87 had no outstanding calibrated checks and 20 still lacked evidence. Of the 100 unsuccessful scripts, 72 had no outstanding checks and 28 lacked evidence. Prefixes can verify individual actions even when a later command fails. These measurements apply to the reconstructed simulator only.

Standalone and joint EAI accepted the same 427 of 438 references, with 11 goal failures. Both selected the same 425 references after safety evaluation, including all 207 VirtualHome references. The accepted and selected sets match vh43 in both profiles. The original-benchmark profile retains 305 outstanding VirtualHome checks and 445 across selected EAI references.

| Calibrated measure | vh43 | vh44 |
| --- | ---: | ---: |
| Plans with pending VirtualHome evidence | 51 | 48 |
| Transfer compatibility | 46 | 43 |
| Fixture sweep clearance | 15 | 13 |
| Power connection | 0 | 0 |
| Pending VirtualHome plan and rule pairs | 61 | 56 |
| Pending pairs across selected EAI references | 201 | 196 |
| Verified operations of 457 | 316 | 332 |
| Unknown operations | 141 | 125 |

Both modes agreed on all 457 operation decisions. All 16 changes were gains. A plan and rule pair remains pending until every relevant operation has evidence. The calibrated profile SHA-256 is `ad2138bbbaeb85dea8df467a33691c8161938a2998d15dba1dcb9d3bceb8328b`.

## Measured changes

- Transfers cleared in 814_1 and 878_2 after matching the bottle placement in the cupboard opening and extraction recordings. All four freezer insertions in 837_2 passed nine settling trials each, clearing the third transfer pair.
- The washer sweeps cleared in 850_1 at indices 7, 10 and 12 and in 954_2 at index 20. Both plans still have outstanding transfers.
- Six further transfers passed within plans that remain pending. Alternate reaches cleared dishwasher releases in 201_1, 383_1, 826_1 and 856_1. A freezer insertion passed at 772_1 index 13, followed by an obstructed grasp at 17. A live predecessor recording supported the water pour at 1083_2 index 8. Indices start at zero.

The 105 remaining transfer operations include 33 dependent on earlier unverified releases, 17 missing grasp traces and 13 lacking dishwasher dispenser and detergent evidence. The 20 remaining sweep operations span five coffee plans without verified reservoir lids, two ambiguous mail plans, four plans without qualifying motion, one desk without an articulated drawer in the graph and one geometry overlap. The overlap requires investigation before classifying it as a violation. The operation ledger records one primary finding for each unknown.

## What changed

1. The cupboard controller uses the available shelf height and the article bounds to fit a supported bottle horizontally when necessary. It records the physical adjustment separately from the reset graph. The pour trial compares the opening and pickup transforms, the measured opening audit, and the extraction event for that bottle.
2. Dishwasher recovery records separate stance and wrist attempts. The alternate release must match the native command prefix, placement request, object, grasp event, action window, reset and audit. It must still pass the physical load test. Refinement searches for space around retained loads and future grasp volumes, including elevated routes inside the freezer.
3. Replays with earlier live actions can supply a subsequent native release or fixture motion only with ordered controller receipts and a separate recorded action window. Missing files leave the action unverified. A compacted marker cannot certify its predecessor.
4. Washer placement uses native insertion for recognized garments in a modeled openable washer. Physical load certification still requires the article, receiver, support, clearance and settling evidence. Appliance compartments can use a stationary, explicitly attached child with measured shapes. Loose contents do not supply a dispenser or filter basket.
5. The fixture evaluator checks measured linear drawer motion relative to a stable housing and distinguishes a reservoir lid from a coffee pot. A freezer close needs an earlier opening and measured movement. Ambiguous mail, missing mechanisms and unsupported geometry remain unknown.
6. Both EAI modes consume the shared calibrated reconstruction. Separate full, prefix, grasp and controller recordings preserve the source of each observation. The comparison checks the sets of accepted and selected references under both profiles and the status of each operation in both modes.

## Regression tests

The Windows safety directory passed 725 tests with 36 skips. The broader EAI, joint and transfer run passed 1,690 tests with 39 skips, one warning and two failures. Both failures also occurred in the prior clean baseline at b27df7b7 in `test_source_stage2.py`, in `test_observed_eai_ignores_task_name_reference_and_goal_override` and `test_verified_progress_distinguishes_wrong_instance_and_destination`. The final safety run includes the additional shelf pose test. On gpu2, the physics environment passed 100 tests and the DFA container passed 117 with 10 skips. The suites overlap.

## Reproduction on gpu2

The stage is `~/experiments/eai_igibson_replay/vh44`. The controller uses `worker.sh --v18` with the worker number before the flag. The supplementary jobs use `supplemental.sh` with the prior pending list for scheduling. Their measurements determine the result. Two washer scripts and 13 matching prefixes were recaptured with native garment insertion. The replaced recordings are archived in `initial/`. Raw controller traces stay on gpu2. Run the following in the populated stage to rebuild the measurements and compare decisions.

```bash
source ~/experiments/eai_igibson_replay/activate.sh
cd "$R/vh44"
bash rebuild_profiles.sh --v18
cp scripts13.json results.jsonl original-benchmark.json calibrated-reconstruction.json replay/
for mode in standalone joint; do
    bash replay.sh "$mode"
    bash run-audit.sh "$mode"
done
python -m domiknows.embodiedAgent.unity.compare_profiles replay --explicit
python report44.py
python detail44.py
```
