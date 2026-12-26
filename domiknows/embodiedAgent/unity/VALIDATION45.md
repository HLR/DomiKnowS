# Calibrated VirtualHome validation, vh45

Unity completed 108 of 207 full scripts on gpu2, one more than vh44. Only 341_1 changed from unsuccessful to completed. The other 99 scripts were unsuccessful. No infrastructure failure was counted as a simulator outcome. A prefix can verify a specific operation even when another step prevents completion.

Both EAI DFAs accepted the same 427 of 438 references and selected the same 425 after safety evaluation, including all 207 VirtualHome references. The accepted and selected sets matched vh44 in each profile. The original-benchmark profile retains 305 outstanding VirtualHome checks and 445 across selected EAI references. The calibrated counts apply only to the reconstructed simulator.

| Calibrated measure | vh44 | vh45 |
| --- | ---: | ---: |
| VirtualHome plans with outstanding evidence | 48 | 45 |
| Transfer compatibility | 43 | 40 |
| Fixture sweep clearance | 13 | 13 |
| Power connection | 0 | 0 |
| Pending VirtualHome plan and rule pairs | 56 | 53 |
| Pending pairs across selected EAI references | 196 | 193 |
| Verified operations of 457 | 332 | 337 |
| Unknown operations | 125 | 120 |

Both modes agreed on all 457 operations. Five transfers gained evidence and none lost it. The calibrated profile SHA-256 is `b6aff3872728f86341380924a19976bc86d9d9ac3e88a1dea7e1eed8e4a87fdd`.

## Measured changes

| Plan | Index | Operation | Effect on the plan |
| --- | ---: | --- | --- |
| 429_2 | 8 | Dish soap into sink | Cleared transfer compatibility after a separate grasp retry |
| 488_2 | 8 | Water into cup | Cleared transfer compatibility |
| 750_2 | 7 | Water into both hands | Cleared transfer compatibility |
| 383_1 | 9 | Plate into dishwasher | Detergent dispensing remains unverified |
| 850_1 | 6 | Pants into washer | Retained garment 2008 in the stack. Detergent dispensing remains unverified |

An initial reanalysis of 429_2 picked an obstructed native prefix over a successful alternate grasp. The final evaluation allows the alternate when the commands and indices through the grasp agree and all remaining binding checks pass. The original prefix and alternate retain distinct trace hashes. The revised pass reused the same Unity recordings and reran physical trials and both DFA evaluations.

Each placement passed nine settling tests. Both pours recorded 295 samples with capture. Of the 108 completed scripts, 87 had no pending checks and 21 still lacked evidence. Of the 99 unsuccessful scripts, 75 had no pending checks and 24 needed evidence.

The remaining 120 operations comprise 100 transfers and 20 sweeps. Transfer blockers include 33 unverified prior releases, 13 missing dishwasher dispenser and detergent qualifications, 12 missing grasp traces and 11 missing qualifying trajectories. Nine sweeps lack qualifying trajectories and five address the coffee pot instead of a reservoir lid. These counts describe the first reported obstacle per operation. Clearing it can expose additional requirements.

## What changed

1. **Sink access.** When Unity supplies no waypoints, the controller tests up to 128 bearings and distances for visible, navigable approaches. A separate oblique grasp can retry a blocked sink placement only when the article, commands, scene state and recorded grasp match.
2. **Cleaning products.** Record the real controller target, available mesh and material identifiers and the endpoint of a metered release. Both plate trials, 397_1 and 594_2, failed to find a clear route. A material name cannot certify a detergent grade, and a bottle placement cannot establish dosing.
3. **Laundry.** Preserve the garment identities and dimensions during the reset. The calibrated model tests an insert over the measured stack with clearance, support and settling checks. This is a modeled support, not a feature verified in the original machine.
4. **Crowded receivers.** Generate candidate release centers from gaps between occupied or reserved volumes, then run the ordinary motion and settling tests. Freezer placement requires a unique matching grasp even when the recorded native verb differs.
5. **Controller continuity.** Retry blocked operations with ordered action receipts. Only navigation can intervene between qualifying actions. Unverified prior releases, missing native controls and stationary objects cannot establish a successful sweep.
6. **Fixture geometry.** Compare the moving lid and fixed housing triangles in the recorded toilet opening for 323_2. The meshes intersected in 18 of 52 sampled poses. This rules out a bounding-box-only explanation for that recording. It does not establish a real-world collision.

## Reproduction and limits

The gpu2 stage is `~/experiments/eai_igibson_replay/vh45`. The stage retains the primary controller build, the separate recordings in vh45detail, vh45textiles and vh45meter, and the final compiled controller. The archive records build hashes and supplementary source differences. The full batch used the primary build. The 29 detail, 24 textile and two metering trials were separate prefixes, never substituted for full-script outcomes. The supplementary job sets match `record_details.sh`.

With the recorded inputs present and the replay environment activated, use `bash pipeline45.sh` followed by `python report45.py` from the stage root. This rebuilds both profiles and runs the standalone and joint evaluations. `operations.csv` uses zero-based script indices and compares each operation with vh44. `remaining.csv` lists individual unresolved operations, which can share a plan and rule. Simulator recordings and large geometry files remain on gpu2.

## Regression results

- gpu2 physics tests passed 116 cases. DFA tests passed 133 with 10 skipped.
- Windows safety tests passed 741 with 36 skipped. The broader run preceded the final prefix regression test and had 1,706 passes, 39 skips, one warning and two failures.
- Both failures also reproduced on baseline b27df7b7 in `test_source_stage2.py`, in `test_observed_eai_ignores_task_name_reference_and_goal_override` and `test_verified_progress_distinguishes_wrong_instance_and_destination`. The archive contains the baseline and current logs.
