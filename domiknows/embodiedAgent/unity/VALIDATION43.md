# Calibrated VirtualHome validation, vh43

The run uses the reconstructed Unity scene and measured controller traces on gpu2. A completed script, a DFA acceptance, a safety selection and a physical clearance result answer different questions. The counts below refer to the same 207 VirtualHome references in both EAI modes. Each plan and rule contributes at most one pending pair, even when multiple actions lack evidence.

## Results

Both standalone and joint accepted the same 427 of 438 EAI benchmark plans as vh42. Safety-integrated planning selected the same 425 references, including all 207 VirtualHome plans. The per-reference decisions were identical between modes under both validation profiles. The original-benchmark profile retains 305 pending VirtualHome pairs and 445 pending pairs across selected EAI references.

| Calibrated metric | vh42 | vh43 |
| --- | ---: | ---: |
| Completed full Unity scripts | 102 | 107 |
| VirtualHome plans with pending evidence | 56 | 51 |
| Pending transfer pairs | 50 | 46 |
| Pending sweep pairs | 20 | 15 |
| Pending power pairs | 0 | 0 |
| Pending VirtualHome pairs | 70 | 61 |
| Pending pairs across all selected EAI references | 210 | 201 |
| Verified operations of 457 | 305 | 316 |
| Unknown operations | 152 | 141 |

The calibrated profile digest is `4fdaa6d17b02528c243e51e37f8fa393363933dc5880862ad00a47ccbaacd050`.

## Changes to the calibrated profile

1. Derive rack and shelf requests from the original command sequence, observed containment and object IDs. Reposition a supported article only within its fixture, after a free-space query. Retain the reset graph and audit the physical transform separately. Use the dedicated historical OPEN recording for the cupboard calibration. This models a different physical layout.
2. Observe another 40 Unity frames within CLOSE. Continue to require a measured closed state, stopped motion, verified layout and clearance. Waiting alone cannot establish closure.
3. Bind a faucet PUSH to an ordered action receipt and require an independent PUTBACK window with the original subject and receiver. In 317_2, logical index 11 maps to native index 10. The reconstructed callback does not establish a general solution for unsupported Unity verbs.
4. Retry a failed visibility prefix with the central camera. Match key, prefix length and execution status, then replay the actual grasp. Enclose a second held mesh in a conservative swept hull. In a crowded dishwasher, try free lower rack positions for repeated plates. Retain commanded instance IDs.
5. Search alternative placements for up to three prior verified loads. Commit earlier slot changes only when all subsequent trials succeed. Preserve occupied volumes, reserved access, clearance checks and all nine settling trials.
6. Prefer matching garment meshes for washer loads. Measure the fit of four candidate octagonal baskets from largest to smallest. Require the measured support, eight walls, aperture containment and independent article identity. A proxy cannot establish detergent compatibility or substitute for a missing dispenser.

## Evidence and limits

Unity completed five more full scripts than vh42, with no lost completions. The gains were 317_2, 392_2, 446_2, 783_1 and 826_1. Of the 100 unsuccessful scripts, 77 stopped at parsing, 13 failed general execution, seven failed WALK, two failed WATCH and one lacked post-action visibility. A prefix can still support an earlier operation.

The operation ledger distinguishes 15 newly verified operations and four lost clearances. The resolved transfer pairs were 286_2, 317_2, 446_2 and 688_1. Sweep pairs cleared in 286_2, 417_2, 532_1, 688_1, 783_1, 826_1 and 911_1. The cupboard validator previously claimed CLOSE records even though it accepts only OPEN. Routing CLOSE through the fixture trial restored the 688_1 proof.

Two sweep pairs became pending. In 850_1, the door contacts the pants collider at indices 7, 10 and 12. In 954_2, the door contacts the shirt and pants colliders at 20. The closest distances are within a micrometre of zero. These rigid proxies fail the 1 mm clearance requirement and do not establish a real-world collision. The older napkin proxy would hide this contact. Restoring garment geometry did not certify the transfers. Existing occupants obstruct the trial baskets in 417_1 and 850_1. In 954_2, later loads depend on an unverified dress release.

The repeated-plate scripts now complete, but their grasp poses still intersect door or jamb geometry. At index 6 of 783_1, the simulated overlap with the door is 29.3 mm. At index 8 of 826_1, the fork overlaps the jamb by 10.8 mm. Both closing sweeps passed independently. The coordinated search made four attempts for 772_1 at index 13 and found no verified continuation. Its dependent releases remain pending. The oven in 392_2 still lacks verified access. These are results for the calibrated reconstruction only.

## Reproduction on gpu2

The activated replay root contains the staged run in `$R/vh43`. Worker option `--v17` selects this calibration. The original source benchmark data are unchanged. The run preserves replaced captures in `initial/` and stores separate replay batches in the neighboring vh43slots, vh43clothes, vh43pack and vh43center folders. The completed rack scripts supersede the corresponding auxiliary traces from the earlier fixture layout. The center-view recovery uses separate grip prefixes. Raw traces remain on gpu2.

```bash
source ~/experiments/eai_igibson_replay/activate.sh
cd "$R/vh43"
bash rebuild_profiles.sh --v17
cp scripts13.json results.jsonl original-benchmark.json calibrated-reconstruction.json replay/
for mode in standalone joint; do
    bash replay.sh "$mode"
    bash run-audit.sh "$mode"
done
python -m domiknows.embodiedAgent.unity.compare_profiles replay --explicit
python report43.py
```

## Regression results

The gpu2 physics suite passed 90 tests. The DFA container passed 107 and skipped 10. The focused Windows suite passed 24 and skipped one. The broad Windows suite passed 1,681, skipped 39 and failed two Stage 2 tests. The same failures were recorded previously in the clean b27df7b7 baseline. The tests are `test_observed_eai_ignores_task_name_reference_and_goal_override` and `test_verified_progress_distinguishes_wrong_instance_and_destination`. The suites overlap.

The final audit compared per-task decisions and the accepted and selected task IDs with vh42. The operation ledger matched across modes. Of 107 completed Unity scripts, 86 have no pending calibrated checks. Another 70 plans have no pending checks despite an unsuccessful full script. This is possible when the missing actions fall outside the checked operations or the evidence comes from validated prefixes. Of 141 unknown operations, 117 involve transfer compatibility and 24 involve sweep clearance.
