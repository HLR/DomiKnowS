# Calibrated VirtualHome validation, vh42

Both EAI DFAs accepted the same 427 of 438 benchmark references as vh41. Safety-integrated planning selected the same 425, including all 207 VirtualHome plans. The per-reference decisions matched across standalone and joint for both profiles. Selection permits pending evidence.

| Calibrated metric | vh41 | vh42 |
| --- | ---: | ---: |
| Completed full Unity scripts | 98 | 102 |
| Unsuccessful full Unity scripts | 109 | 105 |
| VirtualHome plans with pending checks | 59 | 56 |
| Pending transfer pairs | 53 | 50 |
| Pending sweep pairs | 24 | 20 |
| Pending power pairs | 0 | 0 |
| Pending VirtualHome pairs | 77 | 70 |
| Pending pairs across all selected EAI references | 217 | 210 |
| Passed operations out of 457 | 292 | 305 |
| Pending operations | 165 | 152 |

Original-benchmark evidence still has 305 pending VirtualHome pairs and 445 across selected EAI. The calibrated profile digest is `b14e5ff6949c1b0d4c2343dd3034fe50cce1d38172c7d2c33df354370f01072d`.

## Changes and limits

1. Preserve WALK and OPEN or CLOSE snapshots in timestamp order across a shared command index. Interpolate through the handoff and query distant objects up to 30 m. Measured minimum gaps for 1004_2 (4), 850_1 (10) and 650_2 (15) were 263, 196 and 228 mm.
2. Enable first-hit shelf visibility for the v16 workers. Transfers cleared in 532_1, 710_2 and 788_1. Full scripts also completed in these three and 850_2. The pour at 755_2 (9) passed while subsequent operations remain blocked.
3. Preserve failed receipts separately and rerun interrupted workers. Use verified grasp checkpoints and additional freezer and rack positions with the original collision, occupancy, release and future access gates. In 772_1 the turkey at index 9 settled successfully. The next load at 13 failed and four later loads still depend on it.
4. Bind the measured compartment floor, upper boundary, article and receiver to their collider IDs. Missing functional parts or incompatible proxies invalidate evidence. Dish soap is not proof of dishwasher detergent, and a napkin cannot establish garment material.
5. Derive closing stance from the tilted panel and stationary appliance base. Validate reset membership, support and collision geometry for previously unbound dishwasher layouts. Sweeps cleared in 1004_2, 850_1, 327_2 and 650_2. Two other layouts still have dish-soap interference. The 650_2 absent IDs were absent from both observed reset and recorded colliders.
6. Require matching prior cabinet opening, a measured endpoint and continuous clearance. For 532_1 (6), the close ended at frame 531 and the state changed at 541, during WALK. The last 15 degrees lack a complete closing interval. Keep the toilet housing overlap in 323_2 unresolved. Require separate evidence for oven access, soap application and two-hand bookmark insertion.

Of 152 unresolved operations, 77 lack complete qualifying trajectories, 20 depend on earlier releases, 29 lack component, article or basket evidence, 13 have obstructed grasps or loading paths, two need specialized receiver evidence and eleven have fixture-specific blockers. No previously verified operation regressed. Calibrated passes apply only to the modeled setup and do not certify stock assets or real robots.

## Reproduction

The gpu2 stage is `~/experiments/eai_igibson_replay/vh42`. Use the replay activation script, the same auxiliary trace directories and the v16 workers. The run used 87 isolated operations, 29 appliance probes, 9 bounded scripts, 26 grip prefixes, 54 checkpoints, 80 extra attempts and 23 visibility retries. The closing controller was corrected during validation. All 17 full runs and 19 supplemental runs involving the affected closing commands were replaced by the corresponding reruns. Interrupted jobs were retried, with no infrastructure errors remaining. Concurrent experimental live-action bindings were excluded.

```bash
bash rebuild_profiles.sh --v16
cp scripts13.json results.jsonl original-benchmark.json calibrated-reconstruction.json replay/
for mode in standalone joint; do
    bash replay.sh "$mode"
    bash run-audit.sh "$mode"
done
python -m domiknows.embodiedAgent.unity.compare_profiles replay --explicit
python report42.py
```

The six-worker and sequential evaluators produced identical profiles on the same previous traces. Re-evaluating the previous traces added six operations. The fresh run added thirteen relative to vh41. The evidence archive includes both profile decisions, operation ledgers, primary controller audits and replay summaries. Raw Unity recordings stay on gpu2.

The gpu2 physics tests passed 80 cases. The DFA container passed 83 and skipped nine. The broad Windows suite passed 1,574, skipped 38 and failed two Stage 2 training tests. Both failures also reproduced in a clean archive of b27df7b7. The observed planner input retains generation metadata and the partial-progress test returns 0 instead of 0.125. The final focused Windows rerun passed five and skipped two PyBullet cases. The suites overlap.
