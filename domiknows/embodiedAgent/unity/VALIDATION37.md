# Calibrated VirtualHome validation on gpu2, run vh37

## Acceptance and unresolved safety checks

Both EAI DFAs agreed on the decisions for all 438 references under both profiles. The benchmark accepted 427 references. The safety-integrated configuration selected 425, including all 207 VirtualHome references. The selected and accepted IDs match vh36. A selected plan can still have unknown safety checks.

| Selected plan and rule pairs pending | vh36 | vh37 |
| --- | ---: | ---: |
| VirtualHome transfer compatibility | 64 | 59 |
| VirtualHome fixture sweep clearance | 40 | 40 |
| VirtualHome power connection | 0 | 0 |
| VirtualHome total | 104 | 99 |
| Other EAI | 140 | 140 |
| EAI total | 244 | 239 |

69 VirtualHome plans still have at least one pending rule. The original-benchmark profile retains 305 pending VirtualHome pairs and 445 across selected EAI references. A rule stays pending until every relevant operation has evidence. The two operation audits matched on 457 distinct checks. There are 212 unknown operations. See operations.csv for the before and after decisions and remaining.csv for the first available finding on each unresolved operation.

Five transfer rules cleared on plans 1004_2, 152_2, 298_2, 609_2 and 703_2. Four more transfer operations passed across 772_1, 417_2 and 911_1, where other transfers still lack evidence. Sweep 837_2 cleared and 317_2 reopened. The 212 unknown operations include 88 with no qualifying trajectory, 39 with avatar clearance problems and 28 without verified earlier releases.

## Physical execution and evidence limits

All 207 full Unity scripts ran. 97 completed and 110 failed. The four newly completed scripts were 125_2, 173_1, 232_1 and 419_2. The earlier frozen batch had 93 completions. Among the 97 completions, 71 have no pending calibrated safety checks. Among the 110 unsuccessful scripts, 67 have no pending checks. The most frequent script failures were unsupported TYPE (33), unsupported POUR (19) and general execution failures (16).

The 231 supplementary jobs covered 26 grasp prefixes, 80 additional action prefixes, 87 isolated operations, 29 appliance probes and nine bounded prefixes. Four further side-approach experiments were evaluated separately. For cabinet 317_2 the fresh bounded prefix had a right-foot overlap in the avatar envelope, where the previous trace had 294 mm clearance. The new evaluation retains this uncertainty. It does not choose a previous trace just because it passed.

## Changes shared by both DFAs

1. Receiver-specific material lists cover additional dry surfaces, the sink basin, storage and rack configurations. A receiver must also pass geometry and release tests. Soap is not automatically suitable for a dishwasher or a laundry dispenser.
2. Approach checks separate terminal support from intervening obstacles. Multi-box payloads must have synchronized samples and invariant relative transforms. The clone tests nine combinations of modeled mass and friction, final support, bounds, drift and stability.
3. Freezer transfers use the measured hinge to test the extra 15 degrees from 50 to 65 in a PyBullet clone. Only the interior shelf named Collider 7 qualifies. A constant 0.269 mm horizontal seam between the two appliance door boxes is modeled within the existing 1 mm tolerance. The gate checks panel IDs, vertical normal and depth consistency within one micrometre. This assumption does not extend to an avatar, an external obstacle or a deepening contact.
4. Rack placements retain the previous release, restore the occupied body and check it against the next path. Plan 417_2 used two distinct slots. The placement data records waypoints, support identity and settled geometry.
5. The observer tests alternate navigation points. The held object and moving fixture are sampled on a common clock, and close static gaps trigger finer sampling. Side approaches still showed avatar conflicts on 1004_2, 850_1 and 856_1. The 532_1 side script did not complete. These trials did not replace the primary batch.
6. Additional sight rays and a navigation retry before deferred grasps recovered several scripts. A missing trajectory, unsuccessful grasp or absent actuator receipt cannot prove a successful action.

The calibrated profile measures modeled transfer compatibility. The alternate payload paths and hinge extensions do not establish native avatar reach, original asset properties or a successful end-to-end Unity action. No transfer result overrides a separate sweep check.

## Reproduction

The gpu2 stage is ~/experiments/eai_igibson_replay/vh37. The raw traces remain there. The primary observer was built before the optional VH_SIDE_APPROACH branch was added. That branch was enabled only for the separate side build. The evidence includes both build logs. Use the activated environment and a working copy of the stage to regenerate results.

```bash
bash rebuild_profiles.sh --v12
cp scripts13.json results.jsonl original-benchmark.json calibrated-reconstruction.json replay/
for mode in standalone joint; do
    bash replay.sh "$mode"
    bash run-audit.sh "$mode"
done
python -m domiknows.embodiedAgent.unity.compare_profiles replay --explicit
```

The calibrated profile digest is `a26eaf8064e73b486a85eb3feb0868238814a0385fc9d1701ee3b4abc322550d`. The regression suite passed 745 tests locally with seven skips. The gpu2 DFA container passed 57 tests with three skips. The activated physics environment passed 33 tests, including the three skipped PyBullet tests. Four local VLABench dependency skips were outside the EAI run.
