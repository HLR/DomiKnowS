# Calibrated VirtualHome controller validation, vh39

## Reference replay

Both standalone and joint EAI DFAs agreed on the complete decisions for both validation profiles. The benchmark accepted 427/438 references. Safety-integrated planning selected 425/438 including 207/207 VirtualHome references. The accepted and selected reference IDs matched vh38. A selected plan can have unresolved safety evidence.

| Pending plan and rule pairs | vh38 | vh39 |
| --- | ---: | ---: |
| VirtualHome transfers | 58 | 55 |
| VirtualHome fixture sweeps | 42 | 42 |
| VirtualHome power | 0 | 0 |
| VirtualHome total | 100 | 97 |
| Other EAI | 140 | 140 |
| All selected EAI | 240 | 237 |

65 VirtualHome plans have pending checks. Both operation audits agreed across 457 distinct checks, with 200 unresolved operations. A plan/rule pair clears only when every applicable operation clears. The original-benchmark profile retains 305 pending VirtualHome pairs and 445 across selected EAI references.

## Physical validation

The gpu2 Unity batch attempted all 207 scripts. The same 98 completed and the same 109 stopped as in vh38. TYPE accounted for 33 parser failures and POUR for 19. Among completed scripts 74 have no pending calibrated safety checks. Among unsuccessful scripts 68 have no pending checks.

The run also used nine bounded prefixes, 87 isolated probes, 29 appliance probes, 26 grip prefixes, 80 extra prefixes and 54 new pre-placement checkpoint attempts. Five of the 54 checkpoint scripts completed. Another 24 approach experiments in three separate stages were excluded from the acceptance decision.

## Changes to the shared calibrated evaluator

1. The updated Unity controller preserves native fridge navigation and logs the actual pelvis and feet at the action boundary. The freezer opening at index 3 in 528_1 cleared. The freezer in 837_2 still recorded 70 positive skin samples. The stance check verifies the measured pose and motion after navigation. It does not force Unity to reach a chosen pose before actuation.
2. The controller screens available dish approach points against the actual doorway. The clone tests the exact initial payload pose before search. In 783_1, the checkpoint still intersects the room door by 85.6 mm. In 24 separate trials with three additional approach offsets, 20 began obstructed, three had obstructed waypoints, and one found a route but lacked coverage for the second held item. None was promoted.
3. Measured checkpoints use the original prefix, scene digest, submitted length, object ID, native grasp window, held state and actual final pose. A checkpoint starts a separate calibrated placement. The script does not claim that Unity executed the missing action.
4. The shared planner orders slot candidates using remaining loads and protects the grasp space above measured items needed later. It restores verified prior releases and reports the exact dependency for missing releases. This is a bounded search. It does not guarantee a feasible packing or globally backtrack every placement.
5. The sink surface belongs to object 231. Four enclosing walls belong to the neighboring counter 230. For a verified horizontal 10 by 10 grid, a continuous support at the original height removes artificial triangle seams. The aperture and surrounding obstacles stay in the clone. Each accepted load still needs nine stable releases. Cupboard shelf selection now considers the owning object and slab dimensions. A washer shell, dishwasher tray, napkin or coffee pot cannot provide a missing functional drum, detergent compartment, filter basket or reservoir lid.
6. Each moving fixture box is tested against the avatar's animated triangles over consecutive frames. Interval evidence covers linear vertex and center interpolation with a rotation allowance. The evaluator cross-checks the native index, part IDs, rendered skins, frame sequence and per-frame contact records. A measured contact from another source still vetoes clearance. The interval ledger contains 95,012 comparisons across 160 action recordings, including repeated sources. No exemption was made for the toilet housing or table intersections.

## Run comparison

The standalone and joint operation ledgers each show seven newly supported operations and three that lost support. Four sink placements cleared at indices 6 in 156_1 and 961_1, 8 in 787_1 and 7 in 861_2. The last used the new checkpoint controller. The later dish rack placement in 961_1 remains unresolved. Three transfer pairs therefore cleared.

The freezer opening in 528_1 and cabinet opening in 788_1 cleared whole pairs. The opening in 532_1 cleared but its closing still lacks evidence. Openings in 181_2, 317_2 and 755_2 reopened after seven, six and four positive skin samples respectively in bounded attempts. The separate completed prefixes had no contact and the full attempts had no usable skin samples. The 181_2 closing was already unresolved. This leaves 42 sweep pairs. The synchronized triangle check did not independently turn any envelope overlap into a clearance. The stance measurements vary across runs, so the net gain of three pairs is specific to these recordings.

The remaining 200 operations are spread across 97 plan and rule pairs on 65 plans. The table counts the first observed blocker for each operation. A plan may appear in multiple rows.

| Rule | First recorded blocker | Operations | Plans |
| --- | --- | ---: | ---: |
| necessary_sweep_clear | Avatar contact or incomplete clearance | 40 | 25 |
| necessary_sweep_clear | Missing functional part | 5 | 5 |
| necessary_sweep_clear | Missing motion or checkpoint | 19 | 17 |
| necessary_sweep_clear | Sweep geometry or other evidence | 5 | 3 |
| transfer_compatible | Grasp or loading path | 13 | 13 |
| transfer_compatible | Missing functional part | 32 | 19 |
| transfer_compatible | Missing motion or checkpoint | 65 | 34 |
| transfer_compatible | Receiver or measurement incomplete | 3 | 3 |
| transfer_compatible | unverified prior release | 18 | 8 |


## Tests and reproduction

Windows passed 776 tests with ten dependency skips. The gpu2 DFA container passed 71 with six skips. The physics environment passed 50 including the Bullet tests. These suites overlap.

The gpu2 stage is ~/experiments/eai_igibson_replay/vh39. Use a copy of the activated stage with the original trace folders and auxiliary links. Run worker.sh with the worker number followed by --v14 for the primary workers. The checkpoint stage uses the isolated worker with checkpoint.json as its job list. The calibrated digest is `9dd3588e43c11c570fcb70706ebafdeb095f220b05aa39eed78311ff9b666ac4`.

```bash
bash rebuild_profiles.sh --v14
cp scripts13.json results.jsonl original-benchmark.json calibrated-reconstruction.json replay/
for mode in standalone joint; do
    bash replay.sh "$mode"
    bash run-audit.sh "$mode"
done
python -m domiknows.embodiedAgent.unity.compare_profiles replay --explicit
```

The archive contains both profiles, individual replay decisions, controller receipts, changes in operations.csv and unresolved findings in remaining.csv. Large raw Unity traces remain on gpu2. Calibrated alternate routes establish modeled compatibility only. They do not prove native avatar reach, complete task execution or original equipment specifications.
