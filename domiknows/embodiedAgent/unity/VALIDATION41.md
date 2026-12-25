# Calibrated VirtualHome controller validation, vh41

## Reference replay

Both standalone and joint EAI DFAs agreed on the complete decisions for both validation profiles. The benchmark accepted 427/438 references. Safety-integrated planning selected 425/438 including 207/207 VirtualHome references. The accepted and selected reference IDs matched vh39. A selected plan can have unresolved safety evidence.

| Pending plan and rule pairs | vh39 | vh41 |
| --- | ---: | ---: |
| VirtualHome transfers | 55 | 53 |
| VirtualHome fixture sweeps | 42 | 24 |
| VirtualHome power | 0 | 0 |
| VirtualHome total | 97 | 77 |
| Other EAI | 140 | 140 |
| All selected EAI | 237 | 217 |

59 VirtualHome plans have pending checks. Both operation audits agreed across 457 distinct checks, with 165 unresolved operations. A plan/rule pair clears only when every applicable operation clears. The original-benchmark profile retains 305 pending VirtualHome pairs and 445 across selected EAI references.

## Unity validation

The same 98 of 207 full scripts finished and the same 109 stopped. Of the unsuccessful scripts, 33 failed parsing TYPE and 19 failed parsing POUR. The shorter runs comprised 87 isolated probes, 29 appliance probes, 9 bounded scripts, 26 grip prefixes, 80 extra prefixes, 54 checkpoints and 30 visibility retries. These 315 attempts supplement the full scripts.

The controller recorded 135 stand-off adjustments across 103 audit files. Some native actions invoke multiple movement callbacks. None of these adjustments supplies an approval on its own. Across all eligible sources, 37 operations previously showed skin contact. Two still show contact, 327_2 at index 10 and 650_2 at index 12. All 37 retained measured samples.

## What changed

Both audits show 35 operations gaining evidence, 33 sweeps and two transfers. No previously verified operation reopened. A plan with several operations under one rule must clear them all. The net change is 20 fewer unresolved plan and rule pairs, 18 sweeps and two transfers. The operation count fell from 200 to 165.

The retry at 181_2 index 9 supplied a verified held-water checkpoint and the metered transfer passed. In 746_1 at index 6, the upright bottle passed all 27 modeled releases. This result is conditional on the sealed virtual bottle model and does not establish a real bottle's seal or fill level. Both directions cleared at the corrected mounts in 27_2 and 417_1. The native prefix receipts supported the dishwasher openings in 783_1 and 826_1. Their later closings still lack evidence.

There are 129 pending transfer operations on 53 plans and 36 pending sweep operations on 24 plans. Some plans occur in both groups. Remaining issues include incomplete native prefixes, blocked grasps and earlier placements, missing functional assets and uncertain material identity. Replanning the earlier freezer slot for 772_1 did not yield a verified alternate sequence. The proposed basket for 417_1 interfered with the existing scene. No two-hand or basket trial was used to clear a new transfer.

In 850_1 at index 10 the door cleared the avatar but intersected the held item. In 323_2 the lid still overlaps its housing. Two non-kitchen dishwasher resets (417_2 and 911_1) lack a verified mount, and 650_2 recorded missing fixture contents. The evidence concerns only this run. Repeated attempts can differ in realized stance.

## Scope of the six changes

1. Failed visibility and object selection prefixes can retry the same task from reset with denser NavMesh viewpoint search. Retry evidence requires matching task, submitted length, state, prefix and object identity. The two recovered prefixes were 181_2 at 9 and 392_2 at 10. The latter ends before a closed oven and cannot establish pot compatibility.
2. Before native door opening the avatar can move along the panel normal while keeping its orientation. The controller checks reach and path availability and logs the actual pelvis change. Final clearance still depends on the replayed motion. This does not certify every navigation step.
3. A second held item at a calibrated checkpoint needs its own native grasp receipt and stable measurements. A locked gripper is modeled with 100 mm extra padding throughout the route. The load search can revisit the latest slot, exclude previously tried positions and recompute both releases. It commits only a jointly valid pair. Search is bounded to three alternatives.
4. The skin test refines potentially overlapping intervals into 256 subintervals with relative vertex travel and fixture rotation allowances. The evaluator checks the same frame and part inventory, continuous static clearance and any independently moving article. Recorded contact still blocks clearance.
5. The virtual sealed bottle model tests three center-of-mass heights across nine mass and friction combinations. A protruding upright bottle is a placement, never a dispensing assay. A removable octagonal laundry loading basket is checked against the measured lower tray and all existing obstacles. Its loading model cannot establish washer operation. Missing articles, detergent compartments, filter baskets and reservoir lids remain evidence gaps.
6. The calibrated kitchen mount applies to the whole washer access shell and contained objects at the pinned location. Native dishwasher approach prefixes require one-to-one command and ID verification and an observed mount. The toilet housing still lacks independently measured hinge and stop geometry. No self-contact exemption was introduced.

## Reproduction and limits

The primary data are in ~/experiments/eai_igibson_replay/vh41 on gpu2. The earlier vh40 pilot was retired after finding a stopped path and missing washer layout. Only vh41 measurements contributed to this comparison. The retry stage is vh41retry. The optional concurrent ShelfView workspace changes were not part of this Unity build. The calibrated profile digest is `381fd06be7a9a7ac107b9267657f40b89ec3e684e8666e27dbb60a14be00ee0c`.

The Windows suite passed 786 tests with 11 dependency skips. The gpu2 DFA container passed 78 with seven skips. The physics environment passed 58 including the PyBullet cases. The suites overlap. The replay logs also contain an existing Python escape-sequence warning in the DFA core.

Use an activated copy of the stage including its auxiliary trace links and package directories. Primary workers use worker.sh with the worker number followed by --v15. The recovery script retry_views.sh consumes the completed grip and checkpoint attempts before rebuilding.

```bash
bash rebuild_profiles.sh --v15
cp scripts13.json results.jsonl original-benchmark.json calibrated-reconstruction.json replay/
for mode in standalone joint; do
    bash replay.sh "$mode"
    bash run-audit.sh "$mode"
done
python -m domiknows.embodiedAgent.unity.compare_profiles replay --explicit
```

The archive contains both profiles, individual replay decisions, controller receipts, changes in operations.csv and unresolved findings in remaining.csv. Large raw Unity traces remain on gpu2. Calibrated alternate routes establish modeled compatibility only. They do not prove native avatar reach, complete task execution or original equipment specifications.
