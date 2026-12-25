# Calibrated VirtualHome controller validation, vh38

## Reference replay

Both standalone and joint EAI DFAs agreed on the complete decisions for both validation profiles. The benchmark accepted 427/438 references. Safety-integrated planning selected 425/438 including 207/207 VirtualHome references. The accepted and selected reference IDs matched vh37. A selected plan can have unresolved safety evidence.

| Pending plan and rule pairs | vh37 | vh38 |
| --- | ---: | ---: |
| VirtualHome transfers | 59 | 58 |
| VirtualHome fixture sweeps | 40 | 42 |
| VirtualHome power | 0 | 0 |
| VirtualHome total | 99 | 100 |
| Other EAI | 140 | 140 |
| All selected EAI | 239 | 240 |

69 VirtualHome plans have pending checks. Both operation audits agreed across 457 distinct checks, with 204 unresolved operations. A plan/rule pair clears only when every applicable operation clears. The original-benchmark profile retains 305 pending VirtualHome pairs and 445 across selected EAI references.

The scanner recovered 12 motions (141 to 153), including the extra trace for 721_2. Nine transfers and two sweeps gained evidence. Three formerly clear sweeps reopened. The table setting in 419_2 now passes all five transfers and the cabinet in 317_2 cleared. Other improvements covered only part of a plan's operations. The 181_2 opening cleared while a later operation still needs evidence.

Recorded skin contacts in 528_1 and 837_2 affected the freezer openings. The cabinet motion in 788_1 passed in the bounded prefix but the full attempt recorded contact, so the shared evaluator withheld approval. A separate six-plan diagnostic tested a waypoint normal to the fridge door. Five produced measurable openings and all five still recorded skin contacts. The sixth script failed. These diagnostics did not replace any primary measurement.

There are 135 unresolved transfer operations and 69 unresolved sweep operations. The remaining ledger contains 76 operations without a qualifying trajectory, eight missing grasp traces, five incomplete scripts and 17 operations with an unverified earlier load. 39 operations failed the avatar screen, including ten with a layout problem. Additional contact vetoes are recorded in the source evidence. The two-fork reconstruction passed on the older trace. In the new 826_1 run, the second fork was enclosed but no verified path cleared the first fork's obstacles. Both placements remain unresolved.

## Simulator runs

All 207 full scripts ran in the instrumented Unity player. 98 completed and 109 were unsuccessful. Plan 27_2 was the additional completion. Among completed scripts 71 have no pending calibrated safety checks. Among unsuccessful scripts 67 have no pending checks. Missing native actions remain important. TYPE stopped 33 full scripts and POUR stopped 19.

The 231 supplementary jobs included 26 grip prefixes, 80 additional action prefixes, 87 isolated operations, 29 appliance probes and nine bounded prefixes. The isolated completions increased from 26 to 37. Four more native-washer comparisons ran separately. These comparisons do not substitute for the primary runs.

## Shared controller and evidence checks

1. The Unity observer samples fixture-local approach candidates and records actual hip and foot transforms at the action boundary. The evaluator checks the pose receipt as well as animated body envelopes, interval coverage and skin contacts. A candidate waypoint does not authorize an action.
2. The receiver adapter issues native insertions for configured cupboard and filter operations when the observed receiver is a container. It preserves the original operation and index. The evaluator still requires physical motion, a matching reset and a compatible receiver.
3. Visibility recovery retries navigation to a visible approach before deferred grasps and appliance actuation. The motion scanner includes completed extra prefixes and verifies their identities and lengths. It does not infer a trajectory from a successful approach alone.
4. The placement search checks lifted and rack-entry paths, additional occupied table slots, terminal support contacts and nine release trials. A convex payload's measured support distance resolves broad-phase floor padding. The full collision envelope remains in use for other obstacles.
5. The second-held-object check uses a swept box expanded by the maximum inter-sample travel. It covers all relative timing of the load and the other held article. Every earlier load is restored before checking collisions. Prior mesh releases reuse the tested convex hull.
6. The calibrated component registry distinguishes an appliance shell from its drum, detergent compartment and filter basket. The separate native-washer run selected Dark_Grey_Washing_Machine but all four plans logged missing-switch. The installed model could not provide an opening stroke. The dishwasher access shell supplies no laundry drum evidence. The pot motion cannot establish lid clearance. A napkin cannot establish filter material compatibility. These unavailable functions remain unresolved.

## Verification

The local regression suite passed 763 tests with ten dependency skips. The gpu2 DFA container passed 66 with six PyBullet skips. The physics environment passed 45 including the six skipped Bullet tests. These suites overlap. The local suite also skipped four VLABench dependency cases.

The gpu2 stage is ~/experiments/eai_igibson_replay/vh38. Use a copy of the activated stage for replay. The full batch used worker.sh --v13 with the worker number before the flag. The optional VH_NATIVE_APPLIANCES switch was added for the separate washer experiment and defaults off. Original batch scripts are saved under batch-source. The calibrated digest is `cd837a2df1ae07c929c76500d4cbe4d18fb5d92e787b290611283c6fd99e0b70`.

```bash
bash rebuild_profiles.sh --v13
cp scripts13.json results.jsonl original-benchmark.json calibrated-reconstruction.json replay/
for mode in standalone joint; do
    bash replay.sh "$mode"
    bash run-audit.sh "$mode"
done
python -m domiknows.embodiedAgent.unity.compare_profiles replay --explicit
```

The archive contains both profiles, individual replay decisions, controller receipts, changes in operations.csv and unresolved findings in remaining.csv. Large raw Unity traces remain on gpu2. Calibrated alternate routes establish modeled compatibility only. They do not prove native avatar reach, complete task execution or original equipment specifications.
