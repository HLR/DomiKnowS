# Native recovery experiment, 27–28 December 2026

**Unassisted MuJoCo success was 2/100 standalone and 4/100 joint.** All six successes involved removing chemistry tubes. Each recorded zero grasp contacts, so these results do not demonstrate sustained grasping. The benchmark can reward moving the tube out of its rack. Each profile achieved 87/88 held-out symbolic EAI goals. EAI physical execution was outside this evaluation.

## Paired results

The arrows compare the [previous run](../../../../domiknows/embodiedAgent/agent_studio/PROGRESS26_NATIVE_COMPARISON.md) with the new run using the same 5,038 [identifiers and seeds](recovery27_native_paired.csv). The 350 EAI training examples are reported separately from the 88 held out. The observed scorer evaluates predictions against task goals independently of reference actions.

| Measure | Standalone | Joint |
|---|---:|---:|
| Unassisted success / 100 | 3 → 2 | 3 → 4 |
| Held-out EAI observed goals / 88 | 87 → 87 | 87 → 87 |
| Held-out EAI legacy native goals / 88 | 85 → 82 | 84 → 82 |
| Held-out EAI exact / 88 | 20 → 20 | 17 → 19 |
| EAI training exact / 350 | 106 → 108 | 153 → 83 |
| Full EAI observed goals / 438 | 406 → 414 | 406 → 414 |
| Full EAI exact / 438 | 126 → 128 | 170 → 102 |
| Search timeouts / 438 | 32 → 24 | 32 → 24 |
| Plans with adjacent repeated action blocks | 41 → 33 | 39 → 45 |
| Plans with blocks repeated at least three times | 15 → 0 | 25 → 1 |
| Plans with identical consecutive actions | 16 → 20 | 6 → 18 |
| VLABench static exact / 4,500 | 2,801 → 2,967 | 2,698 → 2,907 |
| VLABench static valid / 4,500 | 4,496 → 4,496 | 4,496 → 4,496 |

## Seven changes and their limits

1. The shared EAI completion guide proposes floor placements using the available placement action and keeps the original goal for verification.
2. Counted placements try one destination per object first. Negative containment can propose opening a receiver and moving contents to a surface. The original monitor checks all counts and predicates.
3. Independent existential variables receive distinct bindings. Pour proposals rank liquid sources and goal receivers, then propagate both bound arguments. Contradictory grounded effects reject the affected branch.
4. A bounded interleaved probe tries alternative first actions before the existing reachability search. Every proposed completion requires DFA verification. The 10,000-state limit still yields unknown feasibility.
5. The decoder checks repeated token blocks and tracks consecutive steps without shorter verified suffixes. A verified fallback can itself contain repetitions. Repetition counts above compare complete action and argument tuples in generated plans, 406 previously and 414 now.
6. Both VLABench profiles share a progress window with a cooldown, local progress reset and bounded approach adjustments after repeated stalls. Immediate IK recovery remains active.
7. Unassisted picking counts actual closure commands and requires sustained measured contact before advancing. The simulator ran without execution assistance. A previous-recovery option supports matched controls.

Both profiles recovered cleaning_freezer, laying_tile_floors, packing_adult_s_bags, polishing_silver, moving_boxes_to_storage, setting_mousetraps, packing_lunches and bringing_in_wood. Neither lost a prior observed success. Of 24 remaining timeouts, 13 have accepted references and 11 fail the benchmark goal replay. Only VirtualHome 429_2 is held out. The [earlier audit](FAILURE_AUDIT27.md) describes the missing scene evidence there.

Joint exact reproduction lost 79 prior matches and gained 11. The net decline came from training examples. The native selector chose epoch_000 after five epochs, versus epoch_003 previously. Checkpoint choice and decoding both changed, so the comparison cannot isolate their effects. Static VLABench mismatches included 1,329 standalone and 1,409 joint argument errors, 200 and 180 skill errors and four timeouts each.

## Physical controls

The [episode table](recovery27_rollouts.csv) includes ten previous-recovery controls per profile, one matching seed per family with identical weights. These are separate from the main 100. A stagnation request can coincide with the end of a control chunk.

| Ten matched scenes | Standalone previous → new | Joint previous → new |
|---|---:|---:|
| Stagnation requests | 3,101 → 205 | 3,303 → 191 |
| Planning cycles | 3,295 → 1,078 | 3,463 → 1,234 |
| IK failures including retries | 2,233 → 489 | 3,866 → 1,204 |
| Success | 0 → 0 | 0 → 0 |

All 200 primary episodes were valid. Standalone had 93 step limits and five terminal IK failures. Joint had 90 and six. Only 5/90 and 4/90 measured episodes registered grasp contact. Ten painting episodes per profile lacked grasp counts. The remaining priority is target approach, contact acquisition and retention. The small control sample gives no evidence of improved success.

## Reproduction and verification

Studio launched full supervised training and native inference through Chrome on gpu2, using a Python virtual environment. The [job manifest](recovery27_native_comparison.json) records arguments, snapshots, physical GPUs, PIDs and remote log paths. The [device audit](recovery27_devices.json) covers all 21 primary jobs and both controls. Each verified zero utilization, no compute process and at most 4 MiB driver memory before launch. GPU 1 was excluded. After releasing 3, 4 and then 2, the remaining jobs used only 0, 5 and 6. Interrupted shards were rerun and counted once.

| Training | Physical GPU | Container PID | Optimizer updates |
|---|---:|---:|---:|
| Joint | 0 | 111996 | 3,850 |
| EAI | 2 | 113404 | 1,750 |
| VLABench planner | 3 | 113662 | 264 |
| VLABench controller | 4 | 114303 | 1,750 |

The initial snapshot was 85757d8. Snapshot d64ff1d corrected software EGL device selection after three startup failures. Snapshot a4d72de corrected five held-out pour goals during training. Training and its internal checkpoint selection used the initial decoder. Final standalone held-out inference and joint inference used the correction. No training-split EAI goal contained POUR. The superseded held-out results, failed launches and interrupted attempts are excluded. This is one run per profile.

The final regression suite passed 244 tests locally with 286 warnings. The single local skip, posture-regularized IK, passed separately in the gpu2 container with CUDA disabled. Both final reference replays accepted 427/438 EAI and 4,500/4,500 VLABench. All EAI task verdicts matched the previous run.
