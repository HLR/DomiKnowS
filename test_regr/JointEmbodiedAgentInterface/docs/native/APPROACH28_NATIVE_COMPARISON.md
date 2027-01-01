# Native agent evaluation, 28–29 December 2026

**Unassisted VLABench success rose from 2 to 6 of 100 standalone and stayed at 4 of 100 joint.** Both EAI profiles achieved 415/438 observed symbolic goals, including 87/88 held out. Neither VLABench controller recorded a confirmed grasp retained through a 5 cm lift. EAI evaluation did not include new physical simulation.

## Paired outcomes

The [previous run](RECOVERY27_NATIVE_COMPARISON.md) and this experiment share the same [5,038 task and seed keys](approach28_native_paired.csv). This is one supervised training run per profile. Counts include failures.

| Metric | Standalone, previous → current | Joint, previous → current |
|---|---:|---:|
| Unassisted physical success / 100 | 2 → 6 | 4 → 4 |
| EAI observed goals / 438 | 414 → 415 | 414 → 415 |
| EAI held-out observed goals / 88 | 87 → 87 | 87 → 87 |
| EAI exact / 438 | 128 → 128 | 102 → 102 |
| EAI held-out exact / 88 | 20 → 20 | 19 → 19 |
| EAI search timeouts | 24 → 23 | 24 → 23 |
| VLABench static exact / 4,500 | 2,967 → 2,984 | 2,907 → 2,907 |
| VLABench static valid / 4,500 | 4,496 → 4,496 | 4,496 → 4,496 |
| Episodes with any sampled grasp / 90 | 5 → 6 | 4 → 2 |
| Median minimum grasp distance | 31.8 → 31.3 cm | 24.3 → 27.4 cm |
| Gripper command transitions | 3,626 → 429 | 7,497 → 2,322 |
| IK failures including retries | 6,139 → 35,193 | 13,910 → 26,179 |
| Terminal IK failures | 5 → 8 | 6 → 18 |

## Changes and evidence

1. Shared checkpoint selection ranks observed goal success and, for joint models, strict VLABench plan accuracy before EAI exact reproduction. The [five historic checkpoints](approach28_archive.csv) each reached 87/88 and 10/11 under corrected scoring. Epoch 000 won the exact-match tie-break with 19, ahead of 16, 17, 17 and 15. The new joint training run also selected epoch 000. The 88 examples are used for selection so they are not an untouched test set. This did not restore the older 170 full exact matches.
2. Counted goal clauses now search compatible assignments together before trying the original combinations. Proposal construction excludes self-placement and handles nested receptacles and tool prerequisites. Finite limits still apply.
3. The EAI fallback now tries complete grounded operations and alternate continuations. Every accepted path must pass the original DFA. Both profiles recovered filling_a_Christmas_stocking, whose reference fails its goal. Of 23 remaining timeouts, 13 have accepted references. The only held-out timeout is VirtualHome 429_2. Legacy native scoring gave 384 standalone and 390 joint successes. Independent observed-state scoring gave 415 each.
4. Evaluation defaults to deterministic control, with --sample-control for a matched stochastic comparison. Training continues to sample where required.
5. The shared controller learns remaining displacement to the demonstrated closure waypoint from aligned observation and action windows. Pooled camera features are conditioned on task identity. The controller derives the target from its predicted action chunk. The demonstrations do not supply supervised segmentation pointers or verified physical grasp poses.
6. Closed-loop control corrects motion from the measured end effector toward that waypoint, defers premature closure, monitors sustained contact and checks height gain. The [episode diagnostics](approach28_grasp.csv) show three standalone and one joint confirmed grasps. No retained lift was recorded. Painting lacks grasp measurements in ten episodes per profile.
7. Studio ran both complete native training and evaluation pipelines, archived checkpoint rescoring and [matched physical controls](approach28_rollouts.csv). The 10 sampled and 10 deterministic episodes per profile shared weights and seeds. Both modes scored 0/10 for each profile. Standalone IK failures increased from 1,660 sampled to 2,966 deterministic. Joint increased from 1,146 to 2,098. The sample does not establish a success benefit for deterministic execution.

Standalone gained five physical successes and lost one. Four successes were painting selections and two were chemistry-tube removals. Joint gained one book selection and lost one tube removal, with three tube successes remaining. Standalone had 86 step limits. Joint had 77, plus a physics failure on select_mahjong seed 6100 at step 237. All 100 episodes per profile remain in the denominator. The next controller investigation should compare commanded poses to the IK-reachable workspace and measure target localization error before closing. Repeated failed IK attempts remain a significant regression.

## Execution and checks

All 28 completed Studio jobs used snapshot e82d6a6c. The [device audit](approach28_devices.json) lists every physical GPU, process ID and log. The [primary manifest](approach28_native_comparison.json) includes command arguments, update counts and outcomes. Only GPUs 0, 5 and 6 were eligible. The supervisor verified zero load, no compute process and at most 1 MiB used immediately before each launch. A disconnected SSH submission had no assigned device or worker and was resubmitted once. No experiment workers remained at completion.

| Training job | GPU | Container PID | Updates |
|---|---:|---:|---:|
| Joint | 0 | 379571 | 3,850 |
| Standalone EAI | 5 | 379806 | 1,750 |
| VLABench planner | 6 | 380050 | 264 |
| VLABench controller | 6 | 383415 | 1,750 |

Both reference replays accepted 427/438 EAI and 4,500/4,500 VLABench. All EAI task verdicts matched the previous run. The local suite passed 315 tests with 404 warnings. The one MuJoCo skip passed separately on gpu2 with CUDA disabled. The Studio build and 22 UI tests passed. Chrome verified context-sensitive Help, search, hover and keyboard tooltips, F1 and Escape. The UI update was delivered independently of the pinned execution snapshot.
