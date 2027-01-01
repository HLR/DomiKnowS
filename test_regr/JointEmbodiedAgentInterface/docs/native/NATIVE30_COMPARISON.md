# Native planner and controller evaluation, 29–30 December 2026

Both profiles achieved 415/438 EAI symbolic goals, including 87/88 on the validation split. Unassisted VLABench physical success fell from 6 to 4 of 100 standalone and rose from 4 to 6 joint. Neither policy demonstrated sustained retention. These are single-run results. The 88 EAI and 11 VLABench validation examples were used in model selection. No new EAI physical simulation was performed.

## Matched outcomes

All [5,038 task and seed keys](native30_native_paired.csv) matched the [previous run](APPROACH28_NATIVE_COMPARISON.md). Counts include search failures.

| Measure | Standalone previous → current | Joint previous → current |
|---|---:|---:|
| EAI independently scored goal / 438 | 415 → 415 | 415 → 415 |
| EAI observed validation goals / 88 | 87 → 87 | 87 → 87 |
| EAI exact / 438 | 128 → 155 | 102 → 99 |
| EAI validation exact / 88 | 20 → 15 | 19 → 18 |
| EAI search failures | 23 → 23 | 23 → 23 |
| VLABench static exact / 4,500 | 2,984 → 2,822 | 2,907 → 2,985 |
| VLABench static valid / 4,500 | 4,496 → 4,496 | 4,496 → 4,496 |
| Unassisted MuJoCo success / 100 | 6 → 4 | 4 → 6 |
| Failed IK attempts | 35,193 → 32,656 | 26,179 → 13,872 |
| Terminal IK failures | 8 → 29 | 18 → 38 |
| Median minimum keypoint distance / 90 observed | 31.3 → 24.6 cm | 27.4 → 30.4 cm |
| Episodes with confirmed grasp | 3 → 3 | 1 → 2 |
| Recorded retained lifts | 0 → 0 | 0 → 0 |

## Seven changes and limits

1. Shared planner ranking emphasizes hard decisions. Joint updates use the existing DFA label sets for feasible competitors when the DFA objective runs. All 508 named planner tensor storage comparisons differed from the previous run at each of five matching epochs. The comparison cannot separate initialization effects from gradient changes.
2. Validation selection incorporates validity, observed goals and plan reproduction. Standalone VLABench evaluates and saves the best planner across epochs with a shared optimizer. All three epochs tied at 10/11 strict and 11/11 valid. Joint selected epoch 000. The standalone EAI gain came from training rows, with 140/350 exact versus 108 previously. Joint had 81/350 versus 83. Legacy EAI scores were 393 and 389. The table uses independent observed-state evaluation.
3. Grounded repair preserves navigation and variable argument counts, consults successor facts and holdings and proposes thawing, release, tool preparation and access operations. All candidates still require full DFA verification. The same 23 IDs failed for both profiles. Thirteen have accepted references. The search remains bounded and depends on a nonempty proposal to start repairs.
4. The IK retry sequence remembers rejected start and target poses locally. It skipped 4,827 standalone and 4,756 joint attempts. The reduction in failed attempts coincided with more early terminations. An exhausted retry list can now end a chunk sooner. These observations do not isolate causality.
5. The controller learns a separate relative closure waypoint from image, task and state features, supervised by demonstrated closing transitions. It blends that estimate with the forecast when closure is predicted. This is a proxy for object location. Simulator coordinates are reserved for measurement.
6. Execution interrupts the action chunk on skill changes, applies an initial five-command lift and maintains closure during transport until a release command or detected loss. All three standalone and two joint confirmed grasps recorded losses.
7. Height uses a pre-motion baseline. Retention requires three consecutive contact samples at least 5 cm higher. The previous metric used a single sample and had a transport blind spot. The [grasp measurements](native30_grasp.csv) cover 200 episodes. Bounded traces preserve the latest requested and achieved poses, position errors and IK rejections in the remote episode logs. All physical successes were tube removals or painting presses.

## Execution and validation

The [Studio manifest](native30_native_comparison.json) lists 21 completed Chrome GUI jobs on snapshot fe15a17508. The [device audit](native30_devices.json) records each log, GPU and container PID. GPU 0 ran joint training (696307, 3,850 updates), GPU 5 ran standalone EAI (696542, 1,750), and GPU 6 ran standalone planning (696787, 264) and controller training (700077, 1,750). All launches checked for zero utilization, no compute process and at most 1 MiB used in the recorded checks. GPUs 1–4 were excluded. NVML stopped responding inside the dedicated container. Once the active jobs completed, restarting the idle container restored scheduling. A later SSH interruption recovered and all results were collected. GPUs 0, 5 and 6 were free at the final check.

The local regression runs passed 240, 23 and 368 tests. The main run emitted 386 warnings and skipped one MuJoCo test. That test passed on gpu2 with CUDA disabled and one warning. Both reference replays accepted 427/438 EAI and 4,500/4,500 VLABench with the same verdict for every identifier as before.
