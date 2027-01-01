# Native run 34 on gpu2

Both profiles achieved 418/438 independent symbolic EAI goals and 88/88 validation goals. Unassisted VLABench success reached 4/100 standalone and 7/100 joint. Neither demonstrated retained lift. This is a single matched comparison with [run 33](NATIVE33_COMPARISON.md). Validation scores participate in model selection. No EAI physical outcomes are inferred from symbolic scoring.

## Results

All [5,038 paired keys](native34_native_paired.csv) match the previous run. Search and simulator failures remain in the denominator.

| Measure | Standalone previous → current | Joint previous → current |
|---|---:|---:|
| EAI observed goals / 438 | 417 → 418 | 417 → 418 |
| EAI validation goals / 88 | 88 → 88 | 88 → 88 |
| EAI exact / 438 | 72 → 151 | 99 → 99 |
| EAI validation exact / 88 | 16 → 18 | 18 → 17 |
| EAI failed searches | 21 → 20 | 21 → 20 |
| VLABench static valid / 4,500 | 4,496 → 4,500 | 4,496 → 4,496 |
| VLABench static exact / 4,500 | 2,825 → 2,826 | 2,985 → 2,979 |
| MuJoCo success / 100 | 4 → 4 | 6 → 7 |
| Failed IK attempts | 55,923 → 53,556 | 47,293 → 19,824 |
| Terminal IK failures | 0 → 8 | 0 → 12 |
| Median minimum grasp distance, 90 measured | 24.9 → 22.1 cm | 30.4 → 28.8 cm |
| Confirmed grasps, episodes | 2 → 1 | 0 → 0 |
| Retained lifts | 0 → 0 | 0 → 0 |

## Five changes and what the evidence supports

1. The shared controller learns closure direction and filters inconsistent visual and trajectory estimates. It retains a recent waypoint for up to three open chunks and aligns laterally before the final descent. Simulator keypoints remain evaluation data. Only one standalone and six joint episodes came within 5 cm of a measured grasp keypoint. Of 90 measured episodes each, 24 and 23 never issued a close command.
2. Measured waypoint progress now drives replanning and translation-first IK retries. All 20 terminal IK episodes ended during pick after consecutive rejected chunks. Their last executed steps were 2.2–4.6 cm from the forecast, beyond the 2 cm open-gripper threshold. Retry ordering can still fail when every candidate is unreachable. The logs do not establish which individual change caused the regression. Standalone mahjong 6096 also failed at step 82 with MuJoCo mjWARN_BADQACC. The other failures were 87 standalone and 81 joint timeouts.
3. The controller corrects lateral drift, slows on measured vertical slip and requires hand and object rise of 5 cm from acquisition over three samples before release. Only standalone mahjong 6099 confirmed contact at step 195 and lost it by step 199. The [200 simulator records](native34_control.csv) show five episodes with contact per profile. All successes were painting button presses or chemistry tubes leaving the rack. Joint gained painting seeds 7106 and 7111 and lost tube 3069. The task predicate for tubes requires only that the rack no longer contain the tube.
4. Goal-directed search now ranks residual assignments, prepares objects before placing them and recomputes missing facts after pending world effects. Only the original product DFA can certify a suffix. Both profiles recovered making_tea. Both still failed on 20 BEHAVIOR training tasks, including ten with accepted demonstrations and ten with reference goal conflicts. Independent scoring gives 418 successes per profile. Legacy scoring gives 394 and 391.
5. The shared objective now ranks up to three competing labels. After goal and validity checks, checkpoint selection combines 80% exact reproduction and 20% normalized edit similarity. Standalone validation exact counts were 14, 17, 11, 13 and 18. Both the old exact criterion and new combined criterion choose epoch 5 on these metrics. Selection alone cannot explain the gain. Of 79 net additional exact matches, 77 came from training rows. Joint selected epoch 000. Comparing corresponding checkpoint tensors against run 33 showed all 508 planner tensors and 29 of 447 controller tensors changed at every epoch. Joint training exact rose by one while validation exact fell by one. Repeated adjacent label pairs occurred in 41 joint plans, up from 34. See [first differences](native34_eai_changes.csv).

Static VLABench mismatches included 1,470 standalone and 1,337 joint plans with the right ordered skills and different arguments. Another 204 and 180 had different skills. Joint exhausted search on hammer_nail_and_hang_picture 45, 46, 68 and 78. Standalone generated valid, nonexact plans for those four.

## Verification and execution

The three interface suites passed 2,186 tests with eight environment-dependent skips and one PyTorch warning. The first run exposed a test assuming a single rival. The revised test checks the multi-rival loss, both gradients and the original single-rival result. Local standalone and joint logs (`test_regr/runs/native34/standalone.jsonl` and `joint.jsonl`) for reference replay each matched all 4,938 prior IDs and verdicts, including 427/438 EAI and 4,500/4,500 VLABench.

Chrome submitted the native jobs through Studio. Four prelaunch SSH transfers failed before any worker started. The same source archive was staged in the Studio cache and verified by SHA-256. The dedicated container lost NVML access mid-run and was restarted after active workers finished. All 21 executed jobs completed from one snapshot. The [GPU audit](native34_devices.json) shows only physical GPUs 0, 5 and 6, zero utilization and at most 1 MiB used at launch. All three were free at the final check. The [manifest](native34_native_comparison.json) lists all arguments, PIDs and logs.

| Completed training | Physical GPU | Container PID | Updates | Remote log |
|---|---:|---:|---:|---|
| Joint | 0 | 521599 | 3,850 | ~/.agent-studio/jobs/1b0900600e625aa182d560dbba6c0b6b/log |
| EAI | 5 | 522534 | 1,750 | ~/.agent-studio/jobs/58f795a56e7c52fd9478c878e04dee73/log |
| VLABench planner | 6 | 523671 | 264 | ~/.agent-studio/jobs/c63d205bb5615f3dbea7974c5b92a8b6/log |
| VLABench controller | 6 | 525479 | 1,750 | ~/.agent-studio/jobs/5b5dd94b9be359fc98edade457eab9bd/log |
