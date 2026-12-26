# Native GPU rerun, 25–26 December 2026

Joint VLABench completed 5 of 100 unassisted MuJoCo episodes, up from 2. Standalone completed the same two as before. Both EAI profiles achieved 87 of 88 observed held-out goals but reproduced only one demonstration. EAI was evaluated symbolically. These results do not establish physical EAI execution success.

## Paired results

Each cell shows the [previous run](FULL_NATIVE_COMPARISON.md) followed by this run. [Paired CSV](revised_native_paired.csv) covers the same 5,038 keys in both runs and both profiles. [Manifest](revised_native_comparison.json) includes full job IDs, CLI arguments, source hashes, GPU indices, container PIDs, logs, per-task metrics and excluded-by-search IDs.

| Metric | Standalone | Joint |
|---|---:|---:|
| MuJoCo success / 100 | 2 → 2 | 2 → 5 |
| VLABench exact / 4,500 | 1,417 → 2,867 | 2,724 → 2,716 |
| VLABench valid / 4,500 | 4,496 → 4,496 | 4,496 → 4,496 |
| EAI held-out observed SimpleTL / 88 | 64 → 87 | 64 → 87 |
| EAI held-out legacy native / 88 | 63 → 82 | 62 → 81 |
| EAI held-out exact / 88 | 23 → 1 | 22 → 1 |
| EAI all observed / 438 | 204 → 390 | 206 → 390 |
| EAI all legacy native / 438 | 199 → 335 | 202 → 334 |
| EAI all exact / 438 | 46 → 15 | 62 → 15 |

## Four changes and their limits

1. **EAI search.** The shared completion guide proposes goal-directed action sequences from public scene facts and goal alternatives. It checks continuations against the bound DFA. Both modes hit the 10,000-expansion limit on the same 48 examples, down from 234 standalone and 232 joint. Of these, 47 are BEHAVIOR training rows. The remaining VirtualHome example 429_2 lacks a suitable observed graspable dish. The DFA accepts 37 of the 48 reference sequences. A search limit gives no proof of infeasibility.
2. **EAI repetition and stopping.** Deterministic decoding favors verified shorter completions, allows bounded model-selected approach actions and stops at accepted EOS. Adjacent repeated two-label blocks fell from 11 standalone and 9 joint plans to one each. This also cuts demonstrated navigation. Across the 87 generated held-out cases, standalone emitted 532 non-EOS labels and joint 528 against 1,268 demonstrated. On 124_1 the joint plan walks to the office and sits, omitting the demonstrated walk to and search for the couch. Some VirtualHome outputs use a hand-specific grasp in place of grab. A symbolic pass can therefore conceal execution problems. The independent observed scorer replayed saved plans against initial conditions and SimpleTL goals, admitting all 390 returned plans in each mode. The legacy scorer disagreed on 55 standalone and 56 joint outputs. All 88 held-out examples are VirtualHome. The full totals include 350 training rows.
3. **VLABench skill and argument selection.** Shared task variant and object-role hints guide legal choices. Wrong skill sequences fell from 2,200 to 200 standalone and 281 to 173 joint. Both produced 800 pick-lift sequences. Correct skills with wrong arguments rose from 879 to 1,429 standalone and 1,491 to 1,607 joint. Joint gained 92 exact cases and lost 100. Both missed every example of select_fruit_spatial, select_drink, texas_holdem and take_chemistry_experiment. Both still exceeded the search budget on hammer_nail_and_hang_picture examples 45, 46, 68 and 78. Focus further work on spatial and object grounding, operation counts and multi-step search.
4. **Controller recovery.** Separate orientation and translation retries and replanning after recovery reduced terminal inverse kinematics failures from 64 to 18 standalone and 47 to 10 joint. Step-limit failures rose from 34 to 80 and 51 to 85. Total failed IK attempts rose to 28,696 and 25,521 respectively. Retries often prolonged unsuccessful episodes. Both completed chemistry tube seeds 3071 and 3077. Joint also completed 3078 and drink seeds 4079 and 4083. The previous joint poker success was lost. All 200 episodes had valid plans. Per-step grasp and contact diagnostics would be needed to attribute the remaining controller failures.

## Reproduction and safeguards

Chrome submitted the full supervised schedules through Agent Studio on ports 8733 and 8734 using the gpu2 SSH host, container embodied_native_1225, an existing Python virtual environment, Qwen3-VL-8B-Instruct, LoRA, SigLIP control, seed 42 and progress margin 0.15. No RL stage was included. The VLABench planner used the independent 110-example dataset with an 88/11/11 split and the official evaluation used the corrected density labels. The simulator used the same ten seeds per primitive task, four-action horizon and 400-step cap. Joint and standalone see different training exposure. One seed cannot establish statistical robustness or isolate the effect of any individual change.

Training began with an earlier completion guide. Inference refinements added bounded navigation and tightened object selection after training started. The joint checkpoint was selected under the earlier decoder at epoch 4. The table reports fresh inference. Concurrent workspace changes to graph definitions caused four initial joint launches to fail checkpoint compatibility checks. Two stale queued launches were cancelled. Studio on port 8734 used training snapshot 139b146 with the inference changes applied, retaining the original compatibility checks. Standalone VLABench used snapshot 3869c1e. Three joint shards and the held-out standalone run were reassigned before starting. One disconnected SSH launch was retried. Browser response timeouts were reconciled against Studio job IDs. Only the 18 completed jobs below contributed. No missing or duplicate paired keys were found.

Regression runs overlapped. The broad run passed 185 with one skipped and 268 warnings. Additional tests passed 131 with one skipped. All 28 focused tests passed in the workspace and again against the isolated evaluation code. Reference replay accepted 427/438 EAI and 4,500/4,500 VLABench plans for each profile. This checks reference feasibility independently of model predictions.

## Completed jobs

Logs on gpu2 follow `/home/auszok/.agent-studio/jobs/<full ID>/log`. The manifest supplies the full paths. Counts refer to optimizer updates, evaluation predictions or simulator episodes.

| Stage | GPU | Container PID | Count | Run prefix |
|---|---:|---:|---:|---|
| eai train | 2 | 1654 | 1750 | 0a23ff4c |
| joint train | 0 | 1342 | 3850 | d8908a80 |
| vlabench train | 1 | 8100 | 1750 | 9eb22d95 |
| vlabench train | 1 | 3568 | 264 | bd332ece |
| eai evaluation | 4 | 326655 | 88 | 4915d33c |
| eai EAI shard 2 | 4 | 318363 | 87 | 9ea7777f |
| eai EAI shard 3 | 0 | 319131 | 87 | ba5f2fde |
| eai EAI shard 1 | 3 | 317604 | 88 | c2bc38aa |
| eai EAI shard 0 | 2 | 316406 | 88 | ffbdeb2a |
| joint EAI shard 3 | 1 | 316054 | 87 | 23751957 |
| joint evaluation | 0 | 71584 | 4588 | 4be3ec6d |
| joint EAI shard 2 | 5 | 320267 | 87 | 71fb25bb |
| joint EAI shard 0 | 1 | 230084 | 88 | c27332a6 |
| joint simulation | 0 | 93105 | 50 | d8265091 |
| joint EAI shard 1 | 1 | 236474 | 88 | e2310ef6 |
| joint simulation | 0 | 220783 | 50 | feea148a |
| vlabench evaluation | 1 | 9527 | 4500 | 224ad598 |
| vlabench simulation | 1 | 27294 | 100 | bdf4f6d8 |
