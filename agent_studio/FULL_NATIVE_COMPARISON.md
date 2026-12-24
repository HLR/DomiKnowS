# Native GPU comparison on gpu2, 23–24 December 2026

**Both policies succeeded on 2 of 100 matched unassisted MuJoCo episodes.** Joint training improved static VLABench plan accuracy by 29.0 percentage points. Neither measured simulator success nor held-out EAI symbolic success improved in this run.

| Evaluation | Standalone | Joint |
|---|---:|---:|
| VLABench simulator task completion | 2/100 | 2/100 |
| VLABench official static exact matches | 1,417/4,500 (31.5%) | 2,724/4,500 (60.5%) |
| VLABench static valid plans | 4,496/4,500 | 4,496/4,500 |
| EAI held-out observed SimpleTL goals | 64/88 (72.7%) | 64/88 (72.7%) |
| EAI held-out legacy native goals | 63/88 | 62/88 |
| EAI held-out exact matches | 23/88 (26.1%) | 22/88 (25.0%) |
| EAI full observed SimpleTL goals, including training | 204/438 | 206/438 |
| EAI full legacy native goals, including training | 199/438 | 202/438 |
| EAI full exact matches, including training | 46/438 | 62/438 |

[Paired outcomes](full_native_paired.csv) cover 5,038 distinct IDs or task–seed pairs. Length counts EAI labels including EOS, VLABench operations or simulator steps. Success uses observed EAI goals or measured simulation. Blank fields have no corresponding measurement. [Run manifest and breakdown](full_native_comparison.json) include actual arguments, snapshot hashes, hardware, process IDs, log paths, missing plans, scorer disagreements and per-task counts.

## What failed

### Physical execution

Ten seeds per primitive task used the native fixed-seed evaluator with assistance off, a four-action execution horizon and 400-step cap. All episodes had valid plans. Standalone succeeded at chemistry-tube selection on seeds 3071 and 3077. Joint succeeded at drink selection on 4083 and poker selection on 8116. The models failed together on 96 seeds. These scenes form a separate controlled test from the static planning set.

| Terminal outcome | Standalone | Joint |
|---|---:|---:|
| Inverse kinematics failure | 64 | 47 |
| Step limit | 34 | 51 |
| Success | 2 | 2 |

Joint ran for 29,570 total steps against 26,309 standalone. It recorded 12,101 inverse kinematics failures and 3,419 recoveries against 10,363 and 2,848. Multiple attempts occur within a step. Fewer terminal inverse kinematics failures coincided with more step limits. The next diagnostic should log proposed end-effector poses, achieved poses, contact, grasp and task progress per action. Episode summaries alone cannot distinguish pose prediction errors from solver or contact failures.

### Static planning

| Disjoint failure type | Standalone | Joint |
|---|---:|---:|
| Wrong ordered skills | 2,200 | 281 |
| Right skills, wrong grounded arguments | 879 | 1,491 |
| Search exceeded 10,000 expansions | 4 | 4 |

Both matched 1,074 plans. Joint alone matched 1,650 and standalone alone matched 343. Both missed 1,433. The joint model predicted pick followed by lift 723 times against 800 references. Standalone used this pairing 2,670 times, including 1,000 cases that required pick followed by place. On add_condiment_common_sense/example21 it correctly selected object 6 but lifted it instead of pouring into container 2.

The task table did not recognize 26 of 45 exact task names, including common-sense, semantic and spatial variants. Those 2,600 examples accounted for 2,000 standalone and 108 joint skill errors. Other scene, instruction and causal rules can still apply. Verify variant-specific signatures before extending the task mapping. For joint inference, prioritize spatial object selection and QA button grounding. Repeated-operation counts also failed in 93 chemistry experiments and 80 Texas hold'em examples. Both models hit the same search limit on hammer_nail_and_hang_picture examples 45, 46, 68 and 78.

### EAI decoding and scoring

The native contiguous split holds out only VirtualHome rows. All 100 BEHAVIOR rows are in training. Each mode scored every ID once with a fresh checkpoint load. Both reached the same 64 held-out goals under reference-independent scoring. Only 16 held-out exact matches were common. Seven joint predictions used all 135 labels. For 180_1 and 241_1, each repeated find and switchon on light_245 33 times apiece. Standalone produced no held-out sequence above 100 labels. Goal completion alone misses that waste.

Both timed out on the same 24 held-out rows. All 24 references passed independent DFA replay. Across 438 rows, standalone exhausted search 234 times and joint 232 times. Of these, 223 and 221 respectively had accepted references. Both replayed 427 references successfully and rejected the same 11 BEHAVIOR references. Search limits count as failures and do not establish infeasibility. Prioritize caching equivalent states and verified completion witnesses, then test loop penalties or stopping at a satisfied goal while retaining all hard constraints.

The legacy native scorer uses demonstrated facts to ground non-temporal goals. On 813_2 it scored rinse as a failure even though the goal permits rinse or wash. I rescored saved plans with the existing observed PDDL/SimpleTL evaluator using initial scenes and transitions, separately from checkpoint selection. It accepted all returned plans, including five standalone and four joint legacy misses. The observed scorer also accepted an immediate EOS on the packing-bags example. Inspect initial conditions before interpreting that case as useful action. EAI scores here are symbolic, with no physical EAI execution.

## Run scope and reproducibility

Chrome submitted the jobs through Studio at port 8732 with an isolated catalog and the gpu2 SSH profile. The runs used the existing Python virtual environment, Qwen3-VL-8B-Instruct with LoRA, SigLIP for control, seed 42, benchmark-compatible constraints and a training progress margin of 0.15. This was the full supervised schedule with no example cap. It excluded reinforcement learning. The 110 independent planner examples split 88/11/11 with zero official evaluation overlap. Official evaluation used the corrected density labels. EAI used 350 training rows and 88 held-out rows. The joint selection rule used validation metrics and selected joint_stage1_epoch_004.pt. This is a one-seed comparison with different training exposure. The joint planner cycled through the smaller visual split for 1,750 rounds while standalone used 264 planner updates. These results cannot isolate the effect of sharing parameters.

| Completed stage | GPU | Container PID | Count | Run prefix |
|---|---:|---:|---:|---|
| Joint warm-up and five alternating epochs | 0 | 55503 | 3,850 updates | 019a8388 |
| Standalone EAI five epochs | 1 | 55639 | 1,750 updates | 1e03f10b |
| Standalone VLABench three epochs | 2 | 55775 | 264 updates | f0f85a02 |
| Standalone controller behavior cloning | 3 | 59127 | 1,750 updates | 57c05823 |
| EAI held-out | 1 | 108174 | 88 | c2557514 |
| VLABench official | 2 | 58863 | 4,500 | e4e2ce6d |
| Joint held-out EAI and official VLABench | 0 | 225894 | 4,588 | cc8f80e3 |
| Standalone simulator | 3 | 61532 | 100 | 7339606a |
| Joint simulator | 3, 4 | 226897, 227033 | 50 each | 805d2de3, 96c94391 |

On gpu2, each log is at ~/.agent-studio/jobs/<full run ID>/log. The manifest includes all eight additional EAI training partitions. The first standalone rollout launch failed before any episode because the GPU checkpoint loader restored RNG state on the wrong device. After correcting that loader I reused the same weights. Studio reconnected after a network interruption. I checked the submitted run IDs and paired all outputs by key to exclude duplicate or missing evaluations.

