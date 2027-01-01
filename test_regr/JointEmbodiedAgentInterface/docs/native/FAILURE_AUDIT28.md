# Joint checkpoint selection, search and grasp audit

The [December 27–28 comparison](RECOVERY27_NATIVE_COMPARISON.md) recorded 2/100 standalone and 4/100 joint unassisted simulator successes. EAI symbolic success was 414/438 for both, with 87/88 on held-out examples. This follow-up compares the previous and current native artifacts and replays decoder decisions on CPU. No GPU jobs were launched.

## Why joint exact reproduction fell

The [paired predictions](recovery27_native_paired.csv) show 91 retained exact matches, 79 lost and 11 gained. Training examples fell from 153 to 83. Held-out examples improved from 17 to 19. The 68-match net decline therefore reflects demonstration reproduction on training examples.

The two training jobs were 0ef16678d2285da78a3d9ecb5b9bcd8c and f29fce5d2405598db920d52eabe4ba19. I compared the uncompressed tensor storage records in each corresponding joint_stage1_epoch file. All 2,676 records per epoch matched byte for byte across all five epochs. Training metrics and validation losses also matched. The selected weights differed because the validation ranking changed.

| Epoch | Training EAI loss | Legacy successes, previous → current / 88 | Exact, both / 88 | Recall, previous → current | VLABench exact, both / 11 |
|---|---:|---:|---:|---:|---:|
| 000 | .7936 | 82 → 82 | 19 | .92708 → .88731 | 10 |
| 001 | .5769 | 82 → 82 | 16 | .91761 → .87973 | 10 |
| 002 | .3793 | 83 → 81 | 17 | .91837 → .87784 | 10 |
| 003 | .2455 | 84 → 81 | 17 | .92633 → .88920 | 10 |
| 004 | .1417 | 81 → 81 | 15 | .89716 → .87027 | 10 |

The joint stage1_selection_key ranks the minimum and mean of legacy EAI goal success and VLABench strict matches, then recall, validity and negative validation loss. VLABench tied throughout. Epoch 003 previously won on success. Epochs 000 and 001 now tied for success and 000 won on recall. EAI exact reproduction is absent from the objective. Internal validation had six generation errors each epoch versus one previously. The five pour scenes were repaired for final inference after checkpoint selection. Their presence compromised the ranking, but a corrected five-epoch evaluation is needed to tell whether the winner changes. The same 88 examples participate in selection, so they are not an untouched test set.

The [79 first divergences](lost28.csv) align archived native decisions against generated prefixes. All selected the highest scoring token after masking. At 58 divergences two choices survived and at 21 only one did. Fifteen diverged at the first token. The median divergence index was four, zero-based. Eleven started diverging with walk in place of find and ten with right_grasp in place of open.

In a CPU diagnostic I gave each gold token the highest logit, ranked the actual competing token second at the divergence, and replayed the full prefix through certified_choices. The current decoder admitted the complete reference in 78 cases. For 1004_2 it forced freezer_289 at index seven as the argument of grab, even though the reference picks up food_food_1000. The fallback can certify a suffix that includes grabbing a fixture. Inspect object affordances and pending argument completion. This probe uses labels for diagnosis only. It cannot recover unmasked native logits or attribute a precise count of losses to each cause. The evidence favors earlier checkpoint selection and model ranking over hard exclusion of the lost references.

**Next experiment.** Re-score all five saved checkpoints under one corrected decoder. Compare epochs 000 and 003 under both decoders on the same examples. Separate validation and test splits, report independent observed goals alongside exact match, and choose an explicit tie-break objective. Retraining is unnecessary for that test.

## Why 24 searches still fail

[Per-scene evidence](timeouts28.csv) includes one longest proposal as an example, the number of distinct proposals, reference verdict, reference length before EOS and joint elapsed time. All 24 failures are shared, 23 BEHAVIOR training scenes and VirtualHome 429_2. Thirteen demonstrations pass the DFA, proving feasibility. Eleven fail goal replay. That verdict does not prove that the task is impossible.

The guide had no certified initial completion. In a separate equal-logit probe the 384-attempt fair_path loop reached a maximum tested prefix of three tokens on 22 scenes, four on one and two on one. It spends attempts on individual token trials, including invalid continuations. Even the shortest accepted reference among these failures contains 22 tokens. Native ranking can change the probe depth. The actual error is the subsequent 10,000-state reachability bound. Reaching it means feasibility remains unknown.

* Four scenes produced only EOS. These were chopping_vegetables, cleaning_bedroom, packing_child_s_bag and 429_2. The latter lacks the typed wash target required by the proposal filter despite a replayable demonstration.
* Counted assignments can conflict. Sorting mail proposes placing an envelope next to itself. Easter basket proposals can reuse an egg across receivers. The bounded product in quantified.py and first-destination filter do not solve simultaneous cardinality and distinctness requirements.
* Missing prerequisites are visible in accepted demonstrations. Cleaning up after a meal opens and loads a dishwasher while the example proposal starts with direct cleaning. Preparing salad retrieves plates from a cabinet. Cleaning the garage prepares a wet rag. A different sequence could work, so these discrepancies are diagnostic leads.

**Next changes.** Ground complete operations from valid argument domains, solve counts jointly, expand missing prerequisites and prioritize verified subgoal progress. Record the first rejected operation and unsatisfied literals. Keep full temporal and world-state validation. A blanket budget increase would still spend attempts on invalid bindings.

## Why physical success is low

[Per-episode distances and gripper data](grasp28.csv) come from the remote episode diagnostics paired by task, seed, success and steps. Distances are from the end effector to the nearest reported grasp keypoint. They do not measure fingertip contact. Ten painting scenes per profile lack these measurements.

| Measure | Standalone | Joint |
|---|---:|---:|
| Median closest approach | 31.8 cm | 24.3 cm |
| Median final distance | 61.8 cm | 55.3 cm |
| Within 10 cm / 90 | 12 | 9 |
| Within 5 cm / 90 | 4 | 3 |
| Within 2.5 cm / 90 | 0 | 0 |
| Ended over 5 cm farther than best / 90 | 84 | 84 |
| Episodes with any sampled grasp / 90 | 5 | 4 |
| Positive grasp samples | 14 / 34,431 | 11 / 34,509 |
| Commanded gripper transitions | 3,626 | 7,497 |
| Observed gripper transitions | 3,429 | 7,152 |
| IK failures including retries | 6,139 | 13,910 |
| Terminal IK failures | 5 | 6 |
| Step limits | 93 | 90 |

All six benchmark successes were chemistry-tube removals with no recorded grasp. Neither profile demonstrated a successful sustained pick through this metric. The controller frequently changes aperture, especially joint. All ten condiment episodes per profile commanded open throughout. Their execution branch overrides closure until distance is at most 2.5 cm and orientation error at most 0.20 radians. The measured approaches missed that distance. For other tasks the assistance latch is off and the sampled gripper output can close far from the target.

The baseline simulation path calls controller_plan_context without the entity list, giving entity index zero. The offline training data lack aligned entity pointers. Task IDs and images still provide information, but static planner object selection is not directly supplied as a spatial target. Enabling untrained pointer embeddings alone would be unsafe. The rollout calls sample_action_chunk with its stochastic default even in evaluation mode. The controller samples both pose and gripper. Episode seeds are reset, though different replanning frequencies change the random draws consumed.

Progress used entity-origin distance on 91 standalone and 90 joint episodes. The local retry offsets the current pose by 1.2 cm in cardinal directions and returns to the original height. It has no target direction. It cannot reliably correct a typical miss of tens of centimeters. In the [matched control](recovery27_rollouts.csv) stagnation requests fell from 3,101 to 205 and 3,303 to 191 respectively. Both strategies scored 0/10 per profile. That small sample does not establish a causal success effect.

**Next experiment.** First compare deterministic and sampled evaluation on identical scenes and weights. Log target identity, per-step camera-to-robot transforms, predicted grasp position, fingertip error, IK residuals, commanded and measured aperture and continuous contact. Train a target-relative approach using aligned demonstration and image observations. Test a closed-loop approach, verified closure and lift retention separately. Score sustained pickup alongside benchmark success and keep privileged simulator pose data confined to diagnostics.
