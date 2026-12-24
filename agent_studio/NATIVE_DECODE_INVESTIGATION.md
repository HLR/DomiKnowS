# Why the native smoke-test decodes failed or repeated

This analysis uses the runs in [Native GPU validation](NATIVE_GPU_VALIDATION.md). I replayed saved token sequences against reconstructed benchmark-compatible policies on CPU. For VLABench I also loaded the original scene inputs on gpu2 and enumerated the candidate plans. The comparison measures symbolic acceptance. No simulator rollouts, retraining or changes to the production constraints were made.

## BEHAVIOR search exhaustion

Both standalone jobs failed during the first call to compute the productive label mask. I reproduced both failures without a model, using the five-example EAI vocabulary and the original 135-token limit. The logged failure is independent of GPU capacity and the model's first-choice action.

| Run and goal | Reference length including EOS | Branch at exhaustion | Deepest discovered BFS layer after candidate | Accepted witness starting with that action |
|---|---:|---|---:|---|
| 55371dfb · mop floors | 31 | clean | 8 | Prepend clean bathroom floor to the reference, 33 tokens |
| 70935812 · collect cans | 25 | left_grasp | 7 | Swap the first two grasps in the reference, 25 tokens |

These witnesses are diagnostic tests using known plans. They establish that pruning those branches as infeasible would be incorrect. The unmodified references also passed. The cans example overlapped training. A previous joint validation run (6d1eedf6) also exhausted search on a different split. The successful joint run changed the validation example and does not resolve that failure.

[BoundedReachability](../domiknows/generation/dfa/productive.py) tries a depth-first probe of up to 256 expansions, then breadth-first search. All candidate labels share a work counter within one mask. On attempted expansion 10,001 the exception aborts the whole mask. The 135-token horizon limits sequence length independently. The [EAI binder](../test_regr/EmbodiedAgentInterface/utils/constraint_compiler.py) supplies no goal-specific completion bound. The grammar tracks position, so semantically identical worlds at different positions can remain distinct search keys.

Mopping combines four conditions across cleaning, two placements beside the sink and soap containment. Collecting cans requires all six cans in the bucket. The search explores different objects, hands and orderings before finding a complete witness. In the cans replay an unproductive toggle action was eliminated cheaply before the expensive grasp branch.

**Recommended change.** Order search by unsatisfied goal predicates and compatible actions, and cache proven suffixes across masks. Use dominance only when world, grammar obligations, pending arguments, temporal history and remaining budget justify it. Keep an explicit unknown result at the limit. Test both initial masks without supplying reference labels, then verify every selected suffix against the original monitor.

## EAI repetition

| Run | Saved sequence | Mask replay | Shorter accepted suffix |
|---|---|---|---|
| 9eeaf7ac · standalone VirtualHome | 31 actions, including 29 walks to bathroom_1 and one turn toward it | At token 58 seven actions remained legal. At 60 only switchon remained. | switchon floor_lamp_1000, EOS |
| b52354b8 · joint BEHAVIOR | 67 actions, starting with grasping the breakfast table, followed by 63 left_release modem_0 actions | At token 126 seven actions remained. At 128 only right_grasp and toggle_on remained. At 130 only right_grasp remained. | toggle_on modem_0, right_grasp modem_0, right_place_under breakfast_table_37, EOS |

Positions are zero-based. Both suffixes passed from the initial state. The saved plans used 63 of 64 and 135 of 135 tokens including EOS. After the first few actions, repeated walks or releases left the semantic state unchanged. The full grammar state still advanced. The controller did not force repetition. The [standalone decoder](../domiknows/generation/dfa/decoder.py) and [joint planner](../test_regr/JointEmbodiedAgentInterface/models.py) greedily choose among productive labels. A productive action only needs to leave a successful continuation. It need not improve the goal.

The modem started on a table. The executor treats an existing placement relation as evidence that a release is already done. The [shared holding rule](../domiknows/embodiedAgent/world.py) permits that case. The right hand held the table during the loop, and the left hand never acquired the modem. The lamp example also shows that the symbolic policy accepts switching a lamp on without first approaching it. Neither symbolic success demonstrates physical executability.

**Recommended change.** Validate hand and object identity before treating a release as redundant. Use observed capability and proximity evidence where available. Penalize repeated complete actions that leave the semantic state unchanged, preserving legitimate repetitions that change objects, goals, history or observations. Compare time to goal and executable success alongside exact match. Avoid blanket repeat bans.

## VLABench pointer errors

| Run | Instruction | Predicted pick → pour | Reference pick → pour |
|---|---|---|---|
| 121af689 · standalone official example0 | A hint of sweetness and smoke | sugar_tag (6) → pan_seen (2) | bbq_sauce (4) → pan_seen (2) |
| b52354b8 · joint generated seed214800000 | Add ketchup to the dish | default (8) → counter (0) | ketchup (6) → pan_seen (2) |

Both runs got the ordered skills right. The [strict metric](../test_regr/VLABenchAgentInterface/planning_metrics.py) compares grounded arguments too. The two examples come from different corpora, so they cannot rank the models against each other.

Each scene had nine entities. With the original context, each corresponding DFA accepted **64 of 81** enumerated pick/pour pairs. It excluded picking the counter and pouring onto the picked entity. Both references and both predictions passed. Neither [loaded example](../test_regr/VLABenchAgentInterface/dataset.py) supplied task_target_entity, task_target_container, object_candidates or planning_facts. The actual inputs therefore left many irrelevant objects available, including a tag and a scene entry.

As a diagnostic only, I rebound the standalone policy on both scenes with the expected destination, source, or both. The accepted counts fell to 7, 8 and 1 respectively. This tests the binding mechanism. The injected targets are not permissible evidence for normal evaluation.

**Recommended change.** Ground an explicit unique name such as ketchup from the command under the named-object protocol. Derive role candidates from observed object types and scene geometry. Use visual or language inference for indirect clues such as smoky sweetness. Preserve uncertainty when evidence is ambiguous. Test on shuffled entity order and the same unseen episodes for both models, without reading output plans or hidden success conditions.

## What training explains

The standalone runs made four updates each. The joint round consumed one example per planner domain and performed one shared planner update plus one controller update. The standalone VLABench training split contained four direct condiment instructions with target indices 5, 6, 8 and 9, all pouring into index 2. A correct pan index on the official example therefore does not demonstrate destination generalization. The joint split also had pan index 2 throughout. The short training runs make poor label ranking plausible, but they do not establish its cause. The logs contain selected labels, not complete logit distributions. A matched checkpoint comparison with per-step scores is needed to separate training effects, position bias and prompt interpretation.
