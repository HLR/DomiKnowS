# Failure audit after native run 34

This audit compares [run 34](NATIVE34_COMPARISON.md) with [run 33](NATIVE33_COMPARISON.md). It uses saved model decisions, local CPU replay and recorded MuJoCo diagnostics. No weights, benchmark labels, production logic or acceptance rules were changed. No new GPU runs or physical episodes were performed.

## Why the same 20 EAI tasks fail

Both profiles failed on the same 20 BEHAVIOR training tasks. The native error is the 10,000-state semantic reachability limit. Before that fallback, the shared grounded search tries up to 384 operations within 135 labels. These limits count different work. Exhausting either leaves feasibility unknown.

[Per-task search data](search35.csv) records a CPU replay through the joint runtime and the shared planner. All 20 used 384 trials. Of 7,680 trials, 6,044 had distinct token prefixes within their tasks. A prefix can recur with a different remaining assignment. Only 126 trials returned a missing transition. Fourteen tasks had none. A returned transition can still enter a grammar state from which acceptance is impossible.

I replayed 1,114 distinct nonempty direct proposals, deduplicated per task. Of these, 112 exceeded the length budget and 16 broke during steps. Another 778 completed the semantic actions but missed the full goal. The remaining 208 satisfied the observed task goal on a semantic replay but had already entered a dead grammar state. Continuing a dead prefix here is diagnostic only. None of those paths passes the full DFA.

* **Ten tasks have goal-satisfying proposals blocked by grammar.** The first dead transition in 204 proposals was a hand-specific placement and destination. The other four were clean bowl_143. All 208 first failing pairs were absent from the reference action and argument pairs. For gift baskets, 18 first failed on right_place_inside basket_3 and 18 on left_place_inside basket_2. For serving hors d'oeuvres, all 48 first failed on placing next to specific pretzels. A diagnostic greedy hand substitution with optional removal of find recovered zero. Several tasks require coordinated choices across actions.
* **The other ten have no goal-satisfying direct proposal.** Examples include 128 incomplete salad plans with outstanding ontop relations, 32 mail plans with outstanding nextto relations and 16 blocked bedroom plans. For preserving food, four candidates had no outstanding literal in the simplified diagnostic view even though full goal evaluation failed. The heuristic is incomplete for these goals.
* These two categories are independent of demonstration acceptance. Ten of 20 references verify. The other ten fail the terminal goal. Four accepted demonstrations had every individual operation tried during the standard search, but the search did not assemble them into an accepting sequence.
* Raising the grounded limit to 3,072 recovered **cleaning_garage** at trial 1,106. The 17-label witness in the CSV passed the joint DFA, standalone benchmark replay and independent observed scoring with recall 1 and no unresolved goal. The other 19 consumed all 3,072 trials. This is a symbolic witness only. The original run remains 418/438 per profile.

The [dataset builder](../../../EmbodiedAgentInterface/dataset.py) derives compatibility pairs from trajectories. The [sequence graph](../../../EmbodiedAgentInterface/graph.py) compiles those pairs into successor constraints. The [grounded search](../../../../domiknows/embodiedAgent/operations.py) checks for a missing child but does not stop at an explicit dead grammar state. Its residual ranking uses observed facts and may reward progress on an impossible prefix. Filter dead states at each token, generate compatible hand and destination assignments together, and use the exact outstanding goal conditions for ranking. Keep final product verification. Audit the scope of trajectory-derived compatibility separately before changing benchmark rules.

## Why joint exact reproduction stayed at 99

I aligned archived decisions to the emitted tokens of all 417 prior and 418 current generated plans. [First divergences](joint35.csv) use zero-based label positions. A generated plan can satisfy the goal through different actions. Both runs share 93 exact IDs. Six old matches were lost and six new ones gained. Training went from 81 to 82 of 350, validation from 18 to 17 of 88. Of 417 common generated plans, 277 were identical. The new garage witness is outside these scores.

| First divergence in 319 generated mismatches | Training | Validation | Total |
|---|---:|---:|---:|
| Raw model preferred a different token | 203 | 57 | 260 |
| Raw model preferred the reference, masking changed the choice | 23 | 0 | 23 |
| Masked winner was still the reference, then the unchanged-world rule overrode it | 22 | 14 | 36 |

The reference is accepted for all 59 cases where the raw winner matched it. The [certificate filter](../../../../domiknows/embodiedAgent/completion.py) exposes a verified path and a limited set of alternatives. The [ranking rule](../../../../domiknows/embodiedAgent/guidance.py) may prefer the witness when the pending operation leaves the world unchanged. A feasible demonstration can therefore lose its next token even when the network ranks it first. In the 260 other cases the raw model was already off the demonstration path. Additional downstream effects are possible. All six old matches lost in this run fall in that group. The observations do not imply that changing one decision would recover an entire sequence.

All five epochs reached 88/88 validation goals and 10/11 VLABench validation exact matches. EAI exact counts were 17, 17, 17, 13 and 15. Edit similarities were .659, .646, .641, .614 and .633. Epoch 000 wins the tie. No checkpoint improved on 17 validation matches. All 508 planner tensors changed versus run 33 at corresponding epochs. The reported validation_loss fell from .485 to .072, but [the training driver](../../main.py) computes it from two **training** losses. It was the last tiebreaker and did not decide this run.

Prioritize teacher-forced scoring of the first divergent action and argument, track the reference rank before and after each mask, and test the unchanged-world preference separately. Measure a real validation loss and keep observed goal satisfaction as a separate outcome.

## Why terminal IK failures returned

[All 20 terminal traces](ik35.csv) ended during pick. Eight were standalone and 12 joint. All exhausted three rejected chunks from one unchanged pose with an open command. The last achieved positions were 2.2–4.6 cm from the forecast. This is distance to the learned waypoint, not to the object.

* There were 228 distinct attempts within episodes. Of these, 204 changed wrist orientation by less than 0.00001 radians in Euler coordinates. Eighteen entire episodes kept that orientation throughout the final rejection sequence. In 19 episodes every pair of nonzero translation directions had cosine above .95. Seventeen never tried a meaningful upward move.
* The [controller](../../../../domiknows/embodiedAgent/control_learning.py) freezes orientation when progress stalls. With little rotation the [retry ladder](../../../../domiknows/embodiedAgent/controller.py) produces only scaled versions of one translation. The alternative-axis fallback runs only if the cache suppressed every candidate. A slightly different but equally unreachable direction can bypass this fallback. The [simulator loop](../../../VLABenchAgentInterface/simulation/program.py) stops after three rejected chunks. These traces establish the retry pattern. The logs cannot establish whether a different wrist pose would solve IK.
* Failed solver calls fell from 55,923 to 53,556 standalone and from 47,293 to 19,824 joint. Early termination shortens exposure. A smaller total does not imply fewer failed episodes. The separate standalone mahjong 6096 failure at step 82 was a MuJoCo invalid-acceleration warning.

After a failed chunk, compare directions, change approach or back out under the usual collision checks, and try a bounded wrist alternative. Validate candidate feasibility from saved simulator states before changing the rejection limit.

## Why there was no retained lift

Physical outcomes were 4/100 standalone and 7/100 joint. The 11 successes comprised five painting presses and six chemistry-tube removals. The tube task checks that the original rack no longer contains the tube. Neither task verifies sustained transport.

* Among 90 episodes per profile with a grasp keypoint, one standalone and six joint came within 5 cm. None reached 2 cm of that keypoint. The controller opens beyond 2 cm of its **forecast** and forces closure below 1.2 cm only for a fresh forecast. The two distances are distinct. Episodes without a close command increased from 16 to 24 and 11 to 23, respectively. Only five episodes per profile recorded any target contact.
* Joint had zero confirmed grasps. The only standalone confirmation was mahjong 6099. Opposed contacts persisted at steps 193–196. At step 195 the controller confirmed the grasp. At 196 it measured 3.51 N summed normal force. At 197 both contacts disappeared while the gripper was still commanded closed. From confirmation to 197 the hand rose 3.4 mm and the object fell 18.1 mm. Relative vertical drift reached 21.5 mm. Loss was declared at 199 and opening followed at 200. This rules out an early open command in that event. The precise friction or geometry cause is unresolved.
* Retention requires contact and three consecutive samples of at least 5 cm hand and object rise from acquisition, with vertical drift at most 1.5 cm and the object at least 5 cm above its initial height. No trace approached that threshold after confirmation. The main loss occurred before acquisition. The one confirmed object separated before slip feedback could stabilize it.

Record the complete approach in a common coordinate frame, validate the forecast against measured keypoints offline, and test a short stable-contact hold with force and relative-motion checks before lifting. The saved 64-entry tails and contact windows are insufficient for a causal comparison of friction, finger geometry or controller gains.
