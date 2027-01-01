# Native failure audit after the December 30 run

The [native run](NATIVE30_COMPARISON.md) met 415/438 EAI symbolic goals in each profile, including 87/88 validation examples. All 23 failures were the same IDs in both runs and both profiles. The analysis below uses local CPU replay, the saved Studio predictions, archived decision logs, installed simulator code and the 200 saved physical diagnostics. No new training or simulator episodes were run. Counts refer to one run per profile.

## EAI search

I replayed the [23 failures](search31.csv) through the current joint runtime with its shared grounded repair routine, 135 tokens and no extra vocabulary restriction. A second 384-trial replay reproduced the same counters. The two profiles share this implementation and the recorded failure IDs. This is separate from rerunning both language models.

* Thirteen demonstration paths verify directly with EOS. Ten fail the terminal goal. Neither verdict justifies declaring the underlying tasks impossible.
* Four tasks returned only EOS. Two have accepted references. The repair routine requires a nonempty operation to modify.
* The other 19 reached 384 trials. Just 40 of 7,296 operations failed immediately. Ten tasks had no rejected operation at all. The routine reached the end of 526 proposed chains without finding an accepting plan.
* Repairs are triggered by a rejected operation or by slice, clean or cook. They are appended behind existing alternatives, while continuing a legal chain takes priority. The trace counted 589 repair insertions but only 43 trials starting a matching repair prefix. Twelve of 19 tasks never tried a repair prefix. For cleaning_garage the counts were 137 and one. For preparing_salad and serving_hors_d_oeuvres both counts were zero.
* Increasing only the grounded budget to 3,072 recovered zero. Rearranging furniture and cleaning the closet emptied their queues at 2,173 and 2,400. The other 17 used the full limit. The separate reachability fallback still has its original budget. At the start state the grounded branch does not use model scores to prioritize paths.

A separate probe inspected all candidate operations before vocabulary filtering. Three BEHAVIOR tasks had grounded goal alternatives but lost every proposed sequence because one token was unavailable. Cleaning the bedroom required vacuum_51 in the proposals, chopping vegetables used casserole_70, and packing the child's bag used bed_43. The accepted chopping demonstration instead uses casserole_71. VirtualHome 429_2 produced four scope alternatives and zero bindings after the role filters. Its valid reference grabs dish soap and washes a different entity, a plate. Preparing salad and serving hors d'oeuvres each had 160 proposals but no positive frozen fact at the initial state, so the thaw heuristic had no initial trigger.

The highest-value search change is to check vocabulary and role reachability before enumerating assignments, then generate a successor from the outstanding goal or missing temporal witness even after a legal action, including at a failed EOS. Alternate assignment, continuation and repair branches should share a bounded queue fairly. Keep independent DFA verification and record the actual unsatisfied predicates.

## Held-out exact reproduction

The archived decisions matched every emitted token of all 87 generated plans per profile per run. See the [first differences](heldout31.csv). Step indices start at zero. The same 88 examples are used for model selection.

| Profile | Previous exact | Lost | Gained | Current exact | Other changed misses |
|---|---:|---:|---:|---:|---:|
| Standalone | 20 | 6 | 1 | 15 | 47 |
| Joint | 19 | 4 | 3 | 18 | 22 |

All ten losses diverged within the first five tokens. At that step the selected label equaled the highest scoring label after masking, with no ranking override. The log cannot reveal scores of excluded options. The constructive decoder uses model order to build its shortlist. Joint 976_2 had just one candidate at the changed step. Standalone reports 834 legal labels because the decoder fills blocked logits with finite -1e9 and the observer counts finite scores. Treat this field as unreliable for standalone.

* Standalone 332_2 and joint 332_2 and 390_2 inserted find before sit. Standalone 388_1 skipped a room visit. Standalone 442_2 and 474_2 added standup and walk and used right_grasp. Joint 442_1 changed rooms and 976_2 approached the phone directly.
* Two standalone plans had implausible intermediate actions. 321_1 attempted to sit on a water glass and 941_2 on a television before sitting on the couch. The supplied goals only require sitting on the couch. In 321_1 the demonstration also drinks, which the goal omits. Symbolic success does not establish physical feasibility or complete demonstration reproduction.

Standalone training matches rose from 108 to 140 of 350. The supervised train_program path saves the final epoch and bypasses the two-stage selector. Joint validation exact counts by epoch were 18, 17, 14, 18, 17 versus 19, 16, 17, 17, 15 previously. All epochs tied at 87/88 observed EAI goals, 10/11 VLABench exact and 11/11 valid. Epoch zero tied for best on the new run. No saved joint epoch restores 19. The loss, initialization and decoding changes were not independently varied.

Use the same validation selector on the standalone supervised path, measure reference rank before and after masking, and separately test object affordances and action argument compatibility. Keep an untouched test split for comparisons.

## IK termination

| Profile | Failed solver calls | Terminal IK episodes | New terminal cases | Prior terminal cases that cleared |
|---|---:|---:|---:|---:|
| Standalone | 35,193 → 32,656 | 8 → 29 | 25 | 4 |
| Joint | 26,179 → 13,872 | 18 → 38 | 31 | 11 |

Of 56 new terminal cases, 54 previously reached the time limit. One standalone case previously succeeded and one joint case had a physics failure. The [paired episode data](ik31.csv) include the last reported solver error and number of failed calls after the last executed command.

The rejection cache rounds start and target poses into 2 mm and 0.015 rad bins and keeps 32 failed pairs. It also suppresses nearby candidates during the same retry sequence. Three rejected chunks end the rollout, including chunks that make zero fresh solver calls. All 67 terminal traces showed one unchanged start pose and only 1–9 trailing solver calls across three rejected chunks. Unfiltered retry generation offers at least four per chunk. No terminal trace tried the same requested pose twice in that final sequence.

I reconstructed the rejection cache from each 64-entry tail, then passed its first trailing failed pose back to the actual retry generator at the recorded start. In 63 of 67 cases it yielded zero candidates. This is an offline repeat-target test. The first recorded failure may itself be a projection. The logs omit suppressed targets and chunk boundaries, so they cannot prove the exact next proposed pose or how many failures would have cleared without caching. Fewer solver calls are partly explained by filtering and earlier stops. The generic solver exception does not identify a joint limit.

Test a bounded change of approach or wrist orientation after a cache hit. Distinguish an exhausted candidate list from a newly failed IK solve. Record all skipped targets, chunk IDs, joint margins, solver residuals and the reason for termination. Compare with cache disabled on the same weights and seeds.

## Grasp and transport

The gpu2 VLABench implementation in tasks/components/entity.py returns true for any gripper–entity geometry contact. It does not require opposing finger contact, measured closure force or object motion with the hand. The native loop requires three consecutive close commands and three contact samples. These counters do not establish force closure.

| Profile and scene | Confirmed-state steps | Recorded losses | Failed IK calls |
|---|---:|---:|---:|
| Standalone flower 1051 | 8 | 2 | 22 |
| Standalone flower 1058 | 23 | 7 | 0 |
| Standalone flower 1059 | 7 | 2 | 0 |
| Joint mahjong 6096 | 3 | 1 | 14 |
| Joint poker 8118 | 3 | 1 | 0 |

Five episodes account for 13 recorded loss events. In each joint episode the three confirmed-state steps are consistent with one confirmation step and the two-step grace period before a third negative contact clears confirmation. Three episodes had zero failed IK calls. Contact loss therefore also occurs independently of IK failure.

On confirmation the controller changes skill and requests five 14 mm upward increments. It counts proposed transport commands before IK or execution, allows the learned orientation to change and can permit release on command six for placement, insertion or pouring. Even ideal tracking first crosses 5 cm on command four, giving only two high samples by command five. Retention requires three. The 64-entry traces preserve no confirmation transition for any of the five episodes. Four tails have no positive contacts. Flower 1051 has one isolated contact. The logs cannot establish the exact physical slip mechanism.

Require opposing contact or an equivalent measured grip signal and object–hand co-motion, stabilize the wrist, then count executed lift samples. Gate release on task progress. Archive a separate event window around every acquisition and loss with finger positions, contacts by finger, normal force, object pose, commanded pose and achieved pose.
