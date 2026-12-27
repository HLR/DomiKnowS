# Native training and evaluation, 26–27 December 2026

**Both policies succeeded on 3 of 100 unassisted MuJoCo episodes.** Standalone gained one success and joint lost two. Held-out EAI symbolic success stayed at 87/88 for both profiles. Exact EAI reproduction improved substantially, with more repetition and longer outputs.

## Results compared with the previous run

The [previous comparison](REVISED_NATIVE_COMPARISON.md) used the same example identifiers and simulator seeds. The [paired CSV](progress26_native_paired.csv) includes all 5,038 distinct keys. The [job manifest](progress26_native_comparison.json) gives CLI arguments, source hashes, GPU assignments, process IDs, log paths and counted episodes. The arrows show the previous and current results.

| Metric | Standalone | Joint |
|---|---:|---:|
| Unassisted simulator success / 100 | 2 → 3 | 5 → 3 |
| EAI held-out observed goals / 88 | 87 → 87 | 87 → 87 |
| EAI held-out legacy native goals / 88 | 82 → 85 | 81 → 84 |
| EAI held-out exact / 88 | 1 → 20 | 1 → 17 |
| EAI full observed goals / 438 | 390 → 406 | 390 → 406 |
| EAI full exact / 438 | 15 → 126 | 15 → 170 |
| EAI bounded search failures / 438 | 48 → 32 | 48 → 32 |
| VLABench static exact / 4,500 | 2,867 → 2,801 | 2,716 → 2,698 |
| VLABench static valid / 4,500 | 4,496 → 4,496 | 4,496 → 4,496 |

## Decoder and reference checks

The shared decoder checks higher-ranked model alternatives against finite continuations. It caches failures by state and budget, reuses verified suffixes and can rebuild final-state plans after pending operations. Quantified proposals support typed existential choices, universal conjunctions and bounded cardinality assignments. Prerequisite proposals include opening a closed receiver, using the existing hand state and handling object transformations. The original DFA still checks each candidate. Proposal enumeration is bounded and does not guarantee completeness.

In a diagnostic with the demonstrated next label ranked first, 74 held-out references could follow the full path, up from one. Thirteen encountered a blocked token and one had no starting witness. This probe used the joint policy with the shared decoder. References were used for this diagnostic only. Both native profiles gained 17 previously failed searches and lost packing_lunches. Of the 32 remaining search failures, 21 have accepted reference sequences. The only held-out failure was VirtualHome 429_2. The other 31 are BEHAVIOR training rows.

The independent observed scorer used saved actions, initial scenes and SimpleTL goals. EAI was evaluated symbolically. All 88 held-out scenes are VirtualHome and the full totals include 350 training examples. On the 87 returned held-out plans, standalone used 1,859 non-EOS tokens and joint 2,498 against 1,268 demonstrated. Across all EAI outputs, adjacent repeated two-label blocks occurred in 23 standalone and 15 joint plans, up from one per profile. Longer sequences can satisfy the goal without matching the demonstration.

## Physical execution and static planning

The shared controller converts the closed-state sensor bit to an open-state input in training and inference. Commands retain their existing polarity. A relative waypoint loss supervises the next demonstrated closure or final chunk position. Gripper transitions receive extra weight. The dataset supplied no direct contact labels, so training used closure intent. The loss supports optional contact weights. Live contact and progress inform replan decisions. The policy receives no simulator target coordinates. These changes do not establish reliable grasping.

| Terminal outcome | Standalone | Joint |
|---|---:|---:|
| Success | 3 | 3 |
| Step limit | 84 | 92 |
| IK failure | 12 | 4 |
| Physics failure | 1 | 1 |

Both succeeded on tube seeds 3071 and 3077. Joint also succeeded on tube 3078. Standalone succeeded on painting 7110. The earlier joint drink successes were lost. Flower 1059 and mahjong 6104 had physics failures in standalone and joint respectively. Both count as failures. Tube success checks removal from the container and can occur without a sustained grasp.

Standalone logged 30,459 stagnation replans over 36,897 commands. Once progress stalls, the controller frequently requests another prediction every step. This adds inference cost without ensuring a useful alternative trajectory. A practical next experiment would compare a replan cooldown and a bounded alternative approach on the same scenes. The interrupted joint jobs did not write full episode diagnostics, so no complete joint contact or replan total is claimed.

Standalone static skill errors stayed at 200. Grounding errors increased from 1,429 to 1,495. Joint skill errors rose from 173 to 174 and grounding errors from 1,607 to 1,624. Four searches per profile exceeded the bound. Training used one seed, and these changes cannot be attributed to individual modifications without ablations.

## Execution and validation

Studio submitted the full supervised schedule through Chrome on gpu2, using the existing Python virtual environment, Qwen3-VL-8B-Instruct, LoRA, SigLIP, seed 42, benchmark-compatible constraints and a 0.15 progress margin. No reinforcement learning was included. Joint validation selected joint_stage1_epoch_003.pt. All submitted jobs used source snapshot 83606b581d3f6ecb7bbd55b11b510d0c3226b1aeb52a29d11e43ea01e52edcc8. The broad regression run had 235 passes, one skip and 286 warnings. The focused run had 52 passes. Both reference replays accepted 427/438 EAI and 4,500/4,500 VLABench plans.

| Training stage | Physical GPU | Container PID | Updates | Job prefix |
|---|---:|---:|---:|---|
| Joint | 0 | 333317 | 3,850 | 0ef16678 |
| Standalone EAI | 1 | 333633 | 1,750 | 9ad31aba |
| Standalone VLABench planner | 2 | 335583 | 264 | 48e23ded |
| Standalone controller | 3 | 336539 | 1,750 | b7812831 |

Logs on gpu2 are under `/home/auszok/.agent-studio/jobs/<full ID>/log`. The original container disappeared after 56 joint episodes. The initial Studio catalog on port 8736 retained stale running status for those two workers. Their completed episode records were preserved and marked interrupted in the manifest. Five task groups ran from the same checkpoint and source in a replacement container through Studio on port 8737. Six repeated book seeds 2060–2065 were excluded in favor of their first outcomes. All five replacement jobs reported exit code zero and completed in Studio. The manifest reports scored rollouts, including four of ten from the replacement book job. The comparison retains both physics failures and matches every key against the previous CSV.

Concurrent workspace edits changed the EAI compiler after the snapshot. A separate checkout verification passed all 55 focused tests and both EAI replays again accepted 427/438. Native scores refer to the fixed snapshot.
