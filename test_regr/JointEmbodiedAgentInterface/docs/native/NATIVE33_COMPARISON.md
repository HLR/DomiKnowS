# Native training and inference on gpu2, December 30–31, 2026

Both profiles reached 417 of 438 independently checked EAI symbolic goals. Physical VLABench success stayed at 4 of 100 standalone and 6 of 100 joint. No episode demonstrated a retained lift. This is one matched run per profile. Validation examples participated in checkpoint selection. EAI was evaluated symbolically only.

## Matched outcomes

The [previous run](NATIVE30_COMPARISON.md) and [current results](native33_native_paired.csv) use the same task and seed keys. Search failures count in the denominators.

| Measure | Standalone previous → current | Joint previous → current |
|---|---:|---:|
| EAI observed goals / 438 | 415 → 417 | 415 → 417 |
| EAI validation goals / 88 | 87 → 88 | 87 → 88 |
| EAI exact / 438 | 155 → 72 | 99 → 99 |
| EAI validation exact / 88 | 15 → 16 | 18 → 18 |
| EAI search failures | 23 → 21 | 23 → 21 |
| VLABench static exact / 4,500 | 2,822 → 2,825 | 2,985 → 2,985 |
| VLABench static valid / 4,500 | 4,496 → 4,496 | 4,496 → 4,496 |
| Unassisted MuJoCo success / 100 | 4 → 4 | 6 → 6 |
| Terminal IK failures | 29 → 0 | 38 → 0 |
| Failed IK attempts | 32,656 → 55,923 | 13,872 → 47,293 |
| Episodes with confirmed grasp | 3 → 2 | 2 → 0 |
| Episodes with retained lift | 0 → 0 | 0 → 0 |

## EAI failure analysis

* Both profiles recovered chopping vegetables and VirtualHome 429_2. The [recovery replay](RECOVERY32.md) found alternative bindings for the casserole and the washing goal. Neither recovery reproduced the demonstration exactly. Legacy native scoring gave 375 standalone and 390 joint. The table uses the independent observed-state scorer.
* Both profiles failed on exactly the same 21 BEHAVIOR training tasks. Eleven have directly accepted demonstrations and ten demonstrations fail the terminal goal. All 21 had proposals in the [bounded replay](recovery32_search.jsonl), from six for packing a child's bag to 322 for assembling gift baskets and filling an Easter basket. The remaining problem is finding a complete accepting sequence among those proposals. For instance, the basket task requires simultaneous item assignments across baskets. Record which predicates remain false at each candidate end and prioritize successors that preserve satisfied assignments. Audit the ten reference conflicts separately before changing goal semantics.
* [Standalone changes](native33_eai_changes.csv) concentrate on training rows. Exact matches went from 140 to 56 of 350 with 86 losses and two gains. In 21 losses the first divergence replaced right_grasp with find, and six replaced walk with find. Mean training prediction length rose from 25.3 to 31.8 labels. Validation lost three matches and gained four. The new selector used epoch 2 instead of the previous final epoch 5. Validation exact counts by epoch were 15, 16, 14, 16 and 15. Selection and decoding changed together. Rescoring both checkpoints under the same decoder would isolate the selection effect.
* Joint exact IDs stayed fixed. All 508 planner and 447 controller tensors matched the prior joint run at each of five corresponding epochs. Of 415 previously generated EAI plans, 413 remained identical. The two additional successes are consistent with the shared decoding changes. Repeating the same training recipe produced no new joint weights.

## VLABench planning

Standalone gained 70 exact plans and lost 67. Joint repeated all 4,496 generated plans. On generated mismatches the ordered skills were correct but arguments differed in 1,471 standalone and 1,331 joint plans. Skill sequences differed in 200 and 180 respectively. Check entity selection first. Both missed every select_drink, select_fruit_spatial and add_condiment_spatial reference. The chemistry experiment also missed all 100, with 12 predicted steps versus nine expected. Both hit the 10,000-expansion limit on hammer_nail_and_hang_picture examples 45, 46, 68 and 78. Static validity is independent of robot execution.

## Physical failure analysis

All 200 unassisted simulator episodes were valid. Each profile succeeded on exactly its previous seeds. Joint added painting 7110 and tube 3069 to the four standalone successes. The installed VLABench select_chemistry_tube_series.py configures only not_contain for the tube and its original rack. Seven successes across the two profiles met this condition. The other three were painting button presses. None of the ten recorded a confirmed grasp. The logs do not establish how each tube left the rack.

* Every former terminal IK failure became a 400-step timeout. All 96 standalone and 94 joint failures exhausted the step budget. Alternative motions enabled further execution, with 16,951 and 10,309 logged IK recoveries and substantially more failed solver attempts. Track distance improvement per retry and change approach when progress stalls.
* Across the 90 episodes with grasp measurements per profile, median closest distance was 24.9 cm standalone and 30.4 cm joint. Only two and five respectively came within 5 cm. In 70 of 87 standalone and 61 of 86 joint measured failures, median executed position error in the saved trace was below 1 cm while the closest recorded grasp distance over the entire episode exceeded 10 cm. These traces cover only the last 64 entries. This pattern warrants comparing the learned target, projected command and object keypoint in one coordinate frame before tuning the IK solver further.
* Six standalone and eight joint episodes had any reported grasp contact. The [new confirmation rule](RECOVERY32.md) requires sustained opposing finger contacts, so the prior counts used a weaker test. Joint poker 8118 had 194 contact samples, with no opposed contacts in the saved tail. No joint episode qualified.
* Only standalone flower 1058 and 1059 confirmed. In 1058 all five acquisitions lost opposition and recorded object height gain peaked below 3 mm in the event windows. In 1059 the object was already about 9.8 cm above initial height on first confirmation. Two acquisitions lost contact and two stalled with opposed contacts at steps 208 and 239. Height alone cannot demonstrate transport with the hand. Check slip and hand-relative movement from acquisition through lift before permitting release.

## Execution and evidence

Agent Studio submitted 21 native jobs via the Chrome GUI. All completed after a temporary SSH interruption. Each launch verified an idle GPU. The [device audit](native33_devices.json) records zero utilization and at most 1 MiB used at launch. Only physical GPUs 0, 5 and 6 were eligible and all three were free at the post-run check. The [run manifest](native33_native_comparison.json) includes snapshot, arguments, PIDs, logs, paired outcomes and per-task counts. All 5,038 comparison keys matched and all 200 [physical records](native33_control.csv) matched Studio events by task, step count, validity and success.

| Completed training | Physical GPU | Container PID | Updates | Remote log |
|---|---:|---:|---:|---|
| Joint | 0 | 236929 | 3,850 | ~/.agent-studio/jobs/627021cc444252ac96d577a0f663d4b6/log |
| EAI | 6 | 237247 | 1,750 | ~/.agent-studio/jobs/ca904e204ef25cd78234115c23f11349/log |
| VLABench planner | 5 | 238425 | 264 | ~/.agent-studio/jobs/95e35823260e5760af39b7bfbd83b1fb/log |
| VLABench controller | 5 | 240671 | 1,750 | ~/.agent-studio/jobs/8df1a9bf66bd59fb9b76c303f897a8d0/log |
