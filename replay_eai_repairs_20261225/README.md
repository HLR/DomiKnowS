# EAI reference replay

Each run used all 100 BEHAVIOR and 338 VirtualHome tasks. The previous results come from the EAI rows in [the previous replay](../replay_document_bindings_20261225/). The new runs use [behavior-repaired-v1](../test_regr/EmbodiedAgentInterface/scenes/reference_repairs.md). Only files prefixed with `final-` are the completed corrected runs.

| Run | Previous admitted | Corrected admitted | Changed records | Unexpected changes | Differences from standalone |
|---|---:|---:|---:|---:|---:|
| [bench-standalone](final-bench-standalone.jsonl) | 427 | 438 | 11 | 0 | 0 |
| [bench-joint](final-bench-joint.jsonl) | 427 | 438 | 11 | 0 | 0 |
| [safe-standalone](final-safe-standalone.jsonl) | 425 | 438 | 13 | 0 | 0 |
| [safe-joint](final-safe-joint.jsonl) | 425 | 438 | 13 | 0 | 0 |

The safety profile admits pending cases. In both modes, safety passes stayed at 70, pending rose from 292 to 305 and 63 had no applicable checks. All 13 changed references are pending. Policy hashes were unchanged. This measures corrected input replay, with no training or physical execution of the repaired plans.

## Changed references

Clause numbers refer to the original goal, starting at 1. See [the clause checks](clauses.json), [the two upstream targets](source_goals.json), [native reset readings](resets.log) and [full safety evidence](by-case.json).

| Task | Previous failure | Correction |
|---|---|---|
| cleaning sneakers | Goal 8 | The table supports the floor-relative placement of the shoes. Use its measured floor relation. |
| cleaning high chair | target_admits_action | Clean the chair in place with the paper towel. The chair is ineligible for assisted grasp. |
| serving a meal | Goal 9, 10 | Place the two salads beside different plates. The soup spoon, bread and cake pairings stay unchanged. |
| filling a Christmas stocking | Goal 3 | Keep the first candy placement for each stocking. Remove the four duplicate transfers. |
| rearranging furniture | Goal 3 | The upstream furniture goal contains only the two lamp and one seat adjacency clauses. |
| cleaning bedroom | Goal 6 | Move the vacuum beside the bed after cleaning the cabinets. |
| sorting groceries | Goal 8 | Use one refrigerated carrot as the neighbor for the other two. |
| packing child s bag | Goal 1 | Place the packed bag beside the bed. |
| thawing frozen food | Goal 1 | Place the date container beside fish 0 as specified by the target. |
| laying wood floors | Goal 2 | Use two floor anchors and put one board beside each. |
| making tea | cutting_setup_ready | Set the lemon on the observed kitchen table before using the knife. Heat the tea last. |
| organizing school stuff | Goal 1 | The upstream school goal relates the folder and book to the backpack separately. |
| storing the groceries | Goal 3, 6, 9, 12, 15 | Inside each container, place the second item beside the first item of its kind. |
