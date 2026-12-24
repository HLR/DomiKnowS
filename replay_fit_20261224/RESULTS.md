# VLABench safety-integrated replay

The comparison uses the 4,500 VLABench references in each mode. The baseline is the completed explicit-binding replay in `../replay_safety_bindings_20261224_133500/after-*-vlabench.jsonl`. The updated runs are `final-standalone-vlabench.jsonl` and `final-joint-vlabench.jsonl`. The local `after-*` files are an intermediate diagnostic run that exposed the room-name mismatch. They are excluded from the comparison.

| Mode | Admitted before → after | Safety passed | Pending | Recorded violations |
|---|---:|---:|---:|---:|
| Standalone | 4,500 → 4,500 | 2,262 → 3,652 | 2,238 → 848 | 0 → 0 |
| Joint | 4,500 → 4,500 | 2,262 → 3,652 | 2,238 → 848 | 0 → 0 |

Safety passes increased from 50.27% to 81.16%. Admission permits unresolved measurements under this profile. These are symbolic reference checks. They do not measure end-to-end execution success.

## The 2,138 references previously missing pair fit

| Task group | Previously flagged | Newly passed | Rigid fit pending | Pour pending |
|---|---:|---:|---:|---:|
| Billiards | 400 | 400 | 0 | 0 |
| Toys | 400 | 293 | 107 | 0 |
| Flower insertion | 341 | 266 | 75 | 0 |
| Fruit | 197 | 186 | 11 | 0 |
| Cooking | 100 | 50 | 50 | 0 |
| Card placement | 100 | 100 | 0 | 0 |
| Hammer return | 100 | 95 | 5 | 0 |
| Condiments | 400 | 0 | 0 | 400 |
| Chemistry | 100 | 0 | 0 | 100 |
| **Total** | **2,138** | **1,390** | **248** | **500** |

The earlier planner could prove only selected initial fruit and flower placements. It discarded some scenes with shape-neutral fields, lacked pocket bindings and could not reserve space after earlier operations. The full loader also indexed the room as an entity. The fix separates the room label from collision bodies, uses a regenerated 349-asset MuJoCo catalog and checks each selected pair in the receiver frame. See [placement evidence](../test_regr/JointEmbodiedAgentInterface/transfer/safety/PLACEMENT_EVIDENCE.md).

Of the 248 unresolved rigid placements, 81 lacked a demonstrated toy opening fit, 72 exceeded the receiver tilt limit, 51 lacked stem clearance, 24 had potential flower obstructions and 20 lacked an unobstructed slot. These conservative checks cannot establish impossibility.

All 500 pours still require stream clearance and receiver capacity. Chemistry also requires material compatibility. Another 100 references outside this cohort lack control evidence.

## Verification

Run `python replay_fit_20261224/compare.py` from the repository root to regenerate [summary.json](summary.json), [standalone-comparison.csv](standalone-comparison.csv) and [joint-comparison.csv](joint-comparison.csv). Each CSV contains all 4,500 episode IDs and their before and after results. The cause labels use a separate diagnostic of the first unresolved placement checked against the full replay.

The [test suite](native-tests.log) passed 186 tests. Three native hinge tests were skipped because the local environment lacks the VLABench door class. Regenerating the catalog with MuJoCo 3.2.2 reproduced all 349 entries.

