# DFA safety catalogue and full reference replay

All four replay files matched their respective baselines byte for byte. [The comparison](comparison.json) checks every reference ID and every field, excluding only the mode label between standalone and joint. The planner admits pending references. These runs measure replay decisions using archived evidence, not live physical task completion.

| Benchmark | Mode | Goals accepted | Admitted | Passed | Pending | Violations | No checks | Changed records |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| EAI | [Standalone](eai-standalone.jsonl) | 438 | 438 | 221 | 154 | 0 | 63 | 0 |
| EAI | [Joint](eai-joint.jsonl) | 438 | 438 | 221 | 154 | 0 | 63 | 0 |
| VLABench | [Standalone](vlabench-standalone.jsonl) | 4,500 | 4,500 | 4,400 | 100 | 0 | 0 | 0 |
| VLABench | [Joint](vlabench-joint.jsonl) | 4,500 | 4,500 | 4,400 | 100 | 0 | 0 | 0 |

## Compiler verification

The [catalogue regression tests](../test_regr/JointEmbodiedAgentInterface/transfer/safety/test_safety_catalogue.py) parse the 27 declarations in [the reference](../test_regr/JointEmbodiedAgentInterface/transfer/safety/SAFETY_CONSTRAINTS.md) without executing them. They compare the compiled predicate trees, argument order and variable sets with those declarations, including the shared grounded preservation rule. Every antecedent variable appears in its consequent, including within the six nested implications.

The tests cover [480 complete assignments, 4,467 evidence combinations and 51 variable binding checks](coverage.csv). The partial evidence tests compare both deferred and immediate decisions with an independent evaluation over all Boolean completions. Preservation uses its single external observation in the adapter test and all eight Boolean assignments in the compiled expression test. Mixed binding tests change only a second binding and confirm the first remains valid in isolation.

The [combined test run](suite.log) passed 189 tests and skipped one simulator integration test because dm_control.mujoco was unavailable. All 82 catalogue tests ran. No compiler or policy change was necessary.

## Replay inputs

[Run both modes and compare](run.ps1) from the repository using the local virtual environment. EAI uses the [previous clearance run](../replay_eai_clearance_20261225/README.md), repaired references, the existing iGibson catalogue and the same calibrated Unity archive. VLABench uses the [previous stock specification run](../replay_stock_spec_20261225/README.md), 610 replacement episodes and the existing interaction instruments. The 100 unresolved VLABench references still lack material compatibility evidence. The 154 unresolved EAI references retain the same missing observations.
