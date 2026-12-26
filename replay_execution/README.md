# Execution constraints 50–61

[Declarations](../domiknows/embodiedAgent/execution_lcs.py) · [Integration tests](../test_regr/JointEmbodiedAgentInterface/test/test_shared_execution.py) · [Independent test oracles](execution_cases.py)

## Benchmark-compatible reference replay

| Dataset | Standalone | Joint | Recorded transitions per mode | Changed records |
|---|---:|---:|---:|---:|
| [EAI](eai.json) | 427/438 | 427/438 | 4,689 | 0 |
| [VLABench](vlabench.json) | 4,500/4,500 | 4,500/4,500 | 10,770 | 0 |

The baseline is [the preceding replay](../replay_history/README.md). The comparison joins IDs and compares verdicts, failure indices and per-operation fingerprints of signed facts, holdings, milestones and performed operations. All 11 EAI rejections were final-goal failures. The 4,500 operation-sequence hashes cover 45 tasks. The visual input scan found no poker selection, physics selection or research evidence blocks. These runs measure acceptance of supplied plans. They do not measure learned planning or simulator performance.

## Separate verification

- [Observed scoring](score.json) scored 438 published EAI goals from their initial scenes using the supplied actions. All 427 successes and 11 failures agreed with both decoders. Separate negative-affordance tests reject forbidden opening and pouring even when goal recall is 1.0.
- [Execution tables](execution_cases.json) include 2,927 cases. Each of 23 switches was independently disabled on every row of its own truth table and restored. In total 532 truth-table decisions changed. These are rule projections, not changes to benchmark plans.
- [History](history_cases.json) and [earlier decisions](decisions.json) cover 701 and 2,076 cases. [EAI effect runtime](eai_semantic.json) matched all 3,350 cases with the previous runtime using current dependencies.
- VLABench compared [11,125 task and articulation cases](semantic.json) and [2,627 poker, physics and evidence cases](differential.json) with the historical source revision recorded in those files. These compare detailed requirements. The new incomplete-evidence regression independently checks the monitor summary.
- [Pytest results](tests.json) contain 484 distinct passes and one optional live articulation simulator skip. The initial core run loaded the earlier temporal guard. Its custom-operator regression passed on rerunning the whole policy test file after correction. The verifier retains the latest result per test ID and checks coverage against the previous test manifest.

## Reproduction

Run from the repository root using the project Python environment. Run `python -m replay_execution.inputs` to audit visual inputs. The measured replay reused those locally scanned examples across both decoders. The reproduction script reloads the same dataset directly. Run each mode below with MODE replaced by standalone or joint.

```text
python -m replay_execution.trace MODE replay_execution/MODEeai_final.jsonl --profile benchmark-compatible --domain eai
python -m replay_execution.trace MODE replay_execution/MODEvlabench.jsonl --profile benchmark-compatible --domain vlabench
python -m replay_execution.score
python -m replay_execution.checks
python -m replay_execution.verify
```

For fresh pytest logs, redirect each command to the named file in this directory before running verify. The tests use CPU execution. The recorded execution tables were run separately using `python -m replay_execution.execution_cases`, now included in checks.

```text
core.log     python -m pytest -vv --tb=short --disable-warnings test_regr/EmbodiedAgentInterface/test/test_grounded_constraints.py test_regr/EmbodiedAgentInterface/test/test_declarative_knowledge.py test_regr/EmbodiedAgentInterface/test/test_world_policy.py test_regr/EmbodiedAgentInterface/test/test_world_graph.py test_regr/JointEmbodiedAgentInterface/test/test_shared_embodied_constraints.py test_regr/JointEmbodiedAgentInterface/test/test_shared_transitions.py test_regr/JointEmbodiedAgentInterface/test/test_knowledge_exposure.py test_regr/VLABenchAgentInterface/test/test_grounded_constraints.py test_regr/VLABenchAgentInterface/test/test_causal_knowledge_level.py test_regr/VLABenchAgentInterface/test/test_complex_lcs.py test_regr/VLABenchAgentInterface/test/test_articulated_goals.py test_regr/VLABenchAgentInterface/test/test_explicit_bindings.py test_regr/VLABenchAgentInterface/test/test_episode_enforcement.py test_regr/JointEmbodiedAgentInterface/test/test_shared_obligations.py test_regr/EmbodiedAgentInterface/test/test_reward.py test_regr/JointEmbodiedAgentInterface/test/test_shared_history.py
visual2.log  python -m pytest -vv --tb=short --disable-warnings test_regr/VLABenchAgentInterface/test/test_physics_lcs.py test_regr/VLABenchAgentInterface/test/test_poker_knowledge.py test_regr/VLABenchAgentInterface/test/test_task_knowledge.py test_regr/VLABenchAgentInterface/test/test_pattern_progress.py -x
target.log   python -m pytest -vv --tb=short --disable-warnings test_regr/JointEmbodiedAgentInterface/test/test_shared_execution.py
repeat.log   python -m pytest -vv --tb=short --disable-warnings test_regr/JointEmbodiedAgentInterface/test/test_shared_execution.py test_regr/JointEmbodiedAgentInterface/test/test_shared_history.py test_regr/JointEmbodiedAgentInterface/test/test_shared_obligations.py test_regr/EmbodiedAgentInterface/test/test_world_policy.py test_regr/EmbodiedAgentInterface/test/test_reference_repairs.py
rerun.log    python -m pytest -vv --tb=short --disable-warnings test_regr/generation/test_rule_certainty.py test_regr/EmbodiedAgentInterface/test/test_grounded_constraints.py test_regr/VLABenchAgentInterface/test/test_grounded_constraints.py
```
