# Verified bindings, negation and completion

[Compiled rules](../domiknows/embodiedAgent/binding_lcs.py) · [Integration tests](../test_regr/JointEmbodiedAgentInterface/test/test_shared_bindings.py) · [Independent oracles](binding_cases.py)

## Benchmark-compatible reference replay

| Dataset | Standalone | Joint | Recorded transitions per mode | Changed records |
|---|---:|---:|---:|---:|
| [EAI](eai.json) | 427/438 | 427/438 | 4,689 | 0 |
| [VLABench](vlabench.json) | 4,500/4,500 | 4,500/4,500 | 10,770 | 0 |

The baseline is [the preceding execution replay](../replay_execution/README.md). Each record was joined by ID and compared on verdict, failure index and per-operation fingerprints of signed facts, hand contents, milestones and performed operations. All 11 EAI rejections were final-goal failures. The 4,500 visual plan hashes cover 45 tasks. The visual input scan found no poker selection, physics selection or research evidence blocks. These runs measure acceptance of supplied plans. They do not measure learned planning or simulator performance.

## EAI observation profiles

The benchmark-compatible EAI records use the suffix `eai_final.jsonl`. [Scoring](score.json) used published goals and initial observations. All 438 per-task scores agreed with both decoders.

The first run applied the partial-observation profile to all scenes. Both modes accepted 416/438. The [11 additional failures](partial_review.txt) involve exact counts or negative goals in BEHAVIOR. This run is preserved as `standaloneeai.jsonl`, `jointeai.jsonl` and [partial scoring](partial_score.json). The profile also failed a repaired-reference check. The complete EAI suite passed after separating stored-scene semantics from live and partial observations.

The stored BEHAVIOR snapshot profile treats inside, ontop, nextto, under, onfloor, touching, stained and dusty as complete, along with the binary switch defaults. This is a declared modeling assumption for the benchmark. Missing spatial observations stay unknown in partial inputs. Set `closed_world_predicates` when preparing a goal to declare coverage explicitly.

## Independent tests

* [2,427 new semantic cases](binding_cases.json) cover examples 62–73. Each of the 24 new declarations was ablated on every row of its own truth table and restored. In total 74 truth-table decisions changed. These are isolated rule checks.
* [2,927 execution cases](execution_cases.json), [701 history cases](history_cases.json) and [2,076 earlier decisions](decisions.json) passed. The [3,350 EAI effect cases](eai_semantic.json) compare against the previous effect runtime with current dependencies.
* VLABench compared [11,125 task and articulation cases](semantic.json) and [2,627 poker, physics and evidence cases](differential.json) with the historical revision recorded in those files.
* [Final pytest manifest](tests.json) records 501 unique passes and one skip for the optional live articulation simulator. The verifier checks the entire preceding manifest and the new counterexamples.

## Reproduction

Use the repository root and project environment. Run `python -m replay_binding.inputs` to scan inputs. The measured run reused locally scanned visual examples. The reproduction script loads them directly. Replace MODE with standalone or joint and run each replay in both modes. The optional profile flag reproduces the narrower coverage setting for sensitivity testing.

```text
python -m replay_binding.trace MODE replay_binding/MODEeai_final.jsonl --profile benchmark-compatible --domain eai
python -m replay_binding.trace MODE replay_binding/MODEvlabench.jsonl --profile benchmark-compatible --domain vlabench
python -m replay_binding.trace MODE replay_binding/MODEeai.jsonl --profile benchmark-compatible --domain eai --partial
python -m replay_binding.score
python -m replay_binding.score --partial
python -m replay_binding.checks
python -m replay_binding.verify
```

The measured binding tables ran separately via `python -m replay_binding.binding_cases`, now included in checks. To regenerate pytest logs redirect each invocation to the named log in this directory before running verify.

```text
visual.log   python -m pytest -vv --tb=short --disable-warnings test_regr/VLABenchAgentInterface/test/test_physics_lcs.py test_regr/VLABenchAgentInterface/test/test_poker_knowledge.py test_regr/VLABenchAgentInterface/test/test_task_knowledge.py test_regr/VLABenchAgentInterface/test/test_pattern_progress.py
vcore.log    python -m pytest -vv --tb=short --disable-warnings test_regr/VLABenchAgentInterface/test/test_grounded_constraints.py test_regr/VLABenchAgentInterface/test/test_causal_knowledge_level.py test_regr/VLABenchAgentInterface/test/test_complex_lcs.py test_regr/VLABenchAgentInterface/test/test_articulated_goals.py test_regr/VLABenchAgentInterface/test/test_explicit_bindings.py test_regr/VLABenchAgentInterface/test/test_episode_enforcement.py
repeat.log   python -m pytest -vv --tb=short --disable-warnings test_regr/EmbodiedAgentInterface/test/test_grounded_constraints.py test_regr/EmbodiedAgentInterface/test/test_declarative_knowledge.py test_regr/EmbodiedAgentInterface/test/test_world_policy.py test_regr/EmbodiedAgentInterface/test/test_world_graph.py test_regr/JointEmbodiedAgentInterface/test/test_shared_embodied_constraints.py test_regr/JointEmbodiedAgentInterface/test/test_shared_transitions.py test_regr/JointEmbodiedAgentInterface/test/test_knowledge_exposure.py test_regr/JointEmbodiedAgentInterface/test/test_shared_obligations.py test_regr/JointEmbodiedAgentInterface/test/test_shared_execution.py test_regr/JointEmbodiedAgentInterface/test/test_shared_history.py test_regr/EmbodiedAgentInterface/test/test_reference_repairs.py test_regr/generation/test_rule_certainty.py test_regr/EmbodiedAgentInterface/test/test_reward.py
bindings.log python -m pytest -vv --tb=short --disable-warnings test_regr/JointEmbodiedAgentInterface/test/test_shared_bindings.py
```
