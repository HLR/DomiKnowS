# Interval evidence and action history, examples 74-85

[Shared rule definitions](../domiknows/embodiedAgent/interval_lcs.py) |
[Integration regressions](../test_regr/JointEmbodiedAgentInterface/test/test_shared_intervals.py) |
[Finite oracles](interval_cases.py) |
[Downstream ablations](composed.py)

## Reference replay

The comparator joins by unique task or episode ID against [the replay through example 73](../replay_binding/README.md).
It compares verdicts, failure positions and the entire recorded sequence of transition fingerprints.
Each fingerprint covers signed facts, hand contents, milestones and performed-action membership.
The new ordered event records have separate semantic tests because the earlier replay did not store them.
Task coverage can inspect a submitted step independently of its execution verdict.
A failed operation cannot contribute to committed history. The world verifier tests these conditions separately.
Both modes see the same supplied plans. These measurements do not measure learned generation or simulator execution.

- [EAI](eai.json) has 438 published references and 4,689 transitions per mode. Both decoders accept 427.
  All 11 remaining failures are final goals. [Scoring](score.json) independently runs the published goal and initial observation through the shared evaluator.
- The [partial profile](partial_score.json) yields 416/438 in each mode. A narrower evidence declaration leaves 11 more goals unproved. It is a sensitivity check, separate from benchmark coverage.
- [VLABench](vlabench.json) has 4,500 visual references across 45 tasks and 10,770 transitions per mode.
  The input scan checks operation-sequence hashes for all episodes. The visual replay has no poker, physics or research blocks.
  Default resource policy permits an unknown hand. Set strict_resources to true inside planning_facts to require evidence. Both policies have decoder and verifier counterexamples.

## Separate semantic checks

[3,239 interval cases](interval_cases.json) include exact-count oracles that enumerate all completions of rows with up to five observations.
Seventeen isolated equation removals changed 34 truth-table decisions.
[18 downstream probes](composed.json) separately test all 17 equations and binding_ready with each rule active, disabled and restored.
They do not estimate accuracy changes on the full datasets.
Earlier shared suites cover 8,131 cases. Separate comparisons exercise 3,350 EAI effects and 13,752 VLABench decisions.
[Pytest manifest](tests.json) records each distinct test once. The only optional skip requires a live simulator.

## Reproduction

Run from the repository root in the project environment. Use MODE once for standalone and once for joint.
The paired EAI driver rebuilds the observation context for each coverage policy.
Only MODEeai_final.jsonl and MODEvlabench_verified.jsonl supply the benchmark comparison.
MODEeai.jsonl holds the partial-observation sensitivity run. Earlier visual logs and intermediate traces are excluded.

```text
python -m replay_interval.inputs
python -m replay_interval.trace MODE replay_interval/MODEeai_final.jsonl --profile benchmark-compatible --domain eai --both-profiles
python -m replay_interval.trace MODE replay_interval/MODEvlabench_verified.jsonl --profile benchmark-compatible --domain vlabench
python -m replay_interval.score
python -m replay_interval.score --partial
python -m replay_interval.checks
python -m pytest -vv --tb=short --disable-warnings test_regr/VLABenchAgentInterface/test/test_physics_lcs.py test_regr/VLABenchAgentInterface/test/test_poker_knowledge.py test_regr/VLABenchAgentInterface/test/test_task_knowledge.py test_regr/VLABenchAgentInterface/test/test_pattern_progress.py > replay_interval/morevisual.log
python -m pytest -vv --tb=short --disable-warnings test_regr/VLABenchAgentInterface/test/test_grounded_constraints.py test_regr/VLABenchAgentInterface/test/test_causal_knowledge_level.py test_regr/VLABenchAgentInterface/test/test_complex_lcs.py test_regr/VLABenchAgentInterface/test/test_articulated_goals.py test_regr/VLABenchAgentInterface/test/test_explicit_bindings.py test_regr/VLABenchAgentInterface/test/test_episode_enforcement.py > replay_interval/morecore.log
python -m pytest -vv --tb=short --disable-warnings test_regr/EmbodiedAgentInterface/test/test_grounded_constraints.py test_regr/EmbodiedAgentInterface/test/test_declarative_knowledge.py test_regr/EmbodiedAgentInterface/test/test_world_policy.py test_regr/EmbodiedAgentInterface/test/test_world_graph.py test_regr/JointEmbodiedAgentInterface/test/test_shared_embodied_constraints.py test_regr/JointEmbodiedAgentInterface/test/test_shared_transitions.py test_regr/JointEmbodiedAgentInterface/test/test_knowledge_exposure.py test_regr/JointEmbodiedAgentInterface/test/test_shared_obligations.py test_regr/JointEmbodiedAgentInterface/test/test_shared_execution.py test_regr/JointEmbodiedAgentInterface/test/test_shared_history.py test_regr/EmbodiedAgentInterface/test/test_reference_repairs.py test_regr/generation/test_rule_certainty.py test_regr/EmbodiedAgentInterface/test/test_reward.py > replay_interval/finalrepeat.log
python -m pytest -vv --tb=short --disable-warnings test_regr/JointEmbodiedAgentInterface/test/test_shared_bindings.py > replay_interval/finalbindings.log
python -m pytest -vv --tb=short --disable-warnings test_regr/JointEmbodiedAgentInterface/test/test_shared_intervals.py > replay_interval/intervals.log
python -m pytest -vv --tb=short --disable-warnings test_regr/VLABenchAgentInterface/test/test_readable_knowledge.py > replay_interval/readable.log
python -m replay_interval.verify
```
