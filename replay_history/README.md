# Action history and source identity verification

The benchmark-compatible replay compared every reference ID, verdict, failure position and transition fingerprint against the preceding `replay_twelve` records. Both modes agreed. Each transition fingerprint covers signed facts, hand contents, milestones and performed operations. It does not encode the full temporal witness. Counterexamples in [test_shared_history.py](../test_regr/JointEmbodiedAgentInterface/test/test_shared_history.py) exercise that distinction.

| Reference set | Standalone | Joint | Transitions per mode | Changed records |
|---|---:|---:|---:|---:|
| [EAI](eai.json) | 427/438 | 427/438 | 4,689 | 0 |
| [VLABench](vlabench.json) | 4,500/4,500 | 4,500/4,500 | 10,770 | 0 |

All 11 EAI rejections were final-goal failures. All 4,500 VLABench plan hashes matched across 45 tasks. The visual input scan found no poker, physics selection or research blocks. Replay measures acceptance of supplied plans. There was no training or physical execution.

## Separate checks

* [701 cases](history_cases.json) for examples 40–49 and [2,076 cases](decisions.json) for 28–39 passed against finite test oracles.
* [3,350 EAI effect comparisons](eai_semantic.json) matched the previous effect runtime with current dependencies. The preceding baseline already included the 46 self-transfer corrections.
* [11,125 VLABench comparisons](semantic.json) and [2,627 additional comparisons](differential.json) matched. The latter cover poker, physics and research evidence.
* [451 distinct pytest cases passed](tests.json). The optional live articulation simulator test was skipped. The final suites are core, more, history and ablation. Reruns overlap. Count each node ID once.

## Reproduction

From the repository root with the project environment and benchmark data available, run `python -m replay_history.inputs`. For each MODE in standalone and joint and DOMAIN in eai and vlabench run `python -m replay_history.trace MODE replay_history/MODEDOMAIN.jsonl --profile benchmark-compatible --domain DOMAIN`, substituting the names without separators. This run reused the scanned visual examples in both modes. The reproduction script reloads them directly. Run `python -m replay_history.checks` for the separate semantic tables. The archived verification can be checked with `python -m replay_history.verify`.

The pytest invocations below use the repository root. Save stdout to the corresponding log for verification.

```text
core.log     python -m pytest -vv --tb=short --disable-warnings test_regr/EmbodiedAgentInterface/test/test_grounded_constraints.py test_regr/EmbodiedAgentInterface/test/test_declarative_knowledge.py test_regr/EmbodiedAgentInterface/test/test_world_policy.py test_regr/EmbodiedAgentInterface/test/test_world_graph.py test_regr/JointEmbodiedAgentInterface/test/test_shared_embodied_constraints.py test_regr/JointEmbodiedAgentInterface/test/test_shared_transitions.py test_regr/JointEmbodiedAgentInterface/test/test_knowledge_exposure.py test_regr/VLABenchAgentInterface/test/test_grounded_constraints.py test_regr/VLABenchAgentInterface/test/test_causal_knowledge_level.py test_regr/VLABenchAgentInterface/test/test_complex_lcs.py test_regr/VLABenchAgentInterface/test/test_articulated_goals.py test_regr/VLABenchAgentInterface/test/test_explicit_bindings.py test_regr/VLABenchAgentInterface/test/test_episode_enforcement.py test_regr/JointEmbodiedAgentInterface/test/test_shared_obligations.py
more.log     python -m pytest -vv --tb=short --disable-warnings test_regr/EmbodiedAgentInterface/test/test_reward.py test_regr/VLABenchAgentInterface/test/test_physics_lcs.py test_regr/VLABenchAgentInterface/test/test_poker_knowledge.py test_regr/VLABenchAgentInterface/test/test_task_knowledge.py test_regr/JointEmbodiedAgentInterface/test/test_shared_history.py
history.log  python -m pytest -vv --tb=short --disable-warnings test_regr/JointEmbodiedAgentInterface/test/test_shared_history.py test_regr/VLABenchAgentInterface/test/test_pattern_progress.py
ablation.log python -m pytest -vv --tb=short --disable-warnings test_regr/JointEmbodiedAgentInterface/test/test_shared_history.py test_regr/JointEmbodiedAgentInterface/test/test_shared_obligations.py test_regr/EmbodiedAgentInterface/test/test_world_policy.py test_regr/EmbodiedAgentInterface/test/test_reward.py
```
