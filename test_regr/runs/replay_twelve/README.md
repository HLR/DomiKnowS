# DomiKnowS shared obligations 28–39

The benchmark-compatible CPU replay checked reference plans through EOS. It measured symbolic acceptance. No model was trained and no physical simulation was required.

| Domain | Standalone | Joint | Changed results | Changed transitions per mode |
|---|---:|---:|---:|---:|
| EAI | 427/438 | 427/438 | 0 | 0/4,689 |
| VLABench | 4,500/4,500 | 4,500/4,500 | 0 | 0/10,770 |

EAI accepted 338/338 VirtualHome and 89/100 BEHAVIOR references. The 11 unsatisfied final goals failed at their previous positions. Visual plans span 45 tasks. Operation-sequence hashes for all 4,500 matched. Transition fingerprints compare signed facts, hand contents, milestones and performed operations. The baseline is the preceding [source-identity run](../replay_shared_effects_20261226/README.md).

## Separate checks

* [Shared decisions](decisions.json) passed 2,076 independently computed cases covering all twelve patterns. [Ablation tests](ablation2.log) disabled one logical decision at a time and verified the expected outcome change. Three additional tests cover 576 partial-rank and tie cases and signed contradictions with and without a hand callback.
* [EAI effects](eai_semantic.json) matched in 3,304/3,350 synthetic transitions. The 46 changed cases previously established reflexive relations. The new effects preserve the unrelated holds and remove the reflexive writes.
* [VLABench](semantic.json) matched on 11,125 ordinal, articulation, operation and completion comparisons. [Additional comparisons](differential.json) matched on 800 poker, 1,800 physics and 27 evidence cases. The default visual observations contain none of these three selection or evidence blocks.
* [Test outcomes](tests.json) list 422 passes and one optional live articulation simulator skip across [core](suite2.log), [additional](extra.log) and [ablation](ablation2.log) suites. Preliminary logs without the 2 suffix for the core and ablation runs predate the capacity rule registration fix.

## Recheck

Run `python -m replay_twelve.verify` from the repository root to verify the stored [EAI](eai.json) and [VLABench](vlabench.json) joins, semantic comparisons and test counts. The replay wrapper instruments the standard framework runner. To regenerate a replay, use `python -m replay_twelve.trace standalone replay_twelve/standaloneeai.jsonl --domain eai --profile benchmark-compatible` with the corresponding mode and domain.

The auxiliary rules use [obligations.py](../../../domiknows/embodiedAgent/obligations.py) and [grounded_facts.py](../../../domiknows/generation/grounded_facts.py). Python binds facts, invokes compiled DomiKnowS expressions and materializes their outputs. The shared patterns include domain-specific bindings. EAI uses hand preferences and SimpleTL witness selection. VLABench retains its official one-based ordinal rule.
