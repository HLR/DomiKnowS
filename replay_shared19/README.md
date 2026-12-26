# Cross-domain constraints

[LC declarations and bindings](../domiknows/embodiedAgent/shared_lcs.py) ·
[Regression examples](../test_regr/JointEmbodiedAgentInterface/test/test_shared_cross_domain.py) ·
[EAI replay](eai.json) · [VLABench replay](vlabench.json)

The numbered examples refer to the [shared inventory](https://docs.google.com/document/d/1bcI-WvJraT8wpOF30V3S66cRjIAC2PfEd6UopzmDDFU/edit?tab=t.0).
They specialize existing constraints. The 19 numbers are neither new benchmark tasks nor additional replay observations.

| Examples | Declaration or projection | Binding |
|---|---|---|
| 29 | undominated, preferred | Source priority and poker comparison supply their own competitors. |
| 30 | ownership, release_allowed, resource_allowed | Strict and permissive modes differ on unknown hands. Only EAI has the placement receipt exemption. |
| 31 | contact_action, accessible | Both switch directions and touch use the same test. Visual tasks opt in via contacts. |
| 38, 58 | interval_window, ordered_witness, advance_witness | Ordered groups carry all supported end positions into the next clause. |
| 43 | event_identity, receipt, retain_receipt | A receipt includes the hand, action, original arguments and released object. Repeating a visual operation does not waive resource requirements. |
| 46, 56 | sequence, position_proof | A single requested path or alternative paths and a simultaneous cycle apply to both prefix and future steps. |
| 51 | part_exists, part_evidence | A part declaration requires a scene identity, decomposition and a matching part_of fact. |
| 55 | effective_write, expansion_agrees, expansion_proof | A declared expansion checks the signed successor facts for each surviving write. |
| 69, 83 | continuation_root, authorized_resume, resume_binding | A shortened path requires an explicitly authorized acquisition and consumer, plus initial ownership and a matching first operation. |
| 71 | self_transfer, transfer_guard | Source and destination identity determine the self-transfer restriction. |
| 74–77 | signed_witness, covered, interval_covered, count_excluded, count_proven | A covered negative interval and lower/upper count bounds use different proof obligations. |
| 80, 85 | event_visible, record_role, history_member, reset_history | Only committed events contribute. Boundaries expire scoped evidence. |

## Supplying task facts

Both adapters accept a shared_constraints object under planning_facts. Existing tasks do not acquire extra obligations without a declaration. The examples below use scene names and zero-based event offsets. The explicit skill prefix supplies positions only. It cannot certify an action on a particular object.

A visual task can declare an acquisition followed by a placement and exclude pouring during the recorded episode.

```json
{
  "initial_state": {"positive": [["near", "character", "cup"]]},
  "shared_constraints": {
    "contacts": ["pick"],
    "distinct": ["place"],
    "paths": [["pick", "place"]],
    "ordered_groups": [
      [{"action": "pick", "source": "cup"},
       {"action": "place", "source": "cup", "target": "bowl"}],
      [{"action": "pour", "negative": true, "complete": true}]
    ]
  }
}
```

All groups must hold. Within a group a positive clause advances time. A negative clause tests the remaining interval after its predecessor without inventing an event. A clause accepts optional start (inclusive), stop (exclusive), minimum, maximum and reset_on. Omitted stop uses the trace end. Coverage must be declared for a negative or upper-bound proof. The minimum defaults to one. To require zero, specify negative. A task may supply a parts list of objects with part, parent and an optional property. Parts and parents must resolve in the scene.

An EAI task can explicitly authorize a continuation. The ordinary full path remains available subject to the underlying grammar and preconditions.

```json
{
  "initial_state": {"held": {"left": "cup"}},
  "shared_constraints": {
    "paths": [["left_grasp", "left_place_inside"]],
    "resume": [{"path": 0, "source": "cup", "hand": "left",
                "acquisition": "left_grasp", "consumer": "left_place_inside"}]
  }
}
```

The optional cycle field constrains the positions of every candidate path. The EAI adapter also reads required_skill_sequence, skill_cycle and completed_skill_prefix at the planning_facts level. A separately declared mandatory sequence still applies. The EAI scorer accepts the same planning_facts keyword.

An expansion declares signed primitive writes to compare against the actual successor. It does not execute extra actions. Existing VLABench revised skills still run their own primitive transitions.

```json
{
  "shared_constraints": {
    "expansions": [{"action": "open", "steps": [
      {"positive": [["open", "cup"]], "negative": [["closed", "cup"]]}
    ]}]
  }
}
```

## Verified results

[Machine-readable summary](verification.json) · [Verification log](verified.log) · [Focused tests](confirmed_integration.log) · [Regression tests](confirmed.log)

| Replay | Accepted per mode | Transitions per mode | Differences from prior replay |
|---|---:|---:|---:|
| EAI | 427 / 438 | 4,689 | 0 |
| VLABench | 4,500 / 4,500 | 10,770 | 0 |

All 11 EAI failures were final goals. Independent scoring agreed in both modes. The separate partial profile accepted 416 of 438. All 4,500 visual plan hashes across 45 tasks matched. The comparison found no disagreement between modes.

The independent suites cover 11,370 shared cases, 3,350 EAI effects and 13,752 visual decisions. The 18 existing downstream ablations and 25 new probes all changed and restored the expected decision. The final regression run passed 542 tests with the opt-in articulation simulator skipped. All 97 focused tests passed.

## Scope of verification

The reference replay covers supplied plans in the benchmark-compatible profile. It is separate from semantic oracles and downstream ablations. The replay started before the optional interval coverage guard and signed-hand rebinding were finalized. It also preceded normalization of an absent cycle to the empty tuple. The replay binds a tuple for cycles and supplies no new shared task declarations. The direct ownership refactor has identical outputs on all 80 Boolean rows. The focused integration suite and final regression suite run on the final source.

The new integration suite includes 25 removal and restoration probes covering every numbered mapping, nine additional checks that disabled event projections cannot establish absence, and 2,004 partial-count comparisons inside one test. The additional 272 truth table rows include 64 changed and restored outcomes. These totals describe different tests and are not benchmark sample counts.

## Verification

Run the following commands at the repository root using the project Python environment. Run both trace commands once for standalone and once for joint in place of MODE.

```text
python -m replay_shared19.inputs
python -m replay_shared19.trace MODE replay_shared19/MODEeai_final.jsonl --profile benchmark-compatible --domain eai --both-profiles
python -m replay_shared19.trace MODE replay_shared19/MODEvlabench_verified.jsonl --profile benchmark-compatible --domain vlabench
python -m replay_shared19.score
python -m replay_shared19.score --partial
python -m replay_shared19.checks
python -m replay_shared19.shared_cases
python -m pytest -q --tb=short --disable-warnings test_regr/JointEmbodiedAgentInterface/test/test_shared_cross_domain.py --junitxml=replay_shared19/integration.xml
python -m pytest -n 4 --dist load -q -rs --tb=short --disable-warnings test_regr/VLABenchAgentInterface/test/test_physics_lcs.py test_regr/VLABenchAgentInterface/test/test_poker_knowledge.py test_regr/VLABenchAgentInterface/test/test_task_knowledge.py test_regr/VLABenchAgentInterface/test/test_pattern_progress.py  test_regr/VLABenchAgentInterface/test/test_grounded_constraints.py test_regr/VLABenchAgentInterface/test/test_causal_knowledge_level.py test_regr/VLABenchAgentInterface/test/test_complex_lcs.py test_regr/VLABenchAgentInterface/test/test_articulated_goals.py test_regr/VLABenchAgentInterface/test/test_explicit_bindings.py test_regr/VLABenchAgentInterface/test/test_episode_enforcement.py  test_regr/EmbodiedAgentInterface/test/test_grounded_constraints.py test_regr/EmbodiedAgentInterface/test/test_declarative_knowledge.py test_regr/EmbodiedAgentInterface/test/test_world_policy.py test_regr/EmbodiedAgentInterface/test/test_world_graph.py test_regr/JointEmbodiedAgentInterface/test/test_shared_embodied_constraints.py test_regr/JointEmbodiedAgentInterface/test/test_shared_transitions.py test_regr/JointEmbodiedAgentInterface/test/test_knowledge_exposure.py test_regr/JointEmbodiedAgentInterface/test/test_shared_obligations.py test_regr/JointEmbodiedAgentInterface/test/test_shared_execution.py test_regr/JointEmbodiedAgentInterface/test/test_shared_history.py test_regr/EmbodiedAgentInterface/test/test_reference_repairs.py test_regr/generation/test_rule_certainty.py test_regr/EmbodiedAgentInterface/test/test_reward.py  test_regr/JointEmbodiedAgentInterface/test/test_shared_bindings.py  test_regr/JointEmbodiedAgentInterface/test/test_shared_intervals.py  test_regr/VLABenchAgentInterface/test/test_readable_knowledge.py --junitxml=replay_shared19/regression.xml > replay_shared19/confirmed.log
python -m replay_shared19.verify
```

The comparison joins unique IDs to the preceding replay_interval traces and checks every recorded verdict, failure index and transition fingerprint. The visual input scan independently compares operation-sequence hashes for all episodes. The partial-observation sensitivity run is separate. The standard visual references carry no poker, physics or research blocks. Those checks use separate semantic fixtures. These are supplied reference plans, not simulator trials or model-generated plans.
