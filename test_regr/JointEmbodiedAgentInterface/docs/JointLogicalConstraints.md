# Joint logical knowledge and constraint inventory

Standalone and joint decoding use the same [sequence](../../../domiknows/embodiedAgent/sequence.py), [world](../../../domiknows/embodiedAgent/world.py) and [milestone](../../../domiknows/embodiedAgent/milestones.py) templates. The two domain graphs bind their own concepts, observations and activation settings. See the [common formulas and reference results](https://docs.google.com/document/d/1bcI-WvJraT8wpOF30V3S66cRjIAC2PfEd6UopzmDDFU/edit?tab=t.0), [EAI inventory](../../EmbodiedAgentInterface/docs/EAILogicalConstraints.md) and [VLABench inventory](../../VLABenchAgentInterface/docs/VLABenchLogicaConstraints.md).

## Concepts and ownership

The joint graph declares episode, entity and operation parents. Both domains specialize these through is_a relationships. There are **zero additional joint behavioral constraints**. A shared parent does not assert that right_grasp and pick are equivalent: their argument/state contracts differ. No cross-domain equivalence table has been supplied, so no such knowledge is assumed or hidden in procedural code.

Names outside quotes identify concepts/operators; names inside quotes bind logical variables. The following is the shared ontology structure, not additional logical constraints:

```python
with Graph("joint_embodied_world") as root:
    episode = Concept(name="embodied_episode")
    entity = Concept(name="embodied_entity")
    operation = Concept(name="embodied_operation")
    parents = {"episode": episode, "entity": entity, "operation": operation}
    eai = build_eai_world_graph(semantic_parents=parents,
                              include_default_constraints=True)
    vlabench = build_vlabench_world_graph(semantic_parents=parents,
                                        include_default_constraints=True)
```

The implementation is <a href="../world_graph.py#L35"><code>world_graph.py:35</code></a>. Compilation, activation locks, policy binding and budgets now live in <a href="../utils/generation_runtime.py#L37"><code>generation_runtime.py:37</code></a>. Former imports from world_graph remain available through compatibility exports.

## Counts and declaration sources

Count one complete formula as one logical constraint: ifL(A, andL(B, C)) counts as one. Nested operators, concepts, relation declarations, activations, requirement observations and DFA states do not add constraints. A grounded evaluation applies one declaration to a particular action, token pair or requirement.

| Knowledge group | Declarations | Source and activation |
|---|---:|---|
| Additional joint rules | 0 | Both graphs specialize the same three parent concepts. |
| EAI action preconditions | 3 | [Action groups](../../EmbodiedAgentInterface/world_graph.py#L98) cover 54 action memberships. |
| EAI grounded requirements | 8 | [Common requirements](../../../domiknows/embodiedAgent/world.py#L51) retain eight independent switches. |
| EAI world subtotal | 11 | Enabled by `include_eai_default_constraints`. |
| VLABench causal, generic, scene, task and official | 3, 9, 7, 16, 2 | [World declarations](../../VLABenchAgentInterface/world_graph.py) include eight grounded rules in the task group. |
| VLABench world subtotal | 37 | At the task level the two official rules remain inactive. |
| World total | 48 | Each benchmark binds its own instances. |
| EAI generation | 2 to 6 plus configured counts | [Generation builder](../../EmbodiedAgentInterface/graph.py) adds one rule per required or forbidden label entry. |
| VLABench generation | 8 | [Plan frame and grammar](../../VLABenchAgentInterface/graph.py) contribute four declarations each. |
| Separate EAI effects and cleaning permission | 7 and 1 | The observed DFA uses six effects and excludes legacy placeholder placement. |
| Separate EAI goal templates | 7 operator families | Instantiated by operator, arity and count for each supplied SimpleTL goal. |

With the configured six-rule EAI grammar, the joint world and generation graphs contain **62 declarations** (48 world, 6 EAI generation and 8 VLABench generation). With only the two EAI boundary rules the total is **58**. These counts exclude auxiliary graphs, domain-specific monitors and optional label counts. Disabling a tier changes activation without deleting its declarations.

## Source identity and shared updates

[Source matching](../../../domiknows/embodiedAgent/sources.py), [signed implications](../../../domiknows/embodiedAgent/effects.py) and [transition equations](../../../domiknows/embodiedAgent/transitions.py) implement the additional examples 18-27 in the shared review. Both domains bind the holding requirement, grasp and release, location replacement, conditional signed writes, persistence and conflict detection. EAI supplies a same-hand placement record for compact repeats and checks the current tuple. VLABench visual place still requires a held object.

## Shared obligations and ablation

Examples 28-39 use [compiled equations and count constraints](../../../domiknows/embodiedAgent/obligations.py). The shared review contains 73 examples across 34 EAI and 78 VLABench inventory entries. Auxiliary logic does not add top-level inventory entries. The VLABench causal and generic graphs instantiate the distinct-transfer template directly. EAI binds hand-specific source preference, release, contact and temporal requirements. Both use the shared planning evaluator.

Milestones read predecessor facts before advancing progress. Required milestones and signed final goals use independent checks. Unknown signed facts remain unknown. Generic rank k permits at most k smaller and n-1-k larger known scores. Positive compatibility evidence expires when the geometry is stale. Signed writes are checked for consistency before resolving explicit overrides and again after hand synchronization.

The [tests](../test/test_shared_obligations.py) disable individual auxiliary equations with `ablate` and construct fresh bindings. Removing a permission allows the candidate. Removing a derivation suppresses its conclusion. World and knowledge-level activation remain independent.

## Representative enforced formulas

The joint runtime compiles the actual domain formulas and their relations; rule names are report labels. It does not implement an independent action-name policy switch. These examples show the same domain constraints, using descriptive aliases to the actual bundle concepts. See the linked domain inventories for every family and concrete expansion.

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;"><colgroup><col style="width: 40%;"><col style="width: 13%;"><col style="width: 47%;"></colgroup><thead><tr><th style="text-align: left; padding: 0.5em;">Family / aliases</th><th style="text-align: left; padding: 0.5em;">Count</th><th style="text-align: left; padding: 0.5em;">Example and source</th></tr></thead><tbody>
<tr><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">EAI source holding. source_action covers 17 placements, five releases and pour. Other aliases refer to world.eai.facts[name].</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">1 source rule</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Known empty right hand blocks insertion unless the original source and placement are witnessed. <a href="../../EmbodiedAgentInterface/world_graph.py#L141"><code>world_graph.py:141</code></a></td></tr>
<tr><td colspan="3"><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(source_action("operation"), source_state_known("operation")),
    orL(andL(either_hand, orL(left_hand_occupied, right_hand_occupied)),
        andL(notL(either_hand), orL(selected_hand_occupied,
            matching_placement_exists, matching_release_relation_exists))),
    name="action_precondition__source_ready")</code></pre></td></tr>
<tr><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Grounded destination. destination_requirement, observation_known and fact_holds alias the corresponding grounded concepts in either domain.</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">1 per domain</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">A supplied apple→bowl destination rejects apple→cooler. <a href="../../../domiknows/embodiedAgent/world.py#L67"><code>world.py:67</code></a></td></tr>
<tr><td colspan="3"><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(destination_requirement(&quot;requirement&quot;), observation_known(&quot;requirement&quot;)),
    fact_holds(&quot;requirement&quot;), name=&quot;grounded__destination&quot;)</code></pre></td></tr>
</tbody></table>

## One observation-binding contract

<a href="../utils/planner_context.py#L10"><code>planner_context.py:10</code></a> lists the shared input contract. <a href="../utils/planner_context.py#L29"><code>planner_context.py:29</code></a> is used by row-based training, evaluation and planner-facade keyword APIs. It carries planning_facts, entity identities, available entity types, semantic action permissions, task identity/prediction, planning interface, explicit target requests and skill sequences. It does not derive observations from target labels or demonstrated operation sequences.

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;"><colgroup><col style="width: 25%;"><col style="width: 45%;"><col style="width: 30%;"></colgroup><thead><tr><th style="text-align: left; padding: 0.5em;">Input path</th><th style="text-align: left; padding: 0.5em;">Precedence and behavior</th><th style="text-align: left; padding: 0.5em;">Example</th></tr></thead><tbody>
<tr><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Row or example object</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Known observation fields are copied by reference without mutating the source.</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">planning_facts remains the same supplied object.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Nested planner_context</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Its explicit values override row defaults; absent observation fields are retained from the row.</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">An empty semantic_action_permissions tuple remains empty.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Explicit context argument</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Overrides both defaults and nested context, including explicit None/empty values.</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">planning_facts=None deliberately removes the row default.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Keyword planner APIs</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Use the same contract for supervised loss, sampling and generation. EAI facts are bound before encoded-context sampling too.</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">generation_entity_types=(cup,) and clean permission reach the policy instead of being silently omitted.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Joint VLABench Stage 1 preparation</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Prepared rows are enriched from the original example observation fields, preserving nested prompt/image inputs.</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Predicted task and explicit scene facts remain available to the declared constraints.</td></tr>
</tbody></table>

Per-example observations are not global knowledge-definition changes. New explicit goals/capabilities add requirement nodes; task/entity observations change truth values. Formula edits change declarations and require policy recompilation. Previously compiled policies remain immutable snapshots.

## Activation, runtime configuration and scoring

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;"><colgroup><col style="width: 28%;"><col style="width: 39%;"><col style="width: 33%;"></colgroup><thead><tr><th style="text-align: left; padding: 0.5em;">Category</th><th style="text-align: left; padding: 0.5em;">Where expressed</th><th style="text-align: left; padding: 0.5em;">Effect</th></tr></thead><tbody>
<tr><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Task grammar, preconditions, requirements and completion</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Domain DomiKnowS declarations; compiled/bound by <a href="../utils/generation_runtime.py#L143"><code>generation_runtime.py:143</code></a></td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Hard policy checks during constrained sampling; domain scoring remains separate.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Selected domain and parameter ownership</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">domain_scope and activation profiles in utils/generation_runtime.py</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Operational routing and parameter management, not additional task facts or logical rules.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">VLABench knowledge tiers</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Declared group activation and the task-identity observation source</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">grammar/generic/scene/learned/task/metadata retain the definitions and counts documented in KNOWLEDGE_ABLATION.md. Learned vs task can change facts even with identical enabled formulas.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Free decoding and initial end-label withholding</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Explicit ablation policy in models.FreeDecoding</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Disables constraints or withholds termination for a requested budget; not presented as world knowledge.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Training gates, optimizer scheduling and checkpoint selection</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Readable CLI configuration and numerical predicates in main.py/program.py</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Operational experiment policy, not an extra plan-validity constraint.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Numerical rewards and benchmark metrics</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Domain evaluators and simulator/goal adapters</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Reported separately from formula declarations. The legacy EAI reference-derived grounding limits remain documented in its inventory.</td></tr>
</tbody></table>

## Knowledge provenance and checkpoint behavior

Schema/vocabulary checksums keep their established compatibility meaning. A separate runtime.knowledge_manifest exposes the actual ontology parents, complete formulas, variable paths/relations, count limits, priorities, context bindings, declaration counts and activation flags. It records compiled predicate-program fingerprints plus auxiliary/parametric declaration-source fingerprints. Stable component labels replace build-specific graph names and role IDs; prose and formatting do not alter source fingerprints. Source hashes intentionally also capture the binding/grounding implementations that supply domain observations.

Definition and activation fingerprints are separate. The manifest records VLABench knowledge tier as well as active formulas, so learned/task fact-source changes remain visible. <a href="../utils/knowledge_manifest.py#L43"><code>knowledge_manifest.py:43</code></a> constructs the inventory; <a href="../utils/knowledge_manifest.py#L220"><code>knowledge_manifest.py:220</code></a> validates it before model/optimizer/RNG restoration.

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;"><colgroup><col style="width: 34%;"><col style="width: 66%;"></colgroup><thead><tr><th style="text-align: left; padding: 0.5em;">Checkpoint case</th><th style="text-align: left; padding: 0.5em;">Behavior</th></tr></thead><tbody>
<tr><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">New checkpoint, unchanged definitions</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Knowledge provenance is verified. Formula/body, relation, binding or source drift is rejected. A changed compiled program with unchanged declared activation is rejected too.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Intentional activation or knowledge-tier ablation</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Loads when definitions match; activation_changed is recorded. This does not claim enforcement stayed identical.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Explicit held-out VLABench knowledge ablation at evaluation</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">The existing holdout request permits a VLABench definition difference and records knowledge_ablation. EAI definitions, shared sources, schema/model checks still apply. This is not an exact-resume claim.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Explicit planning-schema migration</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Existing migration authorization may change VLABench definitions/sources; provenance is planning_migration. EAI/shared definition checks remain enforced.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Historical checkpoint without a manifest</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Existing compatibility checks still apply. Provenance is unrecorded_legacy; no historical formula identity is invented.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">New checkpoint missing its declared manifest</td><td style="vertical-align: top; padding: 0.5em; overflow-wrap: anywhere;">Rejected rather than silently treated as a historical artifact.</td></tr>
</tbody></table>

New checkpoints store the manifest under compatibility and mark knowledge_manifest_version. load_joint_checkpoint returns knowledge_provenance. Planning evaluation reports include both the current manifest and provenance. Historical training/ablation scores were not recomputed by this change.

## Validation

test/test_knowledge_exposure.py covers row/nested/keyword and encoded-context observation propagation, no target-to-context leakage, independent-build fingerprint stability, formula changes, label-only changes, active-tier changes, contextual binding changes, compiled-program drift, explicit ablations, checkpoint rejection before restoration and historical provenance. Existing joint tests cover activation isolation/locking, sampling, replay, losses and checkpoint/model behavior. Validation uses local fake models and deterministic tests, without model downloads, training or simulator assets.

## Shared examples 40-49

Both adapters use shared state, evidence and completion rules. EAI projects bound transfer events into SimpleTL and uses exact release receipts. VLABench projects skill, pick and destination history into task and pattern checks. The combined regression suites passed 451 distinct tests. Only the optional live articulation test was skipped.

See the [shared history rules](../../../domiknows/embodiedAgent/history.py), [counterexamples](../../JointEmbodiedAgentInterface/test/test_shared_history.py) and [verification record](../../runs/replay_history/README.md). The shared semantic suite covers 701 new cases and 2,076 earlier cases. Reference acceptance measures supplied plans only.

## Shared examples 50-61

The shared program adds 23 auxiliary rules for eligibility, parts, action requirements, initial hand evidence, spatial relations, composite steps, prefix validation, continuation ownership, temporal composition, evidence aggregation, role binding and executable success. Domain adapters bind their own action names, positions and identities.

The [compiled declarations](../../../domiknows/embodiedAgent/execution_lcs.py) passed 2,927 new cases. All 23 switches had observable effects in isolated ablations. The [verification record](../../runs/replay_execution/README.md) separates reference replay from semantic tests and rule ablations.

## Shared examples 62-73

The shared builder adds 24 auxiliary DomiKnowS equations for event occurrence and absence, signed evidence, temporal scope, required subjects, unique ownership, destination precedence, milestone closure, continuation, spatial matching, composite restrictions, completion and commit eligibility. Domain adapters bind candidates and observed facts.

[Compiled declarations](../../../domiknows/embodiedAgent/binding_lcs.py) passed 2,427 new semantic cases. All 24 switches changed decisions in isolated ablations. The [verification record](../../runs/replay_binding/README.md) separates replay, sensitivity tests and semantic checks.
