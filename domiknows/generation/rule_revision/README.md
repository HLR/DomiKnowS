# Rule revision in DomiKnowS

`RuleRevisionEngine` learns preconditions and signed effects from observed action
transitions. With an explicit domain policy, it can also learn predicates, add
composed skills or registered primitive executors, revise temporal goals and exact
action sequences, and edit protected rules. The agent supplies the domain,
observations, and regression checks against its normal executor.

```python
from domiknows.generation.rule_revision import RuleRevisionEngine

engine = RuleRevisionEngine(domain, min_improved_episodes=3, audit_log="logs/rule-revision.jsonl")
snapshot = engine.revise(discovery_transitions, held_out_transitions, regression_check)
```

`revise` activates the passing edit with the highest certainty-weighted net
held-out benefit. Use `propose`, `validate`, and `activate`
to inspect the same process step by step. The regression callback receives the
candidate `RuleSet` and returns whether it passes. The default gate requires
improvements on three distinct held-out episodes. The default weighted
regression budget is 0.25.
Validation and publication records are available through `validation_history`
and `history`. The store lives in the engine process. Rollback issues a new
version containing a prior rule set. An episode should use one immutable snapshot
throughout decoding, replay, and verification.

Set `audit_log` to append a dedicated JSON Lines audit file. Each record includes
the domain, a run ID, a per-run sequence number, and a UTC timestamp. Filter by
`revision_id` to follow a rule edit from proposal through validation and
activation. Validation records include supporting, contradictory, and unknown
episode-step IDs, their provenance, and the regression result. Activation and
rollback record the relevant rule-set versions. Use a separate file for each
concurrent engine writer. If an audit write fails, publication stops and the
previous version stays active.

## Policy Certainty

Set `p` on a rule, predicate definition, skill definition, or task edit.
`p=0.8` and legacy `p=80` both mean 80% certainty. Omitting `p` gives full
certainty. Set `RuleDomain(weighted_regression_budget=...)` to change the
default budget. Validation counts each supporting or regressing episode once.
It uses the higher of the prior and proposed `p` for regressions. Protected
and full-certainty regressions block publication, along with any decoder and
verifier disagreement. Audit records include certainty, evidence, weights, and
the final ranks of passing candidates.

At runtime, ordinary rules with opposite signs for the same grounded fact
follow the higher priority. Protected rules take precedence. Tied opponents
block the action, as does an unknown guard that could override an enabled
opposing effect. Non-conflicting rules still apply at `p=0`. Predicate, skill,
and task definitions retain one active definition per key.

To learn certainty for an active definition, build a `CertaintyTarget` with
its kind and key, such as `CertaintyTarget("rule", "open:precondition")` or
`CertaintyTarget("task_goal", "drawer")`. Supply `CertaintyEvidence` records
with that target, the active snapshot version, the ID returned by
`engine.certainty_definition_id(target)`, episode and case IDs, a support label,
and provenance. Use `supported=None` for unknown outcomes, including
failures whose cause is unattributed. Set `observed=False` for model-derived
labels. The estimator uses one decisive label per episode and two prior
observations weighted by the assigned certainty.

Create `CertaintyEdit(target, discovery_evidence)` and call `validate` with
separate held-out certainty evidence. Publication requires lower held-out
squared error. If a rule's learned priority can change an opposing rule's
winner, also pass independently observed `TransitionEvidence` to
`certainty_replay` and run the normal adapter regression check. For automatic
publication, pass the proposals as `certainty=...` to `revise`, with
`certainty_held_out` and any `certainty_replay` keyed by target. To calibrate a
protected definition, authorize the `certainty` operation for its protected
ID. Rollback restores both the definition and its certainty.

## Supported revision types

Ordinary action-rule revision covers **preconditions**, which govern when an
action can run, and **effects**, which describe what changes after it runs. For
either kind, the engine can **add, remove, or replace** a rule.

| Revision | Example |
| --- | --- |
| **Add a precondition** | Require a container to be open before placing an object inside it. |
| **Remove a precondition** | Drop a requirement that a drawer be empty before opening it, if observed executions repeatedly show that it can open while occupied. |
| **Replace a precondition** | Change “any hand holds the object” to “the hand performing the placement holds the object.” |
| **Add an effect** | After successful placement, assert `inside(object, container)` and clear `held_by(object, hand)`. |
| **Remove an effect** | Drop a rule that predicts the drawer closes after placement, when observations show it stays open. |
| **Replace an effect** | Narrow a placement effect that asserts `inside(object, target)` so it fires only when the target is a container. |

Each edit changes one rule. The placement example adds two effect rules, one
that asserts `inside(object, container)` and one that makes
`held_by(object, hand)` false.

A replacement keeps the original rule ID, action, and rule kind. Preconditions
and effect guards are conjunctions of signed predicates over existing typed
action parameters. A positive effect asserts a fact and a negative effect
makes it explicitly false. Removing an effect withdraws that write, so the
prior fact persists unless another effect changes it.

Ordinary `RuleEdit` proposals apply to editable rules for existing actions and
predicates. Effect targets must be writable. The examples describe what a domain
can express. The benchmark adapters seed their revision rules with opening and
closing.

## Evidence and rule evaluation

`Literal.arguments` holds zero-based action parameter positions. The domain
checks that these slots match each predicate's argument types. A rule with no
effect is a conjunctive precondition. An effect rule fires only when all its
conditions hold. `RuleSet.applicability()` returns true, false, or unknown, and
`RuleSet.effects()` returns the writes for a hypothetical applied action. The
executor decides whether to apply those writes.

Provide two disjoint collections of `TransitionEvidence` and set `observed=False`
for model-derived records. For applicable actions, effect learning requires
before-and-after facts. For rejected actions, use
`Outcome.PRECONDITION_REJECTED` only when the environment confirms that cause.
An episode's terminal reward alone supplies neither kind of evidence. The miner
searches single- and two-literal guards. Explicit typed edits may use longer
conjunctions, with the same validation gate.

## Domain extensions

Pass a `RevisionPolicy` to enable extensions. Its `grants` contain pairs of
extension kind and task scope. Use `None` for domain-wide predicate, skill, and
protected rules. Primitive executor IDs and observation provider IDs require
their own grants and application registrations. Protected edits require a pair
of rule ID and operation in `protected_edits`. Supported operations are `remove`,
`replace`, and `predicate_dependency`. Updating the policy requires a higher
policy revision and invalidates earlier extension reports for publication.

| Proposal | Evidence and behavior |
| --- | --- |
| `PredicateEdit` or `PredicateDiscovery` | Label entity tuples as true, false, or unknown. A definition can use a typed conjunction or a registered observation provider. Discovery tries one- and two-literal conjunctions. |
| `SkillEdit` or `SkillDiscovery` | Record applied actions and signed resulting facts. For composites, record the constituent actions. Discovery requires the same typed sequence in two discovery episodes. A new primitive references an `ExecutorRegistration`; held-out evidence must cover success, rejection, and execution failure. |
| `TaskEdit` | Use `working_goal` or `task_goal` for a temporal goal, or `sequence` for an exact ordered skill sequence. Supply the task scope, original specification, and independently labeled accepted and rejected traces. Validation requires an accepted trace reachable within the planning horizon. |
| `ProtectedEdit` | Target an explicitly authorized, stable rule ID. Supply observed transitions showing a defect and use the candidate compiler and regression callback to check protected cases. Changing a predicate used by a protected rule also requires a grant for that dependency. |

Use `propose(active, extensions=(request,))` for mining or explicit proposals.
Provide `compile_extension(candidate, edit)` to `validate`. It returns
`ExtensionChecks` with the application invariant check and, for skills and task
edits, the compiled execution or trace check. The held-out episodes must be
disjoint from discovery. For automatic activation, pass `extensions` and
`extension_held_out` to `revise`, keyed by `(edit.kind, edit.key)`.

### Invent a predicate

1. Choose a name and typed arguments for the fact you want to represent. For
   example, `eligible(entity)` can describe which entity may be selected. Declare
   it with `PredicateSchema("eligible", ("entity",), writable=False)`.
2. Label entity tuples with `PredicateExample` records. Include positive examples,
   negative examples on other entities, and `None` where the fact is unobserved.
   Pass discovery records to `PredicateDiscovery`. The miner tests conjunctions
   of one or two existing signed predicates against those labels. To supply a
   definition directly, use `PredicateEdit` with a `PredicateDefinition` built
   from typed `Literal` conditions or an authorized, registered observation
   provider.
3. Validate the proposed definition on disjoint episodes. Check that it labels
   the correct entity and preserves unknown results. After activation, read it
   through `snapshot.fact_truth(("eligible", entity), facts)` or refer to it in
   an action rule. The [runnable example](#runnable-predicate-example) exercises
   the full workflow.

### Invent a skill

For a composed skill, choose its typed arguments and record successful
`SkillExample` sequences from at least two discovery episodes. For example,
`open_and_close(target)` expands to `open_door(target)` followed by
`close_door(target)`. Pass the examples to `SkillDiscovery` to propose the
repeated sequence, or build a `SkillEdit` directly with a `SkillDefinition`
and `ActionTemplate` steps. Each template maps its arguments to zero-based
positions in the new skill's signature.

For a new primitive, supply the executable behavior in the application. Wrap
the callable in `ExecutorRegistration`, register it by ID in the engine's
`executors` mapping, and authorize that ID in `RevisionPolicy.executors`.
Submit a `SkillEdit` whose `SkillDefinition.executor` references the ID. The
callable accepts a grounded action and the current facts, then returns an
`Outcome` and the resulting `FactState`. Provide any declared preconditions and
effects as rules in the skill definition.

Use the VLABench candidate compiler to validate decoding, completed-plan
verification, and dispatch on held-out evidence. For a composed skill, compare
the executed steps and resulting facts with the recorded expansion. For a
primitive, include success, confirmed precondition rejection, and execution
failure. Once published, build the runtime from the new snapshot before binding
its vocabulary and dispatching the skill.

### Rewrite a temporal goal or action sequence

1. Choose the exact task scope. Grant `("working_goal", scope)` for a planner
   working goal, `("task_goal", scope)` for a revised task specification, or
   `("sequence", scope)` for an exact ordered skill sequence.
2. Submit a `TaskEdit` with the authoritative original specification and the
   replacement. For example, an EAI task-goal edit might change
   `open(cooler) then closed(cooler)` to `open(bowl) then closed(bowl)`.
   A VLABench sequence edit might change `("pick", "open_door")` to
   `("open_door",)` within a particular task scope.
3. Label held-out `TraceExample` records independently. Include a valid
   alternative plan and cases with a wrong object or an invalid order. The EAI
   compiler checks the revised goal against observed SimpleTL scenes. The
   VLABench compiler checks the revised sequence through both decoding and
   completed-plan verification. Include an accepted trace within the planning
   horizon.
4. Pass the published snapshot and `rule_task_scope` to the planner. For an
   EAI task-specification rewrite, use `score_versioned_eai_goal` to report
   success against both versions. For a working-goal rewrite, inspect the
   separate working-goal score.

### Change a protected rule

1. Identify the rule by its stable ID and record observed transitions that show
   its defect. For example, if `pick:protected` rejects successful grasps, record
   the facts immediately before and after those grasps.
2. Grant `("protected", None)` and authorize the exact pair of rule ID and
   operation in `RevisionPolicy.protected_edits`. To remove `pick:protected`,
   include `("pick:protected", "remove")`. For a replacement, use `"replace"`
   instead. A predicate edit that changes the meaning of a protected rule
   requires `"predicate_dependency"` authorization for that rule as well.
3. Wrap the proposed `RuleEdit` in `ProtectedEdit`. A removal uses
   `replacement=None`. A replacement keeps the rule ID, action, kind, and
   editability.
4. Validate against held-out counterexamples and run the protected-case
   regression suite through the candidate compiler and regression callback.
   Confirm that the edit fixes the defect and that the protected cases still
   pass. Inspect the validation report and audit log for the policy revision,
   evidence, and activation decision.

### Runnable predicate example

This fixture learns a read-only `eligible` predicate from signed `ready` facts.
The policy authorizes predicate revisions. Three held-out episodes supply known
labels, and a fourth checks that a missing observation stays unknown.

```python
from domiknows.generation.grounded_facts import FactState
from domiknows.generation.rule_revision import (
    EvidenceRef, ExtensionChecks, PredicateDiscovery, PredicateExample,
    PredicateSchema, RevisionPolicy, RuleDomain, RuleRevisionEngine,
)

domain = RuleDomain("example", (), (PredicateSchema("ready", ("entity",), writable=False),))
eligible = PredicateSchema("eligible", ("entity",), writable=False)
facts = FactState(frozenset({("ready", "cup")}), frozenset({("ready", "plate")}))


def example(episode, entity, expected):
    return PredicateExample(EvidenceRef(episode, entity, "labeled fixture"), (entity,), facts, expected)


request = PredicateDiscovery(eligible, (
    example("discovery", "cup", True),
    example("discovery", "plate", False),
))
held_out = (
    example("test-1", "cup", True),
    example("test-2", "plate", False),
    example("test-3", "cup", True),
    example("test-4", "mug", None),
)
engine = RuleRevisionEngine(
    domain,
    policy=RevisionPolicy(1, grants=frozenset({("predicate", None)})),
    audit_log="logs/rule-revision.jsonl",
)


def compile_extension(candidate, edit):
    return ExtensionChecks(invariants=lambda: candidate.fact_truth(("ready", "plate"), facts) is False)


snapshot = engine.revise(
    (), (),
    lambda candidate: candidate.fact_truth(("eligible", "mug"), facts) is None,
    extensions=(request,),
    extension_held_out={("predicate", "eligible"): held_out},
    compile_extension=compile_extension,
)
assert snapshot.version == 1
assert snapshot.fact_truth(("eligible", "cup"), facts) is True
```

## EAI and VLABench

The EAI adapter compiles temporal goal rewrites against observed SimpleTL scenes.
Set `rule_task_scope` alongside `rule_revision` in the planner context to bind
the working or revised goal for planning. `score_versioned_eai_goal` reports
`original_goal_success`, `revised_goal_success`, and `working_goal_success`
separately.
The VLABench adapter compiles scoped sequence rewrites and binds new skill labels
with `build_constraint_runtime(rule_revision=snapshot)`. The revision runtime
pins its vocabulary and rule snapshot together. Use `runtime.dispatch_revision_skill`
with that bound policy to invoke the registered executor or native action
dispatcher. New VLABench skills support up to two entity arguments. Existing
fixed-vocabulary model checkpoints need a compatible label head to generate the
new labels. The acceptance fixtures exercise decoding, verification, and
dispatch through the expanded vocabulary. See the
[extension fixtures](../../../test_regr/generation/test_rule_revision_extensions.py)
for both benchmark integrations.

The first bindings cover EAI `open` / `close` and VLABench `open_door` /
`close_door`. Both seed the existing capability checks and articulation effects.
`open` is managed as one signed fluent, with the executor deriving its `closed`
counterpart for each affected entity. The adapters keep other operations and task
constraints in their existing executors.

- Initialize the engine with `EAI_RULE_DOMAIN` or `VLABENCH_RULE_DOMAIN` from
  `test_regr.embodied_rule_revision`. `observe_articulation` converts observed
  signed snapshots and a resolved action target into revision evidence.
- Pass the active or candidate snapshot under `rule_revision` in the planner
  context. In EAI, pass the same snapshot to `score_observed_eai_goal` for SimpleTL
  regression checks. In VLABench, pass the bound policy or task context to
  `materialize_plan` for independent graph verification.
- The integration tests exercise both revision kinds with simulator-style
  fixtures. Collecting physical or simulated transition observations is the
  responsibility of the caller running the agent.

## Batched grounded search on CUDA

Use `DeviceGroundedSearch` for a finite action inventory using primitive scene
facts. The compiled object stores a pinned rule snapshot. Compile a new object
when the snapshot or action inventory changes.

```python
from domiknows.generation.rule_revision.device_search import DeviceGroundedSearch

search = DeviceGroundedSearch(snapshot, grounded_actions, facts=scene_and_goal_facts, device="cuda")
transitions = search.expand(search.encode(initial_states))
answers = search.can_reach(initial_states, goals, max_actions=6)
```

`expand` returns separate signed write, conflict, and unknown planes for each
state and action. An optional `grammar` constrains ordered actions using their
indices in `grounded_actions`. The search returns one answer per initial state
and goal. `None` means a candidate completion depends on missing observations.
Exhausting the expansion budget raises `SemanticSearchLimitExceeded`.

The CUDA path covers conjunctive conditions and guarded effects. It retains
rule priority and protected-rule precedence, including conflicts after action
arguments are grounded. Predicate providers, composed skills, task extensions,
and the benchmark adapters' action monitors use the application planner. The
Joint rollout path continues to use its existing grounded predicate monitor.
