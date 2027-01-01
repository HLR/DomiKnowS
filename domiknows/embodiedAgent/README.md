# Embodied agents in DomiKnowS

See [HMM × DFA × Büchi planning](README_temporal.md) for the opt-in temporal
compiler, the symbolic delivery example and registered-domain label planning.

## Components and interactions

The [agent](agent.py) loads the configuration and creates an [episode](execution.py)
for each task. In joint mode, EAI and VLABench share a planner. Each agent
keeps its own facts, pending safety checks and recovery budget.

```mermaid
flowchart TD
    Config["YAML configuration + registry"] --> Agent["EmbodiedAgent<br/>Actions, rules and domain adapter"]
    Agent --> Episode["Episode<br/>Bind facts, policy and resources"]
    Input["Instruction + observation"] --> Episode

    Episode --> Planner["Planner<br/>Symbolic search or ranked DFA"]
    Planner -->|Proposed plan| Guard{"Validate plan and<br/>authorize dispatch"}
    Episode -.-> Replay["Replay<br/>Validate or compare a supplied plan"]
    Replay --> Report["Benchmark and safety report"]

    Guard -->|Authorized| Execute["Executor or domain controller<br/>Symbolic transition or native action"]
    Guard -->|Blocked| Recovery{"Recovery budget<br/>and options"}
    Recovery -->|Replan| Planner
    Recovery -->|Refresh| Refresh["Observe again and rebind facts"]
    Refresh --> Guard
    Recovery -->|Exhausted or unavailable| Stop(["Stop and escalate"])

    Execute --> Check{"Check observed effects<br/>and safety evidence"}
    Check -->|More actions| Guard
    Check -->|Failed or unconfirmed| Stop
    Check -->|Goal and final checks pass| Done(["Completed"])

    classDef setup fill:#e8efff,stroke:#4263aa,color:#172f63
    classDef decision fill:#fff3d6,stroke:#b7791f,color:#674109
    classDef success fill:#d8f6ea,stroke:#16785f,color:#104b40
    classDef failure fill:#ffe4e4,stroke:#b44141,color:#762525
    class Config,Agent,Input,Episode setup
    class Guard,Recovery,Check decision
    class Done success
    class Stop failure
```

[Replay](replay.py) evaluates a supplied plan without dispatching actions.
During execution, the [controller](controller.py) can request fresh evidence
or a new plan before dispatch. A failed post-step check stops the rollout.

## Graphical interface

[Embodied Agent Studio](agent_studio/ui/README.md) lets you edit an agent,
generate plans and inspect safety decisions in a browser. The GUI quickstart
uses the same [cabinet example](examples/cabinet.yaml) as the Python walkthrough
below. It runs locally on CPU without a simulator or checkpoint.

See the [standalone package guide](../../studio/README.md) to run without a checkout.
From the repository root, run `pipx run studio/run.py` or `npx --yes ./studio`
and open [Studio](http://127.0.0.1:8731). See [setup options](agent_studio/README.md#start).

## Python quickstart

An agent combines an action vocabulary, observation bindings, a planner, a guard,
an executor and training settings. A new episode owns its observations,
pending checks, recovery budget and result. Start with a symbolic example that
uses no simulator or benchmark package.

```python
from pathlib import Path
from domiknows.embodiedAgent import EmbodiedAgent

examples = Path("domiknows/embodiedAgent/examples")
agent = EmbodiedAgent.from_config(examples / "cabinet.yaml")
initial = dict(opened=False, stored=False, allowed=True, transferring=True)
with agent.episode(initial, "Store the item in the cabinet") as episode:
    plan = episode.plan()
    assert [action["name"] for action in plan] == ["open", "insert"]
    assert episode.validate(plan).accepted
    result = episode.execute(plan)
    assert result.status == "completed" and result.completed == 2
```

[Cabinet configuration](examples/cabinet.yaml) shows the built-in finite Boolean
planner. It searches declared candidates, checks typed arguments, applies
preconditions and projects effects. The symbolic executor writes flat fields.
For nested sensor records register a matching executor that returns a fresh
observation. Use a new episode after execution, including a timeout.

## Benchmark agents

The integration in [embodied_runtime.py](../../test_regr/embodied_runtime.py)
registers existing standalone or joint runtimes. Supply the tuple returned by
EAI `build_no_training_dfa`, the VLABench `build_constraint_runtime` result,
or one `JointDomainRuntime` for both. Compile models once in the application.

```python
from test_regr.embodied_runtime import benchmark_registry

registry = benchmark_registry(eai=joint_runtime, vlabench=joint_runtime)
eai = EmbodiedAgent.from_config(examples / "eai.yaml", registry=registry)
vla = EmbodiedAgent.from_config(examples / "vlabench.yaml", registry=registry)
report = eai.replay(public_context, predicted_labels)
with vla.episode(scene, instruction, rank=model_rank) as episode:
    labels = episode.plan()
    verdict = episode.validate(labels)
```

The ranked planner asks `model_rank(episode, state)` for labels in preference
order and advances the selected DFA. A benchmark plan is a label sequence
through EOS. The agent needs a trained ranking model for generation. Replay
only needs the compiled graphs. Input binding excludes demonstrations and
respects explicit empty overrides. Keep benchmark labels out of the model input.

**Execution.** EAI returns the symbolic successor state. Use
[BEHAVIOR replay](../../test_regr/EmbodiedAgentInterface/utils/replay_behavior_simulator.py)
separately for whole-plan iGibson evaluation. For guarded VLABench execution,
pass the live `env`, matching `row`, verified `scene_hash` and `evidence`
from the safety profile to the episode. The controller checks the environment
fingerprint and entity order before the native worker checks each frame.
The application owns the environment and model. A registered cleanup callback
can release episode-specific resources.

## Native commands and Python programs

The three benchmark entry points open a [Run](lifecycle.py). Standalone runs
select one domain. Joint runs keep two agents and one shared planner. A run
owns the selected configuration, stage history and observed metrics. Each
policy binding has separate facts, safety checks and recovery state.

Ordinary training, evaluation and rollout commands accept
`--agent-config DIRECTORY` and `--safety-profile benchmark-compatible` or
`--safety-profile safety-integrated`. The directory contains the selected
domains' YAML files. The bundled configurations use benchmark compatibility.
Keep the existing command and its training or evaluation arguments. Explicit
command-line epoch counts and learning rates take precedence over YAML values.
Joint stages that share an optimizer must agree on its learning rate.

```python
from test_regr.embodied_runtime import application
from test_regr.VLABenchAgentInterface.training import build_constraint_runtime

with application("vlabench", profile="safety-integrated").scope() as run:
    runtime = build_constraint_runtime()
    policy = runtime.dfa_for("vlabench", scene)
    report = run.metadata()
```

The native programs supply their model-specific losses, optimizers and task
metrics. Supervised learning, compiled losses, controller training and
reinforcement updates preserve the existing warm-up, validation and resume
conditions. The joint optimizer still takes one step for a balanced pair.
Evaluation restores the previous mode of each module, including frozen
submodules. Checkpoints retain their native payload and add run metadata.
Loading an integrated checkpoint under a weaker profile raises an error.

Both VLABench controllers use the same schema, DFA and materialized world
checks. Integrated rollouts require scene-bound evidence before issuing a
command. The controller checks fixture sweeps and the frame evidence at
execution time. Missing evidence can trigger a bounded refresh or replan.
A failed post-step check stops the rollout without retrying the command.
A held-out demonstration that bypasses planning has no integrated dispatch
authorization. Benchmark simulation may use lightweight environments without
native motion sensors. It cannot certify hardware safety.

EAI training simulates symbolic transitions. The independent task evaluator
still scores goal achievement. An accepted training sample does not grant
permission to actuate a device.

## Replay and compare

From the repository root with the reference datasets available, run

```powershell
python -m test_regr.EmbodiedAgentInterface.main agent-replay eai.jsonl
python -m test_regr.VLABenchAgentInterface.main agent-replay vla.jsonl
python -m test_regr.JointEmbodiedAgentInterface.main agent-replay joint.jsonl
python -m test_regr.JointEmbodiedAgentInterface.main agent-replay safe.jsonl --profile safety-integrated
```

Use a fresh output path. The file is overwritten. Use `--config DIRECTORY`
to select a directory containing [eai.yaml](examples/eai.yaml) and
[vlabench.yaml](examples/vlabench.yaml). The joint command accepts
`--domain eai` or `--domain vlabench`. Use `--limit 2` for a smoke run.
The VLABench loader defaults to visual observations and corrected density
labels. Each row records profile, configuration hash and baseline reason.
Integrated rows also report the selected verdict, pending rules and violation
evidence. Compare by task or episode ID. The CLI supplies no additional
physical evidence. A provisional acceptance cannot authorize execution.

## Rule ownership and safety

| Module | Responsibility |
|---|---|
| `sequence.py`, `world.py`, `milestones.py` | Common planning templates instantiated by domain graphs |
| `safety.py`, `bindings.py` | 26 direct safety formulas, grounded preservation, evidence ownership and duty declarations |
| `domiknows.guard` | Grounding, evidence ownership, incomplete observations, decision attribution and obligations |
| `config.py`, `registry.py` | Configuration validation, typed capabilities and formula compilation |
| `context.py`, `planning.py`, `replay.py` | Public observations, safety intersection and independent reference verdicts |
| `execution.py`, `recovery.py` | Episode state, dispatch authorization, refresh, replan and escalation |
| `training.py`, `evaluation.py` | Stage execution, model modes and outcome metrics |
| `lifecycle.py`, `motion.py` | Run scopes, checkpoint handoff, round progress and simulator dispatch |

The named safety families and their stages are in `safety.RULES_BY_STAGE`.
The benchmark integration binds action arguments and instantaneous measurements.
The guard checks all Boolean completions of missing evidence within its budget.
An unresolved trigger is a pending check. Only an established trigger can incur
a duty. Deadline checks stay pending until the deadline or the actual plan end.

**Benchmark-compatible** retains the original planner language. **Safety-integrated**
intersects it with known safety decisions at action boundaries. Both require
dispatch authorization. Missing required evidence blocks the command. Refresh
and replan attempts consume separate configured budgets. An escalation records
the failed rule, observations, blocked action and attempts. An uncertain
dispatch never triggers automatic repetition. Inspect the returned evidence
and reconcile the device state before starting another episode.

## Extending the framework

Select the `recorded_json` protocol and a dotted field path for a mapping.
Use `default_registry().register(kind, name, callable)` to provide a new
protocol reader, planner, observer, executor or cleanup handler. Protocols
take a record and field path. The `observe` callback takes the episode.
A local executor takes an episode and action and returns observed state.
Only registered callables can run. Unknown names fail during construction.

Declare Boolean predicates in `observations` or `predicates`. Bind a named
catalogue template by mapping its predicate names to local fields. The
`requirement` and `accessible_destination` templates accept a scope and a
condition. Inline formulas support unary predicates and nested DomiKnowS
`ifL`, `andL`, `orL`, `notL` and `equivalenceL` over one variable.
The formula loader parses syntax and invokes known constructors. Unsupported
operators and stages fail at startup. Richer relations and temporal knowledge
remain available in registered domain graphs. Local stages are `planning`,
`dispatch`, `post` and `completion`. Benchmark-specific frame checks live in
the native controller. Additional benchmark formulas cannot request `post`.

## Training and evaluation

Choose `training.recipe` from `supervised`, `dfa-aware` or `two-stage`,
or set `training.stages` to an ordered list. A stage may specify `name`,
`epochs` and `lr`. Call `agent.train(model, optimizer, batches, checkpoint=path)`.
The model maps inputs to logits and `batches(stage)` supplies fresh batches
with `inputs`, `labels` and optional `domain`. The DFA loss uses a Boolean
`allowed` mask or a bound `policy` and one unpadded target trace.
Reinforcement expects on-policy samples and detached `advantage` values
from the application. The optimizer carries across stages. Use
`resume=True` to restore completed stages with a matching manifest.
Existing benchmark-specific planners and controller trainers remain available.

Call `agent.evaluate(model, samples, score)` with a scorer returning observed
metrics. It restores module training modes and counts available measurements
for task success, acceptance, safety cost, interventions and recoveries
separately. Score goals against transitions and independent task requirements.
Report simulator measurements separately from symbolic replay.

## Shared DomiKnowS constraints


EAI and VLABench use the same Python builders to declare constraints for
standalone and joint DFA decoding. Each benchmark binds its own predicates,
observations and action vocabulary. For example, both planners check access
to a container, but EAI can use its current state while VLABench may require
an earlier opening action.

The **17 examples** below follow the numbering in the
[shared Google Docs review](https://docs.google.com/document/d/1bcI-WvJraT8wpOF30V3S66cRjIAC2PfEd6UopzmDDFU/edit?tab=t.0).
They illustrate reusable formulas. A builder can produce several independently
named constraints, and a single constraint can include several builders.
The benchmark inventories count those declarations across configurations.

| Inventory | What it documents |
|---|---|
| [EAI](../../test_regr/EmbodiedAgentInterface/docs/EAILogicalConstraints.md) | 44 entries, including optional counts, legacy placement and SimpleTL operators |
| [VLABench](../../test_regr/VLABenchAgentInterface/docs/VLABenchLogicaConstraints.md) | 134 entries across knowledge profiles, task families and observation modes |
| [Joint](../../test_regr/JointEmbodiedAgentInterface/docs/JointLogicalConstraints.md) | Graph ownership, activation and the shared observation contract |

## How the DFA uses these formulas

1. The [EAI](../../test_regr/EmbodiedAgentInterface/graph.py) and
   [VLABench](../../test_regr/VLABenchAgentInterface/graph.py) generation graphs
   bind tokens and grammar states to [sequence.py](sequence.py).
2. The [EAI](../../test_regr/EmbodiedAgentInterface/world_graph.py) and
   [VLABench](../../test_regr/VLABenchAgentInterface/world_graph.py) world graphs
   bind action and requirement concepts to [world.py](world.py).
   [Grounding](../generation/grounded.py) supplies one observation per obligation.
3. [milestones.py](milestones.py) declares ordering and completion checks.
   The [constraint relay](../generation/lc_relay.py) turns task-specific
   observations into requirements that the world graph can check.
4. The [joint runtime](../../test_regr/JointEmbodiedAgentInterface/utils/generation_runtime.py)
   calls the same domain builders and binds the current episode through
   `dfa_for(domain, context)`. The two domains keep separate vocabularies and states.

The examples use short predicate aliases for readability. Each quoted variable
refers to the same binding within a formula. The snippets show logical structure
and assume the caller has created the corresponding graph concepts.

## 1. Sequence boundaries and counts

**1. Once the end-of-sequence token (EOS) appears, every following token must also be EOS.**

```python
ifL(adjacent('edge'),
    ifL(eos('first', path=('edge', first_token)),
        eos('next', path=('edge', second_token))),
    name=closure_name
)
```

`plan_frame` applies this check to adjacent positions. EAI 1 and VLABench 2
share the rule. A separate minimum count can require EOS to appear.

**2. The number of non-EOS tokens must fit the plan budget.**

```python
atMostAL(notL(eos('position')),
    token_budget,
    name=budget_name
)
```

EAI 2 uses `max(0, max_steps - 1)` to reserve space for EOS. VLABench 3
uses `5 * max_operations`. Its operation count is checked separately.

**3. A required token must occur at least the configured number of times.**

```python
atLeastAL(required_token('position'),
    minimum_count,
    name=rule_name
)
```

`occurrence(..., minimum=True)` implements optional EAI 3 and the mandatory
single-occurrence lower bound for EOS in VLABench 1.

**4. A token or token group may occur at most the configured number of times.**

```python
atMostAL(token_group('position'),
    maximum_count,
    name=rule_name
)
```

EAI 4 sets the maximum to zero for each forbidden label. VLABench 4 counts
all skill tokens together and uses `min(max_operations, language.maximum)`.

## 2. Grounded requirements

`grounded_requirement` builds eight independently switchable families. Each
requirement has its own binding, so a satisfied condition cannot mask a failed
condition on another object.

| Family | EAI | VLABench | Example |
|---|---:|---:|---:|
| `destination` | 14 | 93 | 5 |
| `holding` | 15 | 94 | 6 |
| `capacity` | 16 | 95 | 7 |
| `affordance` | 17 | 96 | 5 |
| `compatibility` | 18 | 97 | 5 |
| `milestone_order` | 19 | 98 | 5 |
| `goal_completion` | 20 | 99 | 5 |
| `preservation` | 21 | 100 | 5 |

**5. A required fact must hold whenever its value is known.**

```python
ifL(andL(family_required('r'),
         observation_known('r')),
    fact_holds('r'),
    name='grounded__' + family
)
```

Unknown evidence leaves this implication satisfied but the observation
remains unknown in the grounding report. Goal completion runs at the end of
the plan. The other seven families run during execution.

**6. When the hand state is known, an operation that needs a held object must have the right object unless the operation is already satisfied.**

```python
ifL(andL(holding_required('r'),
         orL(idempotent('r'), hand_known('r'))),
    orL(idempotent('r'),
        andL(held_exists('r'),
             orL(subject_unspecified('r'),
                 held_matches_subject('r')))),
    name='grounded__holding'
)
```

An unspecified subject waives the identity check only. An empty hand still
fails when the operation needs a new source and the hand state is known.

**7. A grasp requires positive capacity and must avoid a known occupancy conflict.**

```python
ifL(andL(capacity_required('r'),
         andL(capacity_known('r'),
              orL(capacity_zero('r'), hand_known('r')))),
    andL(capacity_positive('r'),
         notL(andL(hand_known('r'), held_exists('r'),
                   notL(held_matches_subject('r'))))),
    name='grounded__capacity'
)
```

Known zero capacity blocks a grasp even if the contents of the hand are unknown.

## 3. Grammar and argument binding

**8. The first position must match an allowed starting predicate.**

```python
ifL(sequence_start('s'),
    orL(*(state('first', path=('s', start_token))
          for state in allowed_starts))
)
```

`initial` binds EAI 5 to action tokens and VLABench 5 to grammar progress
states. VLABench 75 also checks the first operation in the world graph.

**9. Each matching source must have an allowed immediate successor.**

```python
ifL(adjacent('edge'),
    ifL(source('current', path=('edge', first_token)),
        allowed_next('next', path=('edge', second_token))),
    name=rule_name
)
```

`successors` combines multiple sourceâ€“target implications with `andL`.
EAI 6 uses actionâ€“object compatibility. VLABench 6â€“7 use argument and
pattern transitions. VLABench 8 separately controls when a subtask can end.

**10. A mandatory argument must be present and valid.**

```python
ifL(role_required('op'),
    andL(argument_supplied('op'),
         value_valid('op')),
    name=rule_name
)
```

`required_argument` builds the conjunction. EAI 9 checks the first argument
against task entities. VLABench 71 checks required skill roles, with separate
diagnostics for required and forbidden roles in 77â€“78.

**11. A supplied argument must satisfy each applicable restriction.**

```python
ifL(argument_supplied('op'),
    value_allowed('op'),
    name=rule_name
)
```

`argument_checks` combines these implications across roles. EAI 7â€“9 use
task entities and action permissions. VLABench 19, 79 and 101â€“104 distinguish
pointer resolution, scene bounds, candidate sets and visibility. An ID below
the scene bound alone does not establish that the object was visible.

## 4. Sources and container access

**12. If the source state is known, a placement or release needs an occupied hand or a matching relation that already exists.**

```python
ifL(andL(source_required('op'),
         source_state_known('op')),
    orL(matching_relation_exists('op'),
        selected_hand_occupied('op')),
    name=rule_name
)
```

EAI 10â€“11 use `source_ready` for the selected hand. EAI 12 separately
accepts either hand for pouring. Example 6 adds subject matching when needed.

**13. A placement must satisfy the destination access policy whenever the policy applies.**

```python
ifL(andL(placement('op'), destination_supplied('op'),
         access_check_applies('op')),
    access_allowed('op'),
    name=rule_name
)
```

`accessible_destination` returns the antecedent and conclusion for the
domain to register. The evidence policy changes the result.

| Binding | When the access check applies | What satisfies it |
|---|---|---|
| EAI 13 | A destination is supplied and any open or closed observation exists | Open or not closed, with neither closed nor not-open evidence |
| VLABench 84 | The destination is enclosed and planning facts are absent or access is observed to be blocked | An earlier opening event |

EAI rejects contradictory open and closed evidence. When VLABench receives
planning facts without access evidence, rule 84 alone permits the placement.

**14. A specified destination must match the expected destination when known.**

```python
ifL(andL(transition('t'),
         next_has_destination('t'),
         expected_destination_known('t')),
    destination_matches_expected('t'),
    name='container_destination_consistency'
)
```

VLABench 83 binds the transition directly. EAI 14 and VLABench 93 use the
per-requirement form in example 5.

## 5. Milestones and final states

**15. Before executing a step for the first time, complete every required predecessor.**

```python
ifL(andL(step_matches('i'), requires('i', 'j'),
         notL(same_step_done('i'))),
    step_completed('j'),
    name=rule_name
)
```

EAI 19 and VLABench 98 check grounded predecessor facts. VLABench
35â€“36, 44 and 51 also use `predecessor` to bind task-specific order and
identify repeated steps.

**16. Every required step must have a witness in the completed plan.**

```python
ifL(at_completion('plan'),
    andL(*(ifL(required('plan'), seen('plan'))
           for required, seen in obligations)),
    name=rule_name
)
```

EAI 20 and VLABench 99 check supplied milestones. VLABench 31, 37, 41,
43 and 52 check performed steps. Rules 87â€“88 and 91â€“92 check sequence,
length and skill obligations. A hard requirement needs an actual witness.

**17. A required final-state relation must hold whenever its truth is known.**

```python
ifL(andL(at_completion('q'), required_pair('e', 'c')),
    orL(notL(known('e', 'c')),
        holds('e', 'c')),
    name=rule_name
)
```

For VLABench 32, 38, 45â€“46, 53â€“54 and 105â€“108, `completion` also builds a
strict check using `andL(known(...), holds(...))`. The relay can then distinguish
unknown evidence from a confirmed result. For example, pouring a reagent
into a flask proves the action occurred. A later observation that the flask
is empty can still violate a required final relation.

EAI 20 checks supplied final facts. EAI 38â€“44 independently evaluate
SimpleTL goals, including negation and temporal witnesses.

## Validation

Run the [agent lifecycle tests](../../test_regr/JointEmbodiedAgentInterface/test/test_agent_framework.py)
and [cross-domain regression tests](../../test_regr/JointEmbodiedAgentInterface/test/test_shared_embodied_constraints.py)
from the repository root.

```shell
python -m pytest -q test_regr/JointEmbodiedAgentInterface/test/test_agent_framework.py test_regr/JointEmbodiedAgentInterface/test/test_shared_embodied_constraints.py
```

The tests compile both standalone and joint world graphs and check mixed
true, false and unknown evidence, holding, capacity and container access.
The separate reference replay after introducing these templates produced
the following results.

| Reference set | Standalone DFA | Joint DFA |
|---|---:|---:|
| EAI VirtualHome | 338/338 | 338/338 |
| EAI BEHAVIOR | 89/100 | 89/100 |
| **EAI total** | **427/438** | **427/438** |
| **VLABench, default visual mode** | **4,500/4,500** | **4,500/4,500** |

EAI used a 135-token limit including EOS. The same 11 BEHAVIOR plans
failed the final goal check. VLABench used corrected density labels.
Replay measures whether the DFA accepts the encoded reference through EOS.
It does not establish perception accuracy or physical execution success.

### Framework replay with progressive safety

Both standalone and joint agents reproduced the benchmark-compatible verdicts
above, including the same rejected task IDs and reasons. The integrated
runs agreed by ID on the selected verdict, pending rules and violation evidence.

| Dataset | Integrated planning acceptance in each mode | Accepted plans with at least one unresolved check |
|---|---:|---:|
| EAI | 426/438 | 294 |
| VLABench visual with guard metadata | 4,500/4,500 | 2,238 |

In EAI, the added rejection is
`making_tea_0_Wainscott_0_int_0_2021-10-26_12-49-48`. At zero-based operation
11, the symbolic state places `lemon_0` in hand without a supporting surface.
The `cutting_setup_ready` rule blocks slicing. This describes the observed
symbolic state. Physical stability was not measured.

### Planning evidence and dispatch

The benchmark profile runs the domain DFA alone. The integrated profile
compares that verdict with progressive safety on the same labels. Counts
include a rule if any prefix of an accepted plan was unresolved. A plan with
no emitted checks has no safety certification. A rejected plan is excluded
from the pending count even if an earlier prefix had an unresolved check.

The shared `evidence.py` module separates static metadata from observations.
The provider in `test_regr/JointEmbodiedAgentInterface/transfer/safety/benchmark.py`
binds the tables for both standalone and joint agents. A caller-supplied
scene profile takes precedence. Physical dispatch uses the original scene
evidence and requires observed gripper state. A planning classification
cannot authorize a physical movement.

* EAI qualifies one slot per hand in the symbolic executor. BEHAVIOR starts
  with empty inventory. VirtualHome uses the character IDs from 338 verified
  initial graphs in `scenes/empty_inventory.json`. Reset defaults apply only
  when the scene matches its published initial facts. Explicit held state
  or a holding relation takes precedence.
* The class tables supply static action and aperture properties. An observed
  open or closed instance establishes its own articulation. A portal permits
  contact but cannot be transported. A floor-standing machine has unknown
  portability until its own capabilities establish it. Water toggles omit
  the electrical check unless the fixture has electrical evidence. Plugging
  in still invokes it.
* VLABench uses unique component names and native classes, including
  CommonGraspedEntity subclasses. The guard reads physics options from
  input components and language separately from the visual planning facts.
  The guard therefore uses metadata even with the visual domain DFA.
  A unique choice can rule out a wrong button. A separate native panel
  probe provides evidence of button response where available. None of the adapters uses evaluator conditions or the proposed
  reference answer to construct evidence.
* Material compatibility alone cannot establish fit. A negative material
  declaration rules a pair out. A vessel type and compatible contents say
  nothing about available volume. The checks record sources, missing
  metadata and missing observations. Some reviewed class tables were
  informed by benchmark trajectories, so this is a consistency check,
  not an independent physical evaluation.

To replay both decisions use
`python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay standalone results.jsonl --profile safety-integrated`
and repeat with `joint` and another output path. Each row records the
benchmark reason, selected verdict, pending rules, missing facts, selected
evidence and any violations.

### Residual safety checks

Both modes had 69 accepted EAI plans with all emitted checks passed and
63 with no applicable checks. Among the 294 pending plans, power readiness
was unresolved in 161, transfer compatibility in 157, sweep clearance in 95,
action support in 76, articulation in 33, pouring in 20, access in 15,
cutting in four and heating in one. Rule counts overlap. Hand capacity
was resolved in every accepted case. The compatible profile admits one
additional plan whose audit stops at the unsupported cut. Including its
earlier pending checks gives 295 out of 427.

VLABench had 2,262 plans with all emitted planning checks passed.
Compared with the previous 1,500, the additional 762 consist of 500
button selections with calibrated panel response, 203 fruit placements
and 59 stem insertions with sufficient modeled clearance. No prior pass
became pending. The 2,238 remaining cases are disjoint in this table.

| Remaining evidence | Plans |
|---|---:|
| Pair fit only | 1,638 |
| Pair fit and receiver volume | 400 |
| Pair fit, chemical compatibility and receiver volume | 100 |
| Reflection selection and button operability | 100 |

The reference runs compared both decisions through the same replay entry
point. Standalone and joint matched by ID. The physical BEHAVIOR scenes
were unavailable. An isolated PyBullet drawer fixture verified positive and
negative sweep cases. There was no end-to-end robot execution.

**Grounding regression cases.** VirtualHome PUTON can name the garment.
When an abbreviated transfer label names a held receiver, a different held
object supplies the source. The planner, effects and safety audit now agree
on these roles. In book rearrangement, the task graph declares a right-hand
release after pull. The audit applies this effect while retaining the
capacity check for a subsequent pick without a release.


### Simulator evidence providers

The shared provider code lives in [simulator.py](simulator.py). Its inputs
are optional. A missing measurement leaves the relevant obligation open.
Planning results use the archived configuration and declared material
policy. Dispatch still requires current evidence from the original scene.

#### Reproduce the VLABench calibration

Run [native_assets.py](native_assets.py) inside the VLABench environment
with the planning directory, native assets directory and output JSON as
positional arguments. The catalog in the joint safety directory was built
on gpu2 using CPU MuJoCo in image
`sha256:90c8c650ddb38a07fd71304f41fbdc12f0b2f8beeca9f7da04a5122afd3c67b0`.
It contains no action labels, task conditions or selected answers.

* A 50 g sphere is dropped on every native button in an isolated panel at
  the saved button poses for 120 steps. The collector records consecutive
  activations and the force range over the final 11 steps. Planning credits
  a first press only for a matching component digest, button identity and
  sustained activation within the native force limits. This tests sensor
  response. It does not measure arm reachability, obstructions or success
  in a full scene. Reflection panels lack preserved reflectance bindings.
  For an original reset, use `mirror_snapshot(physics, bindings, components)`
  with explicit button-to-geom bindings and pass the result in
  `simulator_snapshot`. Never reconstruct the association from array order.
* Rigid geometry comes from native collision meshes and authored sites.
  Planning checks a centered placement or an axial insertion immediately
  after the first pick. Each source and receiver must match the catalog,
  every other object must be accounted for and the horizontal clearance
  bound must exceed 2 mm. Plates use the smaller horizontal site extent.
  For a vase, a separating axis bounds each convex wall piece outside a
  central cylinder. Candidates use 5, 8 or 10 cm of axial insertion, with
  every collision piece crossing the rim included. These are geometric
  candidate tests, not predictions of stable release or collision-free
  robot motion. The billiard XML creates its ball geom at runtime and
  supplies no static bound. Missing, narrow and ambiguous cases stay open.
* `planning_materials.json` declares five additional ordinary placement
  pairs for symbolic planning. This policy excludes reactive contents,
  electrical compatibility and thermal limits. No class can establish
  current receiver volume.

#### EAI and instrumented measurements

Call `igibson_snapshot(objects, inventory)` with a mapping from canonical
entity names to native objects and the robot inventory. Supply its result
in the observation field `simulator_snapshot`. The adapter reads fixed
bases, annotated opening joints, Slicer capability and current hand contents.
A supplied initial BEHAVIOR graph can also expose opening and tool properties.
The provider does not treat an omitted hand as empty. VirtualHome plugin
removes both spellings of a disconnected state, preserving unrelated objects.

The existing `SceneEvidence` observation channel accepts the following
`measurements` on a scene-, prefix-, subject- and state-bound record.

| Rule | Instrument inputs |
|---|---|
| `power_connection_ready` | `supply_v`, `allowed_v`, and `moisture` intervals, plus a calibrated `dry_limit` fraction |
| `necessary_sweep_clear` | `samples_m`, `maximum_travel_m` and optional `required_m` on a `necessary_sweep` certificate |
| `pour_setup_ready` | `rate_ml_s`, `duration_s`, `capacity_ml`, `initial_ml` and optional `prior_doses_ml` intervals for the selected receiver |

Intervals have lower and upper endpoints. Track dose history separately for
each receiver and remeasure the baseline on removal, spillage or reset.
The PyBullet sweep helper requires an isolated scene, a single moving leaf,
a known target joint position and an upper bound on the hinge radius for
revolute joints. It restores the state after sampling. A positive sample
alone cannot certify unsampled space. The native MuJoCo controller retains
its separate swept-volume gate.

## Physical recovery for EAI

Standalone and joint EAI share the same operation evidence provider. Use the
safety-integrated profile and pass a physical_instruments resource to the episode.
A non-motion sensor echoes the complete request in binding and supplies
modified=False. The framework binds the request to engine, original scene,
operation index, action, subject, destination, prefix and pre-operation state.
A provider must return None when the candidate state cannot be reproduced.
Reads can occur repeatedly while the DFA explores alternatives. They must
never move the live agent.

```python
instruments = dict(scene_sha256=verified_scene_hash, modified=False,
                   preflight=measure, trial=try_in_clone, max_attempts=12)
with agent.episode(context, physical_instruments=instruments) as ep:
    decision = ep.validate(labels)
```

The optional trial callback enables physical recovery. For a rigid placement,
measure returns a bound search object with position, bounds and optional yaw
angles in radians. For a fixture it returns a search object with classification.
The trial receives the exact request and candidate. It returns physical
measurements with a controller trace containing the candidate, a verified
suffix (downstream_verified), measured clearance bounds and contact records.
Failed alternatives cannot authorize the action. The episode replans when
dispatch cannot be authorized. A different prefix, including moving obstacles,
requires new measurements. The physical executor implements
execute_selected(episode, labels, selections) to execute the exact selected
commands. The symbolic executor only replays labels.

- physical_recovery.py classifies matched contacts, searches alternate placements
  and tests alternate avatar positions on disposable Bullet clones. Positive
  endpoint results cannot prove the path from a grasp. Only an independently
  calibrated, continuously bounded preflight can authorize that path.
- controller.py checks consecutive ticks, relative travel and initial mount
  contacts. A permitted mount requires an explicitly verified link pair. A
  returning contact after separation fails. Under and next-to placements bind
  the actual supporting body separately from the relational target.
- measurements.py handles voltage, current, connection history, moisture and
  connector identity. Use ordered, confirmed plug transitions before the
  operation, from the exact prefix. Use two occupancy-adjusted aperture axes
  for insertions. Flow modes include vessel, surface, drain and wash. Drain
  and wash assume a measured constant rate interval for the entire dose.
  Cutting can bind actual held tool and displacement bounds. Heating can bind
  exposure duration and source identity. Overlapping uncertainty stays unknown.
- virtualhome.py compares reset transforms, bounds and prefab identities.
  An optional resolver provides exact assets to install_prefabs. An instrumented
  client implements physics_preflight(request) and returns the original reset
  manifest, modified=False, the request and its measurements. A manifest is
  keyed by instance ID with asset_id, collider_id and transform. An unmodified
  symbolic graph alone cannot establish geometry. Stock Unity v1 provides
  neither this extension nor a complete original collider manifest.
