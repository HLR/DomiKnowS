# HMM × DFA × Büchi planning

Run the [symbolic delivery example](examples/temporal_delivery.py) from the
repository root.

```powershell
python -m domiknows.embodiedAgent.examples.temporal_delivery
```

The HMM favors picking first. The action DFA requires inspection first.
Picking creates an obligation to release the item. The example runs the
symbolic executor and prints the next hidden-state distribution, DFA state
and pending obligations for each confirmed action.

## Interact one action at a time

For a local temporal agent with a per-action executor, keep the same episode
open while the environment changes. Each call to `step()` plans a complete
continuation and executes at most one action. Pass `step(plan)` to use an
explicit complete continuation. Inspect the confirmed product after each
interaction.

```python
with agent.episode(observation, hmm=hmm, action_dfa=dfa) as episode:
    while True:
        outcome = episode.step()
        state = episode.product.state
        print(outcome.status, state.steps, state.dfa, state.belief, state.temporal.pending)
        if outcome.status != "advanced":
            break
```

Planning and validation leave the confirmed state unchanged. A confirmed
step retains observed facts, likelihood, remaining token budget and temporal
obligations. Completion and escalation end dispatch. A fresh episode starts
from the initial state. Whole-plan adapters retain their own dispatch
boundary. For interactive EAI and VLABench sessions see
[persistent live state](agent_studio/README.md#persistent-live-state).

### Update a local episode between actions

Call `episode.update_observation(observation)` with a full observation, or
`episode.refresh()` with a configured observation provider. Changed facts
progress the temporal rules that reference them. For example, an external
change to `ready=True` can satisfy `eventuallyL(ready('op'))` at zero action
cost. Inspect the returned verdict before planning again. A witnessed safety
violation blocks further plans for this product. The action count and HMM
belief stay unchanged. See [live observation transitions](agent_studio/README.md#observation-driven-transitions)
for the Studio sensor names and optional HMM likelihoods.

## Step-by-step delivery visualization

```powershell
python -m domiknows.embodiedAgent.examples.temporal_delivery --visualize test_regr/runs/temporal_delivery/delivery.html
```

Open the printed file link in a browser. The self-contained replay opens
at pickup. Use the numbered actions, arrow keys or Play to follow the
confirmed execution. The graph unfolds the executed path over time. Each
column combines the inspection DFA state D, the Büchi monitor state M and
the distribution over hidden states H0 and H1. M numbers identify distinct
monitor states in order of first visit. A star marks an accepting visit.

The three smaller graphs follow the same selected action as the product.

- **HMM** shows the posterior after observing the action and the predicted
  belief for the next step. Arrow labels give learned transition probabilities.
  Line widths encode posterior × transition. These are the normalized flows
  in the product graph's **Given selected action** view.
- **DFA** shows D0, D1 and a rejecting sink. The highlighted edge supplies
  the D coordinate of the next product state. D1 accepts all actions under
  this one rule. World preconditions still apply.
- **Büchi** shows the current monitor state and its possible destinations
  for individual actions under clear conditions. A repeated M number denotes
  a self-loop. Expand **All clear-path transitions** for the complete table
  over these actions, including states outside the executed path. A holding
  observation without clearance rejects regardless of action. The monitor
  alone does not check physical preconditions or the inspection DFA.

| Action | What to watch |
| --- | --- |
| Inspect | The DFA blocks pickup despite its 55% HMM probability. Inspection moves D0 to D1 and completes the first recurrence round. |
| Pick | The observed holding fact becomes true. Clearance is required and the unload obligation becomes pending. |
| Release | The confirmed release clears unload and achieves delivery. Inspection remains due for a future round if the stream continues. |

The four active edges split the HMM probability of the selected action.
Each edge carries the source belief times its emission probability times
the hidden transition probability. Switch to **Given selected action** to
normalize the four edges to 100%. The incoming sums then reproduce the
next hidden-state belief. Hover over an edge for the factors.

**Legal share** is a diagnostic that redistributes probability across
immediately admissible actions. It does not account for future feasibility.
The best-first planner uses the original HMM probabilities of complete
feasible plans. The replay verifies the predicted states against the
committed execution history and checks the probability sums before export.

### Choose actions and replan

Select **Interactive** or append `#interactive` to the exported file URL.
The first diagram previews inspection. The history starts empty. Each
button shows the current HMM probability of its action.

| Try | What happens |
| --- | --- |
| Pick before Inspect | The DFA rejects pickup. The red column shows the hypothetical HMM response. The actual belief and action budget stay unchanged. |
| Release before Pick | The world precondition fails even if the DFA permits release. |
| Inspect, then Test unsafe pickup | This attempt projects a holding observation without clearance. The Büchi monitor rejects it. The original clear observation is retained. |
| Inspect, Pick, Check stop | The delivery goal and pending unload obligation prevent stopping. Replan suggests Release. |
| Wait three times | Two actions remain. No suffix can complete all three required steps. Undo a wait and replan. |

**Replan** uses the current simulated prefix. **Follow plan** applies the
entire suggested suffix. You can instead choose the next action manually.
**Undo** dismisses a blocked attempt or restores the preceding simulated
state. **Reset** starts over. Switching to Replay preserves the exploration.

Export enumerates the legal prefixes of this five-action example. For each
prefix it restores the symbolic facts, HMM belief, DFA and monitor history
in a separate episode and runs the same product search. The offline viewer
looks up these computed results. It never dispatches commands to hardware.
Stop checking and replanning do not consume actions. The table below the
diagrams describes the displayed decision. The buttons show the next choices.

## Enable a temporal episode

Add a mapping of named rules to the existing agent configuration. This
example assumes declared actions named inspect, pick and release, and
Boolean observations named holding and clear.

```yaml
max_tokens: 12
temporal:
  inspect_round: "recursL(did_inspect('op'))"
  unload: "responseL(did_pick('op'), did_release('op'))"
  clearance: "alwaysL(ifL(holding('op'), clear('op')))"
```

```python
with agent.episode(observation, hmm=hmm, action_dfa=dfa) as episode:
    plan = episode.plan()
    predicted = episode.product.last_plan
    verdict = episode.validate(plan)
    if verdict.accepted:
        outcome = episode.execute(plan)
        confirmed = episode.product.history
```

With temporal rules enabled, `plan()` uses the product search in place of
the configured proposal planner. Pass an external plan to `validate` or
`execute`. Both enforce the same rules. Existing episodes without temporal
rules keep their original planning behavior.

- Use a `DiscreteHMM` with local action names as symbols, or pass
  `hmm_labels={"inspect": 0, "pick": 1, "release": 2}` for integer symbols.
  An HMM generation head exposing `production_hmm` can also be supplied.
  Pass `instruction_tokens` for a prompt-conditioned snapshot.
- The optional local `action_dfa` consumes action names. Local preconditions,
  candidate arguments, projected effects, guard checks and goals still apply.
  HMM and temporal action indicators distinguish action names, while existing
  dispatch guards handle arguments.
- The planner snapshots static HMM matrices on CPU. It filters the belief by
  the current emission, then propagates through the transition matrix. Zero
  support removes an action. Search ranks prefixes by cumulative HMM
  probability without length normalization. Omitting the HMM gives breadth-first
  search. Exact search can be expensive. The episode token bound defaults to
  256 and `product_search_limit` defaults to 10,000 generated successors per
  search. Exhaustion raises `NoPlan`.
- `episode.product.state` holds the committed belief, action DFA state,
  temporal state, round status, cumulative log probability, step count and
  optional bound domain state. The history includes the initial state.
  Speculation and validation leave it unchanged.

## Compiler and semantics

The compiler lowers Boolean operands through the agent's native DomiKnowS
graph constructors and predicate compiler. Each operand is a unary operation
predicate or Boolean LC expression such as `notL`, `ifL`, `andL`, `orL` or
`equivalenceL`. Temporal operators use the following supported patterns.

| Formula | Meaning on the event stream |
| --- | --- |
| `alwaysL(p)` | Every event satisfies p |
| `eventuallyL(p)` | At least one event satisfies p |
| `recursL(p)` or `alwaysL(eventuallyL(p))` | Infinitely many events satisfy p |
| `responseL(p,q)` or `alwaysL(ifL(p,eventuallyL(q)))` | Every p has a q at the same or a later event |
| `nextL(p,q)` or `alwaysL(ifL(p,nextL(q)))` | Every p requires q on the immediately following event |
| `untilL(p,q)` | q occurs and p holds at all earlier events |

Rules are conjoined. The deterministic Büchi automaton records outstanding
obligations and tracks which recurrence and response conditions still need
a visit in the current acceptance round. Different conditions may be met
on different events. The compiler enumerates Boolean guard valuations and
reachable monitor states. It rejects unsupported syntax and bounds the
state × alphabet table to 100,000 entries by default.

For existing graph constraints, bind the native concepts and use named
logical constraints as operands.

```python
from domiknows.embodiedAgent import compile_temporal_graph
from domiknows.generation import PredicateBinding
from domiknows.graph import Graph, Concept
from domiknows.graph.logicalConstrain import ifL

with Graph("motion_rules") as graph:
    operation = Concept(name="operation")
    holding = operation(name="holding")
    clear = operation(name="clear")
    ifL(holding("op"), clear("op"), name="safe")

program = compile_temporal_graph(
    graph,
    [PredicateBinding(holding, "holding", "motion"),
     PredicateBinding(clear, "clear", "motion")],
    {"clearance": "alwaysL(safe)"},
)
assert program.accepts_lasso([], [{"holding": True, "clear": True}])
```

Supply `temporal_program=program` to an episode with the corresponding
declared predicates. A caller cannot replace an agent's configured rules.
`compile_temporal_constraints(formulas, predicates)` provides the equivalent
entry point for configuration expressions.

### Compile a fixed event alphabet directly to Büchi

Use `compile_temporal_buchi` when each action name or integer label always
has the same Boolean evidence. The compiler evaluates the native guards once
per symbol, then explores only transitions realizable by those symbols.
The result is a `BuchiAutomaton` over the supplied keys. For facts that vary
with world state, keep using a `TemporalProgram` and supply evidence at each step.

```python
from domiknows.embodiedAgent import compile_temporal_buchi

events = {
    name: dict(pick=name == "pick", release=name == "release", check=name == "inspect")
    for name in ("pick", "release", "inspect")
}
machine = compile_temporal_buchi({
    "unload": "responseL(pick('op'), release('op'))",
    "inspect": "recursL(check('op'))",
}, events)
assert machine.accepts_lasso(["pick"], ["release", "inspect"])
assert not machine.accepts_lasso(["pick"], ["inspect"])
```

For named logical constraints, pass `graph=graph` and `bindings=bindings`
and use expressions such as `alwaysL(safe)`. Every event must supply Boolean
evidence for all referenced predicates. With integer keys in the model's label
range, the resulting machine can be passed directly to `BuchiGenerationHead`.

## Finite execution and evidence

Each local event combines the current `did_<action>` indicator with the
post-action facts. Initial facts establish preconditions. They do not consume
an event. Simulation uses projected effects. Dispatch advances the committed
monitor only after the observed postconditions and post-action guards pass.
Missing Boolean evidence rejects a step. Replanning retains the confirmed
prefix, including outstanding obligations and the remaining token budget.
For checks that must prevent an unsafe action before execution, use existing
dispatch guards as well as temporal rules.

A finite plan must satisfy the ordinary goal and DFA, clear all pending
obligations and complete one recurrence round when recurrence is requested.
This is a finite progress requirement. It cannot certify continued progress
in an unknown environment. For an explicitly repeating infinite event word,
use `program.accepts_lasso(prefix, loop)` with a nonempty loop.

## Registered domains

A registered episode combines its bound policy (including any safety wrapper)
with the temporal monitor and optional HMM over integer labels. Map event
names to the current vocabulary's label IDs using `temporal_labels`.

```python
agent = create_agent(
    runtime, "vlabench",
    temporal_labels={"press": vocab.label_for_token("skill:press"),
                     "end": vocab.eos_label},
    temporal={"press": "eventuallyL(did_press('op'))",
              "finish": "responseL(did_press('op'), did_end('op'))"},
    max_tokens=16,
)
with agent.episode(scene, hmm=hmm) as episode:
    labels = episode.plan()
```

Here `create_agent` is the adapter from `test_regr.embodied_runtime`.
Each token, including EOS, is one event. Registered whole-plan executors
support label indicators only. A successful dispatch commits the plan trace.
A failed whole-plan dispatch provides no confirmed token-level prefix.
Replay keeps the independent benchmark verdict alongside the selected verdict.

The [local tests](../../test_regr/generation/test_embodied_temporal_product.py)
and [joint fixture test](../../test_regr/JointEmbodiedAgentInterface/test/test_temporal_product.py)
exercise the compiler, probabilistic search and domain binding.
