# Embodied Agent Studio

New to the GUI? [Run the cabinet example and inspect a denied action](ui/README.md).

Studio is a single-user web IDE for this DomiKnowS checkout. It runs from the Git root. The Python backend owns the queue and catalog. Local processes, remote SSH jobs and persistent workers run independently of the browser.

## Edit temporal rules and inspect the compiled Büchi automaton

Open **Automata → Temporal rules**. The editor calls the native
[`compile_temporal_buchi` compiler](../README_temporal.md#compiler-and-semantics)
after a short pause in typing. Edits reset playback. **Compile rules** retries
the current draft. The local Python server needs the DomiKnowS graph and
generation dependencies. This view does not change task YAML or run a simulator.

1. Start with **Delivery example**. Choose **Next step** to consume `pick`.
   The pending list now contains `unload`. Consuming `release` clears it,
   while `inspection` remains owed until `inspect` occurs.
2. Choose **Jump to cycle**. A cycle must return to the same monitor state
   and next loop position. Double rings mark accepting states. Click any
   cycle node to inspect its obligations. The graph shows outgoing edges of
   the active state. The table shows every reachable state and transition.
3. Replace the second formula with `recursL(andL(did_pick('op'),did_inspect('op')))`.
   The run survives forever, but no event satisfies both predicates. The
   resulting cycle rejects. Try `alwaysL(notL(did_release('op')))` instead.
   The first release now blocks the run. **Jump to violation** locates it.
4. Open **Event evidence and formula guide** to change the predicate values
   associated with each symbol. Use Boolean values for every referenced
   predicate. Add or remove symbols in the prefix and loop. The editor
   supports up to ten named rules, twelve events, 24 prefix symbols and
   twelve loop symbols. The compiled table has a 1,024-entry budget.

**Infinite lasso → Check this word against temporal rules** copies the
current alphabet, prefix and loop. Studio supplies one predicate per event
and a starter rule requiring the first loop symbol to recur. Replace it
with your own rules. The temporal verdict evaluates the event stream
independently of HMM hidden-state recurrence.

## Inspect an infinite lasso

Open **Automata → Infinite lasso**. The local Python server uses the DomiKnowS generation package, Torch and NetworkX. This view needs no GPU, simulator or checkpoint. To carry over an EAI or VLABench example, commit actions in **Examples** and choose **Use trace as lasso prefix**. This imports the example’s illustrative HMM and committed actions. The infinite-word verdict concerns hidden-state recurrence only. The bounded task goal, domain DFA, temporal rules and simulator verdict remain in their own views.

1. Choose **Patrol and charge**. The prefix runs once. The loop repeats forever. Append symbols with **+ Add**, remove the last symbol with **⌫** or click a symbol to jump to its first occurrence. Select which hidden states count as accepting.
2. Use **Next step**, **Back**, **Play** or **Reset**. At step zero the synthetic start is active. Each step previews the next input symbol and every reachable successor. The initial distribution selects the first emitting state. Later arrows use the hidden transition followed by the destination state's emission. The converted automaton keeps exactly the positive-support edges.
3. Use **Jump to cycle**. Purple follows one run and green shows all possible branches. A cycle returns to the same hidden state and loop position. The view shows one representative cycle per reachable accepting strongly connected component. For rejected words it shows surviving nonaccepting cycles, if any.
4. Try **Transient visit** to see why visiting an accepting state once is insufficient. **Two periods** returns to the same hidden state only after two repetitions of a one-symbol loop.

Under **Edit HMM and convert to Büchi**, supply a discrete HMM with 1–5 states and 1–12 distinct symbol names. Each probability row must sum to one. Choose a prefix of up to 24 symbols and a nonempty loop of up to 12. Studio uses `DiscreteHMM.to_buchi` and `accepts_lasso` to decide the entire infinite word before playback. Acceptance means at least one supported run revisits every selected set infinitely often. It says nothing about the probability mass of the infinite word.

### Generalized Büchi acceptance

In **Patrol and charge**, leave H2 in F1, choose **Add accepting set** and check H1 in F2. The repeating run alternates between the two sets. Change F2 to H0 alone to see rejection. H0 occurs only in the prefix. Each set can contain several alternative states. A single run must meet all sets, even when separate branches together would cover them. The cycle labels identify set membership and show which sets the displayed run visits. Studio supports up to ten sets.

```python
machine = hmm.to_buchi(accepting_sets=[{2}, {1}])
accepted = machine.accepts_lasso(["start"], ["patrol", "charge"])
prefixes = machine.to_prefix_dfa(loop=["patrol", "charge"])
```

The Python constructor `BuchiAutomaton(..., accepting_sets=[...])` and the lasso API also accept an empty family, which requires only an infinite run. A family containing an empty set rejects all words. Supply either the ordinary single set or the generalized family. For fixed temporal events, `compile_temporal_buchi(rules, events, generalized=True)` emits a separate set per liveness rule in declaration order.

### Compare liveness-aware planning and recovery

In **Automata → Live checkpoints**, use a trained joint EAI and VLABench checkpoint,
set the VirtualHome root and choose **Load liveness and recovery comparison**.
Keep private Unity enabled. Review the [editable task preset](ui/livenessComparison.json)
and launch the comparison. Studio submits two jobs with the same checkpoint arguments,
task definitions and seeds. Each job runs six tasks across seeds 42–45 (24 episodes).
EAI repeats the configured scene with different execution seeds. VLABench resets its
scene per seed. Each VLABench pick menu splits the configured HMM pick mass equally
among available objects. The checkpoint supplies the learned action scores.

| Mode | Search and execution |
| --- | --- |
| Off | Rank paths by score, execute the original plan and stop on failure. |
| On | Prioritize unmet action and Guard obligations, reopen pruned paths when needed and replan using simulator feedback. |

Both use the shared HMM × DFA × Büchi decoder with the same hard constraints and Guard.
The comparison switches `liveness` and `replanning` together. Use the four-way
comparison for the separate question of disabling automata constraints.

Select either run to see paired results by domain, task and seed. A success needs
both simulator goal confirmation and a valid accepting stop after an executed action.
The finite episode checks required visits and pending obligations. It cannot prove
infinite recurrence. Errors count as failures, and incomplete pairs stay out of both
rates until both outcomes arrive. A gain means only On succeeded, a loss means only
Off succeeded. Replans count explicit retries after failed actions. Open an episode
to inspect the decoder search, denied Guard probes, observations and restored state.
The paired change measures the combined effect of planning and recovery on these
scenarios. Repeated seeds on a single scene give limited evidence about new scenes.

### Live generalized acceptance for EAI and VLABench

Studio uses the shared `HMMDFABuchiDecoder.decode_actions` search for both domains. Open **Automata → Live checkpoints**, select a joint checkpoint and choose a task. Under **Optional discrete HMM**, insert or edit the action HMM before launch. The planner uses the current belief, DFA state, monitor, confirmed labels, visits and Guard duties. Omitting the HMM gives each supported action a factor of one. Changing rules replays the journal and starts a fresh search.

The **Planning and recovery** panel identifies the decoder and reports reopened paths. The plan log score sums the checkpoint log probabilities of every label of each action and the final EOS, plus one HMM log probability per action. The menu instead normalizes the one-step scores over legal actions. Sensor updates are applied only upon observation. The predicted monitor can anticipate a sensor reading but cannot discharge an actual obligation. Reloading an existing controller reconstructs the product before decoding.

The **Planning and recovery** panel shows the lookahead, paths expanded, retries and exclusions. During constrained search the three retained paths prioritize fewer missing action sets and pending duties, then model score. With replanning enabled, the controller can reopen up to twelve deferred paths if the beam finds no completion or only a retry. Completed routes still compete on checkpoint and HMM probability including the stop token. A bounded search can miss a valid route.

A transient failure favors a different first action. After two failed attempts at the same prefix with unchanged observations, the action is blocked until a confirmed action or changed sensor reading. The counters survive controller reload. Explicit simulator exclusions and failed execution witnesses stay blocked at that prefix. Previewing a route or refreshing identical evidence cannot clear an exclusion. The legal menu continues to show normalized model probabilities, so the recovery plan may differ from its top choice.

Open **Automata → Live checkpoints**. Each live controller compiles the active rules with generalized acceptance. Try `recursL(did_walk('op'))`, `recursL(did_open('op'))` and `eventuallyL(obs_goal('op'))` on the toilet task. For fruit use a disjunction of the available pick predicates, then `recursL(did_place('op'))` and the same observed goal. The action names come from the task menu.

The panel shows the first confirmed witness for each set, current membership and projected visits. Each candidate plan has its own coverage. A preview, inspection or rejected command cannot earn an action visit. Changed observations can independently discharge sensor rules. Rule edits replay the confirmed journal. Version 4 controller saves include coverage and witness provenance, verified by replay in the same scene. Start a new episode for older controller saves. Trained model checkpoints are unchanged.

A finite episode requires one visit per set, no pending duties or safety failure and an accepting DFA stop. An outstanding response must still be discharged even if it cleared earlier. Planning can anticipate sensor evidence, while a real stop requires the reading. The simulator must also report success for a scored win. Only the infinite lasso analysis decides infinite recurrence.

## Explore task automata

Open **Automata** in the sidebar or choose **Explore EAI and VLABench automata** in Playground. Switch benchmarks and tasks using the menus. Changing tasks resets the trace. These examples run locally and leave jobs, YAML and checkpoints untouched.

| Benchmark | Task | Try this |
| --- | --- | --- |
| EAI | Turn on the light | Switch the light first. The domain allows the operation but the temporal order rule blocks it. Open the cabinet and check the pending obligations. |
| EAI | Set the table | Walk to the sofa, replan, then grasp the plate and place it on the table. Try checking stop after grasping. |
| VLABench | Sort fruit | Pick the apple and try placing it on the pear. Inspect the rejected object token, then replan. Picking the pear first leaves too few steps to finish. |
| VLABench | Select painting | Press the wrong button. The operation is legal but the requested button remains outstanding. Undo and try button 1. |

Green marks the committed state. The diagrams show the proposed next transition on preview or replan, and the last attempted transition after a click. A rejected action leaves the trace unchanged. **Check stop** checks the goal, the domain end token and the Büchi obligations. **Take next step** follows one suggested action. **Undo** backs out of a legal but unsuccessful branch.

Each action expands to a sequence of native labels in the joint runtime. The DFA checks those labels and accepts an operation boundary if it can end with EOS. The temporal compiler tracks the example's extra order and response rules. The two hidden states have illustrative emission and transition probabilities. Action buttons compare the raw HMM probability with its share among immediately legal actions. Replanning uses raw sequence likelihood over feasible completions, so a legal action can still lead to a dead end.

Studio bundles the product planner's results for every reachable prefix of these four symbolic examples (up to three operations). The examples use EAI fixture vocabulary and small VLABench scenes. They do not execute in a simulator or use a selected checkpoint. Finite completion checks do not prove infinite-run acceptance.

To refresh the bundled data after changing the examples or policies, run these commands from the repository root with the joint runtime dependencies installed. The first command also writes a standalone viewer.

```powershell
python -m test_regr.JointEmbodiedAgentInterface.studio_automata --html test_regr/runs/agent_studio_automata/index.html
npm --prefix domiknows/embodiedAgent/agent_studio/ui run build
```

### Live checkpoints

#### Edit the running product automaton

In **Automata → Live checkpoints**, start a single EAI or VLABench task with
the current worker. Automated comparison suites keep their fixed rules.
The checkpoint supplies the raw operation likelihood. To include a discrete
HMM, open **Optional discrete HMM → Insert example HMM** before launch.
The example is illustrative. Replace its parameters in the task JSON with
your own. For the toilet lid template the optional field can look like this

```json
{
  "hmm": {
    "symbols": ["walk", "open"],
    "initial": [1, 0],
    "transition": [[0.2, 0.8], [0.1, 0.9]],
    "emission": [[0.8, 0.2], [0.2, 0.8]]
  }
}
```

Give each action one column in symbol order. Use 1–24 states and normalized
rows. The HMM emits before transitioning. Each legal action receives its
checkpoint likelihood times its HMM predictive probability, normalized over
the legal menu. Beam search includes the same HMM factor at every operation.
Only a confirmed action advances the belief. Omit `hmm` for the original
checkpoint scoring. The neural checkpoint itself exposes no HMM posterior.

1. In **Live temporal rules**, expand **Action predicates and operators**.
   Try `nextL(did_walk('op'), did_open('op'))` for EAI or
   `alwaysL(notL(did_button0('op')))` for VLABench select_painting.
2. Choose **Apply and replan**. The worker recompiles the monitor and replays
   confirmed actions without calling the simulator. An invalid rule or a
   guard that rejects the prefix leaves the active rules intact. Each edit
   consumes a decision revision. Changes apply to the current session only.
3. Compare the previous and current plan, stop permission, pending and owed
   rules, and the legal probabilities before and after the edit. Immediate
   guard violations zero an action. A pending eventuality can change the plan
   or prevent stopping while leaving immediate probabilities unchanged.
4. Click an action in **Preview** to inspect the product transition without
   executing it. **Load previous rules** restores the earlier draft. Apply
   again to commit it. **Decision history** retains each revision.

#### Observation-driven transitions

Live sessions consume the first observation and subsequent changes to Boolean
sensor facts. Supply Boolean values or null for unknown readings, including
the simulator success flag. **Observe and replan** takes a reading without
executing an action. The **Observation transitions** panel shows changed inputs, rules
evaluated, pending obligations and recurrence progress. An identical reading
leaves the state unchanged.

- `obs_goal('op')` reads simulator success. New task templates include
  `eventuallyL(obs_goal('op'))`. Even a complete action sequence must wait
  for measured success before this rule allows stopping.
- `obs_witness_open('op')` reads the Unity flag for the action named `open`.
  `obs_witness_pick_first('op')` reads the grasp sensor when available.
  Expand **Action predicates and operators** for the session's current names.
  Adapters can also return `facts={"ready": True}` to expose `obs_ready`.
- `responseL(did_walk('op'), obs_witness_open('op'))` incurs a duty on a
  confirmed walk. A subsequent observed opening can discharge it without
  another command. This alone does not establish who opened the lid.

An action uses its pre-dispatch observation. The worker applies the post-action
reading separately, even if execution failed. Only confirmed actions consume
the action DFA, command prefix, HMM transition matrix and action deadlines.
Sensor changes advance only rules that read the changed facts, with all
`did_*` false on the observation event. An action-only `nextL` survives
observation events. Missing required evidence suspends dispatch until known.
A witnessed safety violation stays recorded for that rule set. A new sensor
journal entry invalidates the preview, even if a reading returns to its old
value. Identical readings leave the preview valid.

The beam may propose a continuation awaiting a future sensor outcome.
For example, `nextL(did_place('op'), obs_ready('op'))` lets the planner
propose placing the object as its last action. The next relevant event must
still satisfy the rule before the session can stop. Predictions never clear
the committed obligation. To condition hidden-state
beliefs, optionally add `"sensor_likelihoods": {"obs_goal": [0.1, 0.9]}`
inside the task's `hmm` object. Each entry gives the probability of a true
reading in each hidden state, strictly between zero and one. The initial
reading and changed known readings update the belief by Bayes' rule.
Without that mapping, observations leave the HMM belief unchanged.

Version 3 controller checkpoints store sensor changes by confirmed action
count. Rule edits and reloads replay this journal. Older version 2 checkpoints
lack observation history and require a fresh session.

#### Guard authorization and replanning

Open **Automata → Live checkpoints** and edit the task JSON before launch.
The optional `guard` field uses action names from that menu. For example,
the EAI toilet lid task can require opening the lid within two confirmed
actions after walking.

```json
{
  "guard": {
    "permissions": {"walk": true, "open": true},
    "obligations": {
      "finish": {"trigger": ["walk"], "discharge": ["open"], "within": 2}
    }
  }
}
```

For VLABench the fruit template declares a delivery duty after either pick.
Each trigger creates an entry tagged with its target. A matching discharge
action settles all open entries for that rule. Use separate rules for
distinct targets that require different discharge actions. Omit `within`
to require discharge by episode end. Deadlines count confirmed actions,
including the discharge itself. Waiting in the UI does not consume time.

- Unlisted actions inherit permission from the task menu. An explicit
  `false` denies permission and `null` leaves it unknown. Both block dispatch.
  Instruction grounding can also deny an action. Guard checks remain active
  in the automata-off comparison. A denied action retains its raw model
  score and receives zero legal probability.
- The worker uses DomiKnowS Guard during search and checks the latest
  observation again before execution. If permission changes, the worker
  skips dispatch and replans. A projected deadline breach removes the edge.
  Outstanding mandatory duties prevent an accepting stop.
- VirtualHome checks open/closed and on/off capabilities and the resulting
  object flags. VLABench checks painting button sensors and uses available
  grasp sensors to check possession and release. A failed or unknown required
  witness leaves the confirmed product unchanged. Other operations rely on
  simulator receipts. These checks do not certify collision avoidance or
  continuous motion safety.
- Select **Preview** to see a Guard transition, evidence sources and missing
  evidence owners. **Obligation ledger** shows mandatory `guard/` entries
  and `temporal/` entries derived from pending Büchi rules. Recurrence rounds
  remain visible under **Owed**. Editing temporal rules rebuilds their ledger
  from confirmed events and preserves independent guard duties.
- The worker saves guard configuration, evidence, unanswered checks and
  ledger progress. Reload verifies reconstructed duties and uses current
  observations for authorization. Restart separately deployed workers and
  launch a fresh session to use the updated runtime.

#### Persistent live state

Each interactive EAI or VLABench worker saves `automaton-state.json` in
its run directory at the initial observation and after every decision.
Reopen the same running session in **Live checkpoints** to continue.
**Reload saved automaton** reconstructs the current product from the
confirmed actions and active rules, then replans. It does not execute
commands, reset the simulator or rewind the scene.

The worker retains the checkpoint prefix, HMM belief, domain DFA path,
pending and owed rules, completed recurrence round and current failure
exclusions. Preview, inspection, observation and failed actions never
consume an action event. A rule change reinterprets the confirmed prefix.
The checkpoint carries an episode ID and revision. Before dispatch the
worker marks the command unresolved until its result is recorded. Restore
rejects an unresolved command or a mismatched episode.

This file stores controller state only. It cannot restore a terminated
Unity or MuJoCo process. A new task or reset scene starts a new episode.
An adapter that retains the environment can use `LiveSession.save_state`
and `restore_state` with its own stable episode ID and expected revision.

#### Launch and operate a simulator

Open **Automata → Live checkpoints**. Select a completed native training run from this Studio instance. The worker uses the same host, model paths, device request, agent YAML and evaluation settings as native inference. If the SSH container was replaced, enter its current name in the optional override. The saved host stays unchanged. Use a container with access to the original training files, dataset and model directories. Restart any separately deployed HTTP worker with the current transport code before using it.

1. Choose a template and check its JSON against your checkpoint vocabulary and simulator. Use a benchmark-compatible profile. The live worker supports standalone EAI, VLABench planner adapters and both planner heads of joint checkpoints. It uses VirtualHome, VLABench SkillLib and a sensor-guided press for `select_painting`. It does not evaluate the learned low-level controller.
2. For EAI, enter the trusted installation directory containing `virtualhome/legacy/comm_unity.py`. Select **Launch a private headless Unity scene** on Linux to start `virtualhome/legacy/exec_linux_07_01.x86_64` in scene 0 on a temporary port. Leave it unchecked to attach to a running scene with the client defaults. Attached scenes are never reset by the worker. Map each object token to its actual Unity node ID in `objects`. Use VirtualHome verbs in the checkpoint vocabulary. Set `tl_goal` for the domain policy and `goal_states` for independently observed object states. BEHAVIOR scenes and relational Unity success tests are unsupported.
3. For VLABench, install the upstream simulator, assets and MuJoCo on the worker. Use a task name, optional instruction and optional simulator seed. Each operation is a pair such as `["press", "button1"]` or `["pick", 0]`. Supported skills are press, pick and place. Numeric targets index the sorted observed entity table starting at zero. Verify the table before executing. The worker stops if numbering changes.
4. Declare the temporal formulas over `did_<action>` events. Use distinct operation labels whose token sequences are prefix-free. **Start simulator session** loads the checkpoint and observes the scene. The session selector reopens a running job or its recorded decisions. The worker releases the simulator after 15 idle minutes, 256 decisions, simulator success or **End session**.
5. **Execute** sends one real simulator command. **Inspect** shows a rejected edge without dispatch. Each successful receipt advances the checkpoint prefix, DFA and monitor. A failed receipt leaves the prefix intact and refreshes the observation. Physical side effects cannot be undone. End and restart after an unexpected partial change. **Observe and replan** refreshes camera frames or Unity object states without sending a command.

#### Run the joint verification suite

In **Automata → Live checkpoints**, select a joint training run and enter the worker directory containing `virtualhome`. Choose **Load joint verification suite**, review the JSON, then **Run verification suite**. This starts fresh private scenes and runs automatically. Expand a finished episode to inspect the proposed transitions, probabilities, simulator receipts and pending obligations at each step.

The default suite runs the toilet lid, faucet, painting and fruit tasks with seeds 42 and 43. VirtualHome randomizes execution in scene 0 using the requested seed on each replay of confirmed actions. These are repeated trials of the same layout. VLABench seeds the simulator, Python and NumPy before task sampling. Its fruit menu assumes three fruits at sorted indices 0–2 and a container named `plate_seen`. Review the entity table if you change the seeds or assets.

Each episode inspects one blocked operation without execution. The worker follows the checkpoint's constrained plan for up to six simulator attempts. After a rejection it verifies that the product state stayed fixed and observes again before replanning. When private Unity reports an impossible script, the failed command is excluded at the current step. The planner can still propose it after a successful walk. A retryable failure can return the same action. The episode stops on simulator termination, an empty plan or the attempt limit.

Use the evaluation arguments that match the checkpoint's training vocabulary. For example, a small EAI training subset can omit `walk`. Studio reports a missing token as an episode error. Changing the training limits at inference can invalidate the saved label mapping.

For private Unity scenes, inspect `lid_trace` on the toilet task. The legacy `PRE_FUR_Toilet_01` prefab can report a true raw flag for a closed lid. Studio uses the reset graph to interpret the initial flag and decodes later changes relative to it. A walk alone or an open command with no observed change cannot turn a closed lid into a successful observation.

For `select_fruit`, Studio matches the fruit in “Put the … into …” instructions to the observed entity table. When exactly one entity matches, other picks stay visible with their raw checkpoint scores and zero conditional probability. The observation lists these exclusions under `grounding_blocks`. Unknown or ambiguous descriptions leave the checkpoint ranking unchanged. This rule uses the visible instruction and entity names. VLABench still checks whether the placement succeeded.

The numerator counts episodes with a committed action, simulator goal and accepting stop. The denominator includes all episodes in a finished suite, including errors. A completed worker can report failed episodes. Compare raw counts and inspect the errors before interpreting rates. These small interactive checks measure the joint planner with simulator skills, not the learned motor controller or benchmark-wide task accuracy.

#### Compare automata and replanning

For a live Guard persistence check, add `"verify_guard": true` to the suite
JSON and configure at least one Guard-denied action per task. The worker
inspects the denied action, verifies that no simulator receipt or state
advance occurred, and reloads the product after each confirmed nonterminal
action. Review `guard_probe` and `reloads` in the episode records. Inspect
the simulator goal independently of the accepting stop. A correct action
sequence can still manipulate the wrong object.

Select **Load four-way comparison** in Live checkpoints. Review the JSON and the matching joint evaluation arguments before choosing **Run four verification jobs**. Studio schedules a separate worker for each setting. All four use the same checkpoint recipe, task menus and seeds. Each worker needs its own GPU allocation while running. The comparison table groups runs by launch and updates as workers finish.

The default comparison uses seeds 42–45 for the toilet lid, faucet, computer, painting, fruit and mahjong tasks. Each setting gets 24 fresh episodes. The fruit and tile menus enumerate observed objects other than the table and destination, including cases with different object counts. Studio builds a response obligation for every pick. The instruction-based fruit filter is active in every setting.

| Switch | On | Off |
|---|---|---|
| Automata | The native DFA and Büchi monitor filter actions and restrict when the plan can end. | The planner scores menu sequences and EOS without either filter. The same automata audit attempted edges and score the committed trace. |
| Replanning | Search again from each fresh observation, including after a failure, up to six attempts. | Execute the initial sequence in order. Stop on failure or when the sequence runs out. |

The comparison isolates automata enforcement within the checkpoint planner. All settings retain the same skill interfaces, object grounding, horizon and sequence likelihood scoring. Seeds are matched across settings, with VirtualHome using the same layout. SkillLib receives the full simulator environment for motion planning. The worker uses fresh camera views at decision boundaries. Studio inspects one blocked probe when enforcement is on and a blocked edge is available. The violations column counts attempted commands flagged by the audit, excluding inspection probes. The goals column counts observed simulator goals. Success additionally requires a committed action and an accepting stop. Errors stay in the denominator. The replans column counts refreshes after rejected attempts.

#### Recovering from a wrong painting selection

Choose the live VLABench `select_painting` template and keep all three buttons available. Inspect the table to see a DFA rejection. Execute a button and compare the receipt with the simulator goal. The robot lifts clear of the previous choice, approaches the selected button and descends in small increments until the touch sensor confirms a sustained press or the episode ends.

If `stage_success` is true and `task_success` is false in a continuing episode, the robot pressed a distractor. Studio leaves `select` pending and excludes that button from the next plan. Its raw checkpoint probability remains visible and its conditional probability drops to zero. **Observe and replan** keeps this exclusion. Follow the updated plan using **Execute**. A missed contact remains retryable. An episode ending without the simulator goal is a failure. Verify both **Simulator goal reached** and an accepting product state before counting a success.

Private legacy Unity scenes reset and render the confirmed script plus the requested operation on each click. This preserves object bindings across decisions. Studio reads the recorded scene changes because this Unity version returns its initial graph after rendering. Use one object per class in these traces. Attached sessions send only the new operation and require a server that retains bindings and updates its graph.

If a checkpoint moved, enter the trusted replacement path on the worker. Standalone EAI and joint training use a checkpoint file. VLABench uses the planner adapter directory. The training recipe, data, vocabulary and backbone must match the replacement weights. Expand **Native evaluation arguments** to adjust the recipe before launch.

For joint checkpoints in the original Studio job layout (`<jobs>/<run ID>/<output>/<checkpoint>`), the live worker verifies the SHA-256 of that run's `src.zip` against its `job.json`. It restores the training runtime in the new session directory and adds the current Studio and temporal visualization modules. The `training_runtime` event records the original run ID and source hash. Keep the training archive and checkpoint accessible inside the same worker container. Missing or modified training archives fail the launch. External checkpoint paths use the current runtime. Both paths retain the model loader's vocabulary and knowledge compatibility checks.

The neural checkpoint row shows the product of causal token probabilities for the operation given the current observation and confirmed prefix. The product row renormalizes over immediately supported, legal menu choices. The neural heads do not expose an HMM posterior. The example mode retains the illustrative HMM. Search uses a width-three beam, raw sequence likelihood including EOS and the specified lookahead (1–8 operations). A missing plan means this search found no completion. It does not establish impossibility. The simulator outcome and constraint stop verdict are independent.

## Start

### Standalone packages

Once published, use `pipx run embodied-agent-studio` or `npx embodied-agent-studio`
from any directory. The packages include the built UI and example agents.
See the [standalone instructions](../../../studio/README.md) for prerequisites and options.

### Development checkout

From the repository root, run either command with standalone Python 3.12+ and Node.js with npm (tested with Node 24). Leave Conda first.

```sh
pipx run studio/run.py
```

Or use npx with the local launcher.

```sh
npx --yes ./studio
```

Open [Studio](http://127.0.0.1:8731) once the server starts. Repeat the same command for later sessions. Append `--port 8732` to use [port 8732](http://127.0.0.1:8732).

The launcher uses the checkout's `.venv` if present. Otherwise it creates `studio/.venv` and installs DomiKnowS and Studio dependencies. The first download includes PyTorch and can take several minutes. It uses uv when available (Python 3.12 for new environments), or the launcher's Python and pip. Use `--environment PATH` to select a dedicated environment or an existing benchmark environment with your GPU dependencies.

The launcher installs npm dependencies from the lockfile and builds the UI. Later starts skip unchanged setup. Use `--refresh` to recheck Python dependencies and reinstall and rebuild the UI. Use `--worker` for a worker without the UI. On a server, forward the loopback port over SSH.

Run a single backend process per catalog. Stop it with Ctrl+C. A restart picks up pending work and checks existing run IDs. Set `STUDIO_HOME` before launch to change the default backend directory of `~/.agent-studio`. With scheduling stopped, back up the entire directory, including catalog.db, sources, datasets and run folders. Remote artifacts that have never been retrieved also require a backup on the execution host.

## Other Studio catalogs

Running automatically lists each `STUDIO_HOME/*/catalog.db` alongside the
local catalog. The scheduler continues to manage only its own jobs. Other
catalogs are opened read-only, including when their servers are offline.
To enable controls or include a catalog elsewhere, add an `instances.json`
file under the dashboard's `STUDIO_HOME`. For example, these settings link
two sibling catalogs to their existing loopback servers.

```json
{
  "native26resume": {"port": 8737},
  "native27": {"port": 8738}
}
```

Each key defaults to a directory name relative to the dashboard home.
Set `home` in an entry for a different directory. Omit `port` for read-only
history. Use only trusted Studio instances. Before forwarding a control,
the dashboard checks the run ID and creation time with the owning server.
The local `/api/v1/runs` endpoint stays local. Other summaries are available
at `/api/v1/instance-runs`.

## First run

1. Open a cabinet tab and choose **Designer → Validate agent**. Edit the graph or YAML. The local example uses Boolean state, a required open cabinet and an explicit permission rule.
2. Open **Training**. Start with one seed, the CPU device and the supplied example. The example defines three stages. Four epochs means twelve checkpoints. For sweeps enter comma-separated seeds and learning rates. An explicit stage learning rate takes precedence over the optimizer default.
3. **Overview** shows per-run events and logs. Select a history entry or open it in a new tab. Pause built-in training at the next epoch boundary. Resume creates a new run pinned to the original snapshot. Stopping a job is separate from closing its tab.
4. **Checkpoints** ranks matching agent configurations and modes. A negative weight minimizes a metric. Missing mandatory values remain unverified. Choose a checkpoint to open it in the playground. These scores are training measurements unless an adapter emits validation measurements.
5. In **Playground**, try a custom instruction or edit the JSON array. Use a second example with permission denied. Inspect the trace and select a step to copy its resulting symbolic state as input for replanning. Use Split and Link inputs to compare models on the same inputs. A user-supplied proposal is evaluated as a proposal. Remove it for generation.
6. For a new domain, use **Blank agent**, import a declarative definition or place an example YAML in `domiknows/embodiedAgent/examples`. Registered Python extensions can expose a callable under the `domiknows.studio` entry-point group. Install the same extension in the backend and worker environments. The callable receives the job dictionary, YAML path and an event function, and returns a terminal status. Emit numeric fields with `emit("metric", loss=...)` and use simple filenames such as `epoch-1.pt` for checkpoints. Only install trusted plugins.

## Benchmark modes

The built-in Studio training path fits a small next-action model for declarative agents or an instruction and position model for EAI and VLABench. It uses the framework training objectives and the selected domain DFA. **Joint benchmark** selects the joint runtime and vocabulary. The small model is trained for one domain per run. It does not replace the full joint vision-language model or its controller.

- EAI accepts an example index, an optional local eai_path on the first input, or an observation with the domain's required fields. The default loader uses the benchmark cache.
- VLABench uses `[{"example":0,"root":"/absolute/path/to/planning"}]`. Use independent training data for actual training. A custom instruction overrides the example instruction. The lightweight model is text-based. Use a native adapter for visual training.
- Use **Datasets** to version a dedicated backend directory and reference it as `dataset:/` in root or eai_path. A host-visible shared directory can instead be referenced directly. Absolute paths are interpreted on the worker. Joint mode also requires EAI vocabulary data.
- **Native benchmark commands** accepts a JSON array of CLI arguments. Use worker-visible paths for model weights and data. A relative output path is resolved in the job directory. The native programs own their model formats and resume arguments. Use **Prepare native evaluation** on a completed training run to review the matching model arguments, then **native-evaluate** to start a fresh process. For standalone VLABench, select the evaluation corpus and split explicitly when evaluating outside the training validation split.
- Joint native evaluation with `--both-domains` loads a shared Stage 1 checkpoint and the matching controller using the training vocabulary, data limits, vision encoder and graph. It evaluates the held-out EAI and VLABench examples through their respective native heads. Use the original training dataset roots for this operation. The original joint `evaluate-planning` command remains available for VLABench-only evaluation without that flag. Custom model architectures and training protocols can require additional arguments. Check them before launch.
- Use `cuda:0` in native arguments for a single assigned GPU. The scheduler sets `CUDA_VISIBLE_DEVICES` to the selected physical index. The native card reports that index, worker PID, optimizer step count and peak allocator memory. Review the Events panel for gradient-bearing CUDA parameter counts. Check the actual predictions and metrics separately from process exit status. The small Studio models cannot load native checkpoints.
- **Replay** evaluates reference plans through framework_replay and is separate from prediction. Pass `["--root","/path/to/planning"]` for VLABench. Physical observations and simulator-specific resources are separate inputs. An accepted plan can still have pending safety evidence. The built-in playground performs symbolic simulation and DFA inspection only. It never commands hardware.

## Remote execution

The browser connects only to the loopback backend. Treat access to it as access to your local account and configured execution hosts. Keep credentials in the SSH agent, host configuration or environment variables. Do not enter secrets in YAML, datasets, arguments, logs or source files. Review **Sources** before transferring. The snapshot filter covers the relevant source trees, includes eligible untracked files by default and supports per-tab exclusions. It excludes common generated paths, credential filenames and files over 16 MB. It is not a general secret scanner.

Use **Hosts** to save profiles and inspect each environment. An SSH profile requires a noninteractive OpenSSH alias, an absolute interpreter path and a POSIX host. The bootstrap copies the supervisor and transport under `~/.agent-studio`. The optional container field selects an existing Docker container with the same home path mounted. Alternatively set apptainer to an absolute image path. Example profiles follow.

```json
{
  "lab": {"mode":"ssh","alias":"research-node","python":"/opt/studio/bin/python","slots":2,"reserved":[0],"maxLoad":80},
  "worker": {"mode":"worker","port":9100}
}
```

For a persistent worker, set the same high-entropy `STUDIO_TOKEN_9100` environment variable in the backend and worker processes before launch. Run `python -m domiknows.embodiedAgent.agent_studio --worker --port 9100` on the target and use `ssh -N -L 9100:127.0.0.1:9100 research-node` from the backend host. The worker accepts executable snapshots. Keep it on loopback and use a separate trusted account.

Select cpu, auto for GPU placement, or a physical device index visible to the selected host. Reserve devices shared with other workloads. Memory and utilization are sampled through nvidia-smi. The scheduler coordinates its own jobs and cannot reserve a device against unrelated external processes. Preemption is opt-in and limited to lower-priority Studio training with a recorded checkpoint. Worker provisioning, host access, dataset licenses and a functioning GPU driver remain deployment requirements.

## Verification

```powershell
.venv/Scripts/python -m pytest domiknows/embodiedAgent/agent_studio/test_studio.py test_regr/JointEmbodiedAgentInterface/test/test_agent_framework.py -q
npm --prefix domiknows/embodiedAgent/agent_studio/ui test
npm --prefix domiknows/embodiedAgent/agent_studio/ui run build
```

The Python tests also need pytest and httpx. The frontend tests use Node 24. Test the host probe, a small CPU run and a checkpoint round trip before scheduling a large experiment. Full reference counts measure DFA acceptance, independently of model quality or physical task success.

See [native decoding validation](NATIVE_PROGRESS_VALIDATION.md) for GPU results, training margin configuration and decision traces.
