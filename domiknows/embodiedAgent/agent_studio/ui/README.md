# Embodied Agent Studio GUI

Use the browser interface to edit a [DomiKnowS embodied agent](../../README.md),
validate its configuration and see how observations affect a plan. The first
example runs on CPU and requires no simulator, training data or checkpoint.

Hover over an example, control or status to see what it means. Use **Tab** to
show tips on focusable controls, **Esc** to dismiss a tip and **F1** for workspace help.

## Shared world and scene editor

Open **Designer → World graph**. All tabs start with the same [base vocabulary](../../world.json). The graph covers people, robots, objects, containers, locations, materials, physical states, actions, time, events and transitions. Each agent can add classes and typed relations under **Vocabulary and extensions**. Pick a parent and name a new type, or select a domain and range to add a relation. Search by label or full identifier. Only new terms need names.

1. Open **cabinet**. Choose **insert** in the domain graph to see required facts and effects. In **Logical constraints**, select the action, predicates, logical operator and optional negation. **Edit formula** opens an existing formula. **Add formula** or **Update formula** writes the draft into YAML. The visual builder handles common two-predicate operation formulas. Use the source editor for more complex expressions supported by the unary rule compiler.
2. In **Playground**, select an example. Choose **Cabinet** and use **Add object**, then add a **Medicine**. Select the medicine as the subject, **inside** as the relation and the cabinet as target. **Scene preview** distinguishes asserted facts from derived facts, including the inverse containment link.
3. Set opened and stored to false, transferring to true and allowed to true. The plan opens the cabinet before inserting. Set allowed to false and check that the permission rule rejects insertion. Removing a permission check does not remove the independent requirement to open the cabinet first.
4. **Bind type** tests membership of the subject in the selected concept. **Bind relation** tests the chosen triple. Bindings apply by object identifier across examples, so reuse an identifier only for the same role. Unknown membership leaves a predicate unresolved. Contradictions between direct and derived observations remain visible to the guard.
5. Use **Ctrl+Space** in the YAML, JSON or formula editor. A malformed YAML draft pauses visual editing and keeps the last valid graph visible while Designer remains open. Fix invalid example JSON in its editor. Save committed changes with **Export YAML**. Unapplied formula drafts and temporary Playground types stay in the tab.

### Policies and ontologies

**Profiles and rule settings** controls the current agent. Add named collections, toggle them, move a collection first, then choose which collection or agent override to edit. Manual resolution requires an explicit override when profiles disagree. Priority uses the first applicable profile. Strict prefers enabled checks. Agent settings take precedence. For operational rules choose planning, dispatch, post or completion within the rule's declared stages. A scene axiom is enabled or disabled for the whole revision.

The shared operation rules activate when the agent declares the predicates they need. The following example extends the cabinet YAML. The profile keeps permission checks on. The dispatch override blocks unresolved permission. An action's own preconditions still apply.

~~~yaml
world:
  classes: {MedicineCabinet: Cabinet}
  relations: {lockedBy: [Cabinet, Agent]}
  axioms:
    single_keyholder: [sub, MedicineCabinet, [max, 1, lockedBy, Agent]]
  profiles:
    household: {cabinet_permission: true}
  use: [household]
  strategy: manual
  evidence:
    cabinet_permission@dispatch: block
~~~

Evidence settings choose block, warn, refresh, replan or infer. Inference uses the configured scene bindings on episode binding. Further recovery depends on the active observer, planner and retry budget. A warning can permit unresolved evidence, so review warnings before using a profile outside simulation. Explicit violations still reject the action. Physical controller checks and benchmark-specific sensor contracts may impose additional restrictions.

**Import OWL** reads OWL/XML and preserves full identifiers. Review imported statements under **Ontology rules**. Replacing an axiom disables the original for this agent and creates a replacement. Unresolved imports and unsupported statements block launch. The browser does not download referenced documents. The current bounded object reasoner supports class and object property assertions, inverse and transitive properties, property chains, Boolean class expressions and qualified object cardinalities. Full OWL 2 DL, arbitrary datatypes and unrestricted cyclic inference remain outside verified coverage.

### Training and reproducibility

**New temporary type** shares a definition across this tab's examples. Objects remain local to each example. **Promote** adds the type and its temporary ancestors to the agent. Training with referenced temporary types asks once per submission. **Include for this launch** snapshots them for the sweep, **Promote and train** updates the agent on successful submission and **Cancel** leaves the queue unchanged. The dependency scan covers inline scene objects. Uploaded datasets and external adapters require their own vocabulary handling.

Built-in world-enabled runs write world.json in the run directory with the effective vocabulary, policies, selected axioms, engine version and scenes. The local demonstration ranker records the digest in its checkpoint. Resuming a paused job reuses its saved YAML, source snapshot and examples and checks that digest. The native adapters keep their own checkpoint formats.

A compatible local reasoning service starts on demand in STUDIO_HOME/reasoning. Leave RDFSHARP_ENDPOINT unset for local operation. For a managed endpoint supply RDFSHARP_ENDPOINT and RDFSHARP_TOKEN in the worker environment. Remote endpoints require HTTPS. The token belongs outside YAML and datasets. A missing service, inconsistent scene or exhausted search blocks reasoning. Browser previews use the bundled worker and do not call the remote endpoint.

## Start Studio

### Standalone packages

Once published, use `pipx run embodied-agent-studio` or `npx embodied-agent-studio`
from any directory. The packages include the built UI and example agents.
See the [standalone instructions](../../../../studio/README.md) for prerequisites and options.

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

The launcher installs missing dependencies and builds the UI. It reuses the checkout's `.venv` or creates `studio/.venv`. See [environment and rebuild options](../README.md#start).

Click **×** on any tab to close it, or focus the close button and press
Enter or Space. Expand **Recently closed** in the sidebar and select a tab
to restore its draft, page and selected run. Studio remembers the last ten
closed tabs across reloads. Closing a tab leaves running jobs in the queue.

Open **Running** to see active and queued jobs followed by run history,
newest first in each group. **All instances** includes the local catalog
and [other Studio catalogs](../README.md#other-studio-catalogs). Select a
Studio instance or search by port, agent, operation, status, host, PID, run
or batch. Select a row to open the saved configuration and results in a
new Overview tab. Running also works when all agent tabs are closed.

Combine **Status**, **Host** and **GPU** with the instance and text filters.
Use **Start from** and **Start through** for a local time range including
the final minute. Elapsed limits use whole seconds and exclude queue waits.
Choose **Sort by** and **Order** to sort active runs and history separately.
Missing values sort last. Studio saves the selected instance, search text,
filters and sort order in the workspace catalog. They survive browser
refreshes and Studio restarts using the same catalog. **Reset filters**
saves the default view.

Choose **Save as…**, enter a unique name and select **Save view** to keep
the current filters and sort order. Switch between them using **Saved views**.
After making changes, choose **Update view** to replace the saved settings,
**Revert** to restore them, or **Save as…** to create a separate view.
**Reset filters** keeps all named views. **Delete view** removes the selected
view after confirmation and leaves the current filters in place.

Other instances refresh every five seconds. Their Overview tabs are
read-only. Use the row controls in Running when the owner is configured.
**Stale** means an active record has gone three minutes without a fresh
heartbeat or startup timestamp. Its last reported status is shown in History.

Each row shows the host, assigned physical GPU or CPU, worker PID, stage,
progress and elapsed time. Queued runs show wait time. Elapsed time starts
at staging and stops when the run ends or pauses. A dash means no value has
been reported. Native jobs can report optimizer steps or prediction counts
without a known total.

Use **Pause** on built-in training to save at the next epoch boundary.
**Resume** queues a new run from that checkpoint and the original source
snapshot. The paused row shows the new run ID. **Stop** cancels a queued
or active job. Native commands support Stop only.

## Try the cabinet agent

1. Open a **cabinet** tab. Keep the **local** host and **cpu** device.
2. In **Designer**, choose **Validate agent** to check the
   [cabinet configuration](../../examples/cabinet.yaml).
3. In **Playground**, keep the supplied example and choose **Generate plan**.
   The cabinet starts closed. The planner should choose `open`, then `insert`.
   Inspect the trace to see when `opened` and `stored` become true.
4. In **Examples · editable JSON array**, change only `allowed` to `false`.
   Keep `transferring` true and generate the plan again. The permission rule
   now blocks insertion, so the planner reports `No admissible plan`.

To see exactly which action fails, paste this example into the same editor
and choose **Generate plan**. The explicit proposal lets Studio evaluate
each step even when the planner cannot find a valid solution.

```json
[
  {
    "instruction": "Store the item in the cabinet",
    "observation": {
      "opened": false,
      "stored": false,
      "allowed": false,
      "transferring": true
    },
    "proposal": [
      {"name": "open", "params": {}},
      {"name": "insert", "params": {"destination": "cabinet"}}
    ]
  }
]
```

The trace should accept `open` and reject `insert`. The item stays unstored.
Remove `proposal` to return to automatic planning.

## Runs and troubleshooting

- **Overview** shows job events and logs. Closing a tab leaves the job running.
  Use the job controls to stop it. Press Ctrl+C in the terminal to stop the server.
- **Training** launches training jobs. **Checkpoints** lets you select a saved
  model for the playground. See the [Studio guide](../README.md) for EAI,
  VLABench, joint runs, datasets and remote workers.
- If the page is missing or stale, rebuild the UI from the repository root
  with `npm --prefix domiknows/embodiedAgent/agent_studio/ui run build` and refresh the browser.
  The backend serves `domiknows/embodiedAgent/agent_studio/ui/dist`. Edit [app.tsx](app.tsx) and
  [app.css](app.css) in this directory, then rebuild.
- Run `npm --prefix domiknows/embodiedAgent/agent_studio/ui test` to check the UI logic. The test
  runner requires Node.js with `--experimental-strip-types` support.
