import React, { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

const topics: Record<string, string[]> = {
  "Getting started": [
    "Open cabinet under New agent tab for a small example. Choose Blank agent to start your own configuration.",
    "In Designer, validate the configuration. In Playground, inspect the examples and choose Generate plan. Open Running to check the job.",
    "Tabs keep their own settings. Closing a tab leaves its jobs running. Recently closed restores a tab."
  ],
  Running: [
    "Monitor queued, active and finished jobs. Search by agent, PID or run ID. Filter by instance, host, GPU or status. Reset filters to see hidden runs.",
    "A queued job is waiting for capacity. Staging transfers inputs. Running shows the worker’s physical GPU and process ID. Open a row for details and logs.",
    "Save a named view to reuse filters. Pause is available only for supported training jobs. Stop requests cancellation."
  ],
  Overview: [
    "Inspect the selected run, progress, predictions and submitted configuration. Read the log for the first error if a job fails.",
    "A successful process exit means the job finished. Check task success, exact matches and simulation results separately."
  ],
  Designer: [
    "Open World graph to add a concept, typed relation or ontology rule. Import OWL accepts OWL/XML object axioms. Check unsupported statements before launch.",
    "Combine profiles and set overrides by rule and stage. Manual requires a decision for each conflict. Priority uses the first match. Strict prefers enabled checks.",
    "Define the observations, actions and goal. Preconditions restrict when an action is available. Effects describe how it changes the world.",
    "Use the graph and YAML editor to inspect constraints. Validate before training. A valid configuration can still describe an unreachable goal."
  ],
  Training: [
    "Select a host and device. Choose stages, set epochs and learning rate, and review the example data before launching.",
    "A sweep creates one job per combination of seeds and learning rates. Start with one seed to check the setup.",
    "For native models, expand Native benchmark commands. Supply a JSON array of command-line arguments and select native-train. Use paths available on the execution host."
  ],
  Experiments: [
    "Filter the run history to compare experiments. Check the dataset, split, agent, seed and source snapshot before comparing scores.",
    "Compare held-out results separately from training examples. Look at individual failures when aggregate scores hide differences."
  ],
  Automata: [
    "Temporal rules compiles named DomiKnowS formulas over event evidence. Step through pending obligations, inspect every transition in the state table and jump to a cycle or violation.",
    "Infinite lasso converts an HMM into a Büchi automaton. Step through the prefix and repeating loop, then jump to a cycle to inspect hidden-state recurrence. Examples can send their committed trace to this view.",
    "Choose an EAI or VLABench example. Click an action to commit it or inspect why it was blocked. Green marks the current state.",
    "Check stop tests completion. Replan shows the best remaining feasible suffix for this example. Undo backs out of a dead end.",
    "These bounded symbolic examples use illustrative HMM probabilities and bundled domain policies. They run independently of your checkpoint and jobs."
  ],
  Playground: [
    "Select a concept and add an object. Choose a subject, relation and target. The preview checks the current scene and shows inferred facts.",
    "Temporary types are shared within this tab. Promote to include them in the agent YAML, or keep them local and choose whether to include them when training.",
    "Choose a checkpoint and edit the JSON examples. Generate plan runs an interactive example. Batch inference evaluates a collection.",
    "Inspect one prediction at a time. Step through its trace to see which choices were available and which constraints affected the plan.",
    "Use native-evaluate for benchmark models. Replay checks supplied reference plans against the configured rules."
  ],
  Checkpoints: [
    "Set the selection policy for the agent and mode. Choose which metrics to maximize or minimize and set any required limits.",
    "A Pareto checkpoint has no competitor that is at least as good on every objective and better on one. Inspect trade-offs before opening a checkpoint in Playground."
  ],
  Hosts: [
    "Use local for this machine, SSH for a configured alias or worker for a connected service. Edit the host JSON, save it and inspect the device inventory.",
    "Use allowedGPUs to restrict physical indices and reserved to exclude devices. Set idleOnly to true to require an idle GPU. Min GPU MiB is the free memory needed to start.",
    "For example, set allowedGPUs to [0, 5, 6] to restrict a host to three cards. Changing an active host requires its jobs to finish first."
  ],
  Sources: [
    "Review the files included in a versioned source snapshot. Each job runs the submitted version. Later edits apply to new submissions.",
    "Check the snapshot identifier when reproducing a result. Model and dataset paths must also be available on the selected host."
  ],
  Datasets: [
    "Use the catalog to select the data for a run. Confirm its identifier and split before training or comparing results.",
    "For ad hoc inputs, edit the examples in Playground. Native commands use the paths passed in their argument list."
  ],
  "Metrics and safety": [
    "DFA means deterministic finite automaton. It filters action sequences according to the active constraints. A search timeout leaves feasibility unknown.",
    "Reference acceptance tests a supplied plan. Exact match compares generated actions with that plan. Goal success evaluates the resulting state and temporal requirements.",
    "Physical success comes from simulator execution. A successful symbolic plan can still fail because of motion, contact or grasp errors. Missing safety evidence remains unresolved."
  ]
};

const tips: Record<string, string> = {
  "Blank agent": "Start a new tab with a minimal agent, one action and a goal you can edit.",
  "Open cabinet": "Open the cabinet example in a new tab to try planning on CPU.",
  "Recently closed": "Restore a draft, its settings and its selected run from the last ten closed tabs.",
  "Close tab": "Close this tab without stopping its jobs. Restore it from Recently closed.",
  "Duplicate tab": "Copy this tab and its current settings into a separate tab.",
  "◫ Split": "Show two tabs side by side. With one tab, Studio creates a copy.",
  Unsplit: "Return to a single pane. Both tabs stay open.",
  "Validate agent": "Submit the current configuration for validation. Check Overview for the result or errors.",
  "Export YAML": "Download this tab’s agent definition as a YAML file, including your latest edits.",
  Import: "Choose a .yaml or .yml file to replace this tab’s agent definition.",
  profile: "Choose benchmark-compatible rules or the safety-integrated profile for this agent.",
  "Domain graph": "Read the required facts on the left and the resulting changes on the right. Select an action to edit it.",
  requires: "Enter the facts that must hold before the action as a JSON object. Leave the field to apply.",
  effects: "Enter the facts changed by this action as a JSON object. Leave the field to apply.",
  "Action name": "Name a new action or select an existing action above to edit its requirements and effects.",
  "Add action": "Add the named action to the graph. Existing actions keep their settings.",
  Predicate: "Name a fact the agent can test, such as opened or allowed.",
  "Add predicate": "Add this fact to the agent’s list of predicates.",
  "Logical constraints": "Define rules that restrict which actions the agent may take.",
  Remove: "Remove this constraint from the current agent definition.",
  "Rule name": "Give the constraint a name you can recognize in validation results.",
  Action: "Enter the action this constraint applies to, such as insert.",
  formula: "Write a logical expression using the agent’s predicates. For example, require permission whenever an item is transferred.",
  "Add formula": "Add the named rule and its expression to the YAML constraints.",
  "Accessible destination template": "Require an open destination during transfers. The action defaults to insert.",
  "Agent settings": "Edit each setting as JSON. Leaving a field applies the change to the YAML.",
  observations: "Map observed facts to input fields so the agent can read the current state.",
  goal: "Enter the facts that a successful plan must make true.",
  recovery: "Set how often the agent can refresh observations or replan after a failure.",
  training: "Define a training recipe or a sequence of stages and their settings as JSON.",
  "Agent source · YAML": "Edit the agent definition directly. Changes update this tab’s graph and settings.",
  "Checkpoint": "Choose a saved model for this tab, or leave it empty for a fresh model or symbolic planning.",
  "Training pipeline": "Choose a recipe or build an ordered list of training stages.",
  supervised: "Replace the training configuration with the supervised learning recipe.",
  "dfa-aware": "Replace the training configuration with a recipe that uses action constraints during learning.",
  "two-stage": "Replace the training configuration with the two-stage recipe.",
  stageChoice: "Choose supervised learning, constraint loss or reinforcement learning, then select Append stage.",
  "Append stage": "Append the selected stage to the explicit training stages in the agent definition.",
  "Instruction for the first example": "Change the instruction in the first JSON example while keeping its observation and other fields.",
  "Native benchmark commands": "Show command-line arguments and actions for native benchmark training, evaluation and replay.",
  "Prepare native evaluation": "Open Playground with evaluation arguments based on this training run and its execution host.",
  "Use this state for replanning": "Replace the examples with this step’s resulting state and remove the proposed plan.",
  "Inference and safety": "Compare accepted predictions, measured task success, missing evidence and violations.",
  "Run history": "Select a run ID to load its settings here, or use Open to inspect it in a new tab.",
  "Open ↗": "Open this run in a new Overview tab, leaving the current tab unchanged.",
  "Submitted configuration": "Show the settings recorded when this run was submitted.",
  "Metric key": "Enter a numeric event field such as loss or training_accuracy to chart it.",
  "Alert above": "Flag the widget if its latest value exceeds this optional threshold.",
  "+ Widget": "Add a chart for the metric and threshold entered here.",
  "Final observations": "Compare the last reported metric values across matching completed runs.",
  "Use best eligible checkpoint": "Open the highest-scoring eligible checkpoint in a new Playground tab.",
  "Inspect manually": "Inspect this checkpoint in Playground even though it did not qualify under the selection policy.",
  "Open in playground": "Open a new Playground tab using this checkpoint.",
  "Ranked checkpoints": "Review checkpoint scores and eligibility under the selection policy.",
  "No eligible checkpoints": "Check the agent, joint mode, required metrics and limits in the selection policy.",
  "Environment and device probe": "Inspect an execution host’s Python environment, dependencies and GPU availability.",
  "Dataset catalog": "Manage versioned inputs that Studio can copy to the execution host.",
  "Absolute dataset directory": "Enter the absolute path of a dedicated dataset folder on the Studio backend machine.",
  "Import version": "Copy this folder into the dataset catalog. Choose Use in this tab to attach it to jobs.",
  "Use in this tab": "Attach this dataset version to jobs submitted from this tab.",
  Selected: "This dataset version is already attached to this tab.",
  "Use host paths": "Detach the selected dataset and use paths available on the execution host.",
  "Studio instance": "Limit the list to one Studio catalog, or show runs across all available instances.",
  "Search runs": "Match part of an agent, operation, status, host, PID, instance, port, batch or run ID.",
  Status: "Filter by the recorded job state. Stale means the last active report is out of date.",
  Host: "Show runs assigned to a specific execution host.",
  GPU: "Filter by physical GPU index, CPU execution or unassigned jobs.",
  "Sort by": "Choose how to sort runs within each group. Missing values appear last.",
  Order: "Choose ascending for smaller or earlier values first, or descending for larger or later values first.",
  "Start from (local)": "Include runs that started at or after this local time. Runs without a start time are excluded.",
  "Start through (local)": "Include runs that started through the end of this local minute.",
  "Min elapsed (s)": "Show runs lasting at least this many whole seconds, excluding queue wait.",
  "Max elapsed (s)": "Show runs lasting at most this many whole seconds, excluding queue wait.",
  "Saved views": "Apply a named set of filters, search text and sorting options.",
  "View name": "Enter a unique name for this view. Names are compared without regard to case.",
  "Save view": "Save these filters and sorting options under the new name.",
  Cancel: "Discard the new view name and keep the current filters.",
  "Update view": "Replace the selected view’s saved filters and sort order with the current settings.",
  Revert: "Restore the selected view’s last saved filters and sort order.",
  "Delete view": "Remove this named view after confirmation. The current filters remain applied.",
  "Active and queued": "Jobs waiting for resources, staging inputs, starting or running.",
  History: "Review completed, paused, cancelled, failed and stale jobs.",
  "Pausing…": "Studio requested a pause at the next epoch boundary.",
  "Resuming…": "Studio is creating a run from the saved checkpoint.",
  "Stopping…": "Studio is waiting for the worker to confirm cancellation.",
  Events: "Show the most recent structured events for the selected run.",
  Logs: "Read the latest process output and error messages for the selected run.",
  Queue: "List job IDs, execution hosts, operations and status across Studio instances.",
  "New agent tab": "Open an example or a blank agent without changing your current tab.",
  "No open tabs": "Choose an example in the sidebar or restore a draft from Recently closed.",
  Workspace: "Select a workspace for the current agent, or open Running to browse all jobs.",
  Inspector: "Check the selected tab’s execution settings, run status and latest event.",
  Agent: "The agent definition loaded in this tab.",
  Instance: "The Studio catalog that owns the selected run.",
  Mode: "Joint mode combines EAI and VLABench. Standalone mode uses one agent.",
  Device: "The requested device for a draft or the physical device assigned to a run.",
  PID: "Process ID of the worker executing the job on its host.",
  "GPU utilization": "Percentage of time the assigned GPU was busy at the last reading.",
  "Free GPU memory": "Available memory on the assigned GPU at the last reading, in MiB.",
  Stage: "The latest reported phase of training or evaluation.",
  Progress: "Completed epochs, samples, optimizer steps or rollouts reported by this job.",
  Snapshot: "Identifier of the source archive pinned to this job.",
  Log: "Path to the process log on the execution host.",
  "Open help": "Open guidance for the current workspace. Press F1 from anywhere in Studio.",
  "Close help": "Return to the workspace. You can also press Escape.",
  "Search help": "Filter help topics by a word or phrase in their title or body.",
  "Clear search": "Clear the help search and show every topic.",
  device: "Enter cpu, auto for a compatible GPU, or a physical GPU index on the chosen host.",
  host: "Choose where this job runs. Auto searches the configured hosts for compatible capacity.",
  adapter: "Select the implementation that connects this agent to its runtime.",
  joint: "Use the joint EAI and VLABench benchmark implementation for native commands.",
  link: "Share example edits with other linked tabs. Their models and execution settings stay independent.",
  epochs: "Number of passes through the training data for each stage.",
  lr: "Controls the size of each optimizer update. Lower it if training becomes unstable.",
  seed: "Random seed for initialization and sampling. Use the same seed for a paired comparison.",
  seeds: "Comma-separated seeds for repeated training runs, such as 7, 42, 91.",
  rates: "Comma-separated learning rates. Each rate is combined with every sweep seed.",
  memory: "Required free memory on one GPU in MiB. This sets a scheduling threshold, not a memory cap.",
  priority: "Higher numbers move queued jobs ahead of lower-priority jobs.",
  preempt: "Allow this job to request a pause of eligible lower-priority training when capacity is scarce.",
  filter: "Narrow the run history by run ID, batch, host or status.",
  sample: "Select a prediction by its position, starting at zero.",
  "Launch training": "Submit training with the current configuration, dataset and sweep settings.",
  "Generate plan": "Run the current example and inspect the resulting action sequence.",
  "Batch inference": "Run inference over the submitted examples.",
  "native-train": "Launch the native benchmark trainer with the CLI arguments above.",
  "native-evaluate": "Load a native checkpoint on its execution host and evaluate predictions.",
  replay: "Check reference plans under the selected benchmark constraints.",
  "Add SSH": "Insert an SSH profile template. Replace its alias and Python path, then save.",
  "Add worker": "Insert a service profile. Check the worker port before saving.",
  "Save hosts": "Apply the edited host profiles to future jobs.",
  "Review snapshot files": "List the source files Studio can package for a job.",
  "Reset filters": "Clear the filters on Running without changing any jobs.",
  "Save as…": "Save the current filters, sort field and direction under a new name in this browser.",
  "Stop": "Request cancellation of the selected job.",
  "Pause": "Ask a supported training job to save its progress and release resources.",
  "Resume": "Queue a new run from the paused job’s checkpoint and original source snapshot.",
  "CLI arguments · JSON array": "Enter one string per flag or value. Paths refer to the execution host.",
  "Examples · editable JSON array": "Supply a JSON list of observations and instructions for this agent.",
  "Host profiles · JSON": "Named execution hosts and their scheduling settings. Save to apply changes.",
  "Selection policy · exact agent and mode": "Set metric directions, weights and limits for compatible checkpoints.",
};

const examples: Record<string, string> = {
  cabinet: "Open a CPU example that checks whether the cabinet is open and the agent has permission to store an item.",
  eai: "Open the Embodied Agent Interface example to plan household actions with a symbolic executor.",
  vlabench: "Open the VLABench example to configure robot manipulation tasks and their controller.",
};

export function exampleHelp(name: string) {
  return Object.hasOwn(examples, name) ? examples[name] : `Open the ${name} example in a new agent tab.`;
}

function lookup(key: string) {
  if (Object.hasOwn(tips, key)) return tips[key];
  if (Object.hasOwn(topics, key)) return topics[key][0];
}

const targets = "button,input,select,textarea,summary,label,[data-tip],[data-help],h2,h3,h4";

function description(el: HTMLElement): string | undefined {
  if (el.dataset.help) return el.dataset.help;
  const label = el.closest("label");
  const control = el.matches("label") ? el.querySelector<HTMLElement>("input,select,textarea") : el;
  const key = el.dataset.tip || control?.dataset.tip || label?.dataset.tip;
  if (key) return lookup(key);
  if (label?.parentElement?.matches("aside [data-tip]")) return description(label.parentElement);
  if (label) {
    // Exclude the selected value and the text of every option in a dropdown.
    const caption = Array.from(label.childNodes)
      .filter((node) => node.nodeType === Node.TEXT_NODE)
      .map((node) => node.textContent).join("").trim();
    const help = label.dataset.help || lookup(caption);
    if (help) return help;
  }
  const text = el.textContent?.trim() || "";
  return lookup(el.getAttribute("aria-label") || "") ||
    lookup(el.getAttribute("placeholder") || "") ||
    lookup(text) || lookup(text.split(" · ")[0]) || el.getAttribute("title") || undefined;
}

export function StudioHelp({ page }: { page: string }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const search = useRef<HTMLInputElement>(null);
  const [query, setQuery] = useState("");
  const [topic, setTopic] = useState("Getting started");
  const [tip, setTip] = useState<{ text: string, x: number, y: number, above: boolean } | null>(null);
  function open() {
    setTip(null);
    setQuery("");
    setTopic(page in topics ? page : "Getting started");
    dialog.current?.showModal();
    search.current?.focus();
  }
  useEffect(() => {
    let timer: number | undefined;
    let active: HTMLElement | null = null;
    function hide() {
      window.clearTimeout(timer);
      if (active?.getAttribute("aria-describedby") === "studio-tip") active.removeAttribute("aria-describedby");
      active = null;
      setTip(null);
    }
    function show(event: Event) {
      if (!(event.target instanceof Element)) return;
      const el = event.target.closest<HTMLElement>(targets);
      if (el && el === active) return;
      hide();
      if (!el) return;
      const text = description(el);
      if (!text) return;
      active = el;
      timer = window.setTimeout(() => {
        if (!el.isConnected || (!el.matches(":hover") && !el.contains(document.activeElement))) return hide();
        const rect = el.getBoundingClientRect();
        const pointer = event instanceof MouseEvent && (rect.height > 100 || rect.width > 420);
        const left = pointer ? event.clientX : rect.left;
        const top = pointer ? event.clientY : rect.top;
        const bottom = pointer ? event.clientY + 10 : rect.bottom;
        const above = bottom > window.innerHeight - 130 && top > 130;
        const x = Math.max(10, Math.min(left, window.innerWidth - 308));
        const y = above ? top - 8 : Math.min(bottom + 8, window.innerHeight - 130);
        setTip({ text, x, y, above });
        if (!el.hasAttribute("aria-describedby")) el.setAttribute("aria-describedby", "studio-tip");
      }, event.type === "focusin" ? 60 : 430);
    }
    function keys(e: KeyboardEvent) {
      if (e.key !== "Tab") hide();
      if (e.key === "Escape") {
        if (dialog.current?.open) {
          e.preventDefault();
          dialog.current.close();
        }
      }
      if (e.key === "F1") { e.preventDefault(); open(); }
    }
    document.addEventListener("keydown", keys);
    document.addEventListener("pointerover", show);
    document.addEventListener("focusin", show);
    document.addEventListener("focusout", hide);
    document.addEventListener("pointerdown", hide);
    const scroll = () => { if (document.getElementById("studio-tip")) hide(); };
    window.addEventListener("resize", hide);
    document.addEventListener("scroll", scroll, true);
    document.documentElement.addEventListener("mouseleave", hide);
    return () => {
      hide();
      document.removeEventListener("keydown", keys);
      document.removeEventListener("pointerover", show);
      window.removeEventListener("resize", hide);
      document.removeEventListener("focusin", show);
      document.removeEventListener("focusout", hide);
      document.removeEventListener("pointerdown", hide);
      document.removeEventListener("scroll", scroll, true);
      document.documentElement.removeEventListener("mouseleave", hide);
    };
  }, [page]);
  const term = query.trim().toLowerCase();
  const names = Object.keys(topics).filter(name => [name, ...topics[name]].join(" ").toLowerCase().includes(term));
  const selected = names.includes(topic) ? topic : names[0];
  return <>
    <button className="studio-help-open" onClick={open} aria-keyshortcuts="F1" data-tip="Open help">? Help</button>
    {tip && createPortal(
      <div role="tooltip" id="studio-tip" style={{ left: tip.x, top: tip.y, transform: tip.above ? "translateY(-100%)" : undefined }}>{tip.text}</div>,
      dialog.current?.open ? dialog.current : document.body,
    )}
    {createPortal(<>
      <dialog ref={dialog} className="studio-help" aria-labelledby="studio-help-title">
        <div className="help-bar"><strong id="studio-help-title">Agent Studio help</strong>
          <button onClick={() => dialog.current?.close()} aria-label="Close help">×</button></div>
        <input ref={search} type="search" aria-label="Search help" placeholder="Search topics, settings and metrics" value={query} onChange={e => setQuery(e.target.value)} />
        <div className="help-grid">
          <div className="help-topics">{names.map(name => <button key={name} aria-pressed={name === selected} onClick={() => setTopic(name)}>{name}</button>)}</div>
          <div className="help-copy" aria-live="polite">
            {selected ? <><h2>{selected}</h2>{topics[selected].map(text => <p key={text}>{text}</p>)}</> :
              <p>No topics match. <button onClick={() => setQuery("")}>Clear search</button></p>}
          </div>
        </div>
        <div className="help-footer">Hover over controls or use Tab for tips. Press F1 for help and Esc to close.</div>
      </dialog>
    </>, document.body)}
  </>;
}
