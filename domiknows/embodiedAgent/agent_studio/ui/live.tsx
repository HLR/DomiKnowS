import React, { useState } from "react";
import { evaluationArgs } from "./logic";
import { RuleFields, type Rule } from "./temporal";
import livenessSuite from "./livenessComparison.json";
import { livenessResults } from "./livenessResults";

const observedGoal = {observed_goal: "eventuallyL(obs_goal('op'))"};
const templates = [
  {
    domain: "eai",
    task: "Open the toilet lid",
    instruction: "Walk to the toilet and open its lid.",
    objects: { toilet_37: 37 },
    goal_states: { toilet_37: "OPEN" },
    tl_goal: "open(toilet_37)",
    actions: { walk: ["walk", "toilet_37"], open: ["open", "toilet_37"] },
    temporal: { ...observedGoal, open: "eventuallyL(did_open('op'))" },
    horizon: 2,
  },
  {
    domain: "eai",
    task: "Turn on the faucet",
    instruction: "Walk to the faucet and switch it on.",
    objects: { faucet_43: 43 },
    goal_states: { faucet_43: "ON" },
    tl_goal: "switchon(faucet_43)",
    actions: {
      walk: ["walk", "faucet_43"],
      switchon: ["switchon", "faucet_43"],
    },
    temporal: { ...observedGoal, power: "eventuallyL(did_switchon('op'))" },
    horizon: 2,
  },
  {
    domain: "vlabench",
    task: "select_painting",
    actions: {
      button0: ["press", "button0"],
      button1: ["press", "button1"],
      button2: ["press", "button2"],
      table: ["press", "table"],
    },
    temporal: {
      ...observedGoal,
      select:
        "eventuallyL(orL(did_button0('op'),did_button1('op'),did_button2('op')))",
    },
    horizon: 1,
  },
  {
    domain: "vlabench",
    task: "select_fruit",
    guard: {obligations: {deliver: {trigger:["pick_first","pick_second"],discharge:["place"]}}},
    actions: {
      pick_first: ["pick", 0],
      pick_second: ["pick", 1],
      place: ["place", 2],
    },
    temporal: {
      ...observedGoal,
      place: "eventuallyL(did_place('op'))",
      release:
        "responseL(orL(did_pick_first('op'),did_pick_second('op')),did_place('op'))",
    },
    horizon: 2,
  },
];
const verification = {
  task: "Joint verification",
  seeds: [42, 43],
  tasks: templates.map((task) => {
    if (task.domain === "eai") {
      const object = Object.keys(task.objects!)[0];
      return {
        ...task,
        actions: { ...task.actions, forbidden: ["grab", object] },
        temporal: { ...task.temporal, fixed: "alwaysL(notL(did_forbidden('op')))" },
      };
    }
    if (task.task === "select_fruit") {
      return {
        ...task,
        actions: {
          pick_first: ["pick", 0],
          pick_second: ["pick", 1],
          pick_third: ["pick", 2],
          place: ["place", "plate_seen"],
          forbidden: ["pick", "table"],
        },
        temporal: {
          ...observedGoal,
          place: "eventuallyL(did_place('op'))",
          release: "responseL(orL(did_pick_first('op'),did_pick_second('op'),did_pick_third('op')),did_place('op'))",
          fixed: "alwaysL(notL(did_forbidden('op')))",
        },
      };
    }
    return task;
  }),
};

const comparisonSuite = {
  task: "Joint comparison", compare: true, seeds: [42, 43, 44, 45],
  tasks: [
    ...verification.tasks.filter(t => t.task !== "select_fruit"),
    {
      domain: "eai", task: "Turn on the computer",
      instruction: "Walk to the computer and switch it on.",
      objects: {computer_170: 170}, goal_states: {computer_170: "ON"},
      tl_goal: "switchon(computer_170)",
      actions: {walk: ["walk","computer_170"], switchon: ["switchon","computer_170"], forbidden: ["grab","computer_170"]},
      temporal: {...observedGoal, power: "eventuallyL(did_switchon('op'))", fixed: "alwaysL(notL(did_forbidden('op')))"},
      horizon: 2,
    },
    ...["select_fruit", "select_mahjong"].map(task => ({
      domain: "vlabench", task, expand_picks: true,
      actions: {place: ["place", task === "select_fruit" ? "plate_seen" : "placemat"], forbidden: ["pick","table"]},
      temporal: {...observedGoal, place: "eventuallyL(did_place('op'))", fixed: "alwaysL(notL(did_forbidden('op')))"},
      horizon: 2,
    })),
  ],
};

function LivenessComparison({jobs}:{jobs:any[]}) {
  const result = livenessResults(jobs);
  if (!result.matched) return <p role="alert">{result.error}</p>;
  const {matched, expected, counts} = result;
  const rate = (n:number,total:number)=>total ? n+"/"+total+" ("+pct(n/total)+")" : "—";
  const row = (label:string, rows:any[])=>{
    const c=counts(rows);
    const delta=c.n ? (100*(c.on-c.off)/c.n).toFixed(2) : "";
    return <tr key={label}><th>{label}</th><td>{rate(c.off,c.n)}</td><td>{rate(c.on,c.n)}</td>
      <td>{c.n ? (c.on>c.off?"+":"")+delta+" pp" : "—"}</td>
      <td>{c.wins} / {c.losses}</td><td>{c.replans}</td><td>{c.errors}</td></tr>;
  };
  return <section className="comparison">
    <h3>Liveness planning and recovery · {matched.length}/{expected} matched pairs</h3>
    <p>Both modes enforce the same DFA, Büchi and Guard rules. Off ranks paths by score and follows the initial plan. On prioritizes unmet obligations, reopens paths and replans after failures.</p>
    <table><thead><tr>{["Task","Off","On","Change","Gains / losses","Replans","Errors"].map(h=><th key={h}>{h}</th>)}</tr></thead>
      <tbody>{row("Overall",matched)}
        {["eai","vlabench"].map(d=>row(d==="eai"?"EAI":"VLABench",matched.filter(r=>r.domain===d)))}
        {jobs[0].spec.samples[0].tasks.map((t:any)=>row(t.task,matched.filter(r=>r.task===t.task && r.domain===t.domain)))}
      </tbody>
    </table>
    <p>Rates require both simulator success and an accepting stop. Each pair uses the same task and seed. Errors count as failures. Changes are in percentage points.</p>
    <details><summary>Inspect paired outcomes</summary>
      {matched.map(r=><p key={JSON.stringify([r.domain,r.task,r.seed])}>{r.task} · seed {r.seed} · Off {r.off.outcome} · On {r.on.outcome} · {r.on.replans} replans</p>)}
    </details>
  </section>;
}

function Comparison({ jobs, group }: { jobs: any[]; group: string }) {
  const grouped = jobs.filter(j => j.spec.samples[0].comparison === group);
  if (grouped.some(j=>j.spec.samples[0].liveness !== undefined))
    return <LivenessComparison jobs={grouped}/>;
  const runs = grouped.filter(j => j.status !== "failed" || j.pid);
  const setting = (j: any) => {
    const s = j.spec.samples[0];
    return Number(s.constraints) * 2 + Number(s.replanning);
  };
  runs.sort((a, b) => setting(a) - setting(b));
  const tasks = runs[0]?.spec.samples[0].tasks || [];
  return <section className="comparison">
    <h3>Matched checkpoint comparison</h3>
    <p>Automata off keeps the DFA and Büchi monitor for scoring only. Replanning off follows the initial plan until completion or failure. Grounding is identical across settings.</p>
    <table>
      <thead><tr>{["Automata", "Replan", "EAI", "VLABench", "Overall", "Goals", "Violations", "Replans", "Errors"].map(h => <th key={h}>{h}</th>)}</tr></thead>
      <tbody>{runs.map(j => {
        const s = j.spec.samples[0];
        const rates = j.events.find((e: any) => e.kind === "verification_summary")?.rates;
        const all = rates?.find((r: any) => r.domain === "overall");
        return <tr key={j.id}>
          <td>{s.constraints ? "On" : "Off"}</td><td>{s.replanning ? "On" : "Off"}</td>
          {all ? <>
            {["eai","vlabench","overall"].map(d => {
              const r = rates.find((v: any) => v.domain === d);
              return <td key={d}>{r ? r.successes + "/" + r.total + " (" + pct(r.successes / r.total) + ")" : "—"}</td>
            })}
            <td>{all.goals}</td><td>{all.violations}</td><td>{all.replans}</td><td>{all.errors}</td>
          </> : <td colSpan={7}>{j.status} · {j.events.filter((e: any) => e.kind === "episode").length} finished</td>}
        </tr>
      })}</tbody>
    </table>
    <p>Goals count simulator success. Rates also require accepting stops. Violations count attempted commands that failed the automata checks. Choose a session to inspect individual steps.</p>
    {grouped.length > runs.length && <p>{grouped.length - runs.length} launch failures before execution excluded.</p>}
    {runs.length === 4 && runs.every(j => j.status === "completed") && <>
      <h4>Success by task · automata / replanning</h4>
      <table>
        <thead><tr><th>Task</th>{runs.map(j => <th key={j.id}>{["Off / Off", "Off / On", "On / Off", "On / On"][setting(j)]}</th>)}</tr></thead>
        <tbody>{tasks.map((t: any) => <tr key={t.domain + t.task}>
          <td>{t.task}</td>
          {runs.map(j => {
            const rows = j.events.filter((e: any) => e.kind === "episode" && e.task === t.task && e.domain === t.domain);
            return <td key={j.id}>{rows.filter((r: any) => r.outcome === "success").length}/{rows.length}</td>
          })}
        </tr>)}</tbody>
      </table>
    </>}
  </section>
}

function Verification({ events }: { events: any[] }) {
  const results = events.filter((e) => e.kind === "episode");
  const frames = events.filter((e) => e.kind === "verification_step");
  const summary = events.find((e) => e.kind === "verification_summary");
  return (
    <section>
      <h3>Joint verification · {results.length} episodes finished</h3>
      {summary?.rates.map((r: any) => (
        <p key={r.domain}>{r.domain} · {r.successes}/{r.total} successful ({pct(r.successes / r.total)}) · {r.errors} errors</p>
      ))}
      <p>Success requires the simulator goal and an accepting stop. Rates include errors. Expand an episode to inspect each decision.</p>
      {results.map((r) => (
        <details key={r.index}>
          <summary>{r.domain} · {r.task} · seed {r.seed} · {r.outcome} · {r.replans} failure replans</summary>
          <pre>{format(r)}</pre>
          {frames.filter((f) => f.index === r.index).map((f) => (
            <details key={f.revision}>
              <summary>{f.revision} · {f.last?.edge?.name} {f.last?.status || "Start"}</summary>
              <Transition frame={f} />
              <pre>{format(f)}</pre>
            </details>
          ))}
        </details>
      ))}
    </section>
  );
}

const format = (v: any) => JSON.stringify(v, null, 2);
const pct = (p: number) =>
  p > 0 && p < 0.0001 ? p.toExponential(3) : (p * 100).toFixed(2) + "%";
const pair = (n: any) => "D" + n.dfa + " × B" + n.monitor;
const leadingState = (belief:number[]) => {
  const mass = Math.max(...belief);
  return "H" + belief.indexOf(mass) + " " + pct(mass);
};

function AcceptancePanel({frame, edge}:any) {
  const progress = frame.acceptance;
  if (!progress) return null;
  const {sets, witnesses, missing} = progress;
  const search = frame.planning;
  return <div className="temporal">
    <h3>Generalized Büchi · {sets.length-missing.length}/{sets.length} sets visited</h3>
    <p>Each set needs a visit on this run. Finite coverage permits a stop only when the DFA and all duties also allow it. Infinite acceptance requires repeated visits.</p>
    {sets.map((key:string,i:number)=>{
      const hit = Object.hasOwn(witnesses,key) ? witnesses[key] : undefined;
      return <div key={key} className="row">
        <strong>F{i+1} · {key}</strong>
        <span className={hit?"yes":"no"}>{hit ? "Visited at "+hit.step+" · "+(hit.action || "observation") : "Waiting"}</span>
        {frame.state.sets?.includes(key) && <b>Current state</b>}
        {edge && !edge.blocked && edge.target.sets?.includes(key) && <span>Preview · {edge.name}</span>}
      </div>;
    })}
    {search && !frame.terminal && <div>
      <h4>Planning and recovery</h4>
      {search.decoder && <p>Decoder · <code>{search.decoder}</code>
        {search.score != null && <> · Plan log score {search.score.toFixed(4)} including EOS</>}
        {" · "}{search.reopened} paths reopened</p>}
      <p>{frame.plan.length ? frame.plan.join(" → ") : frame.stop ? "Stop allowed" :
        search.limited ? "Search budget exhausted" : "No completion within lookahead"}
        {" · "}{search.horizon} action lookahead · {search.expanded} paths expanded</p>
      {search.recovered && <p>Reopened lower-ranked paths to look for a completion.</p>}
      {Object.entries(search.failures).map(([action,count])=>
        <p key={action}>{action} · {String(count)} failed attempts · {count===1 ?
          "Prefer a different route" : "Waiting for changed evidence or a confirmed action"}</p>)}
      {!!search.excluded.length && <p>Excluded at this step · {names(search.excluded)}</p>}
    </div>}
  </div>;
}

function Transition({ frame, preview }: any) {
  const last = preview ? null : frame.last,
    committed = last?.status.startsWith("Executed");
  const edge =
    preview ||
    last?.edge ||
    frame.choices.find((c: any) => c.name === frame.plan[0]) ||
    frame.choices[0];
  if (!edge) return <AcceptancePanel frame={frame}/>;
  const from = last?.source || frame.state,
    to = edge.target;
  const step = frame.history.length - (committed ? 1 : 0);
  const rows = [
    [
      "Checkpoint",
      "Prefix " + step,
      pct(edge.probability),
      "Prefix " + (step + 1),
    ],
    [
      "Domain DFA",
      "D" + from.dfa,
      edge.tokens.join(" "),
      to.dfa === null ? "Rejected" : "D" + to.dfa,
    ],
    [
      frame.acceptance ? "Generalized Büchi" : "Büchi",
      "B" + from.monitor,
      edge.name,
      to.monitor === null ? "Rejected" : "B" + to.monitor,
    ],
    [
      "Product",
      pair(from),
      pct(edge.conditional),
      edge.blocked ? "Blocked" : pair(to),
    ],
  ];
  if (from.belief) {
    rows.splice(1,0,["HMM",leadingState(from.belief),pct(edge.hmm),
      edge.belief ? leadingState(edge.belief) : "Rejected"]);
    rows[rows.length-1][1] = "H × " + pair(from);
    if (!edge.blocked) rows[rows.length-1][3] = "H × " + pair(to);
  }
  if (edge.guard) rows.splice(rows.length-1,0,[
    "Guard", "Evidence", edge.denied || (edge.guard.length===1 ? "1 check passed" : edge.guard.length+" checks passed"),
    edge.denied ? "Blocked" : "Authorized",
  ]);
  return (
    <section>
      <h3>
        {last?.edge ? last.status : "Preview"} · {edge.name}
      </h3>
      <svg
        role="img"
        aria-label="Checkpoint and constraint transitions"
        viewBox={`0 0 760 ${51*rows.length+4}`}
        style={{ width: "100%" }}
      >
        {rows.map(([title, a, b, c], i) => {
          const error = c === "Rejected" || c === "Blocked";
          const line = error ? "#bb442c" : "#246c88";
          return (
            <g transform={"translate(0 " + (i * 51 + 25) + ")"} key={title}>
              <text x="0" y="5" fill="currentColor">
                {title}
              </text>
              <path
                d="M253 7H609l-8 -5m8 5l-8 5"
                stroke={line}
                strokeWidth="2"
                fill="none"
              />
              <text
                x="430"
                y="-3"
                textAnchor="middle"
                fill={line}
                fontSize={Math.min(14, 540 / b.length)}
              >
                {b}
              </text>
              {[a, c].map((s, k) => (
                <g key={k} transform={"translate(" + (k ? 678 : 184) + " 0)"}>
                  <rect
                    x="-68"
                    y="-19"
                    width="136"
                    height="38"
                    rx="14"
                    stroke={line}
                    fill={
                      k && error
                        ? "#ffded4"
                        : !!k === !!committed
                          ? "#baf3df"
                          : "#ecf2f7"
                    }
                  />
                  <text textAnchor="middle" y="5" fill="#152e41" fontSize={Math.min(15,210/s.length)}>
                    {s}
                  </text>
                </g>
              ))}
            </g>
          );
        })}
      </svg>
      {from.belief && <p>HMM prediction · {from.belief.map((v:number,i:number)=>
        <span key={i}>H{i} {pct(v)} → {edge.belief ? pct(edge.belief[i]) : "—"}　</span>)}
        <br/>The diagram labels the most likely state. The product uses the full distribution.</p>}
      <small style={{color:"#405675"}}>
        Green marks committed state. Product percentages condition on the legal
        menu. The checkpoint row shows the raw sequence probability.
      </small>
      {last?.receipt && <pre>{last.receipt}</pre>}
      <AcceptancePanel frame={frame} edge={preview || (!last?.edge && edge)}/>
      {frame.sensors && <SensorPanel sensors={frame.sensors} generalized={!!frame.acceptance} />}
      {frame.guard && <GuardPanel frame={frame} edge={edge} />}
    </section>
  );
}

const ruleRows = (rules:Record<string,string>) =>
  Object.entries(rules).map(([name,formula])=>({name,formula}));
const names = (values:string[]) => values.join(", ") || "none";

function SensorPanel({sensors,generalized}:any) {
  const {facts,latest,blocked,samples} = sensors;
  return <div className="temporal">
    <h3>Observation transitions · {samples} readings</h3>
    <div className="row">{Object.entries(facts).map(([key,value])=>
      <code key={key} style={{padding:6,background:latest?.changed.includes(key)?"#daf6ed":"#ecf2f7"}}>
        {key} · {String(value ?? "unknown")}
      </code>)}</div>
    {blocked && <p role="alert">{blocked}</p>}
    {latest && <p>Last change at action count {latest.step} · Rules evaluated · {names(latest.active)}<br/>
      Pending · {names(latest.before)} → {names(latest.after)}<br/>
      {generalized?"Recurring rules outside the current state’s sets":"Owed"} · {names(latest.owed_before)} → {names(latest.owed_after)}</p>}
    <p>Plans can await sensor evidence. Only a measured value can satisfy an observation goal.</p>
  </div>;
}

function GuardPanel({frame,edge}:any) {
  const {counts,entries} = frame.guard;
  const blocked = frame.choices.filter((c:any)=>c.denied);
  const witness = frame.last?.witness;
  const checks = [...(edge.guard || [])];
  if (witness && frame.last.edge?.name===edge.name) checks.push(witness);
  return <div className="temporal">
    <h3>Guard decisions · {edge.name}</h3>
    <p>Mandatory checks stay active when automata filtering is off. Only confirmed actions advance duties.</p>
    {blocked.map((c:any)=><p key={c.name} style={{color:"#a43522"}}>
      {c.name} · {c.denied} · {pct(c.probability)} raw → {pct(c.conditional)} legal
    </p>)}
    {frame.last?.previous_plan && <p role="status">Previous plan · {frame.last.previous_plan.join(" → ") || "No previous plan"}</p>}
    <p>Current plan · {frame.plan.join(" → ") || (frame.terminal ? "Episode ended" : "No completion within lookahead")}</p>
    {!edge.blocked && <p>Guard duties after confirmation · {names(edge.duties || [])}</p>}
    <div className="monitorTable"><table>
      <thead><tr><th>Rule</th><th>Verdict</th><th>Evidence</th><th>Source or missing owner</th></tr></thead>
      <tbody>{checks.map((c:any,i:number)=><tr key={i}>
        <td>{c.rule}</td><td style={{color:c.status==="passed"?"#096951":"#a43522"}}>{c.status}</td>
        <td>{Object.entries(c.facts).map(([k,v])=><div key={k}>{k} · {String(v ?? "unknown")}</div>)}</td>
        <td style={{whiteSpace:"normal"}}>{c.sources.join(", ")}
          {!!c.missing.length && <div>Missing {names(c.missing)} · {names(c.owed_by)}</div>}</td>
      </tr>)}</tbody>
    </table></div>
    <h3>Obligation ledger</h3>
    <p>{counts.outstanding} outstanding · {counts.discharged} discharged · {counts.breached} breached</p>
    {entries.length>0 && <div className="monitorTable"><table>
      <thead><tr><th>Duty</th><th>Subject</th><th>Incurred at</th><th>Due</th><th>State</th></tr></thead>
      <tbody>{entries.map((d:any,i:number)=><tr key={i}>
        <td>{d.rule}</td><td>{d.subject}</td><td>{d.incurred_at}</td>
        <td>{d.due ?? "Episode end"}</td><td>{d.state}</td>
      </tr>)}</tbody>
    </table></div>}
  </div>;
}

function LiveRules({frame, disabled, apply, preview}: {
  frame:any; disabled:boolean; apply:(rules:Record<string,string>)=>void; preview:(edge:any)=>void
}) {
  const before = frame.last?.previous;
  const [rows, edit] = useState<Rule[]>(()=>ruleRows(frame.last?.draft || frame.rules));
  const rules = Object.fromEntries(rows.map(r=>[r.name.trim(),r.formula.trim()]));
  const valid = Object.keys(rules).length === rows.length && rows.every(r=>
    r.name.trim() && r.formula.trim() && r.name.trim().length<=40 && r.formula.trim().length<=400);
  const changed = JSON.stringify(rules)!==JSON.stringify(frame.rules);
  return <section className="temporal">
    <h3>Live temporal rules</h3>
    <p>Apply to replay confirmed actions and replan from this observation. Execution uses the active rules until the worker accepts your edit.</p>
    <details><summary>Action predicates and operators</summary>
      <p>{frame.choices.map((c:any)=>`did_${c.name}('op')`).join(" · ")}</p>
      {frame.sensors && <p>Sensor predicates · {Object.keys(frame.sensors.facts).map(k=>k+"('op')").join(" · ")}</p>}
      <p>Use alwaysL, eventuallyL, recursL, responseL, nextL or untilL. For example, alwaysL(notL(did_{frame.choices[0]?.name}('op'))) blocks the first action.</p>
    </details>
    <fieldset disabled={disabled} style={{border:0,padding:0,minWidth:0}}>
      <RuleFields rules={rows} change={edit}>
        <button className="primary" disabled={!valid || !changed} onClick={()=>apply(rules)}>Apply and replan</button>
        <button onClick={()=>edit(ruleRows(frame.rules))}>Restore active rules</button>
        {before && <button onClick={()=>edit(ruleRows(before.rules))}>Load previous rules</button>}
      </RuleFields>
    </fieldset>
    {!valid && <p role="alert">Use distinct names up to 40 characters and nonempty formulas up to 400 characters.</p>}
    {changed && <p>Unapplied draft · action buttons still use the active rules.</p>}
    {frame.last?.error && <p role="alert">{frame.last.status} · {frame.last.error}</p>}
    {before && <>
      <h4>Effect of the edit · same checkpoint and observation</h4>
      <p>Previous plan · {before.plan.join(" → ") || "No completion"}<br/>
        New plan · <b>{frame.plan.join(" → ") || "No completion"}</b></p>
      <p>Pending · {names(before.state.pending)} → {names(frame.state.pending)}<br/>
        {frame.acceptance?"Current sets":"Owed"} · {names(before.state.sets ?? before.state.owed)} → {names(frame.state.sets ?? frame.state.owed)}<br/>
        Stop · {before.stop?"allowed":"blocked"} → {frame.stop?"allowed":"blocked"}</p>
    </>}
    <div className="monitorTable"><table>
      <thead><tr><th>Preview</th><th>Raw</th>{frame.state.belief && <th>HMM</th>}{before && <th>Before</th>}<th>Legal menu</th>
        <th>Block reason</th><th>Pending after</th><th>{frame.acceptance?"Sets reached":"Owed after"}</th></tr></thead>
      <tbody>{frame.choices.map((c:any)=>{
        const old = before?.choices.find((v:any)=>v.name===c.name);
        return <tr key={c.name} className={frame.plan[0]===c.name?"active":""}>
          <td><button onClick={()=>preview(c)}>{c.name}</button></td><td>{pct(c.probability)}</td>
          {frame.state.belief && <td>{pct(c.hmm)}</td>}
          {old && <td>{pct(old.conditional)}</td>}<td>{pct(c.conditional)}</td>
          <td style={{whiteSpace:"normal"}}>{old && old.blocked!==c.blocked && <>{old.blocked || "Allowed"} → </>}{c.blocked || "Allowed"}</td>
          <td>{c.blocked?"—":names(c.target.pending)}</td><td>{c.blocked?"—":names(c.target.sets ?? c.target.owed)}</td>
        </tr>
      })}</tbody>
    </table></div>
    <small style={{color:"#405675"}}>Green marks the first planned action. Preview only changes the diagram. Raw scores come from the checkpoint. {frame.state.belief && "The HMM weights each raw score before filtering. "}Legal probabilities are normalized over unblocked actions.</small>
  </section>;
}

export function LiveAutomata({ jobs, t, set, api }: any) {
  const sources = jobs.filter((x: any) => !x.instance && evaluationArgs(x));
  const [sourceId, sourceChange] = useState("");
  const [container, changeContainer] = useState("");
  const [checkpoint, changeCheckpoint] = useState("");
  const [recipe, editRecipe] = useState("");
  const [root, changeRoot] = useState("");
  const [launchUnity, changeUnity] = useState(false);
  const source = sources.find((x: any) => x.id === sourceId) || sources[0];
  const options = templates.filter(
    (x) => source?.spec.joint || x.domain === source?.spec.name,
  );
  const [draft, edit] = useState("");
  const [error, warn] = useState("");
  const [busy, working] = useState(false);
  const [sent, send] = useState("");
  const [preview, show] = useState<{key:string;edge:any}>();
  const sessions = jobs.filter(
    (x: any) => !x.instance && x.spec.operation === "native-live",
  );
  const job = sessions.find((x: any) => x.id === t.liveRun);
  const frames = job?.events.filter((e: any) => e.kind === "automata") || [];
  const frame = frames.at(-1);
  const key = job?.id + "/" + frame?.revision;
  const disabled =
    busy || job?.status !== "running" || sent === key || frame?.terminal;
  async function submit(action: () => Promise<void>) {
    working(true);
    warn("");
    try {
      await action();
    } catch (e) {
      warn(String(e));
    } finally {
      working(false);
    }
  }
  function launch() {
    return submit(async () => {
      const spec = JSON.parse(draft || format(options[0]));
      if (!source.spec.joint && spec.domain !== source.spec.name)
        throw Error("Choose a matching training run");
      const { yaml, device, memory, joint, name, dataset, seed } = source.spec;
      const args = recipe ? JSON.parse(recipe) : evaluationArgs(source)!;
      if (!Array.isArray(args) || args.some((x) => typeof x !== "string"))
        throw Error("Use a JSON array of native evaluation arguments");
      if (checkpoint.trim()) {
        const index = args.indexOf(
          joint
            ? "--checkpoint"
            : spec.domain === "eai"
              ? "--model"
              : "--resume-adapter",
        );
        if (index < 0)
          throw Error("No checkpoint argument in the training recipe");
        args[index + 1] = checkpoint.trim();
      }
      if (spec.tasks && (!joint || !launchUnity))
        throw Error("Verification requires a joint checkpoint and private Unity scenes");
      if (spec.domain === "eai" || spec.tasks) {
        spec.virtualhome_root = root.trim();
        spec.launch_unity = launchUnity;
      }
      const { compare, ...task } = spec;
      const settings = compare==="liveness" ?
        [false,true].map(on=>({constraints:true,liveness:on,replanning:on})) :
        compare ? [true, false].flatMap(constraints =>
        [true, false].map(replanning => ({constraints, replanning}))) : [{}];
      const comparison = compare ? crypto.randomUUID() : undefined;
      for (const setting of settings) {
        const [id] = await api("runs", {
          name, yaml, device, memory, joint, seed, dataset,
          host: source.host,
          container: container.trim(),
          operation: "native-live",
          args,
          samples: [{...task, ...setting, comparison}],
          request_id: crypto.randomUUID(),
        });
        set({ liveRun: id });
      }
    });
  }
  function decide(choice: number | Record<string,string>) {
    return submit(async () => {
      const command = typeof choice==="number" ? {choice} : {rules:choice};
      await api("automata/" + job.id, { revision: frame.revision, ...command });
      send(key);
    });
  }
  return (
    <>
      <section>
        <h3>Live simulator · Native checkpoint</h3>
        <p>
          Use a completed native training run on its execution host. The neural
          planner supplies raw action probabilities. Starting a session reserves
          the worker until you end it or it times out.
        </p>
        {!sources.length ? (
          <p>No compatible training runs in this Studio catalog.</p>
        ) : (
          <>
            <label>
              Training run
              <select
                value={source.id}
                onChange={(e) => {
                  sourceChange(e.target.value);
                  changeCheckpoint("");
                  editRecipe("");
                  edit("");
                }}
              >
                {sources.map((x: any) => (
                  <option key={x.id} value={x.id}>
                    {x.spec.joint ? "Joint" : x.spec.name} · {x.id.slice(0, 8)}{" "}
                    · {x.host}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Load a task template
              <select
                value=""
                onChange={(e) => edit(format(options[Number(e.target.value)]))}
              >
                <option value="" disabled>
                  Choose a template or edit below
                </option>
                {options.map((x, i) => (
                  <option key={x.task} value={i}>
                    {x.domain} · {x.task}
                  </option>
                ))}
              </select>
            </label>
            <label>
              SSH container override (optional)
              <input
                value={container}
                onChange={(e) => changeContainer(e.target.value)}
                placeholder="Use the registered container"
              />
            </label>
            <label>
              Checkpoint path override (optional)
              <input
                value={checkpoint}
                onChange={(e) => changeCheckpoint(e.target.value)}
                placeholder="Use the training run’s weights on the worker"
              />
            </label>
            {options.some((x) => x.domain === "eai") && (
              <>
                <label>
                  VirtualHome installation directory (EAI only)
                  <input
                    value={root}
                    onChange={(e) => changeRoot(e.target.value)}
                    placeholder="Parent directory of virtualhome on the worker"
                  />
                </label>
                <label>
                  <input
                    type="checkbox"
                    checked={launchUnity}
                    onChange={(e) => changeUnity(e.target.checked)}
                  />{" "}
                  Launch a private headless Unity scene instead of attaching
                </label>
              </>
            )}
            <details open={!job}>
              <summary>Task, actions and temporal constraints</summary>
              <p>
                Match EAI labels and IDs to the attached VirtualHome scene.
                VLABench targets are entity names or zero-based indices in the
                sorted entity table. Verify targets before sending an action.
              </p>
              <textarea
                aria-label="Live task JSON"
                style={{ width: "100%", height: 236 }}
                value={draft || format(options[0])}
                onChange={(e) => edit(e.target.value)}
              />
              <details>
                <summary>Guard permissions and duties</summary>
                <p>Set guard in the task JSON before launch. Use action names from the menu. A false or unknown permission blocks dispatch. Deadlines count confirmed actions after the trigger.</p>
                <pre>{format({guard:{permissions:{walk:true},obligations:{finish:{trigger:["walk"],discharge:["open"],within:2}}}})}</pre>
              </details>
              <details>
                <summary>Optional discrete HMM</summary>
                <p>Add an editable example to the task JSON. It favors the first action initially, then shifts weight toward the others. Replace its parameters with your own before launch. Omit hmm for checkpoint-only scores.</p>
                <button onClick={()=>submit(async()=>{
                  const spec = JSON.parse(draft || format(options[0]));
                  if (spec.tasks || spec.expand_picks) throw Error("Select a single task with a fixed action menu.");
                  if (spec.hmm) throw Error("An HMM is already present in the task JSON.");
                  const symbols = Object.keys(spec.actions);
                  if (symbols.length<2) throw Error("Choose at least two actions for this example.");
                  edit(format({...spec,hmm:{symbols,initial:[1,0],transition:[[.2,.8],[.1,.9]],
                    emission:[.8,.2].map(p=>symbols.map((_,i)=>i ? (1-p)/(symbols.length-1) : p))}}));
                })}>Insert example HMM</button>
              </details>
              <details>
                <summary>Native evaluation arguments</summary>
                <p>
                  Match the data and model configuration used during training. A
                  checkpoint override replaces the path in this array.
                </p>
                <textarea
                  aria-label="Native evaluation arguments"
                  style={{ width: "100%", height: 156 }}
                  value={recipe || format(evaluationArgs(source))}
                  onChange={(e) => editRecipe(e.target.value)}
                />
              </details>
            </details>
            {source.spec.joint && (
              <button onClick={() => { edit(format(livenessSuite)); changeUnity(true); }}>
                Load liveness and recovery comparison
              </button>
            )}
            {source.spec.joint && (
              <button onClick={() => { edit(format(comparisonSuite)); changeUnity(true); }}>
                Load four-way comparison
              </button>
            )}
            {source.spec.joint && (
              <button onClick={() => { edit(format(verification)); changeUnity(true); }}>
                Load joint verification suite
              </button>
            )}
            <button className="primary" disabled={busy} onClick={launch}>
              {/"compare"\s*:\s*true/.test(draft) ? "Run four verification jobs" : draft.includes('"tasks"') ? "Run verification suite" : "Start simulator session"}
            </button>
          </>
        )}
        <label>
          Session
          <select
            value={job?.id || ""}
            onChange={(e) => set({ liveRun: e.target.value })}
          >
            <option value="">Select a session</option>
            {sessions.map((x: any) => (
              <option key={x.id} value={x.id}>
                {x.spec.samples[0].task} {x.spec.samples[0].comparison && (x.spec.samples[0].liveness !== undefined
                  ? "· planning and recovery " + (x.spec.samples[0].liveness ? "on" : "off") + " · seeds " + x.spec.samples[0].seeds.join(", ")
                  : "· automata " + (x.spec.samples[0].constraints ? "on" : "off") + " · replan " + (x.spec.samples[0].replanning ? "on" : "off"))} · {x.id.slice(0, 8)} · {x.status}
              </option>
            ))}
          </select>
        </label>
        {job && (
          <>
            <b>
              {job.host} · {job.status} · {job.id.slice(0, 8)}
            </b>
            <details open={job.status === "failed"}>
              <summary>Worker log and task</summary>
              <pre>{format(job.spec.samples[0])}</pre>
              <pre>{job.error || job.tail}</pre>
            </details>
            {!frame &&
              ["running", "queued", "starting"].includes(job.status) && (
                <button
                  onClick={() =>
                    submit(() => api("runs/" + job.id + "/cancel", {}))
                  }
                >
                  Cancel launch
                </button>
              )}
          </>
        )}
        {error && <p role="alert">{error}</p>}
      </section>
      {job?.spec.samples[0].comparison && <Comparison jobs={sessions} group={job.spec.samples[0].comparison} />}
      {job?.spec.samples[0].tasks && <Verification events={job.events} />}
      {frame && (
        <>
          {frame.rules && !frame.terminal && <LiveRules key={key} frame={frame} disabled={disabled}
            apply={decide} preview={edge=>show({key,edge})}/>}
          <Transition frame={frame} preview={preview?.key===key ? preview.edge : undefined} />
          <section>
            <h3>
              Step {frame.history.length} · {pair(frame.state)} ·{" "}
              {frame.observation.success
                ? "Simulator goal reached"
                : "Goal outstanding"}
            </h3>
            <p>
              {frame.history.join(" → ") || "Initial observation"} · Stop{" "}
              {frame.stop ? "allowed by constraints" : "blocked by constraints"}
            </p>
            <p>
              Pending · {frame.state.pending.join(", ") || "none"} · {frame.acceptance?"Unvisited sets":"Owed this round"} · {(frame.acceptance?.missing ?? frame.state.owed).join(", ") || "none"}
            </p>
            <pre>{format(frame.observation)}</pre>
            {frame.checkpoint && <p>
              Automaton saved · episode {frame.checkpoint.episode.slice(0,8)} · revision {frame.checkpoint.revision}
              {" · Confirmed actions · "}{frame.history.length}
            </p>}
            <p role="status">
              {frame.last?.status}{" "}
              {sent === key && job.status === "running"
                ? " · Waiting for worker…"
                : ""}
            </p>
            <div className="row">
              {frame.choices.map((c: any, i: number) => (
                <button
                  key={c.name}
                  disabled={disabled}
                  onClick={() => decide(i)}
                >
                  {c.blocked ? "Inspect" : "Execute"} {c.name} ·{" "}
                  {pct(c.probability)} → {pct(c.conditional)} {c.blocked}
                </button>
              ))}
            </div>
            {!frame.terminal && (
              <>
                <p>
                  Plan ·{" "}
                  {frame.plan.join(" → ") ||
                    "No completion found within lookahead"}
                </p>
                <div className="row">
                  <button disabled={disabled} onClick={() => decide(-1)}>
                    Observe and replan
                  </button>
                  {frame.checkpoint && <button disabled={disabled} onClick={()=>decide(-3)}
                    title="Rebuild the current product from saved actions without executing simulator commands">
                    Reload saved automaton
                  </button>}
                  <button disabled={disabled} onClick={() => decide(-2)}>
                    End session
                  </button>
                </div>
              </>
            )}
          </section>
          <details>
            <summary>Decision history</summary>
            {frames.map((x: any) => (
              <details key={x.revision}>
                <summary>
                  {x.revision} · {x.last?.edge?.name}{" "}
                  {x.last?.status || "Start"}
                </summary>
                <Transition frame={x} />
                <pre>{format(x)}</pre>
              </details>
            ))}
          </details>
        </>
      )}
    </>
  );
}
