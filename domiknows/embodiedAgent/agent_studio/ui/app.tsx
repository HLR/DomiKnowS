import React, { useEffect, useState, useRef } from "react";
import { checkConfig, WorldEditor, FactEditor, Formula, Scene, suggestions, editYaml, usedTypes, promote } from "./world";
import worldBase from "../../world.json";
import automataTemplate from "./automata.html" with { type: "text" };
import automataTasks from "./automata.json";
import { LiveAutomata } from "./live";
import { Lasso } from "./lasso";
import { TemporalRules } from "./temporal";
import { StudioHelp, exampleHelp } from "./help";
import { createRoot } from "react-dom/client";
import { parse, stringify } from "yaml";
import {
  compare, change, closeTab, reopenTab, groupRuns, runFields, runDevice, initialRunFilters, restoreRunFilters,
  restoreRunViews, selectRunView, type RunView, type RunViewState,
  runActions, runDetails, runDuration, runKey, instancePath, summarize, evaluationArgs,
} from "./logic";
import CodeMirror from "@uiw/react-codemirror";
import { yaml as yamlLanguage } from "@codemirror/lang-yaml";
import { autocompletion, completeFromList } from "@codemirror/autocomplete";

const yamlSupport = (cfg:any) => [
  yamlLanguage(),
  autocompletion({
    override: [suggestions(cfg),
      completeFromList(
        "extends profile observations predicates actions arguments effects requires candidates goal constraints template formula name action bind training stages epochs lr recovery planner executor max_tokens"
          .split(" ")
          .map((label) => ({ label, type: "property", apply: label + ": " })),
      ),
    ],
  }),
];

async function api(path: string, body?: any, method = "POST") {
  const r = await fetch(
    "/api/v1/" + path,
    body === undefined
      ? {}
      : {
          method,
          headers: { "Content-Type": "application/json", "X-Studio": "1" },
          body: JSON.stringify(body),
        },
  );
  const val = await r.json();
  if (!r.ok) throw Error(JSON.stringify(val.detail || val));
  return val;
}
const uid = () => crypto.randomUUID();
const pretty = (o: any) => JSON.stringify(o, null, 2);
const pages = [
  "Overview",
  "Designer",
  "Training",
  "Experiments",
  "Playground",
  "Checkpoints",
  "Hosts",
  "Sources",
  "Datasets",
  "Automata",
];
const icons = ["◫", "◇", "↗", "▤", "▷", "◈", "◎", "⌘", "▧", "⇄"];

function Automata({ name, open }: { name: string; open: (trace: any) => void }) {
  const frame = useRef<HTMLIFrameElement>(null);
  useEffect(() => {
    function receive(e: MessageEvent) {
      if (e.source !== frame.current?.contentWindow || e.data?.kind !== "lasso") return;
      const {task, path} = e.data;
      const example = automataTasks.find(x => x.name === task);
      if (example && typeof path === "string" && Object.hasOwn(example.nodes, path))
        open({task, path});
    }
    window.addEventListener("message", receive);
    return () => window.removeEventListener("message", receive);
  }, [open]);
  const domain = /vla/i.test(name) ? "vlabench" : "eai";
  const page = React.useMemo(() => automataTemplate
    .replace("/*TASKS*/", () => JSON.stringify(automataTasks).replaceAll("<", "\\u003c"))
    .replace('data-domain="eai"', 'data-domain="' + domain + '"'), [domain]);
  return <iframe ref={frame} title="Interactive task automata" sandbox="allow-scripts" srcDoc={page}
    style={{width:"100%", height:"82vh", border:0, borderRadius:12}} />;
}
const example = [
  {
    instruction: "Store the item in the cabinet",
    observation: {
      opened: false,
      stored: false,
      allowed: true,
      transferring: true,
    },
  },
];
function newTab(agents: any, name = "cabinet"): any {
  return {
    id: uid(),
    name,
    page: "Designer",
    yaml: agents[name],
    host: "local",
    device: "cpu",
    seed: 42,
    lr: 0.03,
    epochs: 4,
    priority: 0,
    memory: 0,
    step: 0,
    samples: pretty(
      name === "cabinet"
        ? example
        : [
            {
              example: 0,
              ...(name === "vlabench"
                ? {
                    root: "/workspace/test_regr/VLABenchAgentInterface/data/planning",
                  }
                : {}),
            },
          ],
    ),
    seeds: "",
    rates: "",
    args: "[]",
    exclude: [],
    checkpoint: "",
    filter: "",
    rule: pretty({ weights: { loss: -1 }, min: {}, max: {} }),
    widgets: [{ key: "loss" }, { key: "training_accuracy" }],
  };
}
function Editor({ value, set, label = "JSON", height = 210 }: any) {
  return (
    <label>
      {label}
      <textarea
        data-tip={label}
        spellCheck={false}
        style={{ height }}
        value={value}
        onChange={(e) => set(e.target.value)}
      />
    </label>
  );
}
function Chart({ values }: any) {
  const max = Math.max(...values),
    min = Math.min(...values);
  return values.length ? (
    <>
      <strong>{values.at(-1).toPrecision(4)}</strong>
      <svg viewBox="0 0 300 84" width="100%">
        {[10, 40, 70].map((y) => (
          <path key={y} stroke="#dde5e8" d={"M0 " + y + "h300"} />
        ))}
        <polyline
          stroke="#098778"
          fill="none"
          strokeWidth="2.5"
          points={values
            .map((v: number, i: number) =>
              [
                4 + (292 * i) / Math.max(1, values.length - 1),
                76 - (68 * (v - min)) / (max - min || 1),
              ].join(","),
            )
            .join(" ")}
        />
      </svg>
    </>
  ) : (
    <p data-help="This chart updates when the run reports its first measurement.">Waiting for measurements</p>
  );
}
function Designer({ t, set, doRun }: any) {
  let cfg: any,
    error = "";
  try {
    cfg = parse(t.yaml);
    checkConfig(cfg);
    if (!cfg || typeof cfg !== "object" || Array.isArray(cfg))
      throw Error("Expected an agent mapping");
    if (cfg.constraints && !Array.isArray(cfg.constraints))
      throw Error("Constraints must be a list");
  } catch (e) {
    error = String(e);
  }
  const previous = useRef<any>(null);
  if (!error) previous.current = cfg;
  else cfg = previous.current;
  const update = (patch: any) => { if (!error) set({ yaml: editYaml(t.yaml,patch) }); };
  const [action, A] = useState(""), [predicate, P] = useState("");
  const rule = t.ruleDraft ?? "", R = (ruleDraft: string) => set({ ruleDraft });
  const formula = t.formulaDraft ?? "", F = (formulaDraft: string) => set({ formulaDraft });
  const field = t.actionDraft ?? "", K = (actionDraft: string) => set({ actionDraft });
  return (
    <>
      <div className="row">
        <button className="primary" onClick={() => doRun("validate")}>
          Validate agent
        </button>
        <button
          onClick={() => {
            const l = document.createElement("a");
            l.href = URL.createObjectURL(new Blob([t.yaml]));
            l.download = t.name + ".yaml";
            l.click();
            URL.revokeObjectURL(l.href);
          }}
        >
          Export YAML
        </button>
        <label className="file" data-tip="Import">
          Import
          <input
            type="file"
            accept=".yaml,.yml"
            onChange={async (e) => {
              const f = e.target.files?.[0];
              if (f) set({ yaml: await f.text(), name: f.name });
            }}
          />
        </label>
      </div>
      {error && <pre role="alert" data-help="Correct the YAML below to restore visual editing.">
        {error}{cfg && "\nShowing the last valid graph. Visual editing is paused."}</pre>}
      {cfg && (
        <fieldset className="design-fields" disabled={!!error} inert={error ? true : undefined}>
          <section>
            <div className="row">
              <h3>Domain graph</h3>
              <span className="pill" data-help="The graph comes from the named benchmark or from actions declared in this YAML.">{cfg.extends || "Declarative"}</span>
              <select
                data-tip="profile"
                aria-label="Agent profile"
                value={cfg.profile || "safety-integrated"}
                onChange={(e) => update({ profile: e.target.value })}
              >
                <option>benchmark-compatible</option>
                <option>safety-integrated</option>
              </select>
            </div>
            <WorldEditor cfg={cfg} update={update}/>
            {cfg.extends ? (
              <p data-help="Inspect inherited actions and goals in the registered graph.">
                Actions and goals are supplied by the registered {cfg.extends}{" "}
                graph.
              </p>
            ) : (
              <>
                {Object.entries<any>(cfg.actions || {}).map(([n, s]) => (
                  <div key={n} className="edge">
                    <span data-help="Facts that must hold before this action. Empty braces mean no required facts.">{JSON.stringify(s?.requires || {})}</span>→
                    <button data-help={`Edit the required facts and effects of ${n}.`} onClick={() => A(n)}>{n}</button>→
                    <span data-help="Facts this action changes when it succeeds.">{JSON.stringify(s?.effects || {})}</span>
                  </div>
                ))}
                <div className="row">
                  <input
                    placeholder="Action name" list={"actions-"+t.id}
                    value={action}
                    onChange={(e) => A(e.target.value)}
                  />
                  <button
                    disabled={!action}
                    onClick={() =>
                      update({
                        actions: {
                          ...cfg.actions,
                          [action]: cfg.actions?.[action] || { effects: {} },
                        },
                      })
                    }
                  >
                    Add action
                  </button>
                </div>
                <datalist id={"actions-"+t.id}>{Object.entries(worldBase.classes).filter(([k,v])=>v==="Action").map(([k])=><option key={k} value={k.toLowerCase()}/>)}</datalist>
                {cfg.actions?.[action] && (
                  <FactEditor {...{cfg,action,update}}/>
                )}
                <div className="row">
                  <datalist id={"facts-"+t.id}>{worldBase.predicates.map(k=><option key={k} value={k}/>)}</datalist>
                  <input
                    placeholder="Predicate" list={"facts-"+t.id}
                    value={predicate}
                    onChange={(e) => P(e.target.value)}
                  />
                  <button
                    disabled={!predicate}
                    onClick={() =>
                      update({
                        predicates: [
                          ...new Set([...(cfg.predicates || []), predicate]),
                        ],
                      })
                    }
                  >
                    Add predicate
                  </button>
                </div>
              </>
            )}
          </section>
          <section>
            <h3>Logical constraints</h3>
            {(cfg.constraints || []).map((c: any, i: number) => (
              <div className="row" key={i} data-help={c.formula ? "This named rule restricts the action using the formula in the YAML editor." : "This template applies a predefined rule to the named action."}>
                <code>{c.name || c.template}</code>
                <span>{c.action}</span>
                {c.formula&&<button data-help="Load the rule into the formula editor below." onClick={()=>{R(c.name);K(c.action||"");F(c.formula)}}>Edit formula</button>}
                <button
                  onClick={() =>
                    update({
                      constraints: cfg.constraints.filter(
                        (_: any, j: number) => i !== j,
                      ),
                    })
                  }
                >
                  Remove
                </button>
              </div>
            ))}
            <Formula {...{cfg,update,field,setField:K,formula,setFormula:F,rule,setRule:R}}/>
            <button
              onClick={() =>
                update({
                  constraints: [
                    ...(cfg.constraints || []),
                    {
                      template: "accessible_destination",
                      action: field || "insert",
                      bind: { scope: "transferring", opened: "opened" },
                    },
                  ],
                })
              }
            >
              Accessible destination template
            </button>
          </section>
        </fieldset>
      )}
      {!error && (
        <section>
          <h3>Agent settings</h3>
          {["observations", "goal", "recovery", "training"].map((k) => (
            <label key={k} data-tip={k}>
              {k}
              <input
                key={JSON.stringify(cfg[k])}
                defaultValue={JSON.stringify(cfg[k] || {})}
                onBlur={(e) => {
                  try {
                    const v = JSON.parse(e.target.value);
                    if (JSON.stringify(v) !== JSON.stringify(cfg[k] || {}))
                      update({ [k]: v });
                  } catch {
                    alert("Enter valid JSON");
                  }
                }}
              />
            </label>
          ))}
        </section>
      )}
      <label>Agent source · YAML</label>
      <div data-tip="Agent source · YAML">
      <CodeMirror
        height="360px"
        value={t.yaml}
        extensions={yamlSupport(error?{}:cfg)}
        basicSetup={{ autocompletion: false }}
        onChange={(yaml) => set({ yaml })}
      />
      </div>
    </>
  );
}

function Panel({ t, set, jobs, workspace, update, init, open, notify }: any) {
  const j = jobs.find((x: any) => x.id === t.run);
  const events = j?.events || [];
  const cuda = events.find((e: any) => e.kind === "cuda");
  const summary = events.find((e: any) => e.kind === "native_summary");
  const reloadArgs = j && evaluationArgs(j);
  const optimizer = events.filter((e: any) => e.kind === "optimizer");
  const predictions = events.filter(
    (e: any) => e.kind === "prediction" || e.kind === "reference",
  );
  const prediction = predictions[t.sample || 0];
  const point = prediction?.trace?.[t.step];
  const input = (key: string, label: string, num = false) => (
    <label>
      {label}
      <input
        data-tip={key}
        type={num ? "number" : "text"}
        value={t[key] ?? ""}
        onChange={(e) =>
          set({ [key]: num ? Number(e.target.value) : e.target.value })
        }
      />
    </label>
  );
  const toggle = (key: string, label: string) => (
    <label>
      <input
        type="checkbox"
        data-tip={key}
        checked={!!t[key]}
        onChange={(e) => set({ [key]: e.target.checked })}
      />
      {label}
    </label>
  );
  const [busy, B] = useState(false),
    [files, Files] = useState<string[]>([]);
  const [hosts, H] = useState(pretty(init.hosts));
  const [folder, Folder] = useState("");
  const [inventory, Inventory] = useState<any>(null);
  const [datasets, Datasets] = useState(init.datasets);
  const [metric, M] = useState(""),
    [limit, L] = useState("");
  const [stage, S] = useState("supervised");
  const checkpoints = jobs.flatMap((x: any) =>
    x.events.filter((e: any) => e.file).map((e: any) => x.id + "/" + e.file),
  );
  const [trainingChoice,chooseTraining]=useState<string[]>([]);
  const pendingLaunch=useRef("train");
  useEffect(()=>{chooseTraining([])},[t.yaml,t.samples,t.temporary,t.page]);
  async function doRun(operation: string, resume = "", choice = "") {
    B(true);
    try {
      if (!resume) {
        const cfg=parse(t.yaml);
        checkConfig(cfg);
        const w=cfg.world||{};
        if(Object.values(w.imports||{}).some((xs:any)=>xs.length))throw Error("Unsupported ontology statements. Review Import OWL before launching.");
        if((w.strategy||"manual")==="manual"){
          const groups=(w.use||[]).map((k:string)=>w.profiles?.[k]||{});
          const rules=new Set<string>(groups.flatMap((m:any)=>Object.keys(m).map(k=>k.split("@")[0])));
          for(const name of rules)for(const stage of ["planning","dispatch","post","completion"]){
            const setting=(m:any)=>m?.[name+"@"+stage]??m?.[name];
            if(setting(w.overrides)===undefined&&new Set(groups.map(setting).filter((v:any)=>v!==undefined)).size>1)throw Error("Resolve profile conflict for "+name+" at "+stage+" in Designer.");
          }
        }
      }
      const list = (s: string) => (s.trim() ? s.split(",").map(Number) : []);
      const samples=resume ? [{}] : JSON.parse(t.samples);
      const types=resume ? {} : usedTypes(samples,t.temporary||{});
      const needsTypes=Object.keys(types).length>0;
      if(needsTypes&&["train","native-train"].includes(operation)&&!choice){
        pendingLaunch.current=operation;chooseTraining(Object.keys(types));return;
      }
      const snapshot=needsTypes?promote(t,types):{};
      const ids = await api("runs", {
        ...t,...snapshot,
        samples,
        operation,
        args: resume ? [] : JSON.parse(t.args),
        resume,
        rates: operation === "train" && !resume ? list(t.rates) : [],
        seeds: operation === "train" && !resume ? list(t.seeds) : [],
        request_id: uid(),
      });
      set({ ...(choice==="promote"?snapshot:{}),run: ids[0], step: 0, sample: 0 });
      notify("Submitted " + ids.length + " run(s)");
    } catch (e) {
      notify(String(e));
    } finally {
      B(false);
    }
  }
  const selectJob = (x: any) => set(runFields(x));
  const control = async (a: string) => {
    try {
      await api("runs/" + j.id + "/" + a, {});
    } catch (e) {
      notify(String(e));
    }
  };
  let ranks: any[] = [];
  try {
    ranks = compare(
      jobs.filter(
        (x: any) => x.spec.yaml === t.yaml && x.spec.joint === !!t.joint,
      ),
      JSON.parse(t.rule),
    );
  } catch {}
  const filtered = jobs.filter((x: any) =>
    [x.id, x.host, x.status, x.batch, x.spec.operation, x.spec.name]
      .join(" ")
      .includes(t.filter || ""),
  );
  const history = (
    <>
      {input("filter", "Filter by run, batch, host or status")}
      <section>
        <h3>Run history · {filtered.length}</h3>
        {filtered.length === 0 && (
          <p data-help="Select a run in Running to open its details here.">No matching runs. Submit a training job or try a plan.</p>
        )}
        {filtered.map((x: any) => (
          <div className="row item" key={x.id} data-help="Run ID, operation, host, status and random seed for this job.">
            <button data-help={`Load run ${x.id} and its settings in this tab.`} onClick={() => selectJob(x)}>{x.id.slice(0, 8)}</button>
            <b>{x.spec.operation}</b>
            <span>{x.host}</span>
            <span className="pill">{x.status}</span>
            <span>Seed {x.spec.seed}</span>
            <button onClick={() => open(runTab(init.agents, x))}>
              Open ↗
            </button>
          </div>
        ))}
      </section>
    </>
  );
  const metrics = (
    <>
      {predictions.length > 0 && (
        <section>
          <h3>Inference and safety</h3>
          <p data-help="Each measure counts only examples with a reported result for that measure.">
            Accepted {predictions.filter((x: any) => x.accepted).length} /{" "}
            {predictions.filter((x: any) => x.accepted != null).length} measured
            · Task success (observed){" "}
            {predictions.filter((x: any) => x.task_success === true).length} /{" "}
            {predictions.filter((x: any) => x.task_success != null).length}
          </p>
          <p data-help="These examples still need evidence before their outcome can be assessed.">
            Pending evidence{" "}
            {
              predictions.filter(
                (x: any) =>
                  x.pending?.length ||
                  x.checks?.some((c: any) => c.status === "unknown"),
              ).length
            }{" "}
            · Violations{" "}
            {
              predictions.filter(
                (x: any) =>
                  x.violations?.length ||
                  x.checks?.some((c: any) => c.status === "violated"),
              ).length
            }
          </p>
        </section>
      )}
      <div className="grid">
        {t.widgets.map((w: any, i: number) => {
          const vals = events
            .map((e: any) =>
              typeof e[w.key] === "boolean" ? Number(e[w.key]) : e[w.key],
            )
            .filter(Number.isFinite);
          return (
            <section
              key={i}
              draggable
              data-help={`Track ${w.key} across run events. Drag this chart to change its position.`}
              onDragStart={(e) =>
                e.dataTransfer.setData("text/plain", String(i))
              }
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                const a = t.widgets.slice();
                a.splice(
                  i,
                  0,
                  ...a.splice(Number(e.dataTransfer.getData("text/plain")), 1),
                );
                set({ widgets: a });
              }}
            >
              <div className="row">
                <b>{w.key}</b>
                <button
                  aria-label={`Remove ${w.key} widget`}
                  data-help="Remove this chart from the tab. Recorded metrics stay in the run."
                  onClick={() =>
                    set({
                      widgets: t.widgets.filter((_: any, k: number) => k !== i),
                    })
                  }
                >
                  ×
                </button>
              </div>
              <Chart values={vals} />
              {w.limit !== "" &&
                w.limit != null &&
                vals.at(-1) > Number(w.limit) && (
                  <em data-help="The measured value exceeds the configured alert limit.">Above alert threshold {w.limit}</em>
                )}
            </section>
          );
        })}
      </div>
      <div className="row">
        <input
          placeholder="Metric key"
          value={metric}
          onChange={(e) => M(e.target.value)}
        />
        <input
          placeholder="Alert above"
          value={limit}
          onChange={(e) => L(e.target.value)}
        />
        <button
          disabled={!metric}
          onClick={() =>
            set({ widgets: [...t.widgets, { key: metric, limit }] })
          }
        >
          + Widget
        </button>
      </div>
    </>
  );
  if (t.page === "Automata") return <>
    <div className="row">
      <button className={!t.live && !t.lasso ? "primary" : ""} onClick={() => set({live:false,lasso:false})}>Examples</button>
      <button className={t.lasso === true ? "primary" : ""} onClick={() => set({live:false,lasso:true})}>Infinite lasso</button>
      <button className={t.lasso === "temporal" ? "primary" : ""} onClick={() => set({live:false,lasso:"temporal"})}>Temporal rules</button>
      <button className={t.live ? "primary" : ""} onClick={() => set({live:true,lasso:false})}>Live checkpoints</button>
    </div>
    {t.lasso === "temporal" ? <TemporalRules key={t.id} api={api} imported={t.temporalWord} /> :
      t.lasso ? <Lasso key={t.id} api={api} trace={t.lassoTrace}
        inspect={temporalWord => set({lasso:"temporal",temporalWord})} /> :
      t.live ? <LiveAutomata {...{jobs,t,set,api}} /> : <Automata name={t.name}
        open={lassoTrace => set({live:false,lasso:true,lassoTrace})} />}
  </>;
  const choose = (
    <label>
      Checkpoint
      <select
        value={t.checkpoint}
        onChange={(e) => set({ checkpoint: e.target.value })}
      >
        <option value="">
          No checkpoint · fresh model / symbolic planning
        </option>
        {[...new Set([t.checkpoint, ...checkpoints])]
          .filter(Boolean)
          .map((c) => (
            <option key={c}>{c}</option>
          ))}
      </select>
    </label>
  );
  return (
    <>
      <div className="row">
        <h2>{t.page}</h2>
        <span className="pill" data-tip="Agent">{t.name}</span>
        {toggle("link", "Link inputs")}
      </div>
      {["Training", "Playground", "Designer"].includes(t.page) && (
        <div className="row">
          <label>
            Execution host
            <select
              data-tip="host"
              value={t.host}
              onChange={(e) => set({ host: e.target.value })}
            >
              {["local", "auto", ...Object.keys(init.hosts)].map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
          </label>
          {init.adapters.length > 1 && (
            <label>
              Adapter
              <select
                data-tip="adapter"
                value={t.adapter || "builtin"}
                onChange={(e) => set({ adapter: e.target.value })}
              >
                {init.adapters.map((n: string) => (
                  <option key={n}>{n}</option>
                ))}
              </select>
            </label>
          )}
          {input("device", "CPU (cpu), auto GPU or index")}
          {toggle("joint", "Joint benchmark")}
        </div>
      )}
      {j && (
        <div className="row banner" data-help="Selected run ID, status, execution host and physical device.">
          <b>{j.id.slice(0, 8)}</b>
          {j.status} · {j.host} · {j.gpu == null ? "CPU" : "GPU " + j.gpu}
          {!t.instance && runActions(j).stop && (
            <button onClick={() => control("cancel")}>Stop</button>
          )}
          {!t.instance && runActions(j).pause && (
            <button onClick={() => control("pause")}>Pause</button>
          )}
          {!t.instance && runActions(j).resume && (
            <button onClick={() => doRun("train", j.id)}>Resume</button>
          )}
          {j.error && <em data-help="Review the run log for details about this error.">{j.error}</em>}
        </div>
      )}
      {t.page === "Designer" && <Designer {...{ t, set, doRun }} />}
      {j?.spec.operation.startsWith("native-") && (
        <section>
          <h3 data-help="Inspect benchmark events, optimizer updates and GPU measurements reported by the native program.">
            Native {j.spec.joint ? "joint" : j.spec.name} ·{" "}
            {j.spec.operation === "native-train" ? "training" : "inference"}
          </h3>
          {cuda && (
            <p data-help="The worker sees the assigned physical GPU as cuda:0. PID identifies the worker process.">
              {cuda.model} · physical GPU {cuda.physical} → cuda:0 · PID{" "}
              {cuda.pid}
            </p>
          )}
          <p data-help="Reported parameter updates and peak allocated GPU memory when available.">
            {optimizer.length} optimizer steps{" "}
            {summary &&
              " · " +
                (summary.peak_cuda_bytes / 2 ** 30).toFixed(2) +
                " GiB peak allocation"}
          </p>
          {events
            .filter((e: any) =>
              ["native_checkpoint", "loaded", "evaluation"].includes(e.kind),
            )
            .map((e: any, i: number) => (
              <pre key={i} data-help="Checkpoint location or evaluation results reported by the benchmark.">{e.path || pretty(e)}</pre>
            ))}
          {reloadArgs && !t.instance && (
            <button
              className="primary"
              onClick={() =>
                open({
                  ...t,
                  id: uid(),
                  page: "Playground",
                  run: undefined,
                  host: j.host,
                  device: j.spec.device,
                  joint: j.spec.joint,
                  name: j.spec.name,
                  yaml: j.spec.yaml,
                  args: pretty(reloadArgs),
                  nativeOpen: true,
                })
              }
            >
              Prepare native evaluation
            </button>
          )}
        </section>
      )}
      {t.page === "Overview" && (
        <>
          {metrics}
          {t.instance ? (
            <section>
              <h3 data-help="The originating Studio instance owns this run and its artifacts.">{t.instance} {j?.port && `· port ${j.port}`}</h3>
              <p data-help="Rollouts are the subset of recorded events that describe agent trajectories.">{events.length.toLocaleString()} events · {events.filter((e: any) => e.kind === "rollout").length} rollouts</p>
              <details><summary>Submitted configuration</summary><pre data-help="Read-only settings from the original job.">{pretty(j?.spec)}</pre></details>
            </section>
          ) : history}
        </>
      )}
      {t.page === "Datasets" && (
        <section>
          <h3>Dataset catalog</h3>
          <p data-help="Choose a folder on the computer running the Studio backend.">
            Import a dedicated folder from the backend host. Use dataset:/ as
            the root in a sample or native argument. A verified copy travels
            with the run.
          </p>
          <input
            placeholder="Absolute dataset directory"
            value={folder}
            onChange={(e) => Folder(e.target.value)}
          />
          <button
            disabled={busy || !folder}
            onClick={async () => {
              B(true);
              try {
                const list = await api("datasets", { path: folder });
                init.datasets = list;
                Datasets(list);
              } catch (e) {
                notify(String(e));
              } finally {
                B(false);
              }
            }}
          >
            Import version
          </button>
          {Object.values<any>(datasets).map((d) => (
            <div key={d.version} className="item">
              <b>{d.name}</b> · {d.count} files · {d.bytes} bytes{" "}
              <code data-help={`Full dataset version · ${d.version}`}>{d.version.slice(0, 12)}</code>
              <button onClick={() => set({ dataset: d.version })}>
                {t.dataset === d.version ? "Selected" : "Use in this tab"}
              </button>
            </div>
          ))}
          <button onClick={() => set({ dataset: "" })}>Use host paths</button>
        </section>
      )}
      {t.page === "Training" && (
        <>
          <section>
            <h3>Training pipeline</h3>
            {["supervised", "dfa-aware", "two-stage"].map((r) => (
              <button
                key={r}
                onClick={() =>
                  set({
                    yaml: stringify({
                      ...parse(t.yaml),
                      training: { recipe: r },
                    }),
                  })
                }
              >
                {r}
              </button>
            ))}
            <pre data-help="Training settings from the current agent YAML. Edit them in Designer or use the controls here.">{t.yaml.split("training:")[1]?.split(/\n\S/)[0]}</pre>
            <div className="row">
              <select aria-label="Training stage" data-tip="stageChoice" value={stage} onChange={(e) => S(e.target.value)}>
                {["supervised", "dfa_loss", "reinforcement"].map((s) => (
                  <option key={s}>{s}</option>
                ))}
              </select>
              <button
                onClick={() => {
                  const c = parse(t.yaml);
                  set({
                    yaml: stringify({
                      ...c,
                      training: {
                        stages: [...(c.training?.stages || []), stage],
                      },
                    }),
                  });
                }}
              >
                Append stage
              </button>
            </div>
            <div className="row">
              {input("epochs", "Epochs per stage", true)}
              {input("lr", "Learning rate", true)}
              {input("seed", "Seed", true)}
            </div>
            <div className="row">
              {input("seeds", "Sweep seeds · comma separated")}
              {input("rates", "Sweep learning rates")}
            </div>
            <div className="row">
              {input("memory", "Min GPU MiB", true)}
              {input("priority", "Priority", true)}
              {toggle("preempt", "Allow preemption")}
            </div>
            {choose}
          </section>
        </>
      )}
      {["Training", "Playground"].includes(t.page) && (
        <>
          {t.dataset && <p data-help={`Selected dataset version · ${t.dataset}`}>Dataset · {t.dataset.slice(0, 12)}</p>}
          {trainingChoice.length>0&&<section role="dialog" aria-label="Temporary concepts" className="world">
            <h3 data-help="Review all dependencies before any jobs enter the queue.">Training uses temporary concepts</h3>
            <p>{trainingChoice.join(", ")}</p>
            <button className="primary" data-help="Save a copy with this sweep and leave the agent unchanged." onClick={()=>{chooseTraining([]);doRun(pendingLaunch.current,"","include")}}>Include for this launch</button>
            <button data-help="Save these types in the agent when the submission succeeds." onClick={()=>{chooseTraining([]);doRun(pendingLaunch.current,"","promote")}}>Promote and train</button>
            <button data-help="Leave the graph and queue unchanged." onClick={()=>chooseTraining([])}>Cancel</button>
          </section>}
          {t.page === "Playground" && <button onClick={() => set({page:"Automata"})}>
            Explore EAI and VLABench automata
          </button>}
          {t.page === "Playground" && choose}
          {t.page === "Playground" && (
            <label>
              Instruction for the first example
              <input
                value={(() => {
                  try {
                    return JSON.parse(t.samples)[0]?.instruction || "";
                  } catch {
                    return "";
                  }
                })()}
                placeholder="Override the example instruction"
                onChange={(e) => {
                  try {
                    const samples = JSON.parse(t.samples);
                    samples[0].instruction = e.target.value;
                    set({ samples: pretty(samples) });
                  } catch {
                    notify(
                      "Correct the example JSON before editing this field",
                    );
                  }
                }}
              />
            </label>
          )}
          {t.page==="Playground"?<Scene {...{t,set,notify}}/>:<Editor
            label="Examples · editable JSON array"
            value={t.samples}
            set={(samples: string) => set({ samples, step: 0 })}
          />}
          <div className="row">
            {t.page === "Training" ? (
              <button
                className="primary"
                disabled={busy}
                onClick={() => doRun("train")}
              >
                Launch training
              </button>
            ) : (
              <>
                <button
                  className="primary"
                  disabled={busy}
                  onClick={() => doRun("plan")}
                >
                  Generate plan
                </button>
                <button disabled={busy} onClick={() => doRun("batch")}>
                  Batch inference
                </button>
              </>
            )}
          </div>
          <details open={t.nativeOpen || undefined}>
            <summary>Native benchmark commands</summary>
            <p data-help="Check that model and checkpoint paths are accessible on the execution host.">
              These commands use the benchmark CLI arguments below, including
              native model and checkpoint paths. Use the same execution host
              when reloading a checkpoint.
            </p>
            <Editor
              height={90}
              label="CLI arguments · JSON array"
              value={t.args}
              set={(args: string) => set({ args })}
            />
            {["native-train", "native-evaluate", "replay"].map((op) => (
              <button key={op} disabled={busy} onClick={() => doRun(op)}>
                {op}
              </button>
            ))}
          </details>
          {t.page === "Training" && metrics}
          {predictions.length > 0 && (
            <section>
              <h3 data-help="Choose an example and a trace step to inspect its actions and resulting state.">
                Predictions · {predictions.length} examples ·{" "}
                {predictions.filter((p: any) => p.generation_error).length}{" "}
                generation errors
              </h3>
              {input("sample", "Example index", true)}
              <p data-help="Reported reason for the selected prediction outcome.">{prediction?.reason}</p>
              <div className="row">
                {prediction?.trace?.map((v: any, i: number) => (
                  <button
                    key={i}
                    data-help={`Inspect the action, checks and resulting state at step ${i + 1}.`}
                    className={t.step === i ? "primary" : ""}
                    onClick={() => set({ step: i })}
                  >
                    {i + 1} {v.action?.name || v.token}
                  </button>
                ))}
              </div>
              {point?.after && (
                <button
                  onClick={() => {
                    const s = JSON.parse(t.samples)[t.sample || 0];
                    delete s.proposal;
                    set({
                      samples: pretty([{ ...s, observation: point.after }]),
                      step: 0,
                      sample: 0,
                    });
                  }}
                >
                  Use this state for replanning
                </button>
              )}
              <pre data-help="Recorded details of this prediction or selected action step.">{pretty(point || prediction)}</pre>
            </section>
          )}
        </>
      )}
      {t.page === "Experiments" && (
        <>
          <section>
            <h3>Final observations · filtered runs</h3>
            {t.widgets.map((w: any, i: number) => (
              <p key={i} data-tip="Final observations">
                {w.key} · {summarize(filtered, w.key)}
              </p>
            ))}
          </section>
          {history}
        </>
      )}
      {t.page === "Checkpoints" && (
        <>
          <Editor
            label="Selection policy · exact agent and mode"
            value={t.rule}
            set={(rule: string) => set({ rule })}
          />
          {ranks[0] && !ranks[0].reason && (
            <button
              className="primary"
              onClick={() =>
                open({
                  ...t,
                  id: uid(),
                  checkpoint: ranks[0].id,
                  run: ranks[0].id.split("/")[0],
                  page: "Playground",
                })
              }
            >
              Use best eligible checkpoint
            </button>
          )}
          <section>
            <h3>
              {ranks.some((x) => !x.reason)
                ? "Ranked checkpoints"
                : "No eligible checkpoints"}
            </h3>
            {ranks.map((r) => (
              <div key={r.id} className="item" data-help="The selection policy determines the score or the reason this checkpoint is ineligible.">
                <code>{r.id}</code>
                <p data-help="Review the checkpoint score or the reason it was excluded by the selection policy.">
                  {r.reason ||
                    "Score " +
                      r.score.toPrecision(4) +
                      (r.pareto ? " · Pareto" : "")}
                </p>
                <button
                  onClick={() =>
                    open({
                      ...t,
                      id: uid(),
                      checkpoint: r.id,
                      run: r.id.split("/")[0],
                      page: "Playground",
                    })
                  }
                >
                  {r.reason ? "Inspect manually" : "Open in playground"}
                </button>
              </div>
            ))}
          </section>
        </>
      )}
      {t.page === "Hosts" && (
        <>
          <section>
            <h3>Environment and device probe</h3>
            {["local", ...Object.keys(init.hosts)].map((n) => (
              <button
                key={n}
                data-help={`Check Python, dependencies and GPU availability on ${n}.`}
                onClick={async () => {
                  try {
                    Inventory(
                      await api(
                        "hosts/" + encodeURIComponent(n) + "/inspect",
                        {},
                      ),
                    );
                  } catch (e) {
                    notify(String(e));
                  }
                }}
              >
                Inspect {n}
              </button>
            ))}
            <pre data-help="The most recent host probe or the local device inventory at startup.">{pretty(inventory || init.devices)}</pre>
          </section>
          <Editor
            label="Host profiles · JSON"
            value={hosts}
            set={H}
            height={300}
          />
          <button
            onClick={() =>
              H(
                pretty({
                  ...JSON.parse(hosts),
                  remote: {
                    mode: "ssh",
                    alias: "gpu2",
                    python: "/usr/bin/python3",
                    reserved: [],
                    slots: 1,
                  },
                }),
              )
            }
          >
            Add SSH
          </button>
          <button
            onClick={() =>
              H(
                pretty({
                  ...JSON.parse(hosts),
                  service: { mode: "worker", port: 9100 },
                }),
              )
            }
          >
            Add worker
          </button>
          <button
            className="primary"
            onClick={async () => {
              try {
                const data = JSON.parse(hosts);
                await api("hosts", data, "PUT");
                init.hosts = data;
                notify("Saved hosts");
              } catch (e) {
                notify(String(e));
              }
            }}
          >
            Save hosts
          </button>
        </>
      )}
      {t.page === "Sources" && (
        <>
          <button onClick={async () => Files(await api("sources"))}>
            Review snapshot files
          </button>
          <p data-help="Excluded paths are omitted from the source snapshot sent with the job.">{t.exclude.length} exclusions · snapshot created on submission</p>
          {files.map((f) => (
            <label key={f} data-help="Include this source file in the next job snapshot. Clear the checkbox to exclude it.">
              <input
                type="checkbox"
                checked={!t.exclude.includes(f)}
                onChange={(e) =>
                  set({
                    exclude: e.target.checked
                      ? t.exclude.filter((x: string) => x !== f)
                      : [...t.exclude, f],
                  })
                }
              />
              {f}
            </label>
          ))}
        </>
      )}
    </>
  );
}
function runTab(agents: any, job: any) {
  if (job.instance) return {
    ...newTab(agents), instance: job.instance, name: job.spec.name || job.spec.operation,
    run: job.id, page: "Overview",
  };
  return { ...newTab(agents), ...runFields(job), id: uid(), page: "Overview" };
}

function tabLabel(tab: any) {
  return [tab.instance, tab.name, tab.page, tab.run?.slice(0, 8)].filter(Boolean).join(" · ");
}

function useInstanceRun(tab: any, summaries: any[]) {
  const row = tab?.instance && summaries.find(
    (x) => x.instance === tab.instance && x.id === tab.run,
  );
  const path = row && instancePath(row);
  const [detail, setDetail] = useState<any>();
  useEffect(() => {
    if (!path) return;
    let active = true;
    api(path)
      .then((job) => { if (active) setDetail({ path, job }); })
      .catch((error) => { if (active) setDetail({ path, error: String(error) }); });
    return () => { active = false; };
  }, [path, row?.cursor, row?.status]);
  if (!row || detail?.path !== path) return undefined;
  return detail.job
    ? { ...detail.job, ...row, events: detail.job.events, spec: detail.job.spec }
    : { ...row, error: detail.error };
}

function sourceLabel(job: any) {
  return (job.instance || "Local") + (job.port ? " · " + job.port : "");
}

function RunRow({ job, now, connected, onOpen, notify, resumed }: any) {
  const [pending, setPending] = useState("");
  const actions = runActions(job);
  const { stage, progress, device } = React.useMemo(() => runDetails(job), [job]);
  async function act(action: string) {
    setPending(action);
    try {
      if (action === "resume") {
        const [id] = job.instance ? await api(instancePath(job) + "/resume", {}) : await api("runs", {
          ...job.spec,
          request_id: uid(),
          resume: job.id,
          seeds: [],
          rates: [],
        });
        notify(`Resumed ${job.id.slice(0, 8)} as ${id.slice(0, 8)}`);
      } else {
        const path = job.instance ? instancePath(job) : "runs/" + job.id;
        await api(path + "/" + action, {});
        notify(action === "pause" ? "Pause requested at the next epoch boundary." : "Stop requested.");
      }
    } catch (error) {
      setPending("");
      notify(String(error));
    }
  }
  return (
    <div className="run-row">
      <button className="run-info" onClick={() => onOpen(job)} data-help={`Open run ${job.id} in a new Overview tab to inspect its settings, events and logs.`}>
        <span>
          <strong>{job.spec.name || "Agent"} · {job.spec.operation}</strong>
          <code>{sourceLabel(job)}</code>
          <code>{job.id.slice(0, 8)} · Seed {job.spec.seed}</code>
          <span className="pill" data-status={job.status} data-help={job.lastStatus ? "The worker has stopped reporting. Its last known status may be out of date." : "Most recent job status. Open the run to inspect its events and log."}>{job.status}{job.lastStatus && " · was " + job.lastStatus}</span>
        </span>
        <span>
          <strong data-help="Execution host and physical GPU assignment, CPU or unassigned device.">{job.host} · {device}</strong>
          <code data-tip="PID">PID {job.pid ?? "—"}</code>
        </span>
        <span>
          <strong data-tip="Stage">Stage · {stage}</strong>
          <code data-tip="Progress">Progress · {progress}</code>
        </span>
        <span>
          <strong data-help={job.started != null ? "Time since staging, excluding queue wait. The timer stops when the job ends or pauses." : "Time spent waiting for the job to start."}>{job.started != null ? "Elapsed" : "Wait"} · {runDuration(job, now)}</strong>
          <code data-help={job.created ? "Submitted " + new Date(job.created * 1000).toLocaleString() : "No submission time was recorded."}>
            {job.started != null ? "Started " + new Date(job.started * 1000).toLocaleString()
              : job.created ? "Submitted " + new Date(job.created * 1000).toLocaleString() : "—"}
          </code>
        </span>
      </button>
      <div className="run-actions">
        {actions.pause && (
          <button disabled={!connected || !!pending} onClick={() => act("pause")}>
            {pending === "pause" ? "Pausing…" : "Pause"}
          </button>
        )}
        {actions.resume && !resumed && (
          <button disabled={!connected || !!pending} onClick={() => act("resume")}>
            {pending === "resume" ? "Resuming…" : "Resume"}
          </button>
        )}
        {actions.resume && resumed && <code>Resumed as {resumed.slice(0, 8)}</code>}
        {actions.stop && (
          <button className="stop-run" disabled={!connected || pending === "cancel"} onClick={() => act("cancel")}>
            {pending === "cancel" ? "Stopping…" : "Stop"}
          </button>
        )}
      </div>
    </div>
  );
}

function SavedRunViews({ views, active, filters, invalid, update }: {
  views: RunView[];
  active: string;
  filters: typeof initialRunFilters;
  invalid: boolean;
  update: (patch: Partial<RunViewState>) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const selected = views.find((view) => view.name === active);
  const modified = selected && Object.keys(initialRunFilters).some((key) => {
    const field = key as keyof typeof initialRunFilters;
    return selected.filters[field] !== filters[field];
  });
  const name = draft?.trim() || "";
  const duplicate = views.some((v) => v.name.toLowerCase() === name.toLowerCase());
  if (draft !== null) return (
    <form className="row run-views" onSubmit={(event) => {
      event.preventDefault();
      if (!name || duplicate || invalid) return;
      update({ runViews: [...views, { name, filters: { ...filters } }], activeRunView: name });
      setDraft(null);
    }}>
      <label>
        View name
        <input autoFocus value={draft} maxLength={80}
          placeholder="e.g. Long GPU runs"
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Escape") setDraft(null); }} />
      </label>
      <button className="primary" disabled={!name || duplicate || invalid}>Save view</button>
      <button type="button" onClick={() => setDraft(null)}>Cancel</button>
      {duplicate && <span role="alert" data-help="Choose another name or update the existing view.">A view with this name already exists.</span>}
    </form>
  );
  return (
    <div className="row run-views">
      <label>
        Saved views
        <select value={selected?.name ?? ""} onChange={(e) => update(selectRunView(views, e.target.value))}>
          <option value="" disabled>Current filters</option>
          {views.map((view) => <option key={view.name} value={view.name}>{view.name}</option>)}
        </select>
      </label>
      <button className="primary" disabled={invalid} onClick={() => setDraft("")}>Save as…</button>
      {selected && <>
        {modified && <>
          <span data-help="Update the saved view to keep your changes or revert to its saved settings.">Modified</span>
          <button disabled={invalid} onClick={() => update({
            runViews: views.map((v) => v === selected ? { ...v, filters: { ...filters } } : v),
          })}>Update view</button>
          <button onClick={() => update(selectRunView(views, active))}>Revert</button>
        </>}
        <button onClick={() => {
          if (window.confirm(`Delete saved view “${selected.name}”? Your current filters will stay applied.`))
            update({ runViews: views.filter((v) => v !== selected), activeRunView: "" });
        }}>Delete view</button>
      </>}
    </div>
  );
}

function Running({ jobs, connected, onOpen, notify, warnings, workspace, update }: any) {
  const filters = workspace.runFilters;
  const { query, source, from, through, min, max } = filters;
  const field = (name: keyof typeof initialRunFilters) => ({
    value: filters[name],
    onChange: (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) =>
      update({ runFilters: { ...filters, [name]: e.target.value } }),
  });
  const invalidTime = from && through && from > through;
  const invalidDuration = (min && max && Number(min) > Number(max)) || Number(min) < 0 || Number(max) < 0;
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => clearInterval(timer);
  }, []);
  const instances = new Map<string, number>();
  for (const job of jobs) {
    const name = sourceLabel(job);
    instances.set(name, (instances.get(name) || 0) + 1);
  }
  const groups = React.useMemo(() => groupRuns(
    source ? jobs.filter((job: any) => sourceLabel(job) === source) : jobs, query, filters, now,
  ), [jobs, filters, now]);
  function choice(key: "host" | "gpu" | "status", label: string) {
    const values = new Set<string>(jobs.map((j: any) => key === "gpu" ? runDevice(j) : j[key]).filter(Boolean));
    if (filters[key]) values.add(filters[key]);
    return (
      <label>
        {label}
        <select {...field(key)}>
          <option value="">All</option>
          {[...values].sort((a,b) => a.localeCompare(b, undefined, { numeric: true })).map((v) =>
            <option key={v} value={v}>{v}</option>)}
        </select>
      </label>
    );
  }
  const resumed = new Map(jobs.filter((j: any) => j.spec.resume).map((j: any) => [runKey(j, j.spec.resume), j.id]));
  return (
    <div className="pane run-list">
      <div className="row">
        <h2>Running</h2>
        <span data-help="Number of runs matching the current filters across the available catalogs.">{groups[0].length + groups[1].length} of {jobs.length} runs</span>
        <button onClick={() => update(selectRunView(workspace.runViews, ""))}>Reset filters</button>
      </div>
      <SavedRunViews views={workspace.runViews} active={workspace.activeRunView}
        filters={filters} invalid={!!(invalidTime || invalidDuration)} update={update} />
      <div className="run-filters">
        <label>
          Studio instance
          <select {...field("source")}>
            <option value="">All instances ({jobs.length})</option>
            {source && !instances.has(source) && <option value={source}>{source} (0)</option>}
            {[...instances].map(([name, count]) => (
              <option key={name} value={name}>{name} ({count})</option>
            ))}
          </select>
        </label>
        <label>
          Search runs
          <input type="search" placeholder="Agent, PID, run ID…" {...field("query")} />
        </label>
        {choice("status", "Status")}
        {choice("host", "Host")}
        {choice("gpu", "GPU")}
        <label>
          Sort by
          <select {...field("sort")}>
            <option value="created">Submission time</option>
            <option value="status">Status</option>
            <option value="host">Host</option>
            <option value="gpu">GPU</option>
            <option value="started">Start time</option>
            <option value="elapsed">Elapsed time</option>
          </select>
        </label>
        <label>
          Order
          <select {...field("direction")}>
            <option value="desc">Descending</option>
            <option value="asc">Ascending</option>
          </select>
        </label>
      </div>
      <div className="run-filters run-times">
        <label>Start from (local)<input type="datetime-local" {...field("from")} /></label>
        <label>Start through (local)<input type="datetime-local" {...field("through")} /></label>
        <label>Min elapsed (s)<input type="number" min="0" placeholder="No limit" {...field("min")} /></label>
        <label>Max elapsed (s)<input type="number" min="0" placeholder="No limit" {...field("max")} /></label>
      </div>
      {invalidTime && <p role="alert" data-help="Clear either date to leave that end of the range open.">Start from must be earlier than or equal to Start through.</p>}
      {invalidDuration && <p role="alert" data-help="Enter elapsed time in seconds or clear either limit.">Use nonnegative seconds with minimum no greater than maximum.</p>}
      {!connected && <p data-help="Run information may be incomplete while Studio reconnects to its sources." role="status">Connecting to Studio. Run status may be out of date.</p>}
      {warnings.map((warning: string) => <p data-help="Run information may be incomplete while Studio reconnects to its sources." role="status" key={warning}>{warning}</p>)}
      {groups.map((rows, i) => (
        <section key={i}>
          <h3>{i ? "History" : "Active and queued"} · {rows.length}</h3>
          {!rows.length && connected && (
            <p data-help="Check the search text and filters, or select a different saved view.">{query.trim() || source || filters.status || filters.host || filters.gpu || from || through || min || max
              ? "No matching runs." : i ? "No past runs." : "No active or queued runs."}</p>
          )}
          {rows.map((job) => (
            <RunRow key={runKey(job)} {...{ job, now, connected, onOpen, notify }} resumed={resumed.get(runKey(job))} />
          ))}
        </section>
      ))}
    </div>
  );
}

function App({ init }: any) {
  const [w, W] = useState<any>(() => {
    const initial = newTab(init.agents);
    return {
      tabs: [initial],
      active: initial.id,
      split: "",
      sizes: {},
      ...init.workspace,
      runFilters: restoreRunFilters(init.workspace?.runFilters),
      runViews: restoreRunViews(init.workspace?.runViews),
      activeRunView: init.workspace?.activeRunView ?? "",
    };
  });
  const updateRunning = (patch: Partial<RunViewState>) =>
    W((workspace: any) => ({ ...workspace, ...patch }));
  const [jobs, J] = useState<any[]>([]),
    [message, N] = useState(""),
    [connected, Connected] = useState(false),
    [logs, Logs] = useState("Events");
  const writer = useRef(Promise.resolve());
  const [external, setExternal] = useState<any[]>([]);
  const [warnings, setWarnings] = useState<string[]>(["Loading other Studio instances…"]);
  const allJobs = React.useMemo(
    () => [...jobs.map((x) => ({ ...x, port: location.port })), ...external],
    [jobs, external],
  );
  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      try {
        const data = await api("instance-runs");
        if (active) {
          setExternal(data.jobs);
          setWarnings(data.errors);
        }
      } catch {
        if (active) setWarnings(["Other Studio catalogs are unavailable. Their results may be outdated."]);
      } finally {
        if (active) timer = setTimeout(refresh, 5000);
      }
    }
    refresh();
    return () => { active = false; clearTimeout(timer); };
  }, []);
  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    const refresh = () =>
      api("runs")
        .then((results) => {
          if (!active) return;
          J(results);
          Connected(true);
        })
        .catch(() => { if (active) Connected(false); })
        .finally(() => {
          if (active) timer = setTimeout(refresh, 2000);
        });
    refresh();
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, []);
  useEffect(() => {
    writer.current = writer.current
      .then(() => api("workspace", w, "PUT"))
      .then(() => {})
      .catch((e) => N(String(e)));
  }, [w]);
  const t = w.tabs.find((x: any) => x.id === w.active) || w.tabs[0];
  const selectedTab = useRef<HTMLDivElement>(null);
  useEffect(() => {
    selectedTab.current?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [w.active, w.running]);
  const other = w.tabs.find((a: any) => a.id === w.split && a !== t);
  const selectedRun = useInstanceRun(w.running ? null : t, external);
  const otherRun = useInstanceRun(w.running ? null : other, external);
  const liveView = t?.page === "Automata" && t.live;
  const j = t?.instance ? selectedRun : jobs.find((x) => x.id === (liveView ? t.liveRun : t?.run));
  const liveCheckpoint = liveView && j?.spec.args.findIndex((a:string) =>
    ["--model","--checkpoint","--resume-adapter"].includes(a));
  const open = (x: any) =>
    W({ ...w, running: false, active: x.id, tabs: [...w.tabs, x], split: w.split ? t.id : "" });
  function resize(e: any, key: string) {
    const el = e.currentTarget;
    el.setPointerCapture(e.pointerId);
    el.onpointermove = (p: any) => {
      const n =
        key === "logs"
          ? window.innerHeight - p.clientY
          : key === "inspector"
            ? window.innerWidth - p.clientX
            : p.clientX - 196;
      W((v: any) => ({
        ...v,
        sizes: {
          ...v.sizes,
          [key]: Math.max(
            145,
            Math.min(key === "logs" ? 420 : window.innerWidth * 0.65, n),
          ),
        },
      }));
    };
    el.onlostpointercapture = () => (el.onpointermove = null);
  }
  const pane = (tab: any) => (
    <div
      key={tab.id}
      className={"pane " + (tab === t ? "focus" : "")}
      onPointerDown={() => {
        if (tab !== t) W((v: any) => ({ ...v, active: tab.id, split: t.id }));
      }}
    >
      {tab.instance && !(tab === t ? selectedRun : otherRun) ? (
        <p data-help="Studio is waiting for the source instance to report this run.">Waiting for run {tab.run} from {tab.instance}…</p>
      ) : <Panel key={tab.id}
        {...{
          t: tab,
          jobs: tab.instance ? [tab === t ? selectedRun : otherRun] : jobs,
          workspace: w,
          update: W,
          init,
          open,
          notify: N,
          set: (diff: any) => W((v: any) => change(v, tab.id, diff)),
        }}
      />}
    </div>
  );
  const [left, right] = w.tabs.filter((a: any) => a === other || a === t);
  const last = j?.events.at(-1);
  const details = j && runDetails(j);
  return (
    <>
      <header>
        <b data-help="Embodied Agent Studio lets you design, train and evaluate agents.">
          <i>◈</i> Embodied
        </b>{" "}
        <span data-help="Press F1 for guidance on the current workspace.">Agent Studio</span>
        <small data-help="Connection to the Studio backend and number of running jobs across all available instances.">
          ● {connected ? "Connected" : "Reconnecting"} /{" "}
          {allJobs.filter((x) => x.status === "running").length} running
        </small>
        <StudioHelp page={w.running ? "Running" : t?.page || "Getting started"} />
      </header>
      <main>
        <nav>
          <h4>Workspace</h4>
          <button
            data-tip="Running"
            className={w.running ? "active" : ""}
            onClick={() => W({ ...w, running: true })}
          >
            <span>◷</span>Running
          </button>
          <details className="recent">
            <summary data-tip="Recently closed">Recently closed ({w.closed?.length || 0})</summary>
            {!w.closed?.length && <p data-help="Closed agent tabs appear here so you can reopen them." className="recent-empty">No closed tabs</p>}
            {w.closed?.map(({ tab }: any) => (
              <button
                className="recent-tab"
                key={tab.id}
                data-help={`Restore ${tabLabel(tab)} with its draft and selected run.`}
                onClick={() => W((v: any) => reopenTab(v, tab.id))}
              >
                <span>↶</span>{tabLabel(tab)}
              </button>
            ))}
          </details>
          {pages.map((p, i) => (
            <button
              key={p}
              data-tip={p}
              disabled={!t || (!!t.instance && p !== "Overview")}
              className={!w.running && p === t?.page ? "active" : ""}
              onClick={() => W({ ...change(w, t.id, { page: p }), running: false })}
            >
              <span>{icons[i]}</span>
              {p}
            </button>
          ))}
          <h4>New agent tab</h4>
          {Object.keys(init.agents).map((name) => (
            <button key={name}
              data-help={exampleHelp(name)}
              onClick={() => open(newTab(init.agents, name))}>
              <span>＋</span>
              {name}
            </button>
          ))}
          <button
            data-tip="Blank agent"
            onClick={() =>
              open({
                ...newTab(init.agents),
                name: "New agent",
                yaml: "predicates: [ready]\nactions:\n  start:\n    effects: {ready: true}\ngoal: {ready: true}\n",
                samples: pretty([{ observation: { ready: false } }]),
              })
            }
          >
            ＋ Blank agent
          </button>
        </nav>
        <article>
          <div className="tabs">
            {w.tabs.map((a: any) => (
              <div
                key={a.id}
                ref={!w.running && a === t ? selectedTab : null}
                className={!w.running && a === t ? "agent-tab selected" : "agent-tab"}
              >
                <button
                  data-help={`Switch to ${tabLabel(a)}.`}
                  aria-pressed={!w.running && a === t}
                  onClick={() =>
                    W({
                      ...w,
                      running: false,
                      active: a.id,
                      split: a.id === w.split ? t.id : w.split,
                    })
                  }
                >
                  {tabLabel(a)}
                </button>
                <button
                  className="close-tab"
                  aria-label={`Close ${tabLabel(a)} tab`}
                  data-tip="Close tab"
                  onClick={() => W((v: any) => closeTab(v, a.id))}
                >
                  ×
                </button>
              </div>
            ))}
            <button
              aria-label={t ? "Duplicate tab" : "Open cabinet"}
              onClick={() => open(t ? { ...t, id: uid() } : newTab(init.agents))}
            >＋</button>
            <button
              disabled={!t || w.running}
              onClick={() => {
                const x = w.tabs.find((a: any) => a !== t) || {
                  ...t,
                  id: uid(),
                };
                W({
                  ...w,
                  tabs: w.tabs.includes(x) ? w.tabs : [...w.tabs, x],
                  split: other ? "" : x.id,
                });
              }}
            >
              {other ? "Unsplit" : "◫ Split"}
            </button>
          </div>
          {message && (
            <div className="notice" data-help="Click to dismiss this message." onClick={() => N("")}>
              {message}　×
            </div>
          )}
          {w.running ? (
            <Running jobs={allJobs} warnings={warnings} connected={connected} notify={N} workspace={w} update={updateRunning} onOpen={(job: any) => open(runTab(init.agents, job))} />
          ) : !t ? (
            <div className="empty-workspace">
              <h2>No open tabs</h2>
              <p data-help="Open a new tab or restore a draft from Recently closed.">Choose an agent in the sidebar. Running jobs continue in the queue.</p>
              <button className="primary" onClick={() => open(newTab(init.agents))}>
                Open cabinet
              </button>
            </div>
          ) : (
          <div className="body">
            <div style={{ display: "flex", minWidth: 0, flex: 1 }}>
              <div
                className="slot"
                style={{ width: other ? w.sizes.split || "50%" : "100%" }}
              >
                {pane(left)}
              </div>
              {right && (
                <>
                  <div
                    className="drag"
                    data-help="Drag left or right to resize the two panes."
                    onPointerDown={(e) => resize(e, "split")}
                  />
                  {pane(right)}
                </>
              )}
            </div>
            <div
              className="drag"
              data-help="Drag left or right to change the Inspector width."
              onPointerDown={(e) => resize(e, "inspector")}
            />
            <aside style={{ width: w.sizes.inspector || 250 }}>
              <h4>Inspector</h4>
              {Object.entries({
                Agent: liveView ? j?.spec.samples[0]?.domain : t.name,
                Instance: t.instance,
                Mode: (t.instance || liveView ? j?.spec.joint : t.joint) ? "Joint" : "Standalone",
                Host: j?.host || t.host,
                Device: details?.device ?? t.device,
                PID: j?.pid,
                "GPU utilization":
                  j?.device_stats?.load != null
                    ? j.device_stats.load + "%"
                    : null,
                "Free GPU memory":
                  j?.device_stats?.free != null
                    ? j.device_stats.free + " MiB"
                    : null,
                Stage: details?.stage,
                Progress: details?.progress,
                Status: j?.status || "Draft",
                Snapshot: j?.snapshot,
                Checkpoint: liveView ? (liveCheckpoint >= 0 ? j?.spec.args[liveCheckpoint + 1] : null)
                  : t.instance ? j?.spec.checkpoint : t.checkpoint,
                "Training run": liveView ? j?.events.find((e:any)=>e.kind==="training_runtime")?.run : null,
                Log: j?.log,
              }).map(
                ([k, v]) =>
                  v != null &&
                  v !== "" && (
                    <div key={k} data-tip={k}
                      data-help={k === "Host" ? "The machine selected to execute this job." :
                        k === "Status" ? "The latest state reported for the selected run. Draft means no run is selected." : undefined}>
                      <label>{k}</label>
                      <code>{String(v)}</code>
                    </div>
                  ),
              )}
              {last && <pre data-help="The most recent structured event reported by this run.">{pretty(last)}</pre>}
            </aside>
          </div>
          )}
          {!w.running && <>
          <div
            className="drag horizontal"
            data-help="Drag up or down to resize the events, logs and queue panel."
            onPointerDown={(e) => resize(e, "logs")}
          />
          <footer style={{ height: w.sizes.logs || 158 }}>
            {["Events", "Logs", "Queue"].map((x) => (
              <button
                key={x}
                className={x === logs ? "selected" : ""}
                onClick={() => Logs(x)}
              >
                {x}
              </button>
            ))}
            <pre data-tip={logs}>
              {logs === "Queue"
                ? allJobs
                    .map((x) =>
                      [
                        x.instance || "Local",
                        x.id.slice(0, 8),
                        x.host,
                        x.spec.operation,
                        x.status,
                        x.error,
                      ].join("  "),
                    )
                    .join("\n")
                : logs === "Logs"
                  ? j?.tail || "No process output"
                  : j?.events
                      .slice(-40)
                      .map((e: any) => JSON.stringify(e))
                      .join("\n") ||
                    "Ready · Choose an agent, validate its configuration or open the playground."}
            </pre>
          </footer>
          </>}
        </article>
      </main>
    </>
  );
}
api("init")
  .then((init) =>
    createRoot(document.getElementById("root")!).render(<App init={init} />),
  )
  .catch((e) => (document.body.textContent = String(e)));
