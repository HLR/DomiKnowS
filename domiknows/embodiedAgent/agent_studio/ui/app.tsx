import React, { useEffect, useState, useRef } from "react";
import { createRoot } from "react-dom/client";
import { parse, stringify } from "yaml";
import { compare, change, summarize, evaluationArgs } from "./logic";
import CodeMirror from "@uiw/react-codemirror";
import { yaml as yamlLanguage } from "@codemirror/lang-yaml";
import { autocompletion, completeFromList } from "@codemirror/autocomplete";

const yamlSupport = [
  yamlLanguage(),
  autocompletion({
    override: [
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
];
const icons = ["◫", "◇", "↗", "▤", "▷", "◈", "◎", "⌘", "▧"];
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
    <p>Waiting for measurements</p>
  );
}
function Designer({ t, set, doRun }: any) {
  let cfg: any,
    error = "";
  try {
    cfg = parse(t.yaml);
    if (!cfg || typeof cfg !== "object" || Array.isArray(cfg))
      throw Error("Expected an agent mapping");
    if (cfg.constraints && !Array.isArray(cfg.constraints))
      throw Error("Constraints must be a list");
  } catch (e) {
    error = String(e);
  }
  const update = (patch: any) => set({ yaml: stringify({ ...cfg, ...patch }) });
  const [action, A] = useState(""),
    [rule, R] = useState(""),
    [formula, F] = useState("");
  const [field, K] = useState(""),
    [predicate, P] = useState("");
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
        <label className="file">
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
      {error ? (
        <pre>{error}</pre>
      ) : (
        <>
          <section>
            <div className="row">
              <h3>Domain graph</h3>
              <span className="pill">{cfg.extends || "Declarative"}</span>
              <select
                value={cfg.profile || "safety-integrated"}
                onChange={(e) => update({ profile: e.target.value })}
              >
                <option>benchmark-compatible</option>
                <option>safety-integrated</option>
              </select>
            </div>
            {cfg.extends ? (
              <p>
                Actions and goals are supplied by the registered {cfg.extends}{" "}
                graph.
              </p>
            ) : (
              <>
                {Object.entries<any>(cfg.actions || {}).map(([n, s]) => (
                  <div key={n} className="edge">
                    <span>{JSON.stringify(s?.requires || {})}</span>→
                    <button onClick={() => A(n)}>{n}</button>→
                    <span>{JSON.stringify(s?.effects || {})}</span>
                  </div>
                ))}
                <div className="row">
                  <input
                    placeholder="Action name"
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
                {cfg.actions?.[action] && (
                  <div className="row">
                    {["requires", "effects"].map((k) => (
                      <label key={k}>
                        {action} · {k}
                        <input
                          key={action + k + t.yaml.length}
                          defaultValue={JSON.stringify(
                            cfg.actions[action][k] || {},
                          )}
                          onBlur={(e) => {
                            try {
                              cfg.actions[action][k] = JSON.parse(
                                e.target.value,
                              );
                              update(cfg);
                            } catch {
                              alert("Invalid facts");
                            }
                          }}
                        />
                      </label>
                    ))}
                  </div>
                )}
                <div className="row">
                  <input
                    placeholder="Predicate"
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
              <div className="row" key={i}>
                <code>{c.name || c.template}</code>
                <span>{c.action}</span>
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
            <div className="row">
              <input
                value={rule}
                placeholder="Rule name"
                onChange={(e) => R(e.target.value)}
              />
              <input
                value={field}
                placeholder="Action"
                onChange={(e) => K(e.target.value)}
              />
            </div>
            <input
              value={formula}
              placeholder="ifL(transferring('op'), allowed('op'))"
              onChange={(e) => F(e.target.value)}
            />
            <button
              disabled={!formula || !rule}
              onClick={() =>
                update({
                  constraints: [
                    ...(cfg.constraints || []),
                    { name: rule, action: field, formula },
                  ],
                })
              }
            >
              Add formula
            </button>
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
        </>
      )}
      {!error && (
        <section>
          <h3>Agent settings</h3>
          {["observations", "goal", "recovery", "training"].map((k) => (
            <label key={k}>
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
      <CodeMirror
        height="360px"
        value={t.yaml}
        extensions={yamlSupport}
        basicSetup={{ autocompletion: false }}
        onChange={(yaml) => set({ yaml })}
      />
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
  async function doRun(operation: string, resume = "") {
    B(true);
    try {
      const list = (s: string) => (s.trim() ? s.split(",").map(Number) : []);
      const ids = await api("runs", {
        ...t,
        samples: JSON.parse(t.samples),
        operation,
        args: JSON.parse(t.args),
        resume,
        rates: operation === "train" ? list(t.rates) : [],
        seeds: operation === "train" ? list(t.seeds) : [],
        request_id: uid(),
      });
      set({ run: ids[0], step: 0, sample: 0 });
      notify("Submitted " + ids.length + " run(s)");
    } catch (e) {
      notify(String(e));
    } finally {
      B(false);
    }
  }
  const selectJob = (x: any) =>
    set({
      ...x.spec,
      samples: pretty(x.spec.samples),
      args: pretty(x.spec.args),
      seeds: x.spec.seeds.join(),
      rates: x.spec.rates.join(),
      run: x.id,
      step: 0,
      sample: 0,
    });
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
          <p>No matching runs. Submit a training job or try a plan.</p>
        )}
        {filtered.map((x: any) => (
          <div className="row item" key={x.id}>
            <button onClick={() => selectJob(x)}>{x.id.slice(0, 8)}</button>
            <b>{x.spec.operation}</b>
            <span>{x.host}</span>
            <span className="pill">{x.status}</span>
            <span>Seed {x.spec.seed}</span>
            <button
              onClick={() =>
                open({
                  ...newTab(init.agents),
                  ...x.spec,
                  samples: pretty(x.spec.samples),
                  args: pretty(x.spec.args),
                  seeds: "",
                  rates: "",
                  id: uid(),
                  page: "Overview",
                  run: x.id,
                })
              }
            >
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
          <p>
            Accepted {predictions.filter((x: any) => x.accepted).length} /{" "}
            {predictions.filter((x: any) => x.accepted != null).length} measured
            · Task success (observed){" "}
            {predictions.filter((x: any) => x.task_success === true).length} /{" "}
            {predictions.filter((x: any) => x.task_success != null).length}
          </p>
          <p>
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
                  <em>Above alert threshold {w.limit}</em>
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
        <span className="pill">{t.name}</span>
        {toggle("link", "Link inputs")}
      </div>
      {["Training", "Playground", "Designer"].includes(t.page) && (
        <div className="row">
          <label>
            Execution host
            <select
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
        <div className="row banner">
          <b>{j.id.slice(0, 8)}</b>
          {j.status} · {j.host} · {j.gpu == null ? "CPU" : "GPU " + j.gpu}
          {["running", "queued", "starting"].includes(j.status) && (
            <button onClick={() => control("cancel")}>Stop</button>
          )}
          {j.status === "running" && j.spec.operation === "train" && (
            <button onClick={() => control("pause")}>Pause</button>
          )}
          {j.status === "paused" && (
            <button onClick={() => doRun("train", j.id)}>Resume</button>
          )}
          {j.error && <em>{j.error}</em>}
        </div>
      )}
      {t.page === "Designer" && <Designer {...{ t, set, doRun }} />}
      {j?.spec.operation.startsWith("native-") && (
        <section>
          <h3>
            Native {j.spec.joint ? "joint" : j.spec.name} ·{" "}
            {j.spec.operation === "native-train" ? "training" : "inference"}
          </h3>
          {cuda && (
            <p>
              {cuda.model} · physical GPU {cuda.physical} → cuda:0 · PID{" "}
              {cuda.pid}
            </p>
          )}
          <p>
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
              <pre key={i}>{e.path || pretty(e)}</pre>
            ))}
          {reloadArgs && (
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
          {history}
        </>
      )}
      {t.page === "Datasets" && (
        <section>
          <h3>Dataset catalog</h3>
          <p>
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
              <code>{d.version.slice(0, 12)}</code>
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
            <pre>{t.yaml.split("training:")[1]?.split(/\n\S/)[0]}</pre>
            <div className="row">
              <select value={stage} onChange={(e) => S(e.target.value)}>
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
          {t.dataset && <p>Dataset · {t.dataset.slice(0, 12)}</p>}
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
          <Editor
            label="Examples · editable JSON array"
            value={t.samples}
            set={(samples: string) => set({ samples, step: 0 })}
          />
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
            <p>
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
              <h3>
                Predictions · {predictions.length} examples ·{" "}
                {predictions.filter((p: any) => p.generation_error).length}{" "}
                generation errors
              </h3>
              {input("sample", "Example index", true)}
              <p>{prediction?.reason}</p>
              <div className="row">
                {prediction?.trace?.map((v: any, i: number) => (
                  <button
                    key={i}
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
              <pre>{pretty(point || prediction)}</pre>
            </section>
          )}
        </>
      )}
      {t.page === "Experiments" && (
        <>
          <section>
            <h3>Final observations · filtered runs</h3>
            {t.widgets.map((w: any, i: number) => (
              <p key={i}>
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
              <div key={r.id} className="item">
                <code>{r.id}</code>
                <p>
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
            <pre>{pretty(inventory || init.devices)}</pre>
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
          <p>{t.exclude.length} exclusions · snapshot created on submission</p>
          {files.map((f) => (
            <label key={f}>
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
function App({ init }: any) {
  const initial = newTab(init.agents);
  const [w, W] = useState<any>(
    init.workspace || {
      tabs: [initial],
      active: initial.id,
      split: "",
      sizes: {},
    },
  );
  const [jobs, J] = useState<any[]>([]),
    [message, N] = useState(""),
    [connected, Connected] = useState(false),
    [logs, Logs] = useState("Events");
  const writer = useRef(Promise.resolve());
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
  const j = jobs.find((x) => x.id === t.run);
  const set = (diff: any) => W((v: any) => change(v, t.id, diff));
  const open = (x: any) =>
    W({ ...w, active: x.id, tabs: [...w.tabs, x], split: w.split ? t.id : "" });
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
      <Panel
        {...{
          t: tab,
          jobs,
          workspace: w,
          update: W,
          init,
          open,
          notify: N,
          set: (diff: any) => W((v: any) => change(v, tab.id, diff)),
        }}
      />
    </div>
  );
  const other = w.tabs.find((a: any) => a.id === w.split && a !== t);
  const [left, right] = w.tabs.filter((a: any) => a === other || a === t);
  const last = j?.events.at(-1);
  return (
    <>
      <header>
        <b>
          <i>◈</i> Embodied
        </b>{" "}
        <span>Agent Studio</span>
        <small>
          ● {connected ? "Connected" : "Reconnecting"} /{" "}
          {jobs.filter((x) => x.status === "running").length} running
        </small>
      </header>
      <main>
        <nav>
          <h4>Workspace</h4>
          {pages.map((p, i) => (
            <button
              key={p}
              className={p === t.page ? "active" : ""}
              onClick={() => set({ page: p })}
            >
              <span>{icons[i]}</span>
              {p}
            </button>
          ))}
          <h4>New agent tab</h4>
          {Object.keys(init.agents).map((name) => (
            <button key={name} onClick={() => open(newTab(init.agents, name))}>
              <span>＋</span>
              {name}
            </button>
          ))}
          <button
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
              <button
                key={a.id}
                className={a === t ? "selected" : ""}
                onClick={() =>
                  W({
                    ...w,
                    active: a.id,
                    split: a.id === w.split ? t.id : w.split,
                  })
                }
              >
                {a.name} · {a.page}
                {w.tabs.length > 1 && (
                  <span
                    onClick={(e) => {
                      e.stopPropagation();
                      const tabs = w.tabs.filter((v: any) => v !== a);
                      W({
                        ...w,
                        tabs,
                        active: t === a ? tabs[0].id : t.id,
                        split: "",
                      });
                    }}
                  >
                    {" "}
                    ×
                  </span>
                )}
              </button>
            ))}
            <button onClick={() => open({ ...t, id: uid() })}>＋</button>
            <button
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
            <div className="notice" onClick={() => N("")}>
              {message}　×
            </div>
          )}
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
                    onPointerDown={(e) => resize(e, "split")}
                  />
                  {pane(right)}
                </>
              )}
            </div>
            <div
              className="drag"
              onPointerDown={(e) => resize(e, "inspector")}
            />
            <aside style={{ width: w.sizes.inspector || 250 }}>
              <h4>Inspector</h4>
              {Object.entries({
                Agent: t.name,
                Mode: t.joint ? "Joint" : "Standalone",
                Host: j?.host || t.host,
                Device: j?.gpu != null ? "GPU " + j.gpu : t.device,
                PID: j?.pid,
                "GPU utilization":
                  j?.device_stats?.load != null
                    ? j.device_stats.load + "%"
                    : null,
                "Free GPU memory":
                  j?.device_stats?.free != null
                    ? j.device_stats.free + " MiB"
                    : null,
                Stage: last?.stage,
                Progress: last?.epoch
                  ? last.epoch + " / " + last.total
                  : undefined,
                Status: j?.status || "Draft",
                Snapshot: j?.snapshot,
                Checkpoint: t.checkpoint,
                Log: j?.log,
              }).map(
                ([k, v]) =>
                  v != null &&
                  v !== "" && (
                    <div key={k}>
                      <label>{k}</label>
                      <code>{String(v)}</code>
                    </div>
                  ),
              )}
              {last && <pre>{pretty(last)}</pre>}
            </aside>
          </div>
          <div
            className="drag horizontal"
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
            <pre>
              {logs === "Queue"
                ? jobs
                    .map((x) =>
                      [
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
