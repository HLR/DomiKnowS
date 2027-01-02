import test from "node:test";
import assert from "node:assert/strict";
import {timeline, witnessState} from "./lassoTrace.ts";
import {livenessResults} from "./livenessResults.ts";

test("liveness comparison joins by task and seed, retaining errors and excluding incomplete pairs",()=>{
  const task={domain:"eai",task:"open"};
  const job=(on,results)=>({
    spec:{args:["--checkpoint","joint.pt"],samples:[{tasks:[task],seeds:[42,43,44],
      liveness:on,replanning:on,constraints:true}]},
    events:results.map(([seed,outcome])=>({...task,kind:"episode",seed,outcome}))
  });
  const off=job(false,[[42,"error"],[43,"success"],[44,"failed"]]);
  const on=job(true,[[43,"failed"],[42,"success"]]);
  const result=livenessResults([off,on]);
  assert.equal(result.expected,3);
  assert.deepEqual(result.counts(result.matched),{n:2,on:1,off:1,wins:1,losses:1,errors:1,replans:0});
  assert.match(livenessResults([on,off,on]).error,/Duplicate/);
  const misplaced=job(true,[[42,"success"]]);
  misplaced.spec.samples[0].seeds=[43];
  assert.match(livenessResults([off,misplaced]).error,/unexpected/);
  on.spec.args[1]="different.pt";
  assert.match(livenessResults([off,on]).error,/match/);
});

test("lasso keeps all active branches when a witness has a shorter period", () => {
  const run = {lead:[-1,0],cycle:[0,0],phase:0};
  const word = {prefix:["init"],loop:["x"],accepting:[0]};
  const edges = [[-1,"init",0],[-1,"init",1],[0,"x",0],[1,"x",2],[2,"x",1]]
    .map(([source,symbol,target])=>({source,symbol,target}));
  const at = timeline(word,{accepted:true,start:-1,edges,witnesses:[run]});
  assert.deepEqual(at(0).active,[-1]);
  assert.deepEqual(at(1).active,[0,1]);
  assert.deepEqual(at(1000000).active,[0,2]);
  assert.equal(witnessState(run,1000000),0);
  assert.equal(witnessState(run,0),-1);
});

test("lasso preserves phase and keeps a dead branch empty", () => {
  const at = timeline({prefix:[],loop:["a","b"],accepting:[]},
    {start:-1,accepted:false,witnesses:[],edges:[{source:-1,symbol:"a",target:0}]});
  assert.deepEqual(at(1).active,[0]);
  assert.deepEqual(at(2).active,[]);
  assert.equal(at(501).symbol,"b");
  assert.equal(at(502).symbol,"a");
});
import {
  compare,
  change,
  closeTab,
  reopenTab,
  groupRuns,
  initialRunFilters,
  restoreRunFilters,
  restoreRunViews,
  selectRunView,
  runKey,
  instancePath,
  runActions,
  runDuration,
  runDetails,
  runFields,
  summarize,
} from "./logic.ts";

test("named views independently restore all criteria, sort and direction", () => {
  const filters = {
    source: "native27 · 8738",
    query: "train",
    status: "running",
    host: "gpu2",
    gpu: "GPU 0",
    from: "2026-12-01T10:00",
    through: "2026-12-02T10:00",
    min: "30",
    max: "3600",
    sort: "elapsed",
    direction: "asc",
  };
  const views = restoreRunViews(
    JSON.parse(
      JSON.stringify([
        { name: "Live", filters },
        { name: "History", filters: { status: "completed", sort: "started" } },
      ]),
    ),
  );
  const active = selectRunView(views, "Live");
  active.runFilters.host = "modified";
  assert.deepEqual(selectRunView(views, "Live").runFilters, filters);
  assert.deepEqual(selectRunView(views, "History").runFilters, {
    ...initialRunFilters,
    status: "completed",
    sort: "started",
  });
  assert.deepEqual(selectRunView(views, ""), {
    activeRunView: "",
    runFilters: initialRunFilters,
  });
  assert.equal(views.length, 2);
});

test("old workspaces and duplicate or malformed names load safely", () => {
  assert.deepEqual(restoreRunViews(undefined), []);
  const views = restoreRunViews([
    null,
    { name: " " },
    { name: " GPU " },
    { name: "gpu" },
  ]);
  assert.deepEqual(views, [{ name: "GPU", filters: initialRunFilters }]);
});

test("Running restores saved filters and order without dropping unavailable instances", () => {
  const saved = {
    source: "native27 · 8738",
    query: "evaluation",
    status: "completed",
    host: "gpu2",
    gpu: "GPU 0",
    from: "2026-12-27T12:00",
    through: "2026-12-27T20:00",
    min: "0",
    max: "24000",
    sort: "elapsed",
    direction: "asc",
  };
  assert.deepEqual(restoreRunFilters(JSON.parse(JSON.stringify(saved))), saved);
  assert.deepEqual(restoreRunFilters(undefined), initialRunFilters);
  assert.deepEqual(
    restoreRunFilters({
      host: "local",
      sort: "obsolete",
      direction: null,
      query: 42,
    }),
    { ...initialRunFilters, host: "local" },
  );
});

test("Running intersects host, status, physical GPU and search across instances", () => {
  const job = {
    id: "run",
    status: "completed",
    spec: { device: "auto" },
    gpu: 0,
    host: "gpu2",
    instance: "native",
  };
  const jobs = [
    job,
    { ...job, gpu: 1 },
    { ...job, gpu: null },
    { ...job, status: "failed" },
    { ...job, host: "gpu20" },
  ];
  const filters = { status: "completed", host: "gpu2", gpu: "GPU 0" };
  assert.deepEqual(groupRuns(jobs, "native", filters), [[], [job]]);
  assert.deepEqual(groupRuns(jobs, "absent", filters), [[], []]);
  assert.deepEqual(groupRuns(jobs, "", { gpu: "Unassigned" })[1], [jobs[2]]);
});

test("time bounds use actual start, include the through minute and exclude queue waits", () => {
  const minute = "2026-03-10T12:15";
  const start = Date.parse(minute) / 1000;
  const base = {
    status: "running",
    created: start - 100,
    spec: {},
    started: start,
  };
  const jobs = [
    base,
    { ...base, started: start + 59.9 },
    { ...base, started: start + 60 },
    { ...base, status: "queued", started: undefined, created: start },
  ];
  assert.deepEqual(
    groupRuns(jobs, "", { from: minute, through: minute })[0],
    jobs.slice(0, 2),
  );
  assert.deepEqual(
    groupRuns(jobs, "", { min: "60", max: "60" }, start + 60)[0],
    [base],
  );
  // Both 0.1s and 0s display as 00:00:00. Queue time is not elapsed time.
  assert.deepEqual(groupRuns(jobs, "", { max: "0" }, start + 60)[0], [
    jobs[1],
    jobs[2],
  ]);
  assert.deepEqual(groupRuns(jobs, "", { min: "61" }, start + 61)[0], [base]);
});

test("sort keys use natural ordering, fixed durations and missing values last", () => {
  const jobs = [
    {
      status: "failed",
      gpu: 10,
      host: "gpu2",
      started: 100,
      heartbeat: 102,
      spec: {},
    },
    {
      status: "completed",
      gpu: 2,
      host: "gpu10",
      started: 50,
      finished: 70,
      spec: {},
    },
    { status: "stale", host: "z", spec: {} },
  ];
  const sorted = (sort, direction = "asc") =>
    groupRuns(jobs, "", { sort, direction })[1].map((j) => jobs.indexOf(j));
  assert.deepEqual(sorted("gpu"), [1, 0, 2]);
  assert.deepEqual(sorted("gpu", "desc"), [0, 1, 2]);
  assert.deepEqual(sorted("host"), [0, 1, 2]);
  assert.deepEqual(sorted("status"), [1, 0, 2]);
  assert.deepEqual(sorted("started"), [1, 0, 2]);
  assert.deepEqual(sorted("started", "desc"), [0, 1, 2]);
  assert.deepEqual(sorted("elapsed"), [0, 1, 2]);
  assert.deepEqual(sorted("elapsed", "desc"), [1, 0, 2]);
});

test("the same run ID in two catalogs stays distinct and controls target its owner", () => {
  const local = { id: "abc", status: "running", spec: { operation: "train" } };
  const other = {
    ...local,
    instance: "GPU lab",
    port: 8738,
    counts: { rollout: 30 },
    events: [],
  };
  assert.notEqual(runKey(local), runKey(other));
  assert.equal(instancePath(other), "instance-runs/GPU%20lab/abc");
  assert.deepEqual(groupRuns([local, other], "8738"), [[other], []]);
  assert.equal(runDetails(other).progress, "30 rollouts");
  assert.equal(runActions(other).pause, true);
  assert.equal(runActions({ ...other, port: null }).stop, false);
  assert.equal(runActions({ ...other, status: "stale" }).stop, false);
});

test("duration excludes queue time and freezes for historical and paused jobs", () => {
  const job = { status: "queued", created: 1 };
  assert.equal(runDuration(job, 6), "00:00:05");
  Object.assign(job, { status: "running", started: 100, heartbeat: 110 });
  assert.equal(runDuration(job, 3761), "01:01:01");
  job.status = "paused";
  assert.equal(runDuration(job, 3761), "00:00:10");
  job.finished = 112;
  assert.equal(runDuration(job, 4000), "00:00:12");
  assert.equal(runDuration({ status: "failed", started: 12 }, 4000), "—");
});

test("run details use physical assignment and do not lose progress to later logs", () => {
  const job = {
    gpu: 0,
    spec: { operation: "train", device: "auto" },
    events: [
      { stage: "supervised", epoch: 1, total: 4 },
      { kind: "stage", stage: "dfa_loss", epoch: 1, total: 4 },
      { kind: "log" },
    ],
  };
  assert.deepEqual(runDetails(job), {
    device: "GPU 0",
    stage: "dfa_loss",
    progress: "1 / 4 epochs",
  });
  job.events = [
    { kind: "stage", stage: "reinforcement" },
    { kind: "optimizer", stage: "train-agent", step: 81 },
  ];
  assert.equal(runDetails(job).stage, "reinforcement");
  assert.equal(runDetails(job).progress, "81 steps");
  assert.equal(
    runDetails({
      spec: { operation: "native-evaluate" },
      events: [{ kind: "prediction" }, { kind: "prediction" }, { kind: "log" }],
    }).progress,
    "2 predictions",
  );
  assert.equal(runDetails({ ...job, gpu: null }).device, "Unassigned");
  assert.equal(
    runDetails({
      spec: { operation: "batch", samples: [{}, {}] },
      events: [{ kind: "prediction", sample: 0 }],
    }).progress,
    "1 / 2 samples",
  );
});

test("only resumable training offers pause and resume, stop covers active jobs", () => {
  const actions = (status, operation = "train", adapter = "builtin") =>
    runActions({ status, spec: { operation, adapter } });
  assert.deepEqual(actions("running"), {
    pause: true,
    resume: false,
    stop: true,
  });
  assert.deepEqual(actions("paused"), {
    pause: false,
    resume: true,
    stop: false,
  });
  for (const status of ["queued", "staging", "starting", "running"]) {
    assert.deepEqual(actions(status, "native-train"), {
      pause: false,
      resume: false,
      stop: true,
    });
  }
  assert.equal(actions("running", "train", "custom").pause, false);
  assert.deepEqual(actions("completed"), {
    pause: false,
    resume: false,
    stop: false,
  });
});

test("closing selects a neighbor and permits an empty workspace", () => {
  const tabs = ["a", "b", "c"].map((id) => ({ id }));
  const work = { tabs, active: "b", split: "", sizes: { logs: 160 } };
  const next = closeTab(work, "b");
  assert.equal(next.active, "c");
  const last = closeTab(next, "c");
  assert.equal(last.active, "a");
  const empty = closeTab(last, "a");
  assert.equal(empty.active, "");
  assert.deepEqual(empty.tabs, []);
  assert.deepEqual(
    empty.closed.map((x) => x.tab.id),
    ["a", "c", "b"],
  );
  assert.equal(work.tabs.length, 3);
});

test("reopening restores a saved draft in place, including the last tab", () => {
  const draft = {
    id: "a",
    page: "Training",
    yaml: "draft",
    run: "123",
    step: 4,
  };
  const work = { tabs: [draft, { id: "b" }], active: "a", split: "b" };
  const closed = JSON.parse(JSON.stringify(closeTab(work, "a")));
  const restored = reopenTab(closed, "a");
  assert.deepEqual(restored.tabs, work.tabs);
  assert.equal(restored.active, "a");
  assert.equal(reopenTab(restored, "a"), restored);
  const empty = closeTab(closed, "b");
  const next = reopenTab({ ...empty, running: true }, "a");
  assert.deepEqual(next.tabs, [draft]);
  assert.equal(next.running, false);
  assert.equal(next.closed[0].tab.id, "b");
});

test("only the ten most recently closed tabs are retained", () => {
  const tabs = Array.from({ length: 11 }, (_, i) => ({ id: String(i) }));
  const work = tabs.reduce((w, t) => closeTab(w, t.id), {
    tabs,
    active: "0",
    split: "",
  });
  assert.equal(work.closed.length, 10);
  assert.equal(work.closed[0].tab.id, "10");
  assert.equal(reopenTab(work, "0"), work);
});

test("Running groups jobs by status, newest first, and filters across both groups", () => {
  const jobs = [
    "failed",
    "queued",
    "completed",
    "staging",
    "running",
    "paused",
    "starting",
    "cancelled",
  ].map((status, created) => ({
    status,
    created,
    spec: { name: created < 2 ? "Cabinet" : "other" },
  }));
  const [active, history] = groupRuns(jobs, "");
  assert.deepEqual(
    active.map((j) => j.status),
    ["starting", "running", "staging", "queued"],
  );
  assert.deepEqual(
    history.map((j) => j.status),
    ["cancelled", "paused", "completed", "failed"],
  );
  assert.deepEqual(groupRuns(jobs, " CABINET "), [[jobs[1]], [jobs[0]]]);
});

test("run tabs preserve the submitted configuration and use editable input formats", () => {
  const spec = {
    yaml: "saved",
    args: ["--test"],
    samples: [{ x: 1 }],
    seeds: [3, 5],
    rates: [0.2],
  };
  const fields = runFields({ id: "job", spec });
  assert.equal(fields.run, "job");
  assert.equal(fields.yaml, "saved");
  assert.deepEqual(JSON.parse(fields.args), spec.args);
  assert.deepEqual(JSON.parse(fields.samples), spec.samples);
  assert.equal(fields.seeds, "3,5");
  assert.equal(fields.rates, "0.2");
});

test("closing an unrelated tab keeps both panes and ignores late updates", () => {
  const tabs = ["a", "b", "c"].map((id) => ({ id, link: true }));
  const work = { tabs, active: "a", split: "c" };
  const next = closeTab(work, "b");
  assert.equal(next.split, "c");
  assert.equal(next.active, "a");
  assert.equal(change(next, "b", { samples: "late" }), next);
  assert.equal(closeTab(work, "a").active, "c");
  assert.equal(closeTab(work, "a").split, "");
  assert.equal(closeTab(work, "c").active, "a");
  assert.equal(closeTab(work, "c").split, "");
});

test("missing safety evidence is not a pass", () => {
  const jobs = [
    {
      id: "one",
      events: [
        { kind: "checkpoint", file: "a", reward: 9 },
        { kind: "checkpoint", file: "b", reward: 5, cost: 0 },
        { kind: "checkpoint", file: "c", reward: 7, cost: 3 },
      ],
    },
  ];
  const rows = compare(jobs, {
    weights: { reward: 1 },
    min: {},
    max: { cost: 0 },
  });
  assert.equal(rows[0].id, "one/b");
  assert.equal(rows[0].pareto, true);
  assert.equal(rows.filter((x) => !x.reason).length, 1);
});
test("links share input but preserve the selected model", () => {
  const w = {
    tabs: [
      { id: "a", link: true },
      { id: "b", link: true, checkpoint: "original" },
      { id: "c" },
    ],
  };
  const next = change(w, "a", { samples: "new", checkpoint: "different" });
  assert.equal(next.tabs[1].samples, "new");
  assert.equal(next.tabs[1].checkpoint, "original");
  assert.equal(next.tabs[2].samples, undefined);
});
test("exclude missing and incomplete runs", () => {
  const jobs = ["completed", "failed", "queued"].map((status) => ({
    status,
    events: [{ loss: 5 }],
  }));
  assert.match(summarize(jobs, "loss"), /^1 runs/);
  assert.equal(summarize(jobs, "score"), "No observations");
});

import { evaluationArgs } from "./logic.ts";
test("native evaluation resolves a relative checkpoint on its training host", () => {
  const j = {
    status: "completed",
    log: "/remote/task/log",
    spec: {
      operation: "native-train",
      name: "eai",
      args: ["--model", "eai.pt", "--limit", "5"],
    },
  };
  assert.deepEqual(evaluationArgs(j), [
    "--model",
    "/remote/task/eai.pt",
    "--limit",
    "5",
  ]);
  assert.equal(evaluationArgs({ ...j, status: "failed" }), null);
  const visual = {
    ...j,
    spec: {
      operation: "native-train",
      name: "vlabench",
      args: [
        "--output",
        "run",
        "--planning-dir",
        "/train",
        "--sft-epochs",
        "1",
      ],
    },
  };
  assert.deepEqual(evaluationArgs(visual), [
    "--planning-dir",
    "/train",
    "--split",
    "validation",
    "--resume-adapter",
    "/remote/task/run/planner_stage1",
  ]);
});
test("joint native reload keeps both vocabulary and vision configuration", () => {
  const j = {
    status: "completed",
    log: "/tmp/log",
    events: [
      { kind: "native_checkpoint", path: "/tmp/joint_stage1_epoch_000.pt" },
    ],
    spec: {
      operation: "native-train",
      joint: true,
      args: [
        "--ce-dfa-only",
        "--eai-limit",
        "10",
        "--vision-model",
        "/siglip",
        "--stage1-epochs",
        "1",
      ],
    },
  };
  assert.deepEqual(evaluationArgs(j), [
    "--eai-limit",
    "10",
    "--vision-model",
    "/siglip",
    "--both-domains",
    "--checkpoint",
    "/tmp/joint_stage1_epoch_000.pt",
  ]);
});

test("linked tabs do not receive references to private temporary types",()=>{
 const w={tabs:[{id:"a",link:true,temporary:{MedicineCabinet:"Cabinet"}},{id:"b",link:true,samples:"old"}]};
 const next=change(w,"a",{samples:"scene with temporary types"});
 assert.equal(next.tabs[1].samples,"old");
});
