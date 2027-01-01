export function compare(jobs: any[], rule: any) {
  const rows = jobs.flatMap((j) =>
    j.events
      .filter((e: any) => e.kind === "checkpoint")
      .map((e: any) => {
        const missing = [
          ...Object.keys(rule.min),
          ...Object.keys(rule.max),
          ...Object.keys(rule.weights),
        ].filter((k) => !Number.isFinite(e[k]));
        const fail = [
          ...Object.keys(rule.min).filter((k) => e[k] < rule.min[k]),
          ...Object.keys(rule.max).filter((k) => e[k] > rule.max[k]),
        ];
        const score = Object.keys(rule.weights).reduce(
          (a, k) => a + rule.weights[k] * e[k],
          0,
        );
        return {
          id: j.id + "/" + e.file,
          e,
          score,
          reason: missing.length
            ? "Unverified " + missing.join()
            : fail.length
              ? "Excluded " + fail.join()
              : "",
        };
      }),
  );
  const eligible = rows.filter((r) => !r.reason);
  for (const r of eligible)
    r.pareto = !eligible.some(
      (q) =>
        Object.entries<number>(rule.weights).every(
          ([k, w]) => w * (q.e[k] - r.e[k]) >= 0,
        ) && q.score > r.score,
    );
  return rows.sort(
    (a, b) => Number(!!a.reason) - Number(!!b.reason) || b.score - a.score,
  );
}

export function closeTab(work: any, id: string) {
  const index = work.tabs.findIndex((tab: any) => tab.id === id);
  if (index < 0) return work;
  const tabs = work.tabs.filter((tab: any) => tab.id !== id);
  const active =
    work.active === id
      ? work.split || tabs[index]?.id || tabs[index - 1]?.id || ""
      : work.active;
  const split = id === work.active || id === work.split ? "" : work.split;
  const closed = [{ tab: work.tabs[index], index }, ...(work.closed || [])];
  return { ...work, tabs, active, split, closed: closed.slice(0, 10) };
}

export function reopenTab(work: any, id: string) {
  const entry = work.closed?.find((x: any) => x.tab.id === id);
  if (!entry) return work;
  const tabs = [...work.tabs];
  tabs.splice(entry.index, 0, entry.tab);
  return {
    ...work,
    tabs,
    active: id,
    split: work.split ? work.active : "",
    running: false,
    closed: work.closed.filter((x: any) => x !== entry),
  };
}

export function runFields(job: any) {
  return {
    ...job.spec,
    samples: JSON.stringify(job.spec.samples ?? [], null, 2),
    args: JSON.stringify(job.spec.args ?? [], null, 2),
    seeds: (job.spec.seeds ?? []).join(),
    rates: (job.spec.rates ?? []).join(),
    run: job.id,
    step: 0,
    sample: 0,
  };
}

const activeStatuses = ["queued", "staging", "starting", "running"];

export function runKey(job: any, id = job.id) {
  return JSON.stringify([job.instance ?? "", id]);
}

export function instancePath(job: any) {
  return "instance-runs/" + encodeURIComponent(job.instance) + "/" + job.id;
}

export function runActions(job: any) {
  if (job.instance && !job.port)
    return { pause: false, resume: false, stop: false };
  const training =
    job.spec.operation === "train" &&
    (job.spec.adapter ?? "builtin") === "builtin";
  return {
    pause: training && job.status === "running",
    resume: training && job.status === "paused",
    stop: activeStatuses.includes(job.status),
  };
}

function durationSeconds(job: any, now: number) {
  const start = job.started ?? job.created;
  const end = activeStatuses.includes(job.status)
    ? now
    : (job.finished ?? job.heartbeat);
  if (!Number.isFinite(start) || !Number.isFinite(end) || end < start)
    return null;
  return Math.floor(end - start);
}

export function runDuration(job: any, now: number) {
  const seconds = durationSeconds(job, now);
  if (seconds == null) return "—";
  return [
    Math.floor(seconds / 3600),
    Math.floor(seconds / 60) % 60,
    seconds % 60,
  ]
    .map((n) => String(n).padStart(2, "0"))
    .join(":");
}

export function runDevice(job: any) {
  return job.gpu != null
    ? "GPU " + job.gpu
    : job.spec.device === "cpu"
      ? "CPU"
      : "Unassigned";
}

export function runDetails(job: any) {
  const { events, spec } = job;
  const latest = (test: (e: any) => boolean) => events.findLast(test);
  const epoch = latest((e) => Number.isFinite(e.epoch) && e.total > 0);
  const step = latest(
    (e) => e.kind === "optimizer" || e.kind === "native_summary",
  );
  const prediction = latest(
    (e) => e.kind === "prediction" && Number.isInteger(e.sample),
  );
  const reference = latest((e) => e.kind === "reference");
  const stage =
    latest((e) => e.stage && !["optimizer", "native_summary"].includes(e.kind))
      ?.stage ??
    step?.stage ??
    (job.status === "queued" ? "Waiting" : spec.operation);
  let progress = "—";
  if (epoch) progress = `${epoch.epoch} / ${epoch.total} epochs`;
  else if (prediction && ["plan", "batch"].includes(spec.operation))
    progress = `${prediction.sample + 1} / ${job.samplesCount ?? spec.samples.length} samples`;
  else if (reference) progress = `${reference.index + 1} references`;
  else if (job.counts?.rollout) progress = `${job.counts.rollout} rollouts`;
  else if (
    spec.operation === "native-evaluate" &&
    events.some((e: any) => e.kind === "prediction")
  )
    progress = `${job.counts?.prediction ?? events.filter((e: any) => e.kind === "prediction").length} predictions`;
  else if (step && (step.optimizer_steps ?? step.step) > 0)
    progress = `${step.optimizer_steps ?? step.step} steps`;
  else if (job.status === "completed") progress = "Complete";
  return { stage, progress, device: runDevice(job) };
}

export const initialRunFilters = {
  source: "",
  query: "",
  status: "",
  host: "",
  gpu: "",
  from: "",
  through: "",
  min: "",
  max: "",
  sort: "created",
  direction: "desc",
};

export function restoreRunFilters(saved: unknown) {
  const filters = { ...initialRunFilters };
  if (!saved || typeof saved !== "object") return filters;
  for (const key of Object.keys(filters) as (keyof typeof filters)[]) {
    const value = (saved as Record<string, unknown>)[key];
    if (typeof value === "string") filters[key] = value;
  }
  if (
    !["created", "status", "host", "gpu", "started", "elapsed"].includes(
      filters.sort,
    )
  )
    filters.sort = initialRunFilters.sort;
  if (!["asc", "desc"].includes(filters.direction))
    filters.direction = initialRunFilters.direction;
  return filters;
}

export type RunView = { name: string; filters: typeof initialRunFilters };
export type RunViewState = {
  runViews: RunView[];
  activeRunView: string;
  runFilters: typeof initialRunFilters;
};

export function restoreRunViews(saved: unknown): RunView[] {
  if (!Array.isArray(saved)) return [];
  const views: RunView[] = [];
  for (const item of saved) {
    const name = typeof item?.name === "string" ? item.name.trim() : "";
    if (!name || views.some((v) => v.name.toLowerCase() === name.toLowerCase()))
      continue;
    views.push({ name, filters: restoreRunFilters(item.filters) });
  }
  return views;
}

export function selectRunView(views: RunView[], name: string) {
  const view = views.find((v) => v.name === name);
  return {
    activeRunView: view?.name ?? "",
    runFilters: { ...(view?.filters ?? initialRunFilters) },
  };
}

const natural = new Intl.Collator(undefined, {
  numeric: true,
  sensitivity: "base",
});

export function groupRuns(
  jobs: any[],
  query: string,
  filters: Partial<typeof initialRunFilters> = {},
  now = Date.now() / 1000,
) {
  const f = { ...initialRunFilters, ...filters };
  const from = f.from ? Date.parse(f.from) / 1000 : -Infinity;
  const until = f.through ? Date.parse(f.through) / 1000 + 60 : Infinity;
  const current: any[] = [],
    history: any[] = [];
  const term = query.trim().toLowerCase();
  for (const job of jobs) {
    if (f.status && job.status !== f.status) continue;
    if (f.host && job.host !== f.host) continue;
    if (f.gpu && runDevice(job) !== f.gpu) continue;
    if (
      (f.from || f.through) &&
      (!Number.isFinite(job.started) ||
        job.started < from ||
        job.started >= until)
    )
      continue;
    if (f.min || f.max) {
      const elapsed = job.started == null ? null : durationSeconds(job, now);
      if (
        elapsed == null ||
        (f.min && elapsed < Number(f.min)) ||
        (f.max && elapsed > Number(f.max))
      )
        continue;
    }
    const fields = [
      job.instance ?? "local",
      job.port,
      job.pid,
      job.lastStatus,
      job.id,
      job.batch,
      job.host,
      job.status,
      job.spec.operation,
      job.spec.name,
    ];
    if (term && !fields.join(" ").toLowerCase().includes(term)) continue;
    const live = activeStatuses.includes(job.status);
    (live ? current : history).push(job);
  }
  function value(job: any) {
    if (f.sort === "elapsed")
      return job.started == null ? null : durationSeconds(job, now);
    if (f.sort === "gpu")
      return runDevice(job) === "Unassigned" ? null : runDevice(job);
    return job[f.sort];
  }
  function compareJobs(a: any, b: any) {
    const x = value(a),
      y = value(b);
    if ((x == null) !== (y == null)) return x == null ? 1 : -1;
    const order = typeof x === "number" ? x - y : natural.compare(x, y);
    return (
      order * (f.direction === "asc" ? 1 : -1) ||
      (b.created || 0) - (a.created || 0)
    );
  }
  return [current.sort(compareJobs), history.sort(compareJobs)];
}

export function change(work: any, id: string, diff: any) {
  const active = work.tabs.find((t: any) => t.id === id);
  if (!active) return work;
  return {
    ...work,
    tabs: work.tabs.map((t: any) =>
      t.id === id
        ? { ...t, ...diff }
        : t.link && active.link && diff.samples !== undefined && !Object.keys(active.temporary ?? {}).length
          ? { ...t, samples: diff.samples }
          : t,
    ),
  };
}

export function summarize(jobs: any[], key: string) {
  const values = jobs
    .filter((j) => j.status === "completed")
    .map(
      (j) => j.events.filter((e: any) => Number.isFinite(e[key])).at(-1)?.[key],
    )
    .filter(Number.isFinite);
  if (!values.length) return "No observations";
  const mean = values.reduce((a, b) => a + b) / values.length;
  const sd = Math.sqrt(
    values.reduce((a, b) => a + (b - mean) ** 2, 0) / values.length,
  );
  return (
    values.length +
    " runs · mean " +
    mean.toPrecision(4) +
    " · SD " +
    sd.toPrecision(3)
  );
}

/** Recreate the native CLI schema using the artifact directory on its original host. */
export function evaluationArgs(j: any) {
  if (j.status !== "completed" || j.spec.operation !== "native-train" || !j.log)
    return null;
  const args: string[] = j.spec.args;
  const value = (k: string) =>
    args.includes(k) ? args[args.indexOf(k) + 1] : null;
  const root = j.log.slice(
    0,
    Math.max(j.log.lastIndexOf("/"), j.log.lastIndexOf("\\")) + 1,
  );
  const absolute = (p: string) =>
    /^(\/|[A-Za-z]:[\\/])/.test(p) ? p : root + p;
  const output = value("--output");
  const shared = [
    "--device",
    "--planner-model",
    "--seed",
    "--max-entities",
    "--max-operations",
    "--planner-decoder-hidden-dim",
  ];
  const flags = args.filter((a) =>
    ["--load-in-4bit", "--no-load-in-4bit"].includes(a),
  );
  if (j.spec.joint) {
    const checkpoint = j.events
      .filter(
        (e: any) =>
          e.kind === "native_checkpoint" &&
          e.path?.includes("joint_stage1_epoch_"),
      )
      .at(-1)?.path;
    if (!checkpoint) return null;
    shared.push(
      "--eai-limit",
      "--eai-data-path",
      "--eai-max-steps",
      "--eai-dataset",
      "--eai-split",
      "--vision-model",
      "--vlabench-planning-dir",
      "--control-source",
      "--vlabench-limit",
      "--knowledge",
      "--observation-mode",
      "--validation-limit",
      "--hidden-dim",
      "--max-views",
      "--action-horizon",
    );
    flags.push("--both-domains", "--checkpoint", checkpoint);
  } else if (j.spec.name === "vlabench") {
    if (!output) return null;
    flags.push(
      "--planning-dir",
      value("--planning-dir") || "",
      "--split",
      "validation",
      "--resume-adapter",
      absolute(output) + "/planner_stage1",
    );
    shared.push("--limit");
  } else {
    const model = value("--model");
    if (!model) return null;
    return args.map((a, i) => (args[i - 1] === "--model" ? absolute(a) : a));
  }
  return [...shared.flatMap((k) => (value(k) ? [k, value(k)] : [])), ...flags];
}
