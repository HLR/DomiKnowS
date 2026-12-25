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

export function change(work: any, id: string, diff: any) {
  const active = work.tabs.find((t: any) => t.id === id);
  return {
    ...work,
    tabs: work.tabs.map((t: any) =>
      t.id === id
        ? { ...t, ...diff }
        : t.link && active.link && diff.samples !== undefined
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
