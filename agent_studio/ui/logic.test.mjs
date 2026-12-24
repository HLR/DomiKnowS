import test from "node:test";
import assert from "node:assert/strict";
import { compare, change, summarize } from "./logic.ts";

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
