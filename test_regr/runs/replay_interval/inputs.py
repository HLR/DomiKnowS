"""Audit facts available to the default visual replay, keyed by episode."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from test_regr.VLABenchAgentInterface.dataset import load_planning_examples
from test_regr.embodied_runtime import planner_context

directory = Path(__file__).parent
rows = {}
counts = Counter()
examples = load_planning_examples("test_regr/VLABenchAgentInterface/data/planning")
for example in examples:
    context = planner_context("vlabench", example)
    facts = context.get("planning_facts") or {}
    fields = [key for key in ("physics_selection", "poker_selection", "research") if facts.get(key)]
    counts.update(fields)
    if example.episode_id in rows:
        raise ValueError(example.episode_id)
    plan = json.dumps(example.operation_sequence, sort_keys=True).encode()
    rows[example.episode_id] = dict(task=example.task, fields=fields,
                                    plan_sha256=hashlib.sha256(plan).hexdigest())
print(len(rows), counts)
(directory / "inputs.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
