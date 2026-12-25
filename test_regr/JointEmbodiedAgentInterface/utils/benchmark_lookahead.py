"""Paired HMM-only greedy generation under standalone and joint episode policies."""

import argparse
from pathlib import Path

from test_regr.embodied_runtime import build_agent

from .framework_replay import (
    build_constraint_runtime,
    joint,
    load_eai_dataset,
    load_planning_examples,
    settings,
)


def prepare(mode, domain, limit=None):
    runtime = None
    if mode == "joint" or domain == "eai":
        steps = max(r["reference_steps"] for r in load_eai_dataset("all", max_steps=2))
        rows = load_eai_dataset("all", max_steps=steps)
        runtime = (
            joint(rows, steps)
            if mode == "joint"
            else settings.build_no_training_dfa(argparse.Namespace(max_steps=steps), rows)
        )
    agent = build_agent(domain, runtime or build_constraint_runtime(), profile="benchmark-compatible")
    if domain == "vlabench":
        data = Path(__file__).resolve().parents[2] / "VLABenchAgentInterface" / "data"
        train = load_planning_examples(data / "planning_train")
        rows = load_planning_examples(data / "planning", limit=limit)
        assert not {x.episode_id for x in train}.intersection(x.episode_id for x in rows)
    else:
        train = None
    print("loaded", mode, domain, len(rows), flush=True)
    return agent, rows, train


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["standalone", "joint"])
    parser.add_argument("domain", choices=["eai", "vlabench"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    inputs = prepare(args.mode, args.domain, args.limit)
    from .lookahead_experiment import run

    run(args, *inputs)
