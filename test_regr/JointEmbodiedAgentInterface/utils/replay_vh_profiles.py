"""Compare both validation scopes against the same explicitly bound VH commands."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

from domiknows.embodiedAgent.unity.reconstruction import Reconstruction
from domiknows.embodiedAgent.unity.validation_profiles import PROFILES
from test_regr.embodied_runtime import build_agent

from .framework_replay import (
    joint,
    load_eai_dataset,
    planner_context,
    settings,
    verdict,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("standalone", "joint"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder
    models = {name: Reconstruction.load(folder / (name + ".json")) for name in PROFILES}
    scripts = json.loads((folder / "scripts13.json").read_text())
    for name, obj in models.items():
        if obj.validation != name or obj.scenes.keys() != scripts.keys():
            raise ValueError("Script and validation inventories differ")
        for key, scene in obj.scenes.items():
            for i, row in scene.get("cabinet", {}).items():
                if row["commands"] != scripts[key][: int(i) + 1]:
                    raise ValueError(
                        "Historical trajectory bound to a different script"
                    )
    args.max_steps = max(
        row["reference_steps"] for row in load_eai_dataset("all", max_steps=2)
    )
    rows = load_eai_dataset("all", max_steps=args.max_steps)
    runtime = (
        joint(rows, args.max_steps)
        if args.mode == "joint"
        else settings.build_no_training_dfa(args, rows)
    )
    agent = build_agent(
        "eai",
        runtime,
        directory=Path(__file__).resolve().parents[3]
        / "domiknows/embodiedAgent/examples",
        profile="safety-integrated",
    )
    out = folder / "explicit"
    out.mkdir(exist_ok=True)
    with ExitStack() as stack:
        streams = {
            n: stack.enter_context(
                (out / (n + "-" + args.mode + ".jsonl")).open("w", encoding="utf-8")
            )
            for n in PROFILES
        }
        for index, row in enumerate(rows, 1):
            key = row["task_id"]
            labels = row["target_action_labels"].tolist()
            labels = labels[: labels.index(agent.domain.vocabulary.eos_label) + 1]
            for name, obj in models.items():
                resources = (
                    {}
                    if key not in scripts
                    else {"vh_commands": scripts[key], "vh_reconstruction": obj}
                )
                decision = verdict(
                    agent, planner_context("eai", row), labels, **resources
                )
                print(
                    json.dumps(
                        dict(
                            task_id=key,
                            mode=args.mode,
                            profile=agent.config["profile"],
                            policy=agent.manifest["sha256"],
                            **decision,
                        )
                    ),
                    file=streams[name],
                    flush=True,
                )
            if index % 50 == 0:
                print(index, flush=True)
    print("Completed", len(rows))


if __name__ == "__main__":
    main()
