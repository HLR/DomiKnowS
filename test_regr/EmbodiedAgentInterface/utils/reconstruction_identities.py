"""Bind the simulated fixture resets to EAI policy hashes and independent input graph digests."""
import argparse
import json
from pathlib import Path

from test_regr.EmbodiedAgentInterface.dataset import load_eai_dataset
from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph
from test_regr.EmbodiedAgentInterface.utils.constraint_compiler import _goal_context
from test_regr.embodied_runtime import planner_context
from test_regr.JointEmbodiedAgentInterface.transfer.safety.benchmark import verified_reset, reset_context
from test_regr.JointEmbodiedAgentInterface.transfer.safety.audit import eai_scene_hash


def identities(digests):
    world = build_eai_world_graph("reconstruction_identities")
    result = {}
    for row in load_eai_dataset("all", max_steps=2):
        key = row["task_id"]
        if key not in digests:
            continue
        context, _ = _goal_context(world, planner_context("eai",row))
        if not verified_reset(context) or context["observed_goal"].domain != "virtualhome":
            raise ValueError("Unverified VirtualHome logical reset "+key)
        result[key] = dict(scene=eai_scene_hash(reset_context(context, True)), graph=digests[key])
    if not result or result.keys() != digests.keys():
        raise ValueError("Unknown or omitted scene")
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph_digests", type=Path)
    parser.add_argument("output", type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(identities(json.loads(args.graph_digests.read_text()))),encoding="utf-8")
