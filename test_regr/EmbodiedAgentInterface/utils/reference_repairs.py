"""Versioned reference edits for exact BEHAVIOR releases. Never used by a verifier."""
import json
from pathlib import Path

from domiknows.embodiedAgent.instruments import reset_digest


def repair_references(rows):
    from ..dataset import parse_action_trajectory, trajectory_action_object_tokens
    from ..observed_reward import _scene_observations

    root = Path(__file__).resolve().parents[1] / "scenes"
    edits = json.loads((root / "reference_repairs.json").read_text(encoding="utf8"))
    scenes = _scene_observations()
    result = []
    for row in rows:
        key = row.get("task_id")
        if key not in edits:
            result.append(row)
            continue
        patch = edits[key]
        goal = row["tl_goal"]
        tokens = [t for pair in trajectory_action_object_tokens(row) for t in pair]
        if (row.get("scene_key") != key or reset_digest(scenes[key]) != patch["scene_sha256"]
                or reset_digest([goal, tokens]) != patch["reference_sha256"]):
            raise ValueError(f"Unmatched BEHAVIOR reference or reset for {key}")
        if "remove" in patch:
            # Two translation discrepancies verified against the upstream
            # target states at 531c62f, independently of demonstrated actions.
            clauses = goal.split(" and ")
            clauses.remove(patch["remove"])
            goal = " and ".join(clauses)
        steps = parse_action_trajectory(row["action_trajectory"])
        replacements = {int(i): values for i, values in patch["ops"].items()}
        if len(steps)*2 != len(tokens) or not replacements.keys() <= set(range(len(steps)+1)):
            raise ValueError(f"Invalid operation edit for {key}")
        corrected = []
        for i in range(len(steps)+1):
            if i in replacements:
                for operation in replacements[i]:
                    action, entity = operation.split()
                    corrected.append({"action": action.upper(), "object": entity})
            elif i < len(steps):
                corrected.append(steps[i])
        result.append(dict(row, tl_goal=goal, action_trajectory=corrected))
    return result
