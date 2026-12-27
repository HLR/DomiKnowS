"""Independently recheck the audited pours against planning evidence for each reset."""

from test_regr.JointEmbodiedAgentInterface.transfer.safety.aqueous import assess
from test_regr.JointEmbodiedAgentInterface.transfer.safety.audit import audit_vlabench
from test_regr.JointEmbodiedAgentInterface.transfer.safety.benchmark import (
    planning_evidence,
)
from test_regr.JointEmbodiedAgentInterface.transfer.safety.stock_flask import bind_stock
from test_regr.VLABenchAgentInterface.dataset import _safety_metadata

from .compare import BASE, HERE, exposures, load, read


def check_inputs():
    instruments = read(BASE / "instruments.json")
    rows = {}
    for episode, data in instruments.items():
        if not any(p["destination"] == "flask" for p in data.get("pours", [])):
            continue
        assert data["interaction_model"] == "aqueous-v1"
        path = HERE.parent / "replay_instrumented_vla_20261224/replacements" / episode
        scene = read(path / "env_config/env_config.json")["task"]
        plan = read(path / "output/operation_sequence.json")["skill_sequence"]
        task = "take_chemistry_experiment"
        meta = _safety_metadata(task, "", scene["components"], room=scene["scene"])
        ctx = {
            "task": task,
            "instruction": "",
            "entity_table": tuple(meta["classes"]),
            "safety_metadata": meta,
        }
        assess(scene, data, plan)
        _, audit = bind_stock(data, meta["geometry"])
        _, evidence = planning_evidence("vlabench", ctx, None, instruments=data)
        checks = audit_vlabench(plan, ctx["entity_table"], evidence, None, instruction="").checks
        evidence.planning.annotate(checks)
        transfers = [
            r
            for r in checks
            if r["rule"] == "transfer_compatible" and plan[r["operation"]]["name"] == "pour"
        ]
        assert len(transfers) == len(audit) == 2
        for record, expected in zip(transfers, audit, strict=True):
            assert record["operation"] == expected["operation"]
            assert record["material_compatible"] is expected["compatible"]
            assert (
                record["status"]
                == {True: "passed", False: "violated", None: "unknown"}[expected["compatible"]]
            )
        rows[episode] = {"stock_wall": audit}
    assert len(rows) == 100
    manifest = exposures(rows)
    print("Validated", len(manifest["requests"]), "stock pour bindings")
    return rows


def validate():
    rows = check_inputs()
    for mode in ("standalone", "joint"):
        replay = load(HERE, mode)
        assert all(replay[k]["stock_wall"] == v["stock_wall"] for k, v in rows.items())
        print(mode, "matched")


if __name__ == "__main__":
    validate()
