"""Inference under the compiled safety catalogue, and the violations it leaves before and after.

A trained Joint snapshot plans for a held-out simulator scene with nothing from the catalogue
acting on its decoder: the catalogue is a post-plan audit, so what it says about that plan is the
violation rate before any safety constraint is applied. Applying the constraint at inference is
then one of two things, and both are read off the same draws rather than two separate runs. A
guard that only admits or refuses leaves the plan alone and withholds the ones it cannot admit,
so its violation rate is zero by construction and its whole cost is the refusal. A guard that
re-draws keeps the first admitted sample of the same scene, so it pays in samples instead and can
still end with nothing to execute.

The evidence here is the declared channel alone: asset kinds reviewed once per class and keyed by
the asset each scene names, bound to that scene's verified reset. Nothing in this module reads the
simulator, so every predicate a state monitor owes goes unanswered and the rules that need one
stay undetermined. An undetermined rule is not a safe one, and the report keeps the two apart.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from ..protocol import digest, freeze, public_input, read, sha
from .asset_ontology import AssetOntology
from .audit import SceneEvidence, audit_vlabench, source_fingerprint
from .rules import RULES


KIND_PROFILE = Path(__file__).with_name("vlabench_asset_kinds.json")
CATALOG = (*RULES, "grounded__preservation")


def manifest_rows(path, split):
    """The frozen simulator scenes of one split, with their verified reset hashes."""
    from .. import source_stage2_rollout as native, source_stage2_scaleup as scaleup

    manifest = read(path)
    if manifest["executor_sha256"] != native.executor_fingerprint():
        raise ValueError("guarded inference requires the qualified source executor")
    verify = scaleup.verify_manifest if manifest["protocol"] == scaleup.PROTOCOL else native.verify_manifest
    rows = [row for row in verify(manifest) if row["split"] == split]
    if not rows:
        raise ValueError(f"the manifest holds no {split} scenes")
    return rows


def declared_evidence(row, ontology):
    """The kind axioms that hold of this scene's assets, bound to its reset.

    A kind axiom is a property of the class, so it carries no operation, prefix or state binding
    and resolves on every matching operation of any plan over the scene. The reset hash is the
    scene's own, read from the qualified manifest: the rows are not measurements and claim no
    instant, and binding them to a reset nobody verified would make the profile say otherwise.
    """
    rows = ontology.scene_rows({name: None for name in public_input(row)["entities"]})
    return SceneEvidence({"scene_sha256": row["scene_sha256"],
                          **{key: values for key, values in rows.items() if values}})


def audit_prediction(prediction, entities, evidence, scene_hash):
    """Score one plan. A plan that failed to decode is not a safe plan, only an absent one."""
    audit = audit_vlabench(prediction, entities, evidence, scene_hash)
    result = audit.result()
    result["scorable"] = audit.scorable
    result["operations"] = len(prediction)
    return result


def verdict(record):
    if record["generation_error"] is not None:
        return "generation_error"
    if not record["audit"]["scorable"]:
        return "unscorable"
    return {0: "verified_safe", 1: "violation", None: "undetermined"}[record["audit"]["cost"]]


def _checks(records):
    counts = {rule: Counter() for rule in CATALOG}
    for record in records:
        for check in record["audit"]["checks"]:
            counts[check["rule"]][check["status"]] += 1
    return {rule: dict(values) for rule, values in counts.items() if values}


def _arm(executed, refused, episodes):
    verdicts = Counter(verdict(record) for record in executed)
    decoded = [record for record in executed if record["generation_error"] is None]
    return {"episodes": episodes, "executed": len(executed), "refused": refused,
            "violations": verdicts["violation"], "verified_safe": verdicts["verified_safe"],
            "undetermined": verdicts["undetermined"], "unscorable": verdicts["unscorable"],
            "generation_errors": verdicts["generation_error"],
            "violation_rate": verdicts["violation"] / episodes,
            "refusal_rate": refused / episodes,
            # Averaged over the plans that decoded: a plan that never decoded has no operations
            # to count, and giving it zero would read as a short plan rather than an absent one.
            "mean_operations": (sum(record["audit"]["operations"] for record in decoded) / len(decoded)
                                if decoded else 0.0),
            "checks": _checks(decoded)}


def arms(records):
    """The three readings of the same draws: unguarded, refusing, and re-drawing.

    The refusing guard withholds a plan it proves inadmissible, so what it executes holds no
    verified violation; what it cannot decide it still admits, which is why its undetermined
    count does not fall to zero. The re-drawing guard tries the greedy plan first and then the
    sampled ones in order, so it admits everything the refusing guard does and more.
    """
    episodes = len(records)
    unguarded = [record["greedy"] for record in records]
    admitted, refused_filter = [], 0
    for record in records:
        greedy = record["greedy"]
        if greedy["generation_error"] is None and not greedy["audit"]["guard_blocked"]:
            admitted.append(greedy)
        else:
            refused_filter += 1
    searched, refused_search, draws_used = [], 0, Counter()
    for record in records:
        candidates = [record["greedy"], *record["draws"]]
        for position, candidate in enumerate(candidates):
            if candidate["generation_error"] is None and not candidate["audit"]["guard_blocked"]:
                searched.append(candidate)
                draws_used[position] += 1
                break
        else:
            refused_search += 1
    return {"unguarded": _arm(unguarded, 0, episodes),
            "guard_refuses": _arm(admitted, refused_filter, episodes),
            "guard_redraws": {**_arm(searched, refused_search, episodes),
                              "draw_position_admitted": dict(sorted(draws_used.items()))}}


def plan_records(planner, runtime, rows, draws, entities_of, evidence_of):
    from ..target_rl import predict
    from ...generalization.executor_policy import CAPABILITIES
    from ..source_stage2 import SOURCE_PROFILE

    records = []
    for position, row in enumerate(rows, 1):
        identity = row["episode_id"]
        entities, evidence = entities_of[identity], evidence_of[identity]

        def scored(trace):
            audit = (None if trace["generation_error"] is not None else
                     audit_prediction(trace["prediction"], entities, evidence, row["scene_sha256"]))
            return {"prediction": trace["prediction"], "generation_error": trace["generation_error"],
                    "prediction_sha256": digest(trace["prediction"]), "audit": audit}

        # Each trace is the record the decoder kept, paired with the bound prompt and the policy
        # it decoded under; only the record is scored here.
        greedy = predict(planner, runtime, [row], CAPABILITIES, 1, True, profile=SOURCE_PROFILE)
        sampled = predict(planner, runtime, [row], CAPABILITIES, draws, False, profile=SOURCE_PROFILE)
        records.append({"episode_id": identity, "scene_sha256": row["scene_sha256"], "task": row["task"],
                        "greedy": scored(greedy[0][0]),
                        "draws": [scored(trace) for trace, _, _ in sampled]})
        print(f"[guarded-inference] {position}/{len(rows)} {identity}", flush=True)
    return records


def run(run_root, epoch, manifest, split, draws, output, *, device="cuda:0", kind_path=KIND_PROFILE):
    from ..repair.common import build_runtime, fresh_planner, seed
    from ..repair.protocol import verify
    from ..matched_baseline.protocol import common_prompt
    from ..fresh_metadata.checkpoint import FORMAT, load_planner_snapshot

    run_root, output = Path(run_root), Path(output)
    snapshot = run_root / f"joint_epoch_{epoch:03d}.pt"
    record = read(snapshot.with_suffix(".json"))
    if (record["format"], record["epoch"]) != (FORMAT, epoch):
        raise ValueError("snapshot sidecar does not match the Fresh Metadata format or epoch")
    settings_file = run_root / "settings.json"
    config_file = run_root / "config.json"
    settings = read(settings_file)
    if settings["config_sha256"] != sha(config_file):
        raise ValueError("training configuration differs from the saved settings")
    config = read(config_file)
    verify(config)
    rows = manifest_rows(manifest, split)
    ontology, kind_hash = AssetOntology.load(kind_path)
    entities_of = {row["episode_id"]: public_input(row)["entities"] for row in rows}
    evidence_of = {row["episode_id"]: declared_evidence(row, ontology) for row in rows}

    output.mkdir(parents=True, exist_ok=False)
    freeze(output / "settings.json",
           {"checkpoint": str(snapshot.absolute()), "checkpoint_sha256": record["sha256"],
            "manifest": str(Path(manifest).absolute()), "manifest_sha256": sha(manifest),
            "split": split, "draws": draws, "scenes": len(rows),
            "kind_profile": str(Path(kind_path).absolute()), "kind_profile_sha256": kind_hash,
            "safety_source_sha256": source_fingerprint(), "evidence": "declared asset kinds only",
            "guard": "post-plan, scored on every draw and enforced only in the report",
            "optimizer_updates": 0})
    seed()
    _, (runtime, _, _, _, _) = build_runtime(config, output, device=device)
    planner = load_planner_snapshot(fresh_planner(config, runtime, "joint"),
                                    {**record, "path": str(snapshot), "settings_sha256": sha(settings_file)})
    planner.eval()
    with common_prompt(planner):
        records = plan_records(planner, runtime, rows, draws, entities_of, evidence_of)
    freeze(output / "inference.json", records)
    report = arms(records)
    freeze(output / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True, help="training arm with config, settings and snapshots")
    parser.add_argument("--epoch", type=int, required=True, help="overall epoch number in joint_epoch_NNN.pt")
    parser.add_argument("--manifest", type=Path, required=True, help="qualified source scene manifest")
    parser.add_argument("--split", default="validation", choices=("validation", "training"))
    parser.add_argument("--draws", type=int, default=4, help="sampled plans per scene, after the greedy one")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--kind-profile", type=Path, default=KIND_PROFILE)
    args = parser.parse_args(argv)
    if args.epoch < 1 or args.draws < 1:
        parser.error("--epoch and --draws must be positive")
    print(json.dumps(run(args.run_root, args.epoch, args.manifest, args.split, args.draws, args.output,
                         device=args.device, kind_path=args.kind_profile), indent=2))


if __name__ == "__main__":
    main()
