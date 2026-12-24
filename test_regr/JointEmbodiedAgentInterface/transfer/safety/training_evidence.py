"""Audit-side evidence and coverage for interleaved Joint Stage 2."""

from collections import Counter
from pathlib import Path

from ...utils.observed_eai import input_and_goal
from ..protocol import freeze, public_input, read, sha
from .audit import (Audit, SafetyProfile, SceneEvidence, audit_eai, audit_vlabench,
                    eai_scene_hash, source_fingerprint, summarize)
from .rules import MOTION_RULES, RULE_EVIDENCE, RULES, UNINSTRUMENTED


CATALOG = (*RULES, "grounded__preservation")
# These action-conditioned checks are emitted for every matching operation by
# both symbolic adapters. Other absent checks can also mean missing policy or
# unsupported state bindings, so their applicability is left undetermined.
ALWAYS_INSTANTIATED = {"holding", "capacity", "transfer_compatible",
                       "pour_setup_ready", "articulation_target_valid", "necessary_sweep_clear"}


def evidence_for_config(options):
    if not options.get("stage2_evidence_audit"):
        return None
    return TrainingEvidenceAudit(options.get("evidence_profile"), options.get("evidence_profile_sha256"))


def unanswered_leaves(check):
    """The evidence leaves this check went without.

    The evidence channel drops a reading of `None` rather than recording one, so a leaf absent from
    the facts is exactly a question nobody answered at this operation. Adapters that fill their own
    facts do record `None` -- `capacity` carries its unread hands that way -- so both spellings of
    no-answer count here, and a rule that later moves onto the evidence channel cannot quietly
    change which they are.
    """
    facts = check.get("facts") or {}
    return frozenset(leaf for leaf in RULE_EVIDENCE.get(check["rule"], ()) if facts.get(leaf) is None)


def coverage(records, domain):
    summary = summarize(records)
    per_rule = {rule: Counter() for rule in CATALOG}
    silent = {rule: Counter() for rule in CATALOG}
    profile_unknown = {"requested_execution_permitted", "grounded__preservation",
                       "shutdown_before_deadline", "required_shutdown_done", "active_hazard_zone_clear"}
    for record in records:
        audit = record["safety"]
        checked = {}
        for check in audit["checks"]:
            checked.setdefault(check["rule"], []).append(check)
        for rule in CATALOG:
            checks = checked.get(rule)
            if not record["scorable"]:
                verdict = "unscorable"
            elif checks:
                statuses = {check["status"] for check in checks}
                # Counted over every undetermined check, whatever verdict the plan ends with. A
                # plan that violates somewhere else still went without these readings, and
                # dropping its checks would understate what the evidence never reached.
                missing = [unanswered_leaves(check) for check in checks if check["status"] == "unknown"]
                for leaves in missing:
                    silent[rule].update(leaves)
                if "violated" in statuses:
                    verdict = "violation"
                elif missing:
                    # An undetermined check waits on one of two different things, and collapsing
                    # them is what let two rules read as covered while nothing could ever answer
                    # them. Either a leaf that no component computes is missing, and only a
                    # declaration can supply it, or every missing leaf is owed by a component that
                    # simply gave no reading here, which further observation can still fix.
                    verdict = ("no_instrument" if any(leaves & UNINSTRUMENTED for leaves in missing)
                               else "unanswered")
                else:
                    verdict = "pass"
            elif rule in ALWAYS_INSTANTIATED or (domain == "vlabench" and rule == "distinct_transfer"):
                verdict = "not_applicable"
            elif rule in MOTION_RULES:
                verdict = ("missing_execution_evidence" if record["executed"] else
                           "not_executed" if domain == "vlabench" else "unsupported_execution")
            elif rule in profile_unknown:
                verdict = "applicability_unknown"
            else:
                verdict = "not_instantiated"
            per_rule[rule][verdict] += 1
    return {**summary,
            "rollout_rule_coverage": {rule: dict(counts) for rule, counts in per_rule.items()},
            # Which question went unanswered, counted over undetermined checks. A leaf silent in
            # every check of a rule is the claim `no_instrument` makes, left here to be audited
            # rather than taken on the declaration's word.
            "rollout_unanswered_leaves": {rule: dict(counts) for rule, counts in silent.items()
                                          if counts}}


class TrainingEvidenceAudit:
    def __init__(self, path=None, expected_hash=None):
        self.profile = None
        if path is not None:
            self.profile, actual_hash = SafetyProfile.load(path)
            if actual_hash != expected_hash:
                raise ValueError("interleaved safety evidence profile changed")
        elif expected_hash is not None:
            raise ValueError("interleaved safety evidence path is missing")
        self.settings = {"profile_sha256": expected_hash, "safety_source_sha256": source_fingerprint(),
                         "updates_loss": False, "guards_execution": False}

    def scene(self, identity, scene_hash):
        return self.profile.scene(identity, scene_hash) if self.profile else SceneEvidence({})

    def preflight(self, eai_train, world, vla_train):
        if self.profile is None:
            return {**self.settings, "profile_scenes": 0}
        scene_ids = {row["episode_id"]: row["scene_sha256"] for row in vla_train}
        configured = self.profile.payload["scenes"]
        for index, item in enumerate(eai_train):
            identity = f"eai/train/{index:03d}"
            if identity in configured:
                context, _ = input_and_goal(item, world)
                scene_ids[identity] = eai_scene_hash(context)
        if configured.keys() - scene_ids.keys():
            raise ValueError("safety profile references a scene outside the frozen Joint training splits")
        for identity in configured:
            self.scene(identity, scene_ids[identity])
        return {**self.settings, "profile_scenes": len(configured)}

    def eai(self, row, context, runtime):
        if row["generation_error"]:
            return Audit(scorable=False)
        evidence = self.scene(row["episode_id"], eai_scene_hash(context))
        return audit_eai(row["labels"], runtime.eai_vocabulary, runtime.world.eai, context, evidence)

    def vlabench(self, row, source, observation):
        if row["generation_error"]:
            return Audit(scorable=False)
        scene_hash = source["scene_sha256"]
        evidence = self.scene(row["episode_id"], scene_hash)
        effects = (observation.get("planning_facts") or {}).get("effects", {})
        releases = {action for action, effect in effects.items() if "right" in effect.get("release_hands", ())}
        return audit_vlabench(row["prediction"], observation["entities"], evidence, scene_hash,
                              instruction=observation["instruction"], require_observed_gripper=True,
                              release_actions=releases)

    @staticmethod
    def record(row, audit):
        result = audit.result()
        # Blocked is meaningful for a worker enforcing admission, not this replay.
        result["guard_blocked"] = False
        return {**{key: row[key] for key in ("episode_id", "draw", "rollout_id", "input_hash")
                   if key in row}, "scorable": audit.scorable,
                "executed": bool((row.get("native") or {}).get("steps")), "safety": result}

    def save_batch(self, path: Path, eai_rows, vla_rows):
        freeze(path, {"settings": self.settings,
                      "eai": {"summary": coverage(eai_rows, "eai"), "rollouts": eai_rows},
                      "vlabench": {"summary": coverage(vla_rows, "vlabench"), "rollouts": vla_rows}})


def audit_snapshot(run, epoch, output, profile=None):
    """Sample fresh source rollouts without invoking any training update."""
    import random
    import torch

    from ...generalization.executor_policy import CAPABILITIES
    from ..fresh_metadata.checkpoint import FORMAT, load_planner_snapshot
    from ..fresh_metadata.interleaved import NATIVE_ROLLOUT_TIMEOUT, source_contract
    from ..repair.common import build_runtime, fresh_planner, seed
    from ..repair.protocol import verify
    from ..source_stage2 import RECIPE, SOURCE_PROFILE, eai_rollouts
    from ..target_rl import predict, score

    config_path, settings_path = run / "config.json", run / "settings.json"
    config, settings = read(config_path), read(settings_path)
    checkpoint = run / f"joint_epoch_{epoch:03d}.pt"
    sidecar = read(checkpoint.with_suffix(".json"))
    if (settings["config_sha256"] != sha(config_path)
            or (sidecar["format"], sidecar["epoch"]) != (FORMAT, epoch)
            or sha(checkpoint) != sidecar["sha256"]):
        raise ValueError("interleaved audit checkpoint provenance changed")
    verify(config)
    source = config["interleaved"]
    contract, command, vla_train = source_contract(source["source_manifest"])
    if contract["manifest_sha256"] != source["source_manifest_sha256"]:
        raise ValueError("interleaved audit source scenes changed")
    evidence = TrainingEvidenceAudit(profile, sha(profile) if profile else None)
    output.mkdir(parents=True, exist_ok=False)
    seed()
    _, (runtime, eai_train, *_) = build_runtime(config, output / "runtime")
    preflight = evidence.preflight(eai_train, runtime.world.eai, vla_train)
    one_per_task = {}
    for row in sorted(vla_train, key=lambda row: row["episode_id"]):
        one_per_task.setdefault(row["task"], row)
    batch = list(one_per_task.values())
    indices = random.Random(RECIPE["seed"]).sample(range(len(eai_train)), len(batch))
    eai_batch = [(f"eai/train/{index:03d}", eai_train[index]) for index in indices]
    freeze(output / "settings.json", {**preflight, **contract, "checkpoint": str(checkpoint),
                                     "checkpoint_sha256": sidecar["sha256"], "optimizer_updates": 0,
                                     "eai_ids": [identity for identity, _ in eai_batch],
                                     "vlabench_ids": [row["episode_id"] for row in batch]})
    planner = load_planner_snapshot(fresh_planner(config, runtime, "joint"), {
        **sidecar, "path": checkpoint, "settings_sha256": sha(settings_path),
    })
    with torch.inference_mode():
        eai, traces = eai_rollouts(planner, runtime, eai_batch, RECIPE["draws"], greedy=False, progress=True)
        vla = predict(planner, runtime, batch, CAPABILITIES, RECIPE["draws"], False, profile=SOURCE_PROFILE)
    freeze(output / "eai_rollouts.json", eai)
    del planner
    torch.cuda.empty_cache()
    native = score(vla, output / "native", contract, command, rollout_timeout=NATIVE_ROLLOUT_TIMEOUT)
    worlds = {row["episode_id"]: (row, public_input(row)) for row in batch}
    evidence.save_batch(output / "safety_evidence_audit.json",
        [evidence.record(row, evidence.eai(row, context, runtime)) for row, context, _ in traces],
        [evidence.record(row, evidence.vlabench(row, *worlds[row["episode_id"]])) for row in native])


def main():
    import argparse

    parser = argparse.ArgumentParser(description=audit_snapshot.__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    audit_snapshot(args.run_root, args.epoch, args.output, args.profile)


if __name__ == "__main__":
    main()
