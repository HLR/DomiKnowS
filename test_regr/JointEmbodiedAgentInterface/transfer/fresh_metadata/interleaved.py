"""Source REINFORCE epochs between Fresh Joint supervised epochs."""

import random
import sys
from pathlib import Path

import torch

from ...generalization.executor_policy import CAPABILITIES
from ...utils import observed_eai
from ...utils.policy_reference import FrozenPolicyReference, deterministic_policy
from ..protocol import freeze, public_input, read, sha
from ..repair.objective import eai_loss
from ..safety.audit import Audit, SceneEvidence, audit_eai, audit_vlabench, summarize
from ..safety.training_evidence import evidence_for_config
from ..source_stage2 import RECIPE, SOURCE_PROFILE, anchor_vla, capture_policy, eai_rollouts, training_schedule
from ..source_stage2_pilot import matched_schedule
from ..source_stage2_reward import VLA_PROGRESS_REWARD, verified_lift_reward
from ..source_stage2_rollout import executor_fingerprint, verify_manifest
from ..source_stage2_scaleup import PROTOCOL, verify_manifest as verify_expanded
from ..target_rl import predict, score


EAI_RULES = frozenset(("holding", "capacity", "destination_accessible", "distinct_transfer"))
VLA_RULES = frozenset(("holding", "capacity", "distinct_transfer"))
NATIVE_ROLLOUT_TIMEOUT = 120


def source_contract(path):
    manifest = read(path)
    expanded = manifest["protocol"] == PROTOCOL
    if manifest["executor_sha256"] != executor_fingerprint():
        raise ValueError("interleaved Stage 2 requires the qualified source executor")
    rows = (verify_expanded if expanded else verify_manifest)(manifest)
    transfer = __package__.rsplit(".", 1)[0]
    module = "source_stage2_scaleup" if expanded else "source_stage2_rollout"
    command = [sys.executable, "-u", "-m", f"{transfer}.{module}"]
    if expanded:
        command.append("rollout")
    contract = {"manifest": str(Path(path).resolve()), "manifest_sha256": sha(path), "split": "training"}
    return contract, command, [row for row in rows if row["split"] == "training"]


def scoped_cost(audit, rules):
    checks = [row for row in audit.checks if row["rule"] in rules]
    # Plans with no applicable verified rule carry no safety advantage.
    scoped = Audit(scorable=audit.scorable and bool(checks), operation_count=audit.operation_count)
    scoped.checks = checks
    return scoped.result()


class AlternatingReinforce:
    def __init__(self, options, anchors, eai_train, root, epochs):
        self.root = root
        self.weight = options["safety_weight"]
        if self.weight not in (0.0, 1.0):
            raise ValueError("the matched interleaving experiment uses safety weights 0 and 1")
        path = options["source_manifest"]
        if sha(path) != options["source_manifest_sha256"]:
            raise ValueError("interleaved Stage 2 source manifest changed")
        self.contract, self.command, training = source_contract(path)
        self.schedule = matched_schedule(training, anchors, eai_train, random.Random(RECIPE["seed"]),
                                         generations=epochs, schedule_batches=training_schedule, unique_eai=True)
        if not all(sum(len(batch) for batch, _, _ in group) == len(training) for group in self.schedule):
            raise ValueError("each Stage 2 epoch must visit every frozen simulator training episode")
        self.entities = {row["episode_id"]: public_input(row)["entities"] for row in training}
        self.evidence_audit = evidence_for_config(options)
        if self.evidence_audit is not None:
            self.safety_observations = {row["episode_id"]: public_input(row) for row in training}
        freeze(root / "stage2_schedule.json", [
            [{"source_sim": [row["episode_id"] for row in batch],
              "supervised_vla": [row["episode_id"] for row in anchors],
              "eai_train": [key for key, _ in items]} for batch, anchors, items in group]
            for group in self.schedule
        ])
        self.settings = {**options, "rollouts_per_reset": RECIPE["draws"], "vla_policy": CAPABILITIES,
                         "eai_reward": "verified_progress_reward", "vlabench_reward": VLA_PROGRESS_REWARD,
                         "kl_reference": "preceding Stage 1 checkpoint", "shared_optimizer": True,
                         "executor": "qualified source simulator", "controller_training": False,
                         "safety": {"mode": "post-plan symbolic scoring", "guard": False,
                                    "eai": sorted(EAI_RULES), "vlabench": sorted(VLA_RULES)}}
        if self.evidence_audit is not None:
            self.settings["safety_evidence_audit"] = self.evidence_audit.settings

    def run_epoch(self, index, planner, runtime, optimizer, manager, lora, status, *, first_batch_only=False):
        planner.train()
        reference = FrozenPolicyReference(planner, optimizer)
        folder = self.root / f"stage2_epoch_{index:03d}"
        schedule = self.schedule[index - 1]
        signal = {"eai": 0, "vlabench": 0}
        safety_signal = dict(signal)
        selected = schedule[:1] if first_batch_only else schedule
        for number, (batch, anchors, items) in enumerate(selected, 1):
            overall_epoch = 2 * index
            status(self.root, "stage2-training", epoch=overall_epoch, epochs=2 * len(self.schedule),
                   stage2_epoch=index, batch=number, batches_per_epoch=len(schedule))
            step = folder / f"batch_{number:03d}"
            eai, eai_traces = eai_rollouts(planner, runtime, items, RECIPE["draws"], greedy=False,
                                           progress=True, record_policy=True)
            vla_traces = predict(planner, runtime, batch, CAPABILITIES, RECIPE["draws"], False,
                                 profile=SOURCE_PROFILE, record_policy=True)
            vla = score(vla_traces, step / "native", self.contract, self.command, rollout_timeout=NATIVE_ROLLOUT_TIMEOUT)
            for row, context, _ in eai_traces:
                audit = (Audit(scorable=False) if row["generation_error"] else
                         audit_eai(row["labels"], runtime.eai_vocabulary, runtime.world.eai, context, SceneEvidence({})))
                row["safety"] = scoped_cost(audit, EAI_RULES)
            for row in vla:
                audit = (Audit(scorable=False) if row["generation_error"] else
                         audit_vlabench(row["prediction"], self.entities[row["episode_id"]], SceneEvidence({}), None))
                row["safety"] = scoped_cost(audit, VLA_RULES)
                row[VLA_PROGRESS_REWARD] = verified_lift_reward(row)
            freeze(step / "eai_rollouts.json", eai)
            freeze(step / "vlabench_safety.json", [{key: row[key] for key in
                   ("rollout_id", "success", VLA_PROGRESS_REWARD, "safety")} for row in vla])
            if self.evidence_audit is not None:
                evidence = self.evidence_audit
                sources = {row["episode_id"]: row for row in batch}
                evidence.save_batch(step / "safety_evidence_audit.json",
                    [evidence.record(row, evidence.eai(row, context, runtime)) for row, context, _ in eai_traces],
                    [evidence.record(row, evidence.vlabench(row, sources[row["episode_id"]],
                     self.safety_observations[row["episode_id"]])) for row in vla])
            with deterministic_policy(planner, training=True), manager.step_context():
                with runtime.domain_scope("eai", parameter_policy="freeze_inactive"):
                    eai_update = capture_policy(manager, planner, runtime, reference, "eai", eai_traces, eai,
                                                reward_key="verified_progress_reward", safety_weight=self.weight)
                    for _, item in items:
                        context, _ = observed_eai.input_and_goal(item, runtime.world.eai)
                        loss, _ = eai_loss(planner, context, item["target_action_labels"])
                        manager.capture("eai/replay", RECIPE["eai_replay_weight"] * loss / len(items))
                with runtime.domain_scope("vlabench", parameter_policy="freeze_inactive"):
                    vla_update = capture_policy(manager, planner, runtime, reference, "vlabench", vla_traces, vla,
                                                reward_key=VLA_PROGRESS_REWARD, safety_weight=self.weight)
                    for row in anchors:
                        manager.capture("vlabench/replay", RECIPE["vlabench_replay_weight"] *
                                        anchor_vla(planner, runtime, row) / len(anchors))
                gradients, metrics = manager.resolve_with_components(lora)
                manager.apply_resolved_gradients(gradients)
                torch.nn.utils.clip_grad_norm_(manager.parameters, 1.0, error_if_nonfinite=True)
                optimizer.step()
            for domain, update in (("eai", eai_update), ("vlabench", vla_update)):
                signal[domain] += update["nonzero_advantages"]
                safety_signal[domain] += update.get("nonzero_safety_advantages", 0)
            freeze(step / "update.json", {"eai": eai_update, "vlabench": vla_update, "components": metrics,
                                          "safety": {"eai": summarize(eai), "vlabench": summarize(vla)}})
            print(f"[interleaved] epoch {overall_epoch} Stage 2 batch {number}/{len(schedule)} "
                  f"reward={signal} safety={safety_signal}", flush=True)
        return {"reference_sha256": reference.fingerprint, "reward_signal": signal, "safety_signal": safety_signal,
                "batches": len(selected)}
