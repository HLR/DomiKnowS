"""Warm a learned controller and run source-only Joint REINFORCE and PPO."""

import argparse
from collections import Counter
from contextlib import contextmanager
from functools import partial
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .. import main as joint
from ..checkpoint import SUPPORTED_JOINT_CHECKPOINT_VERSIONS, _controller_configuration, save_joint_checkpoint
from ..program import JointReinforcementProgram, JointSolverPOIProgram
from ..utils import observed_eai
from ..utils.matched_vlabench import MatchedArm, reset_seed
from . import source_stage2 as source, source_stage2_rollout as native, source_stage2_scaleup as scaleup
from .fresh_metadata.checkpoint import checkpoint_record, load_planner_snapshot
from .matched_baseline.protocol import common_prompt
from .protocol import freeze, public_input, read, sha
from .repair.common import build_runtime, fresh_planner, seed
from .repair.input_protocol import IMAGE_INSTRUCTION, contract_record, generation_context
from .repair.protocol import verify
from .source_stage2_paper_es import epoch_batches
from test_regr.VLABenchAgentInterface.dataset import control_task_index_for_instruction, load_control_task_instructions
from test_regr.VLABenchAgentInterface.observations import image_tensor
from test_regr.VLABenchAgentInterface.simulation.environment import create_environment
from test_regr.VLABenchAgentInterface.training import _load_controller_state_dict


def wrapped_angles(values):
    return np.arctan2(np.sin(values), np.cos(values))


def bounded_teacher_actions(state, actions, pose_scale):
    """Fit an executable chunk that keeps moving toward the recorded targets."""
    current = state[:6].copy()
    targets = actions.copy()
    for target in targets:
        orientation = target[3:6]
        roll, pitch, yaw = orientation
        equivalent = np.array([roll + np.pi, np.pi - pitch, yaw + np.pi])
        delta = wrapped_angles(orientation - current[3:6])
        alternate = wrapped_angles(equivalent - current[3:6])
        if np.linalg.norm(alternate) < np.linalg.norm(delta):
            delta = alternate
        displacement = np.r_[target[:3] - current[:3], delta]
        current += np.clip(displacement, -pose_scale, pose_scale)
        current[3:6] = wrapped_angles(current[3:6])
        target[:6] = current
    return targets


def demonstration_offsets(actions, start, end):
    regular = np.linspace(start, end - 1, min(12, end - start), dtype=int)
    transitions = np.flatnonzero(np.diff(actions[:, 6])) + 1
    # Cover gripper changes even in long operations where uniform sampling
    # can miss the last approach and the first frames of a closed grasp.
    neighborhoods = {step + offset for step in transitions for offset in (-2, -1, 0, 1, 2, 4)
                     if start <= step + offset < end}
    return sorted(set(regular.tolist()) | neighborhoods)


class Demonstrations(Dataset):
    def __init__(self, manifest, training, task_instructions, horizon, *,
                 pose_scale=(.02, .02, .02, .10, .10, .10)):
        if manifest["training_ids"] != [row["episode_id"] for row in training]:
            raise ValueError("controller warm-up requires the frozen training identities")
        self.windows = []
        scale = np.asarray(pose_scale, dtype=np.float32)
        if scale.shape != (6,) or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("controller pose limits must be six finite positive values")
        for demo, row in zip(manifest["demonstrations"], training, strict=True):
            if (demo["episode_id"] != row["episode_id"] or demo["seed"] != row["seed"] or
                    demo["native_success"] is not True or sha(demo["archive"]) != demo["sha256"] or
                    demo["instruction"] != public_input(row)["instruction"]):
                raise ValueError("controller demonstration provenance differs")
            task = control_task_index_for_instruction(demo["instruction"], task_instructions)
            with np.load(demo["archive"]) as data:
                images, states, actions, contexts = (data[k] for k in ("images", "state", "actions", "plan_context"))
                steps = len(states)
                if steps != demo["steps"] or len(images) != steps or len(actions) != steps or len(contexts) != steps:
                    raise ValueError("controller demonstration lengths differ")
                ends = np.r_[np.flatnonzero(np.any(contexts[1:] != contexts[:-1], axis=1)) + 1, steps]
                for start, end in zip(np.r_[0, ends[:-1]], ends, strict=True):
                    for offset in demonstration_offsets(actions, start, end):
                        history = [max(0, offset - 1), offset]
                        future = np.minimum(offset + np.arange(horizon), end - 1)
                        target = bounded_teacher_actions(states[offset], actions[future], scale)
                        self.windows.append((images[history], states[history], target, contexts[offset].copy(), task))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        images, states, actions, context, task = self.windows[index]
        return {"images": image_tensor(images, channels_last=True), "state": torch.from_numpy(states),
                "actions": torch.from_numpy(actions), "plan_context": torch.from_numpy(context), "task_index": task}


def load_warmed_controller(path, controller):
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    configuration = payload["compatibility"]
    if (payload["stage"] != "controller_warmup" or not payload["metrics"].get("controller_warmup") or
            payload["joint_checkpoint_version"] not in SUPPORTED_JOINT_CHECKPOINT_VERSIONS or
            configuration["controller_configuration"] != _controller_configuration(controller) or
            configuration["controller_instruction_fingerprint"] != controller._instruction_fingerprint):
        raise ValueError("warm-up checkpoint controller contract differs")
    _load_controller_state_dict(controller, payload["controller"], strict=True)


def frozen_factory(rows):
    by_reset = {(row["task"], row["seed"]): row for row in rows}

    def factory(task, simulator_seed):
        row = by_reset[task, simulator_seed]
        states = random.getstate(), np.random.get_state()
        try:
            reset_seed(simulator_seed)
            env = create_environment(task, simulator_seed=simulator_seed)
            after_creation = random.getstate(), np.random.get_state()
        finally:
            random.setstate(states[0])
            np.random.set_state(states[1])
        reset = env.reset

        def verify_first_reset():
            states = random.getstate(), np.random.get_state()
            # dm_control can invoke env.reset from inside its first reset.
            env.reset = reset
            try:
                random.setstate(after_creation[0])
                np.random.set_state(after_creation[1])
                timestep = reset()
                native.verify_reset(env, row)
                return timestep
            except Exception:
                env.close()
                raise
            finally:
                random.setstate(states[0])
                np.random.set_state(states[1])

        env.reset = verify_first_reset
        return env

    return factory


def descriptor(row):
    return {"task": row["task"], "env_kwargs": {"simulator_seed": row["seed"]},
            "instruction": public_input(row)["instruction"]}


@contextmanager
def strict_prompt(planner):
    with common_prompt(planner):
        original = planner._prompt_base

        def text(domain, context):
            if domain == "vlabench":
                public = {"instruction": context["instruction"], "images": context.get("images", ()),
                          "entities": context.get("entity_table", context.get("entities", ()))}
                return generation_context(public, planner.vocabulary(domain))["_matched_core"]
            return original(domain, context)

        planner._prompt_base = text
        yield


@contextmanager
def deterministic_controller(controller):
    stochastic = controller.sample_action_chunk
    controller.sample_action_chunk = partial(stochastic, deterministic=True)
    try:
        yield
    finally:
        controller.sample_action_chunk = stochastic


@torch.no_grad()
def expert_preflight(program, controls, rows, output):
    program.controller.eval()
    program.joint_planner.eval()
    results = []
    for index, row in enumerate(rows, 1):
        arm = MatchedArm(controls[row["episode_id"]], "expert", "learned")
        episode = program.collect_episode(descriptor(row), diagnostic=arm)
        result = {"episode_id": row["episode_id"], "task": row["task"], "success": bool(episode.success),
                  "valid": bool(episode.valid), "steps": int(episode.steps), "termination": episode.termination_reason}
        results.append(result)
        freeze(output / f"{index:03d}.json", result)
        print(f"[joint-stage2] expert-plan controller preflight {index}/{len(rows)} success={result['success']}", flush=True)
    solved = Counter(row["task"] for row in results if row["success"])
    return {"successes": sum(solved.values()), "episodes": len(rows),
            "success_rate": sum(solved.values()) / len(rows), "successful_tasks": len(solved),
            "per_task_successes": dict(solved)}


def validate(program, planner, runtime, eai_valid, descriptors, seed_value, output):
    print(f"[joint-stage2] evaluating unassisted learned planner and controller on {len(descriptors)} frozen scenes",
          flush=True)
    with deterministic_controller(program.controller):
        vla = program.evaluate_rollouts(descriptors, rollouts_per_task=1, seed=seed_value,
                                        assistance=False, valid_success_only=True)
    planner.eval()
    rows = [row for row, _, _ in source.eai_rollouts(planner, runtime, eai_valid, 1, greedy=True)]
    freeze(output / "eai.json", rows)
    result = {"vlabench": vla, "eai": source.eai_scores(rows)}
    freeze(output / "metrics.json", result)
    return result


def update_evidence(updates):
    controller = [row["vlabench"]["controller_update"] for row in updates]
    return {"eai_shared_planner_updates": sum(m["planner_update"]["shared_parameters_changed"]
                                              for row in updates for m in row["eai"]),
            "vlabench_shared_planner_updates": sum(row["vlabench"]["planner_update"]["shared_parameters_changed"]
                                                   for row in updates),
            "ppo_actor_updates_attempted": sum(bool(m.get("actor_update_attempted")) for m in controller),
            "ppo_actor_updates_retained": sum(bool(m.get("actor_update_attempted")) and
                                              bool(m.get("parameters_changed")) and
                                              not bool(m.get("rolled_back")) for m in controller),
            "nonfinite_planner_updates": sum(not m["planner_update"]["finite"]
                                             for row in updates for m in (*row["eai"], row["vlabench"]))}


def train(args):
    config, initialization = checkpoint_record(args.archive, 6)
    verify(config)
    manifest = read(args.manifest)
    if native.executor_fingerprint() != manifest["executor_sha256"]:
        raise ValueError("source rollout qualification no longer matches the executor")
    rows = scaleup.verify_manifest(manifest)
    training = [row for row in rows if row["split"] == "training"]
    validation = [row for row in rows if row["split"] == "validation"]
    proof = read(manifest["qualification"])
    controls = {item["episode"]["episode_id"]: item["correct"]["trace"]
                for item in proof["attempts"] if item["accepted"]}
    demos = read(args.demonstrations)
    if demos["manifest_sha256"] != sha(args.manifest) or demos["executor_sha256"] != manifest["executor_sha256"]:
        raise ValueError("warm-up demonstration cohort differs from the frozen simulator split")
    root = args.output
    root.mkdir(exist_ok=False, parents=True)
    seed()
    training_args, (runtime, eai_train, eai_valid, vla, _) = build_runtime(config, root / "runtime", args.device)
    instructions = load_control_task_instructions(training_args.control_source)
    for row in rows:
        control_task_index_for_instruction(public_input(row)["instruction"], instructions)
    controller = joint._controller(training_args, torch.device(args.device))
    load_warmed_controller(args.warmed_controller, controller)
    planner = load_planner_snapshot(fresh_planner(config, runtime, "joint"), initialization)
    controller_optimizer = torch.optim.AdamW((p for p in controller.parameters() if p.requires_grad), lr=1e-4)
    planner_optimizer = torch.optim.AdamW([
        {"params": [p for name, p in planner.named_parameters() if p.requires_grad and "lora_" in name], "lr": 5e-6},
        {"params": [p for name, p in planner.named_parameters()
                    if p.requires_grad and name.startswith("label_heads.")], "lr": 1e-4},
    ])
    preflight = {"min_vlabench_success_rate": .05, "min_successful_tasks": 2,
                 "min_positive_return_rate": .01, "max_ik_truncation_rate": .50}
    freeze(root / "settings.json", {"initialization": initialization,
           "warm_controller_sha256": sha(args.warmed_controller), "warmup_steps": args.warmup_steps,
           "manifest_sha256": sha(args.manifest), "demonstrations_sha256": sha(args.demonstrations),
           "inputs": contract_record(IMAGE_INSTRUCTION), "source_only": True, "execution_assistance": "off",
           "epochs": args.epochs, "preflight": preflight, "horizon": native.HORIZON, "rollouts_per_reset": 2,
           "controller_demonstration_targets": "rate-limited-nearest-euler-branch-v2",
           "controller_validation_policy": "deterministic_mean_pose_thresholded_gripper",
           "code_sha256": {str(p): sha(p) for p in (Path(__file__), Path(joint.__file__),
                Path(__file__).parents[1] / "program.py",
                Path(__file__).parents[2] / "VLABenchAgentInterface/simulation/program.py")}})
    demos_loader = DataLoader(Demonstrations(demos, training, instructions, controller.action_horizon,
                                             pose_scale=controller.pose_step_scale),
                              batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(42))
    bc = JointSolverPOIProgram(runtime, planner, planner_optimizer=planner_optimizer, controller=controller,
                               controller_optimizer=controller_optimizer, device=args.device)
    print("[joint-stage2] controller behavior-cloning warm-up on verified training scenes", flush=True)
    warmup = bc.train_controller_warmup(demos_loader, steps=args.warmup_steps)
    del bc
    save_joint_checkpoint(root / "joint_controller_warmup.pt", runtime=runtime, planner=planner,
                          controller=controller, planner_optimizer=planner_optimizer,
                          controller_optimizer=controller_optimizer, stage="controller_warmup", epoch=0,
                          round_robin_cursor=0, metrics={"controller_warmup": warmup, "initialization": initialization})
    joint._enter_controller_reinforcement(controller_optimizer, learning_rate=3e-5, reset_state=True)
    program = JointReinforcementProgram(
        runtime, planner, controller, planner_optimizer=planner_optimizer, controller_optimizer=controller_optimizer,
        env_factory=frozen_factory(rows), controller_task_instructions=instructions, eai_supervised_examples=eai_train,
        vlabench_supervised_examples=vla["train"], controller_anchor_loader=demos_loader,
        eai_reward_protocol=observed_eai.OBSERVED, eai_num_samples=4, eai_supervised_weight=.5,
        planner_kl_weight=.05, planner_reward_policy="success-gated", dfa_enabled=True, vlabench_grammar_only=True,
        parameter_policy="pcgrad_protected_eai", device=args.device, max_steps=native.HORIZON,
        execute_horizon=4, num_samples=4, supervised_weight=.25, controller_bc_weight=.2,
        ppo_epochs=2, execution_assistance="off",
    )
    with deterministic_controller(controller):
        expert = expert_preflight(program, controls, validation, root / "expert_preflight")
    freeze(root / "expert_preflight.json", expert)
    if (expert["success_rate"] < preflight["min_vlabench_success_rate"] or
            expert["successful_tasks"] < preflight["min_successful_tasks"]):
        freeze(root / "report.json", {"status": "controller_preflight_failed", "expert": expert})
        return
    eai_cases = [(f"eai/validation/{i:03d}", item) for i, item in enumerate(eai_valid)]
    vlabench_cases = [descriptor(row) for row in validation]
    rng = random.Random(42)
    schedule = [epoch_batches(training, len(eai_train), rng, unique_eai=True) for _ in range(args.epochs)]
    freeze(root / "schedule.json", [{"epoch": epoch,
        "batches": [{"vlabench": [training[i]["episode_id"] for i in indices], "eai": eai_indices}
                    for indices, eai_indices in batches]} for epoch, batches in enumerate(schedule, 1)])
    with strict_prompt(planner):
        baseline = validate(program, planner, runtime, eai_cases, vlabench_cases, 100042, root / "baseline")
        if not joint.stage2_preflight_eligible(baseline["vlabench"], **preflight):
            freeze(root / "report.json", {"status": "joint_preflight_failed", "expert": expert, "baseline": baseline})
            return
        reports = []
        for epoch, batches in enumerate(schedule, 1):
            output = root / f"epoch_{epoch}"
            updates = []
            for index, (vla_indices, eai_indices) in enumerate(batches, 1):
                print(f"[joint-stage2] RL epoch {epoch}/{args.epochs} batch {index}/{len(batches)}", flush=True)
                for slot, (vla_index, eai_index) in enumerate(zip(vla_indices, eai_indices, strict=True), 1):
                    eai_update = program.train_eai_update(eai_train[eai_index])
                    vla_update = program.train_vlabench_update([descriptor(training[vla_index])],
                                                              rollouts_per_update=2)
                    update = {"eai": [eai_update], "vlabench": vla_update}
                    updates.append(update)
                    freeze(output / f"step_{index:02d}_{slot}.json", update)
            metrics = validate(program, planner, runtime, eai_cases, vlabench_cases, 100042, output / "validation")
            evidence = update_evidence(updates)
            qualified = (evidence["eai_shared_planner_updates"] > 0 and
                         evidence["vlabench_shared_planner_updates"] > 0 and
                         evidence["ppo_actor_updates_retained"] > 0 and evidence["nonfinite_planner_updates"] == 0 and
                         metrics["eai"]["successes"] >= baseline["eai"]["successes"] and
                         joint.stage2_preflight_eligible(metrics["vlabench"], **preflight) and
                         joint.stage2_baseline_regression_eligible(metrics["vlabench"], baseline["vlabench"]))
            checkpoint = save_joint_checkpoint(output / "joint_stage2.pt", runtime=runtime, planner=planner,
                controller=controller, planner_optimizer=planner_optimizer, controller_optimizer=controller_optimizer,
                stage="stage2", epoch=epoch - 1, round_robin_cursor=program.round_robin_cursor,
                metrics={"validation": metrics, "initialization": initialization, "source_joint_stage2": True,
                         "settings_sha256": sha(root / "settings.json"), "updates": evidence,
                         "retention_eligible": qualified})
            report = {"epoch": epoch, "metrics": metrics, "checkpoint": str(checkpoint),
                      "checkpoint_sha256": sha(checkpoint), "batches": len(batches), "updates": evidence,
                      "qualified": qualified}
            freeze(output / "report.json", report)
            reports.append(report)
    freeze(root / "report.json", {"status": "complete", "expert": expert, "baseline": baseline, "epochs": reports})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "warmed-controller", "manifest", "demonstrations", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--warmup-steps", type=int, default=2000)
    cli.add_argument("--epochs", type=int, default=3)
    args = cli.parse_args()
    if min(args.epochs, args.warmup_steps) < 1:
        cli.error("warm-up and RL epochs must be positive")
    train(args)
