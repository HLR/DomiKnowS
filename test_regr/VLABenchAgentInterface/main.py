"""Command-line entry point for VLABench download, training, and evaluation."""

from __future__ import annotations

from test_regr import embodied_runtime as agents
from domiknows.embodiedAgent import lifecycle
import argparse
import importlib
import json
import random
import sys
from pathlib import Path

import torch
import numpy as np
from torch.utils.data import ConcatDataset, DataLoader, Subset

try:
    from .simulation.agent import HierarchicalVLABenchAgent
    from .dataset import (
        LeRobotWindowDataset,
        deterministic_split,
        download_processed_datasets,
        load_control_task_instructions,
        load_hf_control_records,
        load_planning_examples,
        OBSERVATION_MODES,
    )
    from .plan_codec import PlanVocabulary
    from .models import PLANNER_MODEL_ID, QwenVLPlanner
    from .simulation.controller import FrozenSigLIPEncoder, MultiViewController, TinyImageEncoder
    from .training import (
        build_constraint_runtime,
        create_stage1_program,
        create_stage2_program,
        evaluate_controller,
        evaluate_planner,
        load_checkpoint,
        load_joint_checkpoint,
        prepare_planner_program_examples,
        save_checkpoint,
        save_joint_checkpoint,
        train_controller_epoch,
        train_controller_steps,
    )
    from .world_graph import PRIMITIVE_TASK_PATTERNS, build_vlabench_world_graph
    from .knowledge import add_knowledge_argument, apply_knowledge_argument, default_task_identity, uses_predicted_task
    from .knowledge.task_classifier import fit_task_classifier, accuracy as task_accuracy, predict_tasks
except ImportError:
    from agent import HierarchicalVLABenchAgent
    from dataset import LeRobotWindowDataset, deterministic_split, download_processed_datasets, load_control_task_instructions, load_hf_control_records, load_planning_examples, OBSERVATION_MODES
    from plan_codec import PlanVocabulary
    from models import FrozenSigLIPEncoder, MultiViewController, PLANNER_MODEL_ID, QwenVLPlanner, TinyImageEncoder
    from training import build_constraint_runtime, create_stage1_program, create_stage2_program, evaluate_controller, evaluate_planner, load_checkpoint, load_joint_checkpoint, prepare_planner_program_examples, save_checkpoint, save_joint_checkpoint, train_controller_epoch, train_controller_steps
    from world_graph import PRIMITIVE_TASK_PATTERNS, build_vlabench_world_graph
    from knowledge import add_knowledge_argument, apply_knowledge_argument, default_task_identity, uses_predicted_task
    from knowledge.task_classifier import fit_task_classifier, accuracy as task_accuracy, predict_tasks


def _json(value) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, default=str), flush=True)


def _status(message: str) -> None:
    print(f"[vlabench-data] {message}", file=sys.stderr, flush=True)


def _enter_controller_reinforcement(
    optimizer: torch.optim.Optimizer,
    *,
    learning_rate: float,
    reset_state: bool,
) -> None:
    """Move the controller optimizer from BC to the lower-rate PPO regime."""

    if reset_state:
        optimizer.state.clear()
    for group in optimizer.param_groups:
        group["lr"] = float(learning_rate)


def _print_task_audit_table(metrics) -> None:
    """Print compact per-task success/progress/IK metrics for smoke audits."""
    per_task = metrics.get("per_task", {}) if isinstance(metrics, dict) else {}
    if not per_task:
        return
    print("| Task | Success | Progress | IK |", flush=True)
    print("| --- | --- | --- | --- |", flush=True)
    for task, item in sorted(per_task.items()):
        episodes = int(item.get("episodes", 0))
        successes = int(item.get("successes", 0))
        progress = float(item.get("progress", 0.0))
        ik_failures = int(item.get("ik_failures", 0))
        print(f"| {task} | {successes}/{episodes} | {progress:.3f} | {ik_failures} |", flush=True)
def _aggregate_task_metrics(round_metrics):
    totals = {}
    for round_item in round_metrics:
        for task, item in round_item.get("per_task", {}).items():
            episodes = int(item.get("episodes", 0))
            task_totals = totals.setdefault(task, {
                "episodes": 0,
                "successes": 0,
                "positive_returns": 0.0,
                "valid": 0.0,
                "return": 0.0,
                "steps": 0.0,
                "ik_failures": 0,
                "ik_recoveries": 0,
                "ik_truncations": 0.0,
                "execution_complete": 0.0,
                "progress": 0.0,
            })
            task_totals["episodes"] += episodes
            task_totals["successes"] += int(item.get("successes", 0))
            task_totals["positive_returns"] += (
                float(item.get("positive_return_rate", float(item.get("return", 0.0) > 1e-6)))
                * episodes
            )
            task_totals["valid"] += float(item.get("valid_rate", 0.0)) * episodes
            task_totals["return"] += float(item.get("return", 0.0)) * episodes
            task_totals["steps"] += float(item.get("steps", 0.0)) * episodes
            task_totals["ik_failures"] += int(item.get("ik_failures", 0))
            task_totals["ik_recoveries"] += int(item.get("ik_recoveries", 0))
            task_totals["ik_truncations"] += float(item.get("ik_truncation_rate", 0.0)) * episodes
            task_totals["execution_complete"] += float(item.get("execution_complete_rate", 0.0)) * episodes
            task_totals["progress"] += float(item.get("progress", 0.0)) * episodes
    return {
        task: {
            "episodes": item["episodes"],
            "successes": item["successes"],
            "success_rate": item["successes"] / max(1, item["episodes"]),
            "positive_return_rate": (
                item["positive_returns"] / max(1, item["episodes"])
            ),
            "valid_rate": item["valid"] / max(1, item["episodes"]),
            "return": item["return"] / max(1, item["episodes"]),
            "steps": item["steps"] / max(1, item["episodes"]),
            "ik_failures": item["ik_failures"],
            "ik_recoveries": item["ik_recoveries"],
            "ik_recovery_rate": item["ik_recoveries"] / max(1, item["ik_failures"]),
            "ik_truncation_rate": item["ik_truncations"] / max(1, item["episodes"]),
            "execution_complete_rate": item["execution_complete"] / max(1, item["episodes"]),
            "progress": item["progress"] / max(1, item["episodes"]),
        }
        for task, item in sorted(totals.items())
    }


def _rollout_metrics(metrics):
    """Select fixed-seed evaluation metrics, falling back only when disabled."""

    if isinstance(metrics.get("evaluation"), dict):
        return metrics["evaluation"]
    if isinstance(metrics.get("training"), dict):
        return metrics["training"]
    return metrics


def reinforcement_selection_key(metrics):
    """Rank standalone checkpoints by simulator success before diagnostics."""

    rollout = _rollout_metrics(metrics)
    efficiency = 1.0 / max(1.0, float(rollout.get("steps", 1.0)))
    success_rate = float(rollout.get("success_rate_lower", rollout.get("success_rate", 0.0)))
    return (
        success_rate,
        int(rollout.get("successful_task_count", 0)),
        float(rollout.get("return", 0.0)),
        float(rollout.get("execution_complete_rate", 0.0)),
        -float(rollout.get("ik_truncation_rate", 0.0)),
        efficiency,
    )


def reinforcement_checkpoint_eligible(
    metrics,
    *,
    min_success_rate: float,
    min_successful_tasks: int = 0,
    max_ik_truncation_rate: float = 1.0,
) -> bool:
    """Require task success, coverage, and executable controller behavior."""

    rollout = _rollout_metrics(metrics)
    return (
        float(rollout["success_rate"]) >= float(min_success_rate)
        and int(rollout.get("successful_task_count", 0)) >= int(min_successful_tasks)
        and float(rollout.get("ik_truncation_rate", 0.0))
        <= float(max_ik_truncation_rate)
    )


def reinforcement_preflight_eligible(
    metrics,
    *,
    min_success_rate: float = 0.0,
    min_successful_tasks: int = 0,
    min_positive_return_rate: float = 0.01,
    max_ik_truncation_rate: float = 0.50,
) -> bool:
    """Require both learnable task signal and basic fixed-seed feasibility."""

    eligible = reinforcement_checkpoint_eligible(
        metrics,
        min_success_rate=min_success_rate,
        min_successful_tasks=min_successful_tasks,
        max_ik_truncation_rate=max_ik_truncation_rate,
    )
    positive_return_rate = float(
        metrics.get(
            "positive_return_rate",
            float(float(metrics.get("return", 0.0)) > 1e-6),
        )
    )
    return eligible and positive_return_rate >= float(min_positive_return_rate)


def _reinforcement_resume_position(payload, rounds_per_epoch):
    def unpack(metrics):
        rounds = list(metrics.get("rounds", ()))
        return rounds, len(rounds)

    epoch, cursor, rounds, _ = lifecycle.resume_position(
        payload, rounds_per_epoch, stage="reinforcement", option="--rl-rounds-per-epoch", unpack=unpack)
    return epoch, cursor, rounds or []


def _device(value: str | None) -> torch.device:
    return torch.device(value or ("cuda" if torch.cuda.is_available() else "cpu"))


def _unit_interval(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("value must be between 0 and 1")
    return parsed


def command_download(args) -> None:
    planning, control = download_processed_datasets(
        args.planning_dir,
        args.control_dir,
        token=args.token,
        max_workers=args.max_workers,
        retries=args.retries,
        retry_delay=args.retry_delay,
    )
    _json({"planning": planning, "control": control})


def command_inspect(args) -> None:
    result = {}
    if args.planning_dir:
        examples = load_planning_examples(args.planning_dir, limit=args.limit)
        result["planning"] = {
            "episodes": len(examples),
            "skills": sorted({operation["name"] for example in examples for operation in example.operation_sequence}),
            "first": examples[0].as_reward_item(),
            "rgb_images": sum(len(example.image_paths) for example in examples),
            "segmented_images": sum(len(example.segmented_image_paths) for example in examples),
        }
    if args.control_source:
        records = load_hf_control_records(args.control_source, task=args.task, streaming=False)
        first = records[0]
        result["control"] = {
            "frames": len(records),
            "columns": sorted(first),
            "state_shape": list(torch.as_tensor(first.get("state", first.get("observation.state"))).shape),
            "action_shape": list(torch.as_tensor(first.get("actions", first.get("action"))).shape),
        }
    _json(result)


def command_build_vocab(args) -> None:
    examples = load_planning_examples(args.planning_dir, limit=args.limit)
    world = build_vlabench_world_graph("vlabench_vocab_world")
    # Validate the dataset against the graph, then derive labels only from it.
    vocabulary = PlanVocabulary.from_plans(
        (example.operation_sequence for example in examples),
        world,
        max_entities=args.max_entities,
    )
    vocabulary.save(args.output)
    _json({"output": Path(args.output).resolve(), "tokens": len(vocabulary.tokens), "checksum": vocabulary.checksum})


def _control_loaders(args):
    from domiknows.generation.model_batching import BatchTransfer

    pin_memory = BatchTransfer(_device(getattr(args, "device", None))).pin_memory
    if (Path(args.control_source)/"research_control.json").is_file():
        from .research.data import build_control_loaders
        return build_control_loaders(args, pin_memory=pin_memory)
    info_path = Path(args.control_source) / "meta" / "info.json"
    info = json.loads(info_path.read_text()) if info_path.is_file() else {}
    composite = "observation.state.eef" in info.get("features", {})
    if composite and args.task != "all":
        raise ValueError("Use --task all for the composite control dataset; language task IDs are not primitive skill labels")
    if composite and not (Path(args.control_source) / "download_complete.json").is_file():
        raise ValueError("Composite download has not passed completeness validation; see vlabench_dataset_fix_20261029/download_status.json")
    tasks = [None] if composite else list(PRIMITIVE_TASK_PATTERNS) if args.task == "all" else [args.task]
    split_parts = {"train": [], "validation": [], "test": []}
    for task_index, task in enumerate(tasks, start=1):
        _status(f"loading control task {task_index}/{len(tasks)}: {task}")
        records = load_hf_control_records(args.control_source, task=task, streaming=False)
        if args.limit is not None:
            per_task_limit = max(1, args.limit // len(tasks))
            records = records.select(range(min(per_task_limit, len(records)))) if hasattr(records, "select") else list(records)[:per_task_limit]
        video_root = args.control_source if Path(args.control_source).exists() else None
        windows = LeRobotWindowDataset(
            records,
            observation_horizon=2,
            action_horizon=args.action_horizon,
            video_root=video_root,
            # Preserve the official 0..127 language-task identity. Replacing
            # it with a primitive skill-pattern ID makes different requested
            # objects indistinguishable to the controller.
            condition_index=None,
            plan_pattern=() if composite or getattr(args,"constraint_profile","baseline")=="research_v1" else PRIMITIVE_TASK_PATTERNS[task],
            video_decoder_cache_size=getattr(args, "video_decoder_cache_size", 8),
        )
        _status(
            f"indexed control task {task_index}/{len(tasks)}: {task} "
            f"records={len(records)} windows={len(windows)} episodes={len(windows.episodes)}"
        )
        if len(records):
            _status(f"controller dataset cameras task={task}: {list(windows.camera_keys(records[0]))}")
        episode_split = deterministic_split(
            sorted(windows.episodes), seed=getattr(args, "seed", 42)
        )
        for name, episode_ids in episode_split.items():
            selected = set(episode_ids)
            indices = [index for index, (episode, _offset) in enumerate(windows.index) if episode in selected]
            split_parts[name].append(Subset(windows, indices))
    loaders = {
        name: DataLoader(
            ConcatDataset(parts),
            batch_size=args.batch_size,
            shuffle=name == "train",
            num_workers=args.workers,
            pin_memory=pin_memory,
        )
        for name, parts in split_parts.items()
    }
    _status(
        "control loaders ready: "
        + " ".join(f"{name}={len(loader.dataset)}" for name, loader in loaders.items())
    )
    return loaders


def _controller(args, device):
    encoder = TinyImageEncoder(args.vision_dim) if args.tiny_vision else FrozenSigLIPEncoder(
        args.vision_model, image_size=getattr(args, "image_size", None)
    )
    model = MultiViewController(
        encoder,
        action_horizon=args.action_horizon,
        hidden_dim=args.hidden_dim,
        max_views=args.max_views,
        task_count=max(load_control_task_instructions(args.control_source)) + 1 if getattr(args, "control_source", None) else 128,
    ).to(device)
    if getattr(args,"control_source",None):
        import hashlib
        model._instruction_fingerprint=hashlib.sha256(json.dumps(load_control_task_instructions(args.control_source),sort_keys=True).encode()).hexdigest()
    return model


def command_train_controller(args) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = _device(args.device)
    loaders = _control_loaders(args)
    model = _controller(args, device)
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=args.learning_rate)
    start_epoch = 0
    if args.resume:
        start_epoch = int(load_checkpoint(args.resume, model=model, optimizer=optimizer, map_location=device)["epoch"]) + 1
    output = Path(args.output).resolve()
    if getattr(args, "controller_steps", None) is not None:
        if args.controller_steps < 1:
            raise ValueError("controller-steps must be positive")
        metrics = train_controller_steps(
            model, loaders["train"], optimizer, steps=args.controller_steps,
            device=device, grad_accumulation=args.grad_accumulation,
        )
        checkpoint = output / "controller.pt"
        save_checkpoint(checkpoint, model=model, optimizer=optimizer, epoch=start_epoch, metrics=metrics)
        _json({"checkpoint": checkpoint, "train": metrics})
        return
    for epoch in range(start_epoch, args.epochs):
        train_metrics = train_controller_epoch(
            model, loaders["train"], optimizer, device=device,
            grad_accumulation=args.grad_accumulation,
        )
        validation_metrics = evaluate_controller(model, loaders["validation"], device=device)
        metrics = {"train": train_metrics, "validation": validation_metrics}
        checkpoint = output / f"controller_epoch_{epoch:03d}.pt"
        save_checkpoint(checkpoint, model=model, optimizer=optimizer, epoch=epoch, metrics=metrics)
        _json({"epoch": epoch, "checkpoint": checkpoint, **metrics})


def _load_planner(args, vocabulary):
    planner=QwenVLPlanner.from_pretrained(
        vocabulary,
        args.planner_model,
        use_lora=True,
        adapter_path=args.resume_adapter,
        load_in_4bit=args.load_in_4bit,
        gradient_checkpointing=True,
        decoder_hidden_size=args.planner_decoder_hidden_dim,
    )
    from .research.checkpoint import data_fingerprints
    planner._research_data_fingerprints=data_fingerprints(args)
    if args.resume_adapter:
        from .research.checkpoint import load_adapter_metadata
        load_adapter_metadata(args.resume_adapter,planner,training=str(getattr(args,"command","")).startswith("train"))
    return planner


def _save_planner_epoch(path: Path, planner, optimizer, epoch: int, metrics) -> None:
    path.mkdir(parents=True, exist_ok=True)
    planner.save_pretrained(str(path))
    lifecycle.save_checkpoint({"epoch": epoch, "optimizer": optimizer.state_dict(), "metrics": metrics}, path / "trainer_state.pt")


def command_train_planner(args) -> None:
    from .dataset_protocol import guard_training_dataset
    guard_training_dataset(args.planning_dir, getattr(args, 'output', None), resume=getattr(args, 'resume', None) or getattr(args,'resume_adapter',None))
    examples = load_planning_examples(args.planning_dir, limit=args.limit)
    splits = deterministic_split(examples, seed=args.seed)
    world = build_vlabench_world_graph("vlabench_train_world")
    runtime = build_constraint_runtime(
        world, max_entities=args.max_entities, max_operations=args.max_operations, name_prefix="vlabench_train",
    )
    vocabulary = runtime.vocabulary
    output = Path(args.output).resolve()
    vocabulary.save(output / "vocab.json")
    planner = _load_planner(args, vocabulary)
    program = create_stage1_program(runtime, planner, device=_device(args.device))
    train_items = prepare_planner_program_examples(splits["train"], runtime)
    valid_items = prepare_planner_program_examples(splits["validation"], runtime)
    from domiknows.embodiedAgent.selection import checkpoint_key
    path = output / "planner_stage1"
    best = None
    optimizer = None

    def shared_optimizer(params):
        nonlocal optimizer
        if optimizer is None:
            optimizer = torch.optim.AdamW(params, lr=args.learning_rate)
        return optimizer

    for epoch in range(args.sft_epochs):
        planner.train()
        agents.train_program_stage("supervised", "vlabench", program,
            train_items, valid_set=valid_items, test_set=None, train_epoch_num=1,
            Optim=shared_optimizer, test_every_epoch=False)
        validation = evaluate_planner(planner, splits["validation"], runtime)
        key = checkpoint_key(dict(observed_success=validation["strict_plan_match"],
                                  goal_recall=validation.get("graph_pm", 0)),
                             None, valid=validation["valid"])
        if best is None or key > best:
            best = key
            planner.save_pretrained(str(path))
            _json({"stage": "solver-poi", "epoch": epoch, "checkpoint": path, "validation": validation})


def command_train_agent(args) -> None:
    """Canonical graph-first supervised -> joint reinforcement pipeline."""
    from .dataset_protocol import guard_training_dataset
    guard_training_dataset(args.planning_dir, getattr(args, 'output', None), resume=getattr(args, 'resume', None) or getattr(args,'resume_adapter',None))
    if (getattr(args,"constraint_profile","baseline")=="research_v1" or getattr(args,"research_rollout_manifest",None)) and not (Path(args.control_source)/"research_control.json").is_file():
        raise ValueError("Research agent training requires measured, explicitly segmented control data")
    if not args.two_stage:
        raise ValueError("train-agent requires --two-stage")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = _device(args.device)
    examples = load_planning_examples(args.planning_dir, limit=args.limit)
    splits = deterministic_split(examples, seed=args.seed)
    world = build_vlabench_world_graph("vlabench_agent_world")
    runtime = build_constraint_runtime(
        world,
        max_entities=args.max_entities,
        max_operations=args.max_operations,
        name_prefix="vlabench_agent",
    )
    loaders = _control_loaders(args)
    planner = _load_planner(args, runtime.vocabulary)
    controller = _controller(args, device)
    planner_optimizer = torch.optim.AdamW(
        (parameter for parameter in planner.parameters() if parameter.requires_grad),
        lr=args.rl_learning_rate,
    )
    controller_optimizer = torch.optim.AdamW(
        (parameter for parameter in controller.parameters() if parameter.requires_grad),
        lr=args.controller_learning_rate,
    )
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    runtime.vocabulary.save(output / "vocab.json")
    resume_stage = None
    resume_payload = None
    controller_rewarm_required = False
    start_rl_epoch = 0
    start_rl_round = 0
    resumed_round_metrics = []
    resumed_prior_best = None
    if args.resume:
        payload = load_joint_checkpoint(
            args.resume,
            planner=planner,
            controller=controller,
            runtime=runtime,
            planner_optimizer=planner_optimizer,
            controller_optimizer=controller_optimizer,
            map_location=device,
        )
        resume_payload = payload
        if payload.get("controller_migration_required"):
            controller_rewarm_required = True
            _status(
                "migrated legacy controller training semantics; the local action "
                "head will be rebuilt by controller warm-up"
            )
        if payload.get("controller_critic_migration_required"):
            _status(
                "migrated legacy unbounded controller critic; preserved the "
                "action policy"
            )
        resume_stage = payload["stage"]
        if resume_stage == "reinforcement":
            start_rl_epoch, start_rl_round, resumed_round_metrics = (
                _reinforcement_resume_position(payload, args.rl_rounds_per_epoch)
            )
            resumed_prior_best = payload.get("metrics", {}).get("prior_best")
        elif resume_stage != "supervised":
            raise ValueError(f"unknown standalone checkpoint stage {resume_stage!r}")

    if resume_stage is None:
        stage1 = create_stage1_program(runtime, planner, device=device)
        agents.train_program_stage("supervised", "vlabench", stage1,
            prepare_planner_program_examples(splits["train"], runtime),
            valid_set=prepare_planner_program_examples(splits["validation"], runtime),
            test_set=None,
            train_epoch_num=args.sft_epochs,
            Optim=lambda params: torch.optim.AdamW(params, lr=args.learning_rate),
            test_every_epoch=False,
        )
    if resume_stage is None or controller_rewarm_required:
        if (
            controller_rewarm_required
            and args.controller_warmup_steps <= 0
            and args.controller_epochs <= 0
        ):
            raise ValueError(
                "the resumed checkpoint requires controller migration; configure "
                "positive --controller-warmup-steps or --controller-epochs"
            )
        controller_metrics = {}
        if getattr(args,"warm_controller_from",None):
            from .research.checkpoint import clone_warmed_controller
            clone_warmed_controller(args.warm_controller_from,controller,controller_optimizer,runtime,args.control_source)
            controller_metrics={"cloned_warm_controller":args.warm_controller_from}
        elif args.controller_warmup_steps > 0:
            phases=[("segmented",loaders["train"],args.controller_warmup_steps)]
            if "warmup_official" in loaders:
                first=args.controller_warmup_steps//2
                phases=[("official",loaders["warmup_official"],first),
                        ("segmented",loaders["warmup_segmented"],args.controller_warmup_steps-first)]
            if getattr(args,"controller_warmup_units","batches")=="updates":
                from .research.control_warmup import warm_controller
                controller_metrics=warm_controller(controller,controller_optimizer,phases,output=output,device=device,
                    grad_accumulation=args.grad_accumulation,data_fingerprints=getattr(planner,"_research_data_fingerprints",{}))
            else:
                for name,loader,steps in phases:
                    controller_metrics[name]=train_controller_steps(controller,loader,controller_optimizer,
                        steps=steps,device=device,grad_accumulation=args.grad_accumulation)
        else:
            for epoch in range(args.controller_epochs):
                controller_metrics = train_controller_epoch(
                    controller,
                    loaders["train"],
                    controller_optimizer,
                    device=device,
                    grad_accumulation=args.grad_accumulation,
                )
        validation = {
            "planner": evaluate_planner(planner, splits["validation"], runtime),
            "controller": evaluate_controller(
                controller,
                loaders["validation"],
                device=device,
                max_batches=args.validation_limit,
            ),
        }
        prior_metrics = (
            dict(resume_payload.get("metrics", {}))
            if controller_rewarm_required and resume_payload is not None
            else {}
        )
        prior_metrics.update({"controller_train": controller_metrics, "validation": validation})
        checkpoint = save_joint_checkpoint(
            output / "agent_stage1.pt",
            planner=planner,
            controller=controller,
            planner_optimizer=planner_optimizer,
            controller_optimizer=controller_optimizer,
            runtime=runtime,
            stage="supervised",
            epoch=(
                int(resume_payload["epoch"])
                if controller_rewarm_required and resume_payload is not None
                else max(args.sft_epochs - 1, 0)
            ),
            metrics=prior_metrics,
        )
        _json({
            "stage": "supervised",
            "checkpoint": checkpoint,
            "controller_migrated": controller_rewarm_required,
            "validation": validation,
        })

    if resume_stage != "reinforcement":
        _enter_controller_reinforcement(
            controller_optimizer,
            learning_rate=args.controller_rl_learning_rate,
            reset_state=True,
        )
        _status(
            "controller optimizer entered PPO regime "
            f"lr={args.controller_rl_learning_rate:g}; BC moments reset"
        )
    tasks = list(PRIMITIVE_TASK_PATTERNS) if args.task == "all" else [args.task]
    descriptors = [{"task": task, "env_kwargs": {}} for task in tasks]
    evaluation_descriptors=descriptors
    if getattr(args,"research_rollout_manifest",None):
        from .research.experiments import rollout_descriptors
        descriptors=rollout_descriptors(args.research_rollout_manifest,"train")
        evaluation_descriptors=rollout_descriptors(args.research_rollout_manifest,"validation")
        if getattr(args,"research_eval_episodes_per_family",0):
            from .research.experiments import family_episodes
            evaluation_descriptors=family_episodes(evaluation_descriptors,args.research_eval_episodes_per_family,args.seed)
            args.eval_rollouts_per_task=1
    stage2 = create_stage2_program(
        runtime,
        planner,
        controller,
        planner_optimizer=planner_optimizer,
        controller_optimizer=controller_optimizer,
        env_factory=_factory(args.env_factory),
        controller_task_instructions=load_control_task_instructions(args.control_source),
        controller_camera_names=getattr(args, "controller_camera_names", None),
        supervised_examples=splits["train"],
        controller_anchor_loader=loaders["train"],
        device=device,
        num_samples=args.rl_num_samples,
        execute_horizon=args.execute_horizon,
        max_steps=args.max_steps,
        supervised_weight=args.rl_supervised_weight,
        controller_bc_weight=args.controller_bc_weight,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        ppo_clip=args.ppo_clip,
        ppo_epochs=args.ppo_epochs,
        ppo_max_log_ratio=args.ppo_max_log_ratio,
        ppo_target_action_log_ratio=args.ppo_target_kl,
        ppo_backtrack_factor=args.ppo_backtrack_factor,
        ppo_min_learning_rate=args.ppo_min_learning_rate,
        value_weight=args.value_weight,
        entropy_weight=args.entropy_weight,
        feasibility_weight=getattr(args, "feasibility_weight", 0.15),
        dagger_weight=getattr(args, "dagger_weight", 0.20),
        max_position_step=args.max_position_step,
        max_rotation_step=args.max_rotation_step,
        pick_approach_blend=args.pick_approach_blend,
        pick_grasp_distance=args.pick_grasp_distance,
        ik_tolerance=args.ik_tolerance,
        ik_max_steps=args.ik_max_steps,
        max_consecutive_ik_rejections=args.max_consecutive_ik_rejections,
        execution_assistance=args.execution_assistance,
        assistance_curriculum=getattr(args, "assistance_curriculum", "linear"),
        assistance_start=getattr(args, "assistance_start", 1.0),
        assistance_end=getattr(args, "assistance_end", 0.0),
        assist_components=getattr(args, "assist_components", "all"),
        shadow_dagger=getattr(args, "shadow_dagger", False),
        handover_distance=getattr(args, "handover_distance", None),
        hindsight_relabel=getattr(args, "hindsight_relabel", False),
        learning_progress=getattr(args, "learning_progress", False),
        progress_callback=_status,
    )
    fallback_path = None
    if resume_stage == "reinforcement" and resume_payload is not None:
        saved_fallback = resume_payload.get("metrics", {}).get("fallback_path")
        fallback_candidates = []
        if saved_fallback:
            fallback_candidates.append(Path(str(saved_fallback)))
        fallback_candidates.append(output / "agent_stage1_evaluated.pt")
        for candidate in fallback_candidates:
            if candidate.is_file():
                fallback_path = candidate.resolve()
                break
        if fallback_path is None:
            _status(
                "resume checkpoint has no available evaluated supervised fallback; "
                "a failed retention gate will abort without restoring an older policy"
            )
    if (
        args.eval_rollouts_per_task > 0
        and start_rl_epoch == 0
        and resume_stage != "reinforcement"
    ):
        baseline = stage2.evaluate_rollouts(
            evaluation_descriptors,
            rollouts_per_task=args.eval_rollouts_per_task,
            seed=args.seed + 100000,
        )
        preflight_eligible = reinforcement_preflight_eligible(
            baseline,
            min_success_rate=args.rl_preflight_min_success_rate,
            min_successful_tasks=args.rl_preflight_min_successful_tasks,
            min_positive_return_rate=args.rl_preflight_min_positive_return_rate,
            max_ik_truncation_rate=args.rl_preflight_max_ik_truncation_rate,
        )
        _json({
            "stage": "supervised-simulator-evaluation",
            "metrics": baseline,
            "preflight_eligible": preflight_eligible,
        })
        _print_task_audit_table(baseline)
        fallback_path = save_joint_checkpoint(
            output / "agent_stage1_evaluated.pt",
            planner=planner,
            controller=controller,
            planner_optimizer=planner_optimizer,
            controller_optimizer=controller_optimizer,
            runtime=runtime,
            stage="supervised",
            epoch=(
                int(resume_payload["epoch"])
                if resume_stage == "supervised" and resume_payload is not None
                else max(args.sft_epochs - 1, 0)
            ),
            metrics={
                "simulator_evaluation": baseline,
                "preflight_eligible": preflight_eligible,
            },
        )
        if not preflight_eligible:
            _json({
                "stage": "reinforcement-skipped",
                "reason": "VLABench controller preflight gate",
                "minimum_success_rate": args.rl_preflight_min_success_rate,
                "minimum_successful_tasks": args.rl_preflight_min_successful_tasks,
                "minimum_positive_return_rate": args.rl_preflight_min_positive_return_rate,
                "maximum_ik_truncation_rate": args.rl_preflight_max_ik_truncation_rate,
                "metrics": baseline,
            })
            return
    if args.rl_epochs == 0:
        return
    best_key = None
    best_path = None
    if resumed_prior_best is not None:
        candidate_path = Path(str(resumed_prior_best.get("path", "")))
        candidate_key = resumed_prior_best.get("key")
        if candidate_path.is_file() and isinstance(candidate_key, (list, tuple)):
            best_path = candidate_path.resolve()
            best_key = tuple(float(value) for value in candidate_key)
        else:
            _status("prior best reinforcement checkpoint metadata could not be restored")
    if (
        resume_stage == "reinforcement"
        and resume_payload is not None
        and "next_round" not in resume_payload
    ):
        if reinforcement_checkpoint_eligible(
            resume_payload["metrics"],
            min_success_rate=args.rl_min_success_rate,
            min_successful_tasks=args.rl_min_successful_tasks,
            max_ik_truncation_rate=args.rl_max_ik_truncation_rate,
        ):
            best_key = reinforcement_selection_key(resume_payload["metrics"])
            best_path = Path(args.resume).resolve()
        else:
            _status("resume checkpoint is not an eligible reinforcement best candidate")
    reinforcement_aborted = False
    for epoch in range(start_rl_epoch, args.rl_epochs):
        continuing_partial_epoch = epoch == start_rl_epoch and start_rl_round > 0
        round_metrics = list(resumed_round_metrics) if continuing_partial_epoch else []
        first_round = start_rl_round if continuing_partial_epoch else 0
        total_rl_rounds = max(1, args.rl_epochs * args.rl_rounds_per_epoch)
        for round_index in range(first_round, args.rl_rounds_per_epoch):
            current_progress = (epoch * args.rl_rounds_per_epoch + round_index) / total_rl_rounds
            if hasattr(stage2, "set_curriculum_progress"):
                stage2.set_curriculum_progress(current_progress)
            descriptor = descriptors[
                (epoch * args.rl_rounds_per_epoch + round_index) % len(descriptors)
            ]
            _status(
                f"reinforcement epoch={epoch + 1}/{args.rl_epochs} "
                f"round={round_index + 1}/{args.rl_rounds_per_epoch} "
                f"task={descriptor['task']}"
            )
            round_metrics.append(stage2.train_joint_epoch(
                [descriptor], rollouts_per_update=args.rollouts_per_update
            ))
            prior_best = None
            if best_path is not None and best_key is not None:
                prior_best = {"path": str(best_path), "key": list(best_key)}
            progress_checkpoint = save_joint_checkpoint(
                output / "agent_rl_progress.pt",
                planner=planner,
                controller=controller,
                planner_optimizer=planner_optimizer,
                controller_optimizer=controller_optimizer,
                runtime=runtime,
                stage="reinforcement",
                epoch=epoch,
                next_round=round_index + 1,
                metrics={
                    "rounds": round_metrics,
                    "prior_best": prior_best,
                    "fallback_path": str(fallback_path) if fallback_path is not None else None,
                },
            )
            _status(
                f"saved reinforcement progress checkpoint={progress_checkpoint} "
                f"next_round={round_index + 1}"
            )
        episode_count = sum(int(item["episodes"]) for item in round_metrics)
        training_metrics = {
            "rounds": round_metrics,
            "episodes": episode_count,
            "return": sum(float(item["return"]) * int(item["episodes"]) for item in round_metrics) / max(1, episode_count),
            "positive_return_rate": sum(
                float(item.get("positive_return_rate", float(float(item.get("return", 0.0)) > 1e-6)))
                * int(item["episodes"])
                for item in round_metrics
            ) / max(1, episode_count),
            "success_rate": sum(float(item["success_rate"]) * int(item["episodes"]) for item in round_metrics) / max(1, episode_count),
            "valid_rate": sum(float(item["valid_rate"]) * int(item["episodes"]) for item in round_metrics) / max(1, episode_count),
            "ik_failures": sum(int(item.get("ik_failures", 0)) for item in round_metrics),
            "ik_recoveries": sum(int(item.get("ik_recoveries", 0)) for item in round_metrics),
            "ik_truncation_rate": sum(float(item.get("ik_truncation_rate", 0.0)) * int(item["episodes"]) for item in round_metrics) / max(1, episode_count),
            "execution_complete_rate": sum(float(item.get("execution_complete_rate", 0.0)) * int(item["episodes"]) for item in round_metrics) / max(1, episode_count),
            "per_task": _aggregate_task_metrics(round_metrics),
        }
        training_metrics["successful_task_count"] = sum(
            int(item.get("successes", 0)) > 0
            for item in training_metrics["per_task"].values()
        )
        metrics = training_metrics
        if args.eval_rollouts_per_task > 0:
            metrics = {
                "training": training_metrics,
                "evaluation": stage2.evaluate_rollouts(
                    evaluation_descriptors,
                    rollouts_per_task=args.eval_rollouts_per_task,
                    seed=args.seed + 100000,
                ),
            }
        prior_best = None
        if best_path is not None and best_key is not None:
            prior_best = {"path": str(best_path), "key": list(best_key)}
        metrics["prior_best"] = prior_best
        metrics["fallback_path"] = (
            str(fallback_path) if fallback_path is not None else None
        )
        retention_eligible = True
        if args.eval_rollouts_per_task > 0:
            retention_eligible = reinforcement_preflight_eligible(
                metrics["evaluation"],
                min_success_rate=args.rl_preflight_min_success_rate,
                min_successful_tasks=args.rl_preflight_min_successful_tasks,
                min_positive_return_rate=args.rl_preflight_min_positive_return_rate,
                max_ik_truncation_rate=args.rl_preflight_max_ik_truncation_rate,
            )
        metrics["retention_eligible"] = retention_eligible
        checkpoint = save_joint_checkpoint(
            output / f"agent_rl_epoch_{epoch:03d}.pt",
            planner=planner,
            controller=controller,
            planner_optimizer=planner_optimizer,
            controller_optimizer=controller_optimizer,
            runtime=runtime,
            stage="reinforcement",
            epoch=epoch,
            metrics=metrics,
        )
        eligible = retention_eligible and reinforcement_checkpoint_eligible(
            metrics,
            min_success_rate=args.rl_min_success_rate,
            min_successful_tasks=args.rl_min_successful_tasks,
            max_ik_truncation_rate=args.rl_max_ik_truncation_rate,
        )
        key = reinforcement_selection_key(metrics)
        if eligible and (best_key is None or key > best_key):
            best_key, best_path = key, checkpoint
        _json({
            "stage": "reinforcement",
            "epoch": epoch,
            "checkpoint": checkpoint,
            "best_candidate_eligible": eligible,
            "retention_eligible": retention_eligible,
            "minimum_success_rate": args.rl_min_success_rate,
            "minimum_successful_tasks": args.rl_min_successful_tasks,
            "maximum_ik_truncation_rate": args.rl_max_ik_truncation_rate,
            "metrics": metrics,
        })
        if isinstance(metrics.get("evaluation"), dict):
            _print_task_audit_table(metrics["evaluation"])
        if not retention_eligible:
            restore_path = best_path or fallback_path
            if restore_path is not None:
                load_joint_checkpoint(
                    restore_path,
                    planner=planner,
                    controller=controller,
                    runtime=runtime,
                    planner_optimizer=planner_optimizer,
                    controller_optimizer=controller_optimizer,
                    map_location=device,
                )
            _json({
                "stage": "reinforcement-aborted",
                "reason": "fixed-seed evaluation lost task signal or controller feasibility",
                "rejected_checkpoint": checkpoint,
                "restored_checkpoint": restore_path,
                "minimum_positive_return_rate": args.rl_preflight_min_positive_return_rate,
                "maximum_ik_truncation_rate": args.rl_preflight_max_ik_truncation_rate,
                "metrics": metrics["evaluation"],
            })
            reinforcement_aborted = True
            break
    if best_path is not None:
        payload = load_joint_checkpoint(
            best_path,
            planner=planner,
            controller=controller,
            runtime=runtime,
            planner_optimizer=planner_optimizer,
            controller_optimizer=controller_optimizer,
            map_location=device,
        )
        selected = save_joint_checkpoint(
            output / "agent_rl_best.pt",
            planner=planner,
            controller=controller,
            planner_optimizer=planner_optimizer,
            controller_optimizer=controller_optimizer,
            runtime=runtime,
            stage="reinforcement",
            epoch=int(payload["epoch"]),
            metrics=payload.get("metrics", {}),
        )
        _json({"stage": "reinforcement-best", "checkpoint": selected, "source": best_path})
    elif not reinforcement_aborted:
        _json({
            "stage": "reinforcement-best-skipped",
            "reason": "no epoch met all success, task-coverage, and IK-feasibility gates",
            "minimum_success_rate": args.rl_min_success_rate,
            "minimum_successful_tasks": args.rl_min_successful_tasks,
            "maximum_ik_truncation_rate": args.rl_max_ik_truncation_rate,
        })


# metadata is privileged: per-episode scene metadata and the oracle task bind the world LCs (see official_protocol).
OFFICIAL_KNOWLEDGE = ("grammar", "causal", "official", "metadata")


def official_constraints(args) -> str:
    """The official protocol's decoder from ``--knowledge`` (``grammar``, ``causal`` or ``official``).

    ``--constraints`` is its alias. ``official`` is ``causal`` with image perception, which
    ``apply_research_arguments`` has already turned on.
    """
    knowledge, constraints = getattr(args, "knowledge", None), getattr(args, "constraints", "none")
    if knowledge is None:
        return constraints
    if knowledge not in OFFICIAL_KNOWLEDGE:
        raise ValueError("--protocol official shows no entity table and no task, so --knowledge must be grammar, "
                         f"causal or official, not {knowledge!r}")
    if knowledge in ("official", "metadata"):
        if constraints not in ("none", "causal"):
            raise ValueError(f"--knowledge {knowledge} decodes with the causal rules; it conflicts with --constraints {constraints}")
        return "causal"
    if constraints not in ("none", knowledge):
        raise ValueError(f"--knowledge {knowledge} conflicts with --constraints {constraints}")
    return knowledge


def perception_calibration(args) -> str:
    source = getattr(args, "perception_calibration_data", None)
    return "fixed default threshold" if source is None else f"fit on {Path(source).resolve()}"


def official_perception_options(args):
    """Image perception under the official protocol, or ``None``; refuses what the protocol does not allow.

    Perception sees only the official inputs and no entity table (``official/perception_observations.py``).
    Its threshold is either the fixed default or fit on a training dataset that ``dataset_protocol``
    proves disjoint from the official episodes. Task identity never enters: no task-level rule is used.
    """
    if getattr(args, "task_identity", None) is not None:
        raise ValueError("--protocol official shows no task: omit --task-identity (the oracle task is not an input, "
                         "and no task-level rule runs under this protocol)")
    from test_regr.VLABenchAgentInterface.research.config import default_perception_options
    profile = getattr(args, "constraint_profile", "baseline")
    options = default_perception_options()
    import math
    policy = getattr(args, 'official_perception_policy', 'soft')
    weight = getattr(args, 'official_perception_weight', 0.5)
    verifier = getattr(args, 'perception_verifier_model', None)
    if policy not in ('legacy', 'soft') or not math.isfinite(weight) or not 0 <= weight <= 2:
        raise ValueError('invalid official perception policy or preference weight (must be in [0, 2])')
    if verifier and (options is None or policy != 'soft'):
        raise ValueError('a perception verifier requires soft image perception')
    if verifier and verifier == options['model_id']:
        raise ValueError('verification requires a different frozen perception model')
    if options is not None and policy == 'soft' and getattr(args, 'grounding_policy', None) is not None:
        raise ValueError('soft perception cannot enable hard research grounding; use legacy explicitly')
    if profile == "research_v1" and options is None:
        raise ValueError("--protocol official runs research_v1 only as image perception; drop --research-perception off")
    if options is None:
        return None
    if args.constraints not in ("grammar", "causal"):
        raise ValueError("image perception feeds the grammar DFA's LCs; add --knowledge grammar or causal")
    from test_regr.VLABenchAgentInterface.research.perception import PerceptionConfig
    source = getattr(args, "perception_calibration_data", None)
    if source is None and options["confidence"] != PerceptionConfig.confidence:
        raise ValueError("--perception-confidence differs from the fixed default; name the training data it was fit "
                         "on with --perception-calibration-data (never the official episodes)")
    if source is None and weight != 0.5:
        raise ValueError('a non-default perception preference weight requires --perception-calibration-data, never official episodes')
    if source is not None:
        from test_regr.VLABenchAgentInterface.dataset_protocol import assert_training_dataset
        assert_training_dataset(source)
    return options


def prompt_constraints_level(args):
    """The ``--prompt-constraints`` level, or ``None``; refuses anything that would enforce or observe the rules."""
    level = getattr(args, "prompt_constraints", None)
    if level is None:
        return None
    conflicts = [flag for flag, active in (
        ("--generation-mode graph", getattr(args, "generation_mode", None) == "graph"),
        # --no-dfa-official itself sets --knowledge grammar; the frozen path has no DFA for it to select.
        ("--knowledge", getattr(args, "knowledge", None) is not None and not getattr(args, "no_dfa_official", False)),
        ("--constraints", getattr(args, "constraints", "none") != "none"),
        ("--task-identity", getattr(args, "task_identity", None) is not None),
        ("--task-classifier", getattr(args, "task_classifier", None) is not None),
        ("--press-question", getattr(args, "press_question", False)),
        ("--scene-ids", getattr(args, "scene_ids", False)),
        ("--pattern-first", getattr(args, "pattern_first", False)),
        ("--hmm", getattr(args, "hmm", None)),
        ("--official-disable-formula", getattr(args, "official_disable_formula", None)),
        ("--research-disable-formula", getattr(args, "research_disable_formula", None)),
        ("--constraint-profile research_v1", getattr(args, "constraint_profile", "baseline") != "baseline"),
        ("--grounding-policy", getattr(args, "grounding_policy", None)),
        ("--perception-cache", getattr(args, "perception_cache", None)),
    ) if active]
    if conflicts:
        raise ValueError("--prompt-constraints only states the rules in the prompt, with no DFA, perception or extra "
                         f"model calls; omit {', '.join(conflicts)}")
    return level


def official_metadata_policy(args, examples):
    """``items -> bound world policy`` for ``--knowledge metadata`` under the official protocol (privileged).

    The task level with the oracle task binds each episode's scene configuration, as the internal protocol's
    ``--knowledge metadata`` does. The episode is found by its number-labeled image, the last image of its items.
    Policy ids are the entity-table ids, assumed equal to the image tags.
    """
    from types import SimpleNamespace
    from test_regr.VLABenchAgentInterface.planner_context import planner_context
    from test_regr.VLABenchAgentInterface.official.official_protocol import DFA_MAX_OPERATIONS
    apply_knowledge_argument(SimpleNamespace(knowledge="metadata", task_identity=None,
                                             observation_mode="metadata-assisted"))
    planning = {example.episode_id: example for example in load_planning_examples(
        args.planning_dir, observation_mode="metadata-assisted", correct_density=getattr(args, "correct_density", True))}
    missing = [example.episode_id for example in examples if example.episode_id not in planning]
    if missing:
        raise ValueError(f"--knowledge metadata needs the scene configuration of {missing[:3]}")
    by_mask = {str(example.mask_path): planning[example.episode_id] for example in examples}
    world = build_vlabench_world_graph("vlabench_official_metadata_world")
    # ReachablePlanDFA checks concrete action histories. Avoid enumerating
    # every skill subset for optional token-level pruning at the full horizon.
    runtime = build_constraint_runtime(world, max_entities=64, max_operations=DFA_MAX_OPERATIONS,
                                       annotate_history=False,
                                       name_prefix="vlabench_official_metadata")

    def policy(items):
        mask = str([value for kind, value in items if kind == "image"][-1])
        return runtime.dfa_for("vlabench", planner_context("vlabench", by_mask[mask]))
    return policy


@agents.native_stage("evaluation", "vlabench")
def command_evaluate_official(args) -> None:
    """Standard VLABench VLM-planning protocol: every episode, official prompt and scoring."""
    prompt_level = prompt_constraints_level(args)
    from test_regr.VLABenchAgentInterface.official.prompt_constraints import EPISODE_LEVELS
    metadata_dfa = getattr(args, "knowledge", None) == "metadata"
    args.constraints = official_constraints(args)
    # Prompt constraints are told to the model, so even an official default level observes nothing here.
    perception_options = None if prompt_level else official_perception_options(args)
    if args.resume_adapter or args.vocab:
        raise ValueError("--protocol official evaluates a frozen base VLM; omit --resume-adapter and --vocab")
    if getattr(args, "observation_mode", "visual") != "visual":
        raise ValueError("--protocol official uses the dataset's images and instruction only")
    if args.few_shot_num < 0 or args.max_new_tokens <= 0:
        raise ValueError("--few-shot-num must be nonnegative and --max-new-tokens positive")
    if (args.press_question or args.hmm or args.scene_ids or args.pattern_first) and args.constraints == "none":
        raise ValueError("--press-question, --scene-ids and --hmm extend the grammar DFA; add --knowledge grammar")
    from test_regr.VLABenchAgentInterface.native_planning import FrozenNativePlanner
    from test_regr.VLABenchAgentInterface.official.official_protocol import (
        DFA_MAX_OPERATIONS, load_official_examples, make_grammar_dfa_generator, make_vlm_generator, run_official_protocol,
    )
    examples = load_official_examples(args.planning_dir, tasks=args.tasks, limit=args.limit,
                                      correct_density=getattr(args, "correct_density", True))
    standard = args.limit is None and not args.tasks and not prompt_level and not metadata_dfa
    episode_policy = None
    if metadata_dfa:
        if args.press_question or args.scene_ids or args.pattern_first or args.hmm or perception_options is not None:
            raise ValueError("--knowledge metadata binds the scene metadata; omit the model questions, --hmm and "
                             "image perception")
        episode_policy = official_metadata_policy(args, examples)
        print("[official-vlm] --knowledge metadata binds each episode's scene metadata and oracle task (privileged); "
              "the report is marked standard=false", flush=True)
    if args.limit is not None or args.tasks:
        print("[official-vlm] --limit/--tasks select a subset; the report is marked standard=false", flush=True)
    prompt_record = None
    if prompt_level:
        from test_regr.VLABenchAgentInterface.official.prompt_constraints import (
            prompt_constraints_record, prompt_constraints_text,
        )
        prompt_record = prompt_constraints_record(prompt_level, prompt_constraints_text(
            prompt_level, grammar_profile="benchmark", max_operations=DFA_MAX_OPERATIONS))
        print("[official-vlm] --prompt-constraints changes the official prompt; the report is marked standard=false", flush=True)
    episode_facts = None
    if prompt_level in EPISODE_LEVELS:
        # Privileged: the facts come from each episode's scene configuration (entity table, simulator metadata)
        # and oracle task, which the official protocol does not give. Their object ids are the entity-table ids.
        from test_regr.VLABenchAgentInterface.official.prompt_metadata import episode_facts_for
        planning = {example.episode_id: example for example in load_planning_examples(
            args.planning_dir, observation_mode="metadata-assisted", correct_density=getattr(args, "correct_density", True))}
        missing = [example.episode_id for example in examples if example.episode_id not in planning]
        if missing:
            raise ValueError(f"--prompt-constraints {prompt_level} needs the scene configuration of {missing[:3]}")
        episode_facts = lambda example: episode_facts_for(planning[example.episode_id])
        print(f"[official-vlm] --prompt-constraints {prompt_level} adds each episode's scene-metadata facts "
              "(privileged)", flush=True)
    planner = FrozenNativePlanner.load(args.planner_model, load_in_4bit=args.load_in_4bit)
    model_label = Path(str(args.planner_model)).name or "model"
    cot_label = "_cot" if args.with_cot else ""
    grammar = args.constraints in ("grammar", "causal")
    causal = args.constraints == "causal"
    perception = None
    perception_verifier = None
    perception_policy = getattr(args, 'official_perception_policy', 'soft')
    perception_weight = getattr(args, 'official_perception_weight', 0.5)
    grounding_policy = getattr(args, "grounding_policy", None)  # None: no research grounding formula (opt-in)
    if perception_options is not None:
        from test_regr.VLABenchAgentInterface.research.perception import ImagePerceptionModel, PerceptionConfig
        # The same frozen VLM perceives when it is the planner model; no second copy is loaded.
        shared = perception_options["model_id"] == str(args.planner_model)
        if shared:
            perception_options = {**perception_options, "load_in_4bit": args.load_in_4bit}
        config = PerceptionConfig(**perception_options)
        perception = (ImagePerceptionModel(planner.model, planner.processor, config) if shared
                      else ImagePerceptionModel.load(config))
        if getattr(args, "perception_cache", None):
            cached = perception.attach_disk_cache(args.perception_cache)
            print(f"[official-vlm] perception cache {args.perception_cache}: {cached} replies", flush=True)
        verifier_model = getattr(args, 'perception_verifier_model', None)
        if verifier_model:
            if verifier_model == perception_options['model_id']:
                raise ValueError('verification requires a different frozen perception model')
            perception_verifier = ImagePerceptionModel.load(PerceptionConfig(**{**perception_options, 'model_id': verifier_model}))
            if getattr(args, 'perception_cache', None):
                perception_verifier.attach_disk_cache(args.perception_cache)
    disabled_official = tuple(sorted(set(getattr(args, "official_disable_formula", None) or ())))
    disabled_research = tuple(sorted(set(getattr(args, "research_disable_formula", None) or ())))
    if disabled_official and not grammar:
        raise ValueError("--official-disable-formula needs --knowledge grammar or causal")
    disabled_label = "".join(f"-{name}" for name in disabled_official + disabled_research)
    hmm, hmm_digest = None, None
    if args.hmm:
        from test_regr.VLABenchAgentInterface.official.official_hmm import load_hmm
        hmm, hmm_digest = load_hmm(args.hmm, planner)
    decoding = "greedy"
    if grammar:
        from test_regr.VLABenchAgentInterface.official.official_hmm import decoding_label
        decoding = decoding_label(hmm_digest, args.hmm_weight) + ("+press-question" if args.press_question else "") + ("+scene-ids" if args.scene_ids else "") + ("+pattern-first" if args.pattern_first else "") + ("+causal" if causal else "") + (("+image-perception-" + perception_policy + ("-verified" if perception_verifier is not None else "") + (f"-{grounding_policy}" if grounding_policy else "")) if perception is not None else "") + disabled_label
    suffix = ("_causal" if causal else "_grammar" if grammar else "") + ("_press" if args.press_question else "") + ("_scene" if args.scene_ids else "") + ("_pattern" if args.pattern_first else "") + ("_hmm" if args.hmm else "") + (("_perception" + (f"_{grounding_policy}" if grounding_policy else "")) if perception is not None else "")
    if perception is not None:
        suffix += '_' + perception_policy + ('_verified' if perception_verifier is not None else '')
    if metadata_dfa:
        decoding += "+metadata-world-policy-nonstrict"
        suffix += "_metadata"
    if prompt_level:
        decoding = f"greedy+prompt-constraints-{prompt_level}"
        suffix += f"_prompt_{prompt_level}"
    output_dir = agents.run_output(
        args.official_output_dir or Path("official_vlm_results") / f"{model_label}_{args.few_shot_num}shot{cot_label}{suffix}"
    )
    generate = (make_grammar_dfa_generator(planner, args.max_new_tokens, press_question=args.press_question, scene_ids=args.scene_ids,
                                           pattern_first=args.pattern_first,
                                           hmm=hmm, weight=args.hmm_weight, causal=causal, perception=perception,
                                           disabled_formulas=disabled_research,
                                           grounding_policy=grounding_policy,
                                           perception_policy=perception_policy, perception_weight=perception_weight,
                                           perception_verifier=perception_verifier,
                                           disabled_official_formulas=disabled_official,
                                           episode_policy=episode_policy) if grammar
                else make_vlm_generator(planner, args.max_new_tokens))
    summary = run_official_protocol(
        examples, generate, output_dir=output_dir,
        model_name=str(args.planner_model), few_shot_num=args.few_shot_num, with_cot=args.with_cot,
        seed=args.seed, standard=standard, decoding=decoding, prompt_constraints=prompt_record,
        episode_facts=episode_facts,
        perception=None if perception is None else {
            "inputs": "unlabeled image, number-labeled image, instruction; no entity table",
            "config": perception_options, "fingerprint": perception.config.fingerprint,
            "constraint_policy": perception_policy, "preference_weight": perception_weight,
            "verifier_model": getattr(args, 'perception_verifier_model', None),
            "verifier_fingerprint": None if perception_verifier is None else perception_verifier.config.fingerprint,
            "grounding_policy": grounding_policy, "calibration": perception_calibration(args)})
    _json(summary | {"output_dir": str(output_dir), "load_in_4bit": args.load_in_4bit,
                     "max_new_tokens": args.max_new_tokens}
          | ({"dfa_constrained": False} if prompt_level else {}))


def command_fit_task_classifier(args) -> None:
    """Fit the learned task concept on the training split only and report held-out accuracy."""
    from .dataset_protocol import guard_training_dataset
    guard_training_dataset(args.planning_dir, getattr(args, 'output', None), resume=getattr(args, 'resume', None))
    examples = load_planning_examples(args.planning_dir, limit=args.limit)
    splits = deterministic_split(examples, seed=args.seed)
    classifier = fit_task_classifier(splits["train"], seed=args.seed)
    for name in ("validation", "test"):
        classifier.assert_disjoint(splits[name])
    classifier.save(args.out)
    _json({"classifier": str(args.out), "classes": len(classifier.classes), "train_examples": len(splits["train"]),
           **{name: task_accuracy(classifier, splits[name]) for name in ("validation", "test")}})


def command_evaluate_planner(args) -> None:
    prompt_level = prompt_constraints_level(args)
    anonymous = getattr(args, "no_dfa_official", False)
    if anonymous and getattr(args, "protocol", "internal") == "official":
        raise ValueError("--protocol official already shows no object names, and --no-dfa-official would select its "
                         "grammar DFA; use one of them")
    if anonymous and args.generation_mode == "graph":
        raise ValueError("--no-dfa-official uses no DFA; omit --generation-mode graph")
    if getattr(args, "protocol", "internal") == "official":
        return command_evaluate_official(args)
    from test_regr.VLABenchAgentInterface.official.prompt_constraints import EPISODE_LEVELS
    if prompt_level in EPISODE_LEVELS:
        if getattr(args, "observation_mode", "visual") != "visual" or args.generation_mode == "graph":
            raise ValueError(f"--prompt-constraints {prompt_level} selects the metadata observations and the frozen "
                             "VLM itself; omit --observation-mode and --generation-mode graph")
        # The stated facts are grounded from the scene metadata, as --knowledge metadata would ground them.
        args.observation_mode = "metadata-assisted"
    observation_mode = getattr(args, "observation_mode", "visual")
    from test_regr.VLABenchAgentInterface.repair_density_labels import REPAIR_REVISION
    correct_density = getattr(args, "correct_density", True)
    reference_labels = REPAIR_REVISION if correct_density else "as-stored"
    knowledge = apply_knowledge_argument(args)
    # Omitted --generation-mode: without a DFA, these options run on the frozen VLM.
    args.generation_mode = args.generation_mode or ("frozen-vlm" if prompt_level or anonymous else "graph")
    if args.generation_mode == "frozen-vlm":
        if getattr(args,"constraint_profile","baseline")=="research_v1":
            raise ValueError("Unconstrained frozen-vlm generation does not enforce research_v1; select graph generation")
        if observation_mode != "visual" and prompt_level not in EPISODE_LEVELS:
            raise ValueError("frozen-vlm evaluation uses visual observation mode; metadata-assisted requires graph generation")
        if args.resume_adapter or args.vocab:
            raise ValueError("frozen-vlm evaluation loads only the base VLM; omit --resume-adapter and --vocab")
        if args.max_new_tokens <= 0:
            raise ValueError("--max-new-tokens must be positive")
        from test_regr.VLABenchAgentInterface.dataset import load_scene_planning_examples
        from test_regr.VLABenchAgentInterface.native_planning import FrozenNativePlanner
        from test_regr.VLABenchAgentInterface.prompt_protocol import planner_input_protocol
        examples = load_scene_planning_examples(
            args.planning_dir, limit=args.limit, observation_mode=observation_mode, correct_density=correct_density)
        splits = deterministic_split(examples, seed=args.seed)
        eval_examples = examples if args.split == "all" else splits[args.split]
        if getattr(args, "dimension", None):
            dim_str = args.dimension.lower()
            eval_examples = [
                e for e in eval_examples
                if (getattr(e, "dimension", None) and dim_str in str(e.dimension).lower())
                or (getattr(e, "task", None) and dim_str in str(e.task).lower())
            ]
        prompt_record = None
        if prompt_level:
            from test_regr.VLABenchAgentInterface.official.prompt_constraints import (
                prompt_constraints_record, prompt_constraints_text,
            )
            # The frozen planner's raw prompt lists the "world" skills, so the rules are worded for them.
            prompt_record = prompt_constraints_record(prompt_level, prompt_constraints_text(
                prompt_level, grammar_profile="world", max_operations=args.max_operations))
        stated = None if prompt_record is None else prompt_record["text"]
        if prompt_level in EPISODE_LEVELS:
            from test_regr.VLABenchAgentInterface.official.prompt_metadata import episode_prompt_text
            rules, stated = prompt_record["text"], lambda example: episode_prompt_text(rules, example)
            prompt_record = {**prompt_record, "episode_facts": "per episode, after the rules"}
        planner = FrozenNativePlanner.load(args.planner_model, load_in_4bit=args.load_in_4bit)
        result = evaluate_planner(planner, eval_examples,
                                  generation_mode="frozen-vlm", max_new_tokens=args.max_new_tokens,
                                  **({"prompt_constraints": stated} if stated is not None else {}))
        _json(result | {"reference_labels": reference_labels, "generation_mode": "frozen-vlm", "planner_model": args.planner_model,
                        "dfa_constrained": False, "max_new_tokens": args.max_new_tokens,
                        "observation_mode": observation_mode,
                        # No constraint group is active: any rules reach the model only as prompt text.
                        "knowledge": None if prompt_level or anonymous else knowledge,
                        "task_identity": None if prompt_level or anonymous else default_task_identity(),
                        "no_dfa_official": anonymous, "planner_input_protocol": planner_input_protocol(),
                        **({"prompt_constraints": prompt_record} if prompt_record else {})})
        return
    if not args.resume_adapter:
        raise ValueError("graph evaluation requires --resume-adapter with trained graph-decoder weights; "
                         "use --generation-mode frozen-vlm for the unconstrained pretrained VLM baseline")
    examples = load_planning_examples(
        args.planning_dir, limit=args.limit, observation_mode=observation_mode, correct_density=correct_density)
    splits = deterministic_split(examples, seed=args.seed)
    eval_examples = examples if args.split == "all" else splits[args.split]
    if getattr(args, "dimension", None):
        dim_str = args.dimension.lower()
        eval_examples = [
            e for e in eval_examples
            if (getattr(e, "dimension", None) and dim_str in str(e.dimension).lower())
            or (getattr(e, "task", None) and dim_str in str(e.task).lower())
        ]
    if uses_predicted_task():
        eval_examples = predict_tasks(eval_examples, args.task_classifier, observation_mode=observation_mode)
    world = build_vlabench_world_graph("vlabench_eval_world")
    vocabulary = PlanVocabulary.load(args.vocab) if args.vocab else PlanVocabulary.from_world(world, args.max_entities)
    runtime = build_constraint_runtime(world, max_entities=vocabulary.max_entities, max_operations=args.max_operations, name_prefix="vlabench_eval")
    if runtime.vocabulary.checksum != vocabulary.checksum:
        raise ValueError("loaded vocabulary differs from the graph-derived runtime vocabulary")
    planner = _load_planner(args, runtime.vocabulary)
    _json(evaluate_planner(planner, eval_examples, runtime)
          | {"reference_labels": reference_labels, "generation_mode": "graph", "dfa_constrained": True, "observation_mode": observation_mode,
             "knowledge": knowledge, "task_identity": default_task_identity()})


def _factory(value: str):
    module_name, separator, function_name = value.partition(":")
    if not separator:
        raise ValueError("environment factory must use module:function syntax")
    return getattr(importlib.import_module(module_name), function_name)


def command_diagnose_controller(args) -> None:
    """Evaluate existing weights without planner loading, migration, or training."""
    if __package__:
        from .simulation.replay import replay_heldout_demo
    else:
        from test_regr.VLABenchAgentInterface.simulation.replay import replay_heldout_demo

    if args.max_batches <= 0 or args.replay_steps <= 0 or args.execute_horizon <= 0:
        raise ValueError("diagnostic batch and step limits must be positive")

    device = _device(args.device)
    controller = _controller(args, device)
    payload = lifecycle.load_checkpoint(args.checkpoint, map_location="cpu", weights_only=False)
    configuration = payload.get("controller_configuration", {})
    if configuration and configuration.get("action_representation_version", 1) != controller.action_representation_version:
        raise ValueError("diagnostics requires a checkpoint with the current local-delta action representation")
    weights = payload.get("controller", payload.get("model"))
    if weights is None:
        raise ValueError("checkpoint contains neither controller nor model weights")
    from .training import _load_controller_state_dict
    _load_controller_state_dict(controller, weights)
    loaders = _control_loaders(args)
    tasks = list(PRIMITIVE_TASK_PATTERNS) if args.task == "all" else [args.task]
    parts = dict(zip(tasks, loaders[args.split].dataset.datasets))
    result = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_controller_configuration": configuration,
        "current_behavior_cloning_version": controller.behavior_cloning_version,
        "split": args.split,
        "offline_per_task": {
            task: evaluate_controller(controller, DataLoader(part, batch_size=args.batch_size,
                shuffle=False, num_workers=args.workers), device=device, max_batches=args.max_batches)
            for task, part in parts.items()
        },
        "max_batches_per_task": args.max_batches,
        "replay": {"status": "unavailable", "reason": "requires a held-out replay manifest and full scene restorer"},
    }
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Persist offline evidence even if simulator setup fails later.
    report_path = output / "diagnostics.json"
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.replay_manifest:
        if not args.replay_restore or not args.camera_map:
            raise ValueError("replay requires --replay-restore module:function and --camera-map JSON")
        manifest = json.loads(Path(args.replay_manifest).read_text(encoding="utf-8"))
        camera_mapping = json.loads(Path(args.camera_map).read_text(encoding="utf-8"))
        restore = _factory(args.replay_restore)
        env_factory = _factory(args.env_factory)
        result["replay"] = []
        for index, descriptor in enumerate(manifest):
            task = descriptor["task"]
            part = parts[task]
            dataset = part.dataset
            episode = int(descriptor["episode_index"])
            if not any(dataset.index[item][0] == episode for item in part.indices):
                raise ValueError(f"episode {episode} for {task} is not in the selected held-out split")
            descriptor = {**descriptor, "env_kwargs": {**descriptor.get("env_kwargs", {}), "task": task}}
            replay = replay_heldout_demo(controller, dataset, descriptor,
                env_factory=env_factory, restore=restore, camera_mapping=camera_mapping,
                output_dir=output / f"replay-{index}", device=device, steps=args.replay_steps,
                execute_horizon=min(args.execute_horizon, args.action_horizon))
            result["replay"].append({"task": task, **replay})
            report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _json({"report": str(report_path), **result})


def measure_rollouts(runtime, planner, controller, source, device, repeats, seed, *, start=0, stop=None):
    """Evaluate the ten primitive families on matched scenes without assisted execution."""
    from .simulation.environment import create_environment
    if not source or repeats <= 0:
        raise ValueError("Measured rollouts require the training control source and a positive repeat count")
    tasks = list(PRIMITIVE_TASK_PATTERNS)
    stop = len(tasks) if stop is None else stop
    if not 0 <= start < stop <= len(tasks):
        raise ValueError("Invalid rollout task range")
    planner.eval()
    controller.eval()
    program = create_stage2_program(
        runtime, planner, controller, planner_optimizer=None, controller_optimizer=None,
        env_factory=create_environment, controller_task_instructions=load_control_task_instructions(source),
        execute_horizon=4, max_steps=400, device=device, execution_assistance="off",
    )

    def observe(descriptor, scene_seed, outcome):
        fields = dict(task=descriptor["task"], seed=scene_seed, success=bool(outcome.success),
                      valid=bool(outcome.valid), steps=outcome.steps, reason=outcome.termination_reason,
                      ik_failures=outcome.ik_failures, ik_recoveries=outcome.ik_recoveries,
                      elapsed=outcome.elapsed_seconds)
        lifecycle._notify("rollout", **fields)
        _json(fields)

    scores = program.evaluate_rollouts(
        [{"task": task, "env_kwargs": {}} for task in tasks[start:stop]],
        # Preserve the global task offsets used by evaluate_rollouts across workers.
        rollouts_per_task=repeats, seed=seed + 1009 * start, assistance=False, episode_observer=observe,
    )
    _json(scores)


def command_rollout(args) -> None:
    device = _device(args.device)
    vocabulary = PlanVocabulary.load(args.vocab)
    world = build_vlabench_world_graph("vlabench_rollout_world")
    runtime = build_constraint_runtime(world, max_entities=vocabulary.max_entities, max_operations=args.max_operations, name_prefix="vlabench_rollout")
    if runtime.vocabulary.checksum != vocabulary.checksum:
        raise ValueError("loaded vocabulary differs from the graph-derived runtime vocabulary")
    planner = _load_planner(args, runtime.vocabulary)
    controller = _controller(args, device)
    if args.agent_checkpoint:
        payload = load_joint_checkpoint(
            args.agent_checkpoint,
            planner=planner,
            controller=controller,
            runtime=runtime,
            map_location=device,
        )
        if payload.get("controller_migration_required"):
            raise ValueError(
                "agent checkpoint requires controller re-warm; resume it with "
                "train-agent before rollout"
            )
    elif args.controller_checkpoint:
        load_checkpoint(args.controller_checkpoint, model=controller, map_location=device)
    else:
        raise ValueError("rollout requires --agent-checkpoint or --controller-checkpoint")
    if getattr(args, "simulator_rollouts", None) is not None:
        measure_rollouts(runtime, planner, controller, args.control_source, device, args.simulator_rollouts, args.seed, start=getattr(args, "rollout_start", 0), stop=getattr(args, "rollout_stop", None))
        return
    if getattr(args,"research_rollout_manifest",None):
        from .research.experiments import rollout_descriptors,family_episodes
        if not args.control_source:raise ValueError("Manifest rollouts require the trained controller instruction vocabulary")
        descriptors=rollout_descriptors(args.research_rollout_manifest,args.research_rollout_split)
        if args.research_eval_episodes_per_family:
            descriptors=family_episodes(descriptors,args.research_eval_episodes_per_family,args.seed)
        evaluation=create_stage2_program(runtime,planner,controller,
            planner_optimizer=torch.optim.SGD((p for p in planner.parameters() if p.requires_grad),lr=0.),
            controller_optimizer=torch.optim.SGD((p for p in controller.parameters() if p.requires_grad),lr=0.),
            env_factory=_factory(args.env_factory),controller_task_instructions=load_control_task_instructions(args.control_source),
            execute_horizon=args.execute_horizon,max_steps=args.max_steps,device=device,execution_assistance="off")
        result=evaluation.evaluate_rollouts(descriptors,rollouts_per_task=1,seed=args.seed)
        _json({"measured_end_to_end_success":(result.get("research") or {}).get("measured_end_to_end_success"),
            "split":args.research_rollout_split,"research_evaluation_override":getattr(planner,"research_evaluation_override",False),**result})
        return
    env = _factory(args.env_factory)(**json.loads(args.env_kwargs))
    agent = HierarchicalVLABenchAgent(planner, controller, runtime, device=device,
        controller_task_instructions=load_control_task_instructions(args.control_source) if args.control_source else None)
    result = agent.rollout(env, args.instruction, max_steps=args.max_steps)
    _json({
        "reward": result.reward,
        "plans": len(result.plans),
        "actions": len(result.actions),
        "plan_validity": [decision.valid for decision in result.plans],
    })


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DomiKnowS hierarchical VLABench agent")
    agents.agent_arguments(parser)
    sub = parser.add_subparsers(dest="command", required=True)

    download = sub.add_parser("download", help="download processed planning and LeRobot datasets")
    download.add_argument("--planning-dir", required=True)
    download.add_argument("--control-dir", required=True)
    download.add_argument("--token", default=None)
    download.add_argument(
        "--max-workers", type=int, default=1,
        help="parallel Hugging Face file downloads (default: 1 to avoid rate limits)",
    )
    download.add_argument("--retries", type=int, default=8, help="retries for HTTP 429 and transient failures")
    download.add_argument("--retry-delay", type=float, default=5.0, help="initial exponential backoff in seconds")
    download.set_defaults(handler=command_download)

    inspect = sub.add_parser("inspect", help="validate local dataset schemas")
    inspect.add_argument("--planning-dir")
    inspect.add_argument("--control-source")
    inspect.add_argument("--task")
    inspect.add_argument("--limit", type=int, default=10)
    inspect.set_defaults(handler=command_inspect)

    vocab = sub.add_parser("build-vocab")
    vocab.add_argument("--planning-dir", required=True)
    vocab.add_argument("--output", required=True)
    vocab.add_argument("--max-entities", type=int, default=64)
    vocab.add_argument("--limit", type=int)
    vocab.set_defaults(handler=command_build_vocab)

    def control_options(command):
        command.add_argument("--control-source", required=True)
        command.add_argument("--task", choices=["all", *PRIMITIVE_TASK_PATTERNS], default="all")
        command.add_argument("--output", required=True)
        command.add_argument("--device")
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--limit", type=int)
        command.add_argument("--epochs", type=int, default=20)
        command.add_argument("--batch-size", type=int, default=8)
        command.add_argument("--workers", type=int, default=0)
        command.add_argument("--video-decoder-cache-size", type=int, default=8)
        command.add_argument("--learning-rate", type=float, default=3e-4)
        command.add_argument("--grad-accumulation", type=int, default=4)
        command.add_argument("--action-horizon", type=int, default=16)
        command.add_argument("--max-views", type=int, default=4)
        command.add_argument("--hidden-dim", type=int, default=256)
        command.add_argument("--vision-model", default="google/siglip-base-patch16-224")
        command.add_argument("--image-size", type=int, default=None, help="Input image resolution for controller vision encoder (defaults to model config)")
        command.add_argument("--tiny-vision", action="store_true")
        command.add_argument("--vision-dim", type=int, default=64)
        command.add_argument("--resume")

    controller = sub.add_parser("train-controller")
    controller.add_argument("--controller-steps", type=int, help="Run the native BC warm-up schedule in minibatches")
    control_options(controller)
    controller.set_defaults(handler=command_train_controller)

    def planner_options(command):
        command.add_argument("--planning-dir", required=True)
        command.add_argument("--planner-model", default=PLANNER_MODEL_ID)
        command.add_argument("--resume-adapter")
        command.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
        command.add_argument("--max-entities", type=int, default=64)
        command.add_argument("--max-operations", type=int, default=12)
        command.add_argument("--planner-decoder-hidden-dim", type=int, default=512)
        command.add_argument("--limit", type=int)
        command.add_argument("--device")

    planner = sub.add_parser("train-planner")
    planner_options(planner)
    planner.add_argument("--seed", type=int, default=42)
    planner.add_argument("--output", required=True)
    planner.add_argument("--sft-epochs", type=int, default=3)
    planner.add_argument("--learning-rate", type=float, default=2e-4)
    planner.add_argument("--grad-accumulation", type=int, default=8)
    planner.set_defaults(handler=command_train_planner)

    agent = sub.add_parser("train-agent", help="graph-first SolverPOI -> joint ReinforcementProgram/PPO training")
    agent.add_argument("--two-stage", action="store_true", required=True)
    agent.add_argument("--planning-dir", required=True)
    agent.add_argument("--control-source", required=True)
    agent.add_argument("--output", required=True)
    agent.add_argument("--task", choices=["all", *PRIMITIVE_TASK_PATTERNS], default="all")
    agent.add_argument("--env-factory", default="test_regr.VLABenchAgentInterface.simulation.environment:create_environment")
    agent.add_argument("--planner-model", default=PLANNER_MODEL_ID)
    agent.add_argument("--resume-adapter")
    agent.add_argument("--resume", help="standalone agent .pt checkpoint")
    agent.add_argument("--warm-controller-from",help="clone a verified controller BC checkpoint for a matched condition")
    agent.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    agent.add_argument("--device")
    agent.add_argument("--limit", type=int)
    agent.add_argument("--max-entities", type=int, default=64)
    agent.add_argument("--max-operations", type=int, default=12)
    agent.add_argument("--planner-decoder-hidden-dim", type=int, default=512)
    agent.add_argument("--sft-epochs", type=int, default=3)
    agent.add_argument("--controller-epochs", type=int, default=20)
    agent.add_argument(
        "--controller-warmup-steps",
        type=int,
        default=20000,
        help="bounded controller BC updates; set 0 to use --controller-epochs full passes",
    )
    agent.add_argument("--rl-epochs", type=int, default=3)
    agent.add_argument("--rl-rounds-per-epoch", type=int, default=10)
    agent.add_argument(
        "--rl-min-success-rate",
        type=_unit_interval,
        default=0.10,
        help="minimum fixed-seed success required for an epoch to become agent_rl_best.pt",
    )
    agent.add_argument(
        "--rl-min-successful-tasks",
        type=int,
        default=3,
        help="minimum task families with a successful fixed-seed rollout",
    )
    agent.add_argument(
        "--rl-max-ik-truncation-rate",
        type=_unit_interval,
        default=0.25,
        help="maximum fixed-seed IK truncation allowed for agent_rl_best.pt",
    )
    agent.add_argument(
        "--rl-preflight-min-success-rate",
        type=_unit_interval,
        default=0.0,
        help="minimum fixed-seed supervised success required before reinforcement",
    )
    agent.add_argument(
        "--rl-preflight-min-successful-tasks",
        type=int,
        default=len(PRIMITIVE_TASK_PATTERNS),
        help=("minimum task families with supervised baseline success before reinforcement "
              "(default: every adapter primitive)"),
    )
    agent.add_argument(
        "--rl-preflight-min-positive-return-rate",
        type=_unit_interval,
        default=0.01,
        help="minimum fixed-seed fraction with positive task signal before reinforcement",
    )
    agent.add_argument(
        "--rl-preflight-max-ik-truncation-rate",
        type=_unit_interval,
        default=0.50,
        help="maximum fixed-seed supervised IK truncation allowed before reinforcement",
    )
    agent.add_argument("--learning-rate", type=float, default=2e-4)
    agent.add_argument("--rl-learning-rate", type=float, default=2e-5)
    agent.add_argument("--controller-learning-rate", type=float, default=3e-4)
    agent.add_argument(
        "--controller-rl-learning-rate", type=float, default=3e-5,
        help="controller learning rate after BC warm-up when PPO begins",
    )
    agent.add_argument("--batch-size", type=int, default=8)
    agent.add_argument("--workers", type=int, default=0)
    agent.add_argument("--video-decoder-cache-size", type=int, default=8)
    agent.add_argument("--grad-accumulation", type=int, default=4)
    agent.add_argument("--validation-limit", type=int, default=32)
    agent.add_argument("--action-horizon", type=int, default=16)
    agent.add_argument("--execute-horizon", type=int, default=4)
    agent.add_argument("--max-steps", type=int, default=400)
    agent.add_argument("--max-views", type=int, default=4)
    agent.add_argument("--controller-camera-names", nargs="+", default=None,
                       help="live camera names in dataset slot order; default resolves right/left/wrist aliases")
    agent.add_argument("--hidden-dim", type=int, default=256)
    agent.add_argument("--vision-model", default="google/siglip-base-patch16-224")
    agent.add_argument("--image-size", type=int, default=None, help="Input image resolution for controller vision encoder (defaults to model config)")
    agent.add_argument("--tiny-vision", action="store_true")
    agent.add_argument("--vision-dim", type=int, default=64)
    agent.add_argument("--rl-num-samples", type=int, default=4)
    agent.add_argument("--rollouts-per-update", type=int, default=8)
    agent.add_argument("--rl-supervised-weight", type=float, default=0.1)
    agent.add_argument("--controller-bc-weight", type=float, default=0.05)
    agent.add_argument("--gamma", type=float, default=0.99)
    agent.add_argument("--gae-lambda", type=float, default=0.95)
    agent.add_argument("--ppo-clip", type=float, default=0.2)
    agent.add_argument("--ppo-epochs", type=int, default=2)
    agent.add_argument("--ppo-target-kl", type=float, default=0.03)
    agent.add_argument("--ppo-max-log-ratio", type=float, default=2.0)
    agent.add_argument("--ppo-backtrack-factor", type=float, default=0.5)
    agent.add_argument("--ppo-min-learning-rate", type=float, default=1e-7)
    agent.add_argument("--value-weight", type=float, default=0.5)
    agent.add_argument("--entropy-weight", type=float, default=0.01)
    agent.add_argument("--feasibility-weight", type=float, default=0.15)
    agent.add_argument("--dagger-weight", type=float, default=0.20, help="auxiliary imitation loss weight on assisted transitions")
    agent.add_argument("--max-position-step", type=float, default=0.02)
    agent.add_argument("--max-rotation-step", type=float, default=0.10)
    agent.add_argument(
        "--pick-approach-blend",
        type=float,
        default=0.5,
        help="blend pick-phase Cartesian targets toward the live task target",
    )
    agent.add_argument(
        "--pick-grasp-distance",
        type=float,
        default=0.30,
        help="hold the gripper closed below this pick target distance in metres",
    )
    agent.add_argument("--ik-tolerance", type=float, default=5e-3)
    agent.add_argument("--ik-max-steps", type=int, default=200)
    agent.add_argument(
        "--max-consecutive-ik-rejections",
        type=int,
        default=3,
        help="resample this many infeasible action chunks before truncating an episode",
    )
    agent.add_argument(
        "--eval-rollouts-per-task", type=int, default=10,
        help="Fixed-seed simulator rollouts per task used for retention and reporting.",
    )
    agent.add_argument(
        "--execution-assistance",
        choices=("off", "train-only", "on"),
        default="train-only",
        help=("deterministic execution scaffolding policy; train-only keeps it "
              "out of fixed-seed evaluation"),
    )
    agent.add_argument(
        "--assistance-curriculum",
        choices=("none", "linear", "cosine"),
        default="linear",
        help="annealing schedule for execution assistance during Stage 2 reinforcement learning",
    )
    agent.add_argument("--assistance-start", type=float, default=1.0)
    agent.add_argument("--assistance-end", type=float, default=0.0)
    agent.add_argument(
        "--assist-components",
        default="all",
        help=(
            "execution-assistance families active while assistance is enabled: any of "
            "orientation, approach, skills, latch (comma-separated), 'all' or 'none'"
        ),
    )
    agent.add_argument(
        "--shadow-dagger",
        action="store_true",
        help="R1: execute unassisted (alpha=0) but collect expert approach/grasp labels",
    )
    agent.add_argument(
        "--handover-distance",
        type=float,
        default=None,
        help="R2: pre-grasp handover distance. If set, expert prefix executes until grasp distance <= this value.",
    )
    agent.add_argument(
        "--hindsight-relabel",
        action="store_true",
        help="R3: Graph-operation hindsight relabeling (HER on the plan graph)",
    )
    agent.add_argument(
        "--learning-progress",
        action="store_true",
        help="R4: Learning-progress task scheduler and AWR replay buffer",
    )
    agent.add_argument("--seed", type=int, default=42)
    agent.set_defaults(handler=command_train_agent)

    fit_classifier = sub.add_parser("fit-task-classifier", help="fit the learned task concept (training split only)")
    fit_classifier.add_argument("--planning-dir", required=True)
    fit_classifier.add_argument("--out", required=True)
    fit_classifier.add_argument("--seed", type=int, default=42)
    fit_classifier.add_argument("--limit", type=int)
    fit_classifier.set_defaults(handler=command_fit_task_classifier)

    evaluate = sub.add_parser("evaluate-planner")
    planner_options(evaluate)
    evaluate.add_argument("--original-labels", dest="correct_density", action="store_false",
                          help="score stored labels instead of scene-corrected density references")
    evaluate.add_argument("--observation-mode", choices=OBSERVATION_MODES, default="visual",
                          help="QA property selection: visual predictions (default) or metadata-assisted constraints")
    add_knowledge_argument(evaluate)
    evaluate.add_argument("--perception-calibration-data", type=Path, default=None,
                          help="--protocol official: the training dataset a non-default --perception-confidence was fit on")
    evaluate.add_argument("--generation-mode", choices=["graph", "frozen-vlm"], default=None,
                          help="graph (default): trained adapter and DFA decoder; frozen-vlm: direct base VLM, no DFA "
                               "(the default with --prompt-constraints)")
    from test_regr.VLABenchAgentInterface.prompt_protocol import add_no_dfa_official_argument
    add_no_dfa_official_argument(evaluate)
    evaluate.add_argument("--prompt-constraints", nargs="?", const="official", default=None,
                          choices=["grammar", "causal", "official", "metadata"],
                          help="frozen VLM baseline with no DFA: add a level's constraints to the prompt in plain English "
                               "(no value: official). Nothing enforces them. Works with --protocol official (the report "
                               "is marked standard=false; the stated operation limit is that protocol's DFA limit, 16) and "
                               "--generation-mode frozen-vlm (the stated limit is --max-operations). metadata (privileged) "
                               "words every rule of --knowledge metadata and states each episode's "
                               "facts: oracle task, declared sequence, object kinds and simulator metadata")
    evaluate.add_argument("--max-new-tokens", type=int, default=768,
                          help="native frozen-VLM continuation cap (graph uses its existing operation budget)")
    evaluate.add_argument("--vocab")
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.add_argument("--split", choices=["train", "validation", "test", "all"], default="test")
    evaluate.add_argument("--dimension", help="filter evaluation to a specific dimension (e.g. PhysLaw, Complex)")
    evaluate.add_argument("--protocol", choices=["internal", "official"], default="internal",
                          help="internal: this repo's seeded split and options; official: standard VLABench VLM protocol "
                               "(all episodes, official prompt, images and instruction only, frozen VLM)")
    evaluate.add_argument("--few-shot-num", type=int, default=0, help="official protocol: in-context examples")
    evaluate.add_argument("--with-cot", action="store_true", help="official protocol: ask for step-by-step analysis")
    evaluate.add_argument("--constraints", choices=["none", "grammar", "causal"], default="none",
                          help="official protocol: alias of --knowledge grammar|causal (grammar: the DomiKnowS grammar "
                               "DFA; causal: plus the id-only causal LCs); neither uses scene information")
    evaluate.add_argument("--press-question", action="store_true",
                          help="official protocol with --knowledge grammar, causal or official: one extra model call per episode, "
                               "in which the model first says whether the instruction is a choose-one-and-press question; "
                               "if so the plan is restricted to one press")
    evaluate.add_argument("--pattern-first", action="store_true",
                          help="official protocol with --knowledge grammar, causal or official: one extra model call per episode, "
                               "in which the model first names the subtask pattern(s) from the official prompt's list and the "
                               "plan is limited to them; skipped after a Yes to --press-question")
    evaluate.add_argument("--scene-ids", action="store_true",
                          help="official protocol with --knowledge grammar, causal or official: one extra model call per episode, "
                               "in which the model first reads the largest tag number in the number-labeled image and object ids "
                               "are limited to 0..that number")
    evaluate.add_argument("--hmm", help="official protocol with --knowledge grammar or causal: label-free HMM checkpoint (best.pt from official_hmm)")
    evaluate.add_argument("--hmm-weight", type=float, default=1.0, help="lookahead weight used with --hmm")
    evaluate.add_argument("--tasks", nargs="+", help="official protocol: restrict to these tasks (marks the run non-standard)")
    evaluate.add_argument("--official-output-dir", type=Path, help="official protocol: resumable outputs and summary.json")
    evaluate.add_argument("--official-disable-formula", action="append", default=[],
                          help="official protocol ablation: deactivate a named decoding or selection formula "
                               "(e.g. scene_ids_bound_targets, ordinal_selection); recorded in the decoding label")
    evaluate.add_argument("--perception-cache", type=Path,
                          help="official protocol: directory of raw perception replies reused across runs "
                               "(keyed by perception fingerprint, instruction and image hashes)")
    evaluate.add_argument('--official-perception-policy', choices=('soft', 'legacy'), default='soft',
                          help='official image-perception extension: finite candidate preferences (default), or historical hard masks')
    evaluate.add_argument('--official-perception-weight', type=float, default=0.5,
                          help='bounded soft preference weight in [0,2]; non-default values require independent calibration data')
    evaluate.add_argument('--perception-verifier-model',
                          help='optional different frozen image model; only agreed visual identities and conservative box unions guide soft decoding')
    evaluate.set_defaults(handler=command_evaluate_planner)

    rollout = sub.add_parser("rollout")
    rollout.add_argument("--seed",type=int,default=42)
    rollout.add_argument("--execute-horizon",type=int,default=4)
    rollout.add_argument("--control-source",help="same instruction vocabulary used to train the controller")
    rollout.add_argument("--env-factory", default="test_regr.VLABenchAgentInterface.simulation.environment:create_environment")
    rollout.add_argument("--simulator-rollouts", type=int)
    rollout.add_argument("--rollout-start", type=int, default=0)
    rollout.add_argument("--rollout-stop", type=int)
    rollout.add_argument("--env-kwargs", default="{}")
    rollout.add_argument("--instruction")
    rollout.add_argument("--vocab", required=True)
    rollout.add_argument("--controller-checkpoint")
    rollout.add_argument("--agent-checkpoint")
    rollout.add_argument("--max-steps", type=int, default=400)
    rollout.add_argument("--max-operations", type=int, default=12)
    rollout.add_argument("--planner-decoder-hidden-dim", type=int, default=512)
    rollout.add_argument("--planner-model", default=PLANNER_MODEL_ID)
    rollout.add_argument("--resume-adapter")
    rollout.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    rollout.add_argument("--device")
    rollout.add_argument("--action-horizon", type=int, default=16)
    rollout.add_argument("--max-views", type=int, default=4)
    rollout.add_argument("--hidden-dim", type=int, default=256)
    rollout.add_argument("--vision-model", default="google/siglip-base-patch16-224")
    rollout.add_argument("--image-size", type=int, default=None, help="Input image resolution for controller vision encoder (defaults to model config)")
    rollout.add_argument("--tiny-vision", action="store_true")
    rollout.add_argument("--vision-dim", type=int, default=64)
    rollout.set_defaults(handler=command_rollout)

    diagnostic = sub.add_parser("diagnose-controller", help="offline metrics and optional held-out scene replay; no training")
    diagnostic.add_argument("--checkpoint", required=True)
    diagnostic.add_argument("--control-source", required=True)
    diagnostic.add_argument("--task", default="all", choices=["all", *PRIMITIVE_TASK_PATTERNS])
    diagnostic.add_argument("--output", required=True)
    diagnostic.add_argument("--split", choices=["validation", "test"], default="validation")
    diagnostic.add_argument("--max-batches", type=int, default=32)
    diagnostic.add_argument("--limit", type=int)
    diagnostic.add_argument("--seed", type=int, default=42)
    diagnostic.add_argument("--batch-size", type=int, default=8)
    diagnostic.add_argument("--workers", type=int, default=0)
    diagnostic.add_argument("--video-decoder-cache-size", type=int, default=8)
    diagnostic.add_argument("--device")
    diagnostic.add_argument("--action-horizon", type=int, default=16)
    diagnostic.add_argument("--execute-horizon", type=int, default=4)
    diagnostic.add_argument("--max-views", type=int, default=4)
    diagnostic.add_argument("--hidden-dim", type=int, default=256)
    diagnostic.add_argument("--vision-model", default="google/siglip-base-patch16-224")
    diagnostic.add_argument("--image-size", type=int, default=None, help="Input image resolution for controller vision encoder (defaults to model config)")
    diagnostic.add_argument("--tiny-vision", action="store_true")
    diagnostic.add_argument("--vision-dim", type=int, default=64)
    diagnostic.add_argument("--replay-manifest", help="JSON list of task, episode_index, offset and restoration metadata")
    diagnostic.add_argument("--replay-restore", help="module:function restoring the complete held-out scene after env.reset()")
    diagnostic.add_argument("--camera-map", help="JSON object mapping each dataset camera key to a live MuJoCo camera name")
    diagnostic.add_argument("--env-factory", default="test_regr.VLABenchAgentInterface.simulation.environment:create_environment")
    diagnostic.add_argument("--replay-steps", type=int, default=32)
    diagnostic.set_defaults(handler=command_diagnose_controller)
    from .research.config import add_research_subcommands
    add_research_subcommands(parser)
    return parser


def main(argv=None):
    return agents.command(('vlabench',), argv, _main)


def _main(argv):
    args = build_parser().parse_args(argv)
    if args.command == "rollout" and args.simulator_rollouts is None and not args.instruction:
        raise ValueError("A single rollout requires --instruction")
    agents.configure(args, argv)
    from .research.config import apply_research_arguments
    apply_research_arguments(args)
    args.handler(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

