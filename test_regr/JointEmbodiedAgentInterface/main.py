"""Canonical EAI/VLABench dynamic-activation two-stage command."""

from __future__ import annotations

from test_regr import embodied_runtime as agents
from domiknows.embodiedAgent import lifecycle
import argparse
import importlib
import json
import math
import random
import sys
from pathlib import Path
from time import perf_counter

import torch
from .utils.stage2_training import resolve_parameter_policy, selection_rejections, eai_retention_rejections
from .utils import observed_eai
from .utils.policy_reference import resolve_regularization

from domiknows.generation.dfa.vocabulary import TokenVocabulary
from test_regr.EmbodiedAgentInterface.dataset import EOS_TOKEN, load_eai_dataset, split_train_dev
from test_regr.EmbodiedAgentInterface.reward import (
    evaluate_goal_satisfaction,
    make_eai_reward_function,
)
from test_regr.VLABenchAgentInterface.dataset import (
    deterministic_split,
    load_control_task_instructions,
    load_planning_examples,
)
from test_regr.VLABenchAgentInterface.simulation.assist_ablation import parse_assist_modes, run_assist_ablation
from test_regr.VLABenchAgentInterface.knowledge import add_knowledge_argument, apply_knowledge_argument, default_task_identity
from test_regr.VLABenchAgentInterface.knowledge.holdout import (
    add_holdout_arguments, apply_holdout_arguments, partition,
)
from test_regr.VLABenchAgentInterface.main import _control_loaders, _controller
from test_regr.VLABenchAgentInterface.simulation.program import parse_assist_components
from test_regr.VLABenchAgentInterface.training import (
    evaluate_controller,
    evaluate_planner,
    prepare_planner_program_examples,
)
from test_regr.VLABenchAgentInterface.world_graph import PRIMITIVE_TASK_PATTERNS

from .checkpoint import load_joint_checkpoint, save_joint_checkpoint
from .models import DEFAULT_MODEL_ID, JointQwenVLPlanner
from .program import DFALossConfig, JointReinforcementProgram, JointSolverPOIProgram, _runtime_adapter
from .world_graph import build_joint_runtime, build_joint_world_graph


PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_VLABENCH_PLANNING = PACKAGE_DIR.parent / "VLABenchAgentInterface" / "data" / "planning"
DEFAULT_VLABENCH_CONTROL = PACKAGE_DIR.parent / "VLABenchAgentInterface" / "data" / "control"
DEFAULT_OUTPUT = PACKAGE_DIR / "checkpoints"


from .utils.planner_context import planner_context
from .utils.evaluation_protocol import training_data_protocol
from test_regr.VLABenchAgentInterface.prompt_protocol import prompt_knowledge_record

def _ordered_union(examples, key):
    vocabulary = examples[0]["generation_vocab"] if examples else ()
    return tuple(
        token for token in vocabulary
        if any(token in item.get(key, ()) for item in examples)
    )


def _action_object_constraints(examples):
    vocabulary = examples[0]["generation_vocab"] if examples else ()
    values = {}
    for item in examples:
        for action, entity in item.get("action_object_constraint_pairs", ()):
            values.setdefault(action, set()).add(entity)
    return {
        action: tuple(token for token in vocabulary if token in entities)
        for action, entities in sorted(values.items())
        if action in vocabulary
    }


def _json(value):
    print(json.dumps(value, indent=2, sort_keys=True, default=str), flush=True)


def _status(message: str) -> None:
    print(f"[joint-training] {message}", file=sys.stderr, flush=True)


def _enter_controller_reinforcement(
    optimizer: torch.optim.Optimizer,
    *,
    learning_rate: float,
    reset_state: bool,
) -> None:
    if reset_state:
        optimizer.state.clear()
    for group in optimizer.param_groups:
        group["lr"] = float(learning_rate)


def _factory(value: str):
    module_name, separator, function_name = value.partition(":")
    if not separator:
        raise ValueError("environment factory must use module:function syntax")
    return getattr(importlib.import_module(module_name), function_name)


def stage1_selection_key(metrics):
    eai, vla = metrics["eai"], metrics["vlabench"]
    # Legacy checkpoints retain their historical interpretation when inspected.
    # New evaluations select on binary complete-plan equality, not partial PM.
    plan_accuracy = float(vla["strict_plan_match"] if "strict_plan_match" in vla else vla["exact_graph_match"])
    free = metrics.get("vlabench_no_dfa")
    if free is not None:
        plan_accuracy = min(plan_accuracy, float(free["strict_plan_match"]))
    from domiknows.embodiedAgent.selection import checkpoint_key
    return checkpoint_key(eai, metrics["validation_loss"], visual=plan_accuracy, valid=vla["valid"])


def stage2_selection_key(metrics):
    eai, vla = metrics["eai"], metrics["vlabench"]
    vla_success = float(vla.get("success_rate_lower", vla.get("success_rate", 0.0)))
    minimum = min(float(eai["success"]), vla_success)
    mean = (float(eai["success"]) + vla_success) / 2.0
    efficiency = 1.0 / max(1.0, float(vla.get("steps", 1.0)))
    return (minimum, mean, float(eai.get("goal_recall", eai["reward"])), float(vla.get("return", 0.0)), efficiency)


def stage2_checkpoint_eligible(
    metrics,
    *,
    min_vlabench_success_rate: float,
    min_successful_tasks: int = 0,
    max_ik_truncation_rate: float = 1.0,
) -> bool:
    """Require success, task coverage, and executable controller behavior."""

    vlabench = metrics["vlabench"]
    return (
        float(vlabench["success_rate"]) >= float(min_vlabench_success_rate)
        and int(vlabench.get("successful_task_count", 0)) >= int(min_successful_tasks)
        and float(vlabench.get("ik_truncation_rate", 0.0))
        <= float(max_ik_truncation_rate)
    )


def stage2_preflight_eligible(
    metrics,
    *,
    min_vlabench_success_rate: float = 0.0,
    min_successful_tasks: int = 0,
    min_positive_return_rate: float = 0.01,
    max_ik_truncation_rate: float = 0.50,
) -> bool:
    """Require learnable VLABench task signal and execution competence."""

    eligible = stage2_checkpoint_eligible(
        {"vlabench": metrics},
        min_vlabench_success_rate=min_vlabench_success_rate,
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

def stage2_baseline_regression_eligible(
    metrics,
    baseline,
    *,
    max_success_regression: float = 0.0,
) -> bool:
    """Reject an RL checkpoint that loses too much fixed-seed task success."""

    if not baseline:
        return True
    baseline_success = baseline.get("success_rate")
    candidate_success = metrics.get("success_rate")
    if baseline_success is None or candidate_success is None:
        return True
    return float(candidate_success) + float(max_success_regression) >= float(baseline_success)


def _stage2_resume_position(payload, rounds_per_epoch):
    def unpack(metrics):
        partial = metrics.get("partial_training")
        return partial, int(partial.get("rounds", -1)) if isinstance(partial, dict) else -1

    return lifecycle.resume_position(
        payload, rounds_per_epoch, stage="stage2", option="--stage2-rounds-per-epoch", unpack=unpack)


def _stage2_dfa_enabled(args, resume_payload=None):
    mode = getattr(args, "stage2_dfa", "on")
    vlabench_mode = getattr(args, "stage2_vlabench_dfa", "inherit")
    if resume_payload and resume_payload.get("stage") == "stage2":
        metrics = resume_payload.get("metrics", {})
        if metrics.get("stage2_dfa", "on") != mode or metrics.get("stage2_vlabench_dfa", "inherit") != vlabench_mode:
            raise ValueError("Stage 2 DFA mode differs from the checkpoint; resume with the saved "
                             "--stage2-dfa and --stage2-vlabench-dfa settings, or start from a Stage 1/controller-warmup checkpoint")
    return mode != "off"


def _unit_interval(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("value must be between 0 and 1")
    return parsed


@torch.no_grad()
@agents.native_stage("evaluation", "eai")
def _evaluate_eai(planner, runtime, examples, *, limit=32, prediction_observer=None,
                  reward_protocol=observed_eai.LEGACY, bind_policy=None):
    from domiknows.generation.dfa.productive import SemanticSearchLimitExceeded

    revision = getattr(runtime, "rule_revision", None)
    if revision is not None:
        reward_protocol = observed_eai.OBSERVED
    view = planner.for_domain("eai")
    exact = success = recall = positive = 0.0
    observed = 0.0
    similarity = 0.
    errors = unresolved = 0
    selected = list(examples)[:limit]
    with torch.no_grad(), runtime.domain_scope("eai"):
        for item in selected:
            started = perf_counter() if prediction_observer is not None else None
            if reward_protocol == observed_eai.OBSERVED:
                context, goal = observed_eai.input_and_goal(item, runtime.world.eai)
                if revision is not None:
                    context = runtime.bind_rule_context("eai", context)
                policy = bind_policy(context) if bind_policy is not None else runtime.dfa_for("eai", context)
                labels, result = agents.propose(policy, observed_eai.sample,
                    view, context, policy, goal, runtime, deterministic=True,
                    fixed_oracle=revision.initial["eai"] if revision is not None else None,
                )
                errors += int(bool(result.get("generation_error")))
                unresolved += int(bool(result["unresolved"]))
                positive += float(result["is_success"])
            else:
                policy = runtime.dfa_for("eai", item)
                try:
                    labels, _ = agents.propose(policy, view.sample_labels,
                        planner_context("eai", item), policy,
                        max_steps=runtime.max_eai_steps,
                        deterministic=True,
                    )
                except SemanticSearchLimitExceeded as exc:
                    # Preserve the denominator. A search timeout is neither an
                    # EOS plan nor permission to retry without constraints.
                    errors += 1
                    _status(f"EAI validation failed for {item.get('task_id')}: {exc}")
                    if prediction_observer is not None:
                        prediction_observer(item, None, {
                            "generation_error": str(exc), "is_success": False,
                            "recall": 0.0, "elapsed_seconds": perf_counter() - started,
                        })
                    continue
                result = evaluate_goal_satisfaction(
                    labels, item, runtime.eai_vocabulary, world_bundle=runtime.world.eai,
                )
                reward = item["reward_function"](labels, data_item=item)
                positive += float(float(torch.as_tensor(reward).mean()) > 0.0)
            gold = [int(value) for value in torch.as_tensor(item["target_action_labels"]).tolist()]
            eos = int(runtime.eai_vocabulary.eos_label)
            if eos in gold:
                gold = gold[: gold.index(eos) + 1]
            from domiknows.embodiedAgent.selection import observed_success
            observed += (float(result["is_success"]) if reward_protocol == observed_eai.OBSERVED
                         else observed_success(item, labels, runtime.eai_vocabulary,
                                               runtime.world.eai, result["is_success"]))
            exact += float(labels == gold)
            from domiknows.embodiedAgent.selection import plan_similarity
            similarity += plan_similarity(labels, gold)
            success += float(result["is_success"])
            recall += float(result["recall"])
            if prediction_observer is not None:
                prediction_observer(item, labels, {**result, "elapsed_seconds": perf_counter() - started})
    count = max(1, len(selected))
    return {
        "observed_success": observed / count,
        "exact_sequence": exact / count,
        "plan_similarity": similarity / count,
        "goal_success": success / count,
        "goal_recall": recall / count,
        "positive_reward_rate": positive / count,
        "examples": len(selected),
        "reward_protocol": reward_protocol,
        "unresolved_goals": unresolved,
        "generation_errors": errors,
    }


def _prepare(args, device, *, path_auditor=None):
    revision = getattr(args, "_joint_rule_revision", None)
    _status(f"loading EAI dataset name={args.eai_dataset} split={args.eai_split}")
    eai_examples = load_eai_dataset(
        dataset_name=args.eai_dataset,
        split=args.eai_split,
        limit=args.eai_limit,
        data_path=args.eai_data_path,
        device="cpu",
        max_steps=args.eai_max_steps,
    )
    if not eai_examples:
        raise ValueError("EAI dataset is empty")
    eai_parts = revision.partition_eai(eai_examples) if revision is not None else None
    eai_schema_examples = eai_parts["optimizer"] if eai_parts is not None else eai_examples
    _status(f"loaded EAI examples={len(eai_examples)}")
    vocabulary = TokenVocabulary(eai_examples[0]["generation_vocab"], eos_token=EOS_TOKEN)
    world = build_joint_world_graph("joint_embodied_training")
    for item in eai_examples:
        item["reward_function"] = make_eai_reward_function(
            item,
            vocabulary=vocabulary,
            mode=args.eai_reward_mode,
            world_bundle=world.eai,
        )

    _status(f"loading VLABench planning data from {args.vlabench_planning_dir}")
    vlabench_examples = load_planning_examples(args.vlabench_planning_dir, limit=args.vlabench_limit,
        correct_density=not getattr(args, "scene_verified_training_references", False),
        observation_mode=getattr(args, "observation_mode", "visual"))
    if getattr(args, "allow_internal_evaluation_training", False) and len(vlabench_examples) != 4500:
        raise ValueError("historical internal experiment requires all 4,500 canonical episodes")
    if getattr(args, "scene_verified_training_references", False):
        from .utils.generalization_protocol import corrected_references
        vlabench_examples = corrected_references(vlabench_examples, args.output)
    vlabench_examples, held_out = partition(vlabench_examples, args)  # held-out tasks never reach training
    if not vlabench_examples:
        raise ValueError("VLABench planning dataset is empty")
    _status(f"loaded VLABench planning examples={len(vlabench_examples)} held out={len(held_out)}")
    vlabench_splits = (revision.partition_vlabench(vlabench_examples) if revision is not None
                       else deterministic_split(vlabench_examples, seed=args.seed))
    if getattr(args, "save_initialization", False):
        from .utils.generalization_protocol import freeze_json
        freeze_json(Path(args.output) / "split_identities.json", {
            "seed": args.seed, "splits": {k: [e.episode_id for e in v] for k, v in vlabench_splits.items()}})
    runtime = build_joint_runtime(
        world,
        vocabulary,
        max_eai_steps=args.eai_max_steps,
        eai_required_tokens=getattr(args, "eai_required_tokens", None),
        eai_forbidden_tokens=getattr(args, "eai_forbidden_tokens", None),
        eai_object_tokens=_ordered_union(eai_schema_examples, "object_tokens"),
        eai_action_tokens=_ordered_union(eai_schema_examples, "action_tokens"),
        eai_action_sequence_tokens=_ordered_union(eai_schema_examples, "action_tokens"),
        eai_openable_object_tokens=_ordered_union(eai_schema_examples, "openable_object_tokens"),
        eai_action_object_constraint_tokens=_action_object_constraints(eai_schema_examples),
        max_vlabench_entities=args.max_entities,
        max_vlabench_operations=args.max_operations,
    )
    if revision is not None:
        runtime.rule_revision = revision
        revision.final_eai = eai_parts["final"]
    prepared = {
        name: prepare_planner_program_examples(values, _runtime_adapter(runtime, "vlabench"))
        for name, values in vlabench_splits.items()
    }
    for name, items in prepared.items():
        for item, example in zip(items, vlabench_splits[name]):
            item["planner_context"] = planner_context(
                "vlabench", example, context=item.get("planner_context"))
    if getattr(args, "scene_verified_training_references", False):
        from .utils.generalization_protocol import audit_training_paths
        (path_auditor or audit_training_paths)(runtime, prepared, args.output)
    # Match the standalone EAI workflow exactly so standalone and joint
    # checkpoints are selected and compared on the same row identities.
    if eai_parts is not None:
        return runtime, eai_parts["optimizer"], eai_parts["development"], vlabench_splits, prepared
    eai_train, eai_valid = split_train_dev(eai_examples, dev_fraction=0.2)
    return runtime, eai_train, eai_valid or eai_examples[:1], vlabench_splits, prepared


def _base_dfa_loss_config(args) -> DFALossConfig | None:
    """Stage 1 DFA loss (allowed mass on the DFA path + primal-dual constraint loss), on unless disabled."""
    if getattr(args,"ce_only",False):
        return None
    if getattr(args, "ce_dfa_mass_only", False):
        weight = args.ce_dfa_mass_weight
        if not math.isfinite(weight) or not 0 < weight <= 1:
            raise ValueError("--ce-dfa-mass-weight must be finite and in (0, 1]")
        return DFALossConfig(
            masked_ce_domains=("eai", "vlabench"), domains=("eai", "vlabench"),
            mass_weight=weight, mass_steps=None, pmd_weight=0.0, pmd_domains=(),
            lookahead_domains=tuple(d for d in args.stage1_dfa_lookahead_domains.split(",") if d),
        )
    if getattr(args, "ce_dfa_only", False):
        return DFALossConfig(
            masked_ce_domains=("eai", "vlabench"), domains=("eai", "vlabench"),
            mass_weight=0.0, pmd_weight=0.0, pmd_domains=(),
            lookahead_domains=tuple(d for d in args.stage1_dfa_lookahead_domains.split(",") if d),
        )
    if getattr(args, "stage1_dfa_loss", "on") == "off":
        return None
    return DFALossConfig(masked_ce_domains=tuple(d for d in args.stage1_masked_ce_domains.split(",") if d),
                         mass_weight=args.stage1_dfa_mass_weight,
                         pmd_weight=args.stage1_pmd_weight,
                         dual_lr=args.stage1_dual_lr, mass_steps=args.stage1_dfa_mass_steps or None,
                         domains=tuple(d for d in args.stage1_dfa_domains.split(",") if d),
                         lookahead_domains=tuple(d for d in args.stage1_dfa_lookahead_domains.split(",") if d),
                         pmd_domains=tuple(d for d in args.stage1_pmd_domains.split(",") if d))


def _dfa_loss_config(args) -> DFALossConfig | None:
    config=_base_dfa_loss_config(args)
    if config is None or getattr(args,"constraint_profile","baseline")!="research_v1":return config
    from dataclasses import replace
    mode=getattr(args,"research_supervised_mode","full")
    if mode=="ce":return replace(config,domains=tuple(d for d in config.domains if d!="vlabench"))
    if mode=="masked-ce":
        # The per-domain loss branch suppresses auxiliary terms for this VLABench ablation.
        return replace(config,masked_ce_domains=tuple(sorted(set(config.masked_ce_domains)|{"vlabench"})),
            pmd_domains=tuple(d for d in config.pmd_domains if d!="vlabench"))
    return config


def command_train_agent(args):
    from test_regr.VLABenchAgentInterface.prompt_protocol import (
        apply_no_dfa_official_argument, apply_prompt_knowledge_argument,
    )
    # Before --no-dfa-official, which would otherwise set --knowledge grammar that this refuses.
    prompt_level = apply_prompt_knowledge_argument(args)
    apply_no_dfa_official_argument(args)
    planner_update = getattr(args, "stage2_planner_update", "reinforce")
    constrained_pilot = planner_update != "reinforce"
    if constrained_pilot:
        if not args.two_stage or not args.resume or args.stage2_epochs <= 0:
            raise ValueError("constrained Stage 2 requires --two-stage and --resume with a warmed Joint checkpoint")
        if args.stage2_dfa != "on" or args.stage2_eval_rollouts_per_task != 10:
            raise ValueError("constrained Stage 2 requires the EAI DFA and ten fixed-seed episodes per VLABench task")
        if (args.stage2_parameter_policy not in ("auto", "freeze_shared") or
                args.stage2_freeze_shared_backbone is False):
            raise ValueError("constrained Stage 2 requires frozen shared parameters")
        if (args.assist_ablation_rollouts or args.shadow_dagger or args.handover_distance is not None
                or args.hindsight_relabel):
            raise ValueError("constrained Stage 2 requires unassisted, unmodified native simulator outcomes")
        args.stage2_parameter_policy = "freeze_shared"
        args.stage2_vlabench_dfa = "grammar"
        args.execution_assistance = "off"
    vlabench_dfa_mode = getattr(args, "stage2_vlabench_dfa", "inherit")
    if vlabench_dfa_mode == "grammar" or prompt_level:
        agents.require_world("vlabench")
    if vlabench_dfa_mode == "grammar" and (getattr(args, "no_dfa_official", False) or prompt_level):
        raise ValueError("Stage 2 VLABench grammar is incompatible with the requested no-mask protocol")
    if getattr(args, "no_dfa_official", False):
        from test_regr.VLABenchAgentInterface.research.config import apply_research_arguments
        apply_research_arguments(args)
        _status("anonymous object prompts; no name-based button hints, planner DFA losses or decoding masks")
    if prompt_level:
        _status(f"--prompt-constraints {prompt_level}: the rules and episode facts are in the planner prompt; "
                "no planner DFA losses, decoding masks or Stage 2 DFA")
    from test_regr.VLABenchAgentInterface.dataset_protocol import guard_training_dataset
    if getattr(args, "initialize_from", None) and (args.resume or args.resume_adapter):
        raise ValueError("--initialize-from cannot be combined with --resume or --resume-adapter")
    repair_init = getattr(args, "initialize_from_repair", None)
    repair_config_path = getattr(args, "repair_source_config", None)
    repair_config = None
    if repair_init:
        if args.resume or args.resume_adapter or args.initialize_from or repair_config_path:
            raise ValueError("--initialize-from-repair requires fresh optimizer state")
        if (not args.two_stage or args.stage1_epochs != 0 or args.stage1_eai_warmup_steps != 0
                or args.stage2_epochs <= 0 or args.controller_warmup_steps <= 0
                or args.save_initialization):
            raise ValueError("repair initialization requires Stage 2, controller BC warm-up, and zero Stage 1 planner updates")
        repair_config_path = repair_init[0]
    elif repair_config_path and not args.resume:
        raise ValueError("--repair-source-config requires --resume")
    if repair_config_path:
        if not args.allow_internal_evaluation_training or not args.scene_verified_training_references:
            raise ValueError("repair initialization requires the historical audited source protocol")
        from .transfer.protocol import read, sha
        from .transfer.repair.protocol import verify
        repair_config = read(repair_config_path)
        verify(repair_config)
        if (args.planner_model != repair_config["model"]
                or args.planner_decoder_hidden_dim != repair_config["decoder_hidden_size"]
                or not args.load_in_4bit):
            raise ValueError("repair backbone, decoder size, or precision differs")
    guard_kwargs = {"resume": getattr(args, "resume", None) or getattr(args,"resume_adapter",None) or getattr(args, "initialize_from", None)}
    if repair_init:
        guard_kwargs["resume"] = repair_config["original_configuration"]
    if getattr(args, "allow_internal_evaluation_training", False):
        guard_kwargs["allow_internal_evaluation_training"] = True
    guard_training_dataset(args.vlabench_planning_dir, args.output, **guard_kwargs)
    if (getattr(args,"constraint_profile","baseline")=="research_v1" or getattr(args,"research_rollout_manifest",None)) and not (Path(args.control_source)/"research_control.json").is_file():
        raise ValueError("Research agent training requires measured, explicitly segmented control data")
    ce_only = getattr(args, "ce_only", False)
    ce_dfa_only = getattr(args, "ce_dfa_only", False)
    ce_dfa_mass_only = getattr(args, "ce_dfa_mass_only", False)
    supervised_only = ce_only or ce_dfa_only or ce_dfa_mass_only
    if repair_init and supervised_only:
        raise ValueError("--initialize-from-repair requires reinforcement learning")
    training_mode = "ce-only" if ce_only else "ce-dfa-only" if ce_dfa_only else "ce-dfa-mass-only" if ce_dfa_mass_only else "two-stage"
    if not args.two_stage and not supervised_only:
        raise ValueError("train-agent requires --two-stage or a supervised CE training mode")
    from .utils.rule_revision import configure_joint_revision
    revision = configure_joint_revision(args, prompt_level=prompt_level, supervised_only=supervised_only)
    args._joint_rule_revision = revision
    if ce_dfa_mass_only:
        _dfa_loss_config(args)  # Validate the objective before loading models.
    if ce_only:
        args.stage1_dfa_loss = "off"
    if supervised_only:
        args.stage2_epochs = 0
        args.controller_warmup_steps = 0
        if getattr(args, "assist_ablation_rollouts", 0) > 0:
            raise ValueError(f"--{training_mode} cannot run Stage 2 assist ablations")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    import numpy as np
    np.random.seed(args.seed)
    _status(f"knowledge level={apply_knowledge_argument(args)} task identity={default_task_identity()} "
            f"held-out tasks={apply_holdout_arguments(args)}")
    # Fail on a mistyped component or mode before loading any model.
    assist_components = parse_assist_components(getattr(args, "assist_components", "all"))
    assist_ablation_modes = None
    if getattr(args, "assist_ablation_rollouts", 0) > 0:
        if not args.resume:
            raise ValueError("--assist-ablation-rollouts requires --resume with a trained Stage 2 checkpoint")
        assist_ablation_modes = parse_assist_modes(args.assist_ablation_modes)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    _status(f"starting joint {training_mode} training device={device}")
    if repair_config is not None:
        from .transfer.repair.common import build_runtime
        _, prepared_runtime = build_runtime(repair_config, args.output, device, training_args=args)
    else:
        prepared_runtime = _prepare(args, device)
    runtime, eai_train, eai_valid, vla_splits, prepared = prepared_runtime
    _status(
        f"prepared splits: EAI train={len(eai_train)} validation={len(eai_valid)}; "
        + "VLABench "
        + " ".join(f"{name}={len(values)}" for name, values in vla_splits.items())
    )
    if revision is not None:
        preflight_only = args.rule_revision_preflight
        report = revision.preflight(PRIMITIVE_TASK_PATTERNS, require_full=preflight_only or args.rule_revision_require_full)
        if preflight_only:
            from .utils.rule_revision import load_final_plans

            report["vlabench_final_planning"] = len(load_final_plans(
                revision, args.rule_revision_final_planning_dir, observation_mode=args.observation_mode))
            report["vlabench_native_environment"] = revision.check_native_environment(_factory(args.env_factory))
            _json(report)
            return
    _status(f"loading planner backbone {args.planner_model}")
    if repair_config is not None:
        from .transfer.repair.common import fresh_planner
        planner = fresh_planner(repair_config, runtime, "joint")
        if repair_init:
            from .transfer.repair.common import load_checkpoint
            checkpoint_hash = sha(repair_init[1])
            repair_payload = load_checkpoint(repair_init[1], planner, "joint")
            if repair_payload["epoch"] <= 0 or not repair_payload.get("fresh_pretrained_initialization"):
                raise ValueError("a trained source-only Joint repair snapshot is required")
            _status(f"initialized Joint planner from repair epoch {repair_payload['epoch']} sha256={checkpoint_hash}")
    else:
        planner = JointQwenVLPlanner.from_pretrained(
            eai_vocabulary=runtime.eai_vocabulary,
            vlabench_vocabulary=runtime.vlabench_vocabulary,
            model_id=args.planner_model,
            adapter_path=args.resume_adapter,
            load_in_4bit=args.load_in_4bit,
            decoder_hidden_size=args.planner_decoder_hidden_dim,
        )
    _status("planner backbone and graph-token decoders ready")
    from test_regr.VLABenchAgentInterface.research.checkpoint import data_fingerprints
    planner._research_data_fingerprints=data_fingerprints(args)
    if args.resume_adapter:
        from test_regr.VLABenchAgentInterface.research.checkpoint import load_adapter_metadata
        load_adapter_metadata(args.resume_adapter,planner,training=True)
    planner.free_decoding = ce_only or bool(getattr(args, "no_dfa_official", False)) or bool(prompt_level)
    _status(f"loading controller vision encoder {args.vision_model if not args.tiny_vision else 'tiny'}")
    controller = _controller(args, device)
    initialization = None
    initialization_payload = None
    if getattr(args, "initialize_from", None):
        initialization_payload = load_joint_checkpoint(
            args.initialize_from, runtime=runtime, planner=planner, controller=controller,
            map_location=device, allow_knowledge_ablation=getattr(args, "knowledge", None) is not None,
        )
        if initialization_payload["stage"] != "stage1":
            raise ValueError("--initialize-from requires a Stage 1 checkpoint")
        initialization = {"checkpoint": str(Path(args.initialize_from).resolve()),
                          "epoch": initialization_payload["epoch"], "optimizers": "fresh"}
        # Checkpoint loading restores RNG states for exact resume; a new
        # objective instead starts its own reproducible experiment.
        import numpy as np
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        _status(f"initialized Stage 1 weights from {args.initialize_from}; fresh optimizers and epoch counter")
    _status("controller ready; building control-data indices")
    planner_optimizer = torch.optim.AdamW(
        (parameter for parameter in planner.parameters() if parameter.requires_grad),
        lr=args.planner_learning_rate,
    )
    controller_optimizer = torch.optim.AdamW(
        (parameter for parameter in controller.parameters() if parameter.requires_grad),
        lr=args.controller_learning_rate,
    )
    control_loaders = _control_loaders(args)
    control_task_instructions = load_control_task_instructions(args.control_source)
    _status(
        f"loaded VLABench language controller tasks={len(control_task_instructions)}"
    )
    _status("all model and data components are ready")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)

    repair_seed = None
    if repair_init:
        repair_seed = output / "joint_repair_warm_start.pt"
        if repair_seed.exists():
            raise ValueError("repair warm start already exists; use a fresh run directory")
        initialization = {
            "checkpoint": str(Path(repair_init[1]).resolve()),
            "checkpoint_sha256": checkpoint_hash,
            "configuration_sha256": sha(repair_init[0]),
            "epoch": repair_payload["epoch"],
            "optimizers": "fresh",
        }
        del repair_payload
        repair_seed = save_joint_checkpoint(
            repair_seed, runtime=runtime, planner=planner, controller=controller,
            planner_optimizer=planner_optimizer, controller_optimizer=controller_optimizer,
            stage="stage1", epoch=-1, round_robin_cursor=0,
            metrics={"initialization": initialization, "training_mode": training_mode,
                     "training_data_protocol": training_data_protocol(args, None)},
        )

    resume_stage = None
    resume_payload = None
    start_stage1 = start_stage2 = 0
    start_stage2_round = 0
    resumed_stage2_metrics = None
    resumed_prior_best = None
    baseline_reference = None
    eai_baseline_reference = None
    controller_rewarm_required = False
    cursor = 0
    if args.resume:
        payload = load_joint_checkpoint(
            args.resume,
            runtime=runtime,
            planner=planner,
            controller=controller,
            planner_optimizer=planner_optimizer,
            controller_optimizer=controller_optimizer,
            map_location=device,
            allow_failed_retention_resume=constrained_pilot or args.stage2_retention_policy == "continue",
        )
        if payload.get("controller_migration_required"):
            controller_rewarm_required = True
            _status(
                "migrated legacy controller training semantics; the local action "
                "head will be rebuilt by controller warm-up"
            )
        if payload.get("controller_critic_migration_required"):
            _status(
                "migrated legacy unbounded controller critic; preserved the "
                "language-conditioned action policy"
            )
        resume_stage = payload["stage"]
        if revision is not None:
            warmup_only = args.stop_after_controller_warmup
            allowed = {"stage1", "controller_warmup"} if warmup_only else {"controller_warmup", "stage2"}
            if resume_stage not in allowed:
                raise ValueError(f"Joint rule revision cannot resume {resume_stage} with these run options")
        if revision is not None and getattr(args, "rule_revision_final_eval", False) and (
                resume_stage != "stage2" or "next_round" in payload):
            raise ValueError("Final evaluation requires a completed Stage 2 checkpoint")
        saved_pilot = payload.get("metrics", {}).get("constrained_stage2")
        if resume_stage == "stage2" and planner_update != (
            saved_pilot["mode"] if saved_pilot else "reinforce"
        ):
            raise ValueError("Stage 2 planner update mode differs from the checkpoint")
        if constrained_pilot and (resume_stage not in {"controller_warmup", "stage2"}
                                  or controller_rewarm_required):
            raise ValueError("constrained Stage 2 requires a verified controller warm-up checkpoint")
        if constrained_pilot and saved_pilot and saved_pilot.get("status") == "complete":
            raise ValueError("constrained Stage 2 candidate already completed; resume from its progress checkpoint")
        _stage2_dfa_enabled(args, payload)
        if supervised_only and resume_stage != "stage1":
            raise ValueError(f"--{training_mode} requires a Stage 1 checkpoint when resuming")
        if assist_ablation_modes and resume_stage == "stage1":
            raise ValueError(
                "--assist-ablation-rollouts needs a controller_warmup or stage2 checkpoint; "
                "a Stage 1 checkpoint would resume Stage 1 training first"
            )
        baseline_reference = payload.get("metrics", {}).get("baseline_reference")
        eai_baseline_reference = payload.get("metrics", {}).get(
            "eai_baseline_reference"
        )
        resume_payload = payload
        cursor = int(payload["round_robin_cursor"])
        if resume_stage == "stage1":
            start_stage1 = int(payload["epoch"]) + 1
        elif resume_stage == "controller_warmup":
            start_stage1 = args.stage1_epochs
        elif resume_stage == "stage2" and not constrained_pilot:
            (
                start_stage2,
                start_stage2_round,
                resumed_stage2_metrics,
                resumed_prior_best,
            ) = _stage2_resume_position(payload, args.stage2_rounds_per_epoch)
            if revision is not None and revision.next_epoch != start_stage2:
                raise ValueError("rule revision epoch cursor differs from Stage 2 checkpoint progress")
        elif resume_stage != "stage2":
            raise ValueError(f"unknown joint checkpoint stage {resume_stage!r}")

    best_stage1 = repair_seed or (
        Path(args.resume).resolve()
        if resume_stage in {"stage1", "controller_warmup"}
        else None
    )
    if resume_stage == "stage2" and resume_payload is not None:
        saved_fallback = resume_payload.get("metrics", {}).get("fallback_path")
        if saved_fallback and Path(str(saved_fallback)).is_file():
            best_stage1 = Path(str(saved_fallback)).resolve()
        else:
            warmup_fallback = output / "joint_controller_warmup.pt"
            if warmup_fallback.is_file():
                best_stage1 = warmup_fallback.resolve()
            else:
                _status(
                    "resume checkpoint has no available Stage 1/controller-warm-up fallback; "
                    + ("diagnostic continuation keeps the trajectory; rejected epochs remain ineligible for best selection"
                       if args.stage2_retention_policy == "continue" else
                       "a failed retention gate will abort without restoring an older policy")
                )
    if args.resume and repair_config is not None:
        initialization = resume_payload.get("metrics", {}).get("initialization")
        if initialization is None and best_stage1 is not None and best_stage1 != Path(args.resume).resolve():
            # Older progress checkpoints link the controller warm-up snapshot,
            # which contains the original repair initialization record.
            fallback = lifecycle.load_checkpoint(best_stage1, map_location="cpu", mmap=True, weights_only=False)
            initialization = fallback.get("metrics", {}).get("initialization")
            del fallback
        if not initialization or initialization.get("configuration_sha256") != sha(repair_config_path):
            raise ValueError("resume checkpoint does not match the frozen repair source configuration")
    if resume_stage != "stage2" and not constrained_pilot:
        stage1 = JointSolverPOIProgram(
            runtime,
            planner,
            planner_optimizer=planner_optimizer,
            controller=controller,
            controller_optimizer=controller_optimizer,
            device=device,
            eai_loss_weight=getattr(args, "stage1_eai_loss_weight", 3.0),
            dfa_loss=_dfa_loss_config(args),
        )
        stage1.round_robin_cursor = cursor
        if getattr(args, "save_initialization", False) and not args.resume:
            if args.resume_adapter or getattr(args, "initialize_from", None):
                raise ValueError("fresh initialization snapshot cannot use adapted weights")
            from .utils.generalization_protocol import freeze_inputs, freeze_model_source
            freeze_model_source(output, args.planner_model, args.vision_model)
            manifest_hash = freeze_inputs(output, planner, eai_train, eai_valid, vla_splits, runtime)
            save_joint_checkpoint(output / "joint_initialization.pt", runtime=runtime, planner=planner,
                controller=controller, planner_optimizer=planner_optimizer,
                controller_optimizer=controller_optimizer, stage="initialization", epoch=-1,
                round_robin_cursor=0, metrics={"training_updates": 0, "training_mode": training_mode,
                    "training_data_protocol": training_data_protocol(args, None),
                    "generation_inputs_sha256": manifest_hash})
            _status("saved untrained Joint initialization before EAI warm-up or controller updates")
        if start_stage1 == 0 and getattr(args, "stage1_eai_warmup_steps", 0) > 0:
            _status(f"Stage 1 EAI pre-training warmup steps={args.stage1_eai_warmup_steps}")
            stage1.train_eai_warmup(eai_train, steps=args.stage1_eai_warmup_steps)
        best_key = (
            stage1_selection_key(resume_payload["metrics"])
            if resume_stage == "stage1" and resume_payload is not None
            and "strict_plan_match" in resume_payload.get("metrics", {}).get("vlabench", {}) else None
        )
        for epoch in range(start_stage1, args.stage1_epochs):
            _status(f"Stage 1 epoch {epoch + 1}/{args.stage1_epochs} training")
            train_metrics = stage1.train_alternating_epoch(
                eai_train,
                prepared["train"],
                controller_loader=control_loaders["train"],
                rounds=args.stage1_rounds_per_epoch,
            )
            _status(f"Stage 1 epoch {epoch + 1}/{args.stage1_epochs} EAI validation")
            eai_metrics = _evaluate_eai(planner, runtime, eai_valid, limit=args.validation_limit)
            _status(f"Stage 1 epoch {epoch + 1}/{args.stage1_epochs} VLABench validation")
            with runtime.domain_scope("vlabench"):
                vla_metrics = evaluate_planner(
                    planner.for_domain("vlabench"),
                    vla_splits["validation"],
                    _runtime_adapter(runtime, "vlabench"),
                )
            free_metrics = None
            if ce_dfa_mass_only:
                _status(f"Stage 1 epoch {epoch + 1}/{args.stage1_epochs} VLABench validation without DFA")
                previous_free = planner.free_decoding
                try:
                    planner.free_decoding = True
                    with runtime.domain_scope("vlabench"):
                        free_metrics = evaluate_planner(
                            planner.for_domain("vlabench"), vla_splits["validation"],
                            _runtime_adapter(runtime, "vlabench"),
                        )
                finally:
                    planner.free_decoding = previous_free
            dfa_mass = {} if planner.free_decoding else stage1.dfa_mass_report(eai_valid, prepared["validation"])
            if not planner.free_decoding:
                _status(f"Stage 1 epoch {epoch + 1}/{args.stage1_epochs} DFA mass (unmasked probability on valid labels) {dfa_mass}")
            validation = stage1.validation_losses(eai_valid, prepared["validation"])
            metrics = {
                "training_mode": training_mode,
                "decoding": "free" if planner.free_decoding else "dfa",
                "no_dfa_official": bool(getattr(args, "no_dfa_official", False)),
                "prompt_constraints": prompt_knowledge_record(),
                "training_data_protocol": training_data_protocol(args, resume_payload or initialization_payload),
                "train": train_metrics,
                "eai": eai_metrics,
                "vlabench": vla_metrics,
                "dfa_mass": dfa_mass,
                "validation_ce": validation,
                "validation_loss": sum(validation.values()) / len(validation) if validation else None,
            }
            if ce_dfa_mass_only:
                metrics["vlabench_no_dfa"] = free_metrics
                metrics["allowed_mass_weight"] = args.ce_dfa_mass_weight
            if initialization is not None:
                metrics["initialization"] = initialization
            path = save_joint_checkpoint(
                output / f"joint_stage1_epoch_{epoch:03d}.pt",
                runtime=runtime,
                planner=planner,
                controller=controller,
                planner_optimizer=planner_optimizer,
                controller_optimizer=controller_optimizer,
                stage="stage1",
                epoch=epoch,
                round_robin_cursor=stage1.round_robin_cursor,
                metrics=metrics,
            )
            key = stage1_selection_key(metrics)
            if best_key is None or key > best_key:
                best_key, best_stage1 = key, path
            _json({"stage": "stage1", "epoch": epoch, "checkpoint": path, "metrics": metrics})
        if best_stage1 is not None:
            payload = load_joint_checkpoint(
                best_stage1,
                runtime=runtime,
                planner=planner,
                controller=controller,
                planner_optimizer=planner_optimizer,
                controller_optimizer=controller_optimizer,
                map_location=device,
            )
            cursor = int(payload["round_robin_cursor"])
            if args.stage2_epochs <= 0:
                _json({"stage": "stage1-complete", "checkpoint": best_stage1,
                       "training_mode": training_mode,
                       "metrics": payload.get("metrics", {})})
                return
            eai_metrics = payload.get("metrics", {}).get("eai")
            if eai_metrics is None:
                eai_metrics = _evaluate_eai(planner, runtime, eai_valid, limit=args.validation_limit)
            eai_eval = (
                eai_metrics.get("evaluation", eai_metrics)
                if isinstance(eai_metrics, dict)
                else {}
            )
            pos_rate = float(
                eai_eval.get("positive_reward_rate", eai_metrics.get("positive_reward_rate", eai_metrics.get("reward", 1.0)))
            )
            goal_recall = float(
                eai_eval.get("goal_recall", eai_metrics.get("goal_recall", 1.0))
            )
            goal_success = float(
                eai_eval.get("goal_success", eai_metrics.get("goal_success", eai_metrics.get("success", 1.0)))
            )
            if (
                pos_rate < args.stage1_min_positive_reward_rate
                or goal_recall < args.stage1_min_goal_recall
                or goal_success < args.stage1_min_goal_success
            ):
                _json({"stage": "stage2-skipped", "reason": "EAI exploration gate", "eai": eai_metrics})
                return
            if controller_rewarm_required and args.controller_warmup_steps <= 0:
                raise ValueError(
                    "the resumed checkpoint requires controller migration; "
                    "--controller-warmup-steps must be positive"
                )
            if (
                args.controller_warmup_steps > 0
                and (resume_stage != "controller_warmup" or controller_rewarm_required)
            ):
                _status(
                    f"controller behavior-cloning warm-up steps={args.controller_warmup_steps}"
                )
                if getattr(args,"controller_warmup_units","batches")=="updates" or getattr(args,"constraint_profile","baseline")=="research_v1":
                    from test_regr.VLABenchAgentInterface.research.control_warmup import warm_controller
                    phases=[("segmented",control_loaders["train"],args.controller_warmup_steps)]
                    if "warmup_official" in control_loaders:
                        first=args.controller_warmup_steps//2
                        phases=[("official",control_loaders["warmup_official"],first),
                            ("segmented",control_loaders["warmup_segmented"],args.controller_warmup_steps-first)]
                    warmup_metrics=warm_controller(controller,controller_optimizer,phases,output=output,device=device,
                        grad_accumulation=1,data_fingerprints=getattr(planner,"_research_data_fingerprints",{}),trainer=stage1._controller_step)
                elif "warmup_official" in control_loaders:
                    first=args.controller_warmup_steps//2
                    warmup_metrics={"official":stage1.train_controller_warmup(control_loaders["warmup_official"],steps=first),
                        "segmented":stage1.train_controller_warmup(control_loaders["warmup_segmented"],steps=args.controller_warmup_steps-first)}
                else:
                    warmup_metrics=stage1.train_controller_warmup(control_loaders["train"],steps=args.controller_warmup_steps)
                warmup_metrics["validation"] = evaluate_controller(
                    controller,
                    control_loaders["validation"],
                    device=device,
                    max_batches=args.validation_limit,
                )
                metrics = dict(payload.get("metrics", {}))
                metrics["controller_warmup"] = warmup_metrics
                best_stage1 = save_joint_checkpoint(
                    output / "joint_controller_warmup.pt",
                    runtime=runtime,
                    planner=planner,
                    controller=controller,
                    planner_optimizer=planner_optimizer,
                    controller_optimizer=controller_optimizer,
                    stage="controller_warmup",
                    epoch=0,
                    round_robin_cursor=cursor,
                    metrics=metrics,
                )
                _json({
                    "stage": "controller_warmup",
                    "checkpoint": best_stage1,
                    "metrics": warmup_metrics,
                })

    if args.stage2_epochs <= 0 or getattr(args, "stop_after_controller_warmup", False):
        return

    if revision is not None and resume_stage != "stage2":
        from .utils.rule_revision import file_digest

        if resume_stage != "controller_warmup" or controller_rewarm_required:
            raise ValueError("Joint rule revision Stage 2 requires the shared controller warmup checkpoint")
        revision.warmup_hash = file_digest(args.resume)

    if resume_stage != "stage2" and not constrained_pilot:
        _enter_controller_reinforcement(
            controller_optimizer,
            learning_rate=args.controller_rl_learning_rate,
            reset_state=True,
        )
        _status(
            "controller optimizer entered PPO regime "
            f"lr={args.controller_rl_learning_rate:g}; BC moments reset"
        )
    stage2_policy = resolve_parameter_policy(args, resume_payload)
    if constrained_pilot:
        planner_kl_weight, planner_reward_policy, reference_replay_count, planner_reference_state = (
            0.0, "dense", 0, None
        )
    else:
        planner_kl_weight, planner_reward_policy, reference_replay_count, planner_reference_state = resolve_regularization(args, resume_payload)
    _status(f"Stage 2 planner KL weight={planner_kl_weight:g}; reward={planner_reward_policy}; "
            f"reference={'restored' if planner_reference_state is not None else 'Stage 2 initialization' if planner_kl_weight else 'disabled'}; "
            f"reference replay observations per domain update={reference_replay_count}")

    if stage2_policy == "freeze_shared":
        _status(
            "Stage 2 parameter policy is 'freeze_shared'; domain scopes dynamically "
            "freeze shared Qwen/LoRA during execution to eliminate cross-domain policy interference"
        )
    elif stage2_policy == "pcgrad_protected_eai":
        _status(
            "Stage 2 parameter policy is 'pcgrad_protected_eai'; shared backbone is trainable "
            "with PCGrad projecting RL gradients orthogonal to EAI anchor gradients"
        )
    elif stage2_policy == "freeze_inactive":
        _status("Stage 2 parameter policy is 'freeze_inactive'; train shared backbone/LoRA "
                "parameters that were already trainable and the active domain head; "
                "keep the other head and frozen base weights unchanged")
    else:
        _status(
            f"WARNING: Stage 2 parameter policy is set to {stage2_policy!r}. "
            "This is an experimental ablation where the shared backbone remains trainable without "
            "gradient projection, which may lead to cross-domain policy interference."
        )

    if getattr(planner, "_checkpoint_parameter_names", None) is None:
        planner._checkpoint_parameter_names = tuple(
            name
            for name, parameter in planner.named_parameters()
            if parameter.requires_grad
        )
    tasks = list(PRIMITIVE_TASK_PATTERNS) if args.task == "all" else [args.task]
    descriptors = [{"task": task, "env_kwargs": {}} for task in tasks]
    evaluation_descriptors=descriptors
    if revision is not None:
        descriptors = revision.descriptors("optimizer")
        evaluation_descriptors = revision.descriptors("development")
    if getattr(args,"research_rollout_manifest",None):
        from test_regr.VLABenchAgentInterface.research.experiments import rollout_descriptors
        descriptors=rollout_descriptors(args.research_rollout_manifest,"train")
        evaluation_descriptors=rollout_descriptors(args.research_rollout_manifest,"validation")
        if getattr(args,"research_eval_episodes_per_family",0):
            from test_regr.VLABenchAgentInterface.research.experiments import family_episodes
            evaluation_descriptors=family_episodes(evaluation_descriptors,args.research_eval_episodes_per_family,args.seed)
            args.stage2_eval_rollouts_per_task=1
    stage2_dfa_enabled = _stage2_dfa_enabled(args, resume_payload)
    if vlabench_dfa_mode == "grammar":
        _status(f"Stage 2 DFA decoding EAI={'on' if stage2_dfa_enabled else 'off'}; "
                "VLABench simulator sampling and replay use observation-bound plan grammar")
    else:
        _status(f"Stage 2 DFA decoding={'on' if stage2_dfa_enabled else 'off (free sampling and replay)'}")
    eai_reward_protocol = observed_eai.reward_protocol(
        getattr(args, "stage2_eai_reward_protocol", "auto"), resume_payload
    )
    stage2 = JointReinforcementProgram(
        runtime,
        planner,
        controller,
        planner_optimizer=planner_optimizer,
        controller_optimizer=controller_optimizer,
        env_factory=_factory(args.env_factory),
        controller_task_instructions=control_task_instructions,
        controller_camera_names=getattr(args, "controller_camera_names", None),
        eai_supervised_examples=eai_train,
        vlabench_supervised_examples=vla_splits["train"],
        controller_anchor_loader=control_loaders["train"],
        eai_num_samples=args.eai_samples,
        eai_supervised_weight=args.stage2_eai_anchor_weight,
        eai_reward_protocol=eai_reward_protocol,
        planner_kl_weight=planner_kl_weight,
        planner_reward_policy=planner_reward_policy,
        planner_reference_state=planner_reference_state,
        reference_replay_per_update=reference_replay_count,
        reference_replay_cursors=((resume_payload or {}).get("stage2_planner_regularization") or {}).get("replay_cursors"),
        dfa_enabled=stage2_dfa_enabled,
        vlabench_grammar_only=vlabench_dfa_mode == "grammar",
        parameter_policy=None if stage2_policy == "none" else stage2_policy,
        device=device,
        num_samples=args.vlabench_planner_samples,
        execute_horizon=4,
        max_steps=args.simulator_max_steps,
        supervised_weight=args.stage2_planner_anchor_weight,
        controller_bc_weight=args.stage2_controller_bc_weight,
        gamma=0.99,
        gae_lambda=0.95,
        ppo_clip=0.2,
        ppo_epochs=args.ppo_epochs,
        ppo_max_log_ratio=args.ppo_max_log_ratio,
        ppo_target_action_log_ratio=args.ppo_target_kl,
        ppo_backtrack_factor=args.ppo_backtrack_factor,
        ppo_min_learning_rate=args.ppo_min_learning_rate,
        value_weight=0.5,
        entropy_weight=0.01,
        max_position_step=args.max_position_step,
        max_rotation_step=args.max_rotation_step,
        ik_tolerance=args.ik_tolerance,
        ik_max_steps=args.ik_max_steps,
        max_consecutive_ik_rejections=args.max_consecutive_ik_rejections,
        execution_assistance=args.execution_assistance,
        assistance_curriculum=getattr(args, "assistance_curriculum", "cosine"),
        assistance_start=getattr(args, "assistance_start", 1.0),
        assistance_end=getattr(args, "assistance_end", 0.0),
        assist_components=assist_components,
        shadow_dagger=getattr(args, "shadow_dagger", False),
        handover_distance=getattr(args, "handover_distance", None),
        hindsight_relabel=getattr(args, "hindsight_relabel", False),
        learning_progress=getattr(args, "learning_progress", False),
        feasibility_weight=getattr(args, "feasibility_weight", 0.15),
        dagger_weight=getattr(args, "dagger_weight", 0.20),
    )
    stage2.round_robin_cursor = cursor
    if getattr(args, "rule_revision_final_eval", False):
        from .utils.rule_revision import evaluate_final
        evaluate_final(args, runtime, planner, stage2, output, _evaluate_eai, resume_payload)
        return
    repair_picks = getattr(args, "stage2_repair_picks", None)
    repair_grounding = getattr(args, "stage2_repair_grounding", False)
    if repair_picks or repair_grounding:
        from .utils.source_pick_repair import train_grounding, train_picks
        if not constrained_pilot or resume_stage != "controller_warmup" or args.execution_assistance != "off":
            raise ValueError("Source repair requires the warmed checkpoint and unassisted constrained pilot settings")
        output.mkdir(parents=True, exist_ok=True)
        phase = "source_pick_repair" if repair_picks else "source_grounding_repair"
        def save_repair(report):
            save_joint_checkpoint(output / "joint_controller_warmup.pt", runtime=runtime, planner=planner,
                                  controller=controller, planner_optimizer=planner_optimizer,
                                  controller_optimizer=controller_optimizer, stage="controller_warmup", epoch=0,
                                  round_robin_cursor=cursor, metrics={**resume_payload["metrics"], phase: report})
        report = train_picks(stage2, repair_picks, save_repair) if repair_picks else train_grounding(stage2, save_repair)
        (output / f"{phase}.json").write_text(json.dumps(report, indent=2))
        return
    if getattr(args, "stage2_matched_controls", None):
        from .utils.matched_vlabench import TASKS, run_comparisons
        if not constrained_pilot or resume_stage != "controller_warmup" or args.execution_assistance != "off":
            raise ValueError("Matched diagnostics require a warmed checkpoint, constrained pilot configuration and assistance off")
        output.mkdir(parents=True, exist_ok=True)
        run_comparisons(stage2, args.stage2_matched_controls, output / "matched_rollouts.jsonl",
                        tasks=args.stage2_matched_tasks or TASKS,
                        controller_check=getattr(args, "stage2_check_repaired_controller", False))
        return
    if constrained_pilot:
        from .utils.constrained_stage2 import run_pilot

        output.mkdir(parents=True, exist_ok=True)

        def save_pilot_checkpoint(path, state):
            return save_joint_checkpoint(
                path, runtime=runtime, planner=planner, controller=controller,
                planner_optimizer=planner_optimizer, controller_optimizer=controller_optimizer,
                stage="stage2", epoch=0, round_robin_cursor=cursor,
                metrics={
                    **state.get("final", {}),
                    "stage2_dfa": "on", "stage2_vlabench_dfa": "grammar",
                    "stage2_parameter_policy": "freeze_shared",
                    "retention_eligible": False,
                    "constrained_stage2": state,
                    "fallback_path": str(best_stage1) if best_stage1 is not None else None,
                    **({"initialization": initialization} if initialization is not None else {}),
                },
            )

        run_pilot(
            stage2, mode=planner_update,
            seed=args.seed if args.stage2_training_seed is None else args.stage2_training_seed,
            eai_train=eai_train, eai_valid=eai_valid, descriptors=descriptors,
            evaluation_descriptors=evaluation_descriptors, output=output,
            initialization=best_stage1 if resume_stage == "controller_warmup" else None,
            resume=resume_payload["metrics"]["constrained_stage2"] if resume_stage == "stage2" else None,
            settings={key: getattr(args, key) for key in (
                "env_factory", "knowledge", "observation_mode", "simulator_max_steps",
                "vlabench_planner_samples", "max_position_step", "max_rotation_step",
                "ik_tolerance", "ik_max_steps", "max_consecutive_ik_rejections",
                "eai_max_steps", "controller_camera_names", "constraint_profile",
                "grounding_policy", "motion_geometry", "research_perception",
            )},
            save_checkpoint=save_pilot_checkpoint, progress=_status,
        )
        return
    if assist_ablation_modes:
        if resume_stage != "stage2":
            _status(
                "WARNING: assist ablation is running on a checkpoint that has not completed "
                f"Stage 2 (resume stage={resume_stage!r})"
            )
        report = run_assist_ablation(
            stage2,
            descriptors,
            rollouts_per_task=args.assist_ablation_rollouts,
            seed=args.seed + 100000,
            modes=assist_ablation_modes,
            progress=_status,
            output=args.assist_ablation_output or output / "assist_ablation.json",
        )
        _json({"stage": "assist-ablation", "resume": args.resume, "report": report})
        return
    if (
        args.stage2_eval_rollouts_per_task > 0
        and start_stage2 == 0
        and resume_stage != "stage2"
    ):
        _status(
            "evaluating the Stage 1/controller-warm-up baseline on fixed-seed "
            f"VLABench rollouts={args.stage2_eval_rollouts_per_task} per task"
        )
        baseline = stage2.evaluate_rollouts(
            evaluation_descriptors,
            rollouts_per_task=args.stage2_eval_rollouts_per_task,
            seed=args.seed + 100000,
        )
        baseline_reference = {
            key: baseline.get(key)
            for key in ("success_rate", "positive_return_rate", "return", "valid_rate", "steps")
        }
        eai_baseline = _evaluate_eai(
            planner,
            runtime,
            eai_valid,
            limit=args.validation_limit,
            reward_protocol=eai_reward_protocol,
            bind_policy=lambda context: stage2._policy_dfa("eai", context),
        )
        eai_baseline_reference = {
            "goal_success": float(eai_baseline["goal_success"]),
            "goal_recall": float(eai_baseline["goal_recall"]),
        }
        preflight_eligible = stage2_preflight_eligible(
            baseline,
            min_vlabench_success_rate=args.stage2_preflight_min_vlabench_success_rate,
            min_successful_tasks=args.stage2_preflight_min_successful_tasks,
            min_positive_return_rate=args.stage2_preflight_min_positive_return_rate,
            max_ik_truncation_rate=args.stage2_preflight_max_ik_truncation_rate,
        )
        vla_planning_baseline = None
        if getattr(args, "stage2_eval_planning", True):
            _status("evaluating the Stage 1 baseline non-interactive VLABench planning progress score")
            planning_limit = args.stage2_eval_planning_limit or args.validation_limit
            eval_planning_examples = (
                vla_splits.get(args.stage2_eval_planning_split, vla_splits["validation"])
                if args.stage2_eval_planning_split != "all" else load_planning_examples(args.vlabench_planning_dir)
            )
            if planning_limit:
                eval_planning_examples = eval_planning_examples[:planning_limit]
            with runtime.domain_scope("vlabench"):
                vla_planning_baseline = evaluate_planner(
                    planner.for_domain("vlabench"),
                    eval_planning_examples,
                    _runtime_adapter(runtime, "vlabench"),
                )
        _json({
            "stage": "stage2-baseline-evaluation",
            "eai": eai_baseline,
            "vlabench": baseline,
            "vlabench_planning": vla_planning_baseline,
            "preflight_eligible": preflight_eligible,
            "stage2_vlabench_dfa": vlabench_dfa_mode,
        })
        if not preflight_eligible:
            _json({
                "stage": "stage2-skipped",
                "reason": "VLABench controller preflight gate",
                "minimum_vlabench_success_rate": args.stage2_preflight_min_vlabench_success_rate,
                "minimum_successful_vlabench_tasks": args.stage2_preflight_min_successful_tasks,
                "minimum_positive_return_rate": args.stage2_preflight_min_positive_return_rate,
                "maximum_ik_truncation_rate": args.stage2_preflight_max_ik_truncation_rate,
                "vlabench": baseline,
            })
            return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    best_key = None
    best_path = None
    best_selection_metrics = None
    if resumed_prior_best is not None:
        candidate_path = Path(str(resumed_prior_best.get("path", "")))
        candidate_key = resumed_prior_best.get("key")
        candidate_metrics = resumed_prior_best.get("selection_metrics")
        candidate_ok = candidate_metrics is not None and not selection_rejections(
            candidate_metrics, min_success=args.stage2_min_vlabench_success_rate,
            min_tasks=args.stage2_min_successful_tasks, max_ik=args.stage2_max_ik_truncation_rate)
        if candidate_path.is_file() and isinstance(candidate_key, (list, tuple)) and candidate_ok:
            best_path = candidate_path.resolve()
            best_key = tuple(float(value) for value in candidate_key)
            best_selection_metrics = candidate_metrics
        else:
            _status("prior best Stage 2 checkpoint lacks eligible fixed-seed evaluation metadata; not promoted")
    if (
        resume_stage == "stage2"
        and resume_payload is not None
        and "next_round" not in resume_payload
    ):
        if not selection_rejections(
            resume_payload["metrics"], min_success=args.stage2_min_vlabench_success_rate,
            min_tasks=args.stage2_min_successful_tasks, max_ik=args.stage2_max_ik_truncation_rate):
            best_key = stage2_selection_key(resume_payload["metrics"])
            best_path = Path(args.resume).resolve()
            best_selection_metrics = resume_payload["metrics"]
        else:
            _status(
                "resume checkpoint is not a Stage 2 best candidate: "
                f"VLABench success={float(resume_payload['metrics']['vlabench']['success_rate']):.3f} "
                f"requires {args.stage2_min_vlabench_success_rate:.3f}"
            )
    stage2_aborted = False
    last_retention_eligible = (resume_payload or {}).get("metrics", {}).get("retention_eligible", True)
    for epoch in range(start_stage2, args.stage2_epochs):
        continuing_epoch = epoch == start_stage2 and start_stage2_round > 0
        first_round = start_stage2_round if continuing_epoch else 0
        initial_metrics = resumed_stage2_metrics if continuing_epoch else None
        if first_round == args.stage2_rounds_per_epoch:
            _status(f"Stage 2 epoch {epoch + 1}/{args.stage2_epochs} resuming evaluation after {first_round} completed training rounds")
        else:
            _status(f"Stage 2 epoch {epoch + 1}/{args.stage2_epochs} training")

        def save_round_progress(next_round, partial_metrics, *, current_epoch=epoch):
            prior_best = None
            if best_path is not None and best_key is not None:
                prior_best = {"path": str(best_path), "key": list(best_key),
                              "selection_metrics": best_selection_metrics}
            progress_path = save_joint_checkpoint(
                output / "joint_stage2_progress.pt",
                runtime=runtime,
                planner=planner,
                controller=controller,
                planner_optimizer=planner_optimizer,
                controller_optimizer=controller_optimizer,
                stage="stage2",
                epoch=current_epoch,
                next_round=next_round,
                round_robin_cursor=stage2.round_robin_cursor,
                metrics={
                    "stage2_dfa": "on" if stage2_dfa_enabled else "off",
                    "stage2_vlabench_dfa": vlabench_dfa_mode,
                    "stage2_parameter_policy": stage2_policy,
                    "stage2_eai_reward_protocol": eai_reward_protocol,
                    "stage2_retention_policy": args.stage2_retention_policy,
                    "retention_eligible": last_retention_eligible,
                    "partial_training": dict(partial_metrics),
                    "prior_best": prior_best,
                    "baseline_reference": baseline_reference,
                    "eai_baseline_reference": eai_baseline_reference,
                    **({"initialization": initialization} if initialization is not None else {}),
                    "fallback_path": (
                        str(best_stage1) if best_stage1 is not None else None
                    ),
                },
            )
            _status(
                f"saved Stage 2 progress checkpoint={progress_path} "
                f"next_round={next_round}"
            )

        metrics = stage2.train_alternating_epoch(
            eai_train,
            descriptors,
            rounds=args.stage2_rounds_per_epoch,
            vlabench_rollouts_per_update=args.vlabench_rollouts,
            start_round=first_round,
            current_epoch=epoch,
            total_epochs=args.stage2_epochs,
            initial_metrics=initial_metrics,
            round_callback=save_round_progress,
        )
        if revision is not None:
            metrics["rule_revision"] = revision.advance(epoch, runtime)
            _status(f"rule revision {metrics['rule_revision']['domains']}")
        metrics["stage2_dfa"] = "on" if stage2_dfa_enabled else "off"
        metrics["stage2_vlabench_dfa"] = vlabench_dfa_mode
        metrics["stage2_parameter_policy"] = stage2_policy
        metrics["stage2_eai_reward_protocol"] = eai_reward_protocol
        metrics["stage2_retention_policy"] = args.stage2_retention_policy
        metrics["stage2_evaluation"] = {
            "source": "fixed_seed_rollouts" if args.stage2_eval_rollouts_per_task > 0 else "training_rollouts",
            "rollouts_per_task": args.stage2_eval_rollouts_per_task,
            "seed": args.seed + 100000 if args.stage2_eval_rollouts_per_task > 0 else None,
        }
        if args.stage2_eval_rollouts_per_task > 0:
            metrics["eai_training"] = metrics["eai"]
            eai_evaluation = _evaluate_eai(
                planner,
                runtime,
                eai_valid,
                limit=args.validation_limit,
                reward_protocol=eai_reward_protocol,
                bind_policy=lambda context: stage2._policy_dfa("eai", context),
            )
            metrics["eai"] = {
                **metrics["eai_training"],
                "success": eai_evaluation["goal_success"],
                "goal_recall": eai_evaluation["goal_recall"],
                "evaluation": eai_evaluation,
            }
            metrics["vlabench_training"] = metrics["vlabench"]
            metrics["vlabench"] = stage2.evaluate_rollouts(
                evaluation_descriptors,
                rollouts_per_task=args.stage2_eval_rollouts_per_task,
                seed=args.seed + 100000,
            )
            if getattr(args, "stage2_eval_planning", True):
                _status(f"Stage 2 epoch {epoch + 1}/{args.stage2_epochs} non-interactive VLABench planning validation")
                planning_limit = args.stage2_eval_planning_limit or args.validation_limit
                eval_planning_examples = (
                    vla_splits.get(args.stage2_eval_planning_split, vla_splits["validation"])
                    if args.stage2_eval_planning_split != "all" else load_planning_examples(args.vlabench_planning_dir)
                )
                if planning_limit:
                    eval_planning_examples = eval_planning_examples[:planning_limit]
                with runtime.domain_scope("vlabench"):
                    metrics["vlabench_planning"] = evaluate_planner(
                        planner.for_domain("vlabench"),
                        eval_planning_examples,
                        _runtime_adapter(runtime, "vlabench"),
                    )
        retention_eligible = True
        if args.stage2_eval_rollouts_per_task > 0:
            retention_eligible = stage2_preflight_eligible(
                metrics["vlabench"],
                min_vlabench_success_rate=args.stage2_preflight_min_vlabench_success_rate,
                min_successful_tasks=args.stage2_preflight_min_successful_tasks,
                min_positive_return_rate=args.stage2_preflight_min_positive_return_rate,
                max_ik_truncation_rate=args.stage2_preflight_max_ik_truncation_rate,
            )
        baseline_ok = stage2_baseline_regression_eligible(
            metrics["vlabench"],
            baseline_reference,
            max_success_regression=args.stage2_max_baseline_success_regression,
        )
        retention_reasons = []
        if not retention_eligible:
            retention_reasons.append("vlabench_preflight_gate_failed")
        if not baseline_ok:
            retention_reasons.append("vlabench_success_regression")
        eai_reasons = eai_retention_rejections(
            metrics["eai"], eai_baseline_reference,
            max_success_regression=args.stage2_max_eai_success_regression,
            max_recall_regression=args.stage2_max_eai_recall_regression,
        )
        retention_reasons.extend(eai_reasons)
        for reason in eai_reasons:
            field, baseline_field, tolerance = (
                ("success", "goal_success", args.stage2_max_eai_success_regression)
                if reason == "eai_success_regression" else
                ("goal_recall", "goal_recall", args.stage2_max_eai_recall_regression)
            )
            _status(
                f"EAI {field} retention rejected: observed={float(metrics['eai'][field]):.6f}, "
                f"baseline={float(eai_baseline_reference[baseline_field]):.6f}, "
                f"allowed_regression={tolerance:.6f}; "
                f"retention_policy={args.stage2_retention_policy}"
            )
        eai_baseline_ok = not eai_reasons
        metrics["baseline_reference"] = baseline_reference
        metrics["eai_baseline_reference"] = eai_baseline_reference
        metrics["baseline_regression_eligible"] = baseline_ok
        metrics["eai_baseline_regression_eligible"] = eai_baseline_ok
        retention_eligible = retention_eligible and baseline_ok and eai_baseline_ok
        metrics["retention_eligible"] = retention_eligible
        metrics["retention_rejection_reasons"] = retention_reasons
        if initialization is not None:
            metrics["initialization"] = initialization
        last_retention_eligible = retention_eligible
        metrics["fallback_path"] = (
            str(best_stage1) if best_stage1 is not None else None
        )
        rejection_reasons = selection_rejections(
            metrics, min_success=args.stage2_min_vlabench_success_rate,
            min_tasks=args.stage2_min_successful_tasks, max_ik=args.stage2_max_ik_truncation_rate)
        metrics["best_candidate_rejection_reasons"] = rejection_reasons
        path = save_joint_checkpoint(
            output / f"joint_stage2_epoch_{epoch:03d}.pt",
            runtime=runtime,
            planner=planner,
            controller=controller,
            planner_optimizer=planner_optimizer,
            controller_optimizer=controller_optimizer,
            stage="stage2",
            epoch=epoch,
            round_robin_cursor=stage2.round_robin_cursor,
            metrics=metrics,
        )
        key = stage2_selection_key(metrics)
        eligible = not rejection_reasons
        if eligible and (best_key is None or key > best_key):
            best_key, best_path = key, path
            best_selection_metrics = metrics
        _json({
            "stage": "stage2",
            "epoch": epoch,
            "checkpoint": path,
            "best_candidate_eligible": eligible,
            "best_candidate_rejection_reasons": rejection_reasons,
            "retention_eligible": retention_eligible,
            "minimum_vlabench_success_rate": args.stage2_min_vlabench_success_rate,
            "minimum_successful_vlabench_tasks": args.stage2_min_successful_tasks,
            "maximum_ik_truncation_rate": args.stage2_max_ik_truncation_rate,
            "maximum_baseline_success_regression": args.stage2_max_baseline_success_regression,
            "metrics": metrics,
        })
        if not retention_eligible:
            if args.stage2_retention_policy == "continue":
                _json({"stage": "stage2-retention-rejected-continued", "epoch": epoch,
                       "checkpoint": path, "retention_rejection_reasons": retention_reasons,
                       "reason": "explicit diagnostic continuation; rejected epoch remains ineligible for best selection"})
                continue
            restore_path = best_path or best_stage1
            if restore_path is not None:
                restored = load_joint_checkpoint(
                    restore_path,
                    runtime=runtime,
                    planner=planner,
                    controller=controller,
                    planner_optimizer=planner_optimizer,
                    controller_optimizer=controller_optimizer,
                    map_location=device,
                )
                stage2.round_robin_cursor = int(restored["round_robin_cursor"])
            _json({
                "stage": "stage2-aborted",
                "reason": "fixed-seed retention gate failed",
                "retention_rejection_reasons": retention_reasons,
                "rejected_checkpoint": path,
                "restored_checkpoint": restore_path,
                "minimum_positive_return_rate": args.stage2_preflight_min_positive_return_rate,
                "maximum_ik_truncation_rate": args.stage2_preflight_max_ik_truncation_rate,
                "vlabench": metrics["vlabench"],
            })
            stage2_aborted = True
            break
    if best_path is not None:
        payload = load_joint_checkpoint(
            best_path,
            runtime=runtime,
            planner=planner,
            controller=controller,
            planner_optimizer=planner_optimizer,
            controller_optimizer=controller_optimizer,
            map_location=device,
        )
        selected = save_joint_checkpoint(
            output / "joint_stage2_best.pt",
            runtime=runtime,
            planner=planner,
            controller=controller,
            planner_optimizer=planner_optimizer,
            controller_optimizer=controller_optimizer,
            stage="stage2",
            epoch=int(payload["epoch"]),
            round_robin_cursor=int(payload["round_robin_cursor"]),
            metrics=payload.get("metrics", {}),
        )
        _json({"stage": "stage2-best", "checkpoint": selected, "source": best_path})
        if repair_config is not None:
            from .transfer.repair.common import save_checkpoint as save_repair_planner
            selected_hash = sha(selected)
            export = output / "joint_source_rl_planner.pt"
            save_repair_planner(export, planner, runtime, "joint", int(payload["epoch"]) + 1, selected_hash,
                                provenance={"method": "source-only-joint-rl", "initialization": initialization,
                                            "joint_checkpoint_sha256": selected_hash})
            _json({"stage": "source-rl-planner-export", "checkpoint": export, "source": selected})
    elif not stage2_aborted:
        _json({
            "stage": "stage2-best-skipped",
            "reason": "no epoch met fixed-seed evaluation, success, task-coverage, IK-feasibility and retention gates",
            "minimum_vlabench_success_rate": args.stage2_min_vlabench_success_rate,
            "minimum_successful_vlabench_tasks": args.stage2_min_successful_tasks,
            "maximum_ik_truncation_rate": args.stage2_max_ik_truncation_rate,
            "maximum_baseline_success_regression": args.stage2_max_baseline_success_regression,
        })


@agents.native_stage("evaluation", "eai", "vlabench")
def command_evaluate_planning(args):
    from .eval_planning import run_planning_evaluation
    run_planning_evaluation(args)


def command_promote_constrained_stage2(args):
    from .utils.constrained_stage2 import promote

    _json({"stage": "constrained-stage2-promoted", "checkpoint": promote(args.reports, args.output)})


def build_parser():
    from test_regr.VLABenchAgentInterface.prompt_protocol import add_no_dfa_official_argument
    parser = argparse.ArgumentParser(description="Unified EAI/VLABench dynamic-activation training")
    agents.agent_arguments(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)
    agent = subparsers.add_parser("train-agent", help="run joint SolverPOI then joint reinforcement learning")
    add_no_dfa_official_argument(agent)
    from test_regr.VLABenchAgentInterface.prompt_protocol import add_prompt_knowledge_argument
    add_prompt_knowledge_argument(agent)
    mode = agent.add_mutually_exclusive_group(required=True)
    mode.add_argument("--two-stage", action="store_true", help="run supervised training followed by RL")
    mode.add_argument("--ce-only", action="store_true",
                      help="planner cross-entropy baseline: no DFA loss or decoding masks, no RL, "
                           "and no extra controller warm-up; retain Stage 1 controller behavior cloning")
    mode.add_argument("--ce-dfa-only", action="store_true",
                      help="DFA-masked planner cross entropy for both EAI and VLABench, with DFA decoding; "
                           "no allowed-mass loss, primal-dual training, RL, or extra controller warm-up; "
                           "retain Stage 1 controller behavior cloning")
    mode.add_argument("--ce-dfa-mass-only", action="store_true",
                      help="masked CE plus allowed-token-mass loss for both planners; no primal-dual or RL; "
                           "validate VLABench with and without DFA, retaining Stage 1 controller BC")
    agent.add_argument("--ce-dfa-mass-weight", type=float, default=0.5,
                       help="allowed-mass weight for --ce-dfa-mass-only, in (0, 1]; 1 equals full CE for allowed targets")
    agent.add_argument("--eai-dataset", default="all")
    agent.add_argument("--eai-split", default="train")
    agent.add_argument("--eai-data-path")
    agent.add_argument("--eai-limit", type=int)
    from test_regr.EmbodiedAgentInterface.utils.token_counts import add_token_count_arguments
    add_token_count_arguments(agent, joint=True)
    agent.add_argument("--eai-max-steps", type=int, default=60)
    agent.add_argument("--eai-reward-mode", choices=["binary", "dense"], default="dense")
    add_knowledge_argument(agent)
    agent.add_argument("--observation-mode", choices=("visual", "metadata-assisted"), default="visual",
                       help="ground property observations from vision or privileged scene metadata")
    add_holdout_arguments(agent)
    agent.add_argument("--vlabench-planning-dir", default=str(DEFAULT_VLABENCH_PLANNING.parent / "planning_train"))
    agent.add_argument("--control-source", default=str(DEFAULT_VLABENCH_CONTROL))
    agent.add_argument("--vlabench-limit", type=int)
    agent.add_argument("--output", default=str(DEFAULT_OUTPUT))
    agent.add_argument("--resume")
    agent.add_argument("--initialize-from", help="load Stage 1 weights with fresh optimizers and a new epoch counter")
    agent.add_argument("--initialize-from-repair", nargs=2, metavar=("CONFIG", "CHECKPOINT"),
                       help="start source Stage 2 from a trained Joint repair planner after controller BC warm-up")
    agent.add_argument("--repair-source-config", type=Path,
                       help="reuse the frozen repair source audit when resuming source-only Joint RL")
    agent.add_argument("--resume-adapter")
    agent.add_argument("--planner-model", default=DEFAULT_MODEL_ID)
    agent.add_argument("--planner-decoder-hidden-dim", type=int, default=512)
    agent.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    agent.add_argument("--device")
    agent.add_argument("--seed", type=int, default=42)
    agent.add_argument("--stage1-epochs", type=int, default=5)
    agent.add_argument("--save-initialization", action="store_true")
    agent.add_argument("--allow-internal-evaluation-training", action="store_true",
                       help="explicit historical internal experiment on the canonical official evaluation corpus")
    agent.add_argument("--scene-verified-training-references", action="store_true",
                       help="freeze audited density references in memory without altering dataset files")
    agent.add_argument("--stage2-epochs", type=int, default=3)
    repair_modes = agent.add_mutually_exclusive_group()
    repair_modes.add_argument("--stage2-repair-picks", type=Path, help="Fit the controller on verified source pick trajectories")
    repair_modes.add_argument("--stage2-repair-grounding", action="store_true", help="Fit the VLABench head on live source scenes")
    repair_modes.add_argument("--stage2-matched-controls", type=Path,
                       help="Run matched VLABench diagnostics using a completed source positive-control JSONL")
    agent.add_argument("--stage2-check-repaired-controller", action="store_true",
                       help="On matched controls, evaluate only the expert plan with the learned controller")
    agent.add_argument("--stage2-matched-tasks", nargs="+", choices=(
        "select_chemistry_tube", "select_fruit", "insert_flower", "add_condiment"),
        help="Run the three matched resets for each selected source task")
    agent.add_argument("--stage2-planner-update",
                       choices=("reinforce", "constrained-es", "constrained-reinforce"),
                       default="reinforce", help="opt into the frozen-head Stage 2 optimizer comparison")
    agent.add_argument("--stage2-training-seed", type=int,
                       help="constrained pilot training seed, independent of dataset and evaluation seeds")
    agent.add_argument("--stage2-dfa", choices=("on", "off"), default="on",
                       help="Stage 2 planner DFA masking for both domains; off uses free sampling, replay "
                            "and planning validation, bypassing task-pattern DFAs and DFA acceptance checks")
    agent.add_argument("--stage2-eai-reward-protocol", choices=("auto", observed_eai.OBSERVED, observed_eai.LEGACY),
                       default="auto", help="Use observed EAI scoring for new Stage 2 runs and the saved protocol on resume.")
    agent.add_argument("--stage2-vlabench-dfa", choices=("inherit", "grammar"), default="inherit",
                       help="use observation-bound grammar for VLABench simulator sampling, replay, and evaluation")
    agent.add_argument("--rule-revision", choices=("off", "frozen", "adaptive"), default="off")
    agent.add_argument("--rule-revision-manifest", type=Path)
    agent.add_argument("--rule-revision-require-full", action="store_true")
    agent.add_argument("--rule-revision-preflight", action="store_true", help="check full experiment inputs without loading a model")
    agent.add_argument("--rule-revision-final-eval", action="store_true")
    agent.add_argument("--rule-revision-final-planning-dir", type=Path)
    agent.add_argument("--stop-after-controller-warmup", action="store_true")
    agent.add_argument("--stage1-rounds-per-epoch", type=int,
                       help="paired domain updates per epoch; defaults to the larger planner dataset size, "
                            "cycling the smaller domain so both datasets are covered")
    agent.add_argument("--stage1-dfa-loss", choices=("on", "off"), default="on",
                       help="Stage 1 trains on the DFA: allowed-mass loss along the DFA path plus the primal-dual "
                            "constraint loss of the generation graph (off = cross entropy only)")
    agent.add_argument("--stage1-masked-ce-domains", default="vlabench",
                       help="domains trained on the softmax restricted to the DFA-allowed labels at each step (what "
                            "decoding samples from); others keep plain cross entropy; 'none' disables it")
    agent.add_argument("--stage1-dfa-mass-weight", type=float, default=0.0,
                       help="weight of the allowed-mass term (redundant with cross entropy on teacher-forced steps)")
    agent.add_argument("--stage1-pmd-weight", type=float, default=1.0)
    agent.add_argument("--stage1-dual-lr", type=float, default=0.05)
    agent.add_argument("--stage1-dfa-mass-steps", type=int, default=12,
                       help="score the allowed-mass loss at this many random steps per item (0 = every step)")
    agent.add_argument("--stage1-dfa-domains", default="eai,vlabench", help="domains trained on the DFA loss")
    agent.add_argument("--stage1-dfa-lookahead-domains", default="vlabench",
                       help="domains whose allowed set also needs a reachable completion (slow for eai)")
    agent.add_argument("--stage1-pmd-domains", default="vlabench",
                       help="domains given the primal-dual constraint loss (the allowed-mass loss is always on)")
    agent.add_argument("--stage2-rounds-per-epoch", type=int, default=10)
    agent.add_argument(
        "--stage2-min-vlabench-success-rate",
        type=_unit_interval,
        default=0.10,
        help="minimum rollout success required for an epoch to become joint_stage2_best.pt",
    )
    agent.add_argument(
        "--stage2-min-successful-tasks",
        type=int,
        default=3,
        help="minimum number of VLABench task families with at least one successful rollout",
    )
    agent.add_argument(
        "--stage2-max-ik-truncation-rate",
        type=_unit_interval,
        default=0.25,
        help="maximum fraction of VLABench rollouts terminated by unrecoverable IK",
    )
    agent.add_argument(
        "--stage2-preflight-min-vlabench-success-rate",
        type=_unit_interval,
        default=0.0,
        help="minimum fixed-seed baseline success required before Stage 2",
    )
    agent.add_argument(
        "--stage2-preflight-min-successful-tasks",
        type=int,
        default=0,
        help="minimum task families with baseline success required before Stage 2",
    )
    agent.add_argument(
        "--stage2-preflight-min-positive-return-rate",
        type=_unit_interval,
        default=0.01,
        help="minimum fixed-seed fraction with positive VLABench task signal before Stage 2",
    )
    agent.add_argument(
        "--stage2-preflight-max-ik-truncation-rate",
        type=_unit_interval,
        default=0.50,
        help="maximum fixed-seed baseline IK truncation allowed before Stage 2",
    )
    agent.add_argument("--stage2-max-baseline-success-regression", type=_unit_interval, default=0.0,
        help="maximum fixed-seed VLABench success regression allowed relative to Stage 1",
    )
    agent.add_argument("--stage2-retention-policy", choices=("abort", "continue"), default="abort",
        help="abort on a failed retention gate (default), or explicitly continue a diagnostic experiment; "
             "rejected epochs remain ineligible for best-checkpoint selection")
    agent.add_argument("--stage2-eai-anchor-weight", type=float, default=0.5,
                       help="Stage 2 EAI supervised anchor weight; 0 disables it for RL-only updates")
    agent.add_argument("--stage2-planner-kl-weight", type=float, default=None,
                       help="frozen initialization-policy KL weight (fresh Stage 2: 0.05; resume: saved value)")
    agent.add_argument("--stage2-planner-reward", choices=("dense", "success-gated"), default=None,
                       help="planner reward (fresh Stage 2: success-gated; resume: saved policy); controller keeps dense rewards")
    agent.add_argument("--stage2-reference-replay-per-update", type=int, default=None,
                       help="task-balanced frozen-policy KL replay of training observations per domain update (fresh: 2; resume: saved)")
    agent.add_argument("--stage2-planner-anchor-weight", type=float, default=0.25,
        help="Stage 1 supervised planner-anchor weight during Joint RL",
    )
    agent.add_argument("--stage2-controller-bc-weight", type=float, default=0.25,
        help="Stage 1 controller behavior-cloning anchor weight during Joint RL",
    )
    agent.add_argument(
        "--ppo-target-kl", type=float, default=0.03,
        help="Approximate-KL trust-region target for controller PPO.",
    )
    agent.add_argument("--ppo-max-log-ratio", type=float, default=2.0)
    agent.add_argument("--eai-samples", type=int, default=8)
    agent.add_argument("--vlabench-planner-samples", type=int, default=4)
    agent.add_argument("--vlabench-rollouts", type=int, default=8)
    agent.add_argument(
        "--stage2-eval-rollouts-per-task",
        type=int,
        default=10,
        help="fixed-seed held-out simulator rollouts per task before RL and after each Stage 2 epoch; use 0 to disable",
    )
    agent.add_argument(
        "--stage2-eval-planning",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="evaluate non-interactive VLABench planning progress score during Stage 2 evaluation",
    )
    agent.add_argument(
        "--stage2-eval-planning-limit",
        type=int,
        default=None,
        help="maximum VLABench planning examples to evaluate during Stage 2 validation (defaults to --validation-limit)",
    )
    agent.add_argument(
        "--stage2-eval-planning-split",
        choices=("validation", "test", "train", "all"),
        default="validation",
        help="VLABench planning split to evaluate during Stage 2 validation (default: validation)",
    )
    agent.add_argument("--planner-learning-rate", type=float, default=2e-5)
    agent.add_argument("--controller-learning-rate", type=float, default=3e-4)
    agent.add_argument("--controller-rl-learning-rate", type=float, default=3e-5)
    agent.add_argument(
        "--stage2-freeze-shared-backbone",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="(Deprecated) Use --stage2-parameter-policy instead.",
    )
    agent.add_argument(
        "--stage2-parameter-policy",
        choices=("auto", "freeze_shared", "freeze_inactive", "none", "pcgrad_protected_eai"),
        default="auto",
        help="Stage 2 policy: auto trains shared adapters for new runs and preserves the saved policy on resume",
    )
    agent.add_argument(
        "--stage2-max-eai-success-regression",
        type=float,
        default=0.0,
        help="maximum absolute EAI success loss allowed relative to the Stage 1 baseline",
    )
    agent.add_argument(
        "--stage2-max-eai-recall-regression",
        type=float,
        default=0.02,
        help="maximum absolute EAI recall loss allowed relative to the Stage 1 baseline",
    )
    agent.add_argument("--controller-warmup-steps", type=int, default=20000)
    agent.add_argument("--stage1-eai-loss-weight", type=float, default=3.0)
    agent.add_argument("--stage1-eai-warmup-steps", type=int, default=350)
    agent.add_argument("--stage1-min-positive-reward-rate", type=float, default=0.05)
    agent.add_argument("--stage1-min-goal-recall", type=float, default=0.20)
    agent.add_argument("--stage1-min-goal-success", type=float, default=0.10)
    agent.add_argument(
        "--validation-limit", type=int, default=None,
        help="Maximum validation examples; the default scores the complete canonical holdout.",
    )
    agent.add_argument("--task", choices=["all", *PRIMITIVE_TASK_PATTERNS], default="all")
    agent.add_argument("--env-factory", default="test_regr.VLABenchAgentInterface.simulation.environment:create_environment")
    agent.add_argument("--simulator-max-steps", type=int, default=400)
    agent.add_argument("--max-position-step", type=float, default=0.02)
    agent.add_argument("--max-rotation-step", type=float, default=0.10)
    agent.add_argument("--ik-tolerance", type=float, default=5e-3)
    agent.add_argument("--ik-max-steps", type=int, default=200)
    agent.add_argument("--ppo-epochs", type=int, default=2)
    agent.add_argument("--ppo-backtrack-factor", type=float, default=0.5)
    agent.add_argument("--ppo-min-learning-rate", type=float, default=1e-7)
    agent.add_argument(
        "--execution-assistance",
        choices=("off", "train-only", "on"),
        default="train-only",
        help="train-only excludes deterministic execution assistance from fixed-seed evaluation",
    )
    agent.add_argument(
        "--assistance-curriculum",
        choices=("none", "linear", "cosine"),
        default="cosine",
        help="annealing schedule for execution assistance during Stage 2 reinforcement learning",
    )
    agent.add_argument("--assistance-start", type=float, default=1.0)
    agent.add_argument("--assistance-end", type=float, default=0.0)
    agent.add_argument(
        "--assist-components",
        default="all",
        help=(
            "comma-separated execution-assistance families active while assistance is enabled: "
            "orientation (expert grasp orientation), approach (xyz keypoint blend), skills "
            "(scripted press/pour/pull/lift/place/insert) and latch (grasp latch/attachment); "
            "'all' is the historical behaviour. Omitting 'orientation' executes the policy's own "
            "grasp orientation and trains it toward the expert orientation as a supervised label."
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
    agent.add_argument(
        "--assist-ablation-rollouts",
        type=int,
        default=0,
        help=(
            "when positive, evaluate the resumed checkpoint on this many fixed-seed rollouts per "
            "task under each --assist-ablation-modes and exit without training"
        ),
    )
    agent.add_argument(
        "--assist-ablation-modes",
        default="unassisted,orientation_only,full",
        help=(
            "comma-separated modes: unassisted, orientation_only, approach_only, "
            "orientation_approach, no_orientation, no_latch, full, or a custom a+b component list; "
            "the first mode is the paired reference"
        ),
    )
    agent.add_argument(
        "--assist-ablation-output",
        help="JSON path for the ablation report (default: <output>/assist_ablation.json)",
    )
    agent.add_argument(
        "--feasibility-weight",
        type=float,
        default=0.15,
        help="Stage 2 controller kinematic feasibility regularizer weight",
    )
    agent.add_argument(
        "--dagger-weight",
        type=float,
        default=0.20,
        help="Stage 2 controller auxiliary imitation loss weight on assisted transitions",
    )
    agent.add_argument(
        "--max-consecutive-ik-rejections",
        type=int,
        default=3,
        help="resample this many infeasible action chunks before truncating a rollout",
    )
    agent.add_argument("--max-entities", type=int, default=64)
    agent.add_argument("--max-operations", type=int, default=12)
    # Existing VLABench controller loader/model settings.
    agent.add_argument("--limit", type=int)
    agent.add_argument("--batch-size", type=int, default=8)
    agent.add_argument("--workers", type=int, default=0)
    agent.add_argument("--video-decoder-cache-size", type=int, default=8)
    agent.add_argument("--action-horizon", type=int, default=16)
    agent.add_argument("--max-views", type=int, default=4)
    agent.add_argument("--controller-camera-names", nargs="+", default=None,
                       help="verified live camera names in dataset slot order")
    agent.add_argument("--hidden-dim", type=int, default=256)
    agent.add_argument("--vision-model", default="google/siglip-base-patch16-224")
    agent.add_argument("--image-size", type=int, default=None, help="Input image resolution for controller vision encoder (defaults to model config)")
    agent.add_argument("--tiny-vision", action="store_true")
    agent.add_argument("--vision-dim", type=int, default=64)
    agent.set_defaults(handler=command_train_agent)

    eval_planning = subparsers.add_parser(
        "evaluate-planning",
        help="evaluate non-interactive VLABench planning progress score for a joint checkpoint",
    )
    eval_planning.add_argument("--checkpoint", type=Path, required=True, help="path to joint checkpoint")
    eval_planning.add_argument("--planning-dir", type=Path, default=DEFAULT_VLABENCH_PLANNING)
    eval_planning.add_argument("--split", choices=("validation", "test", "train", "all", "heldout"), default="validation")
    add_knowledge_argument(eval_planning)
    eval_planning.add_argument("--no-dfa", action="store_true")
    add_no_dfa_official_argument(eval_planning)
    add_prompt_knowledge_argument(eval_planning)
    eval_planning.add_argument("--no-dfa-min-steps", type=int, default=0)
    eval_planning.add_argument("--input-probe", choices=("original", "permuted-entities", "no-images", "shuffled-images", "shuffled-instructions"), default="original")
    eval_planning.add_argument("--audit-probes", action="store_true",
                               help="also score paired no-images, shuffled-images and permuted-entities inputs")
    add_holdout_arguments(eval_planning)
    eval_planning.add_argument("--limit", type=int, default=None)
    eval_planning.add_argument("--output", type=Path, default=None)
    eval_planning.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    eval_planning.add_argument("--planner-model", default=DEFAULT_MODEL_ID)
    eval_planning.add_argument("--planner-decoder-hidden-dim", type=int, default=512)
    eval_planning.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    eval_planning.add_argument("--seed", type=int, default=42)
    eval_planning.add_argument("--eai-dataset", default="all")
    eval_planning.add_argument("--eai-split", default="train")
    eval_planning.add_argument("--eai-data-path", default=None)
    eval_planning.add_argument("--eai-limit", type=int, default=None)
    add_token_count_arguments(eval_planning, joint=True)
    eval_planning.add_argument("--eai-max-steps", type=int, default=60)
    eval_planning.add_argument("--eai-reward-mode", default="dense")
    eval_planning.add_argument("--max-entities", type=int, default=64)
    eval_planning.add_argument("--max-operations", type=int, default=12)
    eval_planning.add_argument("--tiny-vision", action="store_true")
    eval_planning.add_argument("--vision-dim", type=int, default=768)
    eval_planning.add_argument("--vision-model", default="google/siglip-base-patch16-224")
    eval_planning.add_argument("--image-size", type=int, nargs=2, default=(224, 224))
    eval_planning.add_argument("--action-horizon", type=int, default=16)
    eval_planning.add_argument("--hidden-dim", type=int, default=256)
    eval_planning.add_argument("--max-views", type=int, default=4)
    eval_planning.set_defaults(handler=command_evaluate_planning)
    promotion = subparsers.add_parser("promote-constrained-stage2", help="validate both optimizer arms at two seeds")
    promotion.add_argument("--reports", nargs=4, type=Path, required=True)
    promotion.add_argument("--output", type=Path, required=True)
    promotion.set_defaults(handler=command_promote_constrained_stage2)
    from test_regr.VLABenchAgentInterface.research.config import add_research_subcommands
    add_research_subcommands(parser)
    return parser


def main(argv=None):
    return agents.command(('eai', 'vlabench'), argv, _main)


def _main(argv):
    args = build_parser().parse_args(argv)
    agents.configure(args, argv)
    from test_regr.VLABenchAgentInterface.research.config import apply_research_arguments
    apply_research_arguments(args)
    args.handler(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
