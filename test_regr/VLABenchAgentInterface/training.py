"""Resumable supervised and reward-driven training utilities."""

from __future__ import annotations

from test_regr import embodied_runtime as agents
from domiknows.embodiedAgent import lifecycle
import os
from functools import cached_property
import json
import sys
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from PIL import Image

from domiknows.generation.model_batching import BatchTransfer

try:
    from .planning_metrics import PlanningMetrics, planning_metadata, score_planning_metrics, strict_plan_match
    from .diagnostics import ControllerMetrics
    from .plan_codec import PlanVocabulary, plan_to_tokens
    from .generation_runtime import bind_vlabench_contextual_dfa, compile_planner_dfa
    from .graph import create_planner_generation_graph
    from .simulation.controller import controller_loss
    from .simulation.program import VLABenchHierarchicalReinforcementProgram, build_stage1_program
    from .reward import make_vlabench_reward_function, score_vlabench_plan
    from .world_graph import build_vlabench_world_graph
except ImportError:
    from planning_metrics import PlanningMetrics, planning_metadata, score_planning_metrics, strict_plan_match
    from diagnostics import ControllerMetrics
    from plan_codec import PlanVocabulary, plan_to_tokens
    from generation_runtime import bind_vlabench_contextual_dfa, compile_planner_dfa
    from graph import create_planner_generation_graph
    from models import controller_loss
    from program import VLABenchHierarchicalReinforcementProgram, build_stage1_program
    from reward import make_vlabench_reward_function, score_vlabench_plan
    from world_graph import build_vlabench_world_graph


@dataclass(frozen=True)
class PlannerConstraintRuntime:
    vocabulary: PlanVocabulary
    generation_graph: Any
    generation_bundle: Any
    dfa: Any
    world_bundle: Any
    max_operations: int
    max_tokens: int
    rule_revision: Any = None

    @cached_property
    def embodied_agents(self):
        return {"vlabench": agents.runtime_agent("vlabench", self)}

    @agents.runtime_policy
    def dfa_for(self, domain: str, context=None):
        if domain != "vlabench":
            raise ValueError(f"unsupported planner domain {domain!r}")
        context = context or {}
        if self.rule_revision is not None:
            if context.get("rule_revision", self.rule_revision) is not self.rule_revision:
                raise ValueError("the VLABench runtime is pinned to another rule revision")
            context = {**context, "rule_revision": self.rule_revision}
        return bind_vlabench_contextual_dfa(self.dfa, self.vocabulary, context)

    def dispatch_revision_skill(self, policy, operation, *, state=None, native_executor=None, on_step=None):
        from domiknows.generation.dfa.predicate_monitor import find_predicate_monitor

        monitor = find_predicate_monitor(policy)
        semantics = getattr(getattr(monitor, "adapter", None), "semantics", None)
        if self.rule_revision is None or semantics is None or semantics.rule_revision is not self.rule_revision:
            raise ValueError("skill execution requires a policy bound to this runtime's rule revision")
        return semantics.dispatch_revision_skill(operation["name"], operation["params"],
                                                semantics.initial_state() if state is None else state,
                                                native_executor, on_step=on_step)


STANDALONE_CHECKPOINT_VERSION = 5
SUPPORTED_STANDALONE_CHECKPOINT_VERSIONS = {2, 3, 4, STANDALONE_CHECKPOINT_VERSION}


def _planner_configuration(planner: torch.nn.Module) -> dict[str, Any]:
    return {
        "class": type(planner).__name__,
        "graph_decoder_version": getattr(planner, "graph_decoder_version", None),
        "decoder_hidden_size": getattr(planner, "decoder_hidden_size", None),
    }


def _controller_configuration(controller: torch.nn.Module) -> dict[str, Any]:
    """Fingerprint controller semantics that cannot be inferred from tensors."""

    return {
        "class": type(controller).__name__,
        "action_representation_version": int(
            getattr(controller, "action_representation_version", 1)
        ),
        "behavior_cloning_version": int(
            getattr(controller, "behavior_cloning_version", 1)
        ),
        "critic_version": int(getattr(controller, "critic_version", 1)),
        "plan_conditioning_version": int(
            getattr(controller, "plan_conditioning_version", 0)
        ),
        "state_dim": getattr(controller, "state_dim", None),
        "action_dim": getattr(controller, "action_dim", None),
        "action_horizon": getattr(controller, "action_horizon", None),
        "pose_step_scale": tuple(getattr(controller, "pose_step_scale", ())),
        "controller_skill_count": getattr(
            getattr(controller, "skill_embedding", None), "num_embeddings", 0
        ),
        "controller_entity_count": getattr(
            getattr(controller, "entity_embedding", None), "num_embeddings", 0
        ),
        "controller_operation_count": getattr(
            getattr(controller, "operation_embedding", None), "num_embeddings", 0
        ),
    }


def _planner_trainable_state(planner: torch.nn.Module) -> dict[str, Any]:
    names = {
        name for name, parameter in planner.named_parameters()
        if parameter.requires_grad
    }
    if hasattr(planner, "get_learnable_parameter_names"):
        names.update(planner.get_learnable_parameter_names())
    base_states = getattr(planner, "_base_parameter_requires_grad", None)
    if base_states is not None:
        for name, param in planner.named_parameters():
            if base_states.get(param, False):
                names.add(name)
    names.update(getattr(planner, "_checkpoint_parameter_names", ()))
    state = planner.state_dict()
    return {name: state[name] for name in names}


def _load_planner_trainable_state(planner: torch.nn.Module, state: Mapping[str, Any]) -> None:
    required = {
        name for name, parameter in planner.named_parameters()
        if parameter.requires_grad
    }
    if hasattr(planner, "get_learnable_parameter_names"):
        required.update(planner.get_learnable_parameter_names())
    base_states = getattr(planner, "_base_parameter_requires_grad", None)
    if base_states is not None:
        for name, param in planner.named_parameters():
            if base_states.get(param, False):
                required.add(name)
    required.update(getattr(planner, "_checkpoint_parameter_names", ()))
    missing = sorted(required.difference(state))
    if missing:
        raise RuntimeError(
            "standalone checkpoint is missing trainable planner state: "
            + ", ".join(missing[:5])
        )
    result = planner.load_state_dict(state, strict=False)
    unexpected = [
        name for name in result.unexpected_keys
        if not any(marker in name for marker in (".weight.absmax", ".weight.quant_map", ".weight.quant_state."))
    ]
    if unexpected:
        raise RuntimeError(
            "standalone checkpoint has unexpected planner state: "
            + ", ".join(unexpected[:5])
        )


def _cpu_rng_state(value: Any) -> torch.Tensor:
    if not torch.is_tensor(value):
        value = torch.as_tensor(value)
    return value.detach().to(device="cpu", dtype=torch.uint8)


def _checkpoint_map_location(value: str | torch.device):
    try:
        device = torch.device(value)
    except (TypeError, RuntimeError):
        return value
    return torch.device("cpu") if device.type == "cuda" else value


def build_constraint_runtime(
    world_bundle=None,
    *,
    max_entities: int = 64,
    max_operations: int = 12,
    name_prefix: str = "vlabench",
    annotate_history: bool = True,
    rule_revision=None,
) -> PlannerConstraintRuntime:
    if rule_revision is not None:
        from test_regr.embodied_rule_revision import VLABENCH_RULE_DOMAIN, bind_rule_set
        from .world_domain import SKILL_ARGUMENTS

        bind_rule_set(rule_revision, VLABENCH_RULE_DOMAIN)
        definitions = rule_revision.extensions.skills if rule_revision.extensions is not None else ()
        if definitions:
            if world_bundle is not None:
                raise ValueError("build the skill vocabulary from the revision snapshot")
            arguments = dict(SKILL_ARGUMENTS)
            roles = ("target_entity_name", "target_container_name")
            for definition in definitions:
                schema = definition.schema
                if not schema.name or schema.name != schema.name.strip().lower().replace("-", "_"):
                    raise ValueError("VLABench revision skill names must use canonical spelling")
                if len(schema.parameter_types) > len(roles) or any(kind != "entity" for kind in schema.parameter_types):
                    raise ValueError("VLABench revision skills support up to two entity arguments")
                arguments[schema.name] = roles[:len(schema.parameter_types)]
            world_bundle = build_vlabench_world_graph(
                f"{name_prefix}_world", skill_arguments=arguments,
                extra_skill_patterns=tuple((item.schema.name,) for item in definitions),
            )
    world_bundle = world_bundle or build_vlabench_world_graph(f"{name_prefix}_world")
    vocabulary = PlanVocabulary.from_world(world_bundle, max_entities=max_entities)
    graph, bundle = create_planner_generation_graph(
        world_bundle,
        vocabulary,
        max_operations=max_operations,
        graph_name=f"{name_prefix}_generation",
    )
    runtime = PlannerConstraintRuntime(
        vocabulary=vocabulary,
        generation_graph=graph,
        generation_bundle=bundle,
        dfa=compile_planner_dfa(
            graph, bundle, world_bundle, vocabulary, max_operations=max_operations,
            annotate_history=annotate_history,
        ),
        world_bundle=world_bundle,
        max_operations=max_operations,
        max_tokens=max_operations * 5 + 1,
        rule_revision=rule_revision,
    )
    if lifecycle.current() is not None:
        runtime.embodied_agents  # retain the creating command's configuration
    return runtime


def prepare_planner_program_examples(examples: Iterable[Any], runtime: PlannerConstraintRuntime) -> list[dict[str, Any]]:
    """Encode graph-owned labels and multimodal contexts for DomiKnowS programs."""
    prepared = []
    for example in examples:
        entity_table = tuple(_example_value(example, "entities", ()))
        tokens = plan_to_tokens(
            _example_value(example, "operation_sequence"),
            entity_table,
            world=runtime.world_bundle,
        )
        labels = [runtime.vocabulary.label_for_token(token) for token in tokens]
        if len(labels) > runtime.max_tokens:
            raise ValueError(f"plan requires {len(labels)} labels but max_tokens={runtime.max_tokens}")
        labels.extend([runtime.vocabulary.eos_label] * (runtime.max_tokens - len(labels)))
        image_paths = _example_value(example, "segmented_image_paths", ()) or _example_value(example, "image_paths", ())
        item = {
            "planner_context": {
                "instruction": _example_value(example, "instruction", ""),
                "images": tuple(image_paths),
                "entity_table": entity_table,
            },
            "token_positions": torch.arange(runtime.max_tokens, dtype=torch.long),
            "target_plan_labels": torch.tensor(labels, dtype=torch.long),
            "operation_sequence": _example_value(example, "operation_sequence"),
            "instruction": _example_value(example, "instruction", ""),
            "entities": entity_table,
        }
        # Exactly the same observation context is consumed by training masks, replay and evaluation.
        # Do not copy operation_sequence/target labels into the model's observation context.
        from test_regr.embodied_runtime import planner_context
        item["planner_context"] = planner_context("vlabench",example,context=item["planner_context"])
        if getattr(getattr(runtime.world_bundle,"research_config",None),"enabled",False):
            item["planner_context"].setdefault("research_config",runtime.world_bundle.research_config.as_dict())
        from .research.config import observation_context
        item["planner_context"]=observation_context(item["planner_context"],runtime.world_bundle.research_config)
        for key in ("planning_facts","task","planning_interface","predicted_task","visible_entities","object_candidates","research_config"):
            if key in item["planner_context"]:
                item[key]=item["planner_context"][key]
        item["reward_function"] = make_vlabench_reward_function(
            item,
            mode="dense",
            world_bundle=runtime.world_bundle,
        )
        prepared.append(item)
    return prepared


def create_stage1_program(runtime: PlannerConstraintRuntime, planner, *, device="cpu"):
    return build_stage1_program(runtime, planner, device=device)


def create_stage2_program(
    runtime: PlannerConstraintRuntime,
    planner,
    controller,
    *,
    planner_optimizer,
    controller_optimizer,
    env_factory,
    supervised_examples=(),
    controller_anchor_loader=None,
    device="cpu",
    **kwargs,
):
    return VLABenchHierarchicalReinforcementProgram(
        runtime,
        planner,
        controller,
        planner_optimizer=planner_optimizer,
        controller_optimizer=controller_optimizer,
        env_factory=env_factory,
        supervised_examples=supervised_examples,
        controller_anchor_loader=controller_anchor_loader,
        device=device,
        **kwargs,
    )
def _autocast(device: torch.device, enabled: bool):
    if not enabled or device.type != "cuda":
        from contextlib import nullcontext
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def _transfer_controller_batch(batch, transfer):
    images, state, task_index, target = transfer.move(batch["images"], batch["state"], batch["task_index"],
                                                     batch["actions"])
    inputs = images, state, task_index
    plan_context = batch.get("plan_context")
    if plan_context is not None:
        inputs += transfer.move(plan_context)
    return inputs, target


@agents.native_stage("controller", "vlabench")
def train_controller_epoch(
    model: torch.nn.Module,
    loader: Iterable[Mapping[str, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    *,
    device: str | torch.device,
    grad_accumulation: int = 1,
    mixed_precision: bool = True,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    transfer = BatchTransfer(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    totals = {"loss": 0.0, "pose_loss": 0.0, "gripper_loss": 0.0}
    steps = 0
    for steps, batch in enumerate(loader, start=1):
        inputs, target = _transfer_controller_batch(batch, transfer)
        with _autocast(transfer.device, mixed_precision):
            prediction = model(*inputs)
            loss, metrics = controller_loss(
                prediction,
                target,
                state=inputs[1],
                pose_step_scale=getattr(model, "pose_step_scale", None),
                waypoint=getattr(model, "closure_delta", None),
            )
            scaled_loss = loss / max(1, grad_accumulation)
        scaled_loss.backward()
        if steps % max(1, grad_accumulation) == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        for key in totals:
            totals[key] += metrics[key]
    if steps and steps % max(1, grad_accumulation):
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return {key: value / max(1, steps) for key, value in totals.items()}


@agents.native_stage("controller", "vlabench")
def train_controller_steps(
    model: torch.nn.Module,
    loader: Iterable[Mapping[str, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    *,
    steps: int,
    device: str | torch.device,
    grad_accumulation: int = 1,
    mixed_precision: bool = True,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    """Run bounded controller BC without traversing millions of windows."""

    requested = int(steps)
    if requested <= 0:
        return {"loss": 0.0, "pose_loss": 0.0, "gripper_loss": 0.0, "steps": 0}
    transfer = BatchTransfer(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    totals = {"loss": 0.0, "pose_loss": 0.0, "gripper_loss": 0.0}
    iterator = iter(loader)
    try:
        from tqdm.auto import tqdm
        progress = tqdm(range(1, requested + 1), desc="Controller BC warm-up")
    except ImportError:
        progress = range(1, requested + 1)
    for step in progress:
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            try:
                batch = next(iterator)
            except StopIteration as exc:
                raise ValueError("controller warm-up loader is empty") from exc
        inputs, target = _transfer_controller_batch(batch, transfer)
        with _autocast(transfer.device, mixed_precision):
            loss, metrics = controller_loss(
                model(*inputs),
                target,
                state=inputs[1],
                pose_step_scale=getattr(model, "pose_step_scale", None),
                waypoint=getattr(model, "closure_delta", None),
            )
            scaled_loss = loss / max(1, grad_accumulation)
        scaled_loss.backward()
        if step % max(1, grad_accumulation) == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        for key in totals:
            totals[key] += metrics[key]
        if hasattr(progress, "set_postfix") and (step == 1 or step % 100 == 0):
            progress.set_postfix(loss=f"{totals['loss'] / step:.4f}")
    if requested % max(1, grad_accumulation):
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return {
        **{key: value / requested for key, value in totals.items()},
        "steps": requested,
    }


@torch.no_grad()
@agents.native_stage("evaluation", "vlabench")
def evaluate_controller(
    model: torch.nn.Module,
    loader: Iterable[Mapping[str, torch.Tensor]],
    *,
    device: str | torch.device,
    max_batches: int | None = None,
) -> dict[str, Any]:
    transfer = BatchTransfer(device)
    metrics = ControllerMetrics(getattr(model, "pose_step_scale", None))
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= int(max_batches):
            break
        inputs, target = _transfer_controller_batch(batch, transfer)
        prediction = model(*inputs)
        metrics.update(prediction, target, inputs[1], inputs[0])
    return metrics.result()


def _example_value(example: Any, name: str, default: Any = None) -> Any:
    if isinstance(example, Mapping):
        return example.get(name, default)
    return getattr(example, name, default)


def _planner_images(example: Any) -> list[Image.Image]:
    paths = _example_value(example, "segmented_image_paths", ()) or _example_value(example, "image_paths", ())
    return [Image.open(path).convert("RGB") for path in paths]


@agents.native_stage("supervised", "vlabench")
def train_planner_sft_epoch(
    planner: torch.nn.Module,
    examples: Iterable[Any],
    optimizer: torch.optim.Optimizer,
    *,
    grad_accumulation: int = 4,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    planner.train()
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    count = 0
    for count, example in enumerate(examples, start=1):
        images = _planner_images(example)
        try:
            loss = planner.supervised_loss(
                instruction=_example_value(example, "instruction", ""),
                images=images,
                entity_table=_example_value(example, "entities", ()),
                target_plan=_example_value(example, "operation_sequence"),
            )
            (loss / max(1, grad_accumulation)).backward()
            if count % max(1, grad_accumulation) == 0:
                torch.nn.utils.clip_grad_norm_(planner.parameters(), max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            total += float(loss.detach())
        finally:
            for image in images:
                image.close()
    if count and count % max(1, grad_accumulation):
        torch.nn.utils.clip_grad_norm_(planner.parameters(), max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return {"loss": total / max(1, count), "examples": count}


@agents.native_stage("reinforcement", "vlabench")
def train_planner_reinforcement_epoch(
    planner: torch.nn.Module,
    examples: Iterable[Any],
    optimizer: torch.optim.Optimizer,
    runtime: PlannerConstraintRuntime,
    *,
    num_samples: int = 4,
    estimator: str = "importance_weighted",
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    """Fine-tune discrete plans with DomiKnowS reward/loss utilities."""
    from domiknows.reinforcement.sampling import importance_weighted_loss, reinforce_loss

    if num_samples < 2 and estimator == "reinforce":
        raise ValueError("mean-baseline REINFORCE requires at least two samples")
    if estimator not in {"importance_weighted", "reinforce"}:
        raise ValueError("unsupported reinforcement estimator")
    planner.train()
    total_loss = total_reward = 0.0
    count = 0
    for count, example in enumerate(examples, start=1):
        item = example.as_reward_item() if hasattr(example, "as_reward_item") else dict(example)
        reward_fn = make_vlabench_reward_function(
            item,
            mode="dense",
            world_bundle=runtime.world_bundle,
        )
        images = _planner_images(example)
        try:
            logprobs = []
            rewards = []
            for _ in range(num_samples):
                policy = runtime.dfa_for("vlabench", example)
                output, logprob = agents.propose(policy, planner.sample_with_logprob,
                    instruction=_example_value(example, "instruction", ""),
                    images=images,
                    entity_table=_example_value(example, "entities", ()),
                    dfa=policy,
                    world=runtime.world_bundle,
                    max_steps=runtime.max_tokens,
                )
                logprobs.append(logprob.reshape(()))
                rewards.append(reward_fn(output, data_item=item).to(logprob.device).reshape(()))
            logprob_tensor = torch.stack(logprobs)
            reward_tensor = torch.stack(rewards)
            loss = (
                importance_weighted_loss(logprob_tensor, reward_tensor)
                if estimator == "importance_weighted"
                else reinforce_loss(logprob_tensor, reward_tensor, baseline="mean")
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(planner.parameters(), max_grad_norm)
            optimizer.step()
            total_loss += float(loss.detach())
            total_reward += float(reward_tensor.mean().detach())
        finally:
            for image in images:
                image.close()
    return {
        "loss": total_loss / max(1, count),
        "reward": total_reward / max(1, count),
        "examples": count,
    }


@torch.no_grad()
@agents.native_stage("evaluation", "vlabench", models=lambda planner, options:
                     planner.model if options.get("generation_mode") == "frozen-vlm" else planner)
def evaluate_planner(planner, examples: Iterable[Any], runtime: PlannerConstraintRuntime | None = None,
                     *, generation_mode: str = "graph", max_new_tokens: int = 768, decision_trace=None,
                     prediction_observer=None, prompt_constraints=None) -> dict[str, Any]:
    """Apply the same scoring to graph plans or unconstrained native VLM text.

    ``prompt_constraints`` is rule text, or a function of the example for text that states its facts.
    """
    if generation_mode not in {"graph", "frozen-vlm"}:
        raise ValueError(f"unknown planner generation mode {generation_mode!r}")
    native = generation_mode == "frozen-vlm"
    if native:
        agents.require_world("vlabench")
    if prompt_constraints is not None and not native:
        raise ValueError("prompt constraints are a frozen-vlm baseline; graph generation uses its DFA")
    if not native and runtime is None:
        raise ValueError("graph evaluation requires a constraint runtime")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    totals = {
        "reward": 0.0,
        "skill_match": 0.0,
        "entity_match": 0.0,
        "skill_with_entity_match": 0.0,
        "exact_graph_match": 0.0,
        "graph_pm": 0.0,
        "strict_plan_match": 0.0,
        "valid": 0.0,
    }
    count = 0
    native_valid = 0
    planning_metrics = PlanningMetrics()
    generation_errors = []
    grounding_coverage = {}
    observation_profiles = {}
    observation_reports = []
    complex_grounding_reports = []
    research_records = []
    strict_dimensions = {}
    total_examples = len(examples) if hasattr(examples, "__len__") else None
    observer_owner = getattr(planner, "joint", planner)
    previous_observer = getattr(observer_owner, "decision_observer", None)
    try:
        for count, example in enumerate(examples, start=1):
            if decision_trace is not None:
                def observe(record, episode_id=_example_value(example, "episode_id", None)):
                    decision_trace.write(json.dumps({"episode_id": episode_id, **record}) + "\n")
                    decision_trace.flush()
                observer_owner.decision_observer = observe
            profile = _example_value(example, "planning_observation_profile", None) or "unspecified"
            observation_profiles[profile] = observation_profiles.get(profile, 0) + 1
            facts = _example_value(example, "planning_facts", None)
            if isinstance(facts, Mapping) and facts.get("observation_report"):
                observation_reports.append({"episode_id": _example_value(example, "episode_id", None),
                                            **facts["observation_report"]})
            if isinstance(facts, Mapping) and facts.get("complex_grounding_report"):
                complex_grounding_reports.append({"episode_id": _example_value(example, "episode_id", None),
                                                  **facts["complex_grounding_report"]})
            if total_examples and (count == 1 or count % 25 == 0 or count == total_examples):
                print(f"[eval-planner] Evaluating example {count}/{total_examples}...", file=sys.stderr, flush=True)
            if native:
                # No graph decoder, DFA, HMM, or instruction mask participates.
                stated = prompt_constraints(example) if callable(prompt_constraints) else prompt_constraints
                output, _tokens = planner.generate(example, mode="raw", sample=False, max_tokens=max_new_tokens,
                                                   **({} if stated is None else {"prompt_constraints": stated}))
                from .native_planning import validate_native_plan
                native_valid += int(validate_native_plan(output, _example_value(example, "entities", ()))[0])
            else:
                images = _planner_images(example)
                try:
                    if hasattr(runtime, "dfa_for"):
                        dfa = runtime.dfa_for("vlabench", example)
                    else:
                        agents.require_world("vlabench")
                        dfa = runtime.dfa
                    try:
                        output = agents.propose(dfa, planner.generate_plan,
                            instruction=_example_value(example, "instruction", ""),
                            images=images,
                            entity_table=_example_value(example, "entities", ()),
                            dfa=dfa,
                            world=runtime.world_bundle,
                            max_steps=runtime.max_tokens,
                        )
                    except Exception as err:
                        generation_errors.append({
                            "example": count,
                            "episode_id": _example_value(example, "episode_id", ""),
                            "error_type": type(err).__name__,
                            "message": str(err),
                        })
                        print(f"[eval-planner] Warning: plan generation failed for example {count}: {err}", file=sys.stderr, flush=True)
                        output = []
                finally:
                    for image in images:
                        image.close()
            scores = score_planning_metrics(
                output,
                _example_value(example, "operation_sequence"),
                _example_value(example, "dependency", "Sequential"),
                entity_table=_example_value(example, "entities", ()),
            )
            inferred_task, inferred_dimension = planning_metadata(_example_value(example, "episode_id", ""))
            strict = strict_plan_match(output, _example_value(example, "operation_sequence"),
                                       entity_table=_example_value(example, "entities", ()))
            # A generation failure must never become a successful empty-plan match.
            if not native and generation_errors and generation_errors[-1]["example"] == count:
                strict = 0.0
            totals["strict_plan_match"] += strict
            totals["graph_pm"] += scores["PM"] / 100.0
            dimension = _example_value(example, "dimension") or inferred_dimension or "unknown"
            dimension_totals = strict_dimensions.setdefault(dimension, {"matches": 0, "examples": 0})
            dimension_totals["matches"] += int(strict)
            dimension_totals["examples"] += 1
            planning_metrics.update(
                scores,
                task=_example_value(example, "task") or inferred_task,
                dimension=_example_value(example, "dimension") or inferred_dimension,
            )
            result = score_vlabench_plan(
                output,
                _example_value(example, "operation_sequence"),
                _example_value(example, "dependency", "Sequential"),
                entity_table=_example_value(example, "entities", ()),
                world_bundle=None if native else runtime.world_bundle,
                task_name=_example_value(example, "task") or inferred_task,
                task_context=example if isinstance(example, Mapping) else None,
                policy=None if native else dfa,
            )
            totals["reward"] += result.total
            from .research.evaluation import static_record
            from test_regr.embodied_runtime import planner_context
            research_records.append(None if native else static_record(planner_context("vlabench",example),runtime.world_bundle,output,
                valid=result.valid,generation_error=next((e["error_type"] for e in reversed(generation_errors) if e["example"]==count),None)))
            for check in (getattr(result, "grounding_report", None) or {}).get("checks", ()):
                statuses = grounding_coverage.setdefault(check["family"], {})
                statuses[check["status"]] = statuses.get(check["status"], 0) + 1
            totals["valid"] += float(result.valid)
            lifecycle.report_prediction(
                "vlabench", identifier=_example_value(example, "episode_id", ""),
                plan=output, valid=bool(result.valid), strict_plan_match=float(strict),
                task=_example_value(example, "task") or inferred_task, dimension=dimension,
                skill_match=float(result.skill_match), entity_match=float(result.entity_match),
                graph_pm=float(scores["PM"]) / 100.0,
                generation_error=next((e for e in reversed(generation_errors) if e["example"] == count), None),
            )
            if prediction_observer is not None:
                error = next((e for e in reversed(generation_errors) if e["example"] == count), None)
                prediction_observer(example, output, generation_error=error)
            for key in ("skill_match", "entity_match", "skill_with_entity_match", "exact_graph_match"):
                totals[key] += getattr(result, key)
    finally:
        if decision_trace is not None:
            observer_owner.decision_observer = previous_observer
    return {key: value / max(1, count) for key, value in totals.items()} | {
        "examples": count, "planning_metrics": planning_metrics.result(),
        "generation_failures": len(generation_errors),
        "semantic_search_limit_failures": sum(
            error["error_type"] == "SemanticSearchLimitExceeded" for error in generation_errors
        ),
        "generation_errors": generation_errors,
        "strict_plan_match_by_dimension": {
            name: values | {"rate": values["matches"] / values["examples"]}
            for name, values in strict_dimensions.items()
        },
        "metric_definitions": {
            "strict_plan_match": "fraction of complete ordered canonical plans equal after scene-entity grounding",
            "graph_pm": "mean partial dependency-graph match (PM), scaled to [0, 1]; extra actions may receive full credit",
            "exact_graph_match": "legacy reward-side graph PM name; not binary full-plan accuracy",
        },
        "grounding_coverage": grounding_coverage,
        "research": __import__("test_regr.VLABenchAgentInterface.research.evaluation",fromlist=["summarize"]).summarize(research_records),
        "research_checkpoint_profile":getattr(planner,"_research_checkpoint_profile",None),
        "research_evaluation_override":getattr(planner,"research_evaluation_override",False),
        "observation_profiles": observation_profiles,
        "observation_reports": observation_reports,
        "complex_grounding_reports": complex_grounding_reports,
    } | ({"native_valid": native_valid / max(1, count)} if native else {})


def save_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    metrics: Mapping[str, Any] | None = None,
) -> Path:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": int(epoch),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "metrics": dict(metrics or {}),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    if hasattr(model, "compute_parameter_ownership_checksum"):
        payload["parameter_ownership_checksum"] = model.compute_parameter_ownership_checksum()
    lifecycle.save_checkpoint(payload, path)
    return path


def _load_controller_state_dict(controller: torch.nn.Module, state_dict: Mapping[str, Any], *, strict: bool = True):
    current_state = controller.state_dict()
    filtered_state = {}
    mismatched = []
    for k, v in state_dict.items():
        if k in current_state and hasattr(v, "shape") and current_state[k].shape != v.shape:
            if k.startswith("image_encoder."):
                mismatched.append((k, tuple(v.shape), tuple(current_state[k].shape)))
                continue
        filtered_state[k] = v
    if mismatched:
        import sys
        print(
            f"[controller-checkpoint] skipped {len(mismatched)} image_encoder keys with shape mismatch: "
            + ", ".join(f"{k} ({saved} -> {current})" for k, saved, current in mismatched[:3]),
            file=sys.stderr,
            flush=True,
        )
        return controller.load_state_dict(filtered_state, strict=False)
    return controller.load_state_dict(filtered_state, strict=strict)


def load_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    payload = lifecycle.load_checkpoint(Path(path), map_location=map_location, weights_only=False)
    if "parameter_ownership_checksum" in payload:
        if not hasattr(model, "compute_parameter_ownership_checksum"):
            raise ValueError(
                f"checkpoint contains parameter_ownership_checksum, but current model {type(model).__name__} "
                "does not implement compute_parameter_ownership_checksum()"
            )
        current_checksum = model.compute_parameter_ownership_checksum()
        if payload["parameter_ownership_checksum"] != current_checksum:
            raise ValueError(
                "checkpoint parameter_ownership_checksum differs from current model: "
                f"saved={payload['parameter_ownership_checksum']!r}, current={current_checksum!r}"
            )
    _load_controller_state_dict(model, payload["model"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    random.setstate(payload["python_rng"])
    np.random.set_state(payload["numpy_rng"])
    torch.set_rng_state(_cpu_rng_state(payload["torch_rng"]))
    if torch.cuda.is_available() and payload.get("cuda_rng") is not None:
        for index, state in enumerate(payload["cuda_rng"][:torch.cuda.device_count()]):
            torch.cuda.set_rng_state(_cpu_rng_state(state), device=index)
    return payload


def save_joint_checkpoint(
    path: str | Path,
    *,
    planner: torch.nn.Module,
    controller: torch.nn.Module,
    planner_optimizer: torch.optim.Optimizer | None,
    controller_optimizer: torch.optim.Optimizer | None,
    runtime: PlannerConstraintRuntime,
    stage: str,
    epoch: int,
    metrics: Mapping[str, Any] | None = None,
    next_round: int | None = None,
) -> Path:
    """Atomically save the complete hierarchical training state."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "standalone_checkpoint_version": STANDALONE_CHECKPOINT_VERSION,
        "stage": str(stage),
        "epoch": int(epoch),
        "domain_checksum": runtime.world_bundle.domain_checksum,
        "vocabulary": asdict(runtime.vocabulary),
        "vocabulary_checksum": runtime.vocabulary.checksum,
        "planner_configuration": _planner_configuration(planner),
        "controller_configuration": _controller_configuration(controller),
        "controller_instruction_fingerprint":getattr(controller,"_instruction_fingerprint",None),
        "data_fingerprints":getattr(planner,"_research_data_fingerprints",{}),
        "planner": _planner_trainable_state(planner),
        "controller": controller.state_dict(),
        "planner_optimizer": planner_optimizer.state_dict() if planner_optimizer is not None else None,
        "controller_optimizer": controller_optimizer.state_dict() if controller_optimizer is not None else None,
        "metrics": dict(metrics or {}),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    if hasattr(planner, "compute_parameter_ownership_checksum"):
        payload["parameter_ownership_checksum"] = planner.compute_parameter_ownership_checksum()
    if next_round is not None:
        if int(next_round) < 0:
            raise ValueError("next reinforcement round cannot be negative")
        payload["next_round"] = int(next_round)
    from .research.checkpoint import checkpoint_metadata
    payload.update(checkpoint_metadata(runtime.world_bundle,planner))
    lifecycle.save_checkpoint(payload, path)
    return path


def load_joint_checkpoint(
    path: str | Path,
    *,
    planner: torch.nn.Module,
    controller: torch.nn.Module,
    runtime: PlannerConstraintRuntime,
    planner_optimizer: torch.optim.Optimizer | None = None,
    controller_optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    payload = lifecycle.load_checkpoint(
        Path(path),
        map_location=_checkpoint_map_location(map_location),
        weights_only=False,
    )
    checkpoint_version = payload.get("standalone_checkpoint_version")
    from .research.checkpoint import restore_metadata
    if checkpoint_version not in SUPPORTED_STANDALONE_CHECKPOINT_VERSIONS:
        raise ValueError(
            "checkpoint predates the efficient standalone graph decoder; restart Stage 1"
        )
    stage = payload.get("stage")
    if int(checkpoint_version) < STANDALONE_CHECKPOINT_VERSION and stage == "reinforcement":
        raise ValueError(
            "reinforcement checkpoint predates the robot-frame rollout contract; "
            "resume a supervised checkpoint"
        )
    metrics = payload.get("metrics")
    if (
        stage == "reinforcement"
        and isinstance(metrics, Mapping)
        and metrics.get("retention_eligible") is False
    ):
        raise ValueError(
            "reinforcement checkpoint failed its fixed-seed retention gate; "
            "resume the evaluated supervised checkpoint or an eligible RL checkpoint"
        )
    if payload.get("domain_checksum") != runtime.world_bundle.domain_checksum:
        raise ValueError("checkpoint domain checksum differs from the current eleven-skill world graph; "
                         "nine-skill checkpoints require retraining, not automatic weight remapping")
    if payload.get("vocabulary_checksum") != runtime.vocabulary.checksum:
        raise ValueError("checkpoint vocabulary checksum differs from the current graph vocabulary")
    saved_instructions=payload.get("controller_instruction_fingerprint")
    current_instructions=getattr(controller,"_instruction_fingerprint",None)
    if saved_instructions is not None and current_instructions is not None and saved_instructions!=current_instructions:
        raise ValueError("checkpoint controller instruction vocabulary differs from the current dataset")
    restore_metadata(payload,runtime.world_bundle,planner,training=planner_optimizer is not None or controller_optimizer is not None)
    if int(checkpoint_version) >= STANDALONE_CHECKPOINT_VERSION:
        saved_checksum = payload.get("parameter_ownership_checksum")
        if saved_checksum is None:
            raise ValueError("checkpoint is missing required parameter_ownership_checksum")
        if not hasattr(planner, "compute_parameter_ownership_checksum"):
            raise ValueError(
                f"current planner class {type(planner).__name__} does not implement "
                "compute_parameter_ownership_checksum() required for standalone checkpoint version 5+"
            )
        current_checksum = planner.compute_parameter_ownership_checksum()
        if saved_checksum != current_checksum:
            raise ValueError(
                "checkpoint parameter_ownership_checksum differs from the current planner: "
                f"saved={saved_checksum!r}, current={current_checksum!r}"
            )
    elif "parameter_ownership_checksum" in payload:
        saved_checksum = payload.get("parameter_ownership_checksum")
        if not hasattr(planner, "compute_parameter_ownership_checksum"):
            raise ValueError(
                f"checkpoint contains parameter_ownership_checksum, but current planner {type(planner).__name__} "
                "does not implement compute_parameter_ownership_checksum()"
            )
        current_checksum = planner.compute_parameter_ownership_checksum()
        if saved_checksum != current_checksum:
            raise ValueError(
                "checkpoint parameter_ownership_checksum differs from the current planner: "
                f"saved={saved_checksum!r}, current={current_checksum!r}"
            )
    if payload.get("planner_configuration") != _planner_configuration(planner):
        raise ValueError("checkpoint planner configuration differs from the current graph decoder")
    saved_controller = payload.get("controller_configuration")
    current_controller = _controller_configuration(controller)
    saved_representation = (
        int(saved_controller.get("action_representation_version", 1))
        if saved_controller is not None else 1
    )
    saved_behavior_cloning = (
        int(saved_controller.get("behavior_cloning_version", 1))
        if saved_controller is not None else 1
    )
    current_representation = int(current_controller["action_representation_version"])
    current_behavior_cloning = int(current_controller["behavior_cloning_version"])
    structurally_compatible = (
        saved_controller is None
        or all(
            saved_controller.get(key) == current_controller.get(key)
            for key in (
                "class",
                "state_dim",
                "action_dim",
                "action_horizon",
                "pose_step_scale",
            )
        )
    )
    migrate_legacy_controller = (
        stage == "supervised"
        and structurally_compatible
        and (
            saved_controller is None
            or saved_representation < current_representation
            or saved_behavior_cloning < current_behavior_cloning
        )
    )
    if saved_controller is None and not migrate_legacy_controller:
        raise ValueError(
            "standalone checkpoint predates versioned controller semantics; "
            "resume a supervised checkpoint so controller warm-up can migrate it"
        )
    migrate_legacy_critic = (
        saved_controller is not None
        and int(saved_controller.get("critic_version", 1))
        < int(current_controller["critic_version"])
        and all(
            saved_controller.get(key) == current_controller.get(key)
            for key in current_controller
            if key != "critic_version"
        )
    )
    if (
        saved_controller is not None
        and saved_controller != current_controller
        and not migrate_legacy_controller
        and not migrate_legacy_critic
    ):
        raise ValueError(
            "checkpoint controller_configuration differs from the current controller: "
            f"saved={saved_controller!r}, current={current_controller!r}"
        )
    _load_planner_trainable_state(planner, payload["planner"])
    if migrate_legacy_controller:
        result = _load_controller_state_dict(controller, payload["controller"], strict=False)
        if result.unexpected_keys:
            raise RuntimeError(
                "legacy controller checkpoint has unexpected state: "
                + ", ".join(result.unexpected_keys[:5])
            )
    else:
        _load_controller_state_dict(controller, payload["controller"], strict=True)
    if planner_optimizer is not None and payload.get("planner_optimizer") is not None:
        planner_optimizer.load_state_dict(payload["planner_optimizer"])
    if (
        not migrate_legacy_controller
        and controller_optimizer is not None
        and payload.get("controller_optimizer") is not None
    ):
        controller_optimizer.load_state_dict(payload["controller_optimizer"])
    # Restore RNG before migration resets so rebuilding the action head is
    # reproducible from the checkpoint rather than the caller's process state.
    random.setstate(payload["python_rng"])
    np.random.set_state(payload["numpy_rng"])
    torch.set_rng_state(_cpu_rng_state(payload["torch_rng"]))
    if torch.cuda.is_available() and payload.get("cuda_rng") is not None:
        for device, state in enumerate(
            list(payload["cuda_rng"])[: torch.cuda.device_count()]
        ):
            torch.cuda.set_rng_state(_cpu_rng_state(state), device=device)
    if migrate_legacy_controller:
        reset = getattr(controller, "reset_for_action_representation_migration", None)
        if not callable(reset):
            raise ValueError("controller cannot reset its legacy action representation")
        reset()
        if controller_optimizer is not None:
            controller_optimizer.state.clear()
        payload["controller_migration_required"] = True
        payload["controller_migration_reason"] = (
            "behavior_cloning"
            if saved_controller is not None
            and saved_representation == current_representation
            else "action_representation"
        )
    elif migrate_legacy_critic:
        reset = getattr(controller, "reset_critic_for_migration", None)
        if not callable(reset):
            raise ValueError("controller cannot reset its legacy critic")
        reset()
        if controller_optimizer is not None:
            controller_optimizer.state.clear()
        payload["controller_critic_migration_required"] = True
    return payload
