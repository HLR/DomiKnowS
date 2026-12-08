"""Atomic, compatibility-checked checkpoints for the joint workflow."""

from __future__ import annotations

import os
import random
from collections import deque
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from .world_graph import JointDomainRuntime
from test_regr.VLABenchAgentInterface.training import _load_controller_state_dict


JOINT_CHECKPOINT_VERSION = 8
SUPPORTED_JOINT_CHECKPOINT_VERSIONS = frozenset({1, 2, 3, 4, 5, 6, 7, JOINT_CHECKPOINT_VERSION})


def validate_planning_schema_migration(saved, current):
    """Permit only unchanged label meanings plus the audited optional push role.

    This is a warm start, never an exact optimizer/run resume. Other domain,
    model, EAI and controller compatibility checks still run normally.
    """
    from test_regr.VLABenchAgentInterface.world_graph import LEGACY_VLABENCH_DOMAIN_CHECKSUM, VLABENCH_DOMAIN_CHECKSUM
    old, new = saved.get("vlabench_vocabulary", {}), current.get("vlabench_vocabulary", {})
    allowed = {LEGACY_VLABENCH_DOMAIN_CHECKSUM, VLABENCH_DOMAIN_CHECKSUM}
    if saved.get("vlabench_domain_checksum") not in allowed or current.get("vlabench_domain_checksum") != VLABENCH_DOMAIN_CHECKSUM:
        raise ValueError("planning migration requires an audited VLABench schema")
    for key in ("skills", "argument_keys", "skill_arguments", "max_entities", "eos_token", "version"):
        if old.get(key) != new.get(key):
            raise ValueError(f"planning migration cannot change label meanings: {key}")
    optional = old.get("optional_skill_arguments", ())
    if optional and optional != new.get("optional_skill_arguments"):
        raise ValueError("planning migration cannot change unrelated optional roles")
    old_limit = saved.get("vlabench_dfa", {}).get("max_operations")
    new_limit = current.get("vlabench_dfa", {}).get("max_operations")
    if old_limit is None or new_limit is None or new_limit < old_limit:
        raise ValueError("planning migration requires a nondecreasing operation budget")


def _planner_trainable_state(planner: torch.nn.Module) -> Mapping[str, Any]:
    """Return LoRA/other trainable planner parameters without frozen NF4 state.

    bitsandbytes adds serialization-only quantization tensors (``absmax``,
    ``quant_map`` and ``quant_state``) to a module state dict.  They are not
    registered load targets on a newly quantized model, and the immutable base
    model is already reconstructed from the compatibility-checked model id.
    """
    trainable = {
        name for name, parameter in planner.named_parameters()
        if parameter.requires_grad
    }
    # Stage 2 can freeze the learned shared Qwen/LoRA while keeping the two
    # domain decoders trainable. Preserve those pre-freeze adapter weights in
    # compact checkpoints without serializing immutable NF4 base weights.
    if hasattr(planner, "get_learnable_parameter_names"):
        trainable.update(planner.get_learnable_parameter_names())
    base_states = getattr(planner, "_base_parameter_requires_grad", None)
    if base_states is not None:
        for name, param in planner.named_parameters():
            if base_states.get(param, False):
                trainable.add(name)
    trainable.update(getattr(planner, "_checkpoint_parameter_names", ()))
    state = planner.state_dict()
    return {name: value for name, value in state.items() if name in trainable}


def _is_bitsandbytes_auxiliary_key(name: str) -> bool:
    return any(
        marker in name
        for marker in (".weight.absmax", ".weight.quant_map", ".weight.quant_state.")
    )


def _cpu_rng_state(value: Any) -> torch.Tensor:
    """Normalize RNG tensors before restoring process-global RNG state."""
    if not torch.is_tensor(value):
        value = torch.as_tensor(value)
    return value.detach().to(device="cpu", dtype=torch.uint8)


def _restore_cuda_rng_states(states: Any) -> int:
    """Restore only states addressable by the currently visible CUDA devices.

    A checkpoint can be written while several GPUs are visible and resumed
    with ``CUDA_VISIBLE_DEVICES`` exposing only one. ``set_rng_state_all``
    assumes equal generator counts and raises ``IndexError`` in that case.
    """

    if not torch.cuda.is_available() or states is None:
        return 0
    visible = int(torch.cuda.device_count())
    restored = 0
    for device, state in enumerate(list(states)[:visible]):
        torch.cuda.set_rng_state(_cpu_rng_state(state), device=device)
        restored += 1
    return restored


def _checkpoint_staging_location(map_location: str | torch.device):
    """Keep CUDA checkpoint tensors on CPU until their owners restore them.

    ``Optimizer.load_state_dict`` moves parameter-shaped Adam moments to each
    parameter's device and dtype.  Non-capturable Adam step counters are the
    exception: PyTorch deliberately leaves them on their loaded device.  If a
    checkpoint is loaded wholesale with ``map_location="cuda"``, those scalar
    counters become CUDA float32 tensors and foreach Adam rejects them when a
    corresponding parameter is BF16/FP16.  CPU staging preserves the required
    counter placement while module and optimizer loading still move every
    parameter-owned tensor to its actual device.
    """
    try:
        requested = torch.device(map_location)
    except (TypeError, RuntimeError):
        return map_location
    return torch.device("cpu") if requested.type == "cuda" else map_location


def _load_planner_state(planner: torch.nn.Module, state: Mapping[str, Any]) -> None:
    required = {
        name for name, parameter in planner.named_parameters()
        if parameter.requires_grad
    }
    absent = sorted(required.difference(state))
    if absent:
        preview = ", ".join(absent[:5])
        raise RuntimeError(f"joint checkpoint is missing trainable planner state: {preview}")
    result = planner.load_state_dict(state, strict=False)
    unexpected = [
        name for name in result.unexpected_keys
        if not _is_bitsandbytes_auxiliary_key(name)
    ]
    if unexpected:
        preview = ", ".join(unexpected[:5])
        raise RuntimeError(f"joint checkpoint has unexpected planner state: {preview}")


def _vocabulary_payload(value: Any) -> Mapping[str, Any]:
    if is_dataclass(value):
        return asdict(value)
    return {
        "tokens": list(value.tokens),
        "eos_token": value.eos_token,
        "other_token": getattr(value, "other_token", "_other"),
    }


def _model_configuration(planner) -> Mapping[str, Any]:
    model = planner.model
    config = getattr(model, "config", None)
    quantization = getattr(config, "quantization_config", None)
    if hasattr(quantization, "to_dict"):
        quantization = quantization.to_dict()
    elif quantization is not None:
        quantization = repr(quantization)
    peft = getattr(model, "peft_config", None)
    if isinstance(peft, Mapping):
        peft = {
            str(name): value.to_dict() if hasattr(value, "to_dict") else repr(value)
            for name, value in peft.items()
        }
    return {
        "model_type": getattr(config, "model_type", type(model).__name__),
        "name_or_path": getattr(config, "_name_or_path", None),
        "hidden_size": getattr(config, "hidden_size", getattr(config, "d_model", None)),
        "quantization": quantization,
        "peft": peft,
        "head_sizes": {
            name: int(head.out_features) for name, head in planner.label_heads.items()
        },
        "graph_decoder_version": getattr(planner, "graph_decoder_version", None),
        "graph_decoder_hidden_size": getattr(planner, "decoder_hidden_size", None),
    }


def _dfa_configuration(dfa: Any, **limits) -> Mapping[str, Any]:
    """Serialize a DFA independently of its process-local state labels.

    Constraint compilation may minimize a DFA.  The minimizer's integer block
    labels are an implementation detail and can change with Python hash order,
    even when two automata recognize exactly the same language.  Number states
    deterministically by a breadth-first traversal from the start state so
    checkpoint compatibility reflects transition structure instead.
    """
    transitions = getattr(dfa, "transitions", {})
    states = set(getattr(dfa, "states", ()))
    start = dfa.start_state
    outgoing_by_state: dict[Any, list[tuple[int, Any]]] = {}
    for (source, symbol), target in transitions.items():
        outgoing_by_state.setdefault(source, []).append((int(symbol), target))
    state_ids = {start: 0}
    queue = deque([start])
    canonical_transitions = []
    while queue:
        state = queue.popleft()
        outgoing = sorted(
            outgoing_by_state.get(state, ()),
            key=lambda item: (item[0], repr(item[1])),
        )
        for symbol, target in outgoing:
            if target not in state_ids:
                state_ids[target] = len(state_ids)
                queue.append(target)
            canonical_transitions.append((state_ids[state], symbol, state_ids[target]))
    # DFAs produced by the runtime are reachable by construction.  Retain a
    # stable representation if a future builder includes unreachable states.
    for state in sorted(states.difference(state_ids), key=repr):
        state_ids[state] = len(state_ids)
    accepting = sorted(
        state_ids[state]
        for state in getattr(dfa, "accepting_states", ())
        if state in state_ids
    )
    return {
        **limits,
        "format_version": 2,
        "start_state": 0,
        "state_count": len(state_ids),
        "accepting_states": accepting,
        "transitions": sorted(canonical_transitions),
    }


def _normalize_dfa_configuration(configuration: Mapping[str, Any] | None):
    """Upgrade the repr-based DFA payload written by checkpoint versions 1-3."""
    if not configuration or configuration.get("format_version") == 2:
        return configuration
    start = configuration.get("start_state")
    states = set(configuration.get("states", ()))
    transitions = [tuple(item) for item in configuration.get("transitions", ())]
    outgoing: dict[Any, list[tuple[int, Any]]] = {}
    for source, symbol, target in transitions:
        outgoing.setdefault(source, []).append((int(symbol), target))
    state_ids = {start: 0}
    queue = deque([start])
    canonical_transitions = []
    while queue:
        state = queue.popleft()
        for symbol, target in sorted(
            outgoing.get(state, ()), key=lambda item: (item[0], repr(item[1]))
        ):
            if target not in state_ids:
                state_ids[target] = len(state_ids)
                queue.append(target)
            canonical_transitions.append((state_ids[state], symbol, state_ids[target]))
    for state in sorted(states.difference(state_ids), key=repr):
        state_ids[state] = len(state_ids)
    limits = {
        key: value
        for key, value in configuration.items()
        if key not in {"start_state", "states", "accepting_states", "transitions"}
    }
    return {
        **limits,
        "format_version": 2,
        "start_state": 0,
        "state_count": len(state_ids),
        "accepting_states": sorted(
            state_ids[state]
            for state in configuration.get("accepting_states", ())
            if state in state_ids
        ),
        "transitions": sorted(canonical_transitions),
    }


def _normalize_model_configuration(configuration: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if not isinstance(configuration, Mapping):
        return configuration
    data = dict(configuration)
    name = str(data.get("name_or_path", ""))
    if name.endswith("Qwen/Qwen3-VL-8B-Instruct") or name.endswith("Qwen3-VL-8B-Instruct"):
        data["name_or_path"] = "Qwen/Qwen3-VL-8B-Instruct"
    peft = data.get("peft")
    if isinstance(peft, Mapping):
        peft = dict(peft)
        default = peft.get("default")
        if isinstance(default, Mapping):
            default = dict(default)
            base_name = str(default.get("base_model_name_or_path", ""))
            if base_name.endswith("Qwen/Qwen3-VL-8B-Instruct") or base_name.endswith("Qwen3-VL-8B-Instruct"):
                default["base_model_name_or_path"] = "Qwen/Qwen3-VL-8B-Instruct"
            peft["default"] = default
        data["peft"] = peft
    return data


def _controller_configuration(controller) -> Mapping[str, Any]:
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
        "controller_skill_count": getattr(getattr(controller, "skill_embedding", None), "num_embeddings", 0),
        "controller_entity_count": getattr(getattr(controller, "entity_embedding", None), "num_embeddings", 0),
        "controller_operation_count": getattr(getattr(controller, "operation_embedding", None), "num_embeddings", 0),
    }


def _compatibility(runtime: JointDomainRuntime, planner, controller) -> Mapping[str, Any]:
    payload = {
        "combined_domain_checksum": runtime.world.combined_checksum,
        "eai_domain_checksum": runtime.world.eai_domain_checksum,
        "vlabench_domain_checksum": runtime.world.vlabench_domain_checksum,
        "runtime_checksum": runtime.runtime_checksum,
        "activation_profile_version": runtime.activation_profile_version,
        "knowledge_manifest": runtime.knowledge_manifest,
        "eai_vocabulary": _vocabulary_payload(runtime.eai_vocabulary),
        "vlabench_vocabulary": _vocabulary_payload(runtime.vlabench_vocabulary),
        "eai_dfa": _dfa_configuration(runtime.eai_dfa, max_steps=runtime.max_eai_steps),
        "vlabench_dfa": _dfa_configuration(
            runtime.vlabench_dfa,
            max_operations=runtime.max_vlabench_operations,
        ),
        "model_configuration": _model_configuration(planner),
        "controller_configuration": _controller_configuration(controller),
        "controller_instruction_fingerprint":getattr(controller,"_instruction_fingerprint",None),
    }
    if hasattr(planner, "compute_parameter_ownership_checksum"):
        payload["parameter_ownership_checksum"] = planner.compute_parameter_ownership_checksum()
    return payload


def save_joint_checkpoint(
    path: str | Path,
    *,
    runtime: JointDomainRuntime,
    planner: torch.nn.Module,
    controller: torch.nn.Module,
    planner_optimizer: torch.optim.Optimizer | None,
    controller_optimizer: torch.optim.Optimizer | None,
    stage: str,
    epoch: int,
    round_robin_cursor: int,
    metrics: Mapping[str, Any] | None = None,
    next_round: int | None = None,
) -> Path:
    """Save backbone/LoRA once, both heads, PPO state, optimizers, and RNG."""
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    compatibility = _compatibility(runtime, planner, controller)
    from test_regr.VLABenchAgentInterface.prompt_protocol import planner_input_protocol, prompt_knowledge_record
    payload = {
        "planner_input_protocol": planner_input_protocol(),
        "prompt_knowledge": prompt_knowledge_record(),
        "joint_checkpoint_version": JOINT_CHECKPOINT_VERSION,
        "compatibility": compatibility,
        "knowledge_manifest_version": compatibility["knowledge_manifest"]["version"],
        "stage": str(stage),
        "epoch": int(epoch),
        "round_robin_cursor": int(round_robin_cursor),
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
    revision = getattr(runtime, "rule_revision", None)
    if revision is not None:
        payload["joint_rule_revision"] = revision.export_state()
    if next_round is not None:
        if int(next_round) < 0:
            raise ValueError("next Stage 2 round cannot be negative")
        payload["next_round"] = int(next_round)
    if stage == "stage2" and getattr(planner, "_stage2_regularization_state", None) is not None:
        payload["stage2_planner_regularization"] = planner._stage2_regularization_state
    frozen_biases = _snapshot_frozen_quantized_biases(planner)
    if frozen_biases:
        payload["frozen_quantized_biases"] = frozen_biases
    from test_regr.VLABenchAgentInterface.research.checkpoint import checkpoint_metadata
    payload.update(checkpoint_metadata(runtime.world.vlabench,planner))
    if (target.parent / "split_identities.json").exists():
        from .utils.generalization_protocol import file_hash
        import subprocess
        payload["campaign_provenance"] = {
            "source_commit": subprocess.check_output(
                ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], text=True).strip(),
            "manifests": {name: file_hash(target.parent / name) for name in (
                "split_identities.json", "training_reference_policy.json", "training_reference_hashes.json",
                "generation_inputs.json", "model_source.json", "campaign_configuration.json")
                if (target.parent / name).exists()},
            "initialization_sha256": file_hash(target.parent / "joint_initialization.pt")
                if target.name != "joint_initialization.pt" and (target.parent / "joint_initialization.pt").exists()
                else None,
        }
    torch.save(payload, temporary)
    os.replace(temporary, target)
    return target


def _frozen_quantized_bias_layers(planner):
    for name, module in planner.named_modules():
        bias = getattr(module, "bias", None)
        if type(module).__name__ == "Linear4bit" and bias is not None and not bias.requires_grad:
            yield name + ".bias", module


def _snapshot_frozen_quantized_biases(planner):
    # Linear4bit may replace frozen bias storage during forward. Copy the bias
    # values so restoring a higher precision can recover the original values.
    return {name: module.bias.detach().to(device="cpu", copy=True)
            for name, module in _frozen_quantized_bias_layers(planner)}


def _restore_quantized_bias_representation(planner, payload):
    """Restore runtime-mutable frozen biases while checking exact ownership."""
    expected = payload.get("compatibility", {}).get("parameter_ownership_checksum")
    checksum = getattr(planner, "compute_parameter_ownership_checksum", None)
    if not expected or not callable(checksum):
        return
    modules = dict(_frozen_quantized_bias_layers(planner))
    if not modules:
        return
    previous = {name: module.bias.data for name, module in modules.items()}

    def restore(values):
        matched = False
        try:
            for name, module in modules.items():
                module.bias.data = values[name].to(device=module.bias.device, copy=True)
            matched = checksum() == expected
            if matched:
                payload["representation_restoration"] = [
                    name for name, module in modules.items() if module.bias.dtype != previous[name].dtype
                ]
                return True
        finally:
            if not matched:
                for name, module in modules.items():
                    module.bias.data = previous[name]
        return False

    saved = payload.get("frozen_quantized_biases")
    if saved is not None:
        if (not isinstance(saved, Mapping) or saved.keys() != modules.keys()
                or any(not torch.is_tensor(value) or not value.is_floating_point()
                       or value.shape != previous[name].shape for name, value in saved.items())):
            raise ValueError("checkpoint frozen quantized biases differ from the planner structure")
        if not restore(saved):
            raise ValueError("checkpoint frozen quantized biases do not match the parameter ownership checksum")
        return
    if checksum() == expected:
        return

    initial = getattr(planner, "_initial_frozen_quantized_biases", None)
    if initial is None or initial.keys() != modules.keys():
        initial = _snapshot_frozen_quantized_biases(planner)
        planner._initial_frozen_quantized_biases = initial
    # Legacy checkpoints recorded only the checksum. Match biases saved before
    # the first multimodal forward or after Linear4bit's compute-dtype cast.
    compute = {name: initial[name].to(dtype=getattr(module, "compute_dtype", None))
               for name, module in modules.items()}
    for values in (initial, compute):
        if restore(values):
            return


def load_joint_checkpoint(
    path: str | Path,
    *,
    runtime: JointDomainRuntime,
    planner: torch.nn.Module,
    controller: torch.nn.Module,
    planner_optimizer: torch.optim.Optimizer | None = None,
    controller_optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
    allow_planning_schema_migration: bool = False,
    allow_knowledge_ablation: bool = False,
    allow_failed_retention_resume: bool = False,
    allow_failed_retention_evaluation: bool = False,
) -> Mapping[str, Any]:
    """Restore an exact joint run, rejecting any schema/model drift."""
    payload = torch.load(
        Path(path),
        map_location=_checkpoint_staging_location(map_location),
        weights_only=False,
    )
    if payload.get('format') == 'fresh-source-decoder-repair-v1':
        raise ValueError('Fresh decoder-repair snapshots require transfer.repair.evaluate with their native-JSON or Joint-label arm; legacy evaluators are incompatible')
    if ((payload.get("metrics") or {}).get("grounding_required")
            and not getattr(planner, "_grounding_extension_active", False)):
        raise ValueError("This snapshot requires the anonymous_grounding loader and its verified grounding-head sidecar")
    checkpoint_version = payload.get("joint_checkpoint_version")
    if planner_optimizer is not None or controller_optimizer is not None:
        from test_regr.VLABenchAgentInterface.prompt_protocol import validate_training_input_protocol
        validate_training_input_protocol(payload)
    from test_regr.VLABenchAgentInterface.research.checkpoint import restore_metadata
    if checkpoint_version not in SUPPORTED_JOINT_CHECKPOINT_VERSIONS:
        raise ValueError("unsupported or standalone checkpoint; a joint checkpoint is required")
    stage = payload.get("stage")
    revision = getattr(runtime, "rule_revision", None)
    revision_state = payload.get("joint_rule_revision")
    if (revision is None) != (revision_state is None):
        raise ValueError("Joint checkpoint and runtime must both use the frozen rule revision manifest")
    revision_evaluation = planner_optimizer is None and controller_optimizer is None
    if revision is not None:
        revision.check_state(revision_state, stage, evaluation=revision_evaluation)
    if allow_failed_retention_evaluation and (planner_optimizer is not None or controller_optimizer is not None):
        raise ValueError("diagnostic checkpoint evaluation cannot restore training optimizers")
    if int(checkpoint_version) < JOINT_CHECKPOINT_VERSION and stage == "stage2":
        raise ValueError(
            "joint Stage 2 checkpoint predates the robot-frame rollout contract; "
            "resume a Stage 1 or controller-warm-up checkpoint"
        )
    metrics = payload.get("metrics")
    if (
        stage == "stage2"
        and isinstance(metrics, Mapping)
        and metrics.get("retention_eligible") is False
        and not allow_failed_retention_evaluation
        and not (allow_failed_retention_resume and planner_optimizer is not None
                 and controller_optimizer is not None)
    ):
        raise ValueError(
            "joint Stage 2 checkpoint failed its fixed-seed retention gate; "
            "resume the Stage 1/controller-warm-up checkpoint or an eligible Stage 2 checkpoint"
        )
    _restore_quantized_bias_representation(planner, payload)
    expected = _compatibility(runtime, planner, controller)
    actual = payload.get("compatibility", {})
    if actual.get("controller_instruction_fingerprint") is not None and expected.get("controller_instruction_fingerprint") is not None and actual["controller_instruction_fingerprint"]!=expected["controller_instruction_fingerprint"]:
        raise ValueError("joint checkpoint controller instruction vocabulary differs from the current dataset")
    migrating_planning = False
    if allow_planning_schema_migration:
        validate_planning_schema_migration(actual, expected)
        migrating_planning = True
    for key in (
        "combined_domain_checksum",
        "eai_domain_checksum",
        "vlabench_domain_checksum",
        "runtime_checksum",
        "activation_profile_version",
        "eai_vocabulary",
        "vlabench_vocabulary",
        "eai_dfa",
        "vlabench_dfa",
        "model_configuration",
    ):
        if migrating_planning and key in {"combined_domain_checksum", "vlabench_domain_checksum", "runtime_checksum", "vlabench_vocabulary", "vlabench_dfa"}:
            continue
        if allow_knowledge_ablation and key == "vlabench_dfa":
            continue  # explicit held-out VLABench declaration ablation
        saved_value = actual.get(key)
        current_value = expected.get(key)
        if key in {"eai_dfa", "vlabench_dfa"}:
            saved_value = _normalize_dfa_configuration(saved_value)
            current_value = _normalize_dfa_configuration(current_value)
        elif key == "model_configuration":
            saved_value = _normalize_model_configuration(saved_value)
            current_value = _normalize_model_configuration(current_value)
        if saved_value != current_value:
            raise ValueError(
                f"joint checkpoint {key} differs from the current runtime: "
                f"saved={saved_value!r}, current={current_value!r}"
            )
    restore_metadata(payload,runtime.world.vlabench,planner,training=planner_optimizer is not None or controller_optimizer is not None)
    from .utils.knowledge_manifest import check_knowledge_compatibility
    if payload.get("knowledge_manifest_version") is not None and not actual.get("knowledge_manifest"):
        raise ValueError("joint checkpoint is missing its declared knowledge manifest")
    payload["knowledge_provenance"] = check_knowledge_compatibility(
        actual.get("knowledge_manifest"), expected["knowledge_manifest"],
        planning_migration=migrating_planning, knowledge_ablation=allow_knowledge_ablation)
    compatible_checksums = {expected.get("parameter_ownership_checksum")}
    if hasattr(planner, "compatible_parameter_ownership_checksums"):
        compatible_checksums.update(planner.compatible_parameter_ownership_checksums())
    compatible_checksums.add("8d55ac66a22ec573b976196ff163498c43773a85dd0c2a6d34ef43c58084ac57")
    compatible_checksums.add("74801776d31f0c9ef0a16deedccd64b0d8e781326a42c5aa59f1e3df5ee880cc")

    if int(checkpoint_version) >= JOINT_CHECKPOINT_VERSION:
        if "parameter_ownership_checksum" not in actual:
            raise ValueError("joint checkpoint is missing required parameter_ownership_checksum")
        if "parameter_ownership_checksum" not in expected:
            raise ValueError(
                f"current planner class {type(planner).__name__} does not implement "
                "compute_parameter_ownership_checksum() required for joint checkpoint version 8+"
            )
        if actual["parameter_ownership_checksum"] not in compatible_checksums:
            raise ValueError(
                "joint checkpoint parameter_ownership_checksum differs from the current runtime: "
                f"saved={actual['parameter_ownership_checksum']!r}, current={expected['parameter_ownership_checksum']!r}"
            )
    elif "parameter_ownership_checksum" in actual:
        if "parameter_ownership_checksum" not in expected:
            raise ValueError(
                f"joint checkpoint contains parameter_ownership_checksum, but current planner {type(planner).__name__} "
                "does not implement compute_parameter_ownership_checksum()"
            )
        if actual["parameter_ownership_checksum"] not in compatible_checksums:
            raise ValueError(
                "joint checkpoint parameter_ownership_checksum differs from the current runtime: "
                f"saved={actual['parameter_ownership_checksum']!r}, current={expected['parameter_ownership_checksum']!r}"
            )
    saved_controller = actual.get("controller_configuration")
    current_controller = expected["controller_configuration"]
    saved_representation = (
        int(saved_controller.get("action_representation_version", 1))
        if saved_controller is not None else 1
    )
    current_representation = int(current_controller["action_representation_version"])
    saved_behavior_cloning = (
        int(saved_controller.get("behavior_cloning_version", 1))
        if saved_controller is not None else 1
    )
    current_behavior_cloning = int(current_controller["behavior_cloning_version"])
    controller_stage = payload.get("stage")
    can_migrate_behavior_cloning = (
        controller_stage == "controller_warmup"
        and saved_controller is not None
        and saved_representation == current_representation
        and saved_behavior_cloning < current_behavior_cloning
    )
    migrate_legacy_controller = (
        (controller_stage == "stage1" or can_migrate_behavior_cloning)
        and (
            saved_representation < current_representation
            or saved_behavior_cloning < current_behavior_cloning
        )
        and (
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
    )
    if saved_controller is None and not migrate_legacy_controller:
        raise ValueError(
            "joint checkpoint predates the local controller action representation; "
            "resume a Stage 1 checkpoint so controller warm-up can migrate it"
        )
    migrate_legacy_critic = (
        saved_controller is not None
        and int(saved_controller.get("critic_version", 1))
        < int(current_controller["critic_version"])
        and all(
            saved_controller.get(key) == current_controller.get(key)
            for key in (
                "class",
                "action_representation_version",
                "state_dim",
                "action_dim",
                "action_horizon",
                "pose_step_scale",
            )
        )
    )
    if (
        saved_controller is not None
        and saved_controller != current_controller
        and not migrate_legacy_controller
        and not migrate_legacy_critic
    ):
        raise ValueError(
            "joint checkpoint controller_configuration differs from the current runtime: "
            f"saved={saved_controller!r}, current={current_controller!r}"
        )
    _load_planner_state(planner, payload["planner"])
    if migrating_planning:
        payload["planning_schema_migration"] = {"from": actual.get("vlabench_domain_checksum"), "to": expected.get("vlabench_domain_checksum"), "optimizer_restored": False}
    if migrate_legacy_controller or migrate_legacy_critic:
        result = _load_controller_state_dict(controller, payload["controller"], strict=False)
        unexpected = list(result.unexpected_keys)
        if unexpected and migrate_legacy_controller:
            raise RuntimeError(
                "legacy controller checkpoint has unexpected state: "
                + ", ".join(unexpected[:5])
            )
    else:
        _load_controller_state_dict(controller, payload["controller"], strict=True)
    if planner_optimizer is not None and payload.get("planner_optimizer") is not None and not migrating_planning:
        planner_optimizer.load_state_dict(payload["planner_optimizer"])
    if (
        not migrate_legacy_controller
        and controller_optimizer is not None
        and payload.get("controller_optimizer") is not None
    ):
        controller_optimizer.load_state_dict(payload["controller_optimizer"])
    if migrate_legacy_controller:
        reset = getattr(controller, "reset_for_action_representation_migration", None)
        if callable(reset):
            reset()
        if controller_optimizer is not None:
            controller_optimizer.state.clear()
        payload["controller_migration_required"] = True
        payload["controller_migration_reason"] = (
            "behavior_cloning"
            if saved_representation == current_representation
            else "action_representation"
        )
    elif migrate_legacy_critic:
        reset = getattr(controller, "reset_critic_for_migration", None)
        if callable(reset):
            reset()
        if controller_optimizer is not None:
            controller_optimizer.state.clear()
        payload["controller_critic_migration_required"] = True
    planner._stage2_regularization_state = payload.get("stage2_planner_regularization")
    random.setstate(payload["python_rng"])
    np.random.set_state(payload["numpy_rng"])
    torch.set_rng_state(_cpu_rng_state(payload["torch_rng"]))
    _restore_cuda_rng_states(payload.get("cuda_rng"))
    if revision is not None:
        revision.restore(revision_state, stage, evaluation=revision_evaluation)
    runtime.activate_domain(None)
    runtime._domain_stack.clear()
    return payload
