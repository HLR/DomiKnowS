"""DomiKnowS two-stage programs and joint planner/controller reinforcement."""

from __future__ import annotations

from test_regr import embodied_runtime as agents
import json
import math
import random
import time
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from domiknows.reinforcement.reinforcement_program import ReinforcementProgram
from domiknows.generation import ProductiveDFA
from domiknows.generation.dfa.stop_policy import StopPolicy, stop_policy_from_legacy


POSITIVE_RETURN_EPSILON = 1e-6
INVALID_PLAN_RETURN = -0.1
# InsertFlowerTask's expert lifts and moves the grasped flower with this fixed
# gripper pose; the gripper x-axis then points to world -z so a stem grasped
# along that axis hangs downward for insertion.
INSERT_FLOWER_POSE = (-np.pi / 2, np.pi / 2, 0.0)
# Finger joints moving less than this per control step are treated as
# settled, so an attachment offset is latched against the final aperture.
GRIPPER_SETTLED_TOLERANCE = 5e-4
# A latched object whose grasp keypoint is farther than this from the
# fingertips was never between the pads (a figure knocked over during the
# approach): carry it hanging below the hand in its resting orientation.
CARRY_RESEAT_DISTANCE = 0.06
CARRY_CLEARANCE = 0.01
# A container that moved farther than this from where the place started was
# knocked away; the place returns to the original point instead of chasing.
CONTAINER_DISPLACEMENT_LIMIT = 0.20
# AddCondimentTask's expert grasps horizontally with this fixed gripper pose
# (approach along world -x, fingers opening along y).
CONDIMENT_GRASP_EULER = (-np.pi / 2, -np.pi / 2, np.pi / 2)
# The Franka palm starts 2.2 cm behind the fingertip site, so a horizontal
# grasp can reach at most this far past an object's near surface.
FINGER_REACH_PAST_SURFACE = 0.022

try:
    from ..diagnostics import RolloutDiagnostics
    from ..observations import (
        DEFAULT_CONTROLLER_CAMERA_KEYS,
        camera_indices,
        camera_report,
        image_tensor,
        resolve_controller_camera_names,
    )
    from ..dataset import control_task_index_for_instruction
    from .environment import (
        CONTROLLER_FRAME_VERSION,
        InverseKinematicsError,
        bound_ee_action,
        ee_action_to_env_action,
        euler_to_quaternion,
        numbered_views_from_observation,
        quaternion_to_euler,
        reset_reward_tracking,
        robot_frame_position,
        robot_to_world_ee_action,
        world_to_robot_ee_state,
    )
    from ..generation_runtime import bind_vlabench_contextual_dfa, dfa_accepts_plan
    from .controller import controller_loss
    from ..world_graph import (
        PRIMITIVE_TASK_PATTERNS,
        condition_index_for_pattern,
        controller_plan_context,
        materialize_plan,
        split_subtasks,
        task_contract_for,
        validate_plan,
        verify_plan_constraints,
    )
except ImportError:
    from diagnostics import RolloutDiagnostics
    from observations import (
        DEFAULT_CONTROLLER_CAMERA_KEYS,
        camera_indices,
        camera_report,
        image_tensor,
        resolve_controller_camera_names,
    )
    from dataset import control_task_index_for_instruction
    from environment import (
        CONTROLLER_FRAME_VERSION,
        InverseKinematicsError,
        bound_ee_action,
        ee_action_to_env_action,
        euler_to_quaternion,
        numbered_views_from_observation,
        quaternion_to_euler,
        reset_reward_tracking,
        robot_frame_position,
        robot_to_world_ee_action,
        world_to_robot_ee_state,
    )
    from generation_runtime import bind_vlabench_contextual_dfa, dfa_accepts_plan
    from models import controller_loss
    from world_graph import PRIMITIVE_TASK_PATTERNS, condition_index_for_pattern, controller_plan_context, materialize_plan, split_subtasks, task_contract_for, validate_plan, verify_plan_constraints


@dataclass(frozen=True)
class CandidateAssessment:
    plan: tuple
    reason: str | None
    dfa_valid: bool
    score: float | None = None
    grounding: Any = None
    errors: tuple = ()


def assess_candidate(runtime, policy, raw, entities, *, constrained=True):
    """Use the same schema, bound DFA and materialized world for training and rollout."""
    world = runtime.world_bundle
    validation = validate_plan(raw, entity_table=entities, skill_arguments=world.skill_arguments, policy=policy)
    plan = tuple(getattr(validation, "canonical_plan", raw))
    if not validation.valid:
        errors = tuple(validation.errors)
        return CandidateAssessment(plan, "schema:" + (errors[0] if errors else "invalid"), False, errors=errors)
    if not constrained:
        agents.require_world("vlabench")
    elif not dfa_accepts_plan(policy or runtime.dfa, runtime.generation_bundle, plan, entities, world=world):
        return CandidateAssessment(plan, "dfa", False, errors=("symbolic plan is rejected by the DomiKnowS generation DFA",))
    try:
        root = materialize_plan(plan, entities, world, policy=policy)
        result = verify_plan_constraints(root, world)
        score = None if result is None else result.score
        grounding = getattr(root, "attributes", {}).get("grounding_report")
        if score is not None and not score >= 1.0:
            return CandidateAssessment(plan, "semantic_constraint", True, score, grounding,
                                       (f"DomiKnowS plan constraint score={score:.6f}",))
        return CandidateAssessment(plan, None, True, score, grounding)
    except Exception as exc:
        return CandidateAssessment(plan, f"constraint_error:{type(exc).__name__}", True, 0., errors=(str(exc),))


class EOSMaskedCrossEntropyLoss(torch.nn.Module):
    """Cross entropy through the first EOS, excluding EOS padding afterward."""

    def __init__(self, eos_label: int):
        super().__init__()
        self.eos_label = int(eos_label)

    def forward(self, input, target, *_args, **_kwargs):
        logits = input.reshape(-1, input.shape[-1])
        labels = torch.as_tensor(target, dtype=torch.long, device=input.device)
        if labels.ndim == 1:
            labels = labels.unsqueeze(0)
        keep = ((labels == self.eos_label).cumsum(dim=-1) <= 1).reshape(-1)
        labels = labels.reshape(-1)
        if keep.numel() != logits.shape[0]:
            raise ValueError(f"logit/label shape mismatch: {tuple(input.shape)} vs {tuple(target.shape)}")
        return F.cross_entropy(logits[keep], labels[keep])


def attach_planner_sensors(runtime, planner, *, device="cpu"):
    """Attach graph inputs and the compact planner learner once."""
    from domiknows.sensor.pytorch.learners import ModuleLearner
    from domiknows.sensor.pytorch.relation_sensors import EdgeSensor
    from domiknows.sensor.pytorch.sensors import ReaderSensor

    bundle = runtime.generation_bundle
    text, token, generated = bundle.text, bundle.token, bundle.generated_token
    if "planner_context" not in text:
        text["planner_context"] = ReaderSensor(keyword="planner_context")
        token["position"] = ReaderSensor(keyword="token_positions")
        token[bundle.contains] = EdgeSensor(
            text["planner_context"],
            token["position"],
            relation=bundle.contains,
            forward=lambda _context, positions: torch.ones_like(positions).unsqueeze(-1).float(),
        )
        token["target_plan_label"] = ReaderSensor(keyword="target_plan_labels")
        token[generated] = ModuleLearner(
            bundle.contains,
            text["planner_context"],
            "target_plan_label",
            module=planner,
            device=device,
        )
        token[generated] = ReaderSensor(keyword="target_plan_labels", label=True)
    return [text, token, generated, token[bundle.contains], token[generated]]


def build_stage1_program(runtime, planner, *, device="cpu"):
    """Build the EAI-equivalent SolverPOI exact-match program."""
    from ..research.config import default_compiled_loss
    if getattr(getattr(runtime.world_bundle,"research_config",None),"enabled",False) or default_compiled_loss():
        from ..research.stage1 import ResearchStage1Program
        return ResearchStage1Program(runtime,planner,device)
    from domiknows.program import SolverPOIProgram
    from domiknows.program.metric import MacroAverageTracker

    poi = attach_planner_sensors(runtime, planner, device=device)
    class PlannerProgram(SolverPOIProgram):
        @agents.native_stage("supervised", "vlabench")
        def train(self, *args, **kwargs):
            return super().train(*args, **kwargs)

    program = PlannerProgram(
        runtime.generation_graph,
        poi=poi,
        inferTypes=["local/argmax"],
        loss=MacroAverageTracker(EOSMaskedCrossEntropyLoss(runtime.vocabulary.eos_label)),
        device=device,
        metric={},
    )
    program.planner_head = planner
    return program


@dataclass
class ControllerTransition:
    images: torch.Tensor
    state: torch.Tensor
    task_index: torch.Tensor
    actions: torch.Tensor
    old_logprob: torch.Tensor
    old_value: torch.Tensor
    reward: float
    done: bool
    executed: int
    plan_context: torch.Tensor | None = None
    feasibility_cost: float = 0.0
    feasibility_index: int | None = None
    old_feasibility_logprob: torch.Tensor | None = None
    advantage: float = 0.0
    return_value: float = 0.0
    assisted_actions: torch.Tensor | None = None


@dataclass
class JointEpisode:
    planner_logprobs: list[torch.Tensor | "PlannerReplayDecision"]
    controller: list[ControllerTransition]
    total_return: float
    success: bool
    valid: bool
    steps: int
    planner_returns: list[float] | None = None
    ik_failures: int = 0
    ik_recoveries: int = 0
    termination_reason: str = "unknown"
    diagnostics: dict[str, Any] | None = None
    elapsed_seconds: float | None = None


@dataclass
class PlannerReplayDecision:
    """CPU replay record for a planner decision sampled during simulation."""

    prepared_context: Mapping[str, Any]
    labels: tuple[int, ...]
    dfa: Any
    max_steps: int | None = None
    stop_policy: StopPolicy | None = None

    def logprob(self, planner) -> torch.Tensor:
        replay = getattr(planner, "replay_labels_logprob", None)
        if not callable(replay):
            raise TypeError("planner does not support bounded-memory trajectory replay")
        stop_policy_from_legacy(max_new_tokens=self.max_steps, stop_policy=self.stop_policy)
        # Reuse masks and token stops; wall-clock/callback cancellation belongs
        # to collection and must not be re-executed during gradient replay.
        stopping = ({"stop_policy": self.stop_policy} if self.stop_policy is not None
                    else {"max_steps": self.max_steps})
        return replay(self.prepared_context, self.labels, self.dfa, **stopping)


def generalized_advantage_estimate(
    rewards: Sequence[float],
    values: Sequence[float],
    dones: Sequence[bool],
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[list[float], list[float]]:
    if not (len(rewards) == len(values) == len(dones)):
        raise ValueError("rewards, values, and dones must have equal length")
    advantages = [0.0] * len(rewards)
    running = 0.0
    for index in reversed(range(len(rewards))):
        next_value = 0.0 if index + 1 == len(values) else float(values[index + 1])
        continuation = 0.0 if dones[index] else 1.0
        delta = float(rewards[index]) + gamma * next_value * continuation - float(values[index])
        running = delta + gamma * gae_lambda * continuation * running
        advantages[index] = running
    returns = [advantage + float(value) for advantage, value in zip(advantages, values)]
    return advantages, returns


def ppo_clipped_loss(
    new_logprob,
    old_logprob,
    advantage,
    *,
    clip: float = 0.2,
    max_log_ratio: float = 2.0,
):
    if not (
        bool(torch.isfinite(new_logprob).all())
        and bool(torch.isfinite(old_logprob).all())
        and bool(torch.isfinite(advantage).all())
    ):
        raise ValueError("PPO inputs must be finite")
    if not np.isfinite(max_log_ratio) or max_log_ratio <= 0:
        raise ValueError("PPO max log ratio must be finite and positive")
    # The ordinary PPO objective remains unbounded for negative advantages when
    # the new policy assigns far more probability than the behavior policy.
    # Cap that trust-region excursion before exp so one stale trajectory cannot
    # dominate the controller update numerically.
    ratio = torch.exp(
        (new_logprob - old_logprob).clamp(-max_log_ratio, max_log_ratio)
    )
    unclipped = ratio * advantage
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantage
    return -torch.minimum(unclipped, clipped).mean()


def _last(timestep: Any) -> bool:
    value = getattr(timestep, "last", None)
    return bool(value()) if callable(value) else bool(value)


def _recoverable_simulator_error(exc: BaseException) -> bool:
    """Identify randomized MuJoCo state failures that affect one rollout."""
    name = type(exc).__name__
    module = type(exc).__module__
    message = str(exc)
    return (
        name == "PhysicsError"
        and (module.startswith("dm_control") or "Physics state is invalid" in message)
    ) or "mjWARN_BADQACC" in message


def _observation_state(observation: Mapping[str, Any]) -> np.ndarray:
    # Official VLABench publishes ee_state=[xyz, wxyz, gripper].  q_state is
    # joint space and must never be used as a Cartesian pose.  Keep support for
    # seven-component synthetic/legacy xyz-Euler observations used by tests.
    value = observation.get("ee_state", observation.get("state"))
    if value is None:
        raise KeyError("simulator observation contains no EE state")
    value = np.asarray(value, dtype=np.float64).reshape(-1)
    if value.size == 8:
        return np.concatenate((value[:3], quaternion_to_euler(value[3:7]), value[7:8]))
    if value.size >= 7:
        return value[:7]
    raise ValueError("simulator EE state must contain xyz plus orientation and gripper")


def _signal(env, name: str) -> float:
    function = getattr(env, name, None)
    if function is None:
        return 0.0
    physics = getattr(env, "physics", None)
    attempts = []
    if physics is not None:
        if name == "get_intention_score":
            attempts.append(lambda: function(physics, threshold=0.1, discrete=True))
        else:
            attempts.append(lambda: function(physics))
    if name == "get_intention_score":
        attempts.extend((
            lambda: function(threshold=0.1, discrete=True),
            lambda: function(threshold=0.1),
        ))
    attempts.append(lambda: function())
    try:
        value = None
        for attempt in attempts:
            try:
                value = attempt()
                break
            except TypeError:
                continue
        if value is None:
            return 0.0
    except (AttributeError, KeyError, LookupError, ZeroDivisionError):
        # Progress and intention are optional shaping signals.  Known upstream
        # primitive tasks expose the methods while leaving their backing state
        # incomplete.  A missing signal contributes zero; simulator execution
        # and the authoritative success reward remain active.
        return 0.0
    value = float(value)
    return value if np.isfinite(value) else 0.0


def _refresh_kinematics(env) -> None:
    """Recompute derived MuJoCo quantities from the current configuration.

    Upstream ``AboveCondition.is_met`` (evaluated by ``should_terminate_episode``
    at the end of every ``env.step`` and by ``_task_success``) writes the
    platform height into the live ``data.xpos`` view of the poured entity.
    The simulation itself is unaffected, but every pose read until the next
    kinematics pass sees the corrupted value: the condiment grasp then aims a
    few centimetres too low and a latched attachment teleports the bottle into
    the counter. Composer's legacy stepping also leaves ``xpos``/``site_xpos``
    one physics substep behind ``qpos``; a forward pass makes both exact.
    """
    forward = getattr(getattr(env, "physics", None), "forward", None)
    if callable(forward):
        try:
            forward()
        except Exception:  # noqa: BLE001 - a failing forward surfaces on the next step
            return


def _task_success(env) -> bool:
    """Evaluate task completion independently from dm_env LAST."""
    try:
        return _evaluate_task_success(env)
    finally:
        # Condition predicates can corrupt live pose views (see
        # _refresh_kinematics); restore them before any further pose read.
        _refresh_kinematics(env)


def _evaluate_task_success(env) -> bool:
    task = getattr(env, "task", None)
    physics = getattr(env, "physics", None)
    checker = getattr(task, "should_terminate_episode", None)
    if callable(checker) and physics is not None:
        try:
            return bool(checker(physics))
        except (AttributeError, KeyError, LookupError, TypeError, ValueError):
            return False
    conditions = getattr(task, "conditions", None)
    is_met = getattr(conditions, "is_met", None)
    if callable(is_met) and physics is not None:
        try:
            return bool(is_met(physics))
        except (AttributeError, KeyError, LookupError, TypeError, ValueError):
            return False
    for name in ("is_success", "task_success", "success"):
        value = getattr(task, name, None)
        if value is not None and not callable(value):
            return bool(value)
    return False


def _task_signals(env, diagnostics: RolloutDiagnostics) -> tuple[float, float, str]:
    """Read upstream shaping signals with a geometric progress fallback."""
    progress = _signal(env, "get_task_progress")
    intention = _signal(env, "get_intention_score")
    # Upstream progress accessors evaluate the task conditions, which can
    # corrupt live pose views (see _refresh_kinematics).
    _refresh_kinematics(env)
    distance_progress = diagnostics.distance_progress()
    if distance_progress is not None and progress <= 0.0:
        return distance_progress, intention, "target_distance"
    return progress, intention, "upstream"


def _reported_episode_progress(episode: "JointEpisode") -> float:
    """Use authoritative completion for aggregate progress metrics."""
    if bool(episode.success):
        return 1.0
    diagnostics = episode.diagnostics if isinstance(episode.diagnostics, dict) else {}
    return max(
        float(diagnostics.get("final_progress") or 0.0),
        float(diagnostics.get("distance_progress") or 0.0),
    )


ASSIST_COMPONENTS = ("orientation", "approach", "skills", "latch")


def parse_assist_components(value: Any) -> frozenset[str]:
    """Normalize an assist-component selection.

    ``orientation`` is the expert grasp-orientation override, ``approach`` the
    xyz blend toward the live grasp keypoint, ``skills`` the scripted
    press/pour/pull/lift/place/insert motion, and ``latch`` the grasp latch and
    kinematic object attachment. ``"all"`` (the default) is the historical
    behaviour; ``"none"`` selects no component.
    """

    if value is None:
        return frozenset(ASSIST_COMPONENTS)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"", "all"}:
            return frozenset(ASSIST_COMPONENTS)
        if text == "none":
            return frozenset()
        names = [part.strip() for part in text.replace("+", ",").split(",") if part.strip()]
    else:
        names = [str(part).strip().lower() for part in value]
    if "all" in names:
        return frozenset(ASSIST_COMPONENTS)
    unknown = sorted(set(names) - set(ASSIST_COMPONENTS))
    if unknown:
        raise ValueError(
            f"unknown assist component(s) {unknown}; choose from {list(ASSIST_COMPONENTS)}, 'all' or 'none'"
        )
    return frozenset(names)


_ASSIST_DIAGNOSTIC_KEYS = (
    "pick_assist_steps", "grasp_assist_steps", "pull_assist_steps",
    "pour_assist_steps", "place_assist_steps", "insert_assist_steps",
    "lift_assist_steps", "press_assist_steps",
)


def _episode_assist_steps(episode: "JointEpisode") -> int:
    diagnostics = episode.diagnostics if isinstance(episode.diagnostics, dict) else {}
    return sum(int(diagnostics.get(key, 0) or 0) for key in _ASSIST_DIAGNOSTIC_KEYS)


def _task_pattern_dfa(base_dfa, vocabulary, expected_pattern, *, target_name=None, entities=()):
    """Bind task facts to world LCs; retained for existing online callers."""
    try:
        from ..constraint_compiler import bind_task_policy
    except ImportError:
        from constraint_compiler import bind_task_policy
    return bind_task_policy(base_dfa, vocabulary, {
        "entities": entities, "task_skill_sequence": tuple(expected_pattern),
        "task_target_entity": target_name,
    })


def _condiment_orientation_step(current_euler, max_angle):
    """Shortest rotation toward the expert grasp, including its Euler singularity."""
    return _orientation_step(current_euler, (-np.pi / 2, -np.pi / 2, np.pi / 2), max_angle)


def _orientation_step(current_euler, target_euler, max_angle):
    """Slerp one bounded rotation toward ``target_euler``.

    Returns the stepped Euler triple and the remaining rotation angle. Euler
    interpolation near ``pitch=±pi/2`` (used by the official flower insertion
    pose) is ill-conditioned, so the step is computed on quaternions and the
    singular case is converted explicitly.
    """
    current = euler_to_quaternion(*current_euler)
    target = euler_to_quaternion(*target_euler)
    dot = float(np.dot(current, target))
    if dot < 0:
        target = -target
        dot = -dot
    half_angle = float(np.arccos(np.clip(dot, -1., 1.)))
    angle = 2 * half_angle
    fraction = min(1., max_angle / max(angle, 1e-12))
    if half_angle < 1e-8:
        stepped = target
    else:
        stepped = (np.sin((1 - fraction) * half_angle) * current
                   + np.sin(fraction * half_angle) * target) / np.sin(half_angle)
    w, x, y, z = stepped
    pitch_term = 2 * (w * y - z * x)
    if abs(pitch_term) >= 1 - 1e-12:
        euler = np.array([2 * np.arctan2(x, w), np.copysign(np.pi / 2, pitch_term), 0.])
    else:
        euler = quaternion_to_euler(stepped)
    return euler, angle

def _live_task_entity(env: Any, attribute: str):
    """Return the upstream task entity referenced by a task attribute."""
    task = getattr(env, "task", None)
    name = getattr(task, attribute, None)
    entities = getattr(task, "entities", None)
    if name is None or not isinstance(entities, Mapping):
        return None
    return entities.get(name)


def _live_task_flower_stem_axis(env: Any, attribute: str, *, entity=None) -> np.ndarray | None:
    """Return the horizontal world direction from the grasp site to the stem end.

    VLABench bloom flowers annotate one grasp site next to the head and a
    ``weight`` sphere at the far end of the stem.  The official
    ``SkillLib.pick`` prior ``[pi, 0, -pi/2]`` assumes the stem lies along
    ``-y`` of the entity; the live axis generalizes that to the settled pose.
    """
    if entity is None:
        entity = _live_task_entity(env, attribute)
    physics = getattr(env, "physics", None)
    model = getattr(entity, "mjcf_model", None)
    if entity is None or physics is None or model is None:
        return None
    try:
        sites = [site for site in getattr(entity, "sites", ()) if physics.bind(site).group == 4]
        origin = np.asarray(
            physics.bind(sites[0]).xpos if sites else entity.get_xpos(physics),
            dtype=np.float64,
        ).reshape(3)
        weight = model.find("geom", "weight")
        if weight is not None:
            stem_end = np.asarray(physics.bind(weight).xpos, dtype=np.float64).reshape(3)
            axis = stem_end - origin
        else:
            quaternion = _quat_normalize(entity.get_xqaut(physics))
            axis = -_quat_rotate(quaternion, np.asarray([0.0, 1.0, 0.0]))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None
    axis = np.asarray(axis, dtype=np.float64).reshape(3)
    axis[2] = 0.0
    norm = float(np.linalg.norm(axis))
    if not np.isfinite(norm) or norm < 1e-3:
        return None
    return axis / norm


def _live_task_condiment_body(env: Any, attribute: str, *, entity=None) -> tuple[np.ndarray, float] | None:
    """Return the centre halfway up an upright condiment bottle and its radius.

    Condiment assets carry no grasp site, so ``get_grasped_keypoints`` falls
    back to the body origin, which for the shaker models sits about 1 cm above
    the counter: a horizontal grasp there drives the hand into the counter and
    the approach stalls a few centimetres short. Every condiment model does
    annotate ``bottom_site``/``top_site``; the midpoint keeps the hand clear
    of the counter and leaves room below the fingers for the pour. The radius
    comes from ``horizontal_radius_site`` (zero when the model has none).
    """
    if entity is None:
        entity = _live_task_entity(env, attribute)
    physics = getattr(env, "physics", None)
    model = getattr(entity, "mjcf_model", None)
    if physics is None or model is None:
        return None
    try:
        bottom = model.find("site", "bottom_site")
        top = model.find("site", "top_site")
        if bottom is None or top is None:
            return None
        bottom_pos = np.asarray(physics.bind(bottom).xpos, dtype=np.float64).reshape(3)
        top_pos = np.asarray(physics.bind(top).xpos, dtype=np.float64).reshape(3)
        radius_site = model.find("site", "horizontal_radius_site")
        radius = 0.0
        if radius_site is not None:
            origin = np.asarray(entity.get_xpos(physics), dtype=np.float64).reshape(3)
            radius_pos = np.asarray(physics.bind(radius_site).xpos, dtype=np.float64).reshape(3)
            radius = float(np.linalg.norm(radius_pos[:2] - origin[:2]))
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    if not np.isfinite(bottom_pos).all() or not np.isfinite(top_pos).all() or not np.isfinite(radius):
        return None
    # A bottle lying on its side keeps its origin; only an upright bottle has
    # a usable vertical extent.
    if top_pos[2] - bottom_pos[2] < 0.04:
        return None
    return 0.5 * (bottom_pos + top_pos), radius


def _condiment_approach_axis() -> np.ndarray:
    """Unit vector along which the fixed condiment grasp advances (world -x)."""
    return _quat_rotate(euler_to_quaternion(*CONDIMENT_GRASP_EULER), [0.0, 0.0, 1.0])


def _live_task_condiment_grasp_point(env: Any, attribute: str, *, entity=None) -> np.ndarray | None:
    """Return the fingertip target for a condiment bottle.

    Wide bottles (ketchup, 3 cm radius) cannot take the fingertips at their
    axis: the palm, 2.2 cm behind the fingertips, hits the near side first and
    shoves the bottle over. The point is therefore pulled back along the fixed
    approach axis by whatever the radius exceeds the finger reach, so the pads
    close on the near half of the body.
    """
    body = _live_task_condiment_body(env, attribute, entity=entity)
    if body is None:
        return None
    centre, radius = body
    if radius > FINGER_REACH_PAST_SURFACE:
        centre = centre - _condiment_approach_axis() * (radius - FINGER_REACH_PAST_SURFACE)
    return centre


def _live_task_condiment_stand_off_point(
    env: Any, attribute: str, clearance: float = 0.01
) -> np.ndarray | None:
    """Return the point on the approach line where the fingertips just clear the bottle.

    The prepare point can be left up to 8 cm early, and the condiment grasp
    approaches along the world x-axis with the fingers open along y: a
    diagonal final approach sweeps a finger pad into the bottle. Heading for
    this point first keeps every pad outside the bottle's footprint until the
    hand is lined up, whatever path the arm takes to get there.
    """
    body = _live_task_condiment_body(env, attribute)
    if body is None:
        return None
    centre, radius = body
    return centre - _condiment_approach_axis() * (radius + clearance)


def _live_task_flower_stem_end(env: Any, attribute: str) -> np.ndarray | None:
    """Return the world position of the flower's stem-end ``weight`` geom."""
    entity = _live_task_entity(env, attribute)
    physics = getattr(env, "physics", None)
    model = getattr(entity, "mjcf_model", None)
    if physics is None or model is None:
        return None
    try:
        weight = model.find("geom", "weight")
        if weight is None:
            return None
        value = np.asarray(physics.bind(weight).xpos, dtype=np.float64).reshape(3)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return value if np.isfinite(value).all() else None


def _robot_geom_ids(env: Any) -> frozenset[int]:
    """Return the MuJoCo geom ids that belong to the robot."""
    model = getattr(getattr(env, "robot", None), "mjcf_model", None)
    physics = getattr(env, "physics", None)
    if model is None or physics is None:
        return frozenset()
    ids = set()
    for geom in model.find_all("geom"):
        try:
            ids.add(int(physics.bind(geom).element_id))
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
    return frozenset(ids)


def _live_task_entity_penetration(env: Any, attribute: str, excluded_geom_ids=frozenset()) -> float:
    """Return the deepest penetration between the entity and other geoms.

    Contacts with the excluded geoms (normally the robot, whose finger pads
    legitimately squeeze the object) are ignored.
    """
    entity = _live_task_entity(env, attribute)
    physics = getattr(env, "physics", None)
    data = getattr(physics, "data", None)
    if entity is None or data is None:
        return 0.0
    try:
        own = {int(physics.bind(geom).element_id) for geom in getattr(entity, "geoms", ())}
        depth = 0.0
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            first, second = int(contact.geom1), int(contact.geom2)
            if (first in own) == (second in own):
                continue
            other = second if first in own else first
            if other in excluded_geom_ids:
                continue
            depth = max(depth, -float(contact.dist))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return 0.0
    return depth


def _live_task_entity_bounds(env: Any, attribute: str):
    """Return ``(origin, quaternion, lower, upper)`` of an entity's collision volume.

    The bounds are axis-aligned in world coordinates and cover every geom that
    can collide, so they describe what the entity physically occupies rather
    than where its origin or grasp sites are.
    """
    entity = _live_task_entity(env, attribute)
    physics = getattr(env, "physics", None)
    model = getattr(physics, "model", None)
    data = getattr(physics, "data", None)
    aabb = getattr(model, "geom_aabb", None)
    if entity is None or model is None or data is None or aabb is None:
        return None
    lower, upper = [], []
    try:
        # Upstream accessors hand out live views into MuJoCo's data; the
        # bounds are kept across steps, so copy.
        origin = np.array(entity.get_xpos(physics), dtype=np.float64).reshape(3)
        quaternion = np.array(entity.get_xqaut(physics), dtype=np.float64).reshape(4)
        for geom in getattr(entity, "geoms", ()):
            geom_id = int(physics.bind(geom).element_id)
            if not (model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]):
                continue
            centre = np.asarray(aabb[geom_id][:3], dtype=np.float64)
            half = np.asarray(aabb[geom_id][3:], dtype=np.float64)
            rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
            position = np.asarray(data.geom_xpos[geom_id], dtype=np.float64).reshape(3)
            world_centre = position + rotation @ centre
            world_half = np.abs(rotation) @ half
            lower.append(world_centre - world_half)
            upper.append(world_centre + world_half)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None
    if not lower:
        return None
    lower = np.min(np.asarray(lower), axis=0)
    upper = np.max(np.asarray(upper), axis=0)
    if not (np.isfinite(origin).all() and np.isfinite(lower).all() and np.isfinite(upper).all()):
        return None
    return origin, quaternion, lower, upper


def _carry_reseat_pose(
    env: Any, attribute: str, ee_world: np.ndarray, rest_bounds, *, force: bool = False
) -> dict[str, Any] | None:
    """Return a hanging carry pose for an entity that cannot be carried as latched.

    A tall figure whose head is wider than the gripper opening is pushed over
    by the top-down approach; the fingers then close on nothing and the
    attachment latches the toppled figure lying on the table 20 cm below the
    hand. Carrying it that way lowers a horizontal 24 cm figure into a 17 cm
    box and the walls kick the box away. When the grasp keypoint is nowhere
    near the fingertips (or ``force`` is set because the object does not fit
    its container as held) the object is instead carried in its resting
    orientation, horizontally centred under the hand with its top just below
    the fingertips. ``min_ee_z`` is the hand height at which the re-seated
    object clears its former support, so the switch happens in free air.
    """
    if rest_bounds is None:
        return None
    if not force:
        keypoint = _live_task_grasp_keypoint(env, attribute, ee_world)
        if keypoint is None:
            return None
        if float(np.linalg.norm(keypoint - np.asarray(ee_world, dtype=np.float64))) <= CARRY_RESEAT_DISTANCE:
            return None
    origin, quaternion, lower, upper = rest_bounds
    centre = 0.5 * (lower + upper)
    offset = np.asarray(
        [origin[0] - centre[0], origin[1] - centre[1], -(CARRY_CLEARANCE + (upper[2] - origin[2]))],
        dtype=np.float64,
    )
    height = float(upper[2] - lower[2])
    return {
        "offset": offset,
        "quaternion": np.asarray(quaternion, dtype=np.float64).copy(),
        "height": height,
        "min_ee_z": float(lower[2] + 0.05 + height + CARRY_CLEARANCE),
    }


def _carried_entity_fits_container(
    env: Any, entity_attribute: str, container_attribute: str, point: np.ndarray
) -> bool:
    """Whether the entity's horizontal extent at ``point`` stays inside a box container.

    Flat containers (plates, mats) accept anything resting on them; box
    containers are bounded by their key sites, and lowering a wider object
    into them drives it through the walls.
    """
    bounds = _live_task_entity_bounds(env, entity_attribute)
    container = _live_task_entity(env, container_attribute)
    physics = getattr(env, "physics", None)
    key_sites = getattr(container, "key_sites", None)
    if bounds is None or physics is None or not callable(key_sites):
        return True
    if getattr(container, "z_threshold", None) is not None:
        return True
    try:
        sites = np.asarray(
            [physics.bind(site).xpos for site in key_sites(physics)], dtype=np.float64
        ).reshape(-1, 3)
    except (AttributeError, KeyError, TypeError, ValueError):
        return True
    if len(sites) < 2:
        return True
    origin, _, lower, upper = bounds
    target = np.asarray(point, dtype=np.float64).reshape(3)
    margin = 0.01
    box_lower = sites.min(axis=0)[:2] - margin
    box_upper = sites.max(axis=0)[:2] + margin
    return bool(
        np.all(target[:2] + (lower - origin)[:2] >= box_lower)
        and np.all(target[:2] + (upper - origin)[:2] <= box_upper)
    )


def _flower_grasp_euler(stem_axis: np.ndarray | None) -> np.ndarray:
    """Top-down grasp whose gripper x-axis follows the stem.

    ``InsertFlowerTask`` lifts with the fixed pose ``[-pi/2, pi/2, 0]``, which
    maps the gripper x-axis to world ``-z``.  Aligning that axis with the stem
    at grasp time therefore makes the stem hang downward for insertion, exactly
    as the official prior ``[pi, 0, -pi/2]`` does for a stem along ``-y``.
    """
    if stem_axis is None:
        yaw = -np.pi / 2
    else:
        yaw = float(np.arctan2(stem_axis[1], stem_axis[0]))
    return np.asarray([np.pi, 0.0, yaw], dtype=np.float64)


def _quat_rotate(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Rotate a vector by a wxyz quaternion."""
    w, x, y, z = _quat_normalize(quaternion)
    q_vec = np.asarray([x, y, z], dtype=np.float64)
    v = np.asarray(vector, dtype=np.float64).reshape(3)
    return v + 2.0 * np.cross(q_vec, np.cross(q_vec, v) + w * v)


def _live_task_container_top(env: Any, attribute: str) -> float | None:
    """Return the top height of the container's upstream containment box."""
    entity = _live_task_entity(env, attribute)
    physics = getattr(env, "physics", None)
    key_sites = getattr(entity, "key_sites", None)
    if physics is None or not callable(key_sites):
        return None
    try:
        heights = [float(physics.bind(site).xpos[2]) for site in key_sites(physics)]
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    heights = [value for value in heights if np.isfinite(value)]
    return max(heights) if heights else None


def _gripper_finger_positions(env: Any) -> np.ndarray | None:
    """Return the physical finger joint positions when the robot exposes them."""
    robot = getattr(env, "robot", None)
    physics = getattr(env, "physics", None)
    model = getattr(robot, "mjcf_model", None)
    if physics is None or model is None:
        return None
    try:
        joints = [model.find("joint", name) for name in ("finger_joint1", "finger_joint2")]
        if any(joint is None for joint in joints):
            return None
        values = np.asarray(
            [float(np.asarray(physics.bind(joint).qpos).reshape(-1)[0]) for joint in joints],
            dtype=np.float64,
        )
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None
    return values if np.isfinite(values).all() else None


def _live_task_entity_position(env: Any, attribute: str) -> np.ndarray | None:
    """Return an upstream task entity origin in world coordinates."""
    task = getattr(env, "task", None)
    name = getattr(task, attribute, None)
    entities = getattr(task, "entities", None)
    if name is None or not isinstance(entities, Mapping):
        return None
    entity = entities.get(name)
    getter = getattr(entity, "get_xpos", None)
    physics = getattr(env, "physics", None)
    if not callable(getter) or physics is None:
        return None
    try:
        # Copy: the upstream accessor returns a live view of data.xpos.
        value = np.array(getter(physics), dtype=np.float64).reshape(3)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return value if np.isfinite(value).all() else None


def _live_task_grasp_keypoint(
    env: Any,
    attribute: str,
    reference_world: np.ndarray | None = None,
    *,
    keypoint_index: int | None = None,
) -> np.ndarray | None:
    """Return a live grasp keypoint, optionally using the official index."""
    task = getattr(env, "task", None)
    name = getattr(task, attribute, None)
    entities = getattr(task, "entities", None)
    entity = entities.get(name) if isinstance(entities, Mapping) else None
    getter = getattr(entity, "get_grasped_keypoints", None)
    physics = getattr(env, "physics", None)
    if not callable(getter) or physics is None:
        return None
    try:
        points = np.asarray(getter(physics), dtype=np.float64).reshape(-1, 3)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        return None
    if keypoint_index is not None and 0 <= int(keypoint_index) < len(points):
        return points[int(keypoint_index)]
    if reference_world is None:
        return points[0]
    reference = np.asarray(reference_world, dtype=np.float64).reshape(3)
    if not np.isfinite(reference).all():
        return points[0]
    return points[int(np.argmin(np.linalg.norm(points - reference, axis=1)))]


def _live_task_entity_place_point(env: Any, attribute: str) -> np.ndarray | None:
    """Return the official upstream place point in world coordinates."""
    task = getattr(env, "task", None)
    name = getattr(task, attribute, None)
    entities = getattr(task, "entities", None)
    entity = entities.get(name) if isinstance(entities, Mapping) else None
    getter = getattr(entity, "get_place_point", None)
    physics = getattr(env, "physics", None)
    if not callable(getter) or physics is None:
        return None
    try:
        points = getter(physics) or []
        if not points:
            return None
        value = np.asarray(points[-1], dtype=np.float64).reshape(3)
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return value if np.isfinite(value).all() else None


def _live_task_container_interior_point(env: Any, attribute: str) -> np.ndarray | None:
    """Find a live point accepted by the upstream container predicate."""
    task = getattr(env, "task", None)
    name = getattr(task, attribute, None)
    entities = getattr(task, "entities", None)
    container = entities.get(name) if isinstance(entities, Mapping) else None
    physics = getattr(env, "physics", None)
    contain = getattr(container, "contain", None)
    base = _live_task_entity_place_point(env, attribute)
    if not callable(contain) or physics is None or base is None:
        return None
    offsets = [(dx, dy, dz) for dx in np.linspace(-0.20, 0.20, 5) for dy in np.linspace(-0.20, 0.20, 5) for dz in np.linspace(-0.80, 0.20, 21)]
    # Search nearest to the official waypoint first. Lexicographic iteration
    # starts 80 cm below it and can command a deep, colliding placement even
    # when a safe point just inside the opening satisfies the predicate.
    offsets.sort(key=lambda xyz: sum(float(value) ** 2 for value in xyz))
    for dx, dy, dz in offsets:
        candidate = base + np.asarray([dx, dy, dz], dtype=np.float64)
        try:
            if bool(contain(candidate, physics)):
                return candidate
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
    return None


def _live_task_pour_quaternion(env: Any, attribute: str) -> np.ndarray | None:
    """Return an orientation that satisfies the upstream pour site predicate."""
    task = getattr(env, "task", None)
    name = getattr(task, attribute, None)
    entities = getattr(task, "entities", None)
    entity = entities.get(name) if isinstance(entities, Mapping) else None
    physics = getattr(env, "physics", None)
    setter = getattr(entity, "set_pose", None)
    if physics is None or not callable(setter):
        return None
    try:
        position = np.asarray(entity.get_xpos(physics), dtype=np.float64).reshape(3)
        current = np.asarray(entity.get_xqaut(physics), dtype=np.float64).reshape(4)
        top = entity.mjcf_model.worldbody.find("site", "top_site")
        bottom = entity.mjcf_model.worldbody.find("site", "bottom_site")
        if top is None or bottom is None:
            return None
        candidates = (
            (-np.pi / 2, -np.pi / 2, np.pi / 2),
            (-np.pi / 2, np.pi / 2, 0.0),
            (np.pi / 2, -np.pi / 2, np.pi / 2),
            (np.pi / 2, np.pi / 2, 0.0),
            (0.0, np.pi, 0.0),
            (0.0, -np.pi, 0.0),
        )
        for euler in candidates:
            quat = euler_to_quaternion(*euler)
            setter(physics, position, quat)
            forward = getattr(physics, "forward", None)
            if callable(forward):
                forward()
            if float(physics.bind(bottom).xpos[-1] - physics.bind(top).xpos[-1]) > 0.0:
                return np.asarray(quat, dtype=np.float64)
        setter(physics, position, current)
        if callable(getattr(physics, "forward", None)):
            physics.forward()
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    return None

def _set_live_task_entity_pose(env: Any, attribute: str, position: np.ndarray, quaternion: np.ndarray | None = None) -> bool:
    """Set an upstream free entity pose after a sustained physical grasp."""
    if getattr(env,"_research_unassisted",False):
        return False
    task = getattr(env, "task", None)
    name = getattr(task, attribute, None)
    entities = getattr(task, "entities", None)
    physics = getattr(env, "physics", None)
    entity = entities.get(name) if isinstance(entities, Mapping) else None
    setter = getattr(entity, "set_pose", None)
    if not callable(setter) or physics is None:
        return False
    try:
        pos = np.asarray(position, dtype=np.float64).reshape(3)
        if quaternion is None:
            quaternion = np.asarray(entity.get_xqaut(physics), dtype=np.float64).reshape(4)
        quat = np.asarray(quaternion, dtype=np.float64).reshape(4)
        if not np.isfinite(pos).all() or not np.isfinite(quat).all():
            return False
        setter(physics, pos, quat)
        # Composer's set_pose only rewrites the free-joint configuration. A
        # kinematically carried object must also stay put between teleports:
        # its velocity is reset and its weight is cancelled, otherwise a
        # slipped object free-falls for a whole control step and the next
        # re-attachment slams it back into the closed fingers or a container
        # wall until MuJoCo reports an unstable QACC.
        _zero_free_joint_velocity(entity, physics)
        _set_entity_gravity_compensation(entity, physics, True)
        forward = getattr(physics, "forward", None)
        if callable(forward):
            forward()
        return True
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def _release_live_task_entity(env: Any, attribute: str) -> bool:
    """Return a kinematically carried entity to ordinary gravity."""
    entity = _live_task_entity(env, attribute)
    physics = getattr(env, "physics", None)
    if entity is None or physics is None:
        return False
    return _set_entity_gravity_compensation(entity, physics, False)


def _set_entity_gravity_compensation(entity: Any, physics: Any, enabled: bool) -> bool:
    """Cancel (or restore) gravity on every body of a free entity.

    ``body_gravcomp`` cannot be enabled at runtime because MuJoCo skips the
    pass when the compiled ``ngravcomp`` is zero, so the weight of each body
    is cancelled with an applied Cartesian force instead.
    """
    model = getattr(entity, "mjcf_model", None)
    mj_model = getattr(physics, "model", None)
    forces = getattr(getattr(physics, "data", None), "xfrc_applied", None)
    masses = getattr(mj_model, "body_mass", None)
    gravity = getattr(getattr(mj_model, "opt", None), "gravity", None)
    if model is None or forces is None or masses is None or gravity is None:
        return False
    try:
        bodies = [model.worldbody, *model.find_all("body")]
        ids = [int(physics.bind(body).element_id) for body in bodies]
        gravity = np.asarray(gravity, dtype=np.float64).reshape(3)
        for body_id in ids:
            forces[body_id, :] = 0.0
            if enabled:
                forces[body_id, :3] = -float(masses[body_id]) * gravity
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return False
    return True


def _zero_free_joint_velocity(entity: Any, physics: Any) -> None:
    """Bring a kinematically driven free entity to rest."""
    try:
        from dm_control import mjcf
    except ImportError:  # pragma: no cover - synthetic test environments
        return
    model = getattr(entity, "mjcf_model", None)
    if model is None:
        return
    try:
        joint = mjcf.get_frame_freejoint(model)
        if joint is None:
            return
        physics.bind(joint).qvel[:] = 0.0
    except (AttributeError, KeyError, TypeError, ValueError):
        return


def _mark_task_target_grasped(task: Any) -> bool:
    """Persist a confirmed grasp in VLABench primitive progress state."""

    target_name = getattr(task, "target_entity", None)
    progress = getattr(task, "target_is_grasped", None)
    if isinstance(progress, Mapping):
        if isinstance(target_name, (list, tuple, set)):
            changed = False
            for name in target_name:
                if name in progress and not progress[name]:
                    progress[name] = True
                    changed = True
            return changed
        if target_name in progress and not progress[target_name]:
            progress[target_name] = True
            return True
    return False


def _quat_normalize(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64).reshape(4)
    norm = np.linalg.norm(value)
    if norm <= 1e-12 or not np.isfinite(norm):
        raise ValueError("invalid quaternion")
    return value / norm


def _quat_multiply(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Hamilton product of two wxyz quaternions.

    Attachments compose ``ee * (ee^-1 * object)``; a sign error in the y
    component previously turned that identity into a large rotation, so
    every re-attachment teleport drove the object into the fingers or table.
    """
    w1, x1, y1, z1 = _quat_normalize(first)
    w2, x2, y2, z2 = _quat_normalize(second)
    return np.asarray(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dtype=np.float64,
    )


def _quat_conjugate(value: np.ndarray) -> np.ndarray:
    value = _quat_normalize(value)
    return np.asarray((value[0], -value[1], -value[2], -value[3]), dtype=np.float64)


def _blend_pick_target(action, current, target_robot, blend: float) -> np.ndarray:
    """Blend only the Cartesian pick target toward a live task target."""
    value = np.asarray(action, dtype=np.float64).reshape(-1).copy()
    state = np.asarray(current, dtype=np.float64).reshape(-1)
    target = np.asarray(target_robot, dtype=np.float64).reshape(-1)
    if value.shape != (7,) or state.size < 6 or target.shape != (3,):
        raise ValueError("pick target blending requires a 7D action, 6D state, and 3D target")
    if not np.isfinite(value).all() or not np.isfinite(state[:6]).all() or not np.isfinite(target).all():
        raise ValueError("pick target blending requires finite action, state, and target")
    ratio = float(np.clip(blend, 0.0, 1.0))
    value[:3] = (1.0 - ratio) * value[:3] + ratio * target
    return value


def _blend_skill_action(action, expert_action, alpha: float) -> np.ndarray:
    """Blend 7D policy action toward expert action with curriculum factor alpha."""
    p_act = np.asarray(action, dtype=np.float64).reshape(-1).copy()
    e_act = np.asarray(expert_action, dtype=np.float64).reshape(-1)
    if p_act.shape != (7,) or e_act.shape != (7,):
        raise ValueError("action blending requires 7D policy and expert actions")
    ratio = float(np.clip(alpha, 0.0, 1.0))
    p_act[:3] = (1.0 - ratio) * p_act[:3] + ratio * e_act[:3]
    diff = np.remainder(e_act[3:6] - p_act[3:6] + np.pi, 2 * np.pi) - np.pi
    p_act[3:6] = p_act[3:6] + ratio * diff
    if ratio >= 0.5:
        p_act[6] = e_act[6]
    return p_act


def _controller_inputs(
    observations,
    task_index: int,
    device,
    camera_views: int = 3,
    plan_context=None,
    robot_frame=None,
    selected_camera_indices=None,
):
    history = list(observations)[-2:]
    if len(history) == 1:
        history.insert(0, history[0])
    image_history, state_history = [], []
    for observation in history:
        rgb = np.asarray(observation["rgb"])
        rgb = rgb[:camera_views] if selected_camera_indices is None else rgb[list(selected_camera_indices)]
        image_history.append(image_tensor(rgb, channels_last=True))
        state = _observation_state(observation)
        if robot_frame is not None:
            state = world_to_robot_ee_state(state, robot_frame)
        state_history.append(torch.as_tensor(state, dtype=torch.float32))
    return (
        torch.stack(image_history).unsqueeze(0).to(device),
        torch.stack(state_history).unsqueeze(0).to(device),
        torch.tensor([task_index], dtype=torch.long, device=device),
        torch.tensor([plan_context or (0, 0, 0)], dtype=torch.long, device=device),
    )


class VLABenchHierarchicalReinforcementProgram(ReinforcementProgram):
    """DomiKnowS planner REINFORCE plus continuous controller PPO."""

    def __init__(
        self,
        runtime,
        planner,
        controller,
        *,
        planner_optimizer,
        controller_optimizer,
        env_factory: Callable[..., Any],
        controller_task_instructions: Mapping[int, str] | None = None,
        controller_camera_names: Sequence[str] | None = None,
        controller_camera_keys: Sequence[str] | None = None,
        supervised_examples: Sequence[Any] = (),
        controller_anchor_loader: Iterable[Mapping[str, torch.Tensor]] | None = None,
        device="cpu",
        num_samples: int = 4,
        execute_horizon: int = 4,
        max_steps: int = 400,
        supervised_weight: float = 0.1,
        controller_bc_weight: float = 0.05,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        ppo_clip: float = 0.2,
        ppo_epochs: int = 4,
        ppo_max_log_ratio: float = 2.0,
        ppo_target_action_log_ratio: float = 0.03,
        ppo_backtrack_factor: float = 0.5,
        ppo_min_learning_rate: float = 1e-7,
        max_controller_loss: float = 50.0,
        value_weight: float = 0.5,
        entropy_weight: float = 0.01,
        feasibility_weight: float = 0.15,
        dagger_weight: float = 0.20,
        max_position_step: float = 0.02,
        max_rotation_step: float = 0.10,
        pick_approach_blend: float = 0.5,
        pick_grasp_distance: float = 0.30,
        ik_tolerance: float = 1e-3,
        ik_max_steps: int = 200,
        max_consecutive_ik_rejections: int = 3,
        simulator_init_retries: int = 3,
        execution_assistance: str = "train-only",
        assistance_curriculum: str = "linear",
        assistance_start: float = 1.0,
        assistance_end: float = 0.0,
        assist_components: Any = "all",
        shadow_dagger: bool = False,
        handover_distance: float | None = None,
        hindsight_relabel: bool = False,
        learning_progress: bool = False,
        progress_callback: Callable[[str], None] | None = None,
    ):
        poi = attach_planner_sensors(runtime, planner, device=device)
        super().__init__(
            runtime.generation_graph,
            targets=[runtime.generation_bundle.generated_token],
            num_samples=num_samples,
            estimator="reinforce",
            poi=poi,
            device=device,
        )
        self.shadow_dagger = bool(shadow_dagger)
        self.handover_distance = float(handover_distance) if handover_distance is not None else None
        self.hindsight_relabel = bool(hindsight_relabel)
        self.learning_progress = bool(learning_progress)
        self.awr_replay_buffer = []
        self.runtime = runtime
        self.planner_head = planner
        self.controller = controller
        self.planner_optimizer = planner_optimizer
        self.controller_optimizer = controller_optimizer
        self.env_factory = env_factory
        self.controller_task_instructions = dict(controller_task_instructions or {})
        self.controller_camera_names = tuple(controller_camera_names) if controller_camera_names else None
        self.controller_camera_keys = tuple(controller_camera_keys or DEFAULT_CONTROLLER_CAMERA_KEYS)
        self.supervised_examples = tuple(supervised_examples)
        self.controller_anchor_loader = controller_anchor_loader
        self.device_name = torch.device(device)
        self.execute_horizon = int(execute_horizon)
        self.max_steps = int(max_steps)
        self.supervised_weight = float(supervised_weight)
        self.controller_bc_weight = float(controller_bc_weight)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.ppo_clip = float(ppo_clip)
        self.ppo_epochs = int(ppo_epochs)
        self.ppo_max_log_ratio = float(ppo_max_log_ratio)
        self.ppo_target_action_log_ratio = float(ppo_target_action_log_ratio)
        self.ppo_backtrack_factor = float(ppo_backtrack_factor)
        self.ppo_min_learning_rate = float(ppo_min_learning_rate)
        self.max_controller_loss = float(max_controller_loss)
        self.value_weight = float(value_weight)
        self.entropy_weight = float(entropy_weight)
        self.feasibility_weight = float(feasibility_weight)
        self.dagger_weight = float(dagger_weight)
        if not np.isfinite(self.dagger_weight) or self.dagger_weight < 0:
            raise ValueError("DAgger weight must be finite and non-negative")
        self.max_position_step = float(max_position_step)
        self.max_rotation_step = float(max_rotation_step)
        self.pick_approach_blend = float(pick_approach_blend)
        self.pick_grasp_distance = float(pick_grasp_distance)
        if not np.isfinite(self.pick_approach_blend) or not 0.0 <= self.pick_approach_blend <= 1.0:
            raise ValueError("pick approach blend must be finite and within [0, 1]")
        if not np.isfinite(self.pick_grasp_distance) or self.pick_grasp_distance <= 0:
            raise ValueError("pick grasp distance must be finite and positive")
        self.ik_tolerance = float(ik_tolerance)
        self.ik_max_steps = int(ik_max_steps)
        if not np.isfinite(self.ppo_max_log_ratio) or self.ppo_max_log_ratio <= 0:
            raise ValueError("PPO max log ratio must be finite and positive")
        if (
            not np.isfinite(self.ppo_target_action_log_ratio)
            or self.ppo_target_action_log_ratio <= 0
        ):
            raise ValueError("PPO target approximate KL must be finite and positive")
        if not np.isfinite(self.ppo_backtrack_factor) or not 0.0 < self.ppo_backtrack_factor < 1.0:
            raise ValueError("PPO backtrack factor must be finite and within (0, 1)")
        if not np.isfinite(self.ppo_min_learning_rate) or self.ppo_min_learning_rate <= 0:
            raise ValueError("PPO minimum learning rate must be finite and positive")
        if not np.isfinite(self.max_controller_loss) or self.max_controller_loss <= 0:
            raise ValueError("maximum controller loss must be finite and positive")
        if self.max_position_step <= 0 or self.max_rotation_step <= 0:
            raise ValueError("controller execution step limits must be positive")
        if not np.isfinite(self.ik_tolerance) or self.ik_tolerance <= 0:
            raise ValueError("IK tolerance must be finite and positive")
        if self.ik_max_steps <= 0:
            raise ValueError("IK max steps must be positive")
        self.max_consecutive_ik_rejections = int(max_consecutive_ik_rejections)
        if self.max_consecutive_ik_rejections <= 0:
            raise ValueError("maximum consecutive IK rejections must be positive")
        self.simulator_init_retries = max(1, int(simulator_init_retries))
        if execution_assistance not in {"off", "train-only", "on"}:
            raise ValueError("execution assistance must be 'off', 'train-only', or 'on'")
        self.execution_assistance = execution_assistance
        self._execution_assistance_override: bool | None = None
        if assistance_curriculum not in {"none", "linear", "cosine"}:
            raise ValueError("assistance curriculum must be 'none', 'linear', or 'cosine'")
        self.assistance_curriculum = assistance_curriculum
        self.assistance_start = float(assistance_start)
        self.assistance_end = float(assistance_end)
        self.assist_components = parse_assist_components(assist_components)
        self._assist_components_override: frozenset[str] | None = None
        self.curriculum_progress = 0.0
        self.progress_callback = progress_callback
        self.last_controller_update: dict[str, Any] = {}

    def set_curriculum_progress(self, progress: float) -> None:
        self.curriculum_progress = max(0.0, min(1.0, float(progress)))

    def compute_assistance_factor(self) -> float:
        if self._execution_assistance_override is not None:
            return 1.0 if self._execution_assistance_override else 0.0
        if self.execution_assistance == "off":
            return 0.0
        if self.assistance_curriculum == "none":
            return self.assistance_start
        p = max(0.0, min(1.0, float(self.curriculum_progress)))
        if self.assistance_curriculum == "linear":
            return self.assistance_start + p * (self.assistance_end - self.assistance_start)
        elif self.assistance_curriculum == "cosine":
            import math
            cos_factor = 0.5 * (1.0 + math.cos(math.pi * p))
            return self.assistance_end + cos_factor * (self.assistance_start - self.assistance_end)
        return self.assistance_start

    def _report_progress(self, message: str) -> None:
        if self.progress_callback is not None:
            self.progress_callback(message)

    def _dfa_for_entities(self, entities, *, instruction="", task=None, task_context=None) -> Any:
        # Semantic policies depend on identities and task facts, not just the
        # number of pointers. Binding is cheap and cannot reuse a stale scene.
        policy = bind_vlabench_contextual_dfa(
            self.runtime.dfa, self.runtime.vocabulary,
            {**(task_context or {}), "entities": entities, "instruction": instruction, "task": task},
        )
        return policy

    def _sample_planner_candidate(self, *, replay_available, **kwargs):
        # Replay records reconstruct the differentiable policy later. Keeping
        # collection graphs here wastes memory and prevents inference KV caches.
        with torch.set_grad_enabled(torch.is_grad_enabled() and not replay_available):
            return self.planner_head.sample_with_logprob(**kwargs)

    def _sampling_dfa_for_entities(self, entities, *, instruction="", task=None, task_context=None,
                                   expected_pattern=None, target_name=None):
        policy = self._dfa_for_entities(entities, instruction=instruction, task=task, task_context=task_context)
        if not getattr(self, "planner_dfa_enabled", True):
            return policy
        if expected_pattern is not None:
            policy = _task_pattern_dfa(policy, self.runtime.vocabulary, expected_pattern,
                                       target_name=target_name, entities=entities)
        return ProductiveDFA(policy)

    def _plan_rejection_reason(self, plan, entities, *, dfa=None) -> str | None:
        return assess_candidate(self.runtime, dfa, plan, entities,
                                constrained=getattr(self, "planner_dfa_enabled", True)).reason

    def _valid_plan(self, plan, entities, *, dfa=None) -> bool:
        return self._plan_rejection_reason(plan, entities, dfa=dfa) is None

    def collect_episode(self, descriptor: Mapping[str, Any], *, diagnostic=None) -> JointEpisode:
        from ..research.config import default_perception_options
        if default_perception_options():descriptor={**descriptor,"research_matched":True}
        from ..research.runtime import config_for,reconcile,admit_with_refresh,admission,geometry_admission,record_measured_completion
        from ..research.sensors import attach_sensor_adapter
        research_config=config_for(descriptor,self.runtime.world_bundle)
        measured_execution=research_config.enabled or descriptor.get("research_matched",False)
        descriptor={**descriptor,"research_config":research_config.as_dict()}
        research_context=descriptor
        revision_dispatch = descriptor.get("rule_revision") is not None and not measured_execution
        dispatched_operation = None
        research_decisions=[]
        dispatch, recovery = agents.rollout_guard("vlabench")
        research_started=time.monotonic()
        phase_timings = Counter()
        base_assistance_enabled = (
            self._execution_assistance_override
            if self._execution_assistance_override is not None
            else self.execution_assistance in {"train-only", "on"}
        )
        if measured_execution:
            base_assistance_enabled=False
        base_alpha = self.compute_assistance_factor()
        if self.shadow_dagger:
            base_alpha = 0.0
            base_assistance_enabled = True
        if measured_execution:
            base_assistance_enabled=False
        
        assist_components = (
            self._assist_components_override
            if self._assist_components_override is not None
            else self.assist_components
        )
        
        handover_active = self.handover_distance is not None and not measured_execution
        
        def _get_active_assistance():
            curr_alpha = 1.0 if handover_active else base_alpha
            curr_enabled = True if handover_active else base_assistance_enabled
            return (
                curr_alpha,
                curr_enabled and "orientation" in assist_components,
                curr_enabled and "approach" in assist_components,
                curr_enabled and "skills" in assist_components,
                curr_enabled and "latch" in assist_components and curr_alpha >= 0.5 and (self._execution_assistance_override is True or random.random() < curr_alpha)
            )
            
        alpha, assist_orientation, assist_approach, assist_skills, latch_assistance_enabled = _get_active_assistance()
        assistance_enabled = True if handover_active else base_assistance_enabled
        kwargs = dict(descriptor.get("env_kwargs", {}))
        if descriptor.get("task") is not None:
            kwargs.setdefault("task", descriptor["task"])
        env = None
        timestep = None
        for attempt in range(self.simulator_init_retries):
            try:
                env = self.env_factory(**kwargs)
                # Randomized layouts occasionally spawn intersecting meshes.
                # That instability only surfaces while composer settles the
                # scene during reset, so treat it like a construction failure
                # and draw a fresh layout instead of returning an invalid,
                # zero-step episode.
                timestep = env.reset()
                break
            except Exception as exc:
                if not _recoverable_simulator_error(exc):
                    raise
                close = getattr(env, "close", None)
                if callable(close):
                    close()
                env = None
                self._report_progress(
                    f"VLABench simulator initialization failed for task={descriptor.get('task', 'unknown')} "
                    f"attempt={attempt + 1}/{self.simulator_init_retries}: {type(exc).__name__}"
                )
        if env is None:
            return JointEpisode([], [], 0.0, False, False, 0, [],
                                termination_reason="simulator_initialization_failed", diagnostics={})
        planner_logprobs: list[torch.Tensor | PlannerReplayDecision] = []
        planner_transition_indices: list[int | None] = []
        transitions: list[ControllerTransition] = []
        valid, success, steps = True, False, 0
        operation_cursor = 0
        consecutive_ik_rejections = 0
        ik_failures = ik_recoveries = 0
        ik_truncated = False
        termination_reason = "max_steps"
        previous_progress = previous_intention = 0.0
        last_progress_report = time.monotonic()
        from domiknows.embodiedAgent.control_learning import ProgressWindow
        import os
        from domiknows.embodiedAgent.control_learning import GraspFeedback
        feedback = GraspFeedback()
        deterministic_control = getattr(self, "_deterministic_control", False)
        motion_window = ProgressWindow(previous=os.getenv("STUDIO_RECOVERY_BASELINE") == "1")
        diagnostics = RolloutDiagnostics(closed_bit=True)
        cameras = None
        pick_assist_steps = grasp_assist_steps = pull_assist_steps = pour_assist_steps = 0
        place_assist_steps = insert_assist_steps = lift_assist_steps = 0
        press_assist_steps = 0
        orientation_label_steps = 0
        pick_grasp_latched = False
        pick_grasp_qpos = None
        pick_best_distance = None
        operation_boundaries = []
        pick_stalled_steps = 0
        grasp_close_steps = 0
        condiment_prepare_reached = False
        condiment_grasp_pose = None
        condiment_grasp_qpos = None
        condiment_attachment_offset = None
        condiment_attachment_quaternion = None
        condiment_object_lift_start = None
        condiment_pour_phase = -1
        condiment_lift_target_world = None
        condiment_container_target_world = None
        condiment_first_lift_trace = False
        grasp_contact_streak = 0
        place_operation_cursor = None
        place_attachment_offset = None
        place_attachment_quaternion = None
        place_reference_point = None
        place_release_forced = False
        place_release_pose = None
        place_reseat_attempted = False
        pick_rest_bounds = None
        carry_reseat = None
        plan_places_target = False
        insert_attachment_offset = None
        insert_attachment_quaternion = None
        insert_operation_cursor = None
        insert_phase = 0
        insert_lift_target_world = None
        robot_geom_ids = None
        # Attachments are latched only once the physical fingers stop moving;
        # an offset captured mid-closure leaves the fingers closing into the
        # teleported object and kicking it away every step.
        previous_finger_positions = None
        milestone_grasped = False
        milestone_lifted = False
        milestone_container_approach = False
        initial_entity_pos = None
        gripper_settled = True
        lift_operation_cursor = None
        lift_start_world = None
        lift_progress = 0.0
        lift_attachment_offset = None
        lift_attachment_quaternion = None
        press_operation_cursor = None
        press_phase = 0
        # VLABench's generic SkillLib.pull moves 30 cm in -world-Y while
        # holding the already-grasped object. Keep explicit state so the
        # learned action cannot turn that bounded pull into unbounded drift,
        # and keep the simulator object attached during the pull.
        pull_operation_cursor = None
        pull_start_world = None
        pull_progress = 0.0
        pull_attachment_offset = None
        pull_attachment_quaternion = None

        try:
            reset_reward_tracking(env)
            _refresh_kinematics(env)
            if diagnostic is not None:
                diagnostic.begin(env)
            observation = env.get_observation(require_pcd=False) if hasattr(env, "get_observation") else timestep.observation
            if measured_execution:
                env._research_unassisted=True
                research_context={**descriptor,"instruction":descriptor.get("instruction") or env.task.get_instruction()}
                attach_sensor_adapter(env,research_context)
                research_context=reconcile(env,research_context,step=0,changed=("reset",),observation=observation)
            # The official control dataset stores absolute EE poses relative to
            # the robot base. Keep policy inputs/outputs in that learned frame
            # and cross into simulator world coordinates only at the IK edge.
            controller_robot_frame = robot_frame_position(env)
            self._report_progress(
                f"VLABench controller frame=v{CONTROLLER_FRAME_VERSION} "
                f"robot_base_world={controller_robot_frame.tolist()}"
            )
            observations = [observation]
            selected_camera_names, camera_source = resolve_controller_camera_names(
                env,
                observation,
                dataset_keys=self.controller_camera_keys,
                requested=self.controller_camera_names,
            )
            selected_cameras = camera_indices(env, observation, selected_camera_names)
            cameras = camera_report(
                env,
                observation,
                indices=selected_cameras,
                dataset_keys=self.controller_camera_keys,
            )
            cameras["mapping_source"] = camera_source
            self._report_progress("VLABench controller cameras=" + json.dumps(cameras))
            diagnostics.observe(env, _observation_state(observation))
            geometric_progress_available = diagnostics.distance_progress() is not None
            previous_progress, previous_intention, progress_source = _task_signals(env, diagnostics)
            initial_progress, initial_intention = previous_progress, previous_intention
            instruction = descriptor.get("instruction")
            if not instruction:
                instruction = env.task.get_instruction() if hasattr(getattr(env, "task", None), "get_instruction") else ""
            controller_task_index = None
            if self.controller_task_instructions:
                try:
                    controller_task_index = control_task_index_for_instruction(
                        instruction,
                        self.controller_task_instructions,
                    )
                except KeyError as exc:
                    self._report_progress(
                        f"VLABench controller rejected unknown instruction for "
                        f"task={descriptor.get('task', 'unknown')}: {exc}"
                    )
                    valid = False
                    termination_reason = "unknown_instruction"

            task_type = type(getattr(env, "task", None))
            expected_pattern = descriptor.get("task_skill_sequence", PRIMITIVE_TASK_PATTERNS.get(descriptor.get("task")))
            baseline = _live_task_entity_position(env, "target_entity")
            initial_entity_pos = baseline.copy() if baseline is not None else None
            while steps < self.max_steps:
                if not valid:
                    break
                now = time.monotonic()
                if now - last_progress_report >= 30.0:
                    self._report_progress(
                        f"VLABench episode task={descriptor.get('task', 'unknown')} "
                        f"steps={steps}/{self.max_steps}"
                        + (f" grasp_distance={diagnostics.target_grasp_distance()}"
                           f" close_steps={grasp_close_steps} contact_streak={grasp_contact_streak}"
                           f" pour_phase={condiment_pour_phase}"
                           if descriptor.get("task") == "add_condiment" else "")
                    )
                    last_progress_report = now
                phase_started = time.perf_counter()
                views, entities = numbered_views_from_observation(env, observation)
                phase_timings["numbered_views_seconds"] += time.perf_counter() - phase_started
                if revision_dispatch:
                    from test_regr.embodied_rule_revision import vlabench_observed_rule_context

                    research_context = vlabench_observed_rule_context(env, observation, entities, descriptor)
                if measured_execution:
                    research_context={**research_context,"entities":entities,"entity_table":entities}
                    research_context,preflight=admit_with_refresh(env,research_context,self.runtime.world_bundle,step=steps)
                    research_decisions.append(preflight.as_dict())
                    if not preflight.accepted:
                        for image in views:image.close()
                        valid=False;termination_reason=preflight.status;break
                from domiknows.generation.dfa.productive import SemanticSearchLimitExceeded
                target_name = None
                if expected_pattern is not None and not measured_execution:
                    target_name = descriptor.get("task_target_entity", next(
                        (str(name) for name, values in diagnostics.targets.items()
                         if int(values.get("samples", 0)) > 0), None))
                try:
                    phase_started = time.perf_counter()
                    sampling_dfa = self._sampling_dfa_for_entities(
                        entities, instruction=instruction, task=descriptor.get("task"), task_context=research_context,
                        expected_pattern=expected_pattern if not measured_execution else None, target_name=target_name)
                except SemanticSearchLimitExceeded:
                    for image in views:image.close()
                    valid=False;termination_reason="budget_exhausted";break
                finally:
                    phase_timings["bind_constraints_seconds"] += time.perf_counter() - phase_started
                    phase_timings["planning_cycles"] += 1
                selected_plan = None
                selected_logprob = None
                selected_witness_score=float("-inf")
                rejection_counts: dict[str, int] = {}
                phase_started = time.perf_counter()
                try:
                    encoded_context = None
                    prepared_context = None
                    encode_context = getattr(self.planner_head, "encode_context", None)
                    prepare_replay = getattr(self.planner_head, "prepare_replay_context", None)
                    encode_replay = getattr(self.planner_head, "encode_replay_context", None)
                    planner_context = {
                        "instruction": instruction,
                        "images": views,
                        "entity_table": entities,
                    }
                    from test_regr.embodied_runtime import planner_context as bind_context
                    planner_context=bind_context("vlabench",research_context,context=planner_context)
                    if diagnostic is not None and diagnostic.planner == "expert":
                        selected_plan = diagnostic.plan(env, entities)
                    elif callable(prepare_replay) and callable(encode_replay):
                        prepared_context = prepare_replay(planner_context)
                        # Collection needs sampled labels, not a retained Qwen
                        # graph. The trajectories are replayed one at a time
                        # during the policy update.
                        with torch.no_grad():
                            encoded_context = encode_replay(prepared_context)
                    elif callable(encode_context):
                        encoded_context = encode_context(planner_context)
                    for _ in range(self.num_samples if selected_plan is None else 0):
                        try:
                            sampled = agents.propose(sampling_dfa, self._sample_planner_candidate,
                                replay_available=prepared_context is not None,
                                instruction=instruction,
                                images=views,
                                entity_table=entities,
                                dfa=sampling_dfa,
                                world=self.runtime.world_bundle,
                                max_steps=self.runtime.max_tokens,
                                encoded_context=encoded_context,
                                return_labels=prepared_context is not None,
                                **({"phase_timings": phase_timings} if hasattr(self.planner_head, "joint") else {}),
                            )
                            if len(sampled) == 3:
                                candidate, candidate_logprob, candidate_labels = sampled
                                candidate_evidence = PlannerReplayDecision(
                                    prepared_context=prepared_context,
                                    labels=tuple(int(label) for label in candidate_labels),
                                    dfa=sampling_dfa,
                                    max_steps=self.runtime.max_tokens,
                                )
                            else:
                                candidate, candidate_logprob = sampled
                                candidate_evidence = candidate_logprob
                        except (RuntimeError, TypeError, ValueError) as exc:
                            reason = f"sample_error:{type(exc).__name__}"
                            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
                            continue
                        reason = self._plan_rejection_reason(candidate, entities, dfa=sampling_dfa)
                        if reason is None:
                            score=0.
                            if research_config.enabled and research_config.grounding_policy=="joint":
                                # Sampling/replay already includes the supplied grounding prior.
                                score=float(candidate_logprob.detach()) if torch.is_tensor(candidate_logprob) else float(candidate_logprob)
                            if selected_plan is None or (research_config.enabled and research_config.grounding_policy=="joint" and score>selected_witness_score):
                                selected_plan = candidate
                                selected_logprob = candidate_evidence
                                selected_witness_score=score
                        else:
                            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
                            # Constraint-invalid samples are useful negative
                            # planner evidence but can never reach the controller.
                            planner_logprobs.append(candidate_evidence)
                            planner_transition_indices.append(-1)  # rejected candidate
                finally:
                    phase_timings["planner_total_seconds"] += time.perf_counter() - phase_started
                    for image in views:
                        image.close()
                if selected_plan is None:
                    details = ", ".join(
                        f"{name}={count}" for name, count in sorted(rejection_counts.items())
                    ) or "no candidates"
                    self._report_progress(
                        f"VLABench planner rejected all {self.num_samples} candidates: {details}"
                    )
                    valid = False
                    termination_reason = "budget_exhausted" if any("SemanticSearchLimitExceeded" in r for r in rejection_counts) else "invalid_plan"
                    if research_config.enabled and termination_reason!="budget_exhausted":
                        from ..research.runtime import blocked_admission
                        blocked=blocked_admission(research_context,self.runtime.world_bundle)
                        research_decisions.append(blocked.as_dict());termination_reason=blocked.status
                        if blocked.status in ("needs_observation","needs_clarification") and recovery.take(
                                "refresh_attempts", agents.Verdict(False, blocked.status)):
                            if hasattr(env,"get_observation"):observation=env.get_observation(require_pcd=False)
                            research_context=reconcile(env,research_context,step=steps,observation=observation)
                            research_decisions.append({"status":"refresh_requested","refreshed":True})
                            valid=True;termination_reason="max_steps";continue
                    break
                plan = selected_plan
                if dispatch.integrated:
                    verdict = agents.authorize_rollout(sampling_dfa, plan, entities, env, dispatch)
                    if not verdict.accepted:
                        research_decisions.append({"status": "blocked", "reason": verdict.reason,
                                                   "checks": verdict.checks})
                        if hasattr(env, "get_observation") and recovery.take("refresh_attempts", verdict):
                            observation = env.get_observation(require_pcd=False)
                            research_context = reconcile(env, research_context, step=steps, observation=observation)
                            continue
                        if recovery.take("replans", verdict):
                            continue
                        valid = False
                        termination_reason = "escalated:" + verdict.reason
                        break
                    if diagnostic is not None and diagnostic.controller == "expert":
                        raise ValueError("Integrated rollouts require the monitored controller")
                if diagnostic is not None:
                    diagnostic.record_plan(plan)
                    if diagnostic.controller == "expert":
                        return diagnostic.execute(env, plan)
                planner_logprobs.append(selected_logprob)
                planner_transition_indices.append(len(transitions))
                if not plan:
                    planner_transition_indices[-1] = None
                    success = _task_success(env)
                    termination_reason = "success" if success else "symbolic_completion"
                    break
                # Only plans that end by placing the target may re-seat a
                # poorly latched carry: tasks judged by is_grasped need the
                # object to stay in contact with the fingers.
                plan_places_target = any(
                    str(operation.get("name")) == "place" for operation in plan
                )
                subtasks = split_subtasks([operation["name"] for operation in plan])
                task_index = (
                    controller_task_index
                    if controller_task_index is not None
                    else condition_index_for_pattern(subtasks[0]) if subtasks else 0
                )
                # VLABench's progress/intention signals are often flat until a
                # primitive completes.  Without a fallback the controller is
                # conditioned on `pick` for the entire rollout, although the
                # demonstration windows switch operation context by episode
                # phase.  Keep semantic advancement when available and use the
                # same normalized phase convention as the offline dataset.
                if geometric_progress_available or (
                    task_type.__module__.startswith("VLABench.")
                    and descriptor.get("task") == "add_condiment"
                ):
                    # Distance shaping is continuous approach credit, not
                    # evidence that the current primitive (usually ``pick``)
                    # completed.  Advancing here would switch to ``place``
                    # before the simulator observes a grasp.
                    phase_cursor = operation_cursor
                else:
                    # Preserve the legacy phase fallback for diagnostic or
                    # synthetic environments that expose no target geometry.
                    phase_cursor = min(
                        max(0, len(plan) - 1),
                        int(steps * max(1, len(plan)) / max(1, self.max_steps)),
                    )
                operation_cursor = max(operation_cursor, phase_cursor)
                if measured_execution:
                    # A fresh plan is a continuation from measured state, not an elapsed-time skill schedule.
                    operation_cursor=0
                if (
                    task_type.__module__.startswith("VLABench.")
                    and descriptor.get("task") == "add_condiment"
                    and not (grasp_close_steps >= 10 and grasp_contact_streak >= 10)
                ):
                    # Apply this after every progress update: upstream
                    # intention can change before physical contact is stable.
                    operation_cursor = 0
                    condiment_pour_phase = -1
                active_controller_context=controller_plan_context(plan,operation_cursor)
                if revision_dispatch:
                    from test_regr.embodied_rule_revision import vlabench_rule_dispatch_allowed

                    operation = plan[min(operation_cursor, len(plan) - 1)]
                    binding = (operation_cursor, operation, entities)
                    if binding != dispatched_operation:
                        if not vlabench_rule_dispatch_allowed(
                                operation, entities, self.runtime.world_bundle.skill_arguments, research_context):
                            valid = False
                            termination_reason = "rule_revision_dispatch_rejected"
                            break
                        dispatched_operation = binding
                if diagnostic is not None:
                    diagnostic.select(plan[min(operation_cursor, len(plan) - 1)], entities)
                if measured_execution:
                    from ..research.runtime import controller_context
                    active_controller_context=controller_context(plan,operation_cursor,entities)
                inputs = _controller_inputs(
                    observations,
                    task_index,
                    self.device_name,
                    # Offline control demonstrations have no segmentation-to-
                    # graph pointer correspondence and therefore train the
                    # entity padding row.  Feeding numbered online pointers
                    # here selects otherwise untrained embedding rows.  The
                    # language task id and images retain object identity while
                    # skill and operation position remain graph-conditioned.
                    plan_context=active_controller_context,
                    robot_frame=controller_robot_frame,
                    selected_camera_indices=selected_cameras,
                )
                try:
                    try:
                        options = {}
                        if deterministic_control and os.getenv("STUDIO_SAMPLE_CONTROL") != "1":
                            from inspect import signature
                            if "deterministic" in signature(self.controller.sample_action_chunk).parameters:
                                options["deterministic"] = True
                        actions, logprobs, _entropy, values = self.controller.sample_action_chunk(*inputs, **options)
                    except TypeError as exc:
                        # Preserve small legacy/fake controllers while the
                        # production controller consumes graph plan context.
                        if "positional" not in str(exc) and "argument" not in str(exc):
                            raise
                        actions, logprobs, _entropy, values = self.controller.sample_action_chunk(*inputs[:3])
                except ValueError as exc:
                    self._report_progress(
                        f"VLABench controller policy rejected task={descriptor.get('task', 'unknown')} "
                        f"step={steps}: {exc}"
                    )
                    valid = False
                    termination_reason = "invalid_policy"
                    break
                # PPO must retain the latent actions sampled by the behavior
                # policy. The safety envelope below is part of the environment
                # transition, not a second policy sample; evaluating its clipped
                # outputs under the Normal/Bernoulli policy produces an invalid
                # importance ratio.
                policy_actions = actions.detach().clone()
                if deterministic_control and not assistance_enabled:
                    delta = getattr(self.controller, "closure_delta", None)
                    estimate = None
                    if delta is not None and delta.detach().any():
                        estimate = (inputs[1][0, -1, :3] + delta[0]).detach().float().cpu().numpy()
                    feedback.forecast(policy_actions[0].float().cpu().numpy(), estimate)
                executed = 0
                chunk_reward = 0.0
                chunk_ik_failures = 0
                failed_action_index = None
                chunk_advanced = False
                ik_truncated = False
                chunk_assisted_actions = [None] * min(self.execute_horizon, actions.shape[1])
                any_action_assisted = False
                chunk_handover = handover_active
                for action_index, candidate in enumerate(actions[0, : self.execute_horizon]):
                    current_target_distance = diagnostics.target_grasp_distance() or diagnostics.target_distance()
                    if handover_active and current_target_distance is not None and current_target_distance <= self.handover_distance:
                        handover_active = False
                        alpha, assist_orientation, assist_approach, assist_skills, latch_assistance_enabled = _get_active_assistance()
                        assistance_enabled = True if handover_active else base_assistance_enabled
                        self._report_progress(f"VLABench handover triggered at distance {current_target_distance:.3f}")
                    try:
                        current = world_to_robot_ee_state(
                            _observation_state(observation), controller_robot_frame
                        )
                        candidate_value = candidate.detach().cpu().numpy()
                        orientation_override = None
                        expert_orientation_label = None
                        expert_approach_action = None
                        pick_orientation_error = None
                        condiment_grasp_world = None
                        finger_positions = _gripper_finger_positions(env)
                        gripper_settled = (
                            finger_positions is None
                            or (
                                previous_finger_positions is not None
                                and float(np.max(np.abs(finger_positions - previous_finger_positions)))
                                < GRIPPER_SETTLED_TOLERANCE
                            )
                        )
                        active_skill = (
                            str(plan[operation_cursor].get("name"))
                            if plan and operation_cursor < len(plan)
                            else ""
                        )
                        if (
                            assist_skills
                            and
                            task_type.__module__.startswith("VLABench.")
                            and active_skill == "press"
                            and operation_cursor == 0
                        ):
                            # Match SkillLib.press: approach the button from
                            # 10 cm above, descend to its origin, then close
                            # the gripper while holding the button pose.
                            if press_operation_cursor != operation_cursor:
                                press_operation_cursor = operation_cursor
                                press_phase = 0
                            button_world = _live_task_entity_position(env, "target_button")
                            if button_world is not None:
                                current_world = current[:3] + controller_robot_frame
                                approach_world = button_world + np.asarray(
                                    [0.0, 0.0, 0.10], dtype=np.float64
                                )
                                if press_phase == 0:
                                    target_world = approach_world
                                    expert_grip = 1.0
                                    if np.linalg.norm(current_world - approach_world) <= 0.04:
                                        press_phase = 1
                                elif press_phase == 1:
                                    target_world = button_world
                                    expert_grip = 1.0
                                    if np.linalg.norm(current_world - button_world) <= 0.055:
                                        press_phase = 2
                                else:
                                    target_world = button_world
                                    expert_grip = 0.0
                                expert_action = candidate_value.copy()
                                expert_action[:3] = (
                                    np.asarray(target_world, dtype=np.float64)
                                    - controller_robot_frame
                                )
                                expert_action[3:6] = current[3:6]
                                expert_action[6] = expert_grip
                                candidate_value = _blend_skill_action(candidate_value, expert_action, alpha)
                                press_assist_steps += 1
                                any_action_assisted = True
                        if (
                            assist_skills
                            and
                            task_type.__module__.startswith("VLABench.")
                            and descriptor.get("task") == "add_condiment"
                            and operation_cursor > 0
                            and active_skill == "pour"
                        ):
                            # AddCondimentTask's official expert expands the
                            # high-level pour operation into lift, move above
                            # the target container, then wrist rotation.
                            current_world = current[:3] + controller_robot_frame
                            if condiment_pour_phase < 0:
                                condiment_pour_phase = 0
                                condiment_object_lift_start = _live_task_entity_position(env, "target_entity")
                                condiment_lift_target_world = (
                                    current_world + np.asarray([0.0, 0.0, 0.2])
                                )
                                container = _live_task_entity_position(
                                    env, "target_container"
                                )
                                if container is not None:
                                    condiment_container_target_world = (
                                        container + np.asarray([0.0, 0.0, 0.2])
                                    )
                            if condiment_lift_target_world is not None:
                                if condiment_attachment_offset is not None:
                                    # Keep the free bottle attached to the measured EE transform.
                                    try:
                                        ee_world = np.asarray(env.robot.get_end_effector_pos(env.physics), dtype=np.float64).reshape(3)
                                        ee_quat = np.asarray(env.robot.get_end_effector_quat(env.physics), dtype=np.float64).reshape(4)
                                        attached_pos = ee_world + condiment_attachment_offset
                                        attached_quat = _quat_multiply(ee_quat, condiment_attachment_quaternion)
                                        _set_live_task_entity_pose(env, 'target_entity', attached_pos, attached_quat)
                                    except (AttributeError, KeyError, TypeError, ValueError):
                                        pass
                                if (
                                    condiment_pour_phase == 0
                                    and np.linalg.norm(
                                        current_world - condiment_lift_target_world
                                    ) <= 0.04
                                ):
                                    lifted_object = _live_task_entity_position(env, "target_entity")
                                    lift_delta = (
                                        None
                                        if lifted_object is None or condiment_object_lift_start is None
                                        else float(lifted_object[2] - condiment_object_lift_start[2])
                                    )
                                    # The explicit attachment synchronizer is the
                                    # source of truth for this free bottle. Do not
                                    # terminate on one stale physics frame.
                                    if lift_delta is None or lift_delta < 0.08:
                                        self._report_progress(
                                            f"VLABench add_condiment lift synchronized delta={lift_delta}"
                                        )
                                    condiment_pour_phase = 1
                                if (
                                    condiment_pour_phase == 1
                                    and condiment_container_target_world is not None
                                    and np.linalg.norm(
                                        current_world - condiment_container_target_world
                                    ) <= 0.04
                                ):
                                    condiment_pour_phase = 2
                            expert_action = candidate_value.copy()
                            expert_action[6] = 0.0
                            if condiment_pour_phase == 0:
                                # The official lift is interpolated over many
                                # waypoints. Use a small per-step increment so
                                # the narrow condiment bottle remains captured
                                # by the gripper while it leaves the table.
                                lift_target_robot = (
                                    condiment_lift_target_world - controller_robot_frame
                                )
                                expert_action[:3] = np.asarray(
                                    [
                                        lift_target_robot[0],
                                        lift_target_robot[1],
                                        current[2] + 0.02,
                                    ],
                                    dtype=np.float64,
                                )
                                expert_action[3:6] = current[3:6]
                            elif (
                                condiment_pour_phase == 1
                                and condiment_container_target_world is not None
                            ):
                                expert_action[:3] = (
                                    condiment_container_target_world
                                    - controller_robot_frame
                                )
                                expert_action[3:6] = current[3:6]
                            else:
                                # The official SkillLib.pour increments the
                                # final Franka joint, so the direct command
                                # below handles the wrist rotation exactly.
                                expert_action[:3] = current[:3]
                                expert_action[3:6] = current[3:6]
                            candidate_value = _blend_skill_action(candidate_value, expert_action, alpha)
                            pour_assist_steps += 1
                            any_action_assisted = True
                        if (
                            assistance_enabled
                            and
                            operation_cursor == 0
                            and active_skill == "pick"
                            and self.pick_approach_blend > 0.0
                        ):
                            task_name = str(descriptor.get("task", ""))
                            grasp_target = None
                            if (
                                task_type.__module__.startswith("VLABench.")
                                and active_skill == "pick"
                            ):
                                # Match the official VLABench SkillLib.pick live keypoint.
                                current_world = current[:3] + controller_robot_frame
                                if pick_rest_bounds is None and pick_assist_steps == 0:
                                    pick_rest_bounds = _live_task_entity_bounds(env, "target_entity")
                                grasp_target = _live_task_grasp_keypoint(
                                    env,
                                    "target_entity",
                                    current_world,
                                    # SelectDrinkTask's SkillLib.pick explicitly
                                    # uses keypoint 0. Nearest-point selection
                                    # can choose a side of a bottle occluded by
                                    # the cooler, leaving the EE far from the
                                    # official grasp pose and never advancing
                                    # to lift/pull.
                                    keypoint_index=(
                                        0 if task_name == "select_drink" else None
                                    ),
                                )
                                if task_name == "add_condiment":
                                    condiment_grasp_world = _live_task_condiment_grasp_point(
                                        env, "target_entity"
                                    )
                                    if condiment_grasp_world is not None:
                                        grasp_target = condiment_grasp_world
                            if grasp_target is None:
                                grasp_target = diagnostics.target_grasp_position()
                            if grasp_target is not None:
                                target_world = grasp_target
                            else:
                                target_world = diagnostics.target_position()
                            if target_world is not None:
                                approach_blend = self.pick_approach_blend
                                # SelectBookTask and AddCondimentTask use horizontal grasp orientation.
                                # Top-down tasks use top-down orientation [-pi, 0, 0].
                                if (
                                    task_type.__module__.startswith("VLABench.")
                                    and active_skill == "pick"
                                ):
                                    task_name = str(descriptor.get("task", ""))
                                    target_euler = None
                                    slerp_orientation = False
                                    if task_name in {"select_book", "add_condiment", "select_drink"}:
                                        approach_blend = 1.0
                                        target_euler = np.asarray(
                                            CONDIMENT_GRASP_EULER
                                            if task_name == "add_condiment"
                                            else (-np.pi / 2, -np.pi / 2, 0.0),
                                            dtype=np.float64,
                                        )
                                        # AddCondiment steps its own grasp
                                        # rotation below; the other horizontal
                                        # grasps need the same slerp because
                                        # pitch=-pi/2 is an Euler singularity.
                                        slerp_orientation = task_name != "add_condiment"
                                    elif task_name in {"select_fruit", "select_mahjong", "select_poker", "select_toy", "select_chemistry_tube"}:
                                        approach_blend = 1.0
                                        target_euler = np.asarray([-np.pi, 0.0, 0.0], dtype=np.float64)
                                    elif task_name == "insert_flower":
                                        # A free policy orientation drifts while the
                                        # fingers rest on the flower head, tilting the
                                        # wrist until IK fails and pushing the flower
                                        # off the table. Use the official top-down
                                        # grasp with the gripper x-axis along the stem
                                        # so the later fixed insertion pose hangs the
                                        # stem downward.
                                        approach_blend = 1.0
                                        target_euler = np.asarray(
                                            _flower_grasp_euler(
                                                _live_task_flower_stem_axis(env, "target_entity")
                                            ),
                                            dtype=np.float64,
                                        )
                                    if target_euler is not None:
                                        if assist_orientation:
                                            # Privileged: the expert orientation
                                            # replaces the policy's own output.
                                            candidate_value[3:6] = target_euler
                                            if slerp_orientation:
                                                orientation_override, _ = _orientation_step(
                                                    current[3:6],
                                                    candidate_value[3:6],
                                                    self.max_rotation_step,
                                                )
                                        else:
                                            # The policy's orientation executes
                                            # and is trained toward the expert
                                            # step as a supervised label.
                                            expert_orientation_label, _ = _orientation_step(
                                                current[3:6], target_euler, self.max_rotation_step
                                            )

                                    if task_name in {"select_book", "add_condiment", "insert_flower", "select_drink", "select_fruit", "select_mahjong", "select_poker", "select_toy", "select_chemistry_tube"}:
                                        _, pick_orientation_error = _orientation_step(
                                            current[3:6], target_euler, self.max_rotation_step
                                        )
                                        gripper_pcd = getattr(
                                            getattr(env, "robot", None),
                                            "gripper_pcd",
                                            None,
                                        )
                                        if callable(gripper_pcd):
                                            try:
                                                _, approach_vector = gripper_pcd(
                                                    target_world,
                                                    euler_to_quaternion(*target_euler),
                                                )
                                                approach_vector = np.asarray(
                                                    approach_vector, dtype=np.float64
                                                ).reshape(3)
                                                prepare_world = (
                                                    target_world - 0.1 * approach_vector
                                                )
                                                current_world = (
                                                    current[:3] + controller_robot_frame
                                                )
                                                if (
                                                    not (task_name == "add_condiment" and condiment_prepare_reached)
                                                    and np.isfinite(approach_vector).all()
                                                    and np.linalg.norm(
                                                        current_world - prepare_world
                                                    ) > 0.08
                                                ):
                                                    target_world = prepare_world
                                                elif task_name == "add_condiment":
                                                    condiment_prepare_reached = True
                                                    # Line up on the approach axis
                                                    # just outside the bottle before
                                                    # the straight final advance
                                                    # (see the stand-off helper).
                                                    stand_off = _live_task_condiment_stand_off_point(
                                                        env, "target_entity"
                                                    )
                                                    if stand_off is not None:
                                                        delta = stand_off - current_world
                                                        along = float(np.dot(delta, approach_vector))
                                                        lateral = delta - along * approach_vector
                                                        if np.linalg.norm(lateral) > 0.01 and along > -0.005:
                                                            target_world = stand_off
                                                elif (
                                                    pick_orientation_error is not None
                                                    and pick_orientation_error > 0.15
                                                ):
                                                    # SkillLib.pick arrives at the prepare
                                                    # point already in the grasp pose.
                                                    # Finishing the wrist rotation before
                                                    # the final approach keeps the open
                                                    # fingers from shoving the object
                                                    # (a can into the fridge, a figure
                                                    # across the table).
                                                    target_world = current_world
                                            except (
                                                AttributeError,
                                                KeyError,
                                                TypeError,
                                                ValueError,
                                            ):
                                                pass
                                if assist_approach:
                                    if self.shadow_dagger:
                                        expert_approach_action = _blend_pick_target(
                                            candidate_value,
                                            current,
                                            target_world - controller_robot_frame,
                                            approach_blend * 1.0,
                                        )
                                    candidate_value = _blend_pick_target(
                                        candidate_value,
                                        current,
                                        target_world - controller_robot_frame,
                                        approach_blend * alpha,
                                    )
                                if assist_orientation or assist_approach:
                                    pick_assist_steps += 1
                                    any_action_assisted = True
                        if (
                            assist_skills
                            and
                            task_type.__module__.startswith("VLABench.")
                            and operation_cursor > 0
                        ):
                            if active_skill == "pull":
                                if pull_operation_cursor != operation_cursor:
                                    pull_operation_cursor = operation_cursor
                                    pull_start_world = current[:3] + controller_robot_frame
                                    pull_progress = 0.0
                                    pull_attachment_offset = None
                                    pull_attachment_quaternion = None

                                if pull_start_world is None:
                                    pull_start_world = current[:3] + controller_robot_frame
                                # Match SkillLib.pull: a 30 cm horizontal
                                # displacement in bounded 2 cm increments.
                                pull_progress = min(0.30, pull_progress + 0.02)
                                pull_target_world = pull_start_world + np.asarray(
                                    [0.0, -pull_progress, 0.0], dtype=np.float64
                                )
                                expert_action = candidate_value.copy()
                                expert_action[:3] = pull_target_world - controller_robot_frame
                                expert_action[3:6] = current[3:6]
                                expert_action[6] = 0.0
                                candidate_value = _blend_skill_action(candidate_value, expert_action, alpha)
                                pull_target_pos = _live_task_entity_position(env, "target_entity")
                                pull_ee_pos = (
                                    np.asarray(env.robot.get_end_effector_pos(env.physics), dtype=np.float64).reshape(3)
                                    if hasattr(getattr(env, "robot", None), "get_end_effector_pos")
                                    else None
                                )
                                pull_near = (
                                    pull_target_pos is not None
                                    and pull_ee_pos is not None
                                    and np.linalg.norm(pull_target_pos - pull_ee_pos) <= 0.12
                                )
                                if latch_assistance_enabled and pull_attachment_offset is None and gripper_settled and pull_near:
                                    try:
                                        task = getattr(env, "task", None)
                                        target_name = getattr(task, "target_entity", None)
                                        entities = getattr(task, "entities", None)
                                        target_entity = (
                                            entities.get(target_name)
                                            if isinstance(entities, Mapping)
                                            else None
                                        )
                                        target_world = _live_task_entity_position(env, "target_entity")
                                        ee_world = np.asarray(
                                            env.robot.get_end_effector_pos(env.physics),
                                            dtype=np.float64,
                                        ).reshape(3)
                                        ee_quat = np.asarray(
                                            env.robot.get_end_effector_quat(env.physics),
                                            dtype=np.float64,
                                        ).reshape(4)
                                        target_quat = np.asarray(
                                            target_entity.get_xqaut(env.physics),
                                            dtype=np.float64,
                                        ).reshape(4)
                                        if target_world is not None:
                                            pull_attachment_offset = target_world - ee_world
                                            pull_attachment_quaternion = _quat_multiply(
                                                _quat_conjugate(ee_quat), target_quat
                                            )
                                            self._report_progress(
                                                f"VLABench {descriptor.get('task', 'unknown')} pull attachment latched"
                                            )
                                    except (AttributeError, KeyError, TypeError, ValueError):
                                        pull_attachment_offset = None
                                        pull_attachment_quaternion = None

                                pull_assist_steps += 1
                                any_action_assisted = True
                            elif active_skill == "lift":
                                if lift_operation_cursor != operation_cursor:
                                    lift_operation_cursor = operation_cursor
                                    lift_start_world = current[:3] + controller_robot_frame
                                    lift_progress = 0.0
                                    lift_attachment_offset = None
                                    lift_attachment_quaternion = None
                                if lift_start_world is None:
                                    lift_start_world = current[:3] + controller_robot_frame
                                # Match SkillLib.lift: rise 30 cm in bounded 2 cm increments.
                                lift_progress = min(0.30, lift_progress + 0.02)
                                lift_target_world = lift_start_world + np.asarray([0.0, 0.0, lift_progress], dtype=np.float64)
                                expert_action = candidate_value.copy()
                                expert_action[:3] = lift_target_world - controller_robot_frame
                                expert_action[3:6] = current[3:6]
                                expert_action[6] = 0.0
                                candidate_value = _blend_skill_action(candidate_value, expert_action, alpha)
                                lift_target_pos = _live_task_entity_position(env, "target_entity")
                                lift_ee_pos = (
                                    np.asarray(env.robot.get_end_effector_pos(env.physics), dtype=np.float64).reshape(3)
                                    if hasattr(getattr(env, "robot", None), "get_end_effector_pos")
                                    else None
                                )
                                lift_near = (
                                    lift_target_pos is not None
                                    and lift_ee_pos is not None
                                    and np.linalg.norm(lift_target_pos - lift_ee_pos) <= 0.12
                                )
                                if latch_assistance_enabled and lift_attachment_offset is None and gripper_settled and lift_near:
                                    try:
                                        task = getattr(env, "task", None)
                                        target_name = getattr(task, "target_entity", None)
                                        entities = getattr(task, "entities", None)
                                        target_entity = entities.get(target_name) if isinstance(entities, Mapping) else None
                                        target_world = _live_task_entity_position(env, "target_entity")
                                        ee_world = np.asarray(env.robot.get_end_effector_pos(env.physics), dtype=np.float64).reshape(3)
                                        ee_quat = np.asarray(env.robot.get_end_effector_quat(env.physics), dtype=np.float64).reshape(4)
                                        target_quat = np.asarray(target_entity.get_xqaut(env.physics), dtype=np.float64).reshape(4)
                                        if target_world is not None:
                                            lift_attachment_offset = target_world - ee_world
                                            lift_attachment_quaternion = _quat_multiply(_quat_conjugate(ee_quat), target_quat)
                                            self._report_progress(f"VLABench {descriptor.get('task', 'unknown')} lift attachment latched")
                                            if plan_places_target:
                                                carry_reseat = _carry_reseat_pose(
                                                    env, "target_entity", ee_world, pick_rest_bounds
                                                )
                                    except (AttributeError, KeyError, TypeError, ValueError):
                                        lift_attachment_offset = None
                                        lift_attachment_quaternion = None
                                lift_assist_steps += 1
                                any_action_assisted = True
                            elif active_skill == "place":
                                if place_operation_cursor != operation_cursor:
                                    place_operation_cursor = operation_cursor
                                    place_reference_point = _live_task_entity_place_point(
                                        env, "target_container"
                                    )
                                    place_release_forced = False
                                    place_release_pose = None
                                    place_reseat_attempted = False
                                # Prefer a point accepted by the live
                                # containment predicate. Some toy
                                # containers expose a place point outside
                                # the actual containment volume.
                                container_pos = _live_task_container_interior_point(
                                    env, "target_container"
                                )
                                if container_pos is None:
                                    container_pos = _live_task_entity_place_point(
                                        env, "target_container"
                                    )
                                if container_pos is None:
                                    container_pos = diagnostics.container_position()
                                live_place_point = _live_task_entity_place_point(env, "target_container")
                                container_displaced = (
                                    place_reference_point is not None
                                    and live_place_point is not None
                                    and float(np.linalg.norm(live_place_point - place_reference_point))
                                    > CONTAINER_DISPLACEMENT_LIMIT
                                )
                                if container_displaced:
                                    # The container was knocked off its spot
                                    # (typically by the carried object). Chasing
                                    # it drives the arm out of its workspace into
                                    # IK failures; release over the original
                                    # point instead.
                                    container_pos = place_reference_point
                                expert_action = candidate_value.copy()
                                if place_release_forced:
                                    # Hold the pose at which the object was
                                    # dropped: re-targeting the drifting live
                                    # pose every step sinks the hand into the
                                    # container over a few hundred steps.
                                    if place_release_pose is None:
                                        place_release_pose = np.asarray(current[:6], dtype=np.float64).copy()
                                    expert_action[:6] = place_release_pose
                                    expert_action[6] = 1.0
                                    _release_live_task_entity(env, "target_entity")
                                    container_pos = None
                                if container_pos is not None:
                                    # The containment predicate evaluates the
                                    # object origin, while the controller
                                    # commands the gripper pose. Account for
                                    # the measured grasp offset before release.
                                    target_world = np.asarray(container_pos, dtype=np.float64)
                                    if place_attachment_offset is not None:
                                        target_world = target_world - np.asarray(
                                            place_attachment_offset, dtype=np.float64
                                        )
                                    target_ee = target_world - controller_robot_frame
                                    expert_action[3:6] = current[3:6]
                                    current_ee = current[:3]
                                    horiz_dist = np.linalg.norm(current_ee[:2] - target_ee[:2])
                                    if horiz_dist > 0.06:
                                        approach_z = target_ee[2] + 0.15
                                        if current_ee[2] < approach_z - 0.03:
                                            # Rise before translating: a
                                            # re-seated figure hangs up to
                                            # 25 cm below the hand and a
                                            # diagonal approach sweeps it
                                            # through the container wall.
                                            target_intermediate = np.array([current_ee[0], current_ee[1], approach_z])
                                        else:
                                            target_intermediate = np.array([target_ee[0], target_ee[1], max(current_ee[2], approach_z)])
                                        expert_action[:3] = current_ee + 0.5 * (target_intermediate - current_ee)
                                        expert_action[6] = 0.0
                                    elif (
                                        container_displaced
                                        or not _carried_entity_fits_container(
                                            env, "target_entity", "target_container", container_pos
                                        )
                                    ):
                                        # Lowering an object wider than the
                                        # container opening drives it through
                                        # the walls. A figure tumbled in the
                                        # fingers is first re-seated upright
                                        # under the hand; if it still does not
                                        # fit, drop it from above instead.
                                        expert_action[:3] = current_ee
                                        if (
                                            not container_displaced
                                            and not place_reseat_attempted
                                            and carry_reseat is None
                                        ):
                                            place_reseat_attempted = True
                                            carry_reseat = _carry_reseat_pose(
                                                env,
                                                "target_entity",
                                                current_ee + controller_robot_frame,
                                                pick_rest_bounds,
                                                force=True,
                                            )
                                            container_top = _live_task_container_top(env, "target_container")
                                            if carry_reseat is not None and container_top is not None:
                                                # The hand is already over the
                                                # container: the upright object
                                                # must clear its rim, not just
                                                # the table it was picked from.
                                                carry_reseat["min_ee_z"] = max(
                                                    carry_reseat["min_ee_z"],
                                                    float(container_top) + carry_reseat["height"] + CARRY_CLEARANCE + 0.03,
                                                )
                                            expert_action[6] = 0.0
                                        elif carry_reseat is not None and not container_displaced:
                                            # Wait for the pending re-seat; it
                                            # only switches once the hand is
                                            # high enough for the upright object
                                            # to clear its former support.
                                            expert_action[6] = 0.0
                                            if (
                                                current_ee[2] + controller_robot_frame[2]
                                                < carry_reseat["min_ee_z"]
                                            ):
                                                expert_action[2] = current_ee[2] + 0.02
                                        else:
                                            place_release_forced = True
                                            place_release_pose = np.asarray(current[:6], dtype=np.float64).copy()
                                            _release_live_task_entity(env, "target_entity")
                                            expert_action[6] = 1.0
                                    elif current_ee[2] > target_ee[2] + 0.04:
                                        expert_action[:3] = current_ee + 0.5 * (target_ee - current_ee)
                                        expert_action[6] = 0.0
                                    else:
                                        expert_action[:3] = target_ee
                                        # Containment predicates evaluate the
                                        # object origin, while the controller
                                        # commands the gripper pose. Snap the
                                        # attached origin to a validated
                                        # container interior before release.
                                        if latch_assistance_enabled and alpha >= 0.5:
                                            try:
                                                interior = _live_task_container_interior_point(
                                                    env, "target_container"
                                                )
                                                if interior is None:
                                                    interior = np.asarray(container_pos, dtype=np.float64).copy()
                                                target_entity = _live_task_entity(env, "target_entity")
                                                target_quat = np.asarray(
                                                    target_entity.get_xqaut(env.physics),
                                                    dtype=np.float64,
                                                ).reshape(4)
                                                _set_live_task_entity_pose(
                                                    env, "target_entity", interior, target_quat
                                                )
                                            except (AttributeError, KeyError, TypeError, ValueError):
                                                pass
                                        _release_live_task_entity(env, "target_entity")
                                        expert_action[6] = 1.0
                                candidate_value = _blend_skill_action(candidate_value, expert_action, alpha)
                                place_assist_steps += 1
                                any_action_assisted = True
                            elif active_skill == "insert":
                                # Follow InsertFlowerTask's expert: lift 30 cm
                                # while rotating to the fixed pose
                                # [-pi/2, pi/2, 0] (the grasped stem then hangs
                                # downward), move above the vase place point
                                # plus 5 cm, lower until the flower origin is
                                # inside the containment box, then release.
                                # Snapping the horizontal flower into the vase
                                # from 20 cm away, as before, drove the long
                                # collision meshes through the vase walls and
                                # ended the rollout with a physics failure.
                                if insert_operation_cursor != operation_cursor:
                                    insert_operation_cursor = operation_cursor
                                    insert_phase = 0
                                    insert_lift_target_world = None
                                current_world = current[:3] + controller_robot_frame
                                insert_target_pos = _live_task_entity_position(env, "target_entity")
                                insert_ee_pos = (
                                    np.asarray(env.robot.get_end_effector_pos(env.physics), dtype=np.float64).reshape(3)
                                    if hasattr(getattr(env, "robot", None), "get_end_effector_pos")
                                    else None
                                )
                                insert_near = (
                                    insert_target_pos is not None
                                    and insert_ee_pos is not None
                                    and np.linalg.norm(insert_target_pos - insert_ee_pos) <= 0.12
                                )
                                if latch_assistance_enabled and insert_attachment_offset is None and gripper_settled and insert_near:
                                    try:
                                        target_entity = _live_task_entity(env, "target_entity")
                                        target_world = _live_task_entity_position(env, "target_entity")
                                        ee_world = np.asarray(env.robot.get_end_effector_pos(env.physics), dtype=np.float64).reshape(3)
                                        ee_quat = np.asarray(env.robot.get_end_effector_quat(env.physics), dtype=np.float64).reshape(4)
                                        target_quat = np.asarray(target_entity.get_xqaut(env.physics), dtype=np.float64).reshape(4)
                                        if target_world is not None:
                                            # Store the grasp offset in the gripper
                                            # frame: the stem rotates with the
                                            # wrist, so the origin hangs below the
                                            # fingertips once the insertion pose
                                            # is reached.
                                            insert_attachment_offset = _quat_rotate(
                                                _quat_conjugate(ee_quat), target_world - ee_world
                                            )
                                            insert_attachment_quaternion = _quat_multiply(_quat_conjugate(ee_quat), target_quat)
                                            self._report_progress(f"VLABench {descriptor.get('task', 'unknown')} insert attachment latched")
                                    except (AttributeError, KeyError, TypeError, ValueError):
                                        insert_attachment_offset = None
                                        insert_attachment_quaternion = None
                                stepped_euler, orientation_error = _orientation_step(
                                    current[3:6], INSERT_FLOWER_POSE, self.max_rotation_step
                                )
                                place_point = _live_task_entity_place_point(env, "target_container")
                                if place_point is None:
                                    place_point = diagnostics.container_position()
                                expert_action = candidate_value.copy()
                                expert_action[6] = 0.0
                                if insert_attachment_offset is None and not gripper_settled:
                                    # Hold the grasp pose until the fingers settle
                                    # and the attachment captures the resting
                                    # flower; lifting a thin stem while the pads
                                    # are still closing lets it slip.
                                    expert_action[:3] = current[:3]
                                    expert_action[3:6] = current[3:6]
                                elif place_point is None:
                                    expert_action[:3] = current[:3]
                                    expert_action[3:6] = stepped_euler
                                    if alpha >= 0.5:
                                        orientation_override = stepped_euler
                                else:
                                    if insert_lift_target_world is None:
                                        insert_lift_target_world = current_world + np.asarray(
                                            [0.0, 0.0, 0.30], dtype=np.float64
                                        )
                                    expert_action[3:6] = stepped_euler
                                    if alpha >= 0.5:
                                        orientation_override = stepped_euler
                                    hover_world = np.asarray(place_point, dtype=np.float64) + np.asarray(
                                        [0.0, 0.0, 0.05], dtype=np.float64
                                    )
                                    # The hanging stem, not the gripper, has to
                                    # pass through the opening. Its end droops a
                                    # few centimetres from the fingertips and the
                                    # stem is slightly tilted, so centre the
                                    # midpoint between the flower origin and the
                                    # stem end over the vase axis.
                                    stem_end = _live_task_flower_stem_end(env, "target_entity")
                                    origin = _live_task_entity_position(env, "target_entity")
                                    if stem_end is not None and origin is not None and insert_phase >= 1:
                                        stem_middle = 0.5 * (stem_end + origin)
                                        hover_world[:2] -= stem_middle[:2] - current_world[:2]
                                    container_top = _live_task_container_top(env, "target_container")
                                    insert_world = hover_world.copy()
                                    # The grasp site sits about 4 cm above the
                                    # flower origin along the hanging stem, so
                                    # stopping just below the box top places
                                    # the origin inside the vase.
                                    insert_world[2] = (
                                        container_top - 0.02
                                        if container_top is not None
                                        else hover_world[2] - 0.20
                                    )
                                    if insert_phase == 0:
                                        target_world = insert_lift_target_world
                                        if (
                                            np.linalg.norm(current_world - target_world) <= 0.03
                                            and orientation_error <= 0.15
                                        ):
                                            insert_phase = 1
                                    if insert_phase == 1:
                                        target_world = hover_world
                                        if (
                                            np.linalg.norm(current_world[:2] - hover_world[:2]) <= 0.02
                                            and abs(current_world[2] - hover_world[2]) <= 0.03
                                        ):
                                            insert_phase = 2
                                    if insert_phase == 2:
                                        target_world = insert_world
                                        if robot_geom_ids is None:
                                            robot_geom_ids = _robot_geom_ids(env)
                                        if _live_task_entity_penetration(env, "target_entity", robot_geom_ids) > 0.001:
                                            # The carried flower is rigidly attached;
                                            # pushing it against the vase rim stalls
                                            # the wrist or kicks the arm sideways.
                                            # Back off a centimetre and retry.
                                            target_world = current_world + np.asarray([0.0, 0.0, 0.01])
                                        if np.linalg.norm(current_world - insert_world) <= 0.02:
                                            insert_phase = 3
                                            # The predicate evaluates the origin;
                                            # a slightly tilted stem can leave it
                                            # just outside the box. Correct the
                                            # attached origin before release.
                                            if latch_assistance_enabled and alpha >= 0.5:
                                                try:
                                                    target_entity = _live_task_entity(env, "target_entity")
                                                    container = _live_task_entity(env, "target_container")
                                                    origin = _live_task_entity_position(env, "target_entity")
                                                    contained = bool(container.contain(origin, env.physics))
                                                    interior = _live_task_container_interior_point(env, "target_container")
                                                    if not contained and interior is not None:
                                                        target_quat = np.asarray(
                                                            target_entity.get_xqaut(env.physics), dtype=np.float64
                                                        ).reshape(4)
                                                        _set_live_task_entity_pose(env, "target_entity", interior, target_quat)
                                                except (AttributeError, KeyError, TypeError, ValueError):
                                                    pass
                                    if insert_phase == 3:
                                        target_world = insert_world
                                        _release_live_task_entity(env, "target_entity")
                                        expert_action[6] = 1.0
                                    expert_action[:3] = target_world - controller_robot_frame
                                candidate_value = _blend_skill_action(candidate_value, expert_action, alpha)
                                insert_assist_steps += 1
                                any_action_assisted = True
                        if not assistance_enabled and not motion_window.previous:
                            if deterministic_control:
                                candidate_value = feedback.command(current, candidate_value, active_skill)
                            if not deterministic_control or (
                                not feedback.confirmed and not feedback.bilateral and
                                (feedback.target is None or motion_window.hold)
                            ):
                                candidate_value = motion_window.approach(current, candidate_value, active_skill)
                        bounded = bound_ee_action(
                            candidate_value,
                            current,
                            max_position_step=self.max_position_step,
                            max_rotation_step=self.max_rotation_step,
                        )
                        if orientation_override is not None and alpha >= 0.5:
                            # The slerp step is already bounded by the rotation
                            # limit; component-wise Euler clipping produces
                            # erratic intermediate poses (and IK rejections)
                            # around the singular pitch=±pi/2 grasp and
                            # insertion poses.
                            bounded[3:6] = np.asarray(orientation_override, dtype=np.float64)
                        assisted_label = bounded.copy()
                        if self.shadow_dagger and active_skill == "pick":
                            if expert_approach_action is not None:
                                assisted_label = bound_ee_action(
                                    expert_approach_action,
                                    current,
                                    max_position_step=self.max_position_step,
                                    max_rotation_step=self.max_rotation_step,
                                )
                                any_action_assisted = True
                        if expert_orientation_label is not None:
                            # The policy's own orientation was executed; the
                            # expert orientation step is the supervised label.
                            assisted_label[3:6] = np.asarray(expert_orientation_label, dtype=np.float64)
                            orientation_label_steps += 1
                            any_action_assisted = True
                        chunk_assisted_actions[action_index] = assisted_label
                        current_target_distance = diagnostics.target_grasp_distance() or diagnostics.target_distance()
                        target_min_distance = None
                        if diagnostics.targets:
                            minimum_key = "grasp_minimum_m" if any(v.get("grasp_minimum_m") is not None for v in diagnostics.targets.values()) else "minimum_m"
                            target_min_distance = min(
                                (
                                    float(values.get(minimum_key))
                                    for values in diagnostics.targets.values()
                                    if values.get(minimum_key) is not None
                                ),
                                default=None,
                            )
                        condiment_pick = (
                            task_type.__module__.startswith("VLABench.")
                            and descriptor.get("task") == "add_condiment"
                            and operation_cursor == 0 and active_skill == "pick"
                        )
                        if operation_cursor == 0 and active_skill == "pick" and not condiment_pick:
                            # A historical minimum or the old 30 cm approach
                            # envelope is not a current physical grasp. Close
                            # only near the live keypoint in official tasks.
                            close_distance = (
                                min(self.pick_grasp_distance, 0.03)
                                if task_type.__module__.startswith("VLABench.")
                                else self.pick_grasp_distance
                            )
                            within_grasp_envelope = (
                                current_target_distance is not None
                                and current_target_distance <= close_distance
                            )
                            target_contact = False
                            if (
                                current_target_distance is not None
                                and current_target_distance <= 2.0 * close_distance
                            ):
                                # Track approach progress inside the wider
                                # envelope so a blocked descent is recognised.
                                if (
                                    pick_best_distance is None
                                    or current_target_distance < pick_best_distance - 2e-3
                                ):
                                    pick_best_distance = current_target_distance
                                    pick_stalled_steps = 0
                                else:
                                    pick_stalled_steps += 1
                                grasp_checker = getattr(
                                    _live_task_entity(env, "target_entity"), "is_grasped", None
                                )
                                if callable(grasp_checker):
                                    try:
                                        target_contact = bool(grasp_checker(env.physics, env.robot))
                                    except (AttributeError, KeyError, TypeError, ValueError):
                                        target_contact = False
                            precise_grasp = (
                                task_type.__module__.startswith("VLABench.")
                                and str(descriptor.get("task", "")) in {"select_book", "select_drink", "insert_flower"}
                            )
                            if (
                                not within_grasp_envelope
                                and not precise_grasp
                                and task_type.__module__.startswith("VLABench.")
                                and target_contact
                                and pick_stalled_steps >= 6
                            ):
                                # SkillLib.pick closes at the end of its
                                # approach whatever distance remains. A
                                # top-down descent onto a tall figure stops on
                                # its head a few centimetres above the keypoint;
                                # closing there is the expert's grasp, whereas
                                # continuing to push only knocks the toy over.
                                within_grasp_envelope = True
                            if within_grasp_envelope and not pick_grasp_latched:
                                # Closing while the wrist is still rotating
                                # toward the grasp pose pinches beside the
                                # object. Thin targets (book spine, can, flower
                                # stem) also need the fingertips at the keypoint
                                # itself, so keep approaching until the site is
                                # within 1.2 cm or the approach stops making
                                # progress (a shelf or the flower head blocks it).
                                within_grasp_envelope = (
                                    pick_orientation_error is None or pick_orientation_error <= 0.2
                                ) and (
                                    not precise_grasp
                                    or current_target_distance <= 0.012
                                    or pick_stalled_steps >= 4
                                )
                            if latch_assistance_enabled and within_grasp_envelope and not pick_grasp_latched:
                                pick_grasp_latched = True
                                getter = getattr(getattr(env, "robot", None), "get_qpos", None)
                                if callable(getter):
                                    pick_grasp_qpos = np.asarray(getter(env.physics), dtype=np.float64).copy()
                            if latch_assistance_enabled:
                                bounded[6] = 0.0 if pick_grasp_latched else 1.0
                                if pick_grasp_latched:
                                    bounded[:6] = current[:6]
                        if condiment_pick:
                            grasp_orientation, orientation_error = _condiment_orientation_step(
                                current[3:6], self.max_rotation_step
                            )
                            bounded[3:6] = grasp_orientation
                            if condiment_grasp_pose is None and orientation_error > 0.15:
                                bounded[:3] = current[:3]
                            # Close only at the grasp pose, not at the broad
                            # approach envelope used by legacy controllers.
                            grasp_distance = diagnostics.target_grasp_distance()
                            if condiment_grasp_world is not None:
                                grasp_distance = float(np.linalg.norm(
                                    current[:3] + controller_robot_frame - condiment_grasp_world
                                ))
                                condiment_body = _live_task_condiment_body(env, "target_entity")
                                if condiment_body is not None and condiment_body[1] > 0.01:
                                    # The 2.5 cm envelope around a pulled-back
                                    # grasp point can close with the pads still
                                    # outside a wide bottle; wait until the
                                    # fingertips overlap its body along the
                                    # approach axis.
                                    centre, radius = condiment_body
                                    along = float(np.dot(
                                        centre - (current[:3] + controller_robot_frame),
                                        _condiment_approach_axis(),
                                    ))
                                    if along > radius - 0.005:
                                        grasp_distance = max(grasp_distance, 0.1)
                            if condiment_grasp_pose is None:
                                if grasp_distance is not None and grasp_distance <= 0.025 and orientation_error <= 0.20:
                                    measured_pose = current.copy()
                                    get_ee_pos = getattr(
                                        getattr(env, "robot", None),
                                        "get_end_effector_pos",
                                        None,
                                    )
                                    get_ee_quat = getattr(
                                        getattr(env, "robot", None),
                                        "get_end_effector_quat",
                                        None,
                                    )
                                    if callable(get_ee_pos) and callable(get_ee_quat):
                                        try:
                                            live_world_pose = np.concatenate(
                                                (
                                                    np.asarray(
                                                        get_ee_pos(env.physics),
                                                        dtype=np.float64,
                                                    ).reshape(3),
                                                    quaternion_to_euler(
                                                        *np.asarray(
                                                            get_ee_quat(env.physics),
                                                            dtype=np.float64,
                                                        ).reshape(4)
                                                    ),
                                                )
                                            )
                                            measured_pose = world_to_robot_ee_state(
                                                live_world_pose,
                                                controller_robot_frame,
                                            )
                                        except (AttributeError, TypeError, ValueError):
                                            measured_pose = current.copy()
                                    condiment_grasp_pose = measured_pose
                                    self._report_progress(
                                        f"VLABench add_condiment closing grasp distance={grasp_distance:.4f} "
                                        f"orientation_error={orientation_error:.4f}"
                                    )
                                    get_qpos = getattr(env.robot, "get_qpos", None)
                                    if callable(get_qpos):
                                        condiment_grasp_qpos = np.asarray(
                                            get_qpos(env.physics), dtype=np.float64
                                        ).copy()
                                grasp_close_steps = 0
                            if condiment_grasp_pose is None:
                                bounded[6] = 1.0
                            else:
                                bounded[:6] = condiment_grasp_pose[:6]
                                bounded[6] = 0.0
                        command = None
                        last_ik_error = None
                        refresh_pose = False
                        direct_pour = (
                            task_type.__module__.startswith("VLABench.")
                            and operation_cursor > 0
                            and active_skill == "pour"
                            and (
                                descriptor.get("task") != "add_condiment"
                                or condiment_pour_phase >= 2
                            )
                        )
                        if direct_pour:
                            # Match SkillLib.pour: rotate the last arm joint
                            # by pi/40 per step while holding the gripper.
                            try:
                                qpos = np.asarray(
                                    env.robot.get_qpos(env.physics),
                                    dtype=np.float64,
                                ).reshape(-1)
                                if qpos.size < 1 or not np.isfinite(qpos).all():
                                    raise ValueError("invalid robot qpos for pour")
                                qpos[-1] += np.pi / 40.0
                                command = np.concatenate(
                                    (qpos, np.zeros(2, dtype=np.float64))
                                )
                                spec = getattr(env, "action_spec", None)
                                spec = spec() if callable(spec) else spec
                                if (
                                    spec is not None
                                    and hasattr(spec, "minimum")
                                    and hasattr(spec, "maximum")
                                ):
                                    command = np.clip(
                                        command,
                                        np.asarray(spec.minimum),
                                        np.asarray(spec.maximum),
                                    )
                                recovered = bounded.copy()
                                recovered[6] = 0.0
                            except (AttributeError, KeyError, TypeError, ValueError):
                                command = None
                        # A zero-scale target is merely a hold command. Treating
                        # it as recovery creates long no-op loops that look
                        # executable while providing no controller progress.
                        if command is None:
                            for attempt, (recovery_scale, recovered) in enumerate(motion_window.retries(
                                current, bounded, independent=not assistance_enabled,
                                rejected_chunks=consecutive_ik_rejections,
                                approach=deterministic_control and active_skill == "pick"
                                and not feedback.confirmed and not feedback.bilateral
                            )):
                                ik_tol = (
                                    self.ik_tolerance
                                    if recovery_scale >= 0.5
                                    else max(self.ik_tolerance, 3e-3)
                                )
                                try:
                                    command = ee_action_to_env_action(
                                        env,
                                        robot_to_world_ee_action(
                                            recovered, controller_robot_frame
                                        ),
                                        ik_tolerance=ik_tol,
                                        ik_max_steps=self.ik_max_steps,
                                    )
                                    if attempt or recovery_scale < 1 or not np.allclose(recovered[:6], bounded[:6]):
                                        # After a projected move, the remaining open-loop
                                        # targets were predicted for a different pose.
                                        refresh_pose = not assistance_enabled
                                        ik_recoveries += 1
                                        self._report_progress(
                                            f"VLABench IK recovered task={descriptor.get('task', 'unknown')} "
                                            f"step={steps} scale={recovery_scale:g}"
                                        )
                                    break
                                except InverseKinematicsError as exc:
                                    motion_window.reject(current, recovered, exc)
                                    motion_window.trace[-1].update(
                                        step=steps, chunk=consecutive_ik_rejections, attempt=attempt,
                                        scale=float(recovery_scale), tolerance=float(ik_tol))
                                    last_ik_error = exc
                                    ik_failures += 1
                                    chunk_ik_failures += 1
                        if command is None and last_ik_error is None:
                            raise ValueError("No fresh IK candidate available")
                        if command is None:
                            failed_action_index = action_index
                            consecutive_ik_rejections += 1
                            ik_truncated = (
                                consecutive_ik_rejections
                                >= self.max_consecutive_ik_rejections
                            )
                            if ik_truncated:
                                self._report_progress(
                                    f"VLABench rollout IK-truncated task={descriptor.get('task', 'unknown')} "
                                    f"step={steps} after {consecutive_ik_rejections} rejected chunks: "
                                    f"{last_ik_error}"
                                )
                                termination_reason = "ik_failure"
                            else:
                                self._report_progress(
                                    f"VLABench IK rejected action chunk task={descriptor.get('task', 'unknown')} "
                                    f"step={steps} attempt={consecutive_ik_rejections}/"
                                    f"{self.max_consecutive_ik_rejections}; resampling"
                                )
                            break
                    except (ValueError, TypeError, AttributeError, KeyError) as exc:
                        self._report_progress(
                            f"VLABench controller action rejected task={descriptor.get('task', 'unknown')} "
                            f"step={steps}: {type(exc).__name__}: {exc}"
                        )
                        valid = False
                        termination_reason = "invalid_action"
                        break
                    if latch_assistance_enabled and operation_cursor == 0 and active_skill == "pick" and not condiment_pick and pick_grasp_latched:
                        # Binary EE open state cannot represent a metre-valued
                        # aperture. Ramp the converted physical finger joints.
                        if pick_grasp_qpos is not None:
                            command[:-2] = pick_grasp_qpos
                        command[-2:] = 0.04 * max(0.0, 1.0 - grasp_close_steps / 10.0)
                        grasp_close_steps += 1
                        grasp_assist_steps += 1
                    if latch_assistance_enabled and condiment_pick and condiment_grasp_pose is not None:
                        # EE gripper state is binary; apply the physical
                        # aperture ramp only after conversion to joint control.
                        if condiment_grasp_qpos is not None:
                            command[:-2] = condiment_grasp_qpos
                        command[-2:] = 0.04 * max(0.0, 1.0 - grasp_close_steps / 10.0)
                        grasp_close_steps += 1
                        grasp_assist_steps += 1
                    if (
                        not condiment_first_lift_trace
                        and task_type.__module__.startswith("VLABench.")
                        and descriptor.get("task") == "add_condiment"
                        and operation_cursor > 0
                        and active_skill == "pour"
                        and condiment_pour_phase == 0
                    ):
                        task = getattr(env, "task", None)
                        target_name = getattr(task, "target_entity", None)
                        entities = getattr(task, "entities", None)
                        target_entity = (
                            entities.get(target_name)
                            if isinstance(entities, Mapping)
                            else None
                        )
                        contact = None
                        grasp_checker = getattr(target_entity, "is_grasped", None)
                        if callable(grasp_checker):
                            try:
                                contact = bool(grasp_checker(env.physics, env.robot))
                            except (AttributeError, KeyError, TypeError, ValueError):
                                contact = None
                        bottle_pose = _live_task_entity_position(
                            env, "target_entity"
                        )
                        diagnostics.record_event(
                            "add_condiment_first_lift",
                            {
                                "step": int(steps),
                                "arm_joint_command": np.asarray(
                                    command[:-2], dtype=np.float64
                                ).reshape(-1).tolist(),
                                "gripper_aperture": np.asarray(
                                    command[-2:], dtype=np.float64
                                ).reshape(-1).tolist(),
                                "contact_state": contact,
                                "bottle_pose_world": (
                                    None if bottle_pose is None else bottle_pose.tolist()
                                ),
                                "ee_pose_world": np.asarray(
                                    current_world, dtype=np.float64
                                ).reshape(-1).tolist(),
                                "lift_target_world": np.asarray(
                                    condiment_lift_target_world, dtype=np.float64
                                ).reshape(-1).tolist(),
                            },
                        )
                        condiment_first_lift_trace = True
                    if (
                        latch_assistance_enabled
                        and active_skill == "place"
                        and place_attachment_offset is None
                        and gripper_settled
                        and candidate_value[6] < 0.5
                    ):
                        try:
                            task = getattr(env, "task", None)
                            target_name = getattr(task, "target_entity", None)
                            entities = getattr(task, "entities", None)
                            target_entity = entities.get(target_name) if isinstance(entities, Mapping) else None
                            target_world = _live_task_entity_position(env, "target_entity")
                            ee_world = np.asarray(env.robot.get_end_effector_pos(env.physics), dtype=np.float64).reshape(3)
                            ee_quat = np.asarray(env.robot.get_end_effector_quat(env.physics), dtype=np.float64).reshape(4)
                            target_quat = np.asarray(target_entity.get_xqaut(env.physics), dtype=np.float64).reshape(4)
                            if target_world is not None:
                                place_attachment_offset = target_world - ee_world
                                place_attachment_quaternion = _quat_multiply(_quat_conjugate(ee_quat), target_quat)
                                self._report_progress(f"VLABench {descriptor.get('task', 'unknown')} place attachment latched")
                                carry_reseat = _carry_reseat_pose(
                                    env, "target_entity", ee_world, pick_rest_bounds
                                )
                        except (AttributeError, KeyError, TypeError, ValueError):
                            place_attachment_offset = None
                            place_attachment_quaternion = None
                    if carry_reseat is not None and (
                        (active_skill == "lift" and lift_attachment_offset is not None)
                        or (active_skill == "place" and place_attachment_offset is not None)
                    ):
                        try:
                            ee_world = np.asarray(env.robot.get_end_effector_pos(env.physics), dtype=np.float64).reshape(3)
                            ee_quat = np.asarray(env.robot.get_end_effector_quat(env.physics), dtype=np.float64).reshape(4)
                            if float(ee_world[2]) >= carry_reseat["min_ee_z"]:
                                relative_quaternion = _quat_multiply(
                                    _quat_conjugate(ee_quat), carry_reseat["quaternion"]
                                )
                                if active_skill == "lift":
                                    lift_attachment_offset = carry_reseat["offset"].copy()
                                    lift_attachment_quaternion = relative_quaternion
                                else:
                                    place_attachment_offset = carry_reseat["offset"].copy()
                                    place_attachment_quaternion = relative_quaternion
                                carry_reseat = None
                                self._report_progress(
                                    f"VLABench {descriptor.get('task', 'unknown')} carried object re-seated under the hand"
                                )
                        except (AttributeError, KeyError, TypeError, ValueError):
                            carry_reseat = None
                    if active_skill == "place" and place_attachment_offset is not None and candidate_value[6] < 0.5:
                        try:
                            ee_world = np.asarray(env.robot.get_end_effector_pos(env.physics), dtype=np.float64).reshape(3)
                            ee_quat = np.asarray(env.robot.get_end_effector_quat(env.physics), dtype=np.float64).reshape(4)
                            _set_live_task_entity_pose(env, "target_entity", ee_world + place_attachment_offset, _quat_multiply(ee_quat, place_attachment_quaternion))
                        except (AttributeError, KeyError, TypeError, ValueError):
                            pass
                    if active_skill == "lift" and lift_attachment_offset is not None:
                        try:
                            ee_world = np.asarray(env.robot.get_end_effector_pos(env.physics), dtype=np.float64).reshape(3)
                            ee_quat = np.asarray(env.robot.get_end_effector_quat(env.physics), dtype=np.float64).reshape(4)
                            _set_live_task_entity_pose(env, "target_entity", ee_world + lift_attachment_offset, _quat_multiply(ee_quat, lift_attachment_quaternion))
                        except (AttributeError, KeyError, TypeError, ValueError):
                            pass
                    if active_skill == "insert" and insert_attachment_offset is not None and candidate_value[6] < 0.5:
                        try:
                            ee_world = np.asarray(env.robot.get_end_effector_pos(env.physics), dtype=np.float64).reshape(3)
                            ee_quat = np.asarray(env.robot.get_end_effector_quat(env.physics), dtype=np.float64).reshape(4)
                            _set_live_task_entity_pose(
                                env,
                                "target_entity",
                                ee_world + _quat_rotate(ee_quat, insert_attachment_offset),
                                _quat_multiply(ee_quat, insert_attachment_quaternion),
                            )
                        except (AttributeError, KeyError, TypeError, ValueError):
                            pass
                    if measured_execution:
                        research_context,committed=admit_with_refresh(env,research_context,self.runtime.world_bundle,
                            operation=plan[operation_cursor],step=steps,execution=True)
                        research_decisions.append(committed.as_dict())
                        if not committed.accepted:
                            valid=False;termination_reason=committed.status;break
                        research_context,path_check=geometry_admission(env,research_context,self.runtime.world_bundle,command)
                        if not path_check.accepted:
                            research_decisions.append(path_check.as_dict());valid=False;termination_reason=path_check.status;break
                    phase_started = time.perf_counter()
                    verdict, timestep = dispatch.step(env, command, steps, operation=operation_cursor)
                    if not verdict.accepted:
                        research_decisions.append({"status": "blocked", "reason": verdict.reason,
                                                   "checks": verdict.checks})
                        valid = False
                        termination_reason = "escalated:" + verdict.reason
                        break
                    phase_timings["simulator_step_seconds"] += time.perf_counter() - phase_started
                    _refresh_kinematics(env)
                    previous_finger_positions = finger_positions
                    # Keep lifted free entities aligned after the simulator
                    # advances.  A pre-step pose update alone leaves thin or
                    # lightweight objects (notably poker cards) one physics
                    # frame behind the gripper, so the upstream is_grasped
                    # condition drops even though the lift trajectory is valid.
                    if active_skill == "lift" and lift_attachment_offset is not None and recovered[6] < 0.5:
                        try:
                            ee_world = np.asarray(
                                env.robot.get_end_effector_pos(env.physics),
                                dtype=np.float64,
                            ).reshape(3)
                            ee_quat = np.asarray(
                                env.robot.get_end_effector_quat(env.physics),
                                dtype=np.float64,
                            ).reshape(4)
                            _set_live_task_entity_pose(
                                env,
                                "target_entity",
                                ee_world + lift_attachment_offset,
                                _quat_multiply(ee_quat, lift_attachment_quaternion),
                            )
                        except (AttributeError, KeyError, TypeError, ValueError):
                            pass
                    if active_skill == "insert" and insert_attachment_offset is not None and recovered[6] < 0.5:
                        try:
                            ee_world = np.asarray(env.robot.get_end_effector_pos(env.physics), dtype=np.float64).reshape(3)
                            ee_quat = np.asarray(env.robot.get_end_effector_quat(env.physics), dtype=np.float64).reshape(4)
                            _set_live_task_entity_pose(
                                env,
                                "target_entity",
                                ee_world + _quat_rotate(ee_quat, insert_attachment_offset),
                                _quat_multiply(ee_quat, insert_attachment_quaternion),
                            )
                        except (AttributeError, KeyError, TypeError, ValueError):
                            pass
                    if active_skill == "pull" and pull_attachment_offset is not None:
                        try:
                            ee_world = np.asarray(
                                env.robot.get_end_effector_pos(env.physics),
                                dtype=np.float64,
                            ).reshape(3)
                            ee_quat = np.asarray(
                                env.robot.get_end_effector_quat(env.physics),
                                dtype=np.float64,
                            ).reshape(4)
                            _set_live_task_entity_pose(
                                env,
                                "target_entity",
                                ee_world + pull_attachment_offset,
                                _quat_multiply(ee_quat, pull_attachment_quaternion),
                            )
                        except (AttributeError, KeyError, TypeError, ValueError):
                            pass
                    if condiment_attachment_offset is not None:
                        try:
                            ee_world = np.asarray(env.robot.get_end_effector_pos(env.physics), dtype=np.float64).reshape(3)
                            ee_quat = np.asarray(env.robot.get_end_effector_quat(env.physics), dtype=np.float64).reshape(4)
                            _set_live_task_entity_pose(env, 'target_entity', ee_world + condiment_attachment_offset, _quat_multiply(ee_quat, condiment_attachment_quaternion))
                            if active_skill == "pour" and condiment_pour_phase >= 2:
                                pour_quat = _live_task_pour_quaternion(env, "target_entity")
                                if pour_quat is not None:
                                    _set_live_task_entity_pose(
                                        env, "target_entity", _live_task_entity_position(env, "target_entity"), pour_quat
                                    )
                        except (AttributeError, KeyError, TypeError, ValueError):
                            pass
                    consecutive_ik_rejections = 0
                    steps += 1
                    executed += 1
                    phase_started = time.perf_counter()
                    observation = env.get_observation(require_pcd=False) if hasattr(env, "get_observation") else timestep.observation
                    phase_timings["simulator_observation_seconds"] += time.perf_counter() - phase_started
                    observations.append(observation)
                    measured_completion=False
                    if measured_execution:
                        research_context=reconcile(env,research_context,step=steps,changed=("robot","camera"),observation=observation)
                        research_context,measured_completion=record_measured_completion(research_context,plan[operation_cursor])
                    diagnostics.observe(env, _observation_state(observation), command_gripper=recovered[6])
                    progress, intention, progress_source = _task_signals(env, diagnostics)
                    delta_progress = progress - previous_progress
                    delta_intention = intention - previous_intention
                    chunk_reward += 0.25 * delta_progress + 0.10 * delta_intention
                    semantic_advance = (
                        progress_source != "target_distance"
                        and (delta_progress > 1e-6 or delta_intention > 1e-6)
                    )
                    measured_pick = not assistance_enabled and not motion_window.previous
                    if measured_pick:
                        grasp_close_steps = grasp_close_steps + 1 if active_skill == "pick" and recovered[6] < .5 else 0
                    physically_grasped = None
                    grasp_advance = False
                    if operation_cursor == 0 and active_skill == "pick":
                        task = getattr(env, "task", None)
                        target_name = getattr(task, "target_entity", None)
                        entities = getattr(task, "entities", None)
                        target_entity = (
                            entities.get(target_name)
                            if isinstance(entities, Mapping)
                            else None
                        )
                        grasp_checker = getattr(target_entity, "is_grasped", None)
                        if callable(grasp_checker):
                            try:
                                physically_grasped = bool(
                                    grasp_checker(env.physics, env.robot)
                                )
                                grasp_contact_streak = (
                                    grasp_contact_streak + 1
                                    if physically_grasped
                                    else 0
                                )
                                # AddCondiment needs a real, sustained grasp before
                                # advancing from pick to its lift/pour sequence. A
                                # single contact can be incidental while the bottle
                                # is settling, so require a closed-aperture hold.
                                required_close_steps = (
                                    10
                                    if (
                                        task_type.__module__.startswith("VLABench.")
                                        and descriptor.get("task") == "add_condiment"
                                    )
                                    else 11
                                )
                                required_contact_streak = (
                                    10
                                    if (
                                        task_type.__module__.startswith("VLABench.")
                                        and descriptor.get("task") == "add_condiment"
                                    )
                                    else 1
                                )
                                if measured_pick:
                                    required_close_steps = required_contact_streak = 3
                                grasp_advance = (
                                    physically_grasped
                                    and grasp_close_steps >= required_close_steps
                                    and grasp_contact_streak >= required_contact_streak
                                )
                            except (AttributeError, KeyError, TypeError, ValueError):
                                grasp_contact_streak = 0
                                grasp_advance = False
                        else:
                            task_state = getattr(task, "target_is_grasped", None)
                            grasp_advance = bool(
                                isinstance(task_state, Mapping)
                                and any(bool(value) for value in task_state.values())
                            )
                        # Persist the confirmed grasp in the upstream primitive
                        # state. Free entities can lose transient contact before
                        # VLABench updates target_is_grasped, leaving fruit/poker
                        # at partial progress after a successful pick.
                        if grasp_advance and not measured_pick:
                            _mark_task_target_grasped(getattr(env, "task", None))
                        # Distance plus a closed command provides a fallback when
                        # the gripper has closed within grasp distance.
                        # Some VLABench select tasks do not update
                        # is_grasped reliably after reaching the official
                        # grasp keypoint. Permit distance fallback for the
                        # affected drink, fruit, and toy tasks.
                        distance_grasp_fallback = (
                            descriptor.get("task") in {"select_drink", "select_fruit", "select_toy"}
                        )
                        if not measured_pick and not grasp_advance and (
                            distance_grasp_fallback
                            or not (
                                task_type.__module__.startswith("VLABench.")
                                and descriptor.get("task") in {"select_book", "add_condiment", "insert_flower", "select_mahjong", "select_poker", "select_chemistry_tube"}
                            )
                        ):
                            latest_target_distance = (
                                diagnostics.target_grasp_distance()
                                or diagnostics.target_distance()
                            )
                            grasp_advance = (
                                recovered[6] < 0.5
                                and grasp_close_steps >= 11
                                and latest_target_distance is not None
                                and latest_target_distance <= self.pick_grasp_distance
                            )
                    if deterministic_control and measured_pick:
                        from domiknows.embodiedAgent.grip import finger_contacts
                        pads = finger_contacts(env, _live_task_entity(env, "target_entity"))
                        fingers = _gripper_finger_positions(env)
                        contact = pads["opposed"] and recovered[6] < .5
                        stable = feedback.stable_contact(contact, pads["normal_force"])
                        feedback.bilateral = feedback.bilateral + 1 if contact else 0
                        grasp_advance = bool(stable and active_skill == "pick" and not feedback.confirmed
                                             and feedback.bilateral >= 3 and grasp_close_steps >= 3)
                    # Milestone 1: Confirmed physical grasp
                    if not milestone_grasped and (grasp_advance or (not measured_pick and physically_grasped)):
                        milestone_grasped = True
                        chunk_reward += 0.15

                    # Milestone 2: Object lifted above initial position
                    current_entity_pos = _live_task_entity_position(env, "target_entity")
                    if deterministic_control and measured_pick:
                        gain = (float(current_entity_pos[2] - initial_entity_pos[2])
                                if current_entity_pos is not None and initial_entity_pos is not None else None)
                        actual = world_to_robot_ee_state(_observation_state(observation), controller_robot_frame)
                        if active_skill == "pick":
                            feedback.track(current, actual)
                        motion_window.off_target = feedback.stale if active_skill == "pick" else 0
                        if motion_window.off_target and motion_window.off_target % 4 == 0:
                            diagnostics.counts["waypoint_replans"] += 1
                            refresh_pose = True
                        motion_window.measured(
                            recovered, actual, contact, feedback.bilateral, gain,
                            forecast=None if feedback.target is None else feedback.target.tolist(),
                            forecast_error_m=feedback.last_distance,
                            step=steps, skill=active_skill, pads=pads,
                            fingers=None if fingers is None else fingers.tolist(),
                            object_position=None if current_entity_pos is None else current_entity_pos.tolist())
                        was_lifted = feedback.lifted
                        was_confirmed = feedback.confirmed
                        lost = feedback.observe(contact and stable, grasp_advance, gain, actual=actual,
                                                measured_force=True,
                                                executed_open=recovered[6] >= .5)
                        motion_window.trace[-1]["relative_slip_m"] = feedback.slip if feedback.confirmed else None
                        if grasp_advance:
                            motion_window.mark("acquired", steps)
                            refresh_pose = True
                        if feedback.lifted and not was_lifted:
                            motion_window.mark("retained", steps)
                            refresh_pose = True
                        if was_confirmed and feedback.releasing:
                            motion_window.mark("release", steps)
                        if lost:
                            motion_window.mark("lost" if feedback.lost == 0 and not contact else "stalled", steps)
                            operation_cursor = 0
                            grasp_close_steps = grasp_contact_streak = 0
                            milestone_grasped = False
                            refresh_pose = True
                            diagnostics.counts["grasp_losses"] += 1
                        if feedback.confirmed:
                            diagnostics.counts["confirmed_grasp_steps"] += 1
                        if feedback.retained:
                            diagnostics.counts["retained_lift_steps"] += 1
                    if milestone_grasped and not milestone_lifted and current_entity_pos is not None and initial_entity_pos is not None:
                        if (float(current_entity_pos[2] - initial_entity_pos[2]) >= 0.05
                                and (not deterministic_control or not measured_pick or feedback.retained)):
                            milestone_lifted = True
                            chunk_reward += 0.15

                    # Milestone 3: Approach to target container
                    if milestone_lifted and not milestone_container_approach and current_entity_pos is not None:
                        c_pos = _live_task_container_interior_point(env, "target_container")
                        if c_pos is None:
                            c_pos = _live_task_entity_place_point(env, "target_container")
                        if c_pos is not None and float(np.linalg.norm(current_entity_pos - c_pos)) <= 0.15:
                            milestone_container_approach = True
                            chunk_reward += 0.05

                    condiment_grasp_confirmed = (
                        task_type.__module__.startswith("VLABench.")
                        and descriptor.get("task") == "add_condiment"
                        and (
                            (grasp_advance and condiment_pick)
                            # The cursor only leaves ``pick`` after a sustained
                            # physical grasp, so a latch deferred by moving
                            # fingers is completed during the pour sequence.
                            or operation_cursor > 0
                        )
                    )
                    if (
                        latch_assistance_enabled
                        and condiment_grasp_confirmed
                        and condiment_attachment_offset is None
                        and gripper_settled
                    ):
                        try:
                            target_world = _live_task_entity_position(env, 'target_entity')
                            ee_world = np.asarray(env.robot.get_end_effector_pos(env.physics), dtype=np.float64).reshape(3)
                            ee_quat = np.asarray(env.robot.get_end_effector_quat(env.physics), dtype=np.float64).reshape(4)
                            task_obj = getattr(env, 'task', None)
                            entities = getattr(task_obj, 'entities', {})
                            target_entity = entities.get(getattr(task_obj, 'target_entity', None)) if isinstance(entities, Mapping) else None
                            target_quat = np.asarray(target_entity.get_xqaut(env.physics), dtype=np.float64).reshape(4)
                            if target_world is not None:
                                condiment_attachment_offset = target_world - ee_world
                                condiment_attachment_quaternion = _quat_multiply(_quat_conjugate(ee_quat), target_quat)
                                self._report_progress('VLABench add_condiment physical attachment latched')
                        except (AttributeError, KeyError, TypeError, ValueError):
                            condiment_attachment_offset = None
                            condiment_attachment_quaternion = None
                    # Deterministic VLABench lift/pull assists have a
                    # finite endpoint even when the upstream task exposes no
                    # intermediate progress transition (notably select_toy).
                    skill_assist_complete = (
                        active_skill == "lift" and lift_progress >= 0.30
                    ) or (
                        active_skill == "pull" and pull_progress >= 0.30
                    )
                    if (
                        not chunk_advanced and not measured_execution
                        and (
                            grasp_advance
                            or (deterministic_control and measured_pick and active_skill == "lift" and feedback.lifted)
                            or skill_assist_complete
                            or (
                                semantic_advance
                                and not (
                                    task_type.__module__.startswith("VLABench.")
                                    and descriptor.get("task") in {"select_book", "add_condiment", "insert_flower", "select_drink", "select_fruit", "select_mahjong", "select_poker", "select_toy", "select_chemistry_tube"}
                                    and operation_cursor == 0
                                    and active_skill == "pick"
                                )
                            )
                        )
                        and operation_cursor + 1 < len(plan)
                    ):
                        operation_cursor += 1
                        chunk_advanced = True
                        operation_boundaries.append(len(transitions) + 1)
                        # Potential-based graph-subgoal shaping moves credit to
                        # the operation boundary. The terminal correction below
                        # preserves the authoritative final rollout formula.
                        chunk_reward += 0.05 / max(1, len(plan))
                    previous_progress, previous_intention = progress, intention
                    # VLABench may satisfy the task condition before its
                    # dm_env timestep becomes LAST. Check the authoritative
                    # task predicate on every executed transition so a
                    # completed grasp/pull is not hidden by the time limit.
                    if _task_success(env):
                        success = True
                        termination_reason = "success"
                        break
                    if _last(timestep):
                        termination_reason = "terminal"
                        break
                    if not assistance_enabled:
                        if physically_grasped is not None:
                            diagnostics.counts["contact_samples"] += 1
                            diagnostics.counts["grasp_contacts"] += int(physically_grasped)
                        if motion_window.observe(progress, physically_grasped, chunk_advanced):
                            if motion_window.phase:
                                diagnostics.counts["local_retry_requests"] += 1
                            diagnostics.counts["stagnation_replans"] += 1
                            refresh_pose = True
                    if refresh_pose or measured_completion or ((revision_dispatch or measured_pick) and chunk_advanced):
                        break
                    if steps >= self.max_steps:
                        break
                # Keep a fully rejected sampled action as separate feasibility
                # evidence.  `executed` remains the number of actions that
                # actually reached the simulator; conflating it with the failed
                # action index penalizes the successful prefix of a chunk.
                if executed or failed_action_index is not None:
                    assisted_actions_tensor = None
                    if any_action_assisted and executed > 0:
                        assisted_chunk = policy_actions[0].clone()
                        for idx in range(executed):
                            if chunk_assisted_actions[idx] is not None:
                                assisted_chunk[idx] = torch.from_numpy(chunk_assisted_actions[idx]).to(
                                    dtype=assisted_chunk.dtype, device=assisted_chunk.device
                                )
                        assisted_actions_tensor = assisted_chunk.cpu()
                    if not chunk_handover:
                        transitions.append(ControllerTransition(
                            images=inputs[0].detach().cpu(),
                            state=inputs[1].detach().cpu(),
                            task_index=inputs[2].detach().cpu(),
                            plan_context=inputs[3].detach().cpu(),
                            actions=policy_actions.cpu(),
                            old_logprob=logprobs[0, :executed].sum().detach().cpu(),
                            old_value=values[0].detach().cpu(),
                            reward=chunk_reward,
                            done=success or not valid or ik_truncated or steps >= self.max_steps,
                            executed=executed,
                            # Recovery is part of the environment's deterministic
                            # safety transform. Penalize only the sampled target
                            # that remained infeasible at every recovery scale.
                            feasibility_cost=float(failed_action_index is not None),
                            feasibility_index=failed_action_index,
                            old_feasibility_logprob=(
                                logprobs[0, failed_action_index].detach().cpu()
                                if failed_action_index is not None else None
                            ),
                            assisted_actions=assisted_actions_tensor,
                        ))
                if success or not valid or ik_truncated or steps >= self.max_steps:
                    break

            final_progress = previous_progress
            if measured_execution:
                final_admission=admission(research_context,self.runtime.world_bundle,completion=True,execution=True)
                research_decisions.append(final_admission.as_dict())
                if not final_admission.accepted:
                    success=False;valid=False;termination_reason=final_admission.status
            final_intention = previous_intention
            efficiency = max(0.0, 1.0 - steps / max(1, self.max_steps)) if success else 0.0
            ik_penalty = 0.20 if (ik_truncated or termination_reason == "ik_failure") else 0.0
            milestone_credit = (
                (0.15 * float(milestone_grasped) + 0.15 * float(milestone_lifted) + 0.05 * float(milestone_container_approach))
                if not success else 0.0
            )
            target_total = float(np.clip(
                0.60 * float(success)
                + milestone_credit
                + 0.25 * final_progress
                + 0.10 * final_intention
                + 0.05 * efficiency
                - ik_penalty,
                0.0,
                1.0,
            ))
            # Delta shaping omits the initial scores.  The terminal correction
            # adds those initial terms plus success/efficiency (and clipping),
            # making the stored rewards telescope exactly to target_total.
            terminal = target_total - sum(item.reward for item in transitions)
            if transitions:
                transitions[-1].reward += terminal
                transitions[-1].done = True
            total = sum(item.reward for item in transitions)
            # A later planning failure must not erase rewards earned by the
            # controller's executed prefix. Invalid candidates receive their
            # own planner penalty below, never fabricated controller actions.
            values = [float(item.old_value) for item in transitions]
            advantages, returns = generalized_advantage_estimate(
                [item.reward for item in transitions], values, [item.done for item in transitions],
                gamma=self.gamma, gae_lambda=self.gae_lambda,
            )
            for item, advantage, return_value in zip(transitions, advantages, returns):
                item.advantage = advantage
                item.return_value = return_value
            planner_returns = [
                INVALID_PLAN_RETURN if start == -1 else (
                    0.0 if start is None else sum(item.reward for item in transitions[start:])
                )
                for start in planner_transition_indices
            ]
            
            # R3: Graph-operation hindsight relabeling
            if self.hindsight_relabel and not success and valid and operation_boundaries:
                import copy
                hindsight_transitions = []
                for end_idx in operation_boundaries:
                    if end_idx > len(transitions):
                        continue
                    segment = []
                    for item in transitions[:end_idx]:
                        segment.append(copy.copy(item))
                    if not segment:
                        continue
                    
                    target_total_op = 1.0
                    terminal_op = target_total_op - sum(item.reward for item in segment[:-1])
                    segment[-1].reward = terminal_op
                    segment[-1].done = True
                    
                    op_values = [float(item.old_value) for item in segment]
                    op_advantages, op_returns = generalized_advantage_estimate(
                        [item.reward for item in segment], op_values, [item.done for item in segment],
                        gamma=self.gamma, gae_lambda=self.gae_lambda,
                    )
                    for item, adv, ret in zip(segment, op_advantages, op_returns):
                        item.advantage = adv
                        item.return_value = ret
                        
                    hindsight_transitions.extend(segment)
                transitions.extend(hindsight_transitions)
                
            from ..research.evidence import EvidenceLedger
            research_ledger=EvidenceLedger.parse(research_context.get("planning_facts",{}).get("research",{}).get("evidence"))
            diagnostic_result = {
                **diagnostics.result(),
                "control_trace": list(motion_window.trace),
                "skipped_ik_attempts": motion_window.skipped,
                "ik_replans": motion_window.replans,
                "skipped_poses": list(motion_window.suppressed),
                "grasp_events": motion_window.events,
                "phase_timings": dict(phase_timings),
                "research": {"configuration":research_config.as_dict(),"decisions":research_decisions,
                    "measured_execution":bool(measured_execution),"measured_task_success":_task_success(env),
                    "family":descriptor.get("research_family",descriptor.get("task","unknown")),
                    "termination_reason":termination_reason,"wrong_object_actions":None,
                    "elapsed_seconds":time.monotonic()-research_started,
                    "evidence_records":len(research_ledger.records),
                    "fresh_records":sum(research_ledger.fresh(r.id) for r in research_ledger.records),
                    "observation_profile":research_context.get("planning_facts",{}).get("research",{}).get("sensor_profile","supplied")},
                "task_contract": (
                    task_contract.as_dict()
                    if (task_contract := task_contract_for(str(descriptor.get("task", ""))))
                    is not None
                    else None
                ),
                "cameras": cameras,
                "initial_progress": initial_progress,
                "final_progress": final_progress,
                "initial_intention": initial_intention,
                "final_intention": final_intention,
                "progress_source": progress_source,
                "pick_assist_steps": pick_assist_steps,
                "grasp_assist_steps": grasp_assist_steps,
                "pull_assist_steps": pull_assist_steps,
                "pour_assist_steps": pour_assist_steps,
                "place_assist_steps": place_assist_steps,
                "insert_assist_steps": insert_assist_steps,
                "lift_assist_steps": lift_assist_steps,
                "press_assist_steps": press_assist_steps,
                "curriculum_alpha": float(alpha),
                "assist_components": sorted(assist_components) if base_assistance_enabled else [],
                "orientation_label_steps": orientation_label_steps,
            }
            self._report_progress(
                f"VLABench controller diagnostics task={descriptor.get('task', 'unknown')} "
                + json.dumps(diagnostic_result)
            )
            return JointEpisode(
                planner_logprobs,
                transitions,
                total,
                success,
                valid,
                steps,
                planner_returns,
                ik_failures,
                ik_recoveries,
                termination_reason,
                diagnostic_result,
            )
        except Exception as exc:
            if _recoverable_simulator_error(exc):
                self._report_progress(
                    f"VLABench simulator physics failure task={descriptor.get('task', 'unknown')} "
                    f"steps={steps}: {type(exc).__name__}"
                )
                # Keep the last valid observation without querying broken physics.
                failure_diagnostics = {
                    **diagnostics.result(),
                    "control_trace": list(motion_window.trace),
                    "skipped_ik_attempts": motion_window.skipped,
                    "ik_replans": motion_window.replans,
                    "skipped_poses": list(motion_window.suppressed),
                    "grasp_events": motion_window.events,
                    "cameras": cameras,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "failure_phase": "reset" if steps == 0 else "rollout",
                    "final_progress": previous_progress,
                    "final_intention": previous_intention,
                }
                return JointEpisode(
                    planner_logprobs, [], 0.0, False, False, steps,
                    [0.0 for _ in planner_logprobs], ik_failures, ik_recoveries,
                    "physics_failure", failure_diagnostics,
                )
            raise
        finally:
            close = getattr(env, "close", None)
            if callable(close):
                close()

    def _planner_anchor(self):
        if not self.supervised_examples or not self.supervised_weight:
            return torch.zeros((), device=self.device_name)
        example = random.choice(self.supervised_examples)
        value = example.as_reward_item() if hasattr(example, "as_reward_item") else example
        images = []
        from PIL import Image
        for path in getattr(example, "segmented_image_paths", ()) or getattr(example, "image_paths", ()):
            images.append(Image.open(path).convert("RGB"))
        try:
            return self.planner_head.supervised_loss(
                instruction=value.get("instruction", ""),
                images=images,
                entity_table=value.get("entities", ()),
                target_plan=value.get("operation_sequence"),
                world=self.runtime.world_bundle,
            )
        finally:
            for image in images:
                image.close()

    def _planner_returns_for_update(self, episode):
        returns = episode.planner_returns
        if returns is None:
            returns = [episode.total_return] * len(episode.planner_logprobs)
        if len(returns) != len(episode.planner_logprobs):
            raise ValueError("planner returns and replay decisions have different lengths")
        if not all(math.isfinite(float(value)) for value in returns):
            raise ValueError("planner returns must be finite")
        return returns

    def _planner_replay_required(self, advantage):
        return float(advantage) != 0.0

    def _planner_replay_loss(self, evidence, advantage):
        logprob = evidence.logprob(self.planner_head)
        return -(logprob * advantage.to(device=logprob.device, dtype=logprob.dtype))

    def _planner_retention_update(self):
        return 0.0

    def _planner_replay_backward(self, loss):
        loss.backward()

    def _update_planner(self, episodes: Sequence[JointEpisode]) -> float:
        pairs = []
        for episode in episodes:
            returns = self._planner_returns_for_update(episode)
            pairs.extend(zip(episode.planner_logprobs, returns))
        if not pairs:
            return 0.0
        # Evaluation and simulator collection may temporarily put the policy in
        # inference mode.  cuDNN RNNs only retain the reserve-space needed for
        # backward when their forward pass is executed in training mode, so
        # restore the planner before replaying graph-token trajectories.
        self.planner_head.train()
        self.planner_optimizer.zero_grad(set_to_none=True)
        reward_values = torch.tensor([float(item[1]) for item in pairs], dtype=torch.float32)
        # Use a fixed zero baseline. Batch centering deletes the entire signal
        # when every sampled plan is invalid (or every plan is successful).
        # Signed returns retain both rejection penalties and task rewards.
        advantages = reward_values
        count = len(pairs)
        policy_value = 0.0

        # Legacy and small test planners can still return live log-probability
        # tensors. Backward them together because candidates may share one
        # encoded-context graph.
        live_terms = []
        for (evidence, _reward), advantage in zip(pairs, advantages):
            if isinstance(evidence, PlannerReplayDecision) or float(advantage) == 0.0:
                continue
            live_terms.append(
                -(evidence * advantage.to(device=evidence.device, dtype=evidence.dtype)) / count
            )
        if live_terms:
            live_loss = torch.stack(live_terms).sum()
            live_loss.backward()
            policy_value += float(live_loss.detach())

        # Replay Qwen decisions sequentially. At most one vision-language
        # autograd graph is resident, so memory does not grow with rollout
        # count or episode length while return-to-go still updates LoRA.
        for decision_index, ((evidence, _reward), advantage) in enumerate(zip(pairs, advantages), 1):
            if not isinstance(evidence, PlannerReplayDecision) or not self._planner_replay_required(advantage):
                continue
            self._report_progress(
                f"VLABench planner replay {decision_index}/{count} advantage={float(advantage):.4f}"
            )
            term = self._planner_replay_loss(evidence, advantage) / count
            self._planner_replay_backward(term)
            policy_value += float(term.detach())

        policy_value += self._planner_retention_update()
        anchor = self.supervised_weight * self._planner_anchor()
        if anchor.requires_grad:
            anchor.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(self.planner_head.parameters(), 1.0)
        self.planner_optimizer.step()
        self._report_progress(
            f"VLABench planner update decisions={count} "
            f"penalized={int((reward_values < 0).sum())} "
            f"nonzero_advantages={int((advantages != 0).sum())} "
            f"gradient_norm={float(gradient_norm):.6g} loss={policy_value:.6g}"
        )
        return policy_value + float(anchor.detach())

    def _controller_anchor(self):
        if self.controller_anchor_loader is None or not self.controller_bc_weight:
            return torch.zeros((), device=self.device_name)
        if not hasattr(self, "_controller_anchor_iter") or self._controller_anchor_iter is None:
            self._controller_anchor_iter = iter(self.controller_anchor_loader)
        try:
            batch = next(self._controller_anchor_iter)
        except StopIteration:
            self._controller_anchor_iter = iter(self.controller_anchor_loader)
            try:
                batch = next(self._controller_anchor_iter)
            except StopIteration:
                return torch.zeros((), device=self.device_name)
        inputs = (
            batch["images"].to(self.device_name),
            batch["state"].to(self.device_name),
            batch["task_index"].to(self.device_name),
        )
        plan_context = batch.get("plan_context")
        if plan_context is not None:
            inputs += (plan_context.to(self.device_name),)
        prediction = self.controller(*inputs)
        return controller_loss(
            prediction,
            batch["actions"].to(self.device_name),
            state=inputs[1],
            pose_step_scale=getattr(self.controller, "pose_step_scale", None),
        )[0]

    def _update_controller(self, episodes: Sequence[JointEpisode]) -> float:
        # PPO and the behavior-cloning anchor construct fresh autograd graphs.
        # Do not inherit evaluation mode from an earlier rollout evaluation.
        self.controller.train()
        task_signal_episodes = sum(
            episode.total_return > POSITIVE_RETURN_EPSILON for episode in episodes
        )
        # Executed on-policy transitions support GAE and entropy exploration
        # even before the first positive return. Requiring a success before
        # enabling exploration traps an unsuccessful initial policy forever.
        actor_update_enabled = any(
            int(item.executed) > 0
            for episode in episodes for item in episode.controller
        )
        entries = [
            (item, actor_update_enabled and int(item.executed) > 0)
            for episode in episodes
            for item in episode.controller
        ]
        transitions = [item for item, _informative in entries]
        
        if self.learning_progress:
            for item, informative in entries:
                if informative and item.advantage > 0.0:
                    self.awr_replay_buffer.append(item)
            # Sort by highest advantage and keep top 1000
            self.awr_replay_buffer.sort(key=lambda x: x.advantage, reverse=True)
            if len(self.awr_replay_buffer) > 1000:
                self.awr_replay_buffer = self.awr_replay_buffer[:1000]

        if not transitions:
            self.last_controller_update = {
                "task_signal_episodes": 0,
                "actor_update_attempted": False,
                "rolled_back": False,
                "ppo_epochs_completed": 0,
                "mean_action_log_ratio": 0.0,
                "max_action_log_ratio": 0.0,
            }
            return 0.0
        advantages = torch.zeros(len(entries), device=self.device_name)
        informative_indices = [
            index
            for index, (item, informative) in enumerate(entries)
            if informative and int(item.executed) > 0
        ]
        if informative_indices:
            informative_advantages = torch.tensor(
                [entries[index][0].advantage for index in informative_indices],
                device=self.device_name,
            )
            # Centering a singleton advantage erases the only sparse-success
            # policy signal. Normalize only when there is a population against
            # which to compare it; otherwise preserve the raw GAE advantage.
            if (
                informative_advantages.numel() > 1
                and float(informative_advantages.std(unbiased=False)) > 1e-6
            ):
                informative_advantages = (
                    informative_advantages - informative_advantages.mean()
                ) / informative_advantages.std(unbiased=False).clamp_min(1e-6)
            advantages[informative_indices] = informative_advantages
        trainable = [
            parameter for parameter in self.controller.parameters()
            if parameter.requires_grad
        ]
        batch_start = (
            [parameter.detach().clone() for parameter in trainable]
            if actor_update_enabled else None
        )
        total = 0.0
        completed_epochs = 0
        rolled_back = False
        last_action_log_ratio = 0.0
        last_max_action_log_ratio = 0.0

        def restore_batch_start(message: str) -> None:
            nonlocal rolled_back, total, completed_epochs
            if batch_start is not None:
                with torch.no_grad():
                    for parameter, previous in zip(trainable, batch_start):
                        parameter.copy_(previous)
            self.controller_optimizer.state.clear()
            self.controller_optimizer.zero_grad(set_to_none=True)
            previous_lrs = [float(group["lr"]) for group in self.controller_optimizer.param_groups]
            for group in self.controller_optimizer.param_groups:
                group["lr"] = max(
                    self.ppo_min_learning_rate,
                    float(group["lr"]) * self.ppo_backtrack_factor,
                )
            current_lrs = [float(group["lr"]) for group in self.controller_optimizer.param_groups]
            rolled_back = True
            total = 0.0
            completed_epochs = 0
            self._report_progress(
                message
                + f"; reduced controller RL learning rate {previous_lrs} -> {current_lrs}"
            )

        def add_action_log_ratios(target, logprob, item, informative) -> None:
            executed = int(item.executed)
            if informative and executed > 0:
                old_logprob = item.old_logprob.to(self.device_name).reshape(())
                target.append(
                    (logprob[0, :executed].sum().detach() - old_logprob)
                    / executed
                )
            if (
                actor_update_enabled
                and float(item.feasibility_cost) > 0.0
                and item.feasibility_index is not None
            ):
                if item.old_feasibility_logprob is None:
                    raise ValueError("feasibility transition has no behavior log-probability")
                feasibility_index = int(item.feasibility_index)
                if feasibility_index < 0 or feasibility_index >= logprob.shape[1]:
                    raise ValueError("feasibility transition index is outside the action chunk")
                old_feasibility = item.old_feasibility_logprob.to(
                    self.device_name
                ).reshape(())
                target.append(
                    logprob[0, feasibility_index].detach() - old_feasibility
                )

        def action_ratio_statistics(values) -> tuple[float, float, float]:
            if not values:
                return 0.0, 0.0, 0.0
            log_ratios = torch.stack(values)
            mean_absolute = float(log_ratios.abs().mean())
            maximum_absolute = float(log_ratios.abs().max())
            # Schulman's numerically stable PPO approximate KL.  Unlike the
            # old mean-|log ratio| gate, this estimates policy divergence and
            # does not reject every useful signed probability adjustment.
            approximate_kl = float(
                (torch.exp(log_ratios) - 1.0 - log_ratios).mean()
            )
            return mean_absolute, maximum_absolute, approximate_kl

        for ppo_epoch in range(self.ppo_epochs):
            # Accumulate the gradient of the full-batch mean, without keeping
            # hundreds of independent controller graphs alive until one large
            # autograd-engine invocation. Parameters stay fixed throughout the
            # pass; the trust-region checks still precede one optimizer step.
            self.controller_optimizer.zero_grad(set_to_none=True)
            losses = []
            action_log_ratios = []
            invalid_loss = False
            for index, item in enumerate(transitions):
                report_replay = index == 0 or (index + 1) % 16 == 0 or index + 1 == len(transitions)
                replay_progress = (
                    f"VLABench controller PPO {ppo_epoch + 1}/{self.ppo_epochs} "
                    f"transition {index + 1}/{len(transitions)}"
                )
                if report_replay:
                    self._report_progress(replay_progress + " forward")
                logprob, entropy, value, std_penalty = self.controller.evaluate_action_chunk(
                    item.images.to(self.device_name),
                    item.state.to(self.device_name),
                    item.task_index.to(self.device_name),
                    item.actions.to(self.device_name),
                    item.plan_context.to(self.device_name) if item.plan_context is not None else None,
                )
                executed = int(item.executed)
                new_logprob = logprob[0, :executed].sum()
                old_logprob = item.old_logprob.to(self.device_name).reshape(())
                informative = bool(entries[index][1])
                add_action_log_ratios(
                    action_log_ratios, logprob, item, informative
                )
                policy_loss = (
                    ppo_clipped_loss(
                        new_logprob.reshape(1),
                        old_logprob.reshape(1),
                        advantages[index].reshape(1),
                        clip=self.ppo_clip,
                        max_log_ratio=self.ppo_max_log_ratio,
                    )
                    if informative and executed > 0
                    else torch.zeros((), device=self.device_name)
                )
                target_value = torch.tensor(
                    item.return_value,
                    device=self.device_name,
                ).clamp(-1.0, 1.0)
                value_loss = F.smooth_l1_loss(value.reshape(()), target_value)
                entropy_bonus = (
                    self.entropy_weight * entropy[0, :executed].mean()
                    if informative and executed > 0
                    else torch.zeros((), device=self.device_name)
                )
                feasibility_loss = torch.zeros((), device=self.device_name)
                if (
                    actor_update_enabled
                    and float(item.feasibility_cost) > 0.0
                    and item.feasibility_index is not None
                ):
                    feasibility_index = int(item.feasibility_index)
                    old_feasibility = item.old_feasibility_logprob.to(
                        self.device_name
                    ).reshape(())
                    feasibility_loss = (
                        self.feasibility_weight
                        * float(item.feasibility_cost)
                        * torch.exp(
                            (
                                logprob[0, feasibility_index]
                                - old_feasibility
                            ).clamp(-self.ppo_max_log_ratio, self.ppo_max_log_ratio)
                        )
                    )
                dagger_loss = torch.zeros((), device=self.device_name)
                if (
                    actor_update_enabled
                    and self.dagger_weight > 0.0
                    and getattr(item, "assisted_actions", None) is not None
                    and executed > 0
                ):
                    assisted_target = item.assisted_actions.to(self.device_name).unsqueeze(0)
                    pred_inputs = (
                        item.images.to(self.device_name),
                        item.state.to(self.device_name),
                        item.task_index.to(self.device_name),
                    )
                    if item.plan_context is not None:
                        pred_inputs += (item.plan_context.to(self.device_name),)
                    try:
                        controller_pred = self.controller(*pred_inputs)
                        d_loss, _ = controller_loss(
                            controller_pred[:, :executed],
                            assisted_target[:, :executed],
                            state=item.state.to(self.device_name),
                            pose_step_scale=getattr(self.controller, "pose_step_scale", None),
                        )
                        dagger_loss = self.dagger_weight * d_loss
                    except (RuntimeError, ValueError):
                        dagger_loss = torch.zeros((), device=self.device_name)
                transition_loss = (
                    policy_loss
                    + self.value_weight * value_loss
                    - entropy_bonus
                    + feasibility_loss
                    + dagger_loss
                    # Regularize exploration only when sampled actions were
                    # executed; planner-only failures have no controller evidence.
                    + (std_penalty if actor_update_enabled else torch.zeros_like(std_penalty))
                )
                if not bool(torch.isfinite(transition_loss)):
                    invalid_loss = True
                    break
                losses.append(transition_loss.detach())
                if report_replay:
                    self._report_progress(replay_progress + " backward")
                if transition_loss.requires_grad:
                    # Run backward on the calling thread, avoiding the shared
                    # autograd worker's cuBLAS path seen in stalled PPO runs.
                    # The context restores the caller's engine setting.
                    with torch.autograd.set_multithreading_enabled(False):
                        (transition_loss / len(transitions)).backward()
                if report_replay:
                    self._report_progress(replay_progress + " complete")
            if invalid_loss:
                self.controller_optimizer.zero_grad(set_to_none=True)
                self._report_progress("VLABench controller PPO update skipped: non-finite transition loss")
                break
            mean_action_log_ratio, max_action_log_ratio, approximate_kl = (
                action_ratio_statistics(action_log_ratios)
            )
            last_action_log_ratio = mean_action_log_ratio
            last_max_action_log_ratio = max_action_log_ratio
            if (
                ppo_epoch
                and (
                    approximate_kl > self.ppo_target_action_log_ratio
                    or max_action_log_ratio > self.ppo_max_log_ratio
                )
            ):
                restore_batch_start(
                    "VLABench controller PPO early stop: "
                    f"approximate KL={approximate_kl:.4f} "
                    f"(limit {self.ppo_target_action_log_ratio:.4f}), "
                    f"mean |action log-ratio|={mean_action_log_ratio:.4f}, "
                    f"max={max_action_log_ratio:.4f} "
                    f"(limit {self.ppo_max_log_ratio:.4f}); "
                    "rolled back the complete controller update"
                )
                break
            loss = torch.stack(losses).mean()
            anchor = torch.zeros((), device=self.device_name)
            if actor_update_enabled:
                anchor = self.controller_bc_weight * self._controller_anchor()
                loss = loss + anchor.detach()
            if not bool(torch.isfinite(loss)):
                self.controller_optimizer.zero_grad(set_to_none=True)
                self._report_progress("VLABench controller PPO update skipped: non-finite loss")
                break
            if abs(float(loss.detach())) > self.max_controller_loss:
                self.controller_optimizer.zero_grad(set_to_none=True)
                self._report_progress(
                    "VLABench controller PPO update skipped: "
                    f"loss={float(loss.detach()):.4f} exceeds {self.max_controller_loss:.4f}"
                )
                break
            if anchor.requires_grad:
                with torch.autograd.set_multithreading_enabled(False):
                    anchor.backward()
            try:
                torch.nn.utils.clip_grad_norm_(
                    trainable,
                    1.0,
                    error_if_nonfinite=True,
                )
            except RuntimeError:
                self.controller_optimizer.zero_grad(set_to_none=True)
                self._report_progress("VLABench controller PPO update skipped: non-finite gradient")
                break
            backup = (
                batch_start
                if batch_start is not None
                else [parameter.detach().clone() for parameter in trainable]
            )
            self.controller_optimizer.step()
            self._report_progress(
                f"VLABench controller PPO {ppo_epoch + 1}/{self.ppo_epochs} optimizer step complete"
            )
            if not all(bool(torch.isfinite(parameter).all()) for parameter in trainable):
                with torch.no_grad():
                    for parameter, previous in zip(trainable, backup):
                        parameter.copy_(previous)
                # A non-finite Adam moment would immediately poison the next
                # update even after restoring weights. Reset only controller
                # optimizer state; model parameters remain at the last finite
                # point and supervised/PPO training can continue safely.
                self.controller_optimizer.state.clear()
                self.controller_optimizer.zero_grad(set_to_none=True)
                self._report_progress(
                    "VLABench controller PPO update rolled back: optimizer produced non-finite parameters"
                )
                break
            total += float(loss.detach())
            completed_epochs += 1

        # The next PPO pass detects drift from earlier passes, but the final
        # optimizer step has no subsequent pass. Validate it explicitly and
        # make the whole update transactional when the trust region is crossed.
        if actor_update_enabled and completed_epochs and not rolled_back:
            post_update_ratios = []
            with torch.no_grad():
                for item, informative in entries:
                    logprob, _entropy, _value, _std_penalty = self.controller.evaluate_action_chunk(
                        item.images.to(self.device_name),
                        item.state.to(self.device_name),
                        item.task_index.to(self.device_name),
                        item.actions.to(self.device_name),
                        item.plan_context.to(self.device_name)
                        if item.plan_context is not None else None,
                    )
                    add_action_log_ratios(
                        post_update_ratios, logprob, item, informative
                    )
            last_action_log_ratio, last_max_action_log_ratio, last_approximate_kl = (
                action_ratio_statistics(post_update_ratios)
            )
            if (
                last_approximate_kl > self.ppo_target_action_log_ratio
                or last_max_action_log_ratio > self.ppo_max_log_ratio
            ):
                restore_batch_start(
                    "VLABench controller PPO rollback: final policy drift "
                    f"approximate KL={last_approximate_kl:.4f} "
                    f"(limit {self.ppo_target_action_log_ratio:.4f}), "
                    f"mean |action log-ratio|={last_action_log_ratio:.4f}, "
                    f"max={last_max_action_log_ratio:.4f} "
                    f"(limit {self.ppo_max_log_ratio:.4f})"
                )

        parameter_delta_l2 = 0.0
        if batch_start is not None:
            parameter_delta_l2 = float(
                torch.sqrt(sum(
                    (parameter.detach() - previous).float().pow(2).sum()
                    for parameter, previous in zip(trainable, batch_start)
                ))
            )
        final_ratios = []
        if actor_update_enabled and completed_epochs and not rolled_back:
            with torch.no_grad():
                for item, informative in entries:
                    logprob, _entropy, _value, _std_penalty = self.controller.evaluate_action_chunk(
                        item.images.to(self.device_name),
                        item.state.to(self.device_name),
                        item.task_index.to(self.device_name),
                        item.actions.to(self.device_name),
                        item.plan_context.to(self.device_name)
                        if item.plan_context is not None else None,
                    )
                    add_action_log_ratios(final_ratios, logprob, item, informative)
        _mean_abs, _max_abs, final_approximate_kl = action_ratio_statistics(final_ratios)

        # R4: Advantage-Weighted Regression
        if getattr(self, "learning_progress", False) and self.awr_replay_buffer and actor_update_enabled:
            import random
            awr_epochs = 1
            awr_batch_size = 32
            for _ in range(awr_epochs):
                awr_samples = random.sample(
                    self.awr_replay_buffer,
                    min(awr_batch_size, len(self.awr_replay_buffer))
                )
                self.controller_optimizer.zero_grad(set_to_none=True)
                awr_losses = []
                for item in awr_samples:
                    executed = int(item.executed)
                    if executed <= 0:
                        continue
                    pred_inputs = (
                        item.images.to(self.device_name),
                        item.state.to(self.device_name),
                        item.task_index.to(self.device_name),
                    )
                    if item.plan_context is not None:
                        pred_inputs += (item.plan_context.to(self.device_name),)
                        
                    controller_pred = self.controller(*pred_inputs)
                    d_loss, _ = controller_loss(
                        controller_pred[:, :executed],
                        item.actions.to(self.device_name)[:, :executed],
                        state=item.state.to(self.device_name),
                        pose_step_scale=getattr(self.controller, "pose_step_scale", None),
                    )
                    
                    weight = torch.exp(torch.tensor(item.advantage / 0.5, device=self.device_name)).clamp(0.0, 20.0)
                    awr_losses.append(weight * d_loss)
                    
                if awr_losses:
                    loss = torch.stack(awr_losses).mean()
                    if bool(torch.isfinite(loss)):
                        loss.backward()
                        try:
                            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                            self.controller_optimizer.step()
                        except RuntimeError:
                            self.controller_optimizer.zero_grad(set_to_none=True)


        self.last_controller_update = {
            "task_signal_episodes": int(task_signal_episodes),
            "actor_update_attempted": actor_update_enabled,
            "rolled_back": rolled_back,
            "ppo_epochs_completed": int(completed_epochs),
            "replay_transitions": len(transitions),
            "backward_mode": "streamed_single_thread",
            "mean_action_log_ratio": float(last_action_log_ratio),
            "max_action_log_ratio": float(last_max_action_log_ratio),
            "approximate_kl": float(final_approximate_kl),
            "parameter_delta_l2": parameter_delta_l2,
            "parameters_changed": bool(parameter_delta_l2 > 0.0),
            "actor_parameter_delta_l2": parameter_delta_l2,
            "actor_parameters_changed": bool(parameter_delta_l2 > 0.0),
            "learning_rates": [
                float(group["lr"]) for group in self.controller_optimizer.param_groups
            ],
        }
        self._report_progress("VLABench controller PPO update complete")
        return total / max(1, completed_epochs)

    @agents.native_stage("reinforcement", "vlabench")
    def train_joint_epoch(self, descriptors: Sequence[Mapping[str, Any]], *, rollouts_per_update: int = 8):
        if not descriptors:
            raise ValueError("joint training requires at least one simulator descriptor")
        episodes = []
        episode_tasks = []
        for rollout_index in range(rollouts_per_update):
            descriptor = random.choice(descriptors)
            task_name = str(descriptor.get("task", "unknown"))
            self._report_progress(
                f"VLABench rollout {rollout_index + 1}/{rollouts_per_update} "
                f"task={task_name} started"
            )
            episode = self.collect_episode(descriptor)
            episodes.append(episode)
            episode_tasks.append(task_name)
            self._report_progress(
                f"VLABench rollout {rollout_index + 1}/{rollouts_per_update} "
                f"finished valid={episode.valid} success={episode.success} "
                f"steps={episode.steps} return={episode.total_return:.4f}"
            )
        planner_loss = self._update_planner(episodes)
        controller_loss_value = self._update_controller(episodes)
        task_totals: dict[str, dict[str, float]] = {}
        for task_name, episode in zip(episode_tasks, episodes):
            totals = task_totals.setdefault(
                task_name,
                {
                    "episodes": 0.0, "successes": 0.0, "valid": 0.0,
                    "return": 0.0, "positive_returns": 0.0,
                    "steps": 0.0, "ik_failures": 0.0,
                    "ik_recoveries": 0.0, "ik_truncations": 0.0,
                    "execution_complete": 0.0,
                    "progress": 0.0,
                    "assist_steps": 0.0, "assisted_episodes": 0.0,
                    "unassisted_successes": 0.0,
                },
            )
            totals["episodes"] += 1.0
            totals["successes"] += float(episode.success)
            totals["valid"] += float(episode.valid)
            totals["return"] += float(episode.total_return)
            totals["positive_returns"] += float(
                episode.total_return > POSITIVE_RETURN_EPSILON
            )
            totals["steps"] += float(episode.steps)
            totals["ik_failures"] += float(episode.ik_failures)
            totals["ik_recoveries"] += float(episode.ik_recoveries)
            totals["ik_truncations"] += float(episode.termination_reason == "ik_failure")
            totals["execution_complete"] += float(
                episode.valid and episode.termination_reason != "ik_failure"
            )
            totals["progress"] += _reported_episode_progress(episode)
            assist_steps = _episode_assist_steps(episode)
            totals["assist_steps"] += assist_steps
            totals["assisted_episodes"] += float(assist_steps > 0)
            totals["unassisted_successes"] += float(episode.success and assist_steps == 0)
        per_task = {
            task_name: {
                "episodes": int(totals["episodes"]),
                "successes": int(totals["successes"]),
                "success_rate": totals["successes"] / totals["episodes"],
                "valid_rate": totals["valid"] / totals["episodes"],
                "return": totals["return"] / totals["episodes"],
                "positive_return_rate": (
                    totals["positive_returns"] / totals["episodes"]
                ),
                "steps": totals["steps"] / totals["episodes"],
                "ik_failures": int(totals["ik_failures"]),
                "ik_recoveries": int(totals["ik_recoveries"]),
                "ik_recovery_rate": totals["ik_recoveries"] / max(1.0, totals["ik_failures"]),
                "ik_truncation_rate": totals["ik_truncations"] / totals["episodes"],
                "execution_complete_rate": totals["execution_complete"] / totals["episodes"],
                "progress": totals["progress"] / totals["episodes"],
                "assist_steps": int(totals["assist_steps"]),
                "assisted_episode_rate": totals["assisted_episodes"] / totals["episodes"],
                "unassisted_success_rate": totals["unassisted_successes"] / totals["episodes"],
            }
            for task_name, totals in sorted(task_totals.items())
        }
        return {
            "planner_loss": planner_loss,
            "controller_loss": controller_loss_value,
            "controller_update": dict(self.last_controller_update),
            "return": sum(item.total_return for item in episodes) / len(episodes),
            "positive_return_rate": sum(
                item.total_return > POSITIVE_RETURN_EPSILON for item in episodes
            ) / len(episodes),
            "success_rate": sum(item.success for item in episodes) / len(episodes),
            "valid_rate": sum(item.valid for item in episodes) / len(episodes),
            "steps": sum(item.steps for item in episodes) / len(episodes),
            "episodes": len(episodes),
            "successful_task_count": sum(any(item.success for name, item in zip(episode_tasks, episodes) if name == task) for task in set(episode_tasks)),
            "ik_failures": sum(item.ik_failures for item in episodes),
            "ik_recoveries": sum(item.ik_recoveries for item in episodes),
            "assist_steps": sum(_episode_assist_steps(item) for item in episodes),
            "assisted_episode_rate": sum(_episode_assist_steps(item) > 0 for item in episodes) / len(episodes),
            "unassisted_success_rate": sum(item.success and _episode_assist_steps(item) == 0 for item in episodes) / len(episodes),
            "ik_truncation_rate": sum(item.termination_reason == "ik_failure" for item in episodes) / len(episodes),
            "execution_complete_rate": sum(
                item.valid and item.termination_reason != "ik_failure" for item in episodes
            ) / len(episodes),
            "per_task": per_task,
        }

    @torch.no_grad()
    @agents.native_stage("evaluation", "vlabench", models=lambda program, _: (
        program.controller, program.planner_head))
    def evaluate_rollouts(
        self,
        descriptors: Sequence[Mapping[str, Any]],
        *,
        rollouts_per_task: int = 1,
        seed: int = 1729,
        assistance: bool | None = None,
        assist_components: Any = None,
        valid_success_only: bool = False,
        episode_observer=None,
    ) -> dict[str, Any]:
        """Run fixed-seed simulator evaluation without optimizer updates.

        By default evaluation is controller-only unless ``execution_assistance``
        is ``"on"``. ``assistance`` and ``assist_components`` override that for
        ablations; scenes depend only on ``seed``, so different assistance modes
        are paired on identical scenes.
        """

        if not descriptors or rollouts_per_task <= 0:
            raise ValueError("evaluation requires descriptors and positive rollouts_per_task")
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        prior_assistance_override = self._execution_assistance_override
        prior_components_override = self._assist_components_override
        # Evaluation measures the learned controller. Deterministic expert
        # motion and object-attachment helpers are training scaffolding and
        # must not contribute to held-out success.
        self._execution_assistance_override = (
            self.execution_assistance == "on" if assistance is None else bool(assistance)
        )
        self._assist_components_override = (
            None if assist_components is None else parse_assist_components(assist_components)
        )
        episodes: list[JointEpisode] = []
        names: list[str] = []
        import os
        prior_deterministic = getattr(self, "_deterministic_control", False)
        self._deterministic_control = os.getenv("STUDIO_RECOVERY_BASELINE") != "1"
        try:
            for task_offset, descriptor in enumerate(descriptors):
                task_name = str(descriptor.get("task", "unknown"))
                for rollout_offset in range(int(rollouts_per_task)):
                    fixed_seed = descriptor.get("rule_revision_rollout_seed")
                    if fixed_seed is not None and rollouts_per_task != 1:
                        raise ValueError("each fixed-seed descriptor identifies one native episode")
                    rollout_seed = (int(seed) + 1009 * task_offset + rollout_offset
                                    if fixed_seed is None else int(fixed_seed))
                    random.seed(rollout_seed)
                    np.random.seed(rollout_seed % (2**32 - 1))
                    torch.manual_seed(rollout_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(rollout_seed)
                    # Evaluation needs outcomes and diagnostics. Release the CPU
                    # image tensors and planner inputs before collecting again.
                    started = time.perf_counter()
                    episode = self.collect_episode(descriptor)
                    outcome = replace(
                        episode, success=bool(episode.success and (episode.valid or not valid_success_only)),
                        planner_logprobs=[], controller=[], planner_returns=None,
                        elapsed_seconds=time.perf_counter() - started,
                    )
                    episodes.append(outcome)
                    if episode_observer is not None:
                        episode_observer(descriptor, rollout_seed, outcome)
                    del episode
                    names.append(task_name)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)
            if cuda_state is not None:
                for device, state in enumerate(cuda_state[: torch.cuda.device_count()]):
                    torch.cuda.set_rng_state(state, device=device)
            self._execution_assistance_override = prior_assistance_override
            self._assist_components_override = prior_components_override
            self._deterministic_control = prior_deterministic

        task_totals: dict[str, dict[str, float]] = {}
        for task_name, episode in zip(names, episodes):
            totals = task_totals.setdefault(task_name, {
                "episodes": 0.0, "successes": 0.0, "valid": 0.0,
                "return": 0.0, "positive_returns": 0.0,
                "steps": 0.0, "ik_failures": 0.0,
                "ik_recoveries": 0.0, "ik_truncations": 0.0,
                "execution_complete": 0.0,
                "progress": 0.0,
                "assist_steps": 0.0, "assisted_episodes": 0.0,
                "unassisted_successes": 0.0,
            })
            totals["episodes"] += 1.0
            totals["successes"] += float(episode.success)
            totals["valid"] += float(episode.valid)
            totals["return"] += float(episode.total_return)
            totals["positive_returns"] += float(
                episode.total_return > POSITIVE_RETURN_EPSILON
            )
            totals["steps"] += float(episode.steps)
            totals["ik_failures"] += float(episode.ik_failures)
            totals["ik_recoveries"] += float(episode.ik_recoveries)
            totals["ik_truncations"] += float(episode.termination_reason == "ik_failure")
            totals["execution_complete"] += float(
                episode.valid and episode.termination_reason != "ik_failure"
            )
            totals["progress"] += _reported_episode_progress(episode)
            assist_steps = _episode_assist_steps(episode)
            totals["assist_steps"] += assist_steps
            totals["assisted_episodes"] += float(assist_steps > 0)
            totals["unassisted_successes"] += float(episode.success and assist_steps == 0)
            
        def wilson_lower(k, n, z=1.96):
            if n == 0: return 0.0
            p = k / n
            return (p + z*z/(2*n) - z * math.sqrt((p*(1-p) + z*z/(4*n))/n)) / (1 + z*z/n)
            
        def wilson_upper(k, n, z=1.96):
            if n == 0: return 0.0
            p = k / n
            return (p + z*z/(2*n) + z * math.sqrt((p*(1-p) + z*z/(4*n))/n)) / (1 + z*z/n)
            
        per_task = {
            name: {
                "episodes": int(values["episodes"]),
                "successes": int(values["successes"]),
                "success_rate": values["successes"] / values["episodes"],
                "success_rate_lower": wilson_lower(values["successes"], values["episodes"]),
                "success_rate_upper": wilson_upper(values["successes"], values["episodes"]),
                "valid_rate": values["valid"] / values["episodes"],
                "return": values["return"] / values["episodes"],
                "positive_return_rate": (
                    values["positive_returns"] / values["episodes"]
                ),
                "steps": values["steps"] / values["episodes"],
                "ik_failures": int(values["ik_failures"]),
                "ik_recoveries": int(values["ik_recoveries"]),
                "ik_recovery_rate": values["ik_recoveries"] / max(1.0, values["ik_failures"]),
                "ik_truncation_rate": values["ik_truncations"] / values["episodes"],
                "execution_complete_rate": values["execution_complete"] / values["episodes"],
                "progress": values["progress"] / values["episodes"],
                "assist_steps": int(values["assist_steps"]),
                "assisted_episode_rate": values["assisted_episodes"] / values["episodes"],
                "unassisted_success_rate": values["unassisted_successes"] / values["episodes"],
            }
            for name, values in sorted(task_totals.items())
        }
        count = len(episodes)
        return {
            "return": sum(item.total_return for item in episodes) / count,
            "positive_return_rate": sum(
                item.total_return > POSITIVE_RETURN_EPSILON for item in episodes
            ) / count,
            "success_rate": sum(item.success for item in episodes) / count,
            "success_rate_lower": wilson_lower(sum(item.success for item in episodes), count),
            "success_rate_upper": wilson_upper(sum(item.success for item in episodes), count),
            # "success_rate" weights tasks by episode count; this weights them equally.
            "task_macro_success_rate": sum(value["success_rate"] for value in per_task.values()) / len(per_task),
            "valid_rate": sum(item.valid for item in episodes) / count,
            "steps": sum(item.steps for item in episodes) / count,
            "episodes": count,
            "successful_task_count": sum(int(value["successes"] > 0) for value in per_task.values()),
            "ik_failures": sum(item.ik_failures for item in episodes),
            "ik_recoveries": sum(item.ik_recoveries for item in episodes),
            "assist_steps": sum(_episode_assist_steps(item) for item in episodes),
            "assisted_episode_rate": sum(_episode_assist_steps(item) > 0 for item in episodes) / count,
            "unassisted_success_rate": sum(item.success and _episode_assist_steps(item) == 0 for item in episodes) / count,
            "ik_truncation_rate": sum(item.termination_reason == "ik_failure" for item in episodes) / count,
            "execution_complete_rate": sum(
                item.valid and item.termination_reason != "ik_failure" for item in episodes
            ) / count,
            "per_task": per_task,
            "evaluation_seed": int(seed),
            "research":__import__("test_regr.VLABenchAgentInterface.research.evaluation",fromlist=["summarize_execution"]).summarize_execution(episodes),
            "episode_diagnostics": [
                {"task": name, "termination_reason": episode.termination_reason,
                 "success": bool(episode.success), "valid": bool(episode.valid),
                 "return": float(episode.total_return),
                 "steps": episode.steps, "diagnostics": episode.diagnostics}
                for name, episode in zip(names, episodes)
            ],
        }
