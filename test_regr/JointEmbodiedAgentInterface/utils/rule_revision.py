"""Frozen inputs, versioned policies and evidence for a matched Joint run."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import re

from domiknows.generation.grounded_facts import FactState
from domiknows.generation.rollout_evaluation import (
    PairedRolloutEvaluation, compare_rollouts, evaluate_paired_rollouts, validate_rollout_cohort,
)
from domiknows.generation.rollouts import RolloutCase, RolloutRecord, RolloutResult
from domiknows.generation.rule_revision import (
    CertaintyEdit, CertaintyEvidence, CertaintyTarget, GroundedAction, Outcome, RuleRevisionEngine, TransitionEvidence,
)
from test_regr.embodied_rule_revision import VLA_HELD_SKILLS, joint_revision_domains

from .planner_context import planner_context


FORMAT = "joint-rule-revision-v1"
DOMAINS = ("eai", "vlabench")
DATA_SPLITS = ("optimizer", "development", "final")


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def eai_identities(examples):
    return [dict(id=str(index), identity=_digest([row["task_id"], row["transition_model"], row["tl_goal"],
                                                 row.get("natural_language_description", ""),
                                                 row.get("target_action_tokens", ())]))
            for index, row in enumerate(examples)]


def vlabench_identity(example):
    return _digest([example.episode_id, example.instruction, example.operation_sequence, example.dependency,
                    example.entities, example.task, example.dimension, example.planning_facts,
                    example.task_target_entity, example.task_target_container, example.task_skill_sequence,
                    example.planning_observation_profile, example.planning_interface, example.scene_group])


def _eai_backend(item):
    match = re.search(r"\(:domain\s+([^\s)]+)", item["transition_model"], re.I)
    return match.group(1).lower() if match else "unknown"


def _fact_state(raw):
    def facts(sign):
        terms = raw.get(sign, ())
        if any(not term or not all(isinstance(value, str) and value for value in term) for term in terms):
            raise ValueError("revision evidence requires named signed facts")
        return frozenset(tuple(term) for term in terms)

    return FactState(facts("positive"), facts("negative"))


@dataclass(frozen=True)
class MeasuredStep:
    transition: TransitionEvidence
    family: str
    task: str
    native_action: GroundedAction
    context: dict
    available_epoch: int
    simulator_seed: int | None


def _evidence_rollouts(rows):
    cases, transitions = {}, {}
    for row in rows:
        episode_id = row.transition.episode_id
        case = RolloutCase(episode_id, row.task, row.simulator_seed)
        if cases.setdefault(episode_id, case) != case:
            raise ValueError(f"inconsistent measured rollout identity for {episode_id}")
        transitions.setdefault(episode_id, []).append(row.transition)
    return tuple(RolloutRecord(case, transitions=sorted(transitions[key], key=lambda row: row.step_id))
                 for key, case in cases.items())


class JointRuleRevision:
    def __init__(self, manifest, mode, *, audit_root=None, training_seed=None):
        if mode not in ("frozen", "adaptive"):
            raise ValueError("invalid Joint rule revision mode")
        self.path = Path(manifest).resolve()
        self.document = json.loads(self.path.read_text(encoding="utf-8"))
        if self.document.get("format") != FORMAT:
            raise ValueError(f"Joint rule revision requires a {FORMAT} manifest")
        self.mode = mode
        self.training_seed = training_seed
        self.warmup_hash = None
        self.manifest_id = _digest(self.document)
        self.domains = joint_revision_domains()
        self.engines = {name: RuleRevisionEngine(domain, audit_log=(Path(audit_root) / f"{name}-revision.jsonl")
                                                 if audit_root is not None else None)
                        for name, domain in self.domains.items()}
        self.initial = {name: engine.active for name, engine in self.engines.items()}
        self.next_epoch = 0
        self.eval_version_zero = False
        self.data = {}
        self.groups = {}
        self.evidence = {}
        self.certainty = {}
        self._native = self._native_splits(self.document.get("native_rollouts", {}))
        native_episode_ids = {row["episode_id"] for cases in self._native.values() for row in cases}
        native_seeds = {(row["task"], row["rule_revision_rollout_seed"])
                        for cases in self._native.values() for row in cases}
        for domain in DOMAINS:
            groups, identities = {}, {}
            self.data[domain] = {}
            self.groups[domain] = {}
            for split in DATA_SPLITS:
                entries = self.document["datasets"][domain][split]
                if not entries:
                    raise ValueError(f"empty {domain} {split} split")
                self.data[domain][split] = {}
                for entry in entries:
                    identity, group = entry["id"], entry["group"]
                    if identity in identities or not group or groups.get(group, split) != split:
                        raise ValueError(f"overlapping {domain} episode or scene group: {identity}")
                    identities[identity], groups[group] = split, split
                    self.groups[domain][identity] = group
                    self.data[domain][split][identity] = entry.get("identity")
            self.evidence[domain] = {}
            self.certainty[domain] = {}
            for split in ("discovery", "validation"):
                receipts = self.document.get("evidence", {}).get(domain, {}).get(split, [])
                rows, labels = [], []
                for receipt in receipts:
                    path = self.path.parent / receipt["path"]
                    content = path.read_bytes()
                    if sha256(content).hexdigest() != receipt["sha256"]:
                        raise ValueError(f"revision evidence checksum differs for {path}")
                    raw = json.loads(content)
                    if raw.get("source") not in {"native-simulator", "independent-replay"} or not raw.get("provenance"):
                        raise ValueError("revision evidence needs independent native observations")
                    transitions, certainty = raw.get("transitions", []), raw.get("certainty_labels", [])
                    for row in (*transitions, *certainty):
                        if domain == "vlabench" and (row["episode_id"] in native_episode_ids or
                                (row.get("task"), row.get("simulator_seed")) in native_seeds):
                            raise ValueError("VLABench evidence overlaps the matched native rollout splits")
                        _claim_evidence_split(domain, split, row, identities, groups)
                    for row in transitions:
                        rows.append(self._step(domain, row, raw["provenance"]))
                    for row in certainty:
                        labels.append(CertaintyEvidence(
                            CertaintyTarget("rule", row["rule_id"]), row["version"], row["episode_id"], row["case_id"],
                            row["supported"], raw["provenance"], row["definition_id"], row.get("observed", True),
                        ))
                if len({row.transition.id for row in rows}) != len(rows):
                    raise ValueError(f"duplicate {domain} revision evidence")
                self.evidence[domain][split] = tuple(rows)
                self.certainty[domain][split] = tuple(labels)

    def _step(self, domain, raw, provenance):
        action = GroundedAction(raw["action"], tuple(raw["arguments"]))
        self.domains[domain].check_action(action)
        before, after = _fact_state(raw["before"]), _fact_state(raw["after"])
        outcome = Outcome(raw["outcome"])
        if outcome is Outcome.PRECONDITION_REJECTED and not raw.get("confirmed_precondition"):
            outcome = Outcome.UNKNOWN
        observed = raw.get("observed", True)
        if not isinstance(observed, bool) or type(raw["step_id"]) is not int or raw["step_id"] < 0:
            raise ValueError("revision evidence needs an observation flag and nonnegative step ID")
        transition = TransitionEvidence(raw["episode_id"], raw["step_id"], action, before, after,
                                        outcome, provenance, observed)
        native_name = raw.get("native_action", action.name.removesuffix(":held"))
        arguments = raw.get("native_arguments", action.arguments)
        if "native_arguments" not in raw and (action.name.endswith(":held") or domain == "eai" and len(arguments) == 2):
            arguments = arguments[-1:]
        epoch = raw.get("available_epoch", 0)
        if type(epoch) is not int or epoch < 0:
            raise ValueError("available_epoch must be a nonnegative integer")
        seed = raw.get("simulator_seed")
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ValueError("simulator_seed must be a nonnegative integer")
        return MeasuredStep(transition, raw["family"], raw["task"], GroundedAction(native_name, tuple(arguments)),
                            dict(raw.get("context", {})), epoch, seed)

    @staticmethod
    def _native_splits(raw):
        result, seen_keys, seen_seeds = {}, set(), set()
        for split in DATA_SPLITS:
            descriptors = []
            for row in raw.get(split, []):
                task, seed, episode = row["task"], row["seed"], row["episode_id"]
                if type(seed) is not int or seed < 0 or (task, seed) in seen_seeds or episode in seen_keys:
                    raise ValueError("native rollout seeds and episodes must be disjoint")
                seen_seeds.add((task, seed))
                seen_keys.add(episode)
                descriptors.append({"task": task, "episode_id": episode, "rule_revision_rollout_seed": seed,
                                    "env_kwargs": {"simulator_seed": seed}})
            result[split] = descriptors
        return result

    def partition_eai(self, examples):
        identities = {item["id"]: item["identity"] for item in eai_identities(examples)}
        result = {}
        for split, ids in self.data["eai"].items():
            if any(not expected or identities.get(key) != expected for key, expected in ids.items()):
                raise ValueError("EAI split identity does not match the frozen corpus")
            result[split] = [examples[int(key)] for key in ids]
        canonical = {str(i) for i in range(max(1, int(0.8 * len(examples))), len(examples))}
        if not canonical <= set(self.data["eai"]["final"]):
            raise ValueError("EAI final partition must retain the canonical validation rows")
        return result

    def partition_vlabench(self, examples):
        rows = {item.episode_id: item for item in examples}
        splits = self.data["vlabench"]
        if len(rows) != len(examples) or not (set(splits["optimizer"]) | set(splits["development"])) <= rows.keys():
            raise ValueError("VLABench training inputs do not match the frozen Joint splits")
        if rows.keys() & set(splits["final"]):
            raise ValueError("VLABench final episodes are present in the training corpus")
        for split in ("optimizer", "development"):
            self.check_vlabench_rows(rows, split)
        dev = [rows[episode] for episode in splits["development"]]
        return {"train": [rows[episode] for episode in splits["optimizer"]], "validation": dev}

    def check_vlabench_rows(self, rows, split):
        for key, expected in self.data["vlabench"][split].items():
            item = rows[key]
            group = getattr(item, "scene_group", None)
            if (group and group != self.groups["vlabench"][key]) or (expected and vlabench_identity(item) != expected):
                raise ValueError(f"VLABench {split} differs from the manifest for {key}")

    def descriptors(self, split):
        return [dict(row, env_kwargs=dict(row["env_kwargs"])) for row in self._native[split]]

    def preflight(self, expected_tasks, *, require_full):
        expected = set(expected_tasks)
        problems = []
        counts = {split: dict(Counter(row["task"] for row in self._native[split])) for split in DATA_SPLITS}
        required_splits = DATA_SPLITS if require_full else ("optimizer", "development")
        for split in required_splits:
            if set(counts[split]) != expected:
                problems.append(f"native VLABench {split} must cover exactly the configured task set")
        if require_full:
            if any(counts["final"].get(task, 0) < 20 for task in expected):
                problems.append("native VLABench final needs at least 20 independent seeds per task")
            if any(not identity for split in self.data["vlabench"].values() for identity in split.values()):
                problems.append("VLABench planning rows need frozen content identities in each split")
            backends = {_eai_backend(row) for row in self.final_eai}
            if len(self.final_eai) < 88 or "virtualhome" not in backends or not any(
                    name.startswith(("behavior", "igibson")) for name in backends):
                problems.append("EAI final needs the canonical 88 and supplemental BEHAVIOR/iGibson rows")
            for domain, splits in self.evidence.items():
                writable = {predicate.name for predicate in self.domains[domain].predicates if predicate.writable}
                for split, cases in splits.items():
                    decisive = [row for row in cases if row.transition.observed and row.available_epoch == 0 and
                                row.transition.outcome in (Outcome.APPLIED, Outcome.PRECONDITION_REJECTED)]
                    if domain == "vlabench" and any(row.simulator_seed is None for row in decisive):
                        problems.append(f"VLABench {split} transition measurements need the native simulator seed")
                    if len({row.transition.episode_id for row in decisive}) < 3:
                        problems.append(f"{domain} {split} needs three independently observed episodes at epoch zero")
                    for family in ("articulation", "grasp", "placement"):
                        if not any(row.family == family for row in decisive):
                            problems.append(f"{domain} {split} lacks measured {family} coverage")
                    if not any(row.transition.outcome is Outcome.APPLIED and any(
                            fact[0] in writable and row.transition.before.truth(fact) is not None and
                            row.transition.before.truth(fact) != row.transition.after.truth(fact)
                            for fact in row.transition.after.positive | row.transition.after.negative)
                            for row in decisive):
                        problems.append(f"{domain} {split} has no measured writable-fact change")
        if problems:
            raise ValueError("Joint rule revision preflight failed:\n- " + "\n- ".join(problems))
        return {"manifest_id": self.manifest_id, "mode": self.mode, "coverage": self.coverage(),
                "native_rollouts": counts, "eai_final": len(self.final_eai)}

    def check_native_environment(self, factory):
        tasks = {}
        for descriptor in self._native["development"]:
            tasks.setdefault(descriptor["task"], descriptor)
        checked = {}
        for task, descriptor in tasks.items():
            env = factory(task=task, **descriptor["env_kwargs"])
            try:
                env.reset()
                checked[task] = descriptor["rule_revision_rollout_seed"]
            finally:
                env.close()
        return checked

    def snapshot(self, domain):
        engine = self.engines[domain]
        return self.initial[domain] if self.eval_version_zero else engine.active

    def bind(self, domain, context):
        if context is None:
            context = {}
        elif isinstance(context, Mapping):
            context = dict(context)
        else:
            context = planner_context(domain, context)
        snapshot = self.snapshot(domain)
        bound = context.get("rule_revision")
        if bound is not None and bound is not snapshot:
            raise ValueError("Joint episode already has a different rule revision")
        return {**context, "rule_revision": snapshot}

    def coverage(self):
        result = {}
        for domain in DOMAINS:
            result[domain] = {}
            for split, cases in self.evidence[domain].items():
                qualified = [row for row in cases if row.transition.observed and
                             row.transition.outcome in (Outcome.APPLIED, Outcome.PRECONDITION_REJECTED)]
                result[domain][split] = {"cases": len(qualified), "unknown_or_unobserved": len(cases) - len(qualified),
                                         "tasks": dict(Counter(row.task for row in qualified)),
                                         "families": dict(Counter(row.family for row in qualified))}
        return result

    def advance(self, epoch, runtime):
        if epoch != self.next_epoch:
            raise ValueError("Joint revisions can only advance once per completed epoch")
        result = {"coverage": self.coverage(), "domains": {}}
        for domain, engine in self.engines.items():
            version = engine.active.version
            discoveries = [row for row in self.evidence[domain]["discovery"] if row.available_epoch <= epoch]
            validation = self.evidence[domain]["validation"]
            if self.mode == "adaptive":
                discovery_labels, validation_labels = _certainty_labels(engine, self.certainty[domain])
                targets = tuple(target for target in discovery_labels if target in validation_labels)
                validation_transitions = tuple(row.transition for row in validation)
                if (discoveries and validation) or targets:
                    engine.revise_rollouts(
                        _evidence_rollouts(discoveries), _evidence_rollouts(validation),
                        lambda candidate: replay_check(runtime, domain, engine.active, candidate, validation),
                        certainty=tuple(CertaintyEdit(target, discovery_labels[target]) for target in targets),
                        certainty_held_out=validation_labels,
                        certainty_replay=dict.fromkeys(targets, validation_transitions),
                    )
            result["domains"][domain] = {"before": version, "after": engine.active.version,
                                          "discovery_cases": len(discoveries), "validation_cases": len(validation)}
        self.next_epoch += 1
        return result

    def export_state(self):
        return {"format": FORMAT, "manifest_id": self.manifest_id, "mode": self.mode, "next_epoch": self.next_epoch,
                "training_seed": self.training_seed, "warmup_hash": self.warmup_hash,
                "domains": {name: engine.export_action_snapshots() for name, engine in self.engines.items()}}

    def check_state(self, state, stage, *, evaluation=False):
        if not state or state.get("format") != FORMAT or state.get("manifest_id") != self.manifest_id:
            raise ValueError("Joint checkpoint rule revision manifest differs or is missing")
        if state.get("training_seed") != self.training_seed:
            raise ValueError("Joint checkpoint training seed differs")
        if stage == "stage2" and self.training_seed is not None and not state.get("warmup_hash"):
            raise ValueError("Joint Stage 2 checkpoint has no shared warmup identity")
        if state.get("mode") != self.mode and not (evaluation or stage == "controller_warmup" and state["next_epoch"] == 0):
            raise ValueError("Joint checkpoint rule revision mode differs")
        if type(state.get("next_epoch")) is not int or state["next_epoch"] < 0:
            raise ValueError("invalid rule revision epoch cursor")
        if stage != "stage2" and state["next_epoch"] != 0:
            raise ValueError("rule revision cannot advance before Stage 2")
        for name, engine in self.engines.items():
            snapshots = engine.prepare_action_restore(state["domains"][name])
            if (stage != "stage2" or state["mode"] == "frozen") and len(snapshots) != 1:
                raise ValueError("frozen or pre-Stage 2 checkpoint contains published revisions")

    def restore(self, state, stage, *, evaluation=False):
        self.check_state(state, stage, evaluation=evaluation)
        for name, engine in self.engines.items():
            engine.restore_action_snapshots(state["domains"][name])
        self.next_epoch = state["next_epoch"]
        self.warmup_hash = state.get("warmup_hash")


def _claim_evidence_split(domain, split, row, identities, groups):
    episode, group = row["episode_id"], row["group"]
    if not episode or not group or identities.get(episode, split) != split or groups.get(group, split) != split:
        raise ValueError(f"{domain} revision evidence overlaps another split: {episode}")
    identities[episode], groups[group] = split, split


def _certainty_labels(engine, splits):
    def current(rows):
        labels = {}
        for row in rows:
            if row.version == engine.active.version:
                labels.setdefault(row.target, []).append(row)
        return labels

    return current(splits["discovery"]), current(splits["validation"])


def replay_check(runtime, domain, baseline, candidate, cases):
    """Check the native adapter on measured facts, without treating its outputs as evidence."""
    compared = 0
    regressions = 0
    for row in cases:
        evidence = row.transition
        if not evidence.observed or evidence.outcome not in (Outcome.PRECONDITION_REJECTED, Outcome.APPLIED):
            continue
        old = _replay(runtime, domain, baseline, row)
        new = _replay(runtime, domain, candidate, row)
        compared += 1
        regressions += int(old and not new)
    # Independent adapter regressions remain a hard gate, separate from the
    # engine's certainty-weighted model comparison.
    return compared > 0 and regressions == 0


def _replay(runtime, domain, snapshot, row):
    from domiknows.generation.grounded import PlanningFacts

    evidence = row.transition
    entities = set(row.native_action.arguments) | set(evidence.action.arguments)
    entities.update(arg for fact in evidence.before.positive | evidence.before.negative | evidence.after.positive |
                    evidence.after.negative for arg in fact[1:] if arg not in {"left", "right"})
    context = row.context
    planning = dict(context.get("planning_facts", {}))
    initial = {**planning.get("initial_state", {}), "positive": tuple(evidence.before.positive),
               "negative": tuple(evidence.before.negative)}
    entities.update(context.get("entities", ()))
    entities.update(obj for obj in initial.get("held", {}).values() if obj is not None)
    entities.update(planning.get("entity_properties", {}))
    planning["initial_state"] = initial
    if domain == "eai":
        from test_regr.EmbodiedAgentInterface.utils.constraint_compiler import EAIExecutor

        executor = EAIExecutor(runtime.world.eai, {**context, "planning_facts": planning, "rule_revision": snapshot,
                                                   "observed_placement_semantics": True}, entities)
        successor, checks, _ = executor.advance(executor.planning.initial, row.native_action.name, row.native_action.arguments)
    else:
        from test_regr.VLABenchAgentInterface.semantics import PlanSemantics

        bound = dict(zip(runtime.world.vlabench.skill_arguments[row.native_action.name], row.native_action.arguments))
        semantics = PlanSemantics(tuple(sorted(entities)), runtime.world.vlabench.skill_arguments,
                                  PlanningFacts.parse(planning, entities=entities, constants=("left", "right")),
                                  rule_revision=snapshot)
        successor, checks = semantics.grounded_transition(semantics.initial_state(), row.native_action.name, bound)
    allowed = not any(check.satisfied is False for check in checks)
    if evidence.outcome is Outcome.PRECONDITION_REJECTED:
        return not allowed
    comparable = {fact for fact in evidence.after.positive | evidence.after.negative
                  if fact[0] in {schema.name for schema in snapshot.domain.predicates if schema.writable}}
    return allowed and all(successor.facts.truth(fact) == evidence.after.truth(fact) for fact in comparable)


def configure_joint_revision(args, *, prompt_level, supervised_only):
    from .observed_eai import OBSERVED

    mode = getattr(args, "rule_revision", "off")
    preflight = getattr(args, "rule_revision_preflight", False)
    final = getattr(args, "rule_revision_final_eval", False)
    manifest = getattr(args, "rule_revision_manifest", None)
    warmup_only = getattr(args, "stop_after_controller_warmup", False)
    full = getattr(args, "rule_revision_require_full", False)
    final_planning = getattr(args, "rule_revision_final_planning_dir", None)
    if mode == "off":
        if any((manifest, final, preflight, full, final_planning, warmup_only)):
            raise ValueError("Joint revision options require --rule-revision frozen or adaptive")
        return None
    if not manifest:
        raise ValueError("Joint rule revision requires --rule-revision-manifest")
    if (supervised_only or not args.two_stage or args.task != "all" or args.stage2_epochs <= 0
            or args.stage2_dfa != "on" or args.stage2_vlabench_dfa != "inherit"
            or args.stage2_eai_reward_protocol not in {"auto", OBSERVED}
            or args.execution_assistance != "off" or prompt_level or getattr(args, "no_dfa_official", False)
            or getattr(args, "constraint_profile", "baseline") != "baseline"
            or any(getattr(args, name, False) for name in (
                "allow_internal_evaluation_training", "research_rollout_manifest", "initialize_from_repair",
                "assist_ablation_rollouts", "hindsight_relabel", "shadow_dagger", "resume_adapter",
                "initialize_from", "save_initialization", "scene_verified_training_references"))
            or getattr(args, "handover_distance", None) is not None
            or args.stage2_planner_update != "reinforce"):
        raise ValueError("Joint rule revision requires standard two-stage training with both grounded DFAs and unassisted native rollouts")
    if sum(map(bool, (preflight, final, warmup_only))) > 1:
        raise ValueError("Choose one of preflight, final evaluation, and warmup-only")
    if warmup_only and (mode != "frozen" or args.stage1_epochs <= 0 or args.controller_warmup_steps <= 0):
        raise ValueError("Shared warmup requires frozen mode with both supervised training and controller warmup")
    if not any((preflight, warmup_only, args.resume)):
        raise ValueError("Joint revision Stage 2 requires --resume from the shared controller warmup")
    if final and (not args.resume or not final_planning):
        raise ValueError("Final evaluation needs a Stage 2 checkpoint and independent VLABench planning data")
    if preflight and not final_planning:
        raise ValueError("Full preflight requires --rule-revision-final-planning-dir")
    if (full or preflight) and (args.eai_dataset != "all" or args.eai_limit is not None or args.vlabench_limit is not None):
        raise ValueError("Full Joint rule revision requires the complete EAI and VLABench planning inputs")
    if not final and final_planning and not preflight:
        raise ValueError("--rule-revision-final-planning-dir requires final evaluation or preflight")
    if args.stage2_eval_planning_split != "validation":
        raise ValueError("Joint rule revision selection uses development episodes only")
    args.stage2_eval_rollouts_per_task = 1
    args.stage2_eai_reward_protocol = OBSERVED
    campaign = JointRuleRevision(manifest, mode, training_seed=args.seed,
                                 audit_root=None if preflight else Path(args.output) / "rule_revision")
    if campaign.document.get("eai_max_steps", args.eai_max_steps) != args.eai_max_steps:
        raise ValueError("--eai-max-steps differs from the frozen manifest")
    return campaign


def load_final_plans(revision, path, *, observation_mode):
    from test_regr.VLABenchAgentInterface.dataset import load_planning_examples

    final = revision.data["vlabench"]["final"]
    examples = load_planning_examples(path, observation_mode=observation_mode)
    rows = {item.episode_id: item for item in examples}
    if len(rows) != len(examples) or set(rows) != set(final):
        raise ValueError("Independent VLABench planning rows must match the frozen final IDs exactly")
    revision.check_vlabench_rows(rows, "final")
    return [rows[key] for key in final]


def _final_pair(revision, domain, cases, evaluate, *, active=None):
    initial = revision.initial[domain]
    active = revision.snapshot(domain) if active is None else active
    metrics, episode_rows = {}, {}

    def collect(cohort, snapshot):
        previous = revision.eval_version_zero
        is_baseline = snapshot is initial and snapshot is not active
        revision.eval_version_zero = is_baseline
        try:
            if revision.snapshot(domain) is not snapshot:
                raise ValueError(f"{domain} rule snapshot changed before paired evaluation")
            arm = "version_zero" if is_baseline else "active"
            metrics[arm], episode_rows[arm], rows = evaluate(cohort)
            if revision.snapshot(domain) is not snapshot:
                raise ValueError(f"{domain} rule snapshot changed during paired evaluation")
            return rows
        finally:
            revision.eval_version_zero = previous

    reused = initial is active
    if reused:
        candidate = validate_rollout_cohort(cases, collect(cases, active), rule_version=active.version)
        # A single deterministic evaluation can serve both arms. Its duration
        # provides no timing contrast, so leave the reused arm untimed.
        baseline = tuple(replace(row, result=replace(row.result, elapsed_seconds=None)) for row in candidate)
        paired = PairedRolloutEvaluation(baseline, candidate)
        metrics["version_zero"] = dict(metrics["active"])
        episode_rows["version_zero"] = [{**row, "elapsed_seconds": None} for row in episode_rows["active"]]
    else:
        paired = evaluate_paired_rollouts(cases, collect, baseline_snapshot=initial, candidate_snapshot=active)
    return metrics, episode_rows, {"baseline_reused": reused, **paired.summarize()}


def _evaluation_record(case, row):
    return RolloutRecord(case, rule_version=row.get("rule_version"), result=RolloutResult(
        row.get("original_goal_success", bool(row["success"])), row.get("revised_goal_success"),
        row.get("valid"), row.get("elapsed_seconds"),
    ))


def evaluate_final(args, runtime, planner, stage2, output, evaluate_eai, checkpoint):
    from test_regr.VLABenchAgentInterface.training import evaluate_planner
    from ..program import _runtime_adapter
    from . import observed_eai

    if checkpoint["stage"] != "stage2" or "next_round" in checkpoint:
        raise ValueError("Final evaluation requires a completed Stage 2 checkpoint")
    revision = runtime.rule_revision
    examples = load_final_plans(revision, args.rule_revision_final_planning_dir, observation_mode=args.observation_mode)
    active = {domain: revision.snapshot(domain) for domain in DOMAINS}
    eai_items = {}
    revised_goals = {}
    goal_definitions = {}
    active_eai = active["eai"]
    for item, (key, fingerprint) in zip(revision.final_eai, revision.data["eai"]["final"].items(), strict=True):
        nested = item.get("planner_context")
        scope = item.get("rule_task_scope") or (nested.get("rule_task_scope") if isinstance(nested, Mapping) else None)
        edited = active_eai.extensions.task(scope, "task_goal") if scope and active_eai.extensions else None
        revised_goal_id = None
        if edited is not None:
            if edited.original != item["tl_goal"]:
                raise ValueError("paired EAI revised goal does not match the original task specification")
            revised_goal_id = _digest(edited.replacement)
            _, revised_goals[key] = observed_eai.input_and_goal({**item, "tl_goal": edited.replacement}, runtime.world.eai)
            goal_definitions[key] = {"original": edited.original, "revised": edited.replacement}
        eai_items[key] = (item, RolloutCase(key, _eai_backend(item), input_fingerprint=fingerprint,
                                          revised_goal_id=revised_goal_id))
    eai_keys = {id(item): key for key, (item, _) in eai_items.items()}
    native_cases = revision.descriptors("final")
    native_descriptors = {row["episode_id"]: row for row in native_cases}
    eai_cohort = tuple(case for _, case in eai_items.values())
    native_cohort = tuple(RolloutCase(row["episode_id"], row["task"], row["rule_revision_rollout_seed"], _digest(row))
                          for row in native_cases)

    def eai_evaluator(cohort):
        rows, records = [], []
        version = revision.snapshot("eai").version

        def observe(item, labels, result):
            key = eai_keys[id(item)]
            _, case = eai_items[key]
            unresolved = result["unresolved"]
            revised_success = None
            if key in revised_goals:
                if result.get("generation_error") or result.get("execution_error"):
                    revised_success = False
                else:
                    revised_score = observed_eai.score(labels, revised_goals[key], runtime,
                                                       rule_revision=revision.initial["eai"])
                    if not revised_score["unresolved"]:
                        revised_success = bool(revised_score["is_success"])
            row = {"id": key, "backend": case.group, "labels": labels, "success": result["is_success"],
                   "original_goal_success": None if unresolved else bool(result["is_success"]),
                   "recall": result["recall"], "rule_version": result.get("rule_version", version),
                   "generation_error": result.get("generation_error"), "unresolved": unresolved,
                   "valid": None if result.get("generation_error") else not bool(result.get("execution_error")),
                   "revision_conditioned_success": result.get("revision_conditioned_success"),
                   "input_fingerprint": case.input_fingerprint, "revised_goal_id": case.revised_goal_id,
                   "revised_goal_success": revised_success, "elapsed_seconds": result.get("elapsed_seconds")}
            rows.append(row)
            records.append(_evaluation_record(case, row))

        metrics = evaluate_eai(planner, runtime, [eai_items[case.episode_id][0] for case in cohort], limit=None,
                               prediction_observer=observe)
        return {**metrics, "by_backend": binary_totals(rows, "backend")}, rows, records

    def native_evaluator(cohort):
        rows, records = [], []
        version = revision.snapshot("vlabench").version
        cases = {case.episode_id: case for case in cohort}

        def observe(descriptor, seed, episode):
            key = descriptor["episode_id"]
            case = replace(cases[key], seed=seed, group=descriptor["task"], input_fingerprint=_digest(descriptor))
            row = {"id": key, "task": case.group, "seed": seed, "success": bool(episode.success),
                   "valid": bool(episode.valid), "termination_reason": episode.termination_reason,
                   "input_fingerprint": case.input_fingerprint, "rule_version": version,
                   "elapsed_seconds": getattr(episode, "elapsed_seconds", None)}
            rows.append(row)
            records.append(_evaluation_record(case, row))

        metrics = stage2.evaluate_rollouts([native_descriptors[case.episode_id] for case in cohort],
                                           rollouts_per_task=1, assistance=False, episode_observer=observe)
        return metrics, rows, records

    report = {"manifest_id": revision.manifest_id, "mode": revision.mode, "checkpoint": str(args.resume),
              "training_seed": args.seed, "epoch": checkpoint["epoch"],
              "warmup_hash": revision.warmup_hash,
              "retention_eligible": checkpoint.get("metrics", {}).get("retention_eligible"),
              "versions": {domain: snapshot.version for domain, snapshot in active.items()}}
    report["paired_cohorts"] = {"eai": [asdict(case) for case in eai_cohort],
                                "vlabench_native": [asdict(case) for case in native_cohort]}
    report["eai_revised_goal_definitions"] = goal_definitions
    report["paired_snapshots"] = {}
    for name, domain, cohort, evaluator in (("eai", "eai", eai_cohort, eai_evaluator),
                                            ("vlabench_native", "vlabench", native_cohort, native_evaluator)):
        metrics, episode_rows, report["paired_snapshots"][name] = _final_pair(
            revision, domain, cohort, evaluator, active=active[domain],
        )
        report[f"{name}_episodes"] = episode_rows["active"]
        report[name] = metrics["active"]
        report[f"{name}_version_zero_episodes"] = episode_rows["version_zero"]
        report[f"{name}_version_zero"] = metrics["version_zero"]
    report["vlabench_planning"] = {}
    try:
        for name, zero in (("active", False), ("version_zero", True)):
            revision.eval_version_zero = zero
            with runtime.domain_scope("vlabench"):
                report["vlabench_planning"][name] = evaluate_planner(
                    planner.for_domain("vlabench"), examples, _runtime_adapter(runtime, "vlabench"),
                )
    finally:
        revision.eval_version_zero = False
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "rule_revision_final.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8")
    temporary.replace(destination)
    print(f"Joint rule revision final evaluation saved to {destination}", flush=True)


def binary_totals(rows, group):
    result = {}
    for row in rows:
        counts = result.setdefault(row[group], {"episodes": 0, "successes": 0})
        counts["episodes"] += 1
        counts["successes"] += int(row["success"])
    return result


def compare_final(frozen, adaptive):
    """Compare independent original-goal and native completion per paired case."""
    if (frozen["mode"], adaptive["mode"]) != ("frozen", "adaptive"):
        raise ValueError("comparison requires the frozen report followed by the adaptive report")
    if any(frozen[key] != adaptive[key] for key in ("manifest_id", "training_seed", "epoch", "warmup_hash")):
        raise ValueError("paired reports must use the same manifest, training seed, warmup and completed epoch")
    report = {"manifest_id": frozen["manifest_id"], "training_seed": frozen["training_seed"], "epoch": frozen["epoch"],
              "warmup_hash": frozen["warmup_hash"],
              "active_versions": {"frozen": frozen["versions"], "adaptive": adaptive["versions"]}}

    def records(document, name, key, group, domain):
        rows = tuple(_evaluation_record(RolloutCase(
            str(row["id"]), row[group], row["seed"] if group == "task" else row.get("seed"),
            row.get("input_fingerprint"), row.get("revised_goal_id"),
        ), row) for row in document[key])
        declared = document.get("paired_cohorts", {}).get(name)
        if declared is not None:
            return validate_rollout_cohort((RolloutCase(**case) for case in declared), rows,
                                           rule_version=document["versions"][domain])
        return rows

    def legacy_counts(summary):
        outcome = summary["original_goal_success"]
        return {"episodes": summary["episodes"], "frozen_successes": outcome["baseline_successes"],
                "adaptive_successes": outcome["candidate_successes"],
                "wins": outcome["wins"], "losses": outcome["losses"]}

    for name, key, group, domain in (("eai", "eai_episodes", "backend", "eai"),
                                     ("vlabench_native", "vlabench_native_episodes", "task", "vlabench")):
        baseline = records(frozen, name, key, group, domain)
        candidate = records(adaptive, name, key, group, domain)
        use_fingerprints = all(name in arm.get("paired_cohorts", {}) for arm in (frozen, adaptive))
        base_goals = {row.case.episode_id: row.case.revised_goal_id for row in baseline}
        unmatched = {row.case.episode_id for row in candidate if row.case.episode_id in base_goals and
                     base_goals[row.case.episode_id] != row.case.revised_goal_id}

        def align(rows):
            for row in rows:
                same_goal = row.case.episode_id not in unmatched
                yield replace(row, case=replace(row.case,
                                                input_fingerprint=row.case.input_fingerprint if use_fingerprints else None,
                                                revised_goal_id=row.case.revised_goal_id if same_goal else None),
                              result=row.result if same_goal else replace(row.result, revised_goal_success=None))

        paired = compare_rollouts(align(baseline), align(candidate))
        report[name] = {"groups": {group: legacy_counts(counts) for group, counts in paired["groups"].items()},
                        "total": legacy_counts(paired["total"]), "paired_outcomes": paired,
                        "unmatched_revised_goal_episodes": sorted(unmatched)}
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compare paired Joint rule revision final reports")
    parser.add_argument("frozen", type=Path)
    parser.add_argument("adaptive", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare_final(json.loads(args.frozen.read_text(encoding="utf-8")),
                                   json.loads(args.adaptive.read_text(encoding="utf-8"))), indent=2))
