"""Propose, validate and publish one revision at a time."""

import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations, product
from os import PathLike
from pathlib import Path
from threading import Lock
from uuid import uuid4

from .certainty import CertaintyEdit, CertaintyTarget, WeightedEvidence, episode_labels, squared_error, weigh_evidence
from .rules import Literal, Outcome, Rule, RuleDomain, RuleSet, TransitionEvidence
from .extensions import (
    ExtensionChecks, ExtensionEdit, ExtensionState, ProtectedEdit, RevisionPolicy,
    authorization, candidate_extension, compare_extension, discover_extensions,
)


@dataclass(frozen=True)
class RuleEdit:
    action: str
    rule_id: str
    replacement: Rule | None
    discovery_episodes: frozenset[str]

    def __post_init__(self):
        object.__setattr__(self, "discovery_episodes", frozenset(self.discovery_episodes))


@dataclass(frozen=True)
class ValidationReport:
    baseline_version: int
    edit: RuleEdit | ExtensionEdit | CertaintyEdit
    candidate: RuleSet
    supporting: tuple[tuple[str, int], ...]
    counterexamples: tuple[tuple[str, int], ...]
    unknown: tuple[tuple[str, int], ...]
    provenance: tuple[tuple[tuple[str, int], str], ...]
    regression_passed: bool | None
    passed: bool
    policy_revision: int | None = None
    reason: str | None = None
    weighted: WeightedEvidence | None = None


def _definition(snapshot, target):
    if target.kind == "rule":
        return next((rule for rule in snapshot.rules if rule.id == target.key), None)
    if target.kind == "predicate":
        return next((entry for entry in snapshot.extensions.predicates if entry.schema.name == target.key), None)
    if target.kind == "skill":
        return snapshot.extensions.skill(target.key)
    return snapshot.extensions.task(target.scope, target.kind)


def _target(edit):
    if isinstance(edit, RuleEdit):
        return CertaintyTarget("rule", edit.rule_id)
    if isinstance(edit, ProtectedEdit):
        return CertaintyTarget("rule", edit.key)
    if isinstance(edit, CertaintyEdit):
        return edit.target
    return CertaintyTarget(edit.kind, edit.key, edit.scope)


def _protected_definition(snapshot, target, definition):
    if target.kind == "rule":
        return snapshot.protected(definition)
    if target.kind == "skill":
        return not definition.schema.revisable
    if target.kind != "predicate":
        return False
    return any(snapshot.protected(rule) for rule in _dependent_rules(snapshot, target.key))


def _dependent_rules(snapshot, predicate):
    affected = {predicate}
    while True:
        expanded = affected | {entry.schema.name for entry in snapshot.extensions.predicates
                               if any(term.predicate in affected for term in entry.conditions)}
        if expanded == affected:
            break
        affected = expanded
    return tuple(rule for rule in snapshot.rules if any(term.predicate in affected for term in rule.conditions)
                 or rule.effect is not None and rule.effect.predicate in affected)


def _weight(active, candidate, edit, support, regressions):
    target = _target(edit)
    old, new = _definition(active, target), _definition(candidate, target)
    # First rewrites carry the original task specification, which defaults to full certainty.
    prior = old.p if old is not None else 1.0 if target.scope is not None else None
    proposed = new.p if new is not None else None
    protected = any(definition is not None and _protected_definition(snapshot, target, definition)
                    for snapshot, definition in ((active, old), (candidate, new)))
    # A predicate edit can indirectly change a full-certainty rule's requirements.
    if target.kind == "predicate":
        protected |= any(rule.p == 1.0 for snapshot in (active, candidate) for rule in _dependent_rules(snapshot, target.key))
    return weigh_evidence(support, regressions, prior, proposed, active.domain.weighted_regression_budget,
                          protected=protected)


def _certainty_authorization(active, edit, policy):
    target = edit.target
    definition = _definition(active, target)
    if definition is None:
        return "certainty requires an active definition"
    if target.kind == "rule" and not active.protected(definition):
        return None
    protected = _protected_definition(active, target, definition)
    kind = "protected" if target.kind == "rule" else target.kind
    if policy is None or (kind, target.scope) not in policy.grants:
        return "certainty change is unauthorized for this definition"
    if protected:
        ids = ({rule.id for rule in _dependent_rules(active, target.key) if active.protected(rule)}
               if target.kind == "predicate" else {target.key})
        if any((key, "certainty") not in policy.protected_edits for key in ids):
            return "protected certainty change is unauthorized"
    return None


def _calibrated_snapshot(active, target, definition, p):
    updated = replace(definition, p=p)
    if target.kind == "rule":
        return replace(active, version=active.version + 1,
                       rules=tuple(updated if rule.id == target.key else rule for rule in active.rules))
    field_name = {"predicate": "predicates", "skill": "skills"}.get(target.kind, "tasks")
    entries = tuple(updated if item is definition else item for item in getattr(active.extensions, field_name))
    return replace(active, version=active.version + 1, extensions=replace(active.extensions, **{field_name: entries}))


def _lift(facts, action, domain):
    predicates = {p.name: p for p in domain.predicates}
    types = domain.action(action.name).parameter_types
    for sign, values in ((True, facts.positive), (False, facts.negative)):
        for name, *args in values:
            schema = predicates.get(name)
            if schema is None or len(args) != len(schema.argument_types):
                continue
            slots = ([i for i, (value, kind) in enumerate(zip(action.arguments, types))
                      if value == arg and kind == expected]
                     for arg, expected in zip(args, schema.argument_types))
            for match in product(*slots):
                yield Literal(name, match, sign)


def _id(action, conditions, effect):
    payload = repr((action, conditions, effect)).encode()
    return "learned:" + sha256(payload).hexdigest()[:24]


def _precondition_comparison(baseline, candidate, row):
    expected = row.outcome == Outcome.APPLIED
    old = False if baseline.resolve_effects(row.action, row.before).conflicts else baseline.applicability(row.action, row.before)
    new = False if candidate.resolve_effects(row.action, row.before).conflicts else candidate.applicability(row.action, row.before)
    improves = old is not None and old != expected and new == expected
    worsens = new is not None and new != expected and new != old
    return improves, worsens, old is None or new is None


def _effect_comparison(baseline, candidate, row):
    old_result = baseline.resolve_effects(row.action, row.before)
    new_result = candidate.resolve_effects(row.action, row.before)
    old_writes, new_writes = old_result.writes, new_result.writes
    old_unknown, new_unknown = old_result.unknown, new_result.unknown
    if candidate.applicability(row.action, row.before) is False:
        previously_allowed = baseline.applicability(row.action, row.before) is not False and not old_result.conflicts
        return False, previously_allowed, bool(new_unknown)
    if new_result.conflicts:
        return False, not old_result.conflicts, bool(new_unknown)
    facts = (old_writes.positive ^ new_writes.positive) | (old_writes.negative ^ new_writes.negative)
    supports, contradicts = False, False
    unknown = bool(old_unknown or new_unknown)
    for fact in facts | old_result.conflicts:
        before, after = row.before.truth(fact), row.after.truth(fact)
        old, new = old_writes.truth(fact), new_writes.truth(fact)
        previous = old if old is not None or fact in old_unknown else before
        revised = new if new is not None or fact in new_unknown else before
        if after is None:
            unknown = True
            continue
        if previous is None or revised is None or (new is not None and before is None):
            unknown = True
        # Adding a prediction needs an observed change. Removing one needs a
        # contradicted write and a known frame value that matches the result.
        supports |= previous is not None and previous != after and revised == after and (
            new is None or before is not None and before != after
        )
        contradicts |= revised is not None and revised != after and revised != previous
        if fact in old_result.conflicts:
            contradicts |= revised is not None and revised != after
    if old_result.conflicts:
        recovered = row.before.update(new_writes.positive, new_writes.negative)
        supports |= all(fact not in new_unknown and row.after.truth(fact) is not None
                        and recovered.truth(fact) == row.after.truth(fact) for fact in old_result.conflicts)
    return supports, contradicts, unknown


class RuleRevisionEngine:
    """A thread-safe, in-process store of immutable rule versions.

    Adapters supply observation provenance, episode IDs and a regression check.
    Run proposals against a snapshot and bind the returned version between episodes.
    """

    def __init__(self, domain: RuleDomain, *, min_improved_episodes: int = 3,
                 audit_log: str | PathLike[str] | None = None,
                 policy: RevisionPolicy | None = None, providers=None, executors=None):
        if type(min_improved_episodes) is not int or min_improved_episodes < 1:
            raise ValueError("min_improved_episodes must be a positive integer")
        self.min_improved_episodes = min_improved_episodes
        self._lock = Lock()
        self._policy = policy
        protected = frozenset(rule.id for rule in domain.initial_rules
                              if not rule.revisable or not domain.action(rule.action).revisable)
        self._active = RuleSet(domain, 0, domain.initial_rules, ExtensionState(
            protected_ids=protected, providers=providers or {}, executors=executors or {},
        ))
        self._versions = {0: self._active}
        self._reports = {}
        self._history = []
        self._audit_path = Path(audit_log).resolve() if audit_log is not None else None
        if self._audit_path is not None:
            self._audit_path.parent.mkdir(parents=True, exist_ok=True)
            self._audit_run = uuid4().hex
            self._audit_sequence = 0
            self._audit("initialized", version=0, min_improved_episodes=min_improved_episodes,
                        rules=[asdict(rule) for rule in domain.initial_rules],
                        policy_revision=policy.revision if policy else None)

    def set_extension_policy(self, policy: RevisionPolicy):
        with self._lock:
            if self._policy is not None and policy.revision <= self._policy.revision:
                raise ValueError("extension policy revision must increase")
            self._audit("policy_updated", policy_revision=policy.revision)
            self._policy = policy

    def _audit(self, event, *, baseline=None, edit=None, **details):
        """Append a complete event while the engine lock is held."""
        if self._audit_path is None:
            return
        weighted = details.get("weighted")
        if weighted is not None:
            details["weighted"] = {**weighted, "net": weighted["support"] - weighted["regression"]}
        if event == "validated":
            details["episode_counts"] = {key: len({row[0] for row in details.get(key, ())})
                                         for key in ("supporting", "counterexamples", "unknown")}
        event_fields = {}
        if baseline is not None:
            event_fields["baseline_version"] = baseline.version
        if isinstance(edit, CertaintyEdit):
            change = {"kind": "certainty", "target": asdict(edit.target),
                      "discovery": [(row.id, row.supported, row.observed, row.version, row.definition_id, row.provenance)
                                    for row in edit.discovery]}
            fingerprint = json.dumps([baseline.version, change], sort_keys=True).encode("utf-8")
            event_fields.update(revision_id=sha256(fingerprint).hexdigest(), edit=change)
        elif isinstance(edit, ExtensionEdit):
            change = asdict(edit)
            change.update(kind=edit.kind, key=edit.key, scope=edit.scope)
            if isinstance(edit, ProtectedEdit):
                old = next((rule for rule in baseline.rules if rule.id == edit.key), None)
                change["before"] = asdict(old) if old else None
            if edit.kind == "predicate":
                old = next((item for item in baseline.extensions.predicates if item.schema.name == edit.key), None)
                change["before"] = asdict(old) if old else None
            if edit.scope is not None:
                old = baseline.extensions.task(edit.scope, edit.kind)
                change["before"] = old.replacement if old else edit.original
            change = json.loads(json.dumps(change, default=sorted))
            fingerprint = json.dumps([baseline.version, change], sort_keys=True).encode("utf-8")
            event_fields.update(revision_id=sha256(fingerprint).hexdigest(), edit=change)
        elif edit is not None:
            old = next((rule for rule in baseline.rules if rule.id == edit.rule_id), None)
            change = {
                "action": edit.action, "rule_id": edit.rule_id,
                "operation": "remove" if edit.replacement is None else "add" if old is None else "replace",
                "before": asdict(old) if old is not None else None,
                "after": asdict(edit.replacement) if edit.replacement is not None else None,
                "discovery_episodes": sorted(edit.discovery_episodes),
            }
            fingerprint = json.dumps([baseline.version, change], sort_keys=True).encode("utf-8")
            event_fields.update(revision_id=sha256(fingerprint).hexdigest(), edit=change)
        sequence = self._audit_sequence + 1
        record = {
            "schema_version": 1, "run_id": self._audit_run, "sequence": sequence,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "domain": self._active.domain.name, "event": event, **event_fields, **details,
        }
        with self._audit_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._audit_sequence = sequence

    @property
    def active(self) -> RuleSet:
        with self._lock:
            return self._active

    @property
    def history(self):
        """Published reports and rollback records, in publication order."""
        with self._lock:
            return tuple(self._history)

    @property
    def validation_history(self):
        with self._lock:
            return tuple(self._reports.values())

    def _require_snapshot(self, active):
        with self._lock:
            if self._versions.get(active.version) is not active:
                raise ValueError("rule set is not a snapshot from this engine")

    def certainty_definition_id(self, target: CertaintyTarget, *, snapshot: RuleSet | None = None) -> str:
        """Identify the exact active definition an independent label refers to."""
        snapshot = self.active if snapshot is None else snapshot
        self._require_snapshot(snapshot)
        definition = _definition(snapshot, target)
        if definition is None:
            raise ValueError("certainty requires an active definition")
        encoded = json.dumps([snapshot.domain.name, asdict(target), asdict(definition)], sort_keys=True, default=sorted)
        return sha256(encoded.encode("utf-8")).hexdigest()

    @staticmethod
    def _rows(domain, evidence):
        rows = tuple(evidence)
        if len({row.id for row in rows}) != len(rows):
            raise ValueError("duplicate episode and step in evidence")
        for row in rows:
            if (not row.episode_id or not row.provenance or type(row.step_id) is not int or row.step_id < 0
                    or not isinstance(row.outcome, Outcome) or type(row.observed) is not bool):
                raise ValueError("evidence needs episode, step, provenance and outcome")
            domain.check_action(row.action)
        return rows

    @staticmethod
    def _candidate(active, edit):
        schema = active.domain.action(edit.action)
        current = next((rule for rule in active.rules if rule.id == edit.rule_id), None)
        proposed = edit.replacement
        if (not schema.revisable or edit.rule_id in active.extensions.protected_ids
                or current is not None and (not current.revisable or current.action != edit.action)):
            raise ValueError(f"rule {edit.rule_id!r} is protected or belongs to another action")
        if proposed is None and current is None:
            raise ValueError("cannot remove an absent rule")
        if proposed is not None and (proposed.id != edit.rule_id or proposed.action != edit.action
                                     or not proposed.revisable):
            raise ValueError("replacement must preserve ID, action and editability")
        if current is not None and proposed is not None and (current.effect is None) != (proposed.effect is None):
            raise ValueError("replacement must preserve rule kind")
        if current is not None and proposed is not None and replace(current, p=proposed.p) == proposed:
            raise ValueError("use certainty calibration to update a rule's priority alone")
        rules = tuple(rule for rule in active.rules if rule.id != edit.rule_id)
        if proposed is not None:
            rules += (proposed,)
        return RuleSet(active.domain, active.version + 1, rules, active.extensions)

    def propose(self, active: RuleSet, discovery: Iterable[TransitionEvidence] = (), *,
                extensions=(), certainty=()) -> tuple[RuleEdit | ExtensionEdit | CertaintyEdit, ...]:
        """Mine single-rule edits, using observed action slots and fact changes.

        Search single and two-literal guards. A supplied typed edit can use a
        longer conjunction and goes through the same validation.
        """
        self._require_snapshot(active)
        rows = self._rows(active.domain, discovery)
        episodes = frozenset(row.episode_id for row in rows)
        proposals = []
        writable = {p.name for p in active.domain.predicates if p.writable}
        for action in active.domain.actions:
            if not action.revisable:
                continue
            relevant = tuple(row for row in rows if row.action.name == action.name and row.observed
                             and row.outcome in (Outcome.APPLIED, Outcome.PRECONDITION_REJECTED))
            if not relevant:
                continue
            conditions = set()
            effect_guards = {}
            for row in relevant:
                observed = sorted(set(_lift(row.before, row.action, active.domain)))
                if row.outcome == Outcome.PRECONDITION_REJECTED:
                    conditions.update((replace(literal, positive=not literal.positive),) for literal in observed)
                    continue
                guards = {guard for size in (1, 2) for guard in combinations(observed, size)}
                conditions.update(guards)
                for literal in _lift(row.after, row.action, active.domain):
                    if literal.predicate in writable and literal.truth(row.action.arguments, row.before) is False:
                        effect_guards.setdefault(literal, {()}).update(guards)
            existing = tuple(rule for rule in active.rules if rule.action == action.name)
            structures = [(guard, None) for guard in sorted(conditions)]
            structures.extend((guard, effect) for effect, guards in sorted(effect_guards.items())
                              for guard in sorted(guards))
            for rule in existing:
                if not rule.revisable:
                    continue
                edits = [RuleEdit(action.name, rule.id, None, episodes)]
                options = set(structures)
                if rule.effect is not None:
                    # Narrow a spurious effect even if its true cases do not change a fact.
                    options.update((guard, rule.effect) for guard in conditions)
                edits.extend(RuleEdit(action.name, rule.id, replace(rule, conditions=guard, effect=effect), episodes)
                             for guard, effect in sorted(options, key=repr)
                             if (effect is None) == (rule.effect is None)
                             and (guard, effect) != (rule.conditions, rule.effect))
                proposals.extend(edits)
            proposals.extend(RuleEdit(action.name, key, Rule(key, action.name, guard, effect, True), episodes)
                             for guard, effect in structures
                             if not any((guard, effect) == (rule.conditions, rule.effect) for rule in existing)
                             for key in (_id(action.name, guard, effect),))
        ranked = []
        for edit in proposals:
            try:
                candidate = self._candidate(active, edit)
            except ValueError:
                continue
            support, regressions, _unknown = self._compare(active, candidate, edit, rows)
            weighted = _weight(active, candidate, edit, support, regressions)
            if weighted.passes:
                complexity = len(edit.replacement.conditions) if edit.replacement is not None else 0
                ranked.append((-weighted.net, -len({episode for episode, _ in support}), complexity, repr(edit), edit))
        ordered = tuple(item[-1] for item in sorted(ranked, key=lambda item: item[:-1]))
        ordered += tuple(discover_extensions(active, extensions))
        ordered += tuple(certainty)
        if self._audit_path is not None:
            with self._lock:
                for rank, edit in enumerate(ordered, 1):
                    self._audit("proposed", baseline=active, edit=edit, rank=rank)
        return ordered

    @staticmethod
    def _compare(active, candidate, edit, rows):
        subject = edit.replacement or next(rule for rule in active.rules if rule.id == edit.rule_id)
        support, regressions, unknown = [], [], []
        for row in rows:
            if row.action.name != edit.action:
                continue
            if not row.observed or row.outcome in (Outcome.OTHER_FAILURE, Outcome.UNKNOWN):
                unknown.append(row.id)
                continue
            if subject.effect is not None and row.outcome != Outcome.APPLIED:
                continue
            compare = _precondition_comparison if subject.effect is None else _effect_comparison
            improves, worsens, uncertain = compare(active, candidate, row)
            if improves:
                support.append(row.id)
            if worsens:
                regressions.append(row.id)
            if uncertain:
                unknown.append(row.id)
        return tuple(support), tuple(regressions), tuple(unknown)

    def validate(self, active: RuleSet, proposal: RuleEdit | ExtensionEdit | CertaintyEdit, held_out: Iterable,
                 regression_check: Callable[[RuleSet], bool], *, compile_extension=None,
                 certainty_replay=()) -> ValidationReport:
        self._require_snapshot(active)
        if isinstance(proposal, CertaintyEdit):
            return self._validate_certainty(active, proposal, tuple(held_out), regression_check, tuple(certainty_replay))
        if isinstance(proposal, ExtensionEdit):
            return self._validate_extension(active, proposal, tuple(held_out), regression_check, compile_extension)
        try:
            rows = self._rows(active.domain, held_out)
            if proposal.discovery_episodes & {row.episode_id for row in rows}:
                raise ValueError("discovery and held-out episodes must be disjoint")
            candidate = self._candidate(active, proposal)
        except ValueError as exc:
            with self._lock:
                self._audit("validation_error", baseline=active, edit=proposal, stage="inputs", error=str(exc))
            raise
        support, regressions, unknown = self._compare(active, candidate, proposal, rows)
        weighted = _weight(active, candidate, proposal, support, regressions)
        eligible = len({episode for episode, _ in support}) >= self.min_improved_episodes and weighted.passes
        try:
            regression_passed = bool(regression_check(candidate)) if eligible else None
        except Exception as exc:
            with self._lock:
                self._audit("validation_error", baseline=active, edit=proposal, stage="regression",
                            error_type=type(exc).__name__)
            raise
        cited = set(support) | set(regressions) | set(unknown)
        provenance = tuple((row.id, row.provenance) for row in rows if row.id in cited)
        report = ValidationReport(active.version, proposal, candidate, support, regressions,
                                  unknown, provenance, regression_passed, regression_passed is True, weighted=weighted)
        with self._lock:
            self._audit("validated", baseline=active, edit=proposal, candidate_version=candidate.version,
                        passed=report.passed, regression_passed=regression_passed,
                        supporting=support, counterexamples=regressions, unknown=unknown,
                        provenance=provenance, weighted=asdict(weighted))
            self._reports[id(report)] = report
        return report

    def _validate_extension(self, active, proposal, rows, regression_check, compile_extension):
        with self._lock:
            policy = self._policy
        reason = authorization(active, proposal, policy)
        candidate, support, contradictions, unknown, sources = active, (), (), (), ()
        weighted = None
        passed = None
        if reason is None:
            try:
                candidate = candidate_extension(active, proposal)
                if compile_extension is None:
                    raise ValueError("extension requires a candidate compiler")
                checks = compile_extension(candidate, proposal)
                if not isinstance(checks, ExtensionChecks):
                    raise TypeError("candidate compiler must return ExtensionChecks")
                if isinstance(proposal, ProtectedEdit):
                    rows = self._rows(active.domain, rows)
                    episodes = proposal.discovery_episodes | proposal.rule.discovery_episodes
                    if episodes & {row.episode_id for row in rows}:
                        raise ValueError("discovery and held-out episodes must be disjoint")
                    support, contradictions, unknown = self._compare(active, candidate, proposal.rule, rows)
                    sources = tuple((row.id, row.provenance) for row in rows)
                    coverage = True
                else:
                    support, contradictions, unknown, coverage = compare_extension(candidate, proposal, rows, checks)
                    sources = tuple((row.ref.id, row.ref.provenance) for row in rows)
                weighted = _weight(active, candidate, proposal, support, contradictions)
                if coverage and weighted.passes and len({episode for episode, _ in support}) >= self.min_improved_episodes:
                    passed = bool(checks.invariants() and regression_check(candidate))
                    reason = None if passed else "invariant or agent regression failed"
                else:
                    reason = "held-out evidence failed coverage or consistency checks"
            except (TypeError, ValueError) as exc:
                reason = str(exc)
        revision = policy.revision if policy is not None else None
        report = ValidationReport(active.version, proposal, candidate, support, contradictions, unknown,
                                  sources, passed, passed is True, revision, reason, weighted)
        with self._lock:
            self._audit("validated", baseline=active, edit=proposal, policy_revision=revision,
                        passed=report.passed, reason=reason, candidate_version=candidate.version,
                        regression_passed=passed, supporting=support, counterexamples=contradictions,
                        unknown=unknown, provenance=sources, weighted=asdict(weighted) if weighted else None)
            self._reports[id(report)] = report
        return report

    def _validate_certainty(self, active, proposal, held_out, regression_check, replay):
        with self._lock:
            policy = self._policy
        target = proposal.target
        reason = _certainty_authorization(active, proposal, policy)
        candidate, weighted, passed = active, None, None
        support, regressions, unknown, provenance = (), (), (), ()
        counts = {}
        if reason is None:
            try:
                definition_id = self.certainty_definition_id(target, snapshot=active)
                discovery = episode_labels(proposal.discovery, target, active.version, definition_id)
                test = episode_labels(held_out, target, active.version, definition_id)
                discovery_ids = {row.episode_id for row in proposal.discovery}
                if discovery_ids & {row.episode_id for row in held_out}:
                    raise ValueError("certainty discovery and held-out episodes must be disjoint")
                if len(discovery) < 3 or len(test) < self.min_improved_episodes:
                    raise ValueError("not enough decisive certainty episodes")
                definition = _definition(active, target)
                old = definition.p
                new = (2 * old + sum(discovery.values())) / (2 + len(discovery))
                candidate = _calibrated_snapshot(active, target, definition, new)
                before_error, after_error = squared_error(test.values(), old), squared_error(test.values(), new)
                counts = {"discovery": len(discovery), "held_out": len(test),
                          "discovery_supported": sum(discovery.values()), "held_out_supported": sum(test.values()),
                          "prior_squared_error": before_error, "proposed_squared_error": after_error}
                support = tuple(row.id for row in held_out if row.observed and row.supported is not None
                                and (old - row.supported) ** 2 > (new - row.supported) ** 2)
                unknown = tuple(row.id for row in held_out if row.supported is None or not row.observed)
                provenance = tuple((row.id, row.provenance) for row in held_out)
                weighted = WeightedEvidence(old, new, max(0.0, before_error - after_error),
                                            max(0.0, after_error - before_error), active.domain.weighted_regression_budget)
                if before_error <= after_error:
                    reason = "held-out certainty squared error did not improve"
                if reason is None and target.kind == "rule" and active.needs_conflict_replay(
                        definition, _definition(candidate, target)):
                    held_replay = self._rows(active.domain, replay)
                    if discovery_ids & {row.episode_id for row in held_replay}:
                        raise ValueError("certainty replay must be disjoint from discovery")
                    edit = RuleEdit(definition.action, definition.id, _definition(candidate, target),
                                    frozenset(discovery_ids))
                    behavior_support, regressions, behavior_unknown = self._compare(active, candidate, edit, held_replay)
                    unknown += behavior_unknown
                    provenance += tuple((row.id, row.provenance) for row in held_replay)
                    behavior = _weight(active, candidate, edit, behavior_support, regressions)
                    counts["conflict_replay"] = asdict(behavior)
                    if not behavior.passes or len({row[0] for row in behavior_support}) < self.min_improved_episodes:
                        reason = "certainty changes a conflict winner without passing held-out behavior replay"
                if reason is None:
                    passed = bool(regression_check(candidate))
                    reason = None if passed else "invariant or agent regression failed"
            except (TypeError, ValueError) as exc:
                reason = str(exc)
        revision = policy.revision if policy is not None else None
        report = ValidationReport(active.version, proposal, candidate, support, regressions, unknown,
                                  provenance, passed, passed is True, revision, reason, weighted)
        with self._lock:
            self._audit("validated", baseline=active, edit=proposal, policy_revision=revision, passed=report.passed,
                        reason=reason, weighted=asdict(weighted) if weighted else None, evidence_counts=counts,
                        supporting=support, counterexamples=regressions, unknown=unknown, provenance=provenance)
            self._reports[id(report)] = report
        return report

    def _publish(self, rule_set, record):
        self._versions[rule_set.version] = rule_set
        self._history.append(record)
        self._active = rule_set
        return rule_set

    def activate(self, report: ValidationReport, expected_version: int) -> RuleSet:
        with self._lock:
            trusted = self._reports.get(id(report)) is report
            baseline = self._versions.get(report.baseline_version) if trusted else None
            edit = report.edit if trusted else None
            if expected_version != self._active.version or report.baseline_version != expected_version:
                self._audit("activation_rejected", baseline=baseline, edit=edit, reason="stale_version",
                            expected_version=expected_version, active_version=self._active.version)
                raise ValueError("stale rule revision")
            if not trusted or not report.passed:
                self._audit("activation_rejected", baseline=baseline, edit=edit, reason="no_passing_report",
                            expected_version=expected_version, active_version=self._active.version)
                raise ValueError("activation requires a passing report from this engine")
            if isinstance(edit, ExtensionEdit):
                policy = self._policy
                if policy is None or report.policy_revision != policy.revision or authorization(baseline, edit, policy):
                    self._audit("activation_rejected", baseline=baseline, edit=edit, reason="stale_policy",
                                policy_revision=policy.revision if policy else None)
                    raise ValueError("extension policy changed after validation")
            if isinstance(edit, CertaintyEdit):
                policy = self._policy
                revision = policy.revision if policy else None
                if report.policy_revision != revision or _certainty_authorization(baseline, edit, policy):
                    self._audit("activation_rejected", baseline=baseline, edit=edit, reason="stale_policy",
                                policy_revision=revision)
                    raise ValueError("certainty policy changed after validation")
            self._audit("activated", baseline=baseline, edit=edit, version=report.candidate.version,
                        weighted=asdict(report.weighted) if report.weighted else None,
                        **({"policy_revision": report.policy_revision} if isinstance(edit, (ExtensionEdit, CertaintyEdit)) else {}))
            return self._publish(report.candidate, report)

    def revise(self, discovery: Iterable[TransitionEvidence], held_out: Iterable[TransitionEvidence],
               regression_check: Callable[[RuleSet], bool], *, extensions=(),
               extension_held_out=None, compile_extension=None, certainty=(), certainty_held_out=None,
               certainty_replay=None) -> RuleSet:
        """Automatically publish the highest-scoring passing candidate."""
        active, held_out = self.active, tuple(held_out)
        passing = []
        for edit in self.propose(active, discovery, extensions=extensions, certainty=certainty):
            evidence, replay = held_out, ()
            if isinstance(edit, ExtensionEdit):
                evidence = (extension_held_out or {}).get((edit.kind, edit.key), ())
            if isinstance(edit, CertaintyEdit):
                evidence = (certainty_held_out or {}).get(edit.target, ())
                replay = (certainty_replay or {}).get(edit.target, ())
            report = self.validate(active, edit, evidence, regression_check, compile_extension=compile_extension,
                                   certainty_replay=replay)
            if report.passed:
                passing.append(report)
        if passing:
            passing.sort(key=lambda report: (-report.weighted.net, -len({row[0] for row in report.supporting})))
            with self._lock:
                for rank, report in enumerate(passing, 1):
                    self._audit("ranked", baseline=active, edit=report.edit, rank=rank, weighted=asdict(report.weighted))
            return self.activate(passing[0], active.version)
        with self._lock:
            self._audit("no_revision", baseline=active, active_version=self._active.version)
            return self._active

    def revise_rollouts(self, discovery, held_out, regression_check, **options) -> RuleSet:
        """Revise from measured transitions in disjoint rollout cohorts."""
        from ..rollouts import rollout_index

        discovery_records = rollout_index(discovery)
        held_out_records = rollout_index(held_out)
        if discovery_records.keys() & held_out_records.keys():
            raise ValueError("rule revision rollout cohorts must be disjoint by episode")
        return self.revise(
            (step for record in discovery_records.values() for step in record.transitions),
            (step for record in held_out_records.values() for step in record.transitions),
            regression_check,
            **options,
        )

    def rollback(self, version: int, *, expected_version: int) -> RuleSet:
        with self._lock:
            if expected_version != self._active.version:
                self._audit("rollback_rejected", expected_version=expected_version, requested_version=version,
                            active_version=self._active.version, reason="stale_version")
                raise ValueError("stale rule rollback")
            if version not in self._versions or version >= expected_version:
                self._audit("rollback_rejected", expected_version=expected_version, requested_version=version,
                            active_version=self._active.version, reason="no_earlier_version")
                raise ValueError("rollback requires an earlier published version")
            restored = replace(self._versions[version], version=expected_version + 1)
            self._audit("rolled_back", baseline=self._active, restored_from=version, version=restored.version)
            return self._publish(restored, ("rollback", expected_version, version, restored.version))

    def export_action_snapshots(self):
        """Return portable snapshots for an action-rule-only campaign."""
        with self._lock:
            for snapshot in self._versions.values():
                extensions = snapshot.extensions
                if (snapshot.domain != self._versions[0].domain or extensions.predicates or
                        extensions.skills or extensions.tasks or extensions.providers or extensions.executors):
                    raise ValueError("action checkpoints cannot serialize domain extensions or callbacks")
            return {
                "domain": self._active.domain.name,
                "domain_id": sha256(json.dumps(asdict(self._active.domain), sort_keys=True).encode()).hexdigest(),
                "active_version": self._active.version,
                "versions": [[version, [asdict(rule) for rule in snapshot.rules]]
                             for version, snapshot in sorted(self._versions.items())],
            }

    def prepare_action_restore(self, payload):
        """Validate portable action snapshots before a trainer restores tensors."""
        with self._lock:
            base = self._versions[0]
        domain_id = sha256(json.dumps(asdict(base.domain), sort_keys=True).encode()).hexdigest()
        if payload.get("domain") != base.domain.name or payload.get("domain_id") != domain_id:
            raise ValueError("revision checkpoint belongs to another rule domain")

        def parse(record):
            effect = record.get("effect")
            return Rule(record["id"], record["action"], tuple(Literal(**term) for term in record["conditions"]),
                        None if effect is None else Literal(**effect), record["revisable"], record["p"])

        versions = {}
        protected = {rule.id: rule for rule in base.rules if base.protected(rule)}
        for index, (version, rules) in enumerate(payload["versions"]):
            if type(version) is not int or version != index:
                raise ValueError("revision checkpoint versions must be contiguous")
            snapshot = replace(base, version=version, rules=tuple(parse(rule) for rule in rules))
            if {rule.id: rule for rule in snapshot.rules if snapshot.protected(rule)} != protected:
                raise ValueError("action checkpoint cannot change protected rules")
            versions[version] = snapshot
        active_version = payload.get("active_version")
        if versions.get(0) != base or type(active_version) is not int or active_version != len(versions) - 1:
            raise ValueError("revision checkpoint has no compatible seed or active version")
        return versions

    def restore_action_snapshots(self, payload):
        versions = self.prepare_action_restore(payload)
        with self._lock:
            restored = versions[payload["active_version"]]
            self._audit("checkpoint_restored", baseline=self._active, version=restored.version)
            self._versions = versions
            self._active = restored
            self._reports.clear()
            self._history.clear()
            return restored
