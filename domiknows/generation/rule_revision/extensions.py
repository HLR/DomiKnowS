"""Typed domain extensions and their independent evidence contracts."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from itertools import combinations, product
from types import MappingProxyType
from typing import TYPE_CHECKING

from ..grounded_facts import FactState
from .certainty import checked_certainty
from .rules import ActionSchema, GroundedAction, Literal, Outcome, PredicateSchema, Rule, RuleSet

if TYPE_CHECKING:
    from .engine import RuleEdit


@dataclass(frozen=True)
class PredicateDefinition:
    schema: PredicateSchema
    conditions: tuple[Literal, ...] = ()
    provider: str | None = None
    p: float = 1.0

    def __post_init__(self):
        object.__setattr__(self, "conditions", tuple(self.conditions))
        object.__setattr__(self, "p", checked_certainty(self.p))
        if self.schema.writable or bool(self.conditions) == bool(self.provider):
            raise ValueError("a read-only predicate needs exactly one definition or observation provider")


@dataclass(frozen=True)
class ActionTemplate:
    name: str
    arguments: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, "arguments", tuple(self.arguments))

    def ground(self, args):
        return GroundedAction(self.name, tuple(args[slot] for slot in self.arguments))


@dataclass(frozen=True)
class SkillDefinition:
    schema: ActionSchema
    steps: tuple[ActionTemplate, ...] = ()
    executor: str | None = None
    rules: tuple[Rule, ...] = ()
    p: float = 1.0

    def __post_init__(self):
        for name in ("steps", "rules"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "p", checked_certainty(self.p))
        if bool(self.steps) == bool(self.executor):
            raise ValueError("a skill needs exactly one composition or primitive executor")
        if any(rule.action != self.schema.name for rule in self.rules):
            raise ValueError("skill rules must target the new skill")


@dataclass(frozen=True)
class ExecutorRegistration:
    parameter_types: tuple[str, ...]
    execute: Callable[[GroundedAction, FactState], tuple[Outcome, FactState]]

    def __post_init__(self):
        object.__setattr__(self, "parameter_types", tuple(self.parameter_types))
        if not callable(self.execute):
            raise TypeError("primitive executors must be callable")


@dataclass(frozen=True)
class RevisionPolicy:
    revision: int
    grants: frozenset[tuple[str, str | None]] = frozenset()
    executors: frozenset[str] = frozenset()
    providers: frozenset[str] = frozenset()
    protected_edits: frozenset[tuple[str, str]] = frozenset()

    def __post_init__(self):
        for name in ("grants", "executors", "providers", "protected_edits"):
            object.__setattr__(self, name, frozenset(getattr(self, name)))
        if type(self.revision) is not int or self.revision < 0:
            raise ValueError("policy revision must be a nonnegative integer")


@dataclass(frozen=True, kw_only=True)
class ExtensionEdit:
    discovery_episodes: frozenset[str]

    def __post_init__(self):
        object.__setattr__(self, "discovery_episodes", frozenset(self.discovery_episodes))
        if not self.discovery_episodes or not all(self.discovery_episodes):
            raise ValueError("a revision needs discovery episode IDs")


@dataclass(frozen=True)
class PredicateEdit(ExtensionEdit):
    definition: PredicateDefinition
    kind = "predicate"
    scope = None

    @property
    def key(self):
        return self.definition.schema.name


@dataclass(frozen=True)
class SkillEdit(ExtensionEdit):
    definition: SkillDefinition
    kind = "skill"
    scope = None

    @property
    def key(self):
        return self.definition.schema.name


@dataclass(frozen=True)
class TaskEdit(ExtensionEdit):
    scope: str
    kind: str  # working_goal, task_goal, or sequence
    original: str | tuple[str, ...]
    replacement: str | tuple[str, ...]
    p: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "p", checked_certainty(self.p))
        if not self.scope or self.kind not in {"working_goal", "task_goal", "sequence"}:
            raise ValueError("task revisions require a task scope and recognized target")
        expected = tuple if self.kind == "sequence" else str
        if any(not value or not isinstance(value, expected) for value in (self.original, self.replacement)):
            raise ValueError("goal text or an explicit nonempty skill sequence is required")
        if self.kind == "sequence" and not all(isinstance(skill, str) and skill
                                                for skill in (*self.original, *self.replacement)):
            raise ValueError("sequence skills must be named")

    @property
    def key(self):
        return self.scope


@dataclass(frozen=True)
class ProtectedEdit(ExtensionEdit):
    rule: "RuleEdit"
    kind = "protected"
    scope = None

    @property
    def key(self):
        return self.rule.rule_id


@dataclass(frozen=True)
class EvidenceRef:
    episode_id: str
    case_id: str
    provenance: str

    @property
    def id(self):
        return self.episode_id, self.case_id


@dataclass(frozen=True)
class PredicateExample:
    ref: EvidenceRef
    arguments: tuple[str, ...]
    facts: FactState
    expected: bool | None


@dataclass(frozen=True)
class SkillExample:
    ref: EvidenceRef
    action: GroundedAction
    before: FactState
    after: FactState
    outcome: Outcome
    steps: tuple[GroundedAction, ...] = ()


@dataclass(frozen=True)
class TraceExample:
    ref: EvidenceRef
    actions: tuple[GroundedAction, ...]
    before: FactState
    accepted: bool


@dataclass(frozen=True)
class TraceCheck:
    decoded: bool
    verified: bool
    reachable: bool


@dataclass(frozen=True)
class ExtensionChecks:
    """Adapter-compiled checks, scoped to one immutable candidate snapshot."""

    invariants: Callable[[], bool]
    skill: Callable[[SkillExample], SkillExample] | None = None
    trace: Callable[[TraceExample], TraceCheck] | None = None


@dataclass(frozen=True)
class PredicateDiscovery:
    schema: PredicateSchema
    examples: tuple[PredicateExample, ...]


@dataclass(frozen=True)
class SkillDiscovery:
    schema: ActionSchema
    examples: tuple[SkillExample, ...]
    rules: tuple[Rule, ...] = ()


@dataclass(frozen=True)
class ExtensionState:
    predicates: tuple[PredicateDefinition, ...] = ()
    skills: tuple[SkillDefinition, ...] = ()
    tasks: tuple[TaskEdit, ...] = ()
    protected_ids: frozenset[str] = frozenset()
    providers: MappingProxyType = field(default_factory=lambda: MappingProxyType({}), repr=False, compare=False)
    executors: MappingProxyType = field(default_factory=lambda: MappingProxyType({}), repr=False, compare=False)

    def __post_init__(self):
        for name in ("predicates", "skills", "tasks"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for name in ("providers", "executors"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        object.__setattr__(self, "protected_ids", frozenset(self.protected_ids))

    def task(self, scope, kind):
        return next((task for task in self.tasks if (task.scope, task.kind) == (scope, kind)), None)

    def truth(self, fact, state):
        name, *args = fact
        definition = next((item for item in self.predicates if item.schema.name == name), None)
        if definition is None:
            return state.truth(fact)
        if len(args) != len(definition.schema.argument_types):
            raise ValueError(f"incorrect argument count for {name!r}")
        if definition.provider is not None:
            value = self.providers[definition.provider](tuple(args), state)
            if value is not None and type(value) is not bool:
                raise TypeError("observation providers must return true, false, or unknown")
            return value
        values = tuple(self.truth(literal.ground(args), state) for literal in definition.conditions)
        if any(value is not None and value != literal.positive for value, literal in zip(values, definition.conditions)):
            return False
        return None if None in values else True

    def expand(self, action):
        skill = self.skill(action.name)
        if skill is None or skill.executor is not None:
            return (action,)
        return tuple(part for step in skill.steps for part in self.expand(step.ground(action.arguments)))

    def skill(self, name):
        return next((item for item in self.skills if item.schema.name == name), None)


def _check_slots(slots, source_types, target_types):
    if (any(type(slot) is not int or not 0 <= slot < len(source_types) for slot in slots)
            or tuple(source_types[slot] for slot in slots) != target_types):
        raise ValueError("incompatible argument binding")


def _check_cycles(dependencies):
    visiting, finished = set(), set()

    def visit(name):
        if name in visiting:
            raise ValueError(f"cyclic extension dependency at {name!r}")
        if name in dependencies and name not in finished:
            visiting.add(name)
            for child in dependencies[name]:
                visit(child)
            visiting.remove(name)
            finished.add(name)

    for name in dependencies:
        visit(name)


def authorization(active, edit, policy):
    if policy is None or (edit.kind, edit.scope) not in policy.grants:
        return "extension or task scope is unauthorized"
    if isinstance(edit, SkillEdit) and edit.definition.executor and edit.definition.executor not in policy.executors:
        return "primitive executor is unauthorized"
    if isinstance(edit, PredicateEdit):
        if edit.definition.provider and edit.definition.provider not in policy.providers:
            return "observation provider is unauthorized"
        affected = {edit.key}
        while True:
            expanded = affected | {definition.schema.name for definition in active.extensions.predicates
                                   if any(term.predicate in affected for term in definition.conditions)}
            if expanded == affected:
                break
            affected = expanded
        for rule in active.rules:
            if rule.id in active.extensions.protected_ids and any(
                term.predicate in affected for term in (*rule.conditions, *((rule.effect,) if rule.effect else ()))
            ) and (rule.id, "predicate_dependency") not in policy.protected_edits:
                return f"protected dependency {rule.id!r} is unauthorized"
    if isinstance(edit, ProtectedEdit):
        operation = "remove" if edit.rule.replacement is None else "replace"
        if (edit.key, operation) not in policy.protected_edits:
            return "protected rule or operation is unauthorized"
        current = next((rule for rule in active.rules if rule.id == edit.key), None)
        if (current is not None and edit.rule.replacement is not None and edit.rule.replacement.p != current.p
                and (edit.key, "certainty") not in policy.protected_edits):
            return "protected certainty change is unauthorized"
    return None


def candidate_extension(active, edit):
    domain, rules, state = active.domain, active.rules, active.extensions
    if isinstance(edit, PredicateEdit):
        definition = edit.definition
        schemas = {schema.name: schema for schema in domain.predicates}
        old = schemas.get(edit.key)
        if old is not None and old != definition.schema:
            raise ValueError("predicate replacement must preserve its read-only signature")
        schemas[edit.key] = definition.schema
        for literal in definition.conditions:
            target = schemas.get(literal.predicate)
            if target is None:
                raise ValueError(f"unknown predicate {literal.predicate!r}")
            _check_slots(literal.arguments, definition.schema.argument_types, target.argument_types)
        if definition.provider and not callable(state.providers.get(definition.provider)):
            raise ValueError("observation provider is unavailable")
        previous = next((item for item in state.predicates if item.schema.name == edit.key), None)
        if previous is not None and replace(previous, p=definition.p) == definition:
            raise ValueError("use certainty calibration to update an existing predicate's priority")
        definitions = tuple(item for item in state.predicates if item.schema.name != edit.key) + (definition,)
        _check_cycles({item.schema.name: {term.predicate for term in item.conditions} for item in definitions})
        domain = replace(domain, predicates=tuple(schemas.values()))
        state = replace(state, predicates=definitions)
    elif isinstance(edit, SkillEdit):
        definition = edit.definition
        if any(rule.id in state.protected_ids for rule in definition.rules):
            raise ValueError("a new skill cannot reuse a protected rule ID")
        actions = {schema.name: schema for schema in domain.actions}
        if edit.key in actions:
            raise ValueError("new skills need a unique name")
        actions[edit.key] = definition.schema
        for step in definition.steps:
            if step.name not in actions:
                raise ValueError(f"unknown skill {step.name!r}")
            _check_slots(step.arguments, definition.schema.parameter_types, actions[step.name].parameter_types)
        if definition.executor:
            registration = state.executors.get(definition.executor)
            if registration is None or registration.parameter_types != definition.schema.parameter_types:
                raise ValueError("primitive executor unavailable or signature mismatch")
        skills = (*state.skills, definition)
        _check_cycles({skill.schema.name: {step.name for step in skill.steps} for skill in skills})
        domain = replace(domain, actions=tuple(actions.values()))
        rules += definition.rules
        state = replace(state, skills=skills, protected_ids=state.protected_ids |
                        {rule.id for rule in definition.rules if not rule.revisable or not definition.schema.revisable})
    elif isinstance(edit, TaskEdit):
        previous = state.task(edit.scope, edit.kind)
        if previous is not None and previous.original != edit.original:
            raise ValueError("task revision must preserve the original specification")
        if edit.replacement == (previous.replacement if previous is not None else edit.original):
            raise ValueError("task specification is already active")
        tasks = tuple(item for item in state.tasks if (item.scope, item.kind) != (edit.scope, edit.kind))
        state = replace(state, tasks=(*tasks, edit))
    elif isinstance(edit, ProtectedEdit):
        current = next((rule for rule in rules if rule.id == edit.key), None)
        proposed = edit.rule.replacement
        if current is None or edit.key not in state.protected_ids or current.action != edit.rule.action:
            raise ValueError("protected edit requires an existing protected rule")
        if proposed == current:
            raise ValueError("protected rule is already active")
        if proposed is not None and (proposed.id != current.id or proposed.action != current.action
                                     or proposed.revisable != current.revisable
                                     or (proposed.effect is None) != (current.effect is None)):
            raise ValueError("protected replacement must preserve identity, kind and editability")
        rules = tuple(rule for rule in rules if rule.id != edit.key)
        if proposed is not None:
            rules += (proposed,)
    else:
        raise TypeError("unknown extension proposal")
    return RuleSet(domain, active.version + 1, rules, state)


def discover_extensions(active, requests):
    for request in requests:
        if isinstance(request, ExtensionEdit):
            yield request
            continue
        schema, examples = request.schema, request.examples
        episodes = frozenset(row.ref.episode_id for row in examples)
        if isinstance(request, PredicateDiscovery):
            if not {True, False} <= {row.expected for row in examples}:
                continue
            terms = []
            for predicate in active.domain.predicates:
                if predicate.name == schema.name:
                    continue
                positions = [[index for index, value in enumerate(schema.argument_types) if value == kind]
                             for kind in predicate.argument_types]
                terms.extend(Literal(predicate.name, slots, sign) for slots in product(*positions) for sign in (True, False))
            for size in (1, 2):
                for guard in combinations(terms, size):
                    definition = PredicateDefinition(schema, guard)
                    state = replace(active.extensions, predicates=tuple(item for item in active.extensions.predicates
                                    if item.schema.name != schema.name) + (definition,))
                    if all(state.truth((schema.name, *row.arguments), row.facts) is row.expected for row in examples):
                        yield PredicateEdit(definition, discovery_episodes=episodes)
        elif isinstance(request, SkillDiscovery):
            applied = tuple(row for row in examples if row.outcome is Outcome.APPLIED)
            if len({row.ref.episode_id for row in applied}) < 2:
                continue
            if any(row.action.name != schema.name or len(row.action.arguments) != len(schema.parameter_types)
                   for row in applied):
                raise ValueError("skill discovery examples must bind the requested signature")
            first = applied[0]
            if not first.steps or len(set(first.action.arguments)) != len(first.action.arguments):
                continue
            if not all(arg in first.action.arguments for step in first.steps for arg in step.arguments):
                continue
            steps = tuple(ActionTemplate(step.name, tuple(first.action.arguments.index(arg) for arg in step.arguments))
                          for step in first.steps)
            if all(tuple(step.ground(row.action.arguments) for step in steps) == row.steps for row in applied):
                yield SkillEdit(SkillDefinition(schema, steps, rules=request.rules), discovery_episodes=episodes)
        else:
            raise TypeError("unknown extension discovery request")


def compare_extension(candidate, edit, rows, checks):
    """Evaluate evidence independently of the proposal miner."""
    expected_type = {"predicate": PredicateExample, "skill": SkillExample}.get(edit.kind, TraceExample)
    if any(not isinstance(row, expected_type) for row in rows):
        raise TypeError(f"{edit.kind} revision requires {expected_type.__name__} evidence")
    if len({row.ref.id for row in rows}) != len(rows) or any(
        not all((row.ref.episode_id, row.ref.case_id, row.ref.provenance)) for row in rows
    ):
        raise ValueError("held-out evidence needs unique episode/case IDs and provenance")
    if edit.discovery_episodes & {row.ref.episode_id for row in rows}:
        raise ValueError("discovery and held-out episodes must be disjoint")
    support, contradictions, unknown = [], [], []
    labels = set()
    for row in rows:
        if isinstance(row, PredicateExample):
            actual = candidate.fact_truth((edit.key, *row.arguments), row.facts)
            expected = row.expected
            matched = actual is expected
            if expected is None:
                unknown.append(row.ref.id)
                if matched:
                    continue
        elif isinstance(row, SkillExample):
            if checks.skill is None or row.action.name != edit.key:
                raise ValueError("skill evidence must exercise the proposed skill through the adapter")
            if row.outcome is Outcome.UNKNOWN:
                unknown.append(row.ref.id)
                continue
            actual = checks.skill(row)
            expected = row.outcome
            observed = row.after.positive | row.after.negative
            matched = (actual.outcome is row.outcome and actual.action == row.action
                       and tuple(actual.steps) == tuple(row.steps)
                       and all(actual.after.truth(fact) == row.after.truth(fact) for fact in observed))
            if row.outcome is Outcome.APPLIED:
                expected_steps = candidate.expand(row.action)
                matched &= tuple(row.steps) == expected_steps
                writes = candidate.effects(row.action, row.before)
                for fact in writes.positive | writes.negative:
                    if row.after.truth(fact) is None:
                        unknown.append(row.ref.id)
                        matched = False
                    else:
                        matched &= row.after.truth(fact) == writes.truth(fact)
        else:
            if checks.trace is None:
                raise ValueError("task revisions require a compiled decoder and verifier")
            actual = checks.trace(row)
            if actual.decoded != actual.verified:
                raise ValueError("decoder and verifier disagree on held-out trace")
            expected = row.accepted
            matched = actual.decoded == actual.verified == row.accepted and (not row.accepted or actual.reachable)
        if matched:
            labels.add(expected)
        (support if matched else contradictions).append(row.ref.id)
    required = {Outcome.APPLIED} if isinstance(edit, SkillEdit) else {True, False}
    if isinstance(edit, SkillEdit) and edit.definition.executor:
        required |= {Outcome.PRECONDITION_REJECTED, Outcome.OTHER_FAILURE}
    return tuple(support), tuple(contradictions), tuple(dict.fromkeys(unknown)), required <= labels
