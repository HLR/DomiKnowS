"""Complex VLABench tasks as DomiKnowS logical constraints.

``knowledge.tables`` holds the recipes, the scene roles, the hammer chain and the skill templates; this module
turns them into rules over one operation (variables ``q`` the request at this step, ``x`` its subject, ``y`` its destination,
``e``/``c``/``v``/``w`` the role-bearing entities of the scene) and over the finished plan:

* which objects a pick may take (``affordance``) and where they go (``destination``);
* the order of the steps, read from the operations already performed (``milestone_order``), so a decoder is
  stopped at the first operation that breaks it;
* at the end, every required step done (hard) and the goal facts true when they are known (``goal_completion``).

Observations only describe the episode: the task, the recipe named in the instruction, which scene entities
bind each role, which foods are present, the books' years and the requested direction, the operation, the
operations performed so far and the final facts. ``ComplexMonitor`` relays the rules through
``domiknows.generation.lc_relay`` into the grounded requirement families.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from domiknows.embodiedAgent.relations import scoped_relation
from domiknows.embodiedAgent.milestones import completion, predecessor
from domiknows.generation.dfa.predicate_monitor import PredicateEvent
from domiknows.generation.grounded_facts import Check
from domiknows.generation.lc_relay import RelayedKnowledge

from .tables import COMPLEX_ROLES, COMPLEX_TASK_ROLES, HAMMER_CHAIN, RECIPES

DOMAIN = "complex_task"


@dataclass(frozen=True)
class Step:
    skill: str
    source: str
    target: str | None = None
    final: str | None = None
    any_skill: bool = False  # Restrict every supplied destination for this role.
    any_source: bool = False  # One witness suffices for a chain step.


# A schema describes roles and obligations, never their satisfaction.
STEPS = {
    "cook_dishes": (Step("place", "ingredient", "plate", "at", any_skill=True),),
    "book_rearrange": (Step("pick", "book"), Step("push", "book", "shelf", "pushed_to", any_skill=True)),
    "take_chemistry_experiment": (Step("pour", "reagent", "flask", "poured_into"),
                                  Step("place", "reagent", "table", "at")),
    "hammer_nail_and_hang_picture": tuple(
        Step(skill, source, target, {("hammer", "counter"): "at",
                                    ("painting", "nail"): "pushed_to"}.get((source, target)), any_source=True)
        for skill, source, target in HAMMER_CHAIN),
}
# (successor, predecessor, binding of predecessor's subject)
EDGES = {
    "book_rearrange": ((0, 1, "ordered"), (1, 0, "same")),
    "take_chemistry_experiment": ((1, 0, "same"),),
    "hammer_nail_and_hang_picture": tuple((i, i - 1, "any") for i in range(1, len(HAMMER_CHAIN))),
}


def declare_complex(rules):
    from domiknows.graph import Concept
    from domiknows.graph.logicalConstrain import andL, existsL, notL, orL

    request = Concept(name="complex_request")
    entity = Concept(name="complex_entity")
    step = Concept(name="complex_step")
    skill = Concept(name="complex_skill")
    rows = []

    def predicate(name, phase="immediate", **roles):
        concept = scoped_relation("complex_" + name, request, **roles) if roles else request(name=name)
        rows.append((concept, name, DOMAIN, phase))
        return concept

    tasks = {t: predicate("task__" + t) for t in STEPS}
    bound = {r: predicate("role_bound__" + r) for r in COMPLEX_ROLES}
    keyed, reverse = predicate("books_keyed"), predicate("asks_reverse")
    earlier = predicate("earlier_year", left=entity, right=entity)
    picking, ending = predicate("op__pick"), predicate("at_completion", "completion")
    subject = predicate("subject_of", subject=entity)
    destination = predicate("destination_of", destination=entity)
    source = predicate("source_role", step=step, entity=entity)
    target = predicate("target_role", step=step, entity=entity)
    required = predicate("required_step", step=step)
    action = predicate("action", skill=skill)
    step_skill = predicate("step_skill", step=step, skill=skill)
    unary, wildcard, one, goal = (predicate(n, step=step) for n in
        ("unary", "any_skill", "any_source", "has_goal"))
    picked = predicate("done__pick", subject=entity)
    done = predicate("performed", step=step, subject=entity, destination=entity)
    known, holds = (predicate(n, "completion", step=step, subject=entity, destination=entity)
                    for n in ("known", "holds"))
    same, ordered, any_prior = (predicate("requires_" + k, successor=step, predecessor=step)
                                for k in ("same", "ordered", "any"))

    def matches():
        return existsL(andL(action("q", "a"), step_skill("q", "i", "a")))

    def applicable():
        return orL(*(andL(tasks[t]("q"), *(bound[r]("q") for r in roles),
                          *([keyed("q")] if t == "book_rearrange" else []),
                          *([bound["reagent"]("q")] if t == "take_chemistry_experiment" else []))
                     for t, roles in COMPLEX_TASK_ROLES.items()))

    rules.rule("complex__pick", "affordance",
               lambda: andL(applicable(), picking("q"), subject("q", "x")),
               lambda: existsL(source("q", "i", "x")))
    rules.rule("complex__destination", "destination",
               lambda: andL(applicable(), destination("q", "y"), notL(unary("q", "i")),
                            orL(wildcard("q", "i"), matches()),
                            existsL(andL(subject("q", "x"), source("q", "i", "x")))),
               lambda: target("q", "i", "y"))

    def witnessed(i, x):
        return orL(andL(unary("q", i), picked("q", x)),
                   existsL(andL(target("q", i, "w"), done("q", i, x, "w"))))

    def some_source(i):
        return existsL(andL(source("q", i, "v"), witnessed(i, "v")))

    def prior_missing():
        before = orL(andL(reverse("q"), earlier("q", "x", "v")),
                     andL(notL(reverse("q")), earlier("q", "v", "x")))
        return existsL(orL(
            andL(same("q", "i", "j"), notL(witnessed("j", "x"))),
            andL(any_prior("q", "i", "j"), notL(some_source("j"))),
            andL(ordered("q", "i", "j"), existsL(andL(
                source("q", "j", "v"), before, notL(witnessed("j", "v")))))))

    def current_target():
        return existsL(andL(destination("q", "y"), target("q", "i", "y")))

    def repeated():
        return orL(andL(unary("q", "i"), picked("q", "x")),
                   existsL(andL(destination("q", "y"), done("q", "i", "x", "y"))))

    predecessor(rules, "complex__predecessor",
                lambda: [applicable(), subject("q", "x"), source("q", "i", "x"),
                         matches(), orL(unary("q", "i"), current_target()),
                         existsL(orL(same("q", "i", "j"), ordered("q", "i", "j"), any_prior("q", "i", "j")))],
                lambda: notL(prior_missing()), repeated=repeated)

    completion(rules, "complex__history",
               lambda: andL(applicable(), ending("q"), required("q", "i"),
                            existsL(source("q", "i", "e"))),
               lambda: orL(andL(one("q", "i"), some_source("i")),
                           notL(existsL(andL(source("q", "i", "v"), notL(witnessed("i", "v")))))))
    completion(rules, "complex__final",
               lambda: andL(applicable(), ending("q"), goal("q", "i"),
                            source("q", "i", "e"), target("q", "i", "c")),
               lambda: holds("q", "i", "e", "c"), known=lambda: known("q", "i", "e", "c"))
    return rows


def build_complex_knowledge(active=True):
    return RelayedKnowledge("vlabench_complex_knowledge", declare_complex, active=active)


def complex_event(task, block, state, op=None, *, context_id="request"):
    """One complete valuation of an operation (``op``) or of the finished plan (``op is None``)."""
    roles = {role: set(block.get("roles", {}).get(role, ())) for role in COMPLEX_ROLES}
    # Older serialized requests predate the ingredient role.
    recipes = block.get("recipes", ())
    if task == "cook_dishes" and "ingredient" not in block["roles"] and len(recipes) == 1:
        required = set(RECIPES.get(recipes[0], ()))
        if required <= set(block["entities"]):
            roles["ingredient"] = required
    universe = set().union(*roles.values())
    subject = destination = None
    if op is not None:
        subject, destination = op.subject, op.destination
    entities = tuple(sorted(universe | {e for e in (subject, destination) if e is not None}, key=str))
    years = block.get("years", {})
    from domiknows.embodiedAgent.interval_lcs import Event
    from domiknows.embodiedAgent.obligations import some
    performed = state.performed if state is not None else frozenset()
    def witnessed(action, subject, destination):
        # Older serialized states retain just the three projected roles.
        events = getattr(state, "events", ())
        if events:
            return some(event.matches(Event(event.step, action, event.actor, event.hand, subject, destination))
                        for event in events)
        return some(Event(0, a, "agent", None, s, t).matches(Event(0, action, "agent", None, subject, destination))
                    for a, s, t in performed)
    values = {(f"task__{t}", context_id): t == task for t in COMPLEX_TASK_ROLES}
    values.update({(f"role_bound__{r}", context_id): bool(roles[r]) for r in COMPLEX_ROLES})
    values[("books_keyed", context_id)] = bool(block.get("books_keyed"))
    values[("asks_reverse", context_id)] = bool(block.get("asks_reverse"))
    steps = STEPS.get(task, ())
    edges = EDGES.get(task, ())
    indices = tuple(range(len(steps)))
    skills = tuple(dict.fromkeys(step.skill for step in steps))
    for skill in skills:
        values["action", context_id, skill] = op is not None and op.action == skill
    # Supply role extensions and raw observations indexed by schema row.
    # No matched step, repeat, missing prerequisite or goal verdict is supplied.
    values["op__pick", context_id] = op is not None and op.action == "pick"
    values["at_completion", context_id] = op is None
    picked = {x for action, x, _ in performed if action == "pick"}
    for e in entities:
        values["subject_of", context_id, e] = e == subject
        values["destination_of", context_id, e] = e == destination
        values["done__pick", context_id, e] = e in picked
        for other in entities:
            values["earlier_year", context_id, e, other] = e in years and other in years and years[e] < years[other]

    for i, step in enumerate(steps):
        values["required_step", context_id, i] = True
        values["unary", context_id, i] = step.target is None
        values["any_skill", context_id, i] = step.any_skill
        for skill in skills:
            values["step_skill", context_id, i, skill] = skill == step.skill
        values["any_source", context_id, i] = step.any_source
        values["has_goal", context_id, i] = step.final is not None
        for j in indices:
            for kind in ("same", "ordered", "any"):
                values["requires_" + kind, context_id, i, j] = (i, j, kind) in edges
        for e in entities:
            values["source_role", context_id, i, e] = e in roles[step.source]
            values["target_role", context_id, i, e] = e in roles.get(step.target, ())
            for c in entities:
                values["performed", context_id, i, e, c] = witnessed(step.skill, e, c)
                if op is None:
                    truth = state.facts.truth((step.final, e, c)) if state and step.final else None
                    values["known", context_id, i, e, c] = truth is not None
                    values["holds", context_id, i, e, c] = truth is True

    # Local witnesses v and w always occur under a positive role predicate.
    sources = set().union(*(roles[s.source] for s in steps))
    targets = set().union(*(roles[s.target] for s in steps if s.target))
    domains = {"a": skills, "q": (context_id,), "x": () if subject is None else (subject,),
               "y": () if destination is None else (destination,),
               "e": entities, "c": entities, "v": tuple(sources), "w": tuple(targets),
               "i": indices, "j": tuple(sorted({j for _, j, _ in edges}))}
    return PredicateEvent(DOMAIN, values, "immediate" if op is not None else "completion", variable_domains=domains)


@dataclass
class ComplexMonitor:
    """Requirement monitor for one complex-task episode; it reads the operations already performed."""

    knowledge: RelayedKnowledge
    task: str
    block: dict
    tracks_history = True
    _cache: dict = field(default_factory=dict, repr=False)

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other

    def _checks(self, event):
        by_family = {}
        for family, observation in self.knowledge.relay(event):
            by_family.setdefault(family, []).append(observation)
        checks = []
        for family, observations in by_family.items():
            from domiknows.embodiedAgent.execution_lcs import monitor_check
            checks.append(monitor_check(family, observations))
        return tuple(checks)

    def operation(self, state, op):
        if self.task not in STEPS:
            return ()
        key = (op.action, op.subject, op.destination, state.performed if state is not None else frozenset(),
               tuple(lc.active for lc in self.knowledge.enforce_constraints.values()))
        if key not in self._cache:
            self._cache[key] = self._checks(complex_event(self.task, self.block, state, op))
        return self._cache[key]

    def completion(self, state):
        if self.task not in STEPS:
            return ()
        return self._checks(complex_event(self.task, self.block, state))
