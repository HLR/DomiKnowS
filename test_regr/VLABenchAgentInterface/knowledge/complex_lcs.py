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
SKILLS = ("pick", "place", "push", "pull", "pour")
RELATIONS = ("at", "pushed_to", "poured_into")
DONE = ("push", "place", "pour")  # performed (skill, subject, destination) pairs; picks are unary



def declare_complex(rules):
    from domiknows.graph import Concept
    from domiknows.graph.logicalConstrain import andL, existsL, notL, orL

    request = Concept(name="complex_request")
    entity = Concept(name="complex_entity")

    def relation(name):
        return scoped_relation(f"complex_{name}", request, source=entity, target=entity)

    subject_of = scoped_relation("subject_of", request, subject=entity)
    destination_of = scoped_relation("destination_of", request, destination=entity)
    tasks = {task: request(name=f"task__{task}") for task in COMPLEX_TASK_ROLES}
    bound = {role: request(name=f"role_bound__{role}") for role in COMPLEX_ROLES}
    flags = {name: request(name=name) for name in ("books_keyed", "asks_reverse")}
    ops = {skill: request(name=f"op__{skill}") for skill in SKILLS}
    ending = request(name="at_completion")
    roles = {role: scoped_relation(f"role__{role}", request, entity=entity) for role in COMPLEX_ROLES}
    done_pick = scoped_relation("done__pick", request, entity=entity)
    earlier = relation("earlier_year")
    done = {skill: relation(f"done__{skill}") for skill in DONE}
    final = {name: relation(f"final__{name}") for name in RELATIONS}
    known = {name: relation(f"known__{name}") for name in RELATIONS}

    def guard(task):
        return [tasks[task]("q"), *(bound[role]("q") for role in COMPLEX_TASK_ROLES[task])]

    def destination_guard(role):
        # Only the destination escapes this test. The subject must belong
        # to the same operation and satisfy its role in the same request.
        return (destination_of("q", "y"),
                existsL(andL(subject_of("q", "x"), roles[role]("q", "x"))))

    def placed(e, skill, role, local):
        """``e`` was taken to the entity bound to ``role`` by ``skill``."""
        return existsL(andL(roles[role]("q", local), done[skill]("q", e, local)))

    def open_goal(name, rel, subject_role, destination_role, condition):
        completion(
            rules, name,
            lambda: andL(*condition(), ending("q"), subject_role(), roles[destination_role]("q", "c")),
            lambda: final[rel]("q", "e", "c"), known=lambda: known[rel]("q", "e", "c"),
        )

    # The request binds one ingredient role for all dishes.
    def cook():
        return guard("cook_dishes")

    ingredient = roles["ingredient"]
    rules.rule("complex__cook__pick", "affordance",
               lambda: andL(*cook(), ops["pick"]("q"), subject_of("q", "x")), lambda: ingredient("q", "x"))
    rules.rule("complex__cook__destination", "destination",
               lambda: andL(*cook(), *destination_guard("ingredient")), lambda: roles["plate"]("q", "y"))
    completion(rules, "complex__cook__placed",
               lambda: andL(*cook(), ending("q"), ingredient("q", "e")),
               lambda: placed("e", "place", "plate", "c"))
    open_goal("complex__cook__at", "at", lambda: ingredient("q", "e"), "plate", cook)

    # Books: each is shelved in the requested chronological order.
    def books():
        return [*guard("book_rearrange"), flags["books_keyed"]("q")]

    def precedes(a, b):
        return orL(andL(notL(flags["asks_reverse"]("q")), earlier("q", a, b)), andL(flags["asks_reverse"]("q"), earlier("q", b, a)))
    rules.rule("complex__book__pick", "affordance", lambda: andL(*books(), ops["pick"]("q"), subject_of("q", "x")), lambda: roles["book"]("q", "x"))
    rules.rule("complex__book__destination", "destination",
               lambda: andL(*books(), *destination_guard("book")), lambda: roles["shelf"]("q", "y"))
    predecessor(rules, "complex__book__order",
                lambda: [*books(), ops["pick"]("q"), subject_of("q", "x"), roles["book"]("q", "x")],
                lambda: notL(existsL(andL(roles["book"]("q", "c"), precedes("c", "x"),
                                          notL(placed("c", "push", "shelf", "v"))))),
                repeated=lambda: done_pick("q", "x"))
    rules.rule("complex__book__shelve_after_pick", "milestone_order",
               lambda: andL(*books(), ops["push"]("q"), subject_of("q", "x"), destination_of("q", "y"),
                            roles["book"]("q", "x"), roles["shelf"]("q", "y")),
               lambda: orL(done["push"]("q", "x", "y"), done_pick("q", "x")))
    completion(rules, "complex__book__shelved",
               lambda: andL(*books(), ending("q"), roles["book"]("q", "e")),
               lambda: andL(done_pick("q", "e"), placed("e", "push", "shelf", "c")))
    open_goal("complex__book__pushed_to", "pushed_to", lambda: roles["book"]("q", "e"), "shelf", books)

    # Chemistry: every named reagent is poured into the flask, then returned to the table.
    def chemistry():
        return [*guard("take_chemistry_experiment"), existsL(roles["reagent"]("q", "v"))]
    rules.rule("complex__chemistry__pick", "affordance",
               lambda: andL(*chemistry(), ops["pick"]("q"), subject_of("q", "x")), lambda: roles["reagent"]("q", "x"))
    for skill, role, past in (("pour", "flask", "poured"), ("place", "table", "placed")):
        rules.rule(f"complex__chemistry__{skill}_destination", "destination",
                   lambda s=skill: andL(*chemistry(), ops[s]("q"), *destination_guard("reagent")),
                   lambda r=role: roles[r]("q", "y"))
        completion(rules, f"complex__chemistry__{past}",
                   lambda: andL(*chemistry(), ending("q"), roles["reagent"]("q", "e")),
                   lambda s=skill, r=role: placed("e", s, r, "c"))
    rules.rule("complex__chemistry__return_after_pour", "milestone_order",
               lambda: andL(*chemistry(), ops["place"]("q"), subject_of("q", "x"), destination_of("q", "y"),
                            roles["reagent"]("q", "x"), roles["table"]("q", "y")),
               lambda: orL(done["place"]("q", "x", "y"), placed("x", "pour", "flask", "f")))
    open_goal("complex__chemistry__poured_into", "poured_into", lambda: roles["reagent"]("q", "e"), "flask", chemistry)
    open_goal("complex__chemistry__at", "at", lambda: roles["reagent"]("q", "e"), "table", chemistry)

    # Hammer and picture: the five steps of HAMMER_CHAIN, in order.
    def hammer():
        return guard("hammer_nail_and_hang_picture")

    def step_done(step, v, w):
        skill, subject, destination = HAMMER_CHAIN[step]
        if destination is None:
            return existsL(andL(roles[subject]("q", v), done_pick("q", v)))
        return existsL(andL(roles[subject]("q", v), placed(v, skill, destination, w)))
    rules.rule("complex__hammer__pick", "affordance", lambda: andL(*hammer(), ops["pick"]("q"), subject_of("q", "x")),
               lambda: orL(roles["hammer"]("q", "x"), roles["painting"]("q", "x")))
    for skill, subject, destination in dict.fromkeys(step for step in HAMMER_CHAIN if step[2] is not None):
        rules.rule(f"complex__hammer__{skill}_{subject}_destination", "destination",
                   lambda s=skill, r=subject: andL(*hammer(), ops[s]("q"), *destination_guard(r)),
                   lambda d=destination: roles[d]("q", "y"))
    step = Concept(name="chain_step")
    current = scoped_relation("matches_operation", request, step=step)
    repeated = scoped_relation("same_operation_done", request, step=step)
    completed = scoped_relation("step_completed", request, step=step)
    requires = scoped_relation("requires_predecessor", request, successor=step, predecessor=step)
    predecessor(rules, "complex__hammer__predecessor",
                lambda: [*hammer(), current("q", "i")],
                lambda: notL(existsL(andL(requires("q", "i", "j"), notL(completed("q", "j"))))),
                repeated=lambda: repeated("q", "i"))
    completion(rules, "complex__hammer__steps_done",
               lambda: andL(*hammer(), ending("q")),
               lambda: andL(*(step_done(i, "v", "w") for i in range(len(HAMMER_CHAIN)))))
    open_goal("complex__hammer__at_counter", "at", lambda: roles["hammer"]("q", "e"), "counter", hammer)
    open_goal("complex__hammer__pushed_to_nail", "pushed_to", lambda: roles["painting"]("q", "e"), "nail", hammer)

    rows = [(tasks[t], f"task__{t}", "immediate") for t in tasks]
    rows += [(bound[r], f"role_bound__{r}", "immediate") for r in bound]
    rows += [(flags[n], n, "immediate") for n in flags] + [(ops[s], f"op__{s}", "immediate") for s in ops]
    rows += [(subject_of, "subject_of", "immediate"), (destination_of, "destination_of", "immediate")]
    rows += [(current, "matches_operation", "immediate"), (repeated, "same_operation_done", "immediate"),
             (completed, "step_completed", "immediate"), (requires, "requires_predecessor", "immediate")]
    rows += [(ending, "at_completion", "completion")]
    rows += [(roles[r], f"role__{r}", "immediate") for r in roles]
    rows += [(done_pick, "done__pick", "immediate"), (earlier, "earlier_year", "immediate")]
    rows += [(done[s], f"done__{s}", "immediate") for s in done]
    rows += [(final[n], f"final__{n}", "completion") for n in final] + [(known[n], f"known__{n}", "completion") for n in known]
    return [(concept, name, DOMAIN, phase) for concept, name, phase in rows]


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
    performed = state.performed if state is not None else frozenset()
    values = {(f"task__{t}", context_id): t == task for t in COMPLEX_TASK_ROLES}
    values.update({(f"role_bound__{r}", context_id): bool(roles[r]) for r in COMPLEX_ROLES})
    values[("books_keyed", context_id)] = bool(block.get("books_keyed"))
    values[("asks_reverse", context_id)] = bool(block.get("asks_reverse"))
    values.update({(f"op__{s}", context_id): op is not None and op.action == s for s in SKILLS})
    values[("at_completion", context_id)] = op is None
    picked = {s for a, s, _ in performed if a == "pick"}
    for e in entities:
        values["subject_of", context_id, e] = e == subject
        values["destination_of", context_id, e] = e == destination
        values.update({(f"role__{r}", context_id, e): e in roles[r] for r in COMPLEX_ROLES})
        values[("done__pick", context_id, e)] = e in picked
    facts = state.facts if state is not None else None
    for a in entities:
        for b in entities:
            values[("earlier_year", context_id, a, b)] = a in years and b in years and years[a] < years[b]
            for skill in DONE:
                values[(f"done__{skill}", context_id, a, b)] = (skill, a, b) in performed
            for rel in RELATIONS:
                truth = None if facts is None else facts.truth((rel, a, b))
                values[(f"final__{rel}", context_id, a, b)] = truth is True
                values[(f"known__{rel}", context_id, a, b)] = truth is not None
    # Prune the product to the extensions of subject_of and destination_of.
    # The guards also enforce these joins when domains contain other operations.
    domains = {"q": (context_id,), "x": () if subject is None else (subject,),
               "y": () if destination is None else (destination,),
               "e": entities, "c": entities, "v": entities, "w": entities, "f": entities}
    if task == "hammer_nail_and_hang_picture" and op is not None:
        steps = tuple(f"step_{i}" for i in range(len(HAMMER_CHAIN)))
        domains.update(i=steps, j=steps)
        for i, (skill, source, target) in enumerate(HAMMER_CHAIN):
            # A repeated action refers to this exact pair. A predecessor may
            # have been completed with any entities bound to its roles.
            values["matches_operation", context_id, steps[i]] = (
                op.action == skill and subject in roles[source] and (target is None or destination in roles[target]))
            values["same_operation_done", context_id, steps[i]] = (
                subject in picked if target is None else (skill, subject, destination) in performed)
            values["step_completed", context_id, steps[i]] = any(
                a == skill and x in roles[source] and (target is None or y in roles[target])
                for a, x, y in performed)
            for j, prior in enumerate(steps):
                values["requires_predecessor", context_id, steps[i], prior] = i == j + 1
    return PredicateEvent(DOMAIN, values, "immediate" if op is not None else "completion", variable_domains=domains)


_TASK_PREFIX = {"cook_dishes": "complex__cook__", "book_rearrange": "complex__book__",
                "take_chemistry_experiment": "complex__chemistry__", "hammer_nail_and_hang_picture": "complex__hammer__"}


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

    def _names(self):
        prefix = _TASK_PREFIX.get(self.task)
        return {name for name in self.knowledge.enforce_constraints if prefix and name.startswith(prefix)}

    def _checks(self, event):
        by_family = {}
        for family, observation in self.knowledge.relay(event, self._names()):
            by_family.setdefault(family, []).append(observation)
        checks = []
        for family, observations in by_family.items():
            truths = [o.truth for o in observations]
            satisfied = False if False in truths else True if True in truths else None
            checks.append(Check(family, True, satisfied, (), tuple(observations)))
        return tuple(checks)

    def operation(self, state, op):
        if self.task not in _TASK_PREFIX:
            return ()
        key = (op.action, op.subject, op.destination, state.performed if state is not None else frozenset())
        if key not in self._cache:
            self._cache[key] = self._checks(complex_event(self.task, self.block, state, op))
        return self._cache[key]

    def completion(self, state):
        if self.task not in _TASK_PREFIX:
            return ()
        return self._checks(complex_event(self.task, self.block, state))
