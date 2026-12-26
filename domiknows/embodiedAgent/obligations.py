"""Named, independently ablatable LC projections over finite observations.

A permission is an implication with an asserted conclusion. Removing it
leaves its binding unrestricted. Removing a derivation supplies no witness.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, reduce

from domiknows.graph.logicalConstrain import andL, orL, notL, ifL, equivalenceL, atMostL

_disabled = ContextVar("disabled_obligations", default=frozenset())


def ownership(known, matches, *exceptions):
    """Unknown ownership is permissive unless the caller requires positive evidence."""
    return orL(notL(known), matches, *exceptions)


def undominated(candidate, superior):
    return andL(candidate, notL(superior))


def distinct_transfer(scope, same):
    return notL(andL(scope, same))


def temporal_witness(holds, early):
    return andL(holds, notL(early))


@lru_cache(maxsize=1)
def program():
    from domiknows.graph import Graph, Concept
    from domiknows.generation.dfa.predicate_monitor import PredicateBinding, compile_predicate_constraints
    inputs, outputs = {}, {}
    with Graph("embodied_obligations") as graph:
        row = Concept(name="binding")
        def f(key):
            if key not in inputs:
                inputs[key] = row(name="input_" + key)
            return inputs[key]("r")

        def rule(name, body, *, permission=False):
            outputs[name] = (row(name="output_" + name), permission)
            equivalenceL(outputs[name][0]("r"), body, name=name)

        from .history import declare_history
        declare_history(rule, f)
        from .execution_lcs import declare_execution
        declare_execution(rule, f)
        from .binding_lcs import declare_bindings
        declare_bindings(rule, f)
        from .interval_lcs import declare_intervals
        declare_intervals(rule, f)
        from .shared_lcs import declare_shared
        declare_shared(rule, f)
        rule("all", andL(f("a"), f("b")))
        rule("any", orL(f("a"), f("b")))
        rule("distinct", distinct_transfer(f("transfer"), f("same")), permission=True)
        rule("capacity", andL(f("positive"), notL(andL(f("occupied"), notL(f("matches"))))), permission=True)
        rule("preferred", undominated(f("eligible"), f("dominated")))
        rule("outranks", andL(f("other_eligible"), orL(
            andL(f("other_preferred"), notL(f("preferred"))),
            andL(equivalenceL(f("other_preferred"), f("preferred")), f("earlier")))))
        rule("release_allowed", ifL(f("release"), andL(notL(f("other_holds")),
             ownership(f("known"), f("matches"), andL(f("empty"), f("receipt"))))), permission=True)
        rule("accessible", ifL(f("contact"), orL(f("near"), f("adjacent"),
             notL(orL(f("far"), f("negative_near"))))), permission=True)
        rule("matches_step", andL(f("action"), orL(f("any_subject"), f("subject")),
             orL(f("any_target"), f("target")), notL(f("done"))))
        rule("predecessors", ifL(f("matched"), f("parents_done")), permission=True)
        rule("progress", orL(f("done"), andL(f("matched"), f("ready"))))
        rule("required_step", ifL(f("required"), f("done")), permission=True)
        rule("threshold", orL(andL(f("below"), f("less")), andL(notL(f("below")), f("greater"))),
             permission=True)
        rule("fresh", notL(andL(f("enabled"), f("positive"), orL(f("stale"), f("moved")))),
             permission=True)
        rule("stale", orL(f("previous"), f("invalidates")))
        rule("moved", andL(notL(f("stale")), orL(f("previous"), andL(f("grasp"), f("owner")))))
        rule("preserved", notL(andL(f("protected"), orL(f("written"), f("changed")))), permission=True)
        rule("signed", equivalenceL(f("positive"), f("observed")), permission=True)
        rule("witness", temporal_witness(f("holds"), f("earlier")))
        rule("extremum", andL(f("candidate"), notL(f("better"))))
        rule("override", orL(f("explicit"), andL(f("default"), notL(f("opposite")))))
        rule("consistent", notL(andL(f("positive"), f("negative"))), permission=True)
    bindings = [PredicateBinding(c, key, "binding") for key, c in inputs.items()]
    bindings += [PredicateBinding(c, "_" + name, "binding") for name, (c, _) in outputs.items()]
    compiled = compile_predicate_constraints(graph, bindings)
    return {r.name: (r.expression, outputs[r.name][1]) for r in compiled.rules}


def enabled(name):
    """Activation for domain graph instances of a shared declaration."""
    return name not in _disabled.get()


@contextmanager
def ablate(*names):
    """Use a fresh decoder within the context. Cached projections remain isolated."""
    invalid = set(names) - program().keys() - {"rank"}
    if invalid:
        raise KeyError(invalid)
    token = _disabled.set(_disabled.get().union(names))
    try:
        yield
    finally:
        _disabled.reset(token)


@lru_cache(maxsize=1024)
def _project(name, disabled, **facts):
    from domiknows.generation.dfa.predicate_monitor import _evaluate
    expression, permission = program()[name]
    if disabled:
        return permission
    return _evaluate(expression, {"_" + name: True, **facts})


def holds(name, **facts):
    return _project(name, not enabled(name), **facts)


def every(values):
    return reduce(lambda a, b: holds("all", a=a, b=b), values, True)


def some(values):
    return reduce(lambda a, b: holds("any", a=a, b=b), values, False)


def signed(state, fact, positive):
    value = state.truth(fact)
    return None if value is None else holds("signed", positive=positive, observed=value)


def exclusive_signs(a, b):
    return (holds("unopposed", present=a, opposite=b), holds("unopposed", present=b, opposite=a))


def resolve(defaults, negatives, explicit=(), removals=()):
    """Opposite explicit signs override defaults. Same-layer conflicts fail."""
    yes, no = set(), set()
    for atom in defaults | negatives | set(explicit) | set(removals):
        a,b,c,d = atom in defaults, atom in negatives, atom in explicit, atom in removals
        if not holds("consistent", positive=a, negative=b) or not holds("consistent", positive=c, negative=d):
            raise ValueError("contradictory declared action effects")
        # A disabled consistency check leaves an ambiguous pair without
        # a signed conclusion. Never construct an inconsistent FactState.
        a, b = exclusive_signs(a, b)
        c, d = exclusive_signs(c, d)
        if holds("override", default=a, explicit=c, opposite=d):
            yes.add(atom)
        if holds("override", default=b, explicit=d, opposite=c):
            no.add(atom)
    return yes, no


@lru_cache(maxsize=128)
def rank_program(lower, upper):
    from domiknows.graph import Graph, Concept
    from domiknows.generation.dfa.predicate_monitor import PredicateBinding, compile_predicate_constraints
    with Graph("ordered_candidates") as graph:
        item = Concept(name="candidate")
        lo, hi = item(name="lower"), item(name="higher")
        andL(atMostL(lo("i"), limit=lower), atMostL(hi("j"), limit=upper), name="rank")
    return compile_predicate_constraints(graph, [
        PredicateBinding(lo, "lower", "selection"), PredicateBinding(hi, "higher", "selection")])


def ordered(scores, value, lower, upper):
    from domiknows.generation.dfa.predicate_monitor import PredicateEvent
    if "rank" in _disabled.get():
        return True
    ids = tuple(range(len(scores)))
    facts = {("lower", i): x is not None and x < value for i,x in enumerate(scores)}
    facts.update({("higher", i): x is not None and x > value for i,x in enumerate(scores)})
    return rank_program(lower, upper).check(PredicateEvent("selection", facts,
                                            variable_domains={"i": ids, "j": ids}))


def witness_index(indices, *, latest=False):
    """Fold grounded time comparisons through the extremum LC."""
    chosen = None
    for index in indices:
        if index is None:
            continue
        if holds("extremum", candidate=True,
                 better=chosen is not None and (chosen > index if latest else chosen < index)):
            chosen = index
    return chosen
