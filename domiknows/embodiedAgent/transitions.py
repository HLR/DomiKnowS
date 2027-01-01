"""Shared Boolean LC projections for finite, signed transition facts."""
from functools import lru_cache


@lru_cache(maxsize=1)
def program():
    from domiknows.graph import Concept, Graph
    from domiknows.graph.logicalConstrain import andL, notL, orL, equivalenceL
    from domiknows.generation.dfa.predicate_monitor import PredicateBinding, compile_predicate_constraints
    inputs = {}
    with Graph("embodied_transition_equations") as graph:
        row = Concept(name="transition_binding")
        result = row(name="conclusion")
        def fact(key):
            if key not in inputs:
                inputs[key] = row(name="condition_" + key)
            return inputs[key]("r")

        def equation(name, body):
            equivalenceL(result("r"), body, name=name)

        equation("persists", orL(fact("add"), andL(fact("before"), notL(fact("remove")))))
        equation("clear_location", andL(fact("alternative"), notL(fact("add")), notL(fact("preserve"))))
        equation("grasp", andL(fact("grasp_action"), fact("subject_bound")))
        equation("release", andL(fact("release_action"), fact("hand_known"),
                                 notL(andL(fact("grasp_action"), fact("subject_bound")))))
        equation("repeat", andL(fact("source_bound"), fact("destination_bound"), fact("exact_tuple"),
                                orL(notL(fact("compound")), fact("neighbor_tuple"))))
        from .sources import source_ready
        equation("idempotent", orL(fact("placement"), fact("release_tuple")))
        equation("holding", source_ready(fact("occupied"), already_done=fact("already"),
                                         matches=orL(fact("unspecified"), fact("matches"))))
    bindings = [PredicateBinding(c, key, "transition") for key, c in inputs.items()]
    bindings.append(PredicateBinding(result, "result", "transition"))
    return {r.name: r.expression for r in compile_predicate_constraints(graph, bindings).rules}


def decide(name, **facts):
    if name == "consistent":
        from .obligations import holds
        return holds("consistent", positive=facts["add"], negative=facts["remove"])
    return _project(name, **facts)


@lru_cache(maxsize=128)
def _project(name, **facts):
    """Project the equivalence with its conclusion fixed true."""
    from domiknows.generation.dfa.predicate_monitor import _evaluate
    return bool(_evaluate(program()[name], {"result": True, **facts}))


class ConflictingEffects(ValueError):
    """A grounded operation adds and removes the same fact."""


def update_facts(positive, negative, additions, removals):
    # Partition by the observed signs. Each Boolean valuation is compiled once.
    def successor(before, yes, no):
        result = set()
        for fact in before | yes | no:
            add, remove = fact in yes, fact in no
            if not decide("consistent", add=add, remove=remove):
                raise ConflictingEffects("contradictory declared action effects")
            from .obligations import exclusive_signs
            add, remove = exclusive_signs(add, remove)
            if decide("persists", before=fact in before, add=add, remove=remove):
                result.add(fact)
        return frozenset(result)
    return successor(positive, additions, removals), successor(negative, removals, additions)
