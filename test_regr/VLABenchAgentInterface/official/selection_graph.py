"""Selection by position or by property, declared as logical constraints over image tags.

An instruction can name a group of objects, an order and a position in it ("the first book from
the left on the bottom layer", "the 2nd largest poker"), or a property the object must show
("poker jack of spades"). The observations (which tags belong to the group, which tag precedes
which, which tags show the property) come from image perception and the instruction
(``selection_observations.py``). These formulas decide which tag may be chosen, and name no kind
of object:

* ``ordinal_selection``: the chosen tag is in the group and exactly ``k - 1`` group members
  precede it;
* ``chosen_has_requested_property``: the chosen tag shows the requested property.

``SelectionGraph.admitted`` grounds the formulas for every visible tag; the admitted tags become
the instruction's candidates (``instruction_candidates_bound_targets`` in ``decoding_graph.py``).
"""
from dataclasses import dataclass

from domiknows.embodiedAgent.relations import scoped_relation
from domiknows.graph import Concept, Graph
from domiknows.graph.logicalConstrain import andL, exactL, ifL, orL
from domiknows.generation.dfa.predicate_monitor import (
    PredicateBinding,
    PredicateEvent,
    compile_predicate_constraints,
)

DOMAIN = "selection"
MAX_GROUP = 8  # the largest group an ordinal rule is declared for


@dataclass(frozen=True)
class SelectionGraph:
    graph: Graph
    bindings: tuple
    program: object

    def recompiled(self):
        """Snapshot the active formulas again; rebuild after editing or deactivating a declaration."""
        return SelectionGraph(self.graph, self.bindings, compile_predicate_constraints(self.graph, list(self.bindings)))

    def admitted(self, tags, rank=None, members=(), precedes=(), property_requested=False, shows_property=(), *, context_id="request"):
        """The tags the compiled formulas allow as the chosen object (all of them when nothing is requested)."""
        tags = tuple(tags)
        members, shows_property, precedes = set(members), set(shows_property), set(precedes)
        values = {(f"rank_{k}", context_id): rank == k for k in range(1, MAX_GROUP + 1)}
        values[("property_requested", context_id)] = bool(property_requested)
        for tag in tags:
            values[("member", context_id, tag)] = tag in members
            values[("shows_property", context_id, tag)] = tag in shows_property
            for other in tags:
                values[("precedes", context_id, other, tag)] = (other, tag) in precedes
        result = []
        for tag in tags:
            for other in tags:
                values[("chosen", context_id, other)] = other == tag
            event = PredicateEvent(DOMAIN, values, variable_domains={"q": (context_id,), "s": (tag,), "o": tags})
            if self.program.check(event):
                result.append(tag)
        return tuple(result)


def build_selection_graph(name="vlabench_selection_knowledge"):
    with Graph(name) as graph:
        request = Concept(name="selection_request")
        tag = Concept(name="selection_tag")
        precedes = scoped_relation("selection_precedes", request, before=tag, after=tag)
        ranks = {k: request(name=f"rank_{k}") for k in range(1, MAX_GROUP + 1)}
        property_requested = request(name="property_requested")
        chosen, member, shows_property = (scoped_relation(n, request, tag=tag) for n in ("chosen", "member", "shows_property"))

        # exactL needs literal bounds. Only the requested rank activates its count.
        ifL(andL(chosen("q", "s"), orL(*(rank("q") for rank in ranks.values()))),
            andL(member("q", "s"), *(
                ifL(rank("q"), exactL(andL(member("q", "o"), precedes("q", "o", "s")), limit=k - 1))
                for k, rank in ranks.items())),
            name="ordinal_selection")
        ifL(andL(property_requested("q"), chosen("q", "s")), shows_property("q", "s"), name="chosen_has_requested_property")

    bindings = [PredicateBinding(concept, concept.name, DOMAIN)
                for concept in (*ranks.values(), property_requested, chosen, member, shows_property)]
    bindings.append(PredicateBinding(precedes, "precedes", DOMAIN))
    return SelectionGraph(graph, tuple(bindings), compile_predicate_constraints(graph, bindings))
