"""VLABench poker categories, dominance and first-combination ties as LCs.

Reference: OpenMOSS/VLABench cf588fe60c0c7282174fe979f5913170cfe69017,
VLABench/tasks/hierarchical_tasks/poker_utils.py. In particular, this is NOT
standard kicker tie-breaking or an exactly-five-card destination requirement.
The adapter enumerates candidates and observes equality/count/adjacency facts;
the logical formulas, rather than Python winner selection, decide obligations.
"""
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations, count

from domiknows.embodiedAgent.relations import scoped_relation
from domiknows.generation.dfa.predicate_monitor import PredicateEvent
from domiknows.generation.grounded_facts import Check
from domiknows.generation.lc_relay import RelayedKnowledge

UPSTREAM_REVISION = "cf588fe60c0c7282174fe979f5913170cfe69017"
_IDS = count()
FEATURES = ("ace_high", "quad", "trip", "two_pairs", "one_pair", "no_pairs",
            *(f"suit_equal_{i}" for i in range(4)), *(f"rank_adjacent_{i}" for i in range(4)))


def category_expression(features, rank, x):
    from domiknows.graph.logicalConstrain import andL, notL, orL

    def body(r):
        f = lambda n: features[n](x)
        flush = lambda: andL(*(f(f"suit_equal_{i}") for i in range(4)))
        straight = lambda: andL(*(f(f"rank_adjacent_{i}") for i in range(4)))
        return {10: lambda: andL(flush(), straight(), f("ace_high")), 9: lambda: andL(flush(), straight()),
                8: lambda: f("quad"), 7: lambda: andL(f("trip"), f("one_pair")), 6: flush, 5: straight,
                4: lambda: f("trip"), 3: lambda: f("two_pairs"), 2: lambda: f("one_pair"),
                1: lambda: f("no_pairs")}[r]()

    higher = [body(k) for k in range(rank + 1, 11)]
    return andL(body(rank), notL(orL(*higher))) if higher else body(rank)


# Static category vocabulary. The LC joins these policies to classified hands.
POLICIES = {
    "largest": (1,), "count2": (2, 3), "count3": (4,), "count4": (8,),
    "member": (5, 6, 7, 9, 10),
}


def declare_poker(rules):
    from domiknows.graph import Concept
    from domiknows.graph.logicalConstrain import andL, existsL, notL, orL
    request, candidate, card = (Concept(name=n) for n in ("poker_request", "poker_candidate", "poker_card"))
    known = request(name="observations_known")
    ending = request(name="at_completion")
    hand_for = scoped_relation("hand_for", request, hand=candidate)
    rank = Concept(name="poker_rank")
    category = scoped_relation("poker_category", request, hand=candidate, rank=rank)
    higher = scoped_relation("poker_higher", rank, other=rank)
    policies = {kind: rank(name="requires_" + kind) for kind in POLICIES}
    placed, location_known = (scoped_relation(n, request, card=card) for n in ("at_destination", "location_known"))

    def relation(name, left, right):
        return scoped_relation("poker_" + name, request, left=left, right=right)

    earlier = relation("earlier", candidate, candidate)
    members = {n: relation(n, candidate, card) for n in POLICIES}

    def winner():
        from domiknows.embodiedAgent.obligations import undominated, enabled
        challenger = andL(hand_for("q", "d"), orL(
            existsL(andL(category("q", "d", "s"), higher("s", "r"))),
            andL(category("q", "d", "r"), earlier("q", "d", "c"))))
        eligible = andL(ending("q"), known("q"), hand_for("q", "c"), category("q", "c", "r"))
        return undominated(eligible, existsL(challenger)) if enabled("preferred") else andL(
            eligible, notL(known("q")))

    def all_placed(strict=False):
        required = orL(*(andL(policies[k]("r"), members[k]("q", "c", "e")) for k in POLICIES))
        observed = location_known("q", "e")
        wrong = notL(placed("q", "e"))
        failure = orL(notL(observed), wrong) if strict else andL(observed, wrong)
        return notL(existsL(andL(required, failure)))

    # Absent faces/order/destination are unknown evidence, not a guessed hand.
    rules.rule("poker__observations", "goal_completion", lambda: ending("q"),
               lambda: orL(known("q"), notL(known("q"))), lambda: known("q"))
    rules.rule("poker__required_cards", "goal_completion", winner, all_placed,
               lambda: all_placed(strict=True))
    rows = [(known, "observations_known"), (ending, "at_completion"), (hand_for, "candidate"),
            (earlier, "earlier"), (placed, "at_destination"), (location_known, "location_known")]
    rows += [(c, n) for n, c in members.items()]
    rows += [(category, "category"), (higher, "higher")]
    rows += [(c, "requires_" + k) for k, c in policies.items()]
    return [(c, n, "poker_selection", "completion") for c, n in rows]


class PokerKnowledge(RelayedKnowledge):
    """Classification queries feed the finite-grounded dominance/goal formulas.

    The ten query formulas are auxiliary computations, like the relay's own
    applies/decided views; they are not ten mutually incompatible plan demands.
    """
    def __init__(self, active=True):
        from domiknows.graph import Concept, Graph
        from domiknows.graph.logicalConstrain import ifL
        from domiknows.generation.dfa.predicate_monitor import PredicateBinding, compile_predicate_constraints, PredicateConstraintProgram
        with Graph(f"poker_classification_{next(_IDS)}") as graph:
            hand = Concept(name="hand")
            features = {n: hand(name=n) for n in FEATURES}
            for rank in range(1, 11):
                ifL(hand("c"), category_expression(features, rank, "c"), name=f"category_{rank}")
        program = compile_predicate_constraints(graph,
            [PredicateBinding(hand, "candidate", "poker_selection", "completion")]
            + [PredicateBinding(c, n, "poker_selection", "completion") for n, c in features.items()])
        self.classification_graph = graph
        self.classifiers = {int(r.name.split("_")[-1]): PredicateConstraintProgram((r,)) for r in program.rules}
        self._classification_cache = {}
        super().__init__("vlabench_poker", declare_poker, active=active)

    def classify(self, event):
        """Materialize the compiled classification queries for the placement LC."""
        values = dict(event.values)
        domains = event.variable_domains
        for q in domains["q"]:
            for candidate in domains["c"]:
                if not values["candidate", q, candidate]:
                    values.update({("category", q, candidate, n): False for n in self.classifiers})
                    continue
                key = tuple(values[n, q, candidate] for n in FEATURES)
                if key not in self._classification_cache:
                    facts = {("candidate", candidate): True}
                    facts.update({(n, candidate): v for n, v in zip(FEATURES, key)})
                    snapshot = PredicateEvent("poker_selection", facts, "completion", variable_domains={"c": (candidate,)})
                    self._classification_cache[key] = {n: p.check(snapshot) for n, p in self.classifiers.items()}
                values.update({("category", q, candidate, n): truth for n, truth in self._classification_cache[key].items()})
        # Both rank variables require a positive category atom. Project its
        # support across requests to avoid grounding absent ranks. Keep every
        # hand and every observed category, including all tied challengers.
        ranks = tuple(r for r in self.classifiers
                      if any(values["category", q, c, r] for q in domains["q"] for c in domains["c"]))
        for r in ranks:
            for kind, group in POLICIES.items():
                values["requires_" + kind, r] = r in group
            for other in ranks:
                values["higher", r, other] = r > other
        return PredicateEvent(event.domain, values, event.phase,
                              variable_domains={**domains, "r": ranks, "s": ranks})

    def relay(self, event, names=None):
        yield from super().relay(self.classify(event), names)


def build_poker_knowledge(active=True):
    return PokerKnowledge(active=active)


@dataclass(frozen=True)
class PokerSelection:
    cards: tuple = ()  # Ordered (canonical entity, observed rank or None, observed suit or None).
    destination: str | None = None
    known: bool = False


def parse_poker_selection(raw, resolve):
    if raw is None:
        return PokerSelection()
    if not isinstance(raw, dict) or set(raw) - {"cards", "destination", "order_known"}:
        raise ValueError("poker_selection accepts only cards, destination and order_known observations")
    cards = []
    ranks = {"ace": 14, "king": 13, "queen": 12, "jack": 11, **{str(i): i for i in range(2, 11)}}
    observed = raw.get("cards", ())
    if not isinstance(observed, (tuple, list)) or len(observed) > 7:
        raise ValueError("poker_selection.cards must be an ordered list of at most seven cards")
    for item in observed:
        if not isinstance(item, dict) or set(item) - {"entity", "rank", "suit", "face_observed"}:
            raise ValueError("card observations accept entity, rank, suit and face_observed")
        face = item.get("face_observed", False)
        if type(face) is not bool:
            raise ValueError("face_observed must be Boolean")
        rank, suit = item.get("rank"), item.get("suit")
        if face:
            rank = ranks.get(rank.lower()) if isinstance(rank, str) else rank
            if rank is not None and (type(rank) is not int or not 2 <= rank <= 14):
                raise ValueError("observed card rank must be 2..14")
            if suit is not None and suit not in ("clubs", "diamonds", "hearts", "spades"):
                raise ValueError("unknown observed card suit")
        cards.append((resolve(item["entity"]), rank if face else None, suit if face else None))
    if len({c[0] for c in cards}) != len(cards):
        raise ValueError("duplicate observed card entity")
    faces = [(r, s) for _, r, s in cards if r is not None and s is not None]
    if len(set(faces)) != len(faces):
        raise ValueError("duplicate observed card face")
    order = raw.get("order_known", True)
    if type(order) is not bool:
        raise ValueError("order_known must be Boolean")
    destination = resolve(raw["destination"]) if raw.get("destination") is not None else None
    known = order and 5 <= len(cards) <= 7 and len(faces) == len(cards) and destination is not None
    return PokerSelection(tuple(cards), destination, known)


def poker_event(selection, state, *, context_id="request"):
    cards = selection.cards
    combos = tuple(combinations(range(len(cards)), 5)) if selection.known else ()
    candidates = tuple(f"hand_{i}" for i in range(len(combos)))
    entities = tuple(c[0] for c in cards)
    values = {("observations_known", context_id): selection.known, ("at_completion", context_id): True}
    for i, combo in enumerate(combos):
        c = candidates[i]
        ranks = [cards[j][1] for j in combo]
        suits = [cards[j][2] for j in combo]
        counts = Counter(ranks)
        ordered = sorted(1 if r == 14 and set(ranks) == {14, 2, 3, 4, 5} else r for r in ranks)
        facts = {"ace_high": max(ranks) == 14, "quad": 4 in counts.values(), "trip": 3 in counts.values(),
                 "one_pair": list(counts.values()).count(2) == 1, "two_pairs": list(counts.values()).count(2) == 2,
                 "no_pairs": len(counts) == 5}
        facts.update({f"suit_equal_{j}": suits[j] == suits[j + 1] for j in range(4)})
        facts.update({f"rank_adjacent_{j}": ordered[j] + 1 == ordered[j + 1] for j in range(4)})
        values[("candidate", context_id, c)] = True
        values.update({(n, context_id, c): v for n, v in facts.items()})
        for e, (name, rank, _suit) in enumerate(cards):
            values[("member", context_id, c, name)] = e in combo
            for number in (2, 3, 4):
                values[(f"count{number}", context_id, c, name)] = e in combo and counts.get(rank, 0) == number
            values[("largest", context_id, c, name)] = e in combo and rank == max(ranks)
        for j, d in enumerate(candidates):
            values[("earlier", context_id, c, d)] = i < j
    for entity in entities:
        truth = state.facts.truth(("at", entity, selection.destination)) if selection.destination is not None else None
        values[("location_known", context_id, entity)] = truth is not None
        values[("at_destination", context_id, entity)] = truth is True
    return PredicateEvent("poker_selection", values, "completion",
                          variable_domains={"q": (context_id,), "c": candidates, "d": candidates, "e": entities})


@dataclass(eq=False)
class PokerMonitor:
    knowledge: object
    selection: PokerSelection
    _cache: dict = field(default_factory=dict, repr=False)

    def operation(self, state, op):
        return ()

    def completion(self, state):
        # Only the card locations can vary during a single deal.
        key = (tuple(state.facts.truth(("at", entity, self.selection.destination))
                     for entity, _, _ in self.selection.cards),
               tuple(lc.active for lc in self.knowledge.enforce_constraints.values()))
        if key not in self._cache:
            observations = tuple(o for _, o in self.knowledge.relay(poker_event(self.selection, state)))
            from domiknows.embodiedAgent.execution_lcs import monitor_check
            self._cache[key] = (monitor_check("goal_completion", observations),)
        return self._cache[key]
