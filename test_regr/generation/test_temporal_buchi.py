from itertools import product

import pytest

from domiknows.embodiedAgent import compile_temporal_buchi, compile_temporal_constraints
from domiknows.generation import BuchiAutomaton, BuchiGenerationHead, PredicateBinding
from domiknows.graph import Concept, Graph
from domiknows.graph.logicalConstrain import ifL


def test_next_wraps_at_loop_boundary_and_crosses_prefix():
    events = {x: dict(a=x == "a", b=x == "b") for x in "abx"}
    machine = compile_temporal_buchi({
        "follow": "alwaysL(ifL(a('op'), nextL(b('op'))))",
        "repeat": "recursL(a('op'))",
    }, events)
    assert isinstance(machine, BuchiAutomaton)
    assert machine.alphabet == set("abx")
    # Independent reference: one copy of the loop plus its first symbol
    # covers every possible adjacent pair, including the wraparound pair.
    for prefix in ("", "a", "ax", "ab"):
        for loop in product("abx", repeat=3):
            word = prefix + "".join(loop) + loop[0]
            expected = "a" in loop and all(y == "b" for x, y in zip(word, word[1:]) if x == "a")
            assert machine.accepts_lasso(prefix, loop) == expected


def test_only_realizable_events_contribute_to_liveness():
    rules = {"left": "alwaysL(a('op'))", "right": "eventuallyL(b('op'))"}
    machine = compile_temporal_buchi(rules, {"left": dict(a=True, b=False), "right": dict(a=False, b=True)})
    assert not machine.live_states()
    assert not machine.to_prefix_dfa().accepts([])


def test_native_graph_over_concrete_symbols():
    with Graph("temporal_buchi_motion") as graph:
        op = Concept(name="operation")
        moving = op(name="moving")
        clear = op(name="clear")
        ifL(moving("op"), clear("op"), name="safe")
    machine = compile_temporal_buchi(
        {"avoid": "alwaysL(safe)"},
        {"wait": dict(moving=False, clear=False), "go": dict(moving=True, clear=True),
         "crash": dict(moving=True, clear=False)},
        graph=graph, bindings=[PredicateBinding(moving, "moving", "motion"),
                               PredicateBinding(clear, "clear", "motion")])
    assert machine.accepts_lasso(["wait"], ["go"])
    assert not machine.accepts_lasso(["crash"], ["go"])
    assert not machine.accepts_lasso([], ["wait", "crash"])


def test_compact_generation_labels_and_fixed_loop():
    events = {i: dict(pick=i == 0, release=i == 1, check=i == 2) for i in range(3)}
    machine = compile_temporal_buchi({"unload": "responseL(pick('op'), release('op'))",
                                      "inspect": "alwaysL(eventuallyL(check('op')))"}, events)
    head = BuchiGenerationHead(machine, label_count=3, loop=[2])
    assert not head.prefix_dfa.accepts([0])
    assert head.prefix_dfa.accepts([0, 1])
    assert machine.accepts_lasso([0], [2, 1])
    assert not machine.accepts_lasso([0, 1, 2], [1])


def test_event_alphabet_budget_and_invalid_evidence():
    rules = {f"r{i}": f"alwaysL(p{i}('op'))" for i in range(5)}
    values = {f"p{i}": True for i in range(5)}
    with pytest.raises(ValueError, match="budget"):
        compile_temporal_constraints(rules, values, limit=1)
    assert compile_temporal_buchi(rules, {"ok": values}, limit=1).accepts_lasso([], ["ok"])
    with pytest.raises(ValueError, match="evidence"):
        compile_temporal_buchi(rules, {"ok": values, "missing": {}})
    with pytest.raises(ValueError, match="budget"):
        compile_temporal_buchi(rules, {"ok": values, "also": values}, limit=1)
    with pytest.raises(ValueError, match="bindings"):
        compile_temporal_buchi(rules, {"ok": values}, bindings=[])
