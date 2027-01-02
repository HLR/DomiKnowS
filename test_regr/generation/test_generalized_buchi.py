from itertools import product

import pytest

from domiknows.embodiedAgent.temporal import compile_temporal_buchi
from domiknows.generation import BuchiAutomaton


def test_one_run_must_meet_all_sets():
    machine = BuchiAutomaton({0, 1, 2}, {"x", "y"},
        {(0, "x"): {1, 2}, (1, "x"): {1}, (2, "x"): {2},
         (1, "y"): {2}, (2, "y"): {1}}, 0, accepting_sets=[{1}, {2}])
    assert not machine.accepts_lasso("", "x")
    assert not machine.accepts_lasso("xy", "x")
    assert machine.live_states(loop="x") == set()
    assert machine.live_states() == {0, 1, 2}
    assert machine.accepts_lasso("x", "y")
    assert machine.to_prefix_dfa(loop="y").accepts("x")
    assert not machine.to_prefix_dfa(loop="x").accepts("xy")


def test_empty_family_still_requires_an_infinite_run():
    def build(groups):
        return BuchiAutomaton({0, 1}, {"x", "y"}, {(0, "x"): {0}, (0, "y"): {1}},
                              0, accepting_sets=groups)
    assert build([]).accepts_lasso("", "x")
    assert not build([]).accepts_lasso("y", "x")
    assert not build([set()]).live_states()
    assert build([{0}, {0, 1}]).accepts_lasso("", "x")
    with pytest.raises(ValueError):
        build([{2}])


def test_native_temporal_sets_match_round_monitor():
    rules = {"visit": "recursL(a('op'))", "return": "recursL(b('op'))",
             "answer": "responseL(a('op'), c('op'))", "once": "eventuallyL(c('op'))"}
    events = {s: {k: k == s for k in "abc"} for s in "abc"}
    ordinary = compile_temporal_buchi(rules, events)
    generalized = compile_temporal_buchi(rules, events, generalized=True)
    assert len(generalized.accepting_sets) == 4
    assert generalized.accepting_sets[0].isdisjoint(generalized.accepting_sets[1])
    assert generalized.accepts_lasso("", "abc")
    assert not generalized.accepts_lasso("c", "ab")
    for size in range(1, 4):
        for loop in product(events, repeat=size):
            for prefix in ("", "c"):
                assert generalized.accepts_lasso(prefix, loop) == ordinary.accepts_lasso(prefix, loop)
