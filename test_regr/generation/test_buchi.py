import pytest

from domiknows.generation import BuchiAutomaton, DFA, DiscreteHMM


def test_infinitely_many_a_and_prefix_semantics():
    dfa = DFA(frozenset({0, 1}), frozenset("ab"),
              {(s, c): int(c == "a") for s in (0, 1) for c in "ab"},
              0, frozenset({1}))
    machine = BuchiAutomaton.from_dfa(dfa)
    assert machine.accepts_lasso("", "ab")  # accepting only inside the loop
    assert machine.accepts_lasso("b", "a")
    assert not machine.accepts_lasso("aaa", "b")
    assert not machine.accepts_lasso("", "ax")
    assert machine.to_prefix_dfa().accepts("bbbb")
    with pytest.raises(ValueError, match="nonempty"):
        machine.accepts_lasso("a", "")


def test_nondeterministic_cycle_spans_two_periods():
    machine = BuchiAutomaton({0, 1, 2}, {"x", "y"},
                             {(0, "x"): {1, 2}, (1, "x"): {0},
                              (0, "y"): {2}, (2, "y"): {2}}, 0, {1})
    assert machine.accepts_lasso("", "x")
    assert not machine.accepts_lasso("", "xy")
    assert machine.live_states() == {0, 1}
    prefixes = machine.to_prefix_dfa()
    assert prefixes.accepts("xxx")
    assert not prefixes.accepts("xxy")


def test_lasso_requires_matching_phase_and_reachable_cycle():
    # Ignoring phase gives a spurious accepting self-loop on a. The first
    # b forces the run into the rejecting sink. State 2 is unreachable.
    machine = BuchiAutomaton({0, 1, 2}, {"a", "b"},
                             {(0, "a"): {0}, (0, "b"): {1},
                              (1, "a"): {1}, (1, "b"): {1},
                              (2, "a"): {2}, (2, "b"): {2}}, 0, {0, 2})
    assert machine.accepts_lasso("", "a")
    assert not machine.accepts_lasso(iter("a"), iter("ab"))
    assert machine.live_states(loop="ab") == {2}


def test_arbitrarily_late_single_visit_never_accepts():
    machine = BuchiAutomaton({0, 1, 2}, {"a"},
                             {(0, "a"): {0, 1}, (1, "a"): {2}, (2, "a"): {2}}, 0, {1})
    assert not machine.accepts_lasso("", "a")
    assert not machine.live_states()
    assert not machine.to_prefix_dfa().accepts("")


def test_hmm_support_initial_emission_and_rare_branch():
    hmm = DiscreteHMM(transition=[[0, 0.99, 0.01], [0, 1, 0], [0, 0, 1]],
                      emission=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                      initial=[1, 0, 0], symbols=["a", "b", "c"])
    machine = BuchiAutomaton.from_hmm(hmm, {2})
    assert machine.accepts_lasso("a", "c")
    assert not machine.accepts_lasso("", "c")
    assert not machine.accepts_lasso("a", "b")
    assert not machine.accepts_lasso("ab", "c")
    prefixes = machine.to_prefix_dfa()
    assert prefixes.accepts("acc")
    assert not prefixes.accepts("ab")
    with pytest.raises(ValueError, match="indices"):
        BuchiAutomaton.from_hmm(hmm, {-1})


def test_hmm_default_support_and_explicit_recurrence():
    hmm = DiscreteHMM(transition=[[0, 1], [0, 1]], emission=[[1, 0], [0, 1]],
                      initial=[1, 0], symbols=["start", "stay"])
    support = hmm.to_buchi()
    assert support == BuchiAutomaton.from_hmm(hmm)
    assert support.accepting_states == {0, 1}
    assert support.accepts_lasso(["start"], ["stay"])
    assert not support.accepts_lasso([], ["stay"])
    assert not hmm.to_buchi({0}).accepts_lasso(["start"], ["stay"])
    assert hmm.to_buchi({1}).accepts_lasso(["start"], ["stay"])
    assert not hmm.to_buchi(set()).live_states()


def test_supported_run_can_have_zero_infinite_probability():
    # The rare initial branch can stay at state 1 forever. Its probability
    # tends to zero, and taking argmax would remove it altogether.
    hmm = DiscreteHMM(transition=[[1, 0], [.99, .01]], emission=[[1, 0], [.5, .5]],
                      initial=[.999, .001], symbols=["a", "b"])
    machine = hmm.to_buchi({1})
    assert machine.step(machine.start_state, "a") == {0, 1}
    assert machine.accepts_lasso([], ["b"])
    assert machine.accepts_lasso(["a"], ["b"])
    assert machine.to_prefix_dfa(loop=["b"]).accepts(["a"])


@pytest.mark.parametrize("edges", [{(0, "x"): {1}}, {(1, "a"): {0}}, {(0, "a"): {1}}])
def test_invalid_transitions(edges):
    with pytest.raises(ValueError, match="transition"):
        BuchiAutomaton({0}, {"a"}, edges, 0, {0})
