import math

import pytest
import torch

from domiknows.generation.applications.action_lookahead import (
    ActionAutomaton,
    ActionLookahead,
    TokenOperators,
)
from domiknows.generation.applications.horizonless import (
    ConvergenceError,
    FiniteLookahead,
    PushdownLookahead,
    build_horizonless,
)
from domiknows.generation.dfa.core import DFA
from domiknows.generation.dfa.stop_policy import StopPolicy
from domiknows.generation.pushdown import NestedConstraint


def grammar():
    return DFA(
        frozenset({0, 1}), frozenset(range(5)), {(0, l): int(l == 0) for l in range(5)}, 0, frozenset({1})
    )


def hmm(*p):
    return torch.ones(1, 1, dtype=torch.double), torch.tensor([p], dtype=torch.double)


def test_loop_longer_than_bounded_lookahead():
    table = FiniteLookahead(*hmm(0.01, 0.99, 0, 0, 0), grammar(), 0)
    assert table.iterations > 8
    assert float(table.success_vector(0)) == pytest.approx(1, abs=1e-10)
    with pytest.raises(ConvergenceError):
        FiniteLookahead(*hmm(0.01, 0.99, 0, 0, 0), grammar(), 0, max_iterations=8)
    with pytest.raises(ValueError):
        build_horizonless(None, None, grammar(), 0, policy=StopPolicy())


def test_sparse_matches_independent_linear_system():
    a = torch.tensor([[0.8, 0.2], [0.4, 0.6]], dtype=torch.double)
    b = torch.tensor([[0.1, 0.2, 0.7], [0.3, 0.5, 0.2]], dtype=torch.double)
    machine = DFA(
        frozenset(range(3)),
        frozenset(range(3)),
        {(0, 1): 1, (0, 2): 0, (1, 1): 0, (1, 0): 2},
        0,
        frozenset({2}),
    )
    result = FiniteLookahead(a, b, machine, 0)
    p = torch.cat(
        [torch.cat([b[:, 2:] * a, b[:, 1:2] * a], 1), torch.cat([b[:, 1:2] * a, torch.zeros_like(a)], 1)]
    )
    expected = torch.linalg.solve(torch.eye(4) - p, torch.cat([torch.zeros(2), b[:, 0]]))
    torch.testing.assert_close(torch.cat([result.success_vector(q) for q in (0, 1)]), expected)


def test_two_types_of_nesting_and_budget():
    machine = NestedConstraint({1: "a", 3: "b"}, {2: "a", 4: "b"}).compile(grammar(), 0)
    assert machine.accepts([1, 3, 4, 2, 0])
    for seq in ([1, 3, 2, 4, 0], [1, 0], [4, 0]):
        assert not machine.accepts(seq)
    assert machine.allowed_tokens(machine.start_state, 1) == {0}
    assert machine.allowed_tokens(machine.start_state, 2) == {0, 1, 3}
    with pytest.raises(ValueError):
        NestedConstraint({1: "a"}, {1: "a"}).compile(grammar(), 0)


def test_dyck_probability_and_stack_restore():
    machine = NestedConstraint({1: "a", 3: "b"}, {2: "a", 4: "b"}).compile(grammar(), 0)
    result = PushdownLookahead(*hmm(0.5, 0.2, 0.3, 0, 0), machine, 0)
    w = (1 - math.sqrt(1 - 4 * 0.06)) / (2 * 0.06)
    q = machine.start_state
    for depth in range(5):
        assert float(result.success_vector(q)) == pytest.approx(0.5 * w * (0.3 * w) ** depth)
        prior = q
        q = machine.step(q, 1)
        assert machine.step(q, 2) == prior
    assert float(result.success_vector(machine.step(q, 3))) == 0


def test_action_loop_mass():
    table = ActionLookahead(
        TokenOperators(*hmm(0.6, 0.3, 0.1)),
        groups=[0],
        cont=[[0]],
        stop=[[1]],
        open=[],
        close=[],
        automaton=ActionAutomaton(0, (True,), ({0: 0},)),
        max_actions=2,
        lookahead_backend="horizonless",
    )
    assert float(table.reach[0]) == pytest.approx(0.3 / (1 - 0.6))


def test_closed_nonaccepting_class_has_zero_mass():
    machine = DFA(frozenset({0, 1}), frozenset({0, 1}), {(0, 1): 0}, 0, frozenset({1}))
    assert not FiniteLookahead(*hmm(0, 1), machine, 0).success_vector(0).any()


def test_explicit_monitor_projection_materializes_contextual_edges():
    from types import SimpleNamespace

    from domiknows.generation.dfa.conditioning import ContextualDFA
    from domiknows.generation.dfa.predicate_monitor import (
        PredicateConstraintProgram,
        PredicateMonitorDFA,
    )

    control = ContextualDFA(grammar(), [], {})
    monitor = PredicateMonitorDFA(control, PredicateConstraintProgram(), SimpleNamespace(start_state=0))
    with pytest.raises(TypeError):
        build_horizonless(*hmm(0.5, 0.2, 0.3, 0, 0), monitor, 0, policy=StopPolicy())
    table = build_horizonless(
        *hmm(0.5, 0.2, 0.3, 0, 0), monitor, 0, policy=StopPolicy(), project_monitor=True
    )
    assert float(table.success_vector(monitor.start_state)) == pytest.approx(1.0)


def test_pushdown_noncommuting_returns():
    # The only legal plan is 1 3 4 2 EOS. The second return is conditional on
    # finite control, allowing an optional internal use of the same symbol.
    seq = [1, 3, 4, 2, 2, 0]
    base = DFA(
        frozenset(range(7)),
        frozenset(range(5)),
        {(i, l): i + 1 for i, l in enumerate(seq)},
        0,
        frozenset({6}),
    )
    machine = NestedConstraint({1: "a", 3: "b"}, {2: "a", 4: "b"}).compile(base, 0, return_states={2, 3})
    assert machine.accepts(seq)
    a = torch.tensor([[0.8, 0.2], [0.4, 0.6]], dtype=torch.double)
    b = torch.tensor([[0.1, 0.2, 0.4, 0.1, 0.2], [0.3, 0.3, 0.2, 0.1, 0.1]], dtype=torch.double)
    table = PushdownLookahead(a, b, machine, 0)
    state = machine.start_state
    for i, l in enumerate(seq):
        expected = b[:, 0]
        for x in reversed(seq[i:-1]):
            expected = b[:, x] * (a @ expected)
        torch.testing.assert_close(table.success_vector(state), expected)
        state = machine.step(state, l)


def test_full_nested_word_automaton():
    from domiknows.generation import NestedAutomaton

    # A call's symbol depends on the control state, and the same return
    # label in state 1 has a different successor for each stack top.
    base = DFA(frozenset(range(5)), frozenset({0}), {(2, 0): 3}, 0, frozenset({3}))
    machine = NestedAutomaton.from_transitions(
        base,
        0,
        calls={(0, 1): (1, "outer"), (1, 1): (1, "inner")},
        returns={(1, 2, "inner"): 4, (1, 2, "outer"): 2, (4, 2, "inner"): 4, (4, 2, "outer"): 2},
    )
    assert machine.accepts([1, 1, 2, 2, 0])
    assert not machine.accepts([1, 1, 2, 1, 2, 2, 0])
    assert not machine.accepts([1, 1, 2, 0])
    assert machine.allowed_tokens((1, ("outer",)), 1) == {2}
    assert machine.allowed_tokens((1, ("outer",)), 3) == {1, 2}
    result = PushdownLookahead(*hmm(0.5, 0.2, 0.3), machine, 0)
    # 1^n 2^n EOS, n >= 1.
    assert result.success_vector(machine.start_state).item() == pytest.approx(0.5 * 0.06 / (1 - 0.06))


def test_rare_serialized_action_reaches_second_action():
    table = ActionLookahead(
        TokenOperators(*hmm(1e-20, 0.1, 0.9)),
        groups=[0],
        cont=[[0]],
        stop=[[1]],
        open=[],
        close=[],
        automaton=ActionAutomaton(0, (False, False, True), ({0: 1}, {0: 2}, {})),
        max_actions=2,
        lookahead_backend="horizonless",
    )
    assert table.reach[0].item() == pytest.approx(1e-21, abs=1e-32)
