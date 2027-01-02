"""Nondeterministic Büchi automata for infinite symbol streams."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Iterable, Mapping

import networkx as nx

from .dfa.core import DFA, State, Symbol

if TYPE_CHECKING:
    from .learners import DiscreteHMM


def _accepting_cycles(graph, accepting_sets):
    """Nodes are (state,) or (state, phase). One SCC must meet every set."""
    for component in nx.strongly_connected_components(graph):
        states = {node[0] for node in component}
        if any(states.isdisjoint(group) for group in accepting_sets):
            continue
        node = next(iter(component))
        if len(component) > 1 or graph.has_edge(node, node):
            yield from component


@dataclass(frozen=True)
class BuchiAutomaton:
    """One infinite run must visit each accepting set infinitely often.

    Pass either ordinary accepting_states or generalized accepting_sets.
    An empty family accepts any infinite run. An empty member rejects all.
    For generalized machines accepting_states is the union for display only.

    Transition values are collections of successors, even for deterministic
    automata. Missing edges terminate that branch of the run.
    """

    states: frozenset[State]
    alphabet: frozenset[Symbol]
    transitions: Mapping[tuple[State, Symbol], frozenset[State]]
    start_state: State
    accepting_states: frozenset[State] | None = None
    accepting_sets: tuple[frozenset[State], ...] | None = None

    def __post_init__(self):
        for field in ("states", "alphabet"):
            object.__setattr__(self, field, frozenset(getattr(self, field)))
        if (self.accepting_states is None) == (self.accepting_sets is None):
            raise ValueError("Specify exactly one of accepting_states or accepting_sets")
        groups = ((frozenset(self.accepting_states),) if self.accepting_sets is None
                  else tuple(frozenset(group) for group in self.accepting_sets))
        object.__setattr__(self, "accepting_sets", groups)
        object.__setattr__(self, "accepting_states", frozenset().union(*groups))
        if self.start_state not in self.states or not self.accepting_states <= self.states:
            raise ValueError("start_state and accepting_states must belong to states")
        edges = {}
        for (source, symbol), targets in self.transitions.items():
            targets = frozenset(targets)
            if source not in self.states or not targets <= self.states:
                raise ValueError("transition endpoints must belong to states")
            if symbol not in self.alphabet:
                raise ValueError("transition symbol must belong to alphabet")
            edges[source, symbol] = targets
        object.__setattr__(self, "transitions", MappingProxyType(edges))

    @classmethod
    def from_dfa(cls, dfa: DFA) -> BuchiAutomaton:
        """Interpret DFA final states as recurring obligations."""
        return cls(dfa.states, dfa.alphabet,
                   {key: frozenset([target]) for key, target in dfa.transitions.items()},
                   dfa.start_state, dfa.accepting_states)

    @classmethod
    def from_hmm(cls, hmm: DiscreteHMM, accepting_states: Iterable[int] | None = None,
                 *, accepting_sets: Iterable[Iterable[int]] | None = None) -> BuchiAutomaton:
        """Use positive-probability edges and recurring hidden state indices.

        The synthetic start (-1) chooses an initial state and emits from it.
        By default every hidden state accepts, so any infinite supported run
        suffices. An explicit empty set rejects all words.
        """
        states = frozenset(range(hmm.state_count))
        if accepting_sets is not None and accepting_states is not None:
            raise ValueError("Specify only one of accepting_states or accepting_sets")
        groups = (tuple(map(frozenset, accepting_sets)) if accepting_sets is not None
                  else (states if accepting_states is None else frozenset(accepting_states),))
        if any(not group <= states for group in groups):
            raise ValueError("accepting_states must be hidden state indices")
        emissions = (hmm.emission_probs > 0).cpu().tolist()
        symbols = [[s for s, possible in zip(hmm.symbols, row) if possible] for row in emissions]
        rows = (hmm.transition_probs > 0).cpu().tolist()
        initial = (hmm.initial_probs > 0).cpu().tolist()
        edges = {}
        for source, row in enumerate([initial, *rows], start=-1):
            for target, possible in enumerate(row):
                if possible:
                    for symbol in symbols[target]:
                        edges.setdefault((source, symbol), set()).add(target)
        return cls(states | {-1}, frozenset(hmm.symbols), edges, -1, accepting_sets=groups)

    def step(self, state: State, symbol: Symbol) -> frozenset[State]:
        return self.transitions.get((state, symbol), frozenset())

    def _advance(self, states, symbol):
        return frozenset(t for s in states for t in self.step(s, symbol))

    def accepts_lasso(self, prefix: Iterable[Symbol], loop: Iterable[Symbol]) -> bool:
        """Decide acceptance of prefix followed by infinitely many copies of loop."""
        loop = tuple(loop)
        if not loop:
            raise ValueError("loop must be nonempty")
        current = {self.start_state}
        for symbol in prefix:
            current = self._advance(current, symbol)
            if not current:
                return False

        graph = self._loop_graph(current, loop)
        # Every vertex was reached from the prefix. One accepting cycle suffices.
        return next(_accepting_cycles(graph, self.accepting_sets), None) is not None

    def _loop_graph(self, current, loop):
        # A cycle must return to the same phase of the word. It may span
        # several repetitions or visit accepting states only inside a loop.
        pending = [(s, 0) for s in current]
        graph = nx.DiGraph()
        graph.add_nodes_from(pending)
        while pending:
            state, phase = node = pending.pop()
            for target in self.step(state, loop[phase]):
                dest = (target, (phase + 1) % len(loop))
                if dest not in graph:
                    pending.append(dest)
                graph.add_edge(node, dest)
        return graph

    def _loop_starts(self, current, loop):
        graph = self._loop_graph(current, loop)
        live = _predecessor_closure(graph, _accepting_cycles(graph, self.accepting_sets))
        return frozenset(s for s in current if (s, 0) in live)

    def live_states(self, *, loop: Iterable[Symbol] | None = None) -> frozenset[State]:
        """States from which some accepting infinite continuation exists."""
        if loop is not None:
            loop = tuple(loop)
            if not loop:
                raise ValueError("loop must be nonempty")
            return self._loop_starts(self.states, loop)
        return self._productive_states()

    def _productive_states(self, finals=None):
        # Wrap state labels because NetworkX disallows None as a node.
        graph = nx.DiGraph()
        for (source, _), targets in self.transitions.items():
            graph.add_edges_from(((source,), (target,)) for target in targets)
        graph.add_nodes_from((s,) for s in self.states)
        seeds = (_accepting_cycles(graph, self.accepting_sets)
                 if finals is None else ((s,) for s in finals))
        live = _predecessor_closure(graph, seeds)
        return frozenset(s for (s,) in live)

    def to_prefix_dfa(self, *, loop: Iterable[Symbol] | None = None) -> DFA:
        """Recognize finite prefixes with an accepting extension.

        Subset construction can produce exponentially many states. Acceptance
        of every finite prefix alone does not guarantee Büchi acceptance.

        If loop is given, require this specific infinite continuation.
        """
        tail_starts = self.live_states(loop=loop)
        live = tail_starts if loop is None else self._productive_states(tail_starts)
        start = live.intersection([self.start_state])
        states = {start}
        pending = [start]
        edges = {}
        while pending:
            source = pending.pop()
            for symbol in self.alphabet:
                target = self._advance(source, symbol) & live
                if target:
                    edges[source, symbol] = target
                    if target not in states:
                        states.add(target)
                        pending.append(target)
        finals = frozenset(s for s in states if not s.isdisjoint(tail_starts))
        return DFA(frozenset(states), self.alphabet, edges, start, finals)


def _predecessor_closure(graph, seeds):
    live = set(seeds)
    pending = list(live)
    while pending:
        for source in graph.predecessors(pending.pop()):
            if source not in live:
                live.add(source)
                pending.append(source)
    return live
