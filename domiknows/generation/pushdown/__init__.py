"""Deterministic visible nesting over an explicit token DFA."""

from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from math import inf


def finite_edges(dfa):
    """ContextualDFA has finite states but computes edges lazily in step()."""
    from ..dfa.conditioning import ContextualDFA

    if isinstance(dfa, ContextualDFA):
        for state in dfa.states:
            for label in dfa.alphabet:
                dest = dfa.step(state, label)
                if dest is not None:
                    yield (state, label), dest
    else:
        yield from dfa.transitions.items()


@dataclass(frozen=True)
class NestedConstraint:
    """Map each call and return token to its matching stack symbol."""

    calls: Mapping[Hashable, Hashable]
    returns: Mapping[Hashable, Hashable]

    def compile(self, dfa, eos_label, vocabulary=None, *, return_states=None):
        def resolve(mapping):
            return {
                (vocabulary.label_for_token(k) if isinstance(k, str) else k): v for k, v in mapping.items()
            }

        calls, returns = resolve(self.calls), resolve(self.returns)
        if (
            calls.keys() & returns.keys()
            or eos_label in calls
            or eos_label in returns
            or not (calls.keys() | returns.keys()) <= dfa.alphabet
            or set(calls.values()) != set(returns.values())
        ):
            raise ValueError("Expected matched, disjoint call and return labels excluding EOS")
        return NestedAutomaton(dfa, eos_label, calls, returns, return_states)


class NestedAutomaton:
    """Finite control plus a stack, with deterministic top-dependent returns."""

    @classmethod
    def from_transitions(cls, internal, eos, *, calls, returns):
        """Compile full nested-word transitions on top of an internal DFA.

        calls[(q, token)] = (destination, pushed_symbol)
        returns[(q, token, popped_symbol)] = destination
        The internal DFA provides EOS, final states and all internal edges.
        """
        calls, returns = dict(calls), dict(returns)
        call_labels = {l for q, l in calls}
        return_labels = {l for q, l, s in returns}
        internal_labels = {l for (q, l), j in finite_edges(internal)} | {eos}
        if call_labels & return_labels or (call_labels | return_labels) & internal_labels:
            raise ValueError("Token roles must be disjoint")
        for (q, _), (j, _) in calls.items():
            if q not in internal.states or j not in internal.states:
                raise ValueError("Unknown call state")
        for (q, _, _), j in returns.items():
            if q not in internal.states or j not in internal.states:
                raise ValueError("Unknown return state")
        machine = cls(internal, eos, {}, {})
        machine.alphabet = internal.alphabet | call_labels | return_labels
        machine.push, machine.pop = calls, returns
        return machine

    def __init__(self, base, eos, calls, returns, return_states=None):
        self.base, self.eos = base, eos
        self.calls, self.returns = calls, returns
        self.return_states = base.states if return_states is None else frozenset(return_states)
        if not self.return_states <= base.states:
            raise ValueError("Unknown return state")
        self.start_state = (base.start_state, ())
        self.alphabet = base.alphabet
        self._cost = {}
        self.push, self.pop = {}, {}

    def edges(self):
        """Enumerate (source, label, destination, kind, symbol) for both solvers."""
        for (q, label), dest in finite_edges(self.base):
            if label in self.calls:
                yield q, label, dest, "call", self.calls[label]
            elif label in self.returns and q in self.return_states:
                yield q, label, dest, "return", self.returns[label]
            else:
                yield q, label, dest, "internal", None
        for (q, label), (dest, symbol) in self.push.items():
            yield q, label, dest, "call", symbol
        for (q, label, symbol), dest in self.pop.items():
            yield q, label, dest, "return", symbol

    def step(self, state, label):
        q, stack = state
        if (q, label) in self.push:
            dest, symbol = self.push[q, label]
            return dest, stack + (symbol,)
        if stack and (q, label, stack[-1]) in self.pop:
            return self.pop[q, label, stack[-1]], stack[:-1]
        dest = self.base.step(q, label)
        if dest is None or (label == self.eos and (stack or not self.base.is_accepting(dest))):
            return None
        if label in self.calls:
            stack += (self.calls[label],)
        elif label in self.returns and q in self.return_states:
            if not stack or stack[-1] != self.returns[label]:
                return None
            stack = stack[:-1]
        return dest, stack

    def is_accepting(self, state):
        return state is not None and not state[1] and self.base.is_accepting(state[0])

    def accepts(self, labels):
        state = self.start_state
        for label in labels:
            state = self.step(state, label)
            if state is None:
                return False
        return self.is_accepting(state)

    def _balanced_costs(self):
        # Min-plus closure over concatenation and matched nesting.
        states = self.base.states
        d = {i: {j: 0 if i == j else inf for j in states} for i in states}
        calls, returns = set(), set()
        for i, label, j, kind, symbol in self.edges():
            if kind == "call":
                calls.add((i, j, symbol))
            elif kind == "return":
                returns.add((i, j, symbol))
            elif label != self.eos:
                d[i][j] = min(d[i][j], 1)
        while True:
            for k in states:
                for i in states:
                    if d[i][k] < inf:
                        for j in states:
                            d[i][j] = min(d[i][j], d[i][k] + d[k][j])
            changed = False
            for i, u, symbol in calls:
                for v, j, top in returns:
                    if symbol == top and d[i][j] > 2 + d[u][v]:
                        d[i][j] = 2 + d[u][v]
                        changed = True
            if not changed:
                break
        self._distance, self._returns = d, returns
        goals = {
            i for (i, label), j in finite_edges(self.base) if label == self.eos and self.base.is_accepting(j)
        }
        self._cost[()] = {
            i: min([d[i][j] + 1 for j in goals] + [d[i][j] for j in self.base.accepting_states], default=inf)
            for i in states
        }

    def can_reach_accepting(self, state, max_steps=None):
        if not self._cost:
            self._balanced_costs()
        q, stack = state
        if stack not in self._cost:
            prefix = ()
            for symbol in stack:
                prior = self._cost[prefix]
                prefix += (symbol,)
                if prefix not in self._cost:
                    self._cost[prefix] = {
                        i: min(
                            (
                                self._distance[i][v] + 1 + prior[j]
                                for v, j, top in self._returns
                                if top == symbol
                            ),
                            default=inf,
                        )
                        for i in self.base.states
                    }
        n = self._cost[stack][q]
        return n < inf and (max_steps is None or n <= max_steps)

    def allowed_tokens(self, state, remaining_steps=None):
        return {
            label
            for label in self.alphabet
            if (dest := self.step(state, label)) is not None
            and self.can_reach_accepting(dest, remaining_steps)
        }
