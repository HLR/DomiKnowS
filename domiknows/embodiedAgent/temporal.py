"""Compile unary DomiKnowS event predicates into a deterministic Büchi monitor."""
from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product

from domiknows.generation.buchi import BuchiAutomaton
from domiknows.generation.dfa.predicate_monitor import (
    PredicateConstraintProgram, PredicateEvent, compile_predicate_constraints,
)
from .config import native


@dataclass(frozen=True)
class TemporalState:
    pending: frozenset
    owed: frozenset


def _evaluate(guards, values):
    bits = []
    for program in guards:
        rule, = program.rules
        missing = [k for k in rule.predicates if type(values.get(k)) is not bool]
        if missing:
            raise ValueError(f"Missing Boolean temporal evidence: {sorted(missing)}")
        bits.append(program.check(PredicateEvent(rule.domain, values, rule.phase)))
    return tuple(bits)


@dataclass(frozen=True)
class TemporalProgram:
    automaton: BuchiAutomaton
    guards: tuple
    recurring: frozenset
    safety: tuple = ()
    patterns: tuple = ()
    generalized: bool = False

    @property
    def set_names(self):
        return tuple(key for key, op, _ in self.patterns
                     if op in {"recursL", "responseL", "eventuallyL", "untilL"})

    def memberships(self, state):
        """Named generalized sets containing a synchronous or selective state."""
        if not self.generalized:
            raise ValueError("Generalized compilation required")
        if state is None:
            return frozenset()
        if state in self.automaton.states:
            return frozenset(k for k, group in zip(self.set_names, self.automaton.accepting_sets)
                             if state in group)
        return frozenset(self.set_names) - state.pending - state.owed

    def _advance(self, state, bits, active):
        rounds = self.automaton.start_state.owed
        if self.generalized:
            state = TemporalState(state.pending, rounds)
        return _advance(state, bits, active, rounds)

    def dependencies(self):
        return {key: frozenset(p for i in indices for p in self.guards[i].rules[0].predicates)
                for key, _, indices in self.patterns}

    def observe(self, state, values, changed):
        """Progress only rules whose inputs changed. Unknown evidence suspends that rule."""
        dependencies = self.dependencies()
        active = tuple(rule for rule in self.patterns if dependencies[rule[0]].intersection(changed)
                       and all(type(values.get(p)) is bool for p in dependencies[rule[0]]))
        if not active:
            return state, (), ()
        bits = {i: _evaluate((self.guards[i],), values)[0]
                for i in {i for _, _, indices in active for i in indices}}
        failed = tuple(_violations(active, state, bits))
        target = None if failed else self._advance(state, bits, active)
        return target, failed, tuple(key for key, _, _ in active)

    def violations(self, state, values):
        """Return every named guard that blocks this event at the given state."""
        return _violations(self.safety, state, self.symbol(values))

    def symbol(self, values):
        """Evaluate every guard in its own declared event domain and phase."""
        return _evaluate(self.guards, values)

    def step(self, state, values):
        bits = self.symbol(values)
        # Selective sensor updates can produce states unreachable on the
        # synchronous alphabet. Continue using the same rule semantics there.
        if state not in self.automaton.states and self.patterns:
            if _violations(self.safety, state, bits):
                return None
            return self._advance(state, bits, self.patterns)
        return next(iter(self.automaton.step(state, bits)), None)

    def accepts_lasso(self, prefix, loop):
        return self.automaton.accepts_lasso(map(self.symbol, prefix), map(self.symbol, loop))


def _violations(safety, state, bits):
    return [key for key, kind, indices in safety
            if (kind == "alwaysL" and not bits[indices[0]])
            or (kind == "nextL" and key in state.pending and not bits[indices[-1]])
            or (kind == "untilL" and key in state.pending
                and not bits[indices[-1]] and not bits[indices[0]])]


def _advance(state, bits, patterns, rounds):
    pending = set(state.pending)
    owed = set(state.owed or rounds)
    for key, kind, indices in patterns:
        first, last = bits[indices[0]], bits[indices[-1]]
        if kind in {"eventuallyL", "untilL"} and last:
            pending.discard(key)
        if kind == "nextL":
            pending.discard(key)
            if first:
                pending.add(key)
        if kind == "responseL":
            if first:
                pending.add(key)
            if last:
                pending.discard(key)
            if key not in pending:
                owed.discard(key)
        if kind == "recursL" and first:
            owed.discard(key)
    return TemporalState(frozenset(pending), frozenset(owed))


def _call(node, op):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == op and not node.keywords)


def _compile(formulas, resolve, limit, events=None, *, generalized=False):
    if not formulas or not isinstance(formulas, dict):
        raise ValueError("Expected a mapping of temporal rule names to formulas")
    guards = {}
    rules = {}

    def guard(node):
        key = ast.unparse(node)
        if key not in guards:
            guards[key] = (len(guards), resolve(node))
        return guards[key][0]

    for name, formula in formulas.items():
        if not isinstance(name, str) or not name or not isinstance(formula, str):
            raise ValueError("Temporal rules need names and string formulas")
        try:
            node = ast.parse(formula, mode="eval").body
        except SyntaxError as exc:
            raise ValueError(f"Invalid temporal formula {name}") from exc
        arity = {"alwaysL": 1, "eventuallyL": 1, "recursL": 1,
                 "responseL": 2, "nextL": 2, "untilL": 2}
        op = next((k for k in arity if _call(node, k)), None)
        if not op or len(node.args) != arity[op]:
            raise ValueError(f"Unsupported temporal formula {name}: {formula}")
        args = node.args
        if op == "alwaysL" and _call(args[0], "eventuallyL") and len(args[0].args) == 1:
            op, args = "recursL", args[0].args
        elif op == "alwaysL" and _call(args[0], "ifL") and len(args[0].args) == 2:
            trigger, result = args[0].args
            if _call(result, "eventuallyL") and len(result.args) == 1:
                op, args = "responseL", [trigger, result.args[0]]
            elif _call(result, "nextL") and len(result.args) == 1:
                op, args = "nextL", [trigger, result.args[0]]
        rules[name] = (op, tuple(map(guard, args)))

    # A response obligation must be clear infinitely often. Independent
    # obligations can clear on different steps, so track a round of visits.
    recurring = frozenset(k for k, (op, _) in rules.items() if op == "recursL")
    rounds = recurring | {k for k, (op, _) in rules.items() if op == "responseL"}
    initial = frozenset(k for k, (op, _) in rules.items() if op in {"eventuallyL", "untilL"})
    start = TemporalState(initial, rounds)
    safety = tuple((k, op, args) for k, (op, args) in rules.items()
                   if op in {"alwaysL", "nextL", "untilL"})

    patterns = tuple((k, op, args) for k, (op, args) in rules.items())

    def advance(state, bits):
        if _violations(safety, state, bits):
            return None
        if generalized:
            # Record witnesses for this event independently of previous rounds.
            state = TemporalState(state.pending, rounds)
        return _advance(state, bits, patterns, rounds)

    programs = tuple(p for _, p in guards.values())
    if events is None:
        if 2 ** len(guards) > limit:
            raise ValueError("Temporal alphabet exceeds compilation budget")
        alphabet = frozenset(product((False, True), repeat=len(guards)))
    else:
        # Explore only valuations realizable by an actual event. In particular,
        # mutually exclusive actions must never produce a joint witness.
        if len(events) > limit:
            raise ValueError("Temporal alphabet exceeds compilation budget")
        alphabet = {symbol: _evaluate(programs, values) for symbol, values in events.items()}
    states, queue, edges = {start}, [start], {}
    while queue:
        if len(states) * len(alphabet) > limit:
            raise ValueError("Temporal product exceeds compilation budget")
        state = queue.pop()
        for symbol in alphabet:
            dest = advance(state, symbol if events is None else alphabet[symbol])
            if dest is not None:
                edges[state, symbol] = {dest}
                if dest not in states:
                    states.add(dest)
                    queue.append(dest)
    if generalized:
        groups = [{s for s in states if key not in (s.owed if key in rounds else s.pending)}
                  for key in rules if key in rounds or key in initial]
        machine = BuchiAutomaton(states, frozenset(alphabet), edges, start, accepting_sets=groups)
    else:
        accepting = {s for s in states if not s.owed and not s.pending.intersection(initial)}
        machine = BuchiAutomaton(states, frozenset(alphabet), edges, start, accepting)
    return machine if events is not None else TemporalProgram(machine, programs, recurring, safety, patterns, generalized)


def _predicate_resolver(predicates):
    predicates = frozenset(predicates)
    def resolve(node):
        # A bare concept application needs a logical head for graph discovery.
        expression = ast.unparse(node)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in predicates:
            expression = f"notL(notL({expression}))"
        return native("temporal_guard", expression, predicates)
    return resolve


def _graph_resolver(graph, bindings):
    program = compile_predicate_constraints(graph, bindings)
    rules = {rule.name: rule for rule in program.rules}

    def resolve(node):
        if not isinstance(node, ast.Name) or node.id not in rules or len(rules[node.id].variables) > 1:
            raise ValueError(f"Expected a named unary graph constraint: {ast.unparse(node)}")
        return PredicateConstraintProgram((rules[node.id],))
    return resolve


def compile_temporal_constraints(formulas, predicates, *, limit=100000, generalized=False):
    """Lower temporal patterns over native unary Boolean LC expressions."""
    return _compile(formulas, _predicate_resolver(predicates), limit, generalized=generalized)


def compile_temporal_graph(graph, bindings, formulas, *, limit=100000):
    """Use names of actual graph logical constraints as temporal operands."""
    return _compile(formulas, _graph_resolver(graph, bindings), limit)


def compile_temporal_buchi(formulas, events, *, graph=None, bindings=None, limit=100000,
                           generalized=False) -> BuchiAutomaton:
    """Compile temporal rules directly over a fixed symbol-to-evidence mapping.

    Symbols may be action names or compact integer labels. Each event supplies
    Boolean values for every referenced predicate. With graph and bindings,
    rule operands are names of unary logical constraints on that graph.
    For predicates that vary with the world, use a TemporalProgram instead.
    With generalized=True each eventuality, until, recurrence and response
    contributes its own accepting set in rule order. Safety uses missing edges.
    """
    if not isinstance(events, Mapping) or not events:
        raise ValueError("Expected a nonempty mapping of symbols to temporal evidence")
    if any(not isinstance(values, Mapping) for values in events.values()):
        raise ValueError("Each event requires a mapping of predicate names to Boolean values")
    if (graph is None) != (bindings is None):
        raise ValueError("Supply both graph and bindings for native graph constraints")
    if graph is None:
        names = {name for values in events.values() for name in values}
        if any(not isinstance(name, str) or not name.isidentifier() for name in names):
            raise ValueError("Temporal predicate names must be identifiers")
        resolve = _predicate_resolver(names)
    else:
        resolve = _graph_resolver(graph, bindings)
    return _compile(formulas, resolve, limit, events, generalized=generalized)
