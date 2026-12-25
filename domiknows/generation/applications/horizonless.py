"""Eventual acceptance of an emit-then-transition HMM and a finite automaton."""

import math

import torch

from ..pushdown import finite_edges


class ConvergenceError(RuntimeError):
    """The requested accuracy could not be certified within the work limit."""


def stochastic(transition, emission):
    a, b = transition.detach().double(), emission.detach().double()
    if (
        a.ndim != 2
        or b.ndim != 2
        or not a.shape[0]
        or a.shape[0] != a.shape[1]
        or b.shape[0] != a.shape[0]
        or a.device != b.device
    ):
        raise ValueError("Incompatible static HMM matrices")
    for x in (a, b):
        if not x.isfinite().all() or (x < 0).any() or (x.sum(1) - 1).abs().max() > 1e-5:
            raise ValueError("Expected finite row-stochastic HMM probabilities")
    return a / a.sum(1, keepdim=True), b / b.sum(1, keepdim=True)


def validate_limits(tol, steps):
    if not math.isfinite(tol) or not 0 < tol < 1 or type(steps) is not int or steps <= 0:
        raise ValueError("Invalid tolerance or iteration limit")


def eventual(step, finish, tol=1e-10, steps=10000):
    """Bracket the least solution of x = finish + step(x) for a positive linear step.

    The gap is a bound on the uncounted completion mass. A small update
    alone is insufficient for chains with long loops or delayed rewards.
    """
    validate_limits(tol, steps)
    lower = torch.zeros_like(finish)
    upper = torch.ones_like(finish)
    if (finish < 0).any() or not finish.isfinite().all() or (finish + step(upper) > 1 + 1e-9).any():
        raise ValueError("Continuation and termination masses must be substochastic")
    # A closed nonterminating class has least solution zero, even though
    # iterating from one there would stay at one forever.
    reachable = finish > 0
    for _ in range(min(steps, finish.numel())):
        expanded = reachable | (step(reachable.to(finish)) > 0)
        if torch.equal(reachable, expanded):
            upper = reachable.to(finish)
            break
        reachable = expanded
    for i in range(1, steps + 1):
        lower = finish + step(lower)
        upper = finish + step(upper)
        width = (upper - lower).abs()
        gap = width.max().item()
        # A whole serialized action can have mass far below the absolute
        # tolerance. Never round a reachable long completion to zero merely
        # because its first action is rare.
        if gap <= tol and (width <= tol * upper.abs()).all():
            return lower.clamp(0, 1), i, gap
    raise ConvergenceError(f"Uncertified completion mass after {steps} iterations (gap {gap:g})")


class FiniteLookahead:
    """Sparse product without materializing a (QH) by (QH) matrix.

    The automaton is explicit and EOS is an edge into an accepting state.
    An optional terminal callback also supports stop-on-acceptance policies.
    """

    max_depth = None
    backend = "horizonless"

    def __init__(
        self,
        transition,
        emission,
        dfa,
        eos,
        *,
        emittable=None,
        terminal=None,
        tolerance=1e-10,
        max_iterations=10000,
        project_monitor=False,
    ):
        a, b = stochastic(transition, emission)
        self.project_monitor = project_monitor
        if project_monitor:
            from ..dfa.predicate_monitor import PredicateMonitorDFA

            if not isinstance(dfa, PredicateMonitorDFA):
                raise TypeError("Expected a bound predicate monitor")
            dfa = dfa.base_dfa
            self.backend = "horizonless_grammar"
        if not 0 <= eos < b.size(1):
            raise ValueError("Missing EOS probability")
        if not hasattr(dfa, "transitions") or not hasattr(dfa, "states"):
            raise TypeError(
                "Horizonless scoring requires an explicit finite DFA or a finite scoring projection"
            )
        self.index = {q: i for i, q in enumerate(dfa.states)}
        self.dfa_state_count = self.entries_computed = len(self.index)
        groups = {}
        finish = b.new_zeros(len(self.index), b.size(0))
        for (q, label), dest in finite_edges(dfa):
            if emittable is not None and label not in emittable:
                continue
            if not 0 <= label < b.size(1):
                raise ValueError("DFA label outside HMM vocabulary")
            i, j = self.index[q], self.index[dest]
            is_terminal = label == eos if terminal is None else terminal(label, dest)
            if is_terminal:
                if dfa.is_accepting(dest):
                    finish[i] += b[:, label]
            else:
                groups.setdefault((i, j), []).append(label)
        # One sparse block edge per distinct state pair, sharing A.
        ends = torch.tensor(list(groups), device=a.device, dtype=torch.long).reshape(-1, 2)
        src, dst = ends.T
        weights = (
            torch.stack([b[:, labels].sum(1) for labels in groups.values()])
            if groups
            else b.new_empty((0, len(a)))
        )

        def step(x):
            advanced = x @ a.T
            return torch.zeros_like(x).index_add_(0, src, weights * advanced[dst])

        self.values, self.iterations, self.error_bound = eventual(step, finish, tolerance, max_iterations)

    def success_vector(self, state, depth=None):
        if self.project_monitor:
            state = state.grammar
        return self.values[self.index[state]]

    def success_after(self, belief, dfa_state, remaining_steps=None):
        return belief @ self.success_vector(dfa_state).to(belief)


class PushdownLookahead(FiniteLookahead):
    """Balanced path sums and completion vectors indexed by pending stack."""

    backend = "horizonless_nested"

    def __init__(
        self, transition, emission, machine, eos, *, emittable=None, tolerance=1e-10, max_iterations=10000
    ):
        validate_limits(tolerance, max_iterations)
        a, b = stochastic(transition, emission)
        if eos != machine.eos or not 0 <= eos < b.size(1):
            raise ValueError("Inconsistent EOS label")
        h = len(a)
        self.index = {q: i for i, q in enumerate(machine.base.states)}
        self.dfa_state_count = len(self.index)
        n = len(self.index) * h
        symbols = {symbol for _, _, _, kind, symbol in machine.edges() if kind != "internal"}
        if n * n * (8 + 2 * len(symbols)) * 8 > 512 * 1024**2:
            raise ValueError("Dense balanced summary exceeds 512 MiB. Use a smaller control projection.")
        eye = torch.eye(n, device=a.device, dtype=a.dtype)
        internal = torch.zeros_like(eye)
        calls = {s: torch.zeros_like(eye) for s in symbols}
        returns = {s: torch.zeros_like(eye) for s in symbols}
        end = a.new_zeros(n)
        for q, label, dest, kind, symbol in machine.edges():
            if emittable is not None and label not in emittable:
                continue
            if not 0 <= label < b.size(1):
                raise ValueError("DFA label outside HMM vocabulary")
            i, j = h * self.index[q], h * self.index[dest]
            if label == eos:
                if machine.base.is_accepting(dest):
                    end[i : i + h] += b[:, label]
                continue
            matrix = calls[symbol] if kind == "call" else returns[symbol] if kind == "return" else internal
            matrix[i : i + h, j : j + h] += b[:, label, None] * a

        # Round k contains all balanced words shorter than k. Bound all
        # omitted lengths by the HMM's unconditional pre-EOS survival sum.
        live = (1 - b[:, eos, None]) * a
        try:
            tail = torch.linalg.solve(torch.eye(h, device=a.device, dtype=a.dtype) - live, a.new_ones(h))
        except RuntimeError as exc:
            raise ConvergenceError("HMM must terminate almost surely") from exc
        if not tail.isfinite().all() or (tail < 1 - 1e-9).any():
            raise ConvergenceError("No finite survival bound")
        w = torch.zeros_like(eye)
        for k in range(1, max_iterations + 1):
            new = eye + internal @ w
            for s in symbols:
                new += calls[s] @ w @ returns[s] @ w
            w = new
            tail = live @ tail
            if tail.max().item() <= tolerance:
                break
        else:
            raise ConvergenceError("Balanced summary did not converge within the iteration limit")
        self.iterations, self.error_bound = k, tail.max().item()
        self.summary = w
        self.pop = {s: w @ r for s, r in returns.items()}
        self.cache = {(): w @ end}

    @property
    def entries_computed(self):
        return len(self.cache) * self.dfa_state_count

    def success_vector(self, state, depth=None):
        q, stack = state
        if stack not in self.cache:
            prefix = stack
            while prefix not in self.cache:
                prefix = prefix[:-1]
            for symbol in stack[len(prefix) :]:
                self.cache[prefix + (symbol,)] = self.pop[symbol] @ self.cache[prefix]
                prefix += (symbol,)
        return self.cache[stack].view(self.dfa_state_count, -1)[self.index[q]]


def build_horizonless(transition, emission, dfa, eos, *, policy, project_monitor=False, **options):
    from ..dfa.stop_policy import should_stop_on_token
    from ..pushdown import NestedAutomaton

    if transition is None or emission is None:
        raise ValueError("Horizonless scoring requires a static HMM")
    if not (policy.stop_on_eos_if_accepting or policy.stop_on_eos or policy.stop_on_accepting_state):
        raise ValueError("Horizonless scoring requires an acceptance or EOS stop condition")
    if project_monitor and not hasattr(dfa, "base_dfa"):
        raise TypeError("Grammar projection requires a bound predicate monitor")
    if isinstance(dfa, NestedAutomaton):
        if policy.stop_on_accepting_state:
            raise ValueError("Nested scoring requires EOS termination")
        return PushdownLookahead(transition, emission, dfa, eos, **options)
    control = dfa.base_dfa if project_monitor else dfa
    return FiniteLookahead(
        transition,
        emission,
        dfa,
        eos,
        project_monitor=project_monitor,
        **options,
        terminal=lambda label, q: should_stop_on_token(
            policy, eos_emitted=label == eos, accepted=control.is_accepting(q)
        ),
    )
