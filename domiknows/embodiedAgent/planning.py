"""Common safety intersection for bound, immutable domain DFAs."""
from dataclasses import dataclass

from domiknows.generation.dfa.productive import BoundedReachability


@dataclass(frozen=True)
class Verdict:
    accepted: bool
    reason: str = "accepted"
    checks: tuple = ()
    index: int | None = None


def assess(checks, *, required):
    checks = tuple(checks)
    if any(c["status"] not in ("passed", "unknown", "violated", "conflict") for c in checks):
        raise ValueError("Unrecognized guard verdict")
    for check in checks:
        if check["status"]=="violated":
            return Verdict(False,check["rule"],checks)
    for check in checks:
        if check["status"] in ("unknown","conflict"):
            response=check.get("response")
            if response!="warn" and (required or response or check["status"]=="conflict"):
                return Verdict(False,check["rule"],checks)
    return Verdict(True, checks=checks)


class SafetyDFA:
    """Track a prefix separately from the benchmark state for history-dependent guards."""
    def __init__(self, base, audit):
        self.base_dfa = base
        self.start_state = (base.start_state, ())
        self.alphabet = base.alphabet
        self.audit = audit
        self._reachability = BoundedReachability(
            self.step, self.is_accepting, lambda state: base.allowed_tokens(state[0]))
        guide = getattr(base, "decision_guide", None)
        if guide is not None:
            # Search verifies every suggested edge through this wrapper, including
            # its history-dependent safety checks. Never reuse a base verdict.
            if hasattr(guide, "witness"):
                self._reachability.witness_proposal = lambda state, budget: guide.witness(state[0], budget)
            self.decision_guide = guide

    def transition(self, state, symbol):
        prior, history = state
        successor = self.base_dfa.step(prior, symbol)
        if successor is None:
            return None, Verdict(False, "domain", index=len(history))
        prefix = (*history, int(symbol))
        checks = self.audit(prefix, prior, successor, self.base_dfa.is_accepting(successor))
        decision = assess(checks, required=False)
        return ((successor, prefix) if decision.accepted else None), decision

    def step(self, state, symbol):
        return None if state is None else self.transition(state, symbol)[0]

    def allowed_tokens(self, state, remaining_steps=None):
        return self._reachability.allowed_tokens(state, remaining_steps)

    def can_reach_accepting(self, state, max_steps=None):
        return self._reachability.can_reach_accepting(state, max_steps)

    def is_accepting(self, state):
        return state is not None and self.base_dfa.is_accepting(state[0])

    def accepts(self, labels):
        return validate(self, labels).accepted


def bind_profile(policy, context):
    get = getattr(context, "get", lambda key, default=None: getattr(context, key, default))
    profile = get("safety_profile", "benchmark-compatible")
    if isinstance(policy, SafetyDFA):
        if profile == "safety-integrated" and policy.audit is get("safety_audit"):
            return policy
        raise ValueError("A bound safety policy cannot change its episode or profile")
    if profile == "benchmark-compatible":
        return policy
    audit = get("safety_audit")
    if profile != "safety-integrated" or not callable(audit):
        raise ValueError(f"{profile} requires a bound safety audit")
    return SafetyDFA(policy, audit)


def validate(policy, labels):
    state = policy.start_state
    checks = []
    for index, label in enumerate(labels):
        if isinstance(policy, SafetyDFA):
            state, verdict = policy.transition(state, label)
            checks.extend(verdict.checks)
            if state is None:
                return Verdict(False, verdict.reason, tuple(checks), index)
        else:
            state = policy.step(state, label)
            if state is None:
                return Verdict(False, "domain", index=index)
    ok = policy.is_accepting(state)
    return Verdict(ok, "accepted" if ok else "incomplete", tuple(checks))


def episode_for(policy):
    """Preserve outer productivity and task filters while locating the owner."""
    seen = set()
    while policy is not None and id(policy) not in seen:
        seen.add(id(policy))
        episode = getattr(policy, "episode", None)
        if episode is not None:
            return episode
        policy = getattr(policy, "base_dfa", None)


def propose(policy, sampler, /, *args, **kwargs):
    episode = episode_for(policy)
    if episode is None:
        return sampler(*args, **kwargs)
    return episode.plan(sampler, *args, **kwargs)


def accepts(policy, labels):
    episode = episode_for(policy)
    if episode is None:
        return policy.accepts(labels)
    return episode.validate(labels, policy=policy).accepted
