"""Episode-local HMM × DFA × Büchi search and confirmed execution state."""
from dataclasses import dataclass, replace
from heapq import heappop, heappush
from itertools import count
import math

import torch

from .planning import Verdict
from .temporal import TemporalProgram


@dataclass(frozen=True)
class ProductState:
    belief: tuple
    dfa: object
    temporal: object
    round_complete: bool = False
    log_probability: float = 0.0
    steps: int = 0
    domain_state: object = None
    visited: frozenset = frozenset()


class EpisodeProduct:
    """Search never mutates the committed state or bypasses the agent's guards."""

    def __init__(self, episode, program):
        self.episode = episode
        self.program = program
        if not isinstance(program, TemporalProgram):
            raise TypeError("Expected a compiled TemporalProgram")
        self.required = frozenset(program.set_names) if program.generalized else frozenset()
        self.domain = episode.policy is not None
        self.dfa = episode.resources.get("action_dfa")
        self.budget = episode.config.get("max_tokens", 256)
        self.limit = episode.resources.get("product_search_limit", 10000)
        if type(self.limit) is not int or self.limit < 1:
            raise ValueError("Expected a positive product_search_limit")
        self.events = (episode.config.get("temporal_labels", {}) if self.domain else
                       {key: key for key in episode.config["actions"]})
        predicates = set().union(*(p.rules[0].predicates for p in program.guards))
        names = {"did_" + key for key in self.events}
        if self.domain and (predicates - names or not set(self.events.values()) <= set(episode.policy.alphabet)):
            raise ValueError("Whole-plan domains require temporal_labels from the bound policy")
        if not self.domain and (names & episode.facts.keys() or predicates - names - episode.facts.keys()):
            raise ValueError("Unbound or ambiguous temporal predicate")
        hmm = episode.resources.get("hmm")
        self.indices = None
        belief = ()
        if hmm is not None:
            if hasattr(hmm, "production_hmm"):
                with torch.no_grad():
                    hmm = hmm.production_hmm(instruction_tokens=episode.resources.get("instruction_tokens"))
            self.indices = {s: i for i, s in enumerate(hmm.symbols)}
            if not self.domain and episode.resources.get("hmm_labels") is not None:
                mapping = episode.resources["hmm_labels"]
                if set(mapping) != set(self.events) or not set(mapping.values()) <= self.indices.keys():
                    raise ValueError("hmm_labels must map every action name to an HMM symbol")
                self.indices = {name: self.indices[symbol] for name, symbol in mapping.items()}
            if not self.domain and not self.indices.keys() & self.events.keys():
                raise ValueError("No matching action names in HMM. Supply hmm_labels for integer symbols.")
            self.transition = hmm.transition_probs.detach().to(device="cpu", dtype=torch.float64).clone()
            self.emission = hmm.emission_probs.detach().to(device="cpu", dtype=torch.float64).clone()
            belief = tuple(hmm.initial_probs.detach().cpu().tolist())
        self.state = ProductState(belief, self.dfa.start_state if self.dfa is not None else None,
                                  program.automaton.start_state,
                                  domain_state=episode.policy.start_state if self.domain else None)
        self.history = [self.state]
        self.observation_failures = ()
        self.last_plan = ()

    def _progress(self, state, target, active=None):
        if not self.program.generalized:
            return state.visited, state.round_complete or not target.owed
        # A generalized state describes this event only. Keep earlier visits
        # on this branch, counting only rules evaluated by a sensor update.
        hits = self.program.memberships(target)
        if active is not None:
            hits = hits.intersection(active)
        visited = state.visited | hits
        return visited, self.required <= visited

    def observe(self, previous, facts):
        """Progress changed local predicates without consuming an action or HMM emission."""
        self.last_plan = ()
        if self.observation_failures:
            return Verdict(False, "observation violation: " + ", ".join(self.observation_failures))
        changed = {key for key in previous.keys() | facts.keys() if previous.get(key) != facts.get(key)}
        values = {**facts, **{"did_" + name: False for name in self.events}}
        target, failed, active = self.program.observe(self.state.temporal, values, changed)
        if failed:
            self.observation_failures = failed
            return Verdict(False, "observation violation: " + ", ".join(failed))
        if active:
            visited, complete = self._progress(self.state, target, active)
            updated = replace(self.state, temporal=target, visited=visited, round_complete=complete)
            if updated != self.state:
                self.commit((updated,))
        return Verdict(True)

    def advance(self, state, symbol, facts, domain_state=None):
        if self.observation_failures:
            return None, "observation violation: " + ", ".join(self.observation_failures)
        if state.steps >= self.budget:
            return None, "temporal token budget"
        dfa = state.dfa
        if self.dfa is not None:
            dfa = self.dfa.step(dfa, symbol)
            if dfa is None or dfa in getattr(self.dfa, "dead_states", ()):
                return None, "action DFA"
        values = {**facts, **{"did_" + name: symbol == value for name, value in self.events.items()}}
        try:
            temporal = self.program.step(state.temporal, values)
        except ValueError as exc:
            return None, str(exc)
        if temporal is None:
            return None, "temporal violation"
        belief, score = state.belief, state.log_probability
        if self.indices is not None:
            if symbol not in self.indices:
                return None, "unknown HMM symbol"
            weighted = self.emission[:, self.indices[symbol]] * self.emission.new_tensor(belief)
            probability = weighted.sum().item()
            if not probability > 0:
                return None, "zero HMM support"
            belief = tuple(((weighted / probability) @ self.transition).tolist())
            score += math.log(probability)
        visited, complete = self._progress(state, temporal)
        return ProductState(belief, dfa, temporal, complete, score, state.steps + 1,
                            domain_state, visited), None

    def finish(self, state):
        if self.observation_failures:
            return Verdict(False, "observation violation: " + ", ".join(self.observation_failures))
        if self.dfa is not None and not self.dfa.is_accepting(state.dfa):
            return Verdict(False, "incomplete action DFA")
        if state.temporal.pending:
            return Verdict(False, "pending: " + ", ".join(sorted(state.temporal.pending)))
        if self.required - state.visited:
            return Verdict(False, "unvisited acceptance sets: " + ", ".join(sorted(self.required - state.visited)))
        if not self.program.generalized and self.program.recurring and not state.round_complete:
            return Verdict(False, "recurrence round incomplete")
        return Verdict(True)

    def replay(self, plan):
        """Check a speculative suffix against projected post-action evidence."""
        state, facts = self.state, self.episode.facts
        domain = self.episode.policy.start_state if self.domain else None
        trace = []
        for i, action in enumerate(plan):
            symbol = action if self.domain else action["name"]
            if self.domain:
                domain = self.episode.policy.step(domain, symbol)
                if domain is None:
                    return Verdict(False, "domain", index=i), ()
            else:
                spec = self.episode.config["actions"][symbol]
                facts = {**facts, **spec.get("effects", {})}
            state, reason = self.advance(state, symbol, facts, domain)
            if state is None:
                return Verdict(False, reason, index=i), ()
            trace.append(state)
        return self.finish(state), tuple(trace)

    def commit(self, trace):
        if trace:
            self.history.extend(trace)
            self.state = trace[-1]

    def candidates(self, domain_state, facts, index):
        ep = self.episode
        if self.domain:
            for label in sorted(ep.policy.allowed_tokens(domain_state)):
                successor = ep.policy.step(domain_state, label)
                if successor is not None:
                    yield label, label, successor, facts
        else:
            for name, spec in ep.config["actions"].items():
                for params in spec.get("candidates", [{}]):
                    action = dict(name=name, params=params)
                    verdict, successor = ep.transition(action, facts, index, "planning")
                    if verdict.accepted:
                        yield action, name, None, successor

    def search(self):
        """Best-first search by full HMM prefix probability, with stable tie breaking."""
        from .execution import NoPlan
        ep = self.episode
        start = ep.policy.start_state if self.domain else None
        serial = count()
        queue = [(0., next(serial), self.state, start, ep.facts, (), ())]
        self.last_plan = ()
        reason = "no jointly feasible continuation"
        while queue:
            _, _, state, domain, facts, plan, trace = heappop(queue)
            terminal = ep.policy.is_accepting(domain) if self.domain else ep.goal(facts)
            if terminal and self.finish(state).accepted and ep.validate(plan).accepted:
                self.last_plan = trace
                return plan
            if state.steps >= self.budget:
                continue
            for action, symbol, successor, projected in self.candidates(domain, facts, len(plan)):
                child, failure = self.advance(state, symbol, projected, successor)
                if child is None:
                    reason = failure
                    continue
                order = next(serial)
                if order > self.limit:
                    raise NoPlan("Temporal product search limit exceeded")
                heappush(queue, (-child.log_probability, order, child, successor, projected,
                                 (*plan, action), (*trace, child)))
        raise NoPlan(f"No admissible temporal plan: {reason}")
