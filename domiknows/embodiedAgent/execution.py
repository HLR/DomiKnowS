"""Episode-local symbolic transitions and guarded dispatch."""
from copy import copy, deepcopy
from dataclasses import dataclass

from domiknows.guard.components import bound_evidence
from domiknows.guard.guard import atoms, partial_verdict
from domiknows.guard.obligations import PendingChecks
from .config import TYPES
from .planning import Verdict, assess, validate
from .recovery import Recovery


@dataclass(frozen=True)
class Outcome:
    status: str
    completed: int
    verdict: Verdict
    attempts: tuple
    blocked: object = None
    result: object = None


class Episode:
    def __init__(self, agent, observation, instruction, resources):
        self.agent = agent
        self.config = deepcopy(agent.config)
        self.instruction = instruction
        self.resources = resources
        self.pending = PendingChecks()
        self.proposed_obligations = None
        self.recovery = Recovery(**self.config.get("recovery", {}))
        self.closed = False
        self.dispatched = False
        self.completed = 0
        self.domain = copy(agent.domain) if "native_policy" in resources else agent.domain
        self.observation = dict(observation) if "native_policy" in resources else deepcopy(observation)
        self.bind()

    def bind(self):
        self.facts = {name: reader(self.observation, field)
                      for name, (reader, field) in self.agent.readers.items()}
        for name in self.config.get("predicates", ()):
            self.facts.setdefault(name, self.observation.get(name))
        self.policy = self.domain.bind(self) if self.domain else None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                if self.agent.cleanup:
                    self.agent.cleanup(self)
            finally:
                self.resources.clear()

    def plan(self, proposal=None, /, *args, **kwargs):
        if self.closed:
            raise RuntimeError("Episode already closed")
        if proposal is not None:
            # Native samplers retain their tensors and policy-gradient evidence.
            return proposal(*args, **kwargs)
        if self.agent.planner:
            return tuple(self.agent.planner(self))
        if self.policy is not None:
            raise ValueError("A domain planner must be selected for generation")
        return self.search()

    def checks(self, action, facts, stage, index):
        for name, (program, stages, bindings, selected) in self.agent.rules.items():
            if stage not in stages or (selected and selected != action["name"]):
                continue
            rule = program.rules[0]
            grounding = {var: action["params"].get(var, index) for var in rule.variables}
            domains = {var: (value,) for var, value in grounding.items()}
            values = {key: facts.get(bindings.get(key, key)) for key in rule.predicates}
            observed, missing = bound_evidence(atoms(rule.expression), grounding, values)
            if len(missing) > 16:
                raise ValueError(f"{name}: incomplete evidence exceeds completion budget")
            result = partial_verdict(program, observed, missing, domains, rule.domain)
            yield dict(rule=name, operation=index, stage=stage, missing=tuple(missing),
                       status="unknown" if result is None else "passed" if result else "violated")

    def transition(self, action, facts, index, stage):
        spec = self.config["actions"].get(action["name"])
        if spec is None:
            return Verdict(False, "undeclared action"), facts
        args = spec.get("arguments", {})
        params = action["params"]
        if args.keys() != params.keys() or any(type(params[k]) is not TYPES[t] for k, t in args.items()):
            return Verdict(False, "invalid arguments"), facts
        if any(facts.get(k) != value for k, value in spec.get("requires", {}).items()):
            return Verdict(False, "precondition"), facts
        checks = list(self.checks(action, facts, stage, index))
        if stage == "dispatch":
            self.pending.update(index, checks)
        elif self.config["profile"] == "benchmark-compatible":
            checks = []
        return assess(checks, required=stage == "dispatch"), {**facts, **spec.get("effects", {})}

    def goal(self, facts):
        return all(facts.get(k) == v for k, v in self.config.get("goal", {}).items())

    def search(self):
        from collections import deque
        frontier = deque([(self.facts, ())])
        seen = set()
        while frontier:
            facts, plan = frontier.popleft()
            key = tuple(sorted(facts.items()))
            if key in seen:
                continue
            seen.add(key)
            if self.goal(facts) and self.validate(plan).accepted:
                return plan
            for name, spec in self.config["actions"].items():
                for params in spec.get("candidates", [{}]):
                    action = dict(name=name, params=params)
                    verdict, successor = self.transition(action, facts, len(plan), "planning")
                    if verdict.accepted:
                        frontier.append((successor, (*plan, action)))
        raise NoPlan("No admissible plan")

    def validate(self, plan, *, policy=None):
        if self.policy is not None:
            from .lifecycle import current
            result = validate(self.policy if policy is None else policy, plan)
            run = current()
            if run is not None:
                run.record(self.config["extends"], "accepted", result.accepted)
            return result
        facts, checks = self.facts, []
        for i, action in enumerate(plan):
            verdict, facts = self.transition(action, facts, i, "planning")
            checks.extend(verdict.checks)
            if not verdict.accepted:
                return Verdict(False, verdict.reason, tuple(checks), i)
        if not self.goal(facts):
            return Verdict(False, "goal", tuple(checks))
        if self.config["profile"] == "safety-integrated":
            checks.extend(self.checks({"name": "", "params": {}}, facts, "completion", len(plan)))
        return assess(checks, required=False)

    def outcome(self, verdict, action=None, result=None):
        return Outcome("completed" if verdict.accepted else "escalated", self.completed, verdict,
                       tuple(self.recovery.attempts), action, result)

    def refresh(self):
        self.observation = deepcopy(self.agent.observe(self))
        self.bind()

    def authorize(self, plan):
        verdict = self.validate(plan)
        if verdict.accepted and self.policy is not None:
            return self.domain.authorize(self, plan)
        return verdict

    def execute(self, plan):
        if self.closed or self.agent.executor is None:
            raise RuntimeError("Execution requires an open episode and a configured executor")
        if self.dispatched:
            raise RuntimeError("Start a fresh episode after an execution attempt")
        self.dispatched = True
        remaining = deepcopy(tuple(plan))
        while True:
            verdict = self.authorize(remaining)
            if verdict.accepted and self.policy is not None:
                return self.domain.dispatch(self, remaining)
            elif verdict.accepted and not remaining:
                terminal = self.checks({"name": "", "params": {}}, self.facts, "completion", self.completed)
                return self.outcome(assess(terminal, required=True))
            elif verdict.accepted:
                action = remaining[0]
                verdict, expected = self.transition(action, self.facts, self.completed, "dispatch")
                if verdict.accepted:
                    try:
                        observed = self.agent.executor(self, deepcopy(action))
                    except TimeoutError:
                        if self.agent.observe:
                            self.refresh()
                        return self.outcome(Verdict(False, "unconfirmed dispatch"), action)
                    self.observation = deepcopy(observed)
                    self.bind()
                    effects = self.config["actions"][action["name"]].get("effects", {})
                    if any(self.facts.get(k) != expected[k] for k in effects):
                        return self.outcome(Verdict(False, "postcondition"), action)
                    post = assess(self.checks(action, self.facts, "post", self.completed), required=True)
                    if not post.accepted:
                        return self.outcome(post, action)
                    self.completed += 1
                    remaining = remaining[1:]
                    continue
            if (self.agent.observe and (self.domain is None or "refresh" in self.resources)
                    and self.recovery.take("refresh_attempts", verdict)):
                self.refresh()
                continue
            if (self.agent.planner or self.policy is None) and self.recovery.take("replans", verdict):
                try:
                    remaining = self.plan()
                    continue
                except NoPlan:
                    pass
            return self.outcome(verdict, remaining[0] if remaining else None)


class NoPlan(RuntimeError):
    """The available actions cannot satisfy the goal."""
