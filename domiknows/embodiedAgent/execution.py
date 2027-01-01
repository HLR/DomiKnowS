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
        self.product = None
        self.bind()
        configured = getattr(agent, "temporal", None)
        program = resources.get("temporal_program", configured)
        if configured is not None and program is not configured:
            raise ValueError("An episode cannot override configured temporal rules")
        if program is not None:
            from .product import EpisodeProduct
            self.product = EpisodeProduct(self, program)

    def bind(self):
        self.facts = {name: reader(self.observation, field)
                      for name, (reader, field) in self.agent.readers.items()}
        for name in self.config.get("predicates", ()):
            self.facts.setdefault(name, self.observation.get(name))
        scene = self.resources.get("scene")
        if scene is None and not self.domain:
            scene = self.observation.get("scene")
        self.inferred = (self.agent.world.bind(scene if scene is not None else {})
                         if scene is not None or self.agent.world.has_axioms else {})
        self.conflicts = set()
        for key,value in self.inferred.items():
            if value is not None:
                if self.facts.get(key) is None:
                    self.facts[key] = value
                elif self.facts[key] != value:
                    self.conflicts.add(key)
                    self.facts[key] = None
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
        if self.product is not None:
            if proposal is not None or args or kwargs:
                raise ValueError("Use validate() for external temporal plans")
            return self.product.search()
        if proposal is not None:
            # Native samplers retain their tensors and policy-gradient evidence.
            return proposal(*args, **kwargs)
        if self.agent.planner:
            return tuple(self.agent.planner(self))
        if self.policy is not None:
            raise ValueError("A domain planner must be selected for generation")
        return self.search()

    def checks(self, action, facts, stage, index):
        return self.agent.world.filter(self._checks(action,facts,stage,index),stage,
                stage!="planning" or self.config["profile"]!="benchmark-compatible")

    def _checks(self,action,facts,stage,index):
        for name, (program, stages, bindings, selected) in self.agent.rules.items():
            if stage not in stages or (selected and selected != action["name"]):
                continue
            rule = program.rules[0]
            grounding = {var: action["params"].get(var, index) for var in rule.variables}
            domains = {var: (value,) for var, value in grounding.items()}
            values = {key: facts.get(bindings.get(key, key)) for key in rule.predicates}
            if any(bindings.get(key,key) in self.conflicts for key in rule.predicates):
                yield dict(rule=name,operation=index,stage=stage,status="conflict")
                continue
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
        if self.product is not None:
            plan = tuple(plan)
        if self.policy is None:
            result = self._validate_local(plan)
        else:
            result = validate(self.policy if policy is None else policy, plan)
        if self.product is not None and result.accepted:
            temporal, _ = self.product.replay(plan)
            result = Verdict(temporal.accepted, temporal.reason, result.checks, temporal.index)
        if self.policy is not None:
            from .lifecycle import current
            run = current()
            if run is not None:
                run.record(self.config["extends"], "accepted", result.accepted)
        return result

    def _validate_local(self, plan):
        facts, checks = self.facts, []
        for i, action in enumerate(plan):
            verdict, facts = self.transition(action, facts, i, "planning")
            checks.extend(verdict.checks)
            if not verdict.accepted:
                return Verdict(False, verdict.reason, tuple(checks), i)
        if not self.goal(facts):
            return Verdict(False, "goal", tuple(checks))
        if self.config["profile"] == "safety-integrated" or any(k.endswith("@completion") and v for k,(v,_) in self.agent.world.effective.items()):
            checks.extend(self.checks({"name": "", "params": {}}, facts, "completion", len(plan)))
        return assess(checks, required=False)

    def outcome(self, verdict, action=None, result=None):
        return Outcome("completed" if verdict.accepted else "escalated", self.completed, verdict,
                       tuple(self.recovery.attempts), action, result)

    def refresh(self):
        return self.update_observation(self.agent.observe(self))

    def update_observation(self, observation):
        """Apply an external observation between actions of an open episode."""
        if self.closed:
            raise RuntimeError("Episode already closed")
        previous = self.facts
        self.observation = deepcopy(observation)
        self.bind()
        if self.product is not None and not self.product.domain:
            return self.product.observe(previous, self.facts)
        return Verdict(True)

    def authorize(self, plan):
        verdict = self.validate(plan)
        if verdict.accepted and self.policy is not None:
            return self.domain.authorize(self, plan)
        return verdict

    def execute(self, plan):
        return self._execute(plan, single=False)

    def step(self, plan=None):
        """Dispatch one guarded action from a complete continuation, then yield.

        A later step replans from confirmed evidence. Whole-plan adapters own
        their dispatch boundary and cannot be split into individual tokens.
        """
        if self.policy is not None or self.product is None:
            raise ValueError("step requires a local temporal product with per-action observations")
        return self._execute(plan, single=True)

    def _execute(self, plan, *, single):
        if self.closed or self.agent.executor is None:
            raise RuntimeError("Execution requires an open episode and a configured executor")
        if self.dispatched:
            raise RuntimeError("Start a fresh episode after an execution attempt")
        if single and plan is None:
            plan = self.plan()
        self.dispatched = True
        remaining = deepcopy(tuple(plan))
        while True:
            verdict = self.authorize(remaining)
            if verdict.accepted and self.policy is not None:
                trace = self.product.replay(remaining)[1] if self.product is not None else ()
                outcome = self.domain.dispatch(self, remaining)
                if self.product is not None and outcome.status == "completed":
                    self.product.commit(trace)
                return outcome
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
                    if self.product is not None:
                        state, reason = self.product.advance(self.product.state, action["name"], self.facts)
                        if state is None:
                            return self.outcome(Verdict(False, reason), action)
                        self.product.commit((state,))
                    self.completed += 1
                    remaining = remaining[1:]
                    if single:
                        # Yield even if the projected suffix no longer works.
                        # Only a confirmed edge permits another dispatch.
                        self.product.last_plan = ()
                        if not self.validate(()).accepted:
                            self.dispatched = False
                            return Outcome("advanced", self.completed, Verdict(True),
                                           tuple(self.recovery.attempts))
                        remaining = ()
                    continue
            response = next((c.get("response") for c in verdict.checks if c["rule"]==verdict.reason),None)
            if response=="block":
                return self.outcome(verdict,remaining[0] if remaining else None)
            if (response!="replan" and self.agent.observe and (self.domain is None or "refresh" in self.resources)
                    and self.recovery.take("refresh_attempts", verdict)):
                self.refresh()
                continue
            if (self.product is not None or self.agent.planner or self.policy is None) and self.recovery.take("replans", verdict):
                try:
                    remaining = self.plan()
                    continue
                except NoPlan:
                    pass
            return self.outcome(verdict, remaining[0] if remaining else None)


class NoPlan(RuntimeError):
    """The available actions cannot satisfy the goal."""
