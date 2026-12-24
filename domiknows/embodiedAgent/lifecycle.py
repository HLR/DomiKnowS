"""Run-local coordination for standalone and shared-model benchmark programs."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
import tempfile

_current = ContextVar("embodied_run", default=None)
_observer = ContextVar("embodied_observer", default=None)


@contextmanager
def observe_events(callback):
    """Subscribe to native lifecycle events in this context, including nested runs."""
    token = _observer.set(callback)
    try:
        yield
    finally:
        _observer.reset(token)


def _notify(kind, **fields):
    callback = _observer.get()
    if callback is not None:
        callback(kind, **fields)


def report_prediction(domain, **fields):
    """Expose native outputs without requiring an active Studio process."""
    _notify("prediction", domain=domain, **fields)


def current():
    return _current.get()


@dataclass
class Stage:
    name: str
    operation: object
    domains: tuple
    model: object = None


class Run:
    """One run can share a model across agents without sharing their episode state."""
    def __init__(self, agents):
        self.agents = dict(agents)
        if not self.agents:
            raise ValueError("A run requires at least one agent")
        self.history = []
        self.active = None
        self.metrics = {}

    @contextmanager
    def scope(self):
        token = _current.set(self)
        try:
            yield self
        finally:
            _current.reset(token)

    def perform(self, name, operation, *, domains=None, model=None):
        domains = tuple(domains or self.agents)
        agent = self.agents[domains[0]]
        stage = Stage(name, operation, domains, model)
        previous = self.active
        self.active = name
        try:
            _notify("stage", stage=name, domains=domains, status="started")
            if name == "evaluation":
                result = agent.evaluate(stage)
            else:
                result = agent.train(stage)
            self.history.append({"stage": name, "domains": domains})
            _notify("stage", stage=name, domains=domains, status="completed")
            return result
        finally:
            self.active = previous

    def record(self, domain, event, value):
        key = f"{domain}.{event}"
        counts = self.metrics.setdefault(key, {"observed": 0, "positive": 0})
        counts["observed"] += 1
        counts["positive"] += int(bool(value))
        if _observer.get() is not None:
            _notify("metric", stage=self.active, domain=domain, metric=event,
                    **{key: float(value) if isinstance(value, (int, float)) else bool(value)},
                    observed=counts["observed"], positive=counts["positive"])

    def metadata(self):
        return {"agents": {key: agent.manifest for key, agent in self.agents.items()},
                "stage": self.active, "completed": list(self.history), "metrics": self.metrics}


def stage(name, *domains, models=None):
    """Adapt native program methods without changing their public signatures."""
    def decorate(fn):
        @wraps(fn)
        def execute(*args, **kwargs):
            run = current()
            if run is None or (run.active == name and name != "evaluation"):
                return fn(*args, **kwargs)
            targets = tuple(d for d in domains if d in run.agents) or tuple(run.agents)
            from inspect import signature
            first = args[0] if args else kwargs.get(next(iter(signature(fn).parameters), ""))
            model = models(first, kwargs) if models is not None else first
            return run.perform(name, lambda: fn(*args, **kwargs), domains=targets, model=model)
        return execute
    return decorate


def save_checkpoint(payload, path):
    """Atomic replacement, keeping the native checkpoint schema and extension fields."""
    import torch
    path = Path(path)
    run = current()
    if run is not None and isinstance(payload, dict):
        payload = {**payload, "embodied_agent": run.metadata()}
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
        _notify("native_checkpoint", path=str(path.resolve()))
    finally:
        temporary.unlink(missing_ok=True)
    return path


def load_checkpoint(path, *, map_location="cpu", weights_only=True, **kwargs):
    import torch
    payload = torch.load(path, map_location=map_location, weights_only=weights_only, **kwargs)
    run = current()
    if run and isinstance(payload, dict):
        saved = payload.get("embodied_agent", {}).get("agents", {})
        for domain, agent in run.agents.items():
            previous = saved.get(domain)
            if previous and previous["profile"] == "safety-integrated" and agent.config["profile"] != previous["profile"]:
                raise ValueError(f"Cannot resume {domain} with a weaker safety profile")
    return payload


def resume_position(payload, rounds_per_epoch, *, stage, option, unpack):
    """The last round still needs the epoch's evaluation and durable checkpoint."""
    if payload.get("stage") != stage:
        return 0, 0, None, None
    if "next_round" not in payload:
        return int(payload["epoch"]) + 1, 0, None, None
    next_round = int(payload["next_round"])
    if not 0 <= next_round <= int(rounds_per_epoch):
        raise ValueError(f"checkpoint round exceeds {option}, resume with the original setting")
    metrics = payload.get("metrics", {})
    completed, count = unpack(metrics)
    if count != next_round:
        raise ValueError(f"{stage} progress checkpoint has inconsistent round metrics")
    return int(payload["epoch"]), next_round, completed, metrics.get("prior_best")
