"""Factory and lifecycle entry point."""
from .config import compile_rules, fingerprint, load
from .execution import Episode
from .registry import default_registry
from .training import stages, train
from .evaluation import evaluate
from .replay import compare


class EmbodiedAgent:
    @classmethod
    def from_config(cls, source, *, registry=None):
        cfg = load(source)
        registry = registry or default_registry()
        if "extends" in cfg:
            factory = registry.resolve("domain", cfg["extends"])
            domain = factory(cfg)
        else:
            domain = None
            if not cfg.get("actions"):
                raise ValueError("Declare actions or select a registered domain")
        return cls(cfg, registry, domain)

    def __init__(self, cfg, registry, domain):
        self.domain = domain
        if domain is None and not cfg.get("planner") and any(
                spec.get("arguments") and not spec.get("candidates") for spec in cfg["actions"].values()):
            raise ValueError("An argument-bearing action needs candidates or a planner")
        self.config = cfg
        self.readers = {name: (registry.resolve("protocol", spec["protocol"]), spec["field"])
                        for name, spec in cfg.get("observations", {}).items()}
        from .world_model import World
        self.world = World(cfg)
        self.rules = compile_rules(cfg)
        self.temporal = None
        if "temporal" in cfg:
            from .temporal import compile_temporal_constraints
            facts = set(self.readers) | set(cfg.get("predicates", ()))
            events = {"did_" + key for key in cfg.get("temporal_labels" if domain else "actions", {})}
            if events & facts:
                raise ValueError("Temporal action and observation names overlap")
            self.temporal = compile_temporal_constraints(cfg["temporal"], facts | events)
        self.stages = stages(cfg.get("training", {}))
        for stage in self.stages:
            if (stage.keys() - {"name", "epochs", "lr"} or type(stage.get("epochs", 1)) is not int
                    or stage.get("epochs", 1) < 1 or type(stage.get("lr", 1)) not in (int, float)
                    or not 0 < stage.get("lr", 1) < float("inf")):
                raise ValueError(f"Invalid stage settings {stage}")
            if stage["name"] not in ("supervised", "dfa_loss", "reinforcement"):
                raise ValueError(f"Unsupported training stage {stage}")
        for key in ("planner", "observe", "executor", "cleanup"):
            setattr(self, key, registry.resolve(key, cfg[key]) if key in cfg else None)
        self.manifest = dict(sha256=fingerprint(cfg), profile=cfg["profile"], rules=sorted(self.rules),
                             domain=cfg.get("extends", "local"))
        if self.temporal is not None:
            self.manifest["temporal"] = sorted(cfg["temporal"])
        if cfg.get("world"):
            self.manifest["world"] = fingerprint(self.world.vocab)
            self.manifest["settings"] = self.world.effective
        if hasattr(domain, "manifest"):
            self.manifest["knowledge"] = domain.manifest(cfg["profile"])
        if hasattr(domain, "safety_catalogue"):
            self.manifest["safety_catalogue"] = list(domain.safety_catalogue)

    def episode(self, observation, instruction="", **resources):
        return Episode(self, observation, instruction, resources)

    def replay(self, observation, plan, instruction="", **resources):
        with self.episode(observation, instruction, **resources) as episode:
            if episode.policy is not None:
                plan = tuple(plan)
                result = compare(episode.policy, plan)
                if episode.product is not None:
                    result["selected"] = episode.validate(plan)
                return result
            return episode.validate(plan)

    train = train
    evaluate = staticmethod(evaluate)
