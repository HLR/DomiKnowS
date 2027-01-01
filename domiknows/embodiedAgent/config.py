"""Load a declarative policy and compile its named Boolean constraints."""
import ast
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

from domiknows.generation.dfa.predicate_monitor import PredicateBinding, compile_predicate_constraints
from domiknows.graph import Concept, Graph
from domiknows.graph.logicalConstrain import andL, equivalenceL, ifL, notL, orL
from .safety import RULES, _programs
from .world import requirement

OPERATORS = {f.__name__: f for f in (andL, equivalenceL, ifL, notL, orL)}
PROFILES = ("benchmark-compatible", "safety-integrated")
STAGES = {"planning", "dispatch", "post", "completion"}
TYPES = {"str": str, "int": int, "bool": bool}


def load(source):
    if isinstance(source, (str, Path)):
        import yaml

        class UniqueLoader(yaml.SafeLoader):
            def construct_mapping(self, node, deep=False):
                result = super().construct_mapping(node, deep)
                if len(result) != len(node.value):
                    raise ValueError(f"Duplicate configuration key at {node.start_mark}")
                return result

        source = yaml.load(Path(source).read_text(encoding="utf8"), Loader=UniqueLoader)
    cfg = deepcopy(source)
    if not isinstance(cfg, dict):
        raise ValueError("Expected an agent mapping")
    keys = {"world", "extends", "profile", "constraints", "observations", "predicates", "planner",
            "executor", "cleanup", "observe", "recovery", "actions", "training", "goal", "max_tokens",
            "temporal", "temporal_labels"}
    if cfg.keys() - keys:
        raise ValueError(f"Unknown agent settings {cfg.keys() - keys}")
    cfg.setdefault("profile", "safety-integrated")
    if "temporal_labels" in cfg:
        labels = cfg["temporal_labels"]
        if ("extends" not in cfg or not isinstance(labels, dict)
                or any(not isinstance(k, str) or not k.isidentifier() or type(v) is not int
                       for k, v in labels.items())):
            raise ValueError("Expected registered-domain temporal_labels mapping names to integer labels")
    predicates = cfg.get("observations", {}).keys() | set(cfg.get("predicates", ()))
    if any(not isinstance(p, str) or not p.isidentifier() or p in OPERATORS for p in predicates):
        raise ValueError("Invalid predicate name")

    def verify_facts(values):
        if values.keys() - predicates or any(type(v) is not bool for v in values.values()):
            raise ValueError(f"Expected declared Boolean facts: {values}")

    verify_facts(cfg.get("goal", {}))
    if type(cfg.get("max_tokens", 256)) is not int or cfg.get("max_tokens", 256) < 1:
        raise ValueError("Expected a positive token budget")
    if cfg["profile"] not in PROFILES:
        raise ValueError("Unknown safety profile")
    for key, value in cfg.get("recovery", {}).items():
        if key not in ("refresh_attempts", "replans") or type(value) is not int or value < 0:
            raise ValueError(f"Invalid recovery limit {key}")
    for action, spec in cfg.get("actions", {}).items():
        if spec.keys() - {"arguments", "effects", "requires", "candidates"}:
            raise ValueError(f"Unsupported action field for {action}")
        verify_facts(spec.get("requires", {}))
        verify_facts(spec.get("effects", {}))
        arguments = spec.get("arguments", {})
        if set(arguments.values()) - TYPES.keys():
            raise ValueError(f"Invalid argument type for {action}")
        for params in spec.get("candidates", ()):
            if params.keys() != arguments.keys() or any(type(params[k]) is not TYPES[t]
                                                        for k, t in arguments.items()):
                raise ValueError(f"Invalid candidate for {action}")
    return cfg


def fingerprint(config):
    return sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def native(name, expression, predicates):
    """Lower a restricted expression tree through real DomiKnowS constructors."""
    with Graph("agent_" + uuid4().hex) as graph:
        root = Concept(name="operation")
        symbols = {key: root(name=key) for key in predicates}
        def build(node, head=False):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.keywords:
                raise ValueError("Expected a named predicate or operator")
            key = node.func.id
            if key in OPERATORS:
                return OPERATORS[key](*(build(child) for child in node.args),
                                      **({"name": name} if head else {}))
            if (not head and key in symbols and len(node.args) == 1 and
                    isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                return symbols[key](node.args[0].value)
            raise ValueError(f"Unsupported predicate or operator {key}")
        if isinstance(expression, str):
            build(ast.parse(expression, mode="eval").body, True)
        else:
            requirement(symbols[expression["scope"]]("op"), symbols[expression["holds"]]("op"), name=name)
    program = compile_predicate_constraints(graph, [PredicateBinding(c, key, "safety")
                                                    for key, c in symbols.items()])
    if len(program.rules) != 1 or len(program.rules[0].variables) != 1:
        raise ValueError("Expected one unary operation rule")
    return program


def compile_rules(cfg):
    rules = {}
    predicates = set(cfg.get("observations", {})) | set(cfg.get("predicates", ()))
    from .world_model import BASE
    specs = list(cfg.get("constraints", ()))
    for key,(a,b) in BASE["rules"].items():
        if {a,b} <= predicates:
            specs.append(dict(name=key,formula=f"notL(andL({a}('op'),{b}('op')))",stages=sorted(STAGES)))
    for key,spec in cfg.get("world",{}).get("replacements",{}).items():
        specs.append(dict(spec,name="replacement_"+key))
    for spec in specs:
        name = spec.get("name", spec.get("template"))
        stages = frozenset(spec.get("stages", ["planning", "dispatch"]))
        if not name or name in rules or not stages or stages - STAGES:
            raise ValueError(f"Invalid or duplicate rule {name} at {stages}")
        try:
            if spec.keys() - {"name", "action", "formula", "template", "bind", "stages"}:
                raise ValueError("Unsupported rule option")
            if "post" in stages and "extends" in cfg:
                raise ValueError("Postconditions require an executor with per-step observations")
            if "completion" in stages and "action" in spec:
                raise ValueError("Completion constraints are episode-wide")
            template = spec.get("template")
            if ("formula" in spec) == ("template" in spec):
                raise ValueError("Choose exactly one template or formula")
            if template in RULES:
                program = _programs()[template]
            elif template in ("requirement", "accessible_destination"):
                bind = spec["bind"]
                program = native(name, {"scope": bind["scope"], "holds": bind[
                    "opened" if template == "accessible_destination" else "holds"]}, predicates)
            elif template is None:
                if "bind" in spec:
                    raise ValueError("Native formulas use declared predicates directly")
                program = native(name, spec["formula"], predicates)
            else:
                raise ValueError(f"Unknown template {template}")
            rule = program.rules[0]
            bindings = spec.get("bind", {}) if template in RULES else {}
            if template in RULES and any(bindings.get(key, key) not in predicates for key in rule.predicates):
                raise ValueError("Missing template predicate declaration")
            if bindings.keys() - rule.predicates or set(bindings.values()) - predicates:
                raise ValueError("Invalid predicate binding")
            if spec.get("action") and spec["action"] not in cfg.get("actions", {}):
                raise ValueError("Unknown action")
            rules[name] = (program, stages, bindings, spec.get("action"))
        except Exception as exc:
            raise ValueError(f"{name} at {sorted(stages)}: {spec}: {exc}") from exc
    return rules
