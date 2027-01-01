"""Per-agent graph composition. Never mutate the shared vocabulary or a profile."""

import json
from copy import deepcopy
from pathlib import Path

BASE = json.loads(Path(__file__).with_name("world.json").read_text(encoding="utf8"))
STAGES = ("planning", "dispatch", "post", "completion")
RESPONSES = ("block", "warn", "refresh", "replan", "infer")


def setting(values, rule, stage):
    return values.get(f"{rule}@{stage}", values.get(rule))


def resolve(world):
    profiles = world.get("profiles", {})
    use = world.get("use", [])
    strategy = world.get("strategy", "manual")
    overrides = world.get("overrides", {})
    if strategy not in ("manual", "priority", "strict") or not isinstance(use, list):
        raise ValueError("Invalid profile strategy or selection")
    if set(use) - profiles.keys():
        raise ValueError("Unknown safety profile collection")
    for group in [overrides, *profiles.values()]:
        for key, value in group.items():
            if type(value) is not bool or (
                "@" in key and key.rsplit("@", 1)[1] not in STAGES
            ):
                raise ValueError(f"Invalid rule setting {key}")
    effective = {}
    for rule in {
        key.split("@")[0] for group in [overrides, *profiles.values()] for key in group
    }:
        for stage in STAGES:
            choices = [(p, setting(profiles[p], rule, stage)) for p in use]
            choices = [(p, v) for p, v in choices if v is not None]
            value = setting(overrides, rule, stage)
            key = f"{rule}@{stage}"
            if value is not None:
                effective[key] = (value, "agent")
            elif choices:
                if strategy == "manual" and len({v for _, v in choices}) > 1:
                    raise ValueError(f"Profile conflict for {key}: {choices}")
                name, value = (
                    max(choices, key=lambda p: p[1])
                    if strategy == "strict"
                    else choices[0]
                )
                effective[key] = (value, name)
    return effective


def vocabulary(world):
    if not isinstance(world, dict) or world.keys() - {
        "classes",
        "relations",
        "axioms",
        "profiles",
        "use",
        "strategy",
        "overrides",
        "evidence",
        "bindings",
        "replacements",
        "imports",
    }:
        raise ValueError("Unknown world settings")
    vocab = deepcopy(BASE)
    for field in ("classes", "relations", "axioms"):
        for key, value in world.get(field, {}).items():
            if key in vocab[field] or not isinstance(key, str) or not key:
                raise ValueError(f"Duplicate or empty {field} identifier {key}")
            vocab[field][key] = value
    for name in vocab["classes"]:
        seen = set()
        parent = name
        while parent is not None:
            if parent in seen or parent not in vocab["classes"]:
                raise ValueError(f"Cyclic or unresolved class {parent}")
            seen.add(parent)
            parent = vocab["classes"][parent]
    for key, pair in vocab["relations"].items():
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or set(pair) - vocab["classes"].keys()
        ):
            raise ValueError(f"Invalid relation signature {key}")
    for key, value in world.get("evidence", {}).items():
        if value not in RESPONSES or (
            "@" in key and key.rsplit("@", 1)[1] not in STAGES
        ):
            raise ValueError(f"Invalid evidence policy {key}")
    return vocab


class World:
    def __init__(self, cfg):
        self.settings = cfg.get("world", {})
        self.vocab = vocabulary(self.settings)
        self.effective = resolve(self.settings)
        self.replaced = set(self.settings.get("replacements", {}))
        self.plan_override = any(
            v for k, (v, _) in self.effective.items() if k.endswith("@planning")
        )
        self.has_axioms = bool(
            self.settings.get("axioms") or self.settings.get("bindings")
        )
        for key in self.vocab["axioms"]:
            for group in [
                self.settings.get("overrides", {}),
                *self.settings.get("profiles", {}).values(),
            ]:
                if any(f"{key}@{stage}" in group for stage in STAGES):
                    raise ValueError(f"Ontology axiom {key} applies to the whole scene")
        if any(self.settings.get("imports", {}).values()):
            raise ValueError(
                "Ontology contains unsupported axioms. Review the import before running."
            )
        self.predicates = set(cfg.get("observations", {})) | set(
            cfg.get("predicates", ())
        )
        for key, query in self.settings.get("bindings", {}).items():
            if (
                key not in self.predicates
                or not isinstance(query, list)
                or len(query) not in (2, 3)
                or not all(isinstance(part, str) and part for part in query)
                or query[1]
                not in self.vocab["classes" if len(query) == 2 else "relations"]
            ):
                raise ValueError(f"Invalid scene binding {key}")

    def graph(self):
        """Construct an independent DomiKnowS graph with stable external identifiers."""
        from uuid import uuid4

        from domiknows.graph import Concept, Graph
        from domiknows.solver.constraint_induction.specs import Vocabulary

        terms = {}
        parents = self.vocab["classes"]

        def depth(key):
            return 0 if parents[key] is None else 1 + depth(parents[key])

        with Graph("world_" + uuid4().hex) as graph:
            for key in [*parents, *self.vocab["relations"]]:
                if key in terms:
                    raise ValueError(f"Ambiguous class/relation {key}")
                terms[key] = Concept(
                    name=key if key.isidentifier() else "iri_" + key.encode().hex()
                )
            # Concept.relation_type follows an existing is_a edge on its destination.
            # Bind roles first, then add leaf edges before the parents have outgoing edges.
            for i, (name, (source, target)) in enumerate(
                self.vocab["relations"].items()
            ):
                terms[name].has_a(
                    **{f"source_{i}": terms[source], f"target_{i}": terms[target]}
                )
            for key in sorted(parents, key=depth, reverse=True):
                if parents[key] is not None:
                    terms[key].is_a(terms[parents[key]])
        return graph, terms, Vocabulary(terms.values())

    def enabled(self, rule, stage, default=True):
        return (
            rule not in self.replaced
            and self.effective.get(f"{rule}@{stage}", (default, None))[0]
        )

    def response(self, rule, stage):
        policies = self.settings.get("evidence", {})
        return setting(policies, rule, stage) or setting(policies, "*", stage)

    def filter(self, checks, stage, default=True):
        for check in checks:
            name = check["rule"]
            if not self.enabled(name, stage, default):
                continue
            policy = self.response(name, stage)
            key = f"{name}@{stage}"
            if key in self.effective:
                check = dict(check, source=self.effective[key][1])
            if check["status"] in ("unknown", "conflict") and policy:
                check = dict(check, response=policy)
            yield check

    def scene(self, scene):
        from .reasoning import reason

        classes = self.vocab["classes"]
        relations = self.vocab["relations"]
        axioms = [["sub", k, v] for k, v in classes.items() if v]
        for k, (domain, target) in relations.items():
            axioms.extend([["domain", k, domain], ["range", k, target]])
        for name, axiom in self.vocab["axioms"].items():
            if self.enabled(name, "planning"):
                axioms.append(axiom)
        if not isinstance(scene, dict) or scene.keys() - {
            "objects",
            "relations",
            "distinct",
        }:
            raise ValueError("Invalid scene fields")
        objects = scene.get("objects", {})
        if (
            not isinstance(objects, dict)
            or not isinstance(scene.get("relations", []), list)
            or type(scene.get("distinct", False)) is not bool
        ):
            raise ValueError("Invalid scene objects, relations or distinct flag")
        for name, kind in objects.items():
            if not isinstance(name, str) or not name or kind not in classes:
                raise ValueError(f"Unknown scene type {kind}")
            axioms.append(["type", name, kind])
        for row in scene.get("relations", []):
            if (
                not isinstance(row, list)
                or len(row) != 3
                or not all(isinstance(v, str) for v in row)
            ):
                raise ValueError("Expected a subject, relation and object")
            a, p, b = row
            if a not in objects or b not in objects or p not in relations:
                raise ValueError(f"Unknown scene reference in {a} {p} {b}")
            axioms.append(["fact", a, p, b])
        if scene.get("distinct") and len(objects) > 1:
            axioms.append(["different", *objects])
        queries = []
        for q in self.settings.get("bindings", {}).values():
            # Failure to entail a fact is not evidence for its negation.
            if len(q) == 2:
                queries.extend([["type", *q], ["type", q[0], ["not", q[1]]]])
            else:
                queries.extend([["fact", *q], ["negative", *q]])
        result = reason(axioms, queries)
        if result["status"] != "consistent":
            raise ValueError(
                f"Scene reasoning {result['status']}: {result.get('reason', '')}"
            )
        return result

    def bind(self, scene):
        result = self.scene(scene)
        answers = result["answers"]
        return {
            key: True if yes else False if no else None
            for key, yes, no in zip(
                self.settings.get("bindings", {}),
                answers[::2],
                answers[1::2],
                strict=True,
            )
        }
