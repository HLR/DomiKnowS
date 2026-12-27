"""Reference-independent SimpleTL evaluation for EAI decoding and scoring."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
import json
from pathlib import Path
import re

from domiknows.embodiedAgent.obligations import every, some, witness_index
from .reward import (
    _ActionEvent, _And, _Atom, _Not, _Or, _Quantifier, _Then,
    _canonical_predicate, _contains_then, _entity_parts, _is_action_atom,
    _is_type_atom, _is_variable, _normalize_name, _parse_tl_goal,
    _tokens_for_sequence, _using_world_bundle, _walk_atoms,
)
from .utils.constraint_compiler import (
    EAIExecutor, observed_arguments, observed_entity_allowed, valid_placement_arguments,
)
from .utils.effect_runtime import pour_source
from .utils.goal_constraints import evaluate_goal_operator
from .utils.world_domain import ACTION_SPECS


def _problem_sections(text):
    stack = [[]]
    for token in re.findall(r"\(|\)|[^()\s]+", re.sub(r";[^\n]*", "", text)):
        if token == "(":
            child = []
            stack[-1].append(child)
            stack.append(child)
        elif token == ")":
            if len(stack) == 1:
                raise ValueError("unexpected close parenthesis in EAI transition model")
            stack.pop()
        else:
            stack[-1].append(token.lower())
    if len(stack) != 1 or len(stack[0]) != 1:
        raise ValueError("invalid EAI transition model")
    problem = stack[0][0]
    if not isinstance(problem, list) or not problem or problem[0] != "define":
        raise ValueError("EAI transition model must be a PDDL problem")
    sections = {part[0]: part[1:] for part in problem[1:] if isinstance(part, list) and part}
    if any(key not in sections for key in (":domain", ":objects", ":init")):
        raise ValueError("EAI transition model requires :domain, :objects, and :init")
    return sections


def _object_types(declarations):
    types = {}
    pending = []
    tokens = iter(declarations)
    for token in tokens:
        if token == "-":
            kind = _normalize_name(next(tokens, ""))
            if not kind or not pending:
                raise ValueError("invalid typed object declaration")
            types.update(dict.fromkeys(pending, kind))
            pending.clear()
        else:
            pending.append(_normalize_name(token))
    types.update(dict.fromkeys(pending, "object"))
    return types


def _category(name):
    normalized = _normalize_name(name)
    wordnet_base = re.sub(r"_n_\d+(?:_\d+)?$", "", normalized)
    return _entity_parts(normalized)[0] if wordnet_base == normalized else wordnet_base


def _observed_facts(expressions, aliases):
    positive, negative = set(), set()
    for expression in expressions:
        if not isinstance(expression, list) or not expression:
            raise ValueError("invalid EAI :init fact")
        if expression[0] == "not":
            relation, *arguments = expression[1]
            destination = negative
        else:
            relation, *arguments = expression
            destination = positive
        if relation in {"=", "increase", "decrease"}:
            continue  # numeric fluents are outside the action transition model
        names = tuple(aliases.get(_normalize_name(name), _normalize_name(name)) for name in arguments)
        destination.add((_canonical_predicate(relation), *names))
    return frozenset(positive), frozenset(negative)


def _behavior_graph_facts(graph):
    """Read an initial GraphState.get_state_dict() snapshot, never a result graph."""
    facts = []
    nodes = graph["nodes"]
    for raw, node in nodes.items():
        name = _normalize_name(raw)
        if "_part_" in name:
            continue  # Parts become addressable only when the parent is sliced.
        states = set(node["states"])
        for prop in node["properties"]:
            if prop in {"open", "dusty", "stained", "frozen", "cooked", "sliced", "soaked", "toggledon"}:
                fact = [prop, name]
                facts.append(fact if prop in states else ["not", fact])
    for edge in graph["edges"]:
        src, dst = edge["from_name"], edge["to_name"]
        if src not in nodes or dst not in nodes:
            raise ValueError("BEHAVIOR edge refers to an unknown scene object")
        if "_part_" not in src and "_part_" not in dst:
            facts.append([edge["relation"], src, dst])
    return facts


@lru_cache(maxsize=1)
def _scene_observations():
    path = Path(__file__).parent / "scenes" / "initial.jsonl"
    with path.open(encoding="utf8") as records:
        return dict(json.loads(line) for line in records)


@lru_cache(maxsize=1)
def _support_resets():
    return json.loads((Path(__file__).parent / "scenes/support_resets.json").read_text(encoding="utf8"))


def _with_native_support(key, scene):
    from domiknows.embodiedAgent.instruments import reset_digest
    reading = _support_resets().get(key)
    if reading is None:
        return scene
    target, floor = reading["target"], reading["floor"]
    if (reading["key"] != key or reset_digest(scene) != reading["scene_sha256"]
            or reading["onfloor"] is not True or scene["types"].get(floor) != "floor_n_01"
            or (target in scene["types"]) != reading["scoped"]):
        raise ValueError("Unbound iGibson support observation")
    types = dict(scene["types"])
    types.setdefault(target, reading["category"])
    return dict(scene, types=types, initial=[*scene["initial"], ["onfloor", target, floor]])


@dataclass(frozen=True)
class ObservedEAIGoal:
    domain: str
    ast: object
    types: dict
    aliases: dict
    indexed_categories: dict
    positive: frozenset
    negative: frozenset
    unresolved: tuple
    landmarks: frozenset = frozenset()
    behavior_graph_observed: bool = False

    def policy_context(self, *, planning_facts=None):
        capabilities = {"grabbable": "graspable", "can_open": "openable",
                        "pourable": "pourable", "containers": "container"}
        properties = {}
        for facts, truth in ((self.positive, True), (self.negative, False)):
            for fact in facts:
                if len(fact) == 2 and fact[0] in capabilities:
                    properties.setdefault(fact[1], {})[capabilities[fact[0]]] = truth

        # An explicit continuation state supersedes the PDDL start. Adding
        # only requirements keeps the observed scene and its capabilities.
        if planning_facts is None or isinstance(planning_facts, Mapping):
            planning_facts = {
                "initial_state": {"positive": tuple(sorted(self.positive)),
                                  "negative": tuple(sorted(self.negative))},
                "entity_properties": properties,
                **(planning_facts or {}),
            }
        return {
            "observed_goal": self,
            "behavior_graph_observed": self.behavior_graph_observed,
            "entities": (*self.types, *sorted(self.landmarks)),
            "planning_facts": planning_facts,
            "observation_entity_aliases": self.aliases,
            "observation_indexed_categories": tuple(self.indexed_categories),
            "require_observed_entities": True,
            "allow_empty_observed_plan": True,
        }


def prepare_observed_eai_goal(sample, *, world_bundle=None):
    """Bind scene identities using PDDL and the task's published SimpleTL."""
    with _using_world_bundle(world_bundle):
        sections = _problem_sections(sample["transition_model"])
        domain, = sections[":domain"]
        ast = _parse_tl_goal(sample["tl_goal"])
        if ast is None:
            raise ValueError("EAI task has no SimpleTL goal")
        objects = _object_types(sections[":objects"])
        indexed_categories = {name: kind for name, kind in objects.items() if _entity_parts(name)[1] is None
                              and kind not in {"agent", "character"}} if domain == "virtualhome" else {}
        landmarks = frozenset()
        scene = _scene_observations().get(sample["scene_key"]) if sample.get("scene_key") else None
        if (scene and domain == "igibson" and sample.get("native_support_reset")
                and sample.get("behavior_initial_graph") is None and sample.get("simulator_snapshot") is None):
            scene = _with_native_support(sample["scene_key"], scene)
        if scene and ((domain == "virtualhome") == ("objects" in scene)):
            # Benchmark PDDL represents classes or a different number of
            # instances. Bind the simulator's actual initial observation.
            indexed_categories = {}
            if domain == "virtualhome":
                objects = {name: _category(name) for name in scene["objects"]}
                landmarks = frozenset(name for name in (*_scene_observations()["_scene1"], *scene["extra"])
                                      if name not in objects)
            else:
                objects = {_normalize_name(name): _normalize_name(kind)
                           for name, kind in scene["types"].items()}
            sections[":init"] = [["not", fact[1:]] if fact[0] == "not" else fact
                                 for fact in scene["initial"]]
        graph = sample.get("behavior_initial_graph")
        if graph is not None:
            if domain != "igibson":
                raise ValueError("A BEHAVIOR graph requires the igibson domain")
            objects = {_normalize_name(name): _normalize_name(node["category"])
                       for name, node in graph["nodes"].items() if "_part_" not in name}
            sections[":init"] = _behavior_graph_facts(graph)
        aliases = {name: "character" for name, kind in objects.items()
                   if kind in {"agent", "character"}}
        aliases.update({"agent": "character", "character": "character"})
        references = {}
        for atom, _ in _walk_atoms(ast):
            for arg in atom.args:
                if not _is_variable(arg):
                    name = _normalize_name(arg)
                    references.setdefault(_entity_parts(name)[0], set()).add(name)

        unresolved = set()
        types = {}
        for root, names in sorted(references.items()):
            for name in sorted(names):
                if name in objects or name in aliases:
                    continue
                if domain == "virtualhome" and root in objects:
                    # VirtualHome PDDL uses class-only objects. Retain every
                    # explicitly named instance, and lift the class observation
                    # only when its instance is unambiguous in this task.
                    types[name] = {objects[root], root}
                    if len(names) == 1:
                        aliases[root] = name
                    continue
                candidates = [obj for obj in objects if _category(obj) == root]
                if graph is None and not scene and domain == "igibson" and len(candidates) == len(names) == 1:
                    aliases[name] = candidates[0]
                else:
                    unresolved.add(name)
        for name, kind in objects.items():
            types.setdefault(aliases.get(name, name), set()).update({kind, _category(name)})
        types.setdefault("character", set()).update(("character", "agent"))
        positive, negative = _observed_facts(sections[":init"], aliases)
        for fact in positive | negative:
            for entity in fact[1:]:
                types.setdefault(entity, {_category(entity)})
        goal = ObservedEAIGoal(domain, ast, types, aliases, indexed_categories,
                              positive, negative, tuple(sorted(unresolved)), landmarks, graph is not None)

    actor = goal.aliases.get("character", "character")
    if actor != "character":
        if not {"agent", "character"} & goal.types.get(actor, set()):
            raise ValueError("indexed EAI agent lacks an observed actor type")
        aliases = {key: "character" if value == actor else value
                   for key, value in goal.aliases.items()}
        aliases[actor] = "character"
        types = dict(goal.types)
        types["character"] = types["character"] | types.pop(actor)

        def normalize(facts):
            return frozenset((fact[0], *("character" if name == actor else name for name in fact[1:]))
                             for fact in facts)

        goal = replace(goal, aliases=aliases, types=types, positive=normalize(goal.positive),
                       negative=normalize(goal.negative))
    return goal


def explicit_goal(text, entities, aliases, indexed_categories):
    """Bind SimpleTL to explicit entity IDs when no PDDL problem is available."""
    ast = _parse_tl_goal(text)
    if ast is None:
        raise ValueError("Empty SimpleTL goal")
    types = {name: {_category(name)} for name in entities}
    types["character"] = {"agent", "character"}
    aliases = {"agent": "character", **aliases}
    unresolved = set()
    for atom, _ in _walk_atoms(ast):
        for arg in atom.args:
            name = _normalize_name(arg)
            if _is_variable(arg) or name in types or name in aliases:
                continue
            # Never guess which of several indexed objects a class name means.
            matches = [obj for obj in types if _category(obj) == name]
            if len(matches) == 1:
                aliases[name] = matches[0]
            elif not observed_entity_allowed(name, types, indexed_categories):
                unresolved.add(name)
    return ObservedEAIGoal(
        "explicit", ast, types, aliases, {name: name for name in indexed_categories},
        frozenset(), frozenset(), tuple(sorted(unresolved)),
    )


def needs_goal_history(goal, world):
    """Final-state formulas over fixed domains can merge equivalent prefixes."""
    with _using_world_bundle(world):
        return _contains_then(goal.ast) or any(
            _is_action_atom(atom) for atom, _ in _walk_atoms(goal.ast)
        )


def _witness(node, states, events, goal, start=0, bindings=None):
    """Return the earliest witness, with strict order for successive Then terms."""
    bindings = {} if bindings is None else bindings
    if isinstance(node, _Then):
        for child in node.args:
            found = _witness(child, states, events, goal, start, bindings)
            if found is None:
                return None
            start = found + 1
        return start - 1
    if _contains_then(node):
        if start >= len(states):
            return None
        if isinstance(node, (_And, _Or)):
            matches = [_witness(child, states, events, goal, start, bindings) for child in node.args]
            if isinstance(node, _And):
                return witness_index(matches, latest=True) if every(value is not None for value in matches) else None
            return witness_index(matches)
        if isinstance(node, _Not):
            found = _witness(node.arg, states, events, goal, start, bindings)
            return start if evaluate_goal_operator("not", (found is not None,)) else None
        if isinstance(node, _Quantifier):
            domain, body = _quantifier_domain(node, goal)
            witnesses = [_witness(body, states, events, goal, start, {**bindings, node.variable: name})
                         for name in domain]
            matches = [value for value in witnesses if value is not None]
            if evaluate_goal_operator(node.kind, [value is not None for value in witnesses], node.count or 0):
                return witness_index(matches or [start], latest=node.kind != "exists")
            return None
    # Supply the time comparison as evidence. The declared witness formula
    # decides whether an earlier snapshot is eligible.
    return witness_index(index for index, facts in enumerate(states)
                         if evaluate_goal_operator("temporal_witness", (
                             _matches(node, facts, events[index], goal, bindings), index < start)))


def _quantifier_domain(node, goal):
    # In the benchmark, the leading "not TYPE(x) or ..." is a type
    # restriction. Counting and existential quantifiers range over that type.
    if isinstance(node.arg, _Or):
        kinds, clauses = set(), []
        for child in node.arg.args:
            if (isinstance(child, _Not) and isinstance(child.arg, _Atom)
                    and _is_type_atom(child.arg) and child.arg.args == (node.variable,)):
                kinds.add(_normalize_name(child.arg.name))
            else:
                clauses.append(child)
        if kinds and clauses:
            body = clauses[0] if len(clauses) == 1 else _Or(tuple(clauses))
            return (name for name, types in goal.types.items() if kinds & types), body
    return goal.types, node.arg


def _matches(node, facts, event, goal, bindings):
    if isinstance(node, _Atom):
        names = tuple(bindings[arg] if arg in bindings else goal.aliases.get(_normalize_name(arg), _normalize_name(arg))
                      for arg in node.args)
        if _is_action_atom(node):
            return event == _ActionEvent(_normalize_name(node.name), names)
        if _is_type_atom(node):
            return len(names) == 1 and _normalize_name(node.name) in goal.types.get(names[0], ())
        predicate = _canonical_predicate(node.name)
        if len(names) == 2 and predicate in {"nextto", "touching"}:
            return some(((predicate, *names) in facts, (predicate, *reversed(names)) in facts))
        if names and predicate != "sliced" and ("sliced", names[0]) in facts:
            return every((predicate, names[0] + suffix, *names[1:]) in facts
                       for suffix in ("_part_0", "_part_1"))
        return (predicate, *names) in facts
    if isinstance(node, _Not):
        return evaluate_goal_operator("not", (_matches(node.arg, facts, event, goal, bindings),))
    if isinstance(node, (_And, _Or)):
        return evaluate_goal_operator("and" if isinstance(node, _And) else "or",
                                      [_matches(child, facts, event, goal, bindings) for child in node.args])
    domain, body = _quantifier_domain(node, goal)
    return evaluate_goal_operator(node.kind,
        [_matches(body, facts, event, goal, {**bindings, node.variable: name}) for name in domain],
        node.count or 0)


def _top_level_score(node, states, events, goal):
    if _contains_then(node):
        return _witness(node, states, events, goal) is not None
    if any(_is_action_atom(atom) for atom, _ in _walk_atoms(node)):
        return some(_matches(node, states[-1], event, goal, {}) for event in events)
    return _matches(node, states[-1], None, goal, {})


def _events(tokens, aliases):
    result = []
    name, args = None, []
    for value in (*tokens, ""):
        token = _normalize_name(value)
        if token in ACTION_SPECS or value in ("", "<eos>"):
            if name is not None:
                spec = ACTION_SPECS[name]
                if not spec.min_args <= len(args) <= spec.max_args:
                    return None
                result.append(_ActionEvent(name, tuple(args)))
            name, args = token, []
            if value in ("", "<eos>"):
                break
        elif name is None:
            return None
        else:
            args.append(aliases.get(token, token))
    return result


def goal_with_entities(goal, entities):
    extra_types = {}
    for name in set(entities) - goal.types.keys():
        if name in goal.landmarks:
            extra_types[name] = {_category(name)}
            continue
        if not observed_entity_allowed(name, goal.types, goal.indexed_categories):
            return None
        category, _ = _entity_parts(name)
        extra_types[name] = {category, goal.indexed_categories[category]}
    if extra_types:
        # VirtualHome exports some objects by class alone, while the
        # action labels carry numeric IDs. Keep IDs distinct in effects
        # and action predicates. Never copy class facts to the new IDs.
        goal = replace(goal, types={**goal.types, **extra_types})
    return goal


def observed_goal_outcomes(goal, states, events, world_bundle):
    """Use the same grounded timeline semantics in scoring and DFA acceptance."""
    if goal.unresolved:
        return (False,)
    with _using_world_bundle(world_bundle):
        # Each action leaves the corresponding state. The final state has no action.
        timeline = []
        for facts, event in zip(states, events):
            if event.name == "pour" and len(event.args) == 1:
                source = pour_source(facts, event.args[0])
                if source:
                    event = _ActionEvent("pour", (source, *event.args))
            timeline.append(event)
        timeline.append(None)
        parts = goal.ast.args if isinstance(goal.ast, _And) else (goal.ast,)
        return tuple(_top_level_score(part, states, timeline, goal) for part in parts)


def score_observed_eai_goal(labels, goal, vocabulary=None, *, world_bundle, rule_revision=None):
    """Score generated effects against the goal using exact scene identities."""
    if goal.unresolved:
        return {"is_success": False, "recall": 0.0, "unresolved": goal.unresolved}
    with _using_world_bundle(world_bundle):
        tokens = _tokens_for_sequence(labels, vocabulary)
        eos = getattr(vocabulary, "eos_token", "<eos>")
        if tokens and tokens[-1] == eos:
            tokens = tokens[:-1]
        events = _events(tokens, goal.aliases)
        if events is None:
            return {"is_success": False, "recall": 0.0, "unresolved": ()}
        context = goal.policy_context()
        entities = frozenset(context["entities"])
        if rule_revision is not None:
            context["rule_revision"] = rule_revision
        executor = EAIExecutor(world_bundle, context, entities)
        state = executor.planning.initial
        states = [state.facts.positive]
        for i, event in enumerate(events):
            args = []
            for name in event.args:
                resolved = observed_arguments(event.name, name, entities, goal.indexed_categories,
                                              state.facts.positive)
                if not resolved:
                    return {"is_success": False, "recall": 0.0, "unresolved": ()}
                args.extend(resolved)
            if not valid_placement_arguments(event.name, args, state.holdings):
                return {"is_success": False, "recall": 0.0, "unresolved": ()}
            event = events[i] = _ActionEvent(event.name, tuple(args))
            state, checks, _ = executor.advance(state, event.name, event.args)
            if rule_revision is not None and any(check.satisfied is False for check in checks):
                return {"is_success": False, "recall": 0.0, "unresolved": ()}
            states.append(state.facts.positive)
        goal = goal_with_entities(goal, (name for event in events for name in event.args
                                         if name in goal.landmarks or goal.indexed_categories))
        outcomes = observed_goal_outcomes(goal, states, events, world_bundle)
        return {"is_success": every(outcomes), "recall": sum(outcomes) / len(outcomes), "unresolved": ()}


def prepare_versioned_eai_goals(sample, *, world_bundle, rule_revision, task_scope):
    """Bind each goal to the same independently observed initial scene."""
    original = sample["tl_goal"]
    state = rule_revision.extensions if rule_revision is not None else None
    goals = {"original": prepare_observed_eai_goal(sample, world_bundle=world_bundle)}
    if state is not None:
        for kind in ("task_goal", "working_goal"):
            revision = state.task(task_scope, kind)
            if revision is not None:
                if revision.original != original:
                    raise ValueError("EAI goal revision does not match the original task specification")
                goals[kind] = prepare_observed_eai_goal(dict(sample, tl_goal=revision.replacement), world_bundle=world_bundle)
    return goals


def score_versioned_eai_goal(labels, sample, vocabulary=None, *, world_bundle, rule_revision, task_scope):
    goals = prepare_versioned_eai_goals(sample, world_bundle=world_bundle, rule_revision=rule_revision,
                                       task_scope=task_scope)
    scores = {kind: score_observed_eai_goal(labels, goal, vocabulary, world_bundle=world_bundle,
                                           rule_revision=rule_revision) for kind, goal in goals.items()}
    return {"rule_version": rule_revision.version if rule_revision is not None else None,
            "original_goal_success": scores["original"]["is_success"],
            "revised_goal_success": scores.get("task_goal", scores["original"])["is_success"],
            "working_goal_success": scores.get("working_goal", scores.get("task_goal", scores["original"]))["is_success"],
            "scores": scores}
