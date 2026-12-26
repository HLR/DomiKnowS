"""Reference-independent SimpleTL evaluation for EAI decoding and scoring."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
import json
from pathlib import Path
import re

from domiknows.embodiedAgent.obligations import every, some, holds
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
from domiknows.embodiedAgent.history import Witness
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


# Completeness is supplied by the observation profile, never inferred from
# the requested answer. Live/partial graphs do not inherit snapshot coverage.
BINARY_FLUENTS = frozenset({"open", "closed", "switchedon", "switchedoff"})
BEHAVIOR_SNAPSHOT_FLUENTS = BINARY_FLUENTS | {
    "inside", "ontop", "nextto", "under", "onfloor", "touching", "stained", "dusty",
}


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
    # The benchmark treats these binary switches as closed-world fluents.
    # Other predicates, including spatial relations, require signed evidence.
    closed_world: frozenset = BINARY_FLUENTS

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
        profile = (BEHAVIOR_SNAPSHOT_FLUENTS if domain == "igibson" and scene and "types" in scene
                   and graph is None and sample.get("simulator_snapshot") is None else BINARY_FLUENTS)
        goal = ObservedEAIGoal(domain, ast, types, aliases, indexed_categories,
                              positive, negative, tuple(sorted(unresolved)), landmarks, graph is not None,
                              frozenset(sample.get("closed_world_predicates", profile)))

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


def _interval(node, states, events, goal, start=0, bindings=None):
    """Signed evidence by completion time. Each THEN join uses strict successor times."""
    bindings = {} if bindings is None else bindings
    times = tuple(i for i in range(len(states))
                  if evaluate_goal_operator("temporal_witness", (True, i < start)))
    if isinstance(node, _Then):
        prefix = {start - 1: True}
        for index, child in enumerate(node.args):
            rows = {}
            for previous, value in prefix.items():
                if value is False:  # no viable join
                    continue
                for end, evidence in _interval(child, states, events, goal, previous + 1, bindings).items():
                    later = evaluate_goal_operator("temporal_witness", (True, end <= previous))
                    eligible = holds("ordered_witness", present=True, first=index == 0, later=later)
                    rows.setdefault(end, []).append(_combine("and", (eligible, value, evidence)))
            prefix = {end: _combine("or", values) for end, values in rows.items()}
        return prefix
    if _contains_then(node):
        if isinstance(node, _Not):
            child = _interval(node.arg, states, events, goal, start, bindings)
            return {times[0]: _combine("not", (_combine("or", child.values()),))} if times else {}
        if isinstance(node, (_And, _Or)):
            kind = "and" if isinstance(node, _And) else "or"
            children = [_interval(c, states, events, goal, start, bindings) for c in node.args]
        else:
            domain, body = _quantifier_domain(node, goal)
            kind = node.kind
            children = [_interval(body, states, events, goal, start, {**bindings, node.variable: x})
                        for x in domain]
        # Each child must have a witness by the chosen completion time.
        return {t: _combine(kind, (_combine("or", (v for k, v in row.items() if k <= t))
                                   for row in children), getattr(node, "count", 0) or 0) for t in times}
    interval = [events[t] for t in times]
    return {t: _matches(node, states[t], events[t], goal, bindings, interval) for t in times}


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
            from domiknows.embodiedAgent.interval_lcs import member
            return (name for name, types in goal.types.items()
                    if member(True, (kind in types for kind in kinds))), body
    return goal.types, node.arg


def _combine(kind, values, count=0):
    """Project the editable Boolean LC, withholding an unsupported truth value."""
    values = tuple(values)
    definite = tuple(v is True for v in values)
    result = evaluate_goal_operator(kind, definite, count)
    if kind == "forn":
        from domiknows.embodiedAgent.shared_lcs import count_bounds
        supported = count_bounds(values, count, count)
        return result if supported is True else supported
    decisive = holds("witness_group", conjunction=kind in ("and", "forall"),
                     all_found=False in values,
                     any_found=holds("all", a=kind in ("or", "exists"), b=True in values))
    if holds("known_result", decisive=decisive, fully_known=None not in values):
        return result
    return None


_MISSING_EVENT = object()


def _matches(node, facts, event, goal, bindings, interval=None, negative_context=False):
    from domiknows.embodiedAgent.binding_lcs import atom_evidence, occurrence
    if isinstance(node, _Atom):
        names = tuple(bindings[arg] if arg in bindings else goal.aliases.get(_normalize_name(arg), _normalize_name(arg))
                      for arg in node.args)
        if _is_action_atom(node):
            # A temporal step binds a single event. A plan clause binds the
            # entire interval. Neither includes the terminal state as an action.
            suffix = holds("suffix_scope", negative=negative_context, action=True)
            timeline = interval if suffix and interval is not None else (event if isinstance(event, list) else [event])
            def match(item):
                witness = item if isinstance(item, Witness) else Witness(item.name, item.args, None, None, None)
                return witness.matches(_normalize_name(node.name), names)
            seen, absent = occurrence(((True, match(item)) for item in timeline
                                       if item is not None and item is not _MISSING_EVENT),
                                      complete=every(item is not _MISSING_EVENT for item in timeline))
            return atom_evidence(seen, absent)
        if _is_type_atom(node):
            from domiknows.embodiedAgent.interval_lcs import member
            return member(True, (_normalize_name(node.name) in goal.types.get(name, ())
                                 for name in names if len(names) == 1))
        predicate = _canonical_predicate(node.name)
        positive = getattr(facts, "positive", facts)
        negative = getattr(facts, "negative", ())
        symmetric = predicate in {"nextto", "touching"}
        def evidence(args):
            def matches(rows):
                return holds("spatial_match", direct=(predicate, *args) in rows,
                             symmetric=symmetric, reverse=(predicate, *reversed(args)) in rows)
            return atom_evidence(matches(positive), matches(negative), predicate in goal.closed_world)
        aggregate = bool(names) and predicate != "sliced" and ("sliced", names[0]) in positive
        value = (_combine("and", (evidence((names[0] + suffix, *names[1:]))
                                 for suffix in ("_part_0", "_part_1"))) if aggregate else evidence(names))
        if value is None:
            return None
        return holds("part_property", aggregate=aggregate, both_parts=value, direct=value)
    if isinstance(node, _Not):
        polarity = holds("negative_context", outer=negative_context, negation=True)
        return _combine("not", (_matches(node.arg, facts, event, goal, bindings, interval, polarity),))
    if isinstance(node, (_And, _Or)):
        return _combine("and" if isinstance(node, _And) else "or",
                        (_matches(child, facts, event, goal, bindings, interval, negative_context) for child in node.args))
    domain, body = _quantifier_domain(node, goal)
    return _combine(node.kind,
                    (_matches(body, facts, event, goal, {**bindings, node.variable: name}, interval, negative_context) for name in domain),
                    node.count or 0)


def _top_level_score(node, states, events, goal):
    if _contains_then(node):
        return _combine("or", _interval(node, states, events, goal).values()) is True
    return _matches(node, states[-1], events, goal, {}) is True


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
        from itertools import zip_longest
        for facts, event in zip_longest(states[:-1], events):
            if event is None:
                timeline.append(_MISSING_EVENT)
                continue
            if not isinstance(event, Witness) and event.name == "pour" and len(event.args) == 1:
                source = pour_source(getattr(facts, "positive", facts), event.args[0])
                if source:
                    event = _ActionEvent("pour", (source, *event.args))
            if holds("scope", inside_interval=True, event_scope=event is not None, final=False):
                timeline.append(event)
            else:
                timeline.append(_MISSING_EVENT)
        timeline.append(None)
        parts = goal.ast.args if isinstance(goal.ast, _And) else (goal.ast,)
        return tuple(_top_level_score(part, states, timeline, goal) for part in parts)


def score_observed_eai_goal(labels, goal, vocabulary=None, *, world_bundle, rule_revision=None,
                            vh_sources=None, planning_facts=None):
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
        context = goal.policy_context(planning_facts=planning_facts)
        entities = frozenset(context["entities"])
        if rule_revision is not None:
            context["rule_revision"] = rule_revision
        from .utils.constraint_compiler import compile_world_constraints, PredicateEvent
        from domiknows.generation.grounded import requirement_events
        from domiknows.embodiedAgent.execution_lcs import execution_step
        from domiknows.embodiedAgent.guidance import physically_possible
        from domiknows.embodiedAgent.shared_lcs import requires_contact
        from .reward import _side_for_action
        program = compile_world_constraints(world_bundle)
        executor = EAIExecutor(world_bundle, context, entities)
        executable = True
        state = executor.planning.initial
        states = [state.facts]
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
            from domiknows.embodiedAgent.unity.commands import bind
            bound = bind(vh_sources, i, event.name, tuple(args), state.holdings)
            if bound is None:
                return {"is_success": False, "recall": 0.0, "unresolved": ()}
            access = physically_possible(
                bound[0], _side_for_action(event.name), state,
                placed=tuple((key[0], obj) for key, obj in getattr(state, "placements", ())),
                release=event.name.endswith(("_release", "_realease")),
                contact=requires_contact(event.name)) if bound else True
            state, checks, values, op = executor.advance(state, event.name, bound, include_operation=True)
            events[i] = Witness.from_operation(op, args)
            evidence = (PredicateEvent("operation", values),
                        *requirement_events(world_bundle.grounded_constraints, checks))
            executable = execution_step(executable, (), allowed=every((access, *(program.check(ev) for ev in evidence))))
            states.append(state.facts)
        goal = goal_with_entities(goal, (name for event in events for name in event.args
                                         if name in goal.landmarks or goal.indexed_categories))
        if executor.planning.monitors:
            completion = executor.planning.completion(state)
            executable = holds("all", a=executable, b=completion.satisfied is True)
        outcomes = observed_goal_outcomes(goal, states, events, world_bundle)
        return {"is_success": holds("successful_plan", execution=executable, goal=every(outcomes)),
                "recall": sum(outcomes) / len(outcomes), "unresolved": ()}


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
