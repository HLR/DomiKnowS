"""Task knowledge as named concepts and ordinary DomiKnowS logical constraints.

Read the declarations in three groups: requested facts, declared task sequences,
and final obligations. Observations at the bottom of the file bind task identity,
operation index and history; they never choose which logical rule to enforce.

For a task T with sequence [pick, place], the graph says:
  T AND choosing_skill AND position=0 -> pick
  T AND choosing_skill AND position=1 -> place
  T AND final_operation -> position=1
Complex tasks add minimum length and required skills in the completed history.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Mapping

MAX_THRESHOLD = 16
SKILL_CHOICE_PHASE = "task_skill"
COMPLETION_PHASE = "completion"
INTERFACES = ("compact", "full")


@dataclass(frozen=True)
class TaskConcepts:
    tasks: Mapping[str, Any]
    interfaces: Mapping[str, Any]
    positions: Mapping[int, Any]
    at_skill_choice: Any
    is_final: Any
    history: Mapping[str, Any]
    explicit_sequence: Any = None
    constraints: tuple = ()
    requests: Mapping[str, Any] = field(default_factory=dict)

    defaults: Mapping[str, Any] = field(default_factory=dict)
    sequences: Mapping = field(default_factory=dict)
    schemas: Mapping = field(default_factory=dict)

    def bindings(self):
        """Explicit concept identities and evaluation phases for the compiler."""
        rows = [(concept, f"task:{name}", "immediate") for name, concept in self.tasks.items()]
        rows += [(concept, f"interface:{name}", "immediate") for name, concept in self.interfaces.items()]
        rows += [(concept, f"position>={k}", "immediate") for k, concept in self.positions.items()]
        rows += [(self.explicit_sequence, "explicit_sequence", "immediate"),
                 (self.at_skill_choice, "at_skill_choice", SKILL_CHOICE_PHASE),
                 (self.is_final, "is_final", COMPLETION_PHASE)]
        rows += [(concept, f"history:{skill}", COMPLETION_PHASE) for skill, concept in self.history.items()]
        for key, concept in getattr(self, "requests", {}).items():
            phase = (SKILL_CHOICE_PHASE if key.startswith(("sequence_skill:", "cycle_skill:")) else
                     COMPLETION_PHASE if key.endswith("complete") or key.startswith("required_skill") else
                     "task_target" if key == "target_matches" else "immediate")
            rows.append((concept, "request:" + key, phase))
        rows.extend((concept, "default:" + key, "immediate") for key, concept in self.defaults.items())
        return rows


def _any(calls):
    from domiknows.graph.logicalConstrain import orL
    calls = tuple(calls)
    return calls[0] if len(calls) == 1 else orL(*calls)


def _position_is(concepts, index):
    """Position i means >=i and not >=i+1; positions are zero-based."""
    from domiknows.graph.logicalConstrain import andL, notL
    if not 0 <= index < MAX_THRESHOLD:
        raise ValueError(f"operation index {index} is outside the declared positions")
    if index == 0:
        return notL(concepts.positions[1]("op"))
    return andL(concepts.positions[index]("op"), notL(concepts.positions[index + 1]("op")))


def _declare_requested_rules(concepts, operation, skills, add):
    """Request data selects skills and targets; LCs combine those observations."""
    from domiknows.graph.logicalConstrain import andL
    request = concepts.requests
    # Both an explicit sequence and a repeating cycle must permit the choice.
    add(andL(operation("op"), concepts.at_skill_choice("op")), _any(
        andL(skill("op"), request["sequence_skill:" + name]("op"), request["cycle_skill:" + name]("op"))
        for name, skill in skills.items()
    ), "task_skill_sequence")
    add(andL(operation("op"), request["initial_target_known"]("op"), request["first_operation"]("op")),
        request["target_matches"]("op"), "task_initial_target")
    add(andL(operation("op"), concepts.is_final("op")),
        andL(request["sequence_complete"]("op"), request["cycle_complete"]("op")), "task_sequence_completion")
    # Explicit caller obligations have the same logical structure as task
    # defaults: a minimum observed length and every requested history skill.
    from domiknows.graph.logicalConstrain import ifL
    obligations = [request["minimum_complete"]("op"), request["required_skills_supported"]("op")]
    obligations.extend(ifL(request["required_skill:" + skill]("op"), concepts.history[skill]("op")) for skill in skills)
    add(andL(operation("op"), concepts.is_final("op")), andL(*obligations), "composite_subgoal_completion")


def _declare_defaults(concepts, skills, add):
    """The task table supplies facts. The same four implications check every schema."""
    from domiknows.graph.logicalConstrain import andL, ifL, notL
    facts = concepts.defaults

    def sequence_guard(phase):
        return andL(facts["sequence"]("op"), notL(concepts.explicit_sequence("op")), phase("op"))

    lengths = sorted({len(seq) for seq in concepts.sequences.values()})
    if lengths:
        # Past the end there is no expected skill, so no choice can satisfy this disjunction.
        add(sequence_guard(concepts.at_skill_choice), _any(
            andL(facts["skill:" + name]("op"), skill("op")) for name, skill in skills.items()
        ), "task__default__skill_sequence")
        add(sequence_guard(concepts.is_final), _any(
            andL(facts[f"length:{n}"]("op"), _position_is(concepts, n - 1)) for n in lengths
        ), "task__default__completion")

    minima = sorted({schema.min_operations for schema in concepts.schemas.values() if schema.min_operations > 1})
    if minima:
        add(concepts.is_final("op"), _all(
            ifL(facts[f"minimum:{n}"]("op"), concepts.positions[n - 1]("op")) for n in minima
        ), "task__minimum_length")
    if concepts.schemas:
        add(concepts.is_final("op"), _all(
            ifL(facts["required:" + skill]("op"), history("op")) for skill, history in concepts.history.items()
        ), "task__required_skills")


def _all(calls):
    from domiknows.graph.logicalConstrain import andL
    calls = tuple(calls)
    return calls[0] if len(calls) == 1 else andL(*calls)


def declare_task_concepts(operation, skills: Mapping[str, Any], knowledge, *, active: bool,
                          constraints: bool = True) -> TaskConcepts:
    """Declare all task concepts; tier activation only changes LC.active."""
    from domiknows.graph.logicalConstrain import ifL
    request_keys = ["initial_target_known", "first_operation", "target_matches", "sequence_complete", "cycle_complete",
                    "minimum_complete", "required_skills_supported"]
    request_keys += [prefix + skill for prefix in ("sequence_skill:", "cycle_skill:", "required_skill:") for skill in skills]
    sequences = {(task, interface): tuple(seq) for task in knowledge.tasks()
                 for interface, seq in knowledge.variants(task)}
    schemas = {task: knowledge.schema(task) for task in knowledge.tasks() if knowledge.schema(task) is not None}
    for key, seq in sequences.items():
        if not 1 <= len(seq) <= MAX_THRESHOLD or not set(seq) <= set(skills):
            raise ValueError(f"unsupported default sequence for {key}: {seq}")
    for task, schema in schemas.items():
        if schema.min_operations > MAX_THRESHOLD + 1 or not set(schema.required_skills) <= set(skills):
            raise ValueError(f"unsupported obligations for {task}: {schema}")
    keys = ["sequence", *("skill:" + s for s in skills), *("required:" + s for s in skills)]
    keys += [f"length:{n}" for n in sorted({len(seq) for seq in sequences.values()})]
    keys += [f"minimum:{n}" for n in sorted({sc.min_operations for sc in schemas.values() if sc.min_operations > 1})]
    concepts = TaskConcepts(
        sequences=sequences, schemas=schemas,
        defaults={key: operation(name="default__" + key.replace(":", "__")) for key in keys},
        tasks={name: operation(name=f"task__{name}") for name in knowledge.tasks()},
        interfaces={name: operation(name=f"interface__{name}") for name in INTERFACES},
        positions={k: operation(name=f"position__ge_{k}") for k in range(1, MAX_THRESHOLD + 1)},
        explicit_sequence=operation(name="fact__explicit_sequence"),
        at_skill_choice=operation(name="operation__at_skill_choice"),
        is_final=operation(name="operation__is_final"),
        history={skill: operation(name=f"history__has_skill__{skill}") for skill in skills},
        requests={key: operation(name="request__" + key.replace(":", "__")) for key in request_keys},
    )
    declared = []
    def add(antecedent, consequent, name):
        declared.append(ifL(antecedent, consequent, name=name, active=active))
    if constraints:
        _declare_requested_rules(concepts, operation, skills, add)
        _declare_defaults(concepts, skills, add)
    from dataclasses import replace
    return replace(concepts, constraints=tuple(declared))


# Observation adapters -------------------------------------------------------

def knowledge_values(concepts: TaskConcepts, task: str | None, interface: str, index: int, *,
                     explicit: bool = False, choice: bool = False, final: bool = False, history=(),
                     requirements=None, params=None, entities=None,
                     min_operations=None, required_skills=()) -> dict[str, bool]:
    """Bind task identity, indices, comparisons and history from supplied facts.

    Use only the schemas bound to this graph, including any holdout exclusions.
    """
    default = concepts.sequences.get((task, interface), concepts.sequences.get((task, None)))
    schema = concepts.schemas.get(task)
    observed = set()
    if default is not None:
        observed.update(("sequence", f"length:{len(default)}"))
        if 0 <= index < len(default):
            observed.add("skill:" + default[index])
    if schema is not None:
        observed.add(f"minimum:{schema.min_operations}")
        observed.update("required:" + skill for skill in schema.required_skills)
    values = {f"task:{name}": task == name for name in concepts.tasks}
    values.update({"default:" + key: key in observed for key in concepts.defaults})
    values.update({f"interface:{name}": interface == name for name in concepts.interfaces})
    values.update({f"position>={k}": index >= k for k in concepts.positions})
    values.update(explicit_sequence=bool(explicit), at_skill_choice=bool(choice), is_final=bool(final))
    seen = set(history)
    values.update({f"history:{skill}": skill in seen for skill in concepts.history})
    expected = requirements.expected_skills if requirements is not None and requirements.explicit_sequence else None
    cycle = requirements.skill_cycle if requirements is not None else ()
    for skill in concepts.history:
        values["request:sequence_skill:" + skill] = expected is None or (0 <= index < len(expected) and expected[index] == skill)
        values["request:cycle_skill:" + skill] = not cycle or cycle[index % len(cycle)] == skill
        values["request:required_skill:" + skill] = skill in (required_skills or ())
    target = requirements.initial_target if requirements is not None else None
    values.update({"request:sequence_complete": expected is None or index + 1 == len(expected),
                   "request:cycle_complete": not cycle or (index + 1) % len(cycle) == 0,
                   "request:minimum_complete": min_operations is None or index + 1 >= min_operations,
                   "request:required_skills_supported": set(required_skills or ()) <= set(concepts.history),
                   "request:initial_target_known": target is not None,
                   "request:first_operation": index == 0,
                   "request:target_matches": False})
    if target is not None and params is not None:
        try:
            from ..semantics import entity_mapping, resolve_pointer
        except ImportError:
            from semantics import entity_mapping, resolve_pointer
        held = dict(requirements.planning.initial.holdings).get("right")
        if "target_entity_name" not in params and held is not None:
            values["request:target_matches"] = held == target
        else:
            name, valid = resolve_pointer(params.get("target_entity_name"), entity_mapping(entities or ()))
            values["request:target_matches"] = valid and name == target
    return values
