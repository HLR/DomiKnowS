"""Declarative VLABench task facts and their executable predicate meanings.

Task metadata supplies requirements; scene composition and answer keywords do
not invent task goals. The generic compiler enforces the world LCs over these
predicates, just as it does over physical world predicates.
"""
from dataclasses import dataclass, replace
from domiknows.generation.grounded import PlanningFacts
from typing import Any, Mapping

try:
    from .visibility import instruction_candidate_ids, visible_entity_ids
    from .semantics import entity_mapping, resolve_pointer
    from .knowledge import (
        COMPLEX_TASK_SCHEMAS, DEFAULT_TASK_KNOWLEDGE, ComplexTaskSchema, default_level, default_task_identity, task_facts_available,
    )
except ImportError:
    from visibility import instruction_candidate_ids, visible_entity_ids
    from semantics import entity_mapping, resolve_pointer
    from knowledge import (
        COMPLEX_TASK_SCHEMAS, DEFAULT_TASK_KNOWLEDGE, ComplexTaskSchema, default_level, default_task_identity, task_facts_available,
    )


@dataclass(frozen=True)
class TaskRequirements:
    expected_skills: tuple[str, ...] | None = None
    initial_target: str | None = None
    schema: ComplexTaskSchema | None = None
    planning: PlanningFacts = PlanningFacts()
    allowed_sequences: frozenset | None = None
    skill_cycle: tuple = ()
    min_operations: int | None = None
    required_skills: tuple = ()
    press_answer: bool = False
    scene_bound: int | None = None
    chosen_patterns: tuple = ()
    visibility_complete: bool = True
    official_checks: bool = False
    # Task identity as an observation for the ``task__<name>`` concepts, the plan interface that picks the declared
    # sequence, and whether ``expected_skills`` was supplied explicitly (it then overrides the declared sequence).
    task: str | None = None
    interface: str = "full"
    explicit_sequence: bool = False
    visible_entities: frozenset[int] | None = None
    # The instruction's candidates per skill and role, ``((skill, role, ids), ...)``, observed by image perception.
    object_candidates: tuple | None = None
    instruction_hint: int | None = None

    def skill_allowed(self, index, skill):
        # A declared (graph) sequence is enforced by the task LCs; only explicit facts are checked here.
        expected = self.expected_skills if self.explicit_sequence else None
        from domiknows.embodiedAgent.history import sequence_allowed
        return sequence_allowed(expected, self.skill_cycle, index, skill)

    def target_allowed(self, index, params, entities):
        from domiknows.embodiedAgent.obligations import holds
        return holds("target_guard", first=index == 0, requested=self.initial_target is not None,
                     matches=self.target_matches(params, entities))

    def target_matches(self, params, entities):
        from domiknows.embodiedAgent.execution_lcs import target_match
        name, valid = resolve_pointer(params.get("target_entity_name"), entity_mapping(entities))
        return target_match("target_entity_name" in params, valid, name, self.initial_target,
                            dict(self.planning.initial.holdings).get("right"))

    def sequence_complete(self, count):
        expected = self.expected_skills if self.explicit_sequence else None
        from domiknows.embodiedAgent.history import sequence_allowed
        return sequence_allowed(expected, self.skill_cycle, count)


def knowledge_monitors(world, raw, resolve, task):
    """Requirement monitors for the declared knowledge whose observations the planning facts carry."""
    monitors = []
    block = raw.get("physics_selection") if isinstance(raw, Mapping) else None
    physics = getattr(world, "physics_knowledge", None)
    if block and physics is not None and task:
        try:
            from .knowledge.physics_lcs import PhysicsMonitor
        except ImportError:
            from knowledge.physics_lcs import PhysicsMonitor
        names = {candidate: resolve(candidate) for candidate in block["candidates"]}
        block = {**block, "candidates": [names[c] for c in block["candidates"]],
                 "attributes": {names[c]: value for c, value in (block.get("attributes") or {}).items()},
                 "measurements": {names[c]: value for c, value in (block.get("measurements") or {}).items()}}
        monitors.append(PhysicsMonitor(physics.get(), task, block, require_decision=task == "reflection_qa"))
    block = raw.get("complex_request") if isinstance(raw, Mapping) else None
    complex_knowledge = getattr(world, "complex_knowledge", None)
    if block and complex_knowledge is not None and task:
        try:
            from .knowledge.complex_lcs import ComplexMonitor
        except ImportError:
            from knowledge.complex_lcs import ComplexMonitor
        resolved = lambda names: [resolve(name) for name in names]
        block = {**block, "entities": resolved(block["entities"]),
                 "roles": {role: resolved(names) for role, names in block["roles"].items()},
                 "years": {resolve(name): year for name, year in block.get("years", {}).items()}}
        monitors.append(ComplexMonitor(complex_knowledge.get(), task, block))
    return tuple(monitors)


def task_requirements(context, world, entities):
    """Resolve explicit task data; unknown tasks add no implicit goal rules."""
    context = context or {}
    from .research.config import observation_context
    context = observation_context(context,getattr(world,"research_config",None))
    get = context.get if isinstance(context, Mapping) else lambda k, default=None: getattr(context, k, default)
    visible = visible_entity_ids(get("visible_entities"), entities)
    instruction_candidates = instruction_candidate_ids(get("object_candidates"), entities)
    instruction_candidates = None if instruction_candidates is None else tuple(
        (skill, role, tuple(sorted(ids))) for (skill, role), ids in sorted(instruction_candidates.items()))
    knowledge = getattr(world, "task_knowledge", None) or DEFAULT_TASK_KNOWLEDGE
    state = getattr(world, "knowledge_state", None)
    level = state.level if state is not None else default_level()
    predicted = (state.task_identity if state is not None else default_task_identity()) == "predicted"
    episode = {}
    if level in ("task", "official"):
        press = get("press_answer")
        bound = get("scene_bound")
        patterns = get("chosen_patterns") or ()
        complete = get("visibility_complete", True)
        if press is not None and type(press) is not bool:
            raise ValueError("press_answer must be Boolean")
        if bound is not None and (type(bound) is not int or bound < 0):
            raise ValueError("scene_bound must be a nonnegative exclusive ID bound")
        if type(complete) is not bool:
            raise ValueError("visibility_complete must be Boolean")
        if not isinstance(patterns, (list, tuple)) or any(
                not isinstance(seq, (list, tuple)) or not seq or
                any(skill not in world.skill_arguments for skill in seq) for seq in patterns):
            raise ValueError("chosen_patterns must contain nonempty skill sequences")
        episode = dict(press_answer=bool(press), scene_bound=bound, visibility_complete=complete,
                       chosen_patterns=tuple(tuple(seq) for seq in patterns),
                       official_checks=bool(press or bound is not None or patterns or instruction_candidates
                                            or (level == "official" and visible is not None)))
    if not task_facts_available(level):
        # Visibility and instruction candidates are independent of task identity.
        return TaskRequirements(visible_entities=visible, object_candidates=instruction_candidates, **episode)
    normalize = lambda value: str(value or "").strip().lower().replace("-", "_")
    task = normalize(get("task") or get("task_name"))
    if predicted:
        task = normalize(get("predicted_task"))  # the episode's own task name is not used
    elif not task and get("episode_id"):
        try:
            from .planning_metrics import planning_metadata
        except ImportError:
            from planning_metrics import planning_metadata
        task = planning_metadata(str(get("episode_id")))[0] or ""
    raw = get("planning_facts")
    # Bare command requests do not pass through the dataset loader. Preserve
    # its explicitly supplied facts (including an intentional ablation).
    if (task == "cook_dishes" and task in knowledge.tasks() and get("instruction")
            and get("ground_complex", True) and isinstance(context, Mapping) and "planning_facts" not in context):
        from .complex_grounding import complex_planning_facts
        raw = complex_planning_facts(task, get("instruction"), entity_mapping(entities).values())
    expected = None if predicted else get("task_skill_sequence")
    if expected is None and isinstance(raw, Mapping):
        expected = raw.get("required_skill_sequence")
    if expected is None and isinstance(raw, PlanningFacts):
        expected = raw.required_skill_sequence or None
    explicit_sequence = expected is not None
    interface = "compact" if get("planning_interface") == "compact" else "full"
    if expected is None:
        # The declared sequence is knowledge: the task LCs enforce it; it is read here only to bound the grammar roots.
        expected = knowledge.expected(task, interface)
    snapshot = get("rule_revision")
    if snapshot is not None and snapshot.extensions is not None:
        revision = snapshot.extensions.task(get("rule_task_scope") or task, "sequence")
        if revision is not None:
            if expected is not None and tuple(expected) != revision.original:
                raise ValueError("sequence revision does not match the original task sequence")
            expected, explicit_sequence = revision.replacement, True
    if expected is not None:
        if isinstance(expected, str):
            raise ValueError("task_skill_sequence must be a sequence of skill names")
        expected = tuple(expected)
        if not expected or any(skill not in world.skill_arguments for skill in expected):
            raise ValueError("task_skill_sequence must contain known skills")
    target = get("task_target_entity")
    destination = get("task_target_container")
    hint = None
    if (task in {"add_condiment", "add_condiment_common_sense", "add_condiment_semantic"}
            and level == "task" and get("instruction") and not get("rule_revision")):
        from domiknows.embodiedAgent.guidance import named_roles
        from .prompt_protocol import planner_input_protocol
        if planner_input_protocol() == "named_objects":
            scene = entity_mapping(entities)
            source, receiver, hint = named_roles(
                get("instruction"), scene,
                sources=lambda name: not name.endswith("_tag") and name not in
                    {"default", "counter", "stove", "dishes", "pan_seen", "pan_unseen"},
                destinations=lambda name: name in {"pan", "pan_seen", "pan_unseen"},
                hints={"bbq_sauce": (r"\b(?:smok\w*|barbecue|bbq)\b",),
                       "ketchup": (r"\btomato\b",)})
            pick_ids = {i for i, name in scene.items() if not str(name).endswith("_tag")
                        and name not in {"default", "counter", "stove", "dishes", "pan_seen", "pan_unseen"}
                        and not str(name).startswith("kitchen_")}
            candidates = {(s, r): ids for s, r, ids in instruction_candidates or ()}
            key = ("pick", "target_entity_name")
            candidates[key] = tuple(sorted(pick_ids.intersection(candidates.get(key, pick_ids))))
            instruction_candidates = tuple((s, r, ids) for (s, r), ids in candidates.items())
            episode["official_checks"] = True
            if target is None and source is not None:
                target = source
            if destination is None and receiver is not None:
                destination = receiver
    if target is not None:
        target, valid = resolve_pointer(target, entity_mapping(entities))
        if not valid:
            raise ValueError("task target is absent from the current scene")
    # These tasks bind their subject in final-state LCs. Opening an access
    # door before picking that subject must not fail the first-operation rule.
    if task in ("cool_drink", "set_study_table", "manage_study_table") and task in knowledge.tasks():
        target = None
    table = entity_mapping(entities)
    def resolve(value):
        name, valid = resolve_pointer(value, table)
        if not valid:
            raise ValueError(f"planning entity {value!r} is absent from the current scene")
        return name
    planning = PlanningFacts.parse(raw, entities=table.values(), resolve=resolve,
                                   default_destination=destination, constants=("left", "right", "character"))
    # Parsed facts may already carry bound task monitors. Preserve them and
    # still bind any missing task requirements, even without raw observations.
    raw = raw if isinstance(raw, Mapping) else {}
    planning = replace(planning, monitors=(*planning.monitors, *knowledge_monitors(world, raw, resolve, task)))
    from .research.config import ResearchConfig
    research_config = ResearchConfig.parse(get("research_config") or getattr(world,"research_config",None))
    if research_config.enabled and getattr(world,"research_knowledge",None) is not None:
        from .research.monitor import ResearchMonitor
        if not any(isinstance(m, ResearchMonitor) for m in planning.monitors):
            monitor = ResearchMonitor(world.research_knowledge.get(), raw.get("research", {}), research_config, resolve)
            planning = replace(planning, monitors=(*planning.monitors, monitor))
    try:
        from .articulation import ArticulationMonitor, articulation_monitor
    except ImportError:
        from articulation import ArticulationMonitor, articulation_monitor
    if world.articulation_knowledge is not None and not any(
            isinstance(m, ArticulationMonitor) and m.task == task for m in planning.monitors):
        articulation = articulation_monitor(world, task if task in knowledge.tasks() else None,
                                            raw, resolve, context, tuple(table.values()))
        if articulation is not None:
            planning = replace(planning, initial=articulation.initial(planning.initial, raw, resolve),
                               monitors=(*planning.monitors, articulation))
    if task in ("texas_holdem", "texas_holdem_explore") and task in knowledge.tasks() and world.poker_knowledge is not None:
        try:
            from .knowledge.poker_lcs import PokerMonitor, parse_poker_selection
        except ImportError:
            from knowledge.poker_lcs import PokerMonitor, parse_poker_selection
        if not any(isinstance(m, PokerMonitor) for m in planning.monitors):
            poker = PokerMonitor(world.poker_knowledge.get(), parse_poker_selection(raw.get("poker_selection"), resolve))
            planning = replace(planning, monitors=(*planning.monitors, poker))
    if (knowledge.is_qa(task) and not any(s.action == "press" for s in planning.selections)
            and not any(getattr(m, "action", None) == "press" for m in planning.monitors)):
        from domiknows.generation.grounded import SelectionRequirement
        # QA action shape is known; the answer is unavailable without exposed
        # measurements, option bindings and a declared comparison requirement.
        candidates = tuple(name for name in table.values() if "button" in name.lower())
        planning = replace(planning, selections=(
            *planning.selections, SelectionRequirement("press", candidates, property=task),
        ))
    # Normalize only supplied domain observations before binding or validation.
    try:
        from .semantics import PlanSemantics
    except ImportError:
        from semantics import PlanSemantics
    planning = replace(planning, initial=PlanSemantics(entities, world.skill_arguments, planning).initial_state().grounded)
    prefix = planning.completed_skill_prefix
    if any(skill not in world.skill_arguments for skill in prefix):
        raise ValueError("completed_skill_prefix contains an unknown skill")
    from domiknows.embodiedAgent.execution_lcs import prefix_obligations
    prefix_obligations(prefix, expected, planning.skill_cycle, planning.initial.holdings)
    cycle = planning.skill_cycle
    if any(skill not in world.skill_arguments for skill in cycle):
        raise ValueError("skill_cycle contains an unknown skill")
    minimum = get("min_operations")
    required = get("required_skills") or ()
    if minimum is not None and (type(minimum) is not int or minimum < 0):
        raise ValueError("min_operations must be a nonnegative integer")
    if not isinstance(required, (tuple, list, set, frozenset)) or not all(isinstance(s, str) for s in required):
        raise ValueError("required_skills must be a collection of skill names")
    return TaskRequirements(expected, target, knowledge.schema(task), planning, skill_cycle=cycle,
                            min_operations=minimum, required_skills=tuple(sorted(required)), **episode,
                            task=task or None, interface=interface, explicit_sequence=explicit_sequence,
                            visible_entities=visible, object_candidates=instruction_candidates, instruction_hint=hint)



def request_sequences(world, max_operations, requirements):
    """Syntactic derivatives justified by explicit task progress/held state."""
    from domiknows.generation.dfa.pattern_language import BoundedPatternLanguage
    prefix = requirements.planning.completed_skill_prefix
    base = BoundedPatternLanguage(world.subtask_patterns, max_operations + len(prefix))
    roots = set(world.subtask_patterns)
    if prefix:
        state = base.start
        for skill in prefix:
            state = base.advance(state, skill)
            if state is None:
                raise ValueError("completed_skill_prefix is not a declared subtask prefix")
        roots.update(state.remaining)
    from domiknows.embodiedAgent.history import proven
    from domiknows.embodiedAgent.obligations import holds, every, some
    from domiknows.embodiedAgent.execution_lcs import owns
    held = owns(requirements.planning.initial.holdings, "right")
    from domiknows.embodiedAgent.shared_lcs import can_resume
    roots.update(seq[1:] for seq in world.subtask_patterns
                 if can_resume(True, seq[:1] == ("pick",), seq[1:], held, True))
    expected = requirements.expected_skills
    remaining = None if expected is None else expected[len(prefix):]
    from domiknows.embodiedAgent.binding_lcs import visual_needs_hand, history_complete
    first = remaining[0] if remaining else None
    if holds("continuation_root", pending=bool(remaining), needs_hand=visual_needs_hand(first),
             optional_target=first in ("pull", "push")):
        # Optional push targets are checked when the actual arguments are bound.
        if not holds("continuation", requires_hold=visual_needs_hand(remaining[0]), held=held):
            raise ValueError("a continuation task requires an explicitly held object")
        roots.add(tuple(remaining))
    completion = requirements.planning.completion(requirements.planning.initial)
    schema = requirements.schema
    # Only the empty continuation can bypass the historical skill requirements.
    # An unknown task fact is not evidence that the goal already holds.
    schema_met = holds("schema_complete", specified=schema is not None,
                       waiver=bool(getattr(schema, "allow_satisfied_noop", False)),
                       history_met=history_complete(len(prefix), getattr(schema, "min_operations", 0),
                                                    getattr(schema, "required_skills", ()), prefix))
    allow_empty = holds("empty_plan", proven=proven(completion),
                        sequence_done=every((not remaining, requirements.sequence_complete(len(prefix)))),
                        history_met=every((schema_met, history_complete(len(prefix), 0, requirements.required_skills, prefix))),
                        length_met=len(prefix) >= (requirements.min_operations or 0),
                        pending=holds("pending_request", answer=bool(requirements.press_answer),
                                      patterns=bool(requirements.chosen_patterns)))
    return BoundedPatternLanguage(world.subtask_patterns, max_operations, tuple(sorted(roots)), allow_empty)
