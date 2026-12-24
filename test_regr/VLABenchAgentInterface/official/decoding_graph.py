"""Episode knowledge for constrained plan decoding, declared as logical constraints.

The frozen model's own answers (the press question, the largest tag number it read,
the subtask patterns it named), image perception's largest visible tag and the
instruction's object candidates are observations of one episode. These formulas decide which operations they allow;
``KnowledgePlanDFA`` grounds the observations and compiles the formulas.
"""
from dataclasses import dataclass, replace
from functools import lru_cache

from domiknows.graph import Concept, Graph
from domiknows.graph.logicalConstrain import andL, ifL
from domiknows.generation.dfa.predicate_monitor import (
    PredicateBinding,
    compile_predicate_constraints,
)

OPERATION_OBSERVATIONS = (
    "press",                             # the candidate operation is a press
    "first_operation",                   # it is the plan's first operation
    "press_answer_yes",                  # the model answered Yes to the press question
    "has_target",                        # it names an object id
    "scene_bound_read",                  # the largest tag number in the labeled image was read
    "target_within_scene_bound",         # its id is at most that number
    "patterns_chosen",                   # the model named subtask patterns for this episode
    "continues_chosen_pattern",          # it extends a named pattern that still fits the operation budget
    "instruction_candidates_known",      # the instruction grounds candidates for this skill and role
    "target_is_instruction_candidate",   # its id is one of them
    "visibility_supplied",              # a set of ids its supplier knows to be complete; perception's is not
    "target_seen_initially",            # this id belongs to that set (not merely to an id range)
)
PLAN_OBSERVATIONS = (
    "plan_patterns_chosen",              # the model named subtask patterns for this episode
    "chosen_patterns_complete",          # the plan ends on a complete named pattern
)


@dataclass(frozen=True)
class DecodingGraph:
    graph: Graph
    operation: dict
    plan: dict

    def compile(self):
        """Snapshot active formulas; rebuild the DFA after editing declarations."""
        return compile_predicate_constraints(
            self.graph,
            [PredicateBinding(concept, name, "operation") for name, concept in self.operation.items()]
            + [PredicateBinding(concept, name, "plan") for name, concept in self.plan.items()],
        )


def build_decoding_graph(name="vlabench_decoding_knowledge"):
    from domiknows.embodiedAgent.world import requirement
    with Graph(name) as graph:
        operation = Concept(name="decoded_operation")
        plan = Concept(name="decoded_plan")
        o = {name: operation(name=name) for name in OPERATION_OBSERVATIONS}
        p = {name: plan(name=name) for name in PLAN_OBSERVATIONS}

        # A Yes to the press question makes the plan one press.
        ifL(o["press_answer_yes"]("operation"),
            andL(o["press"]("operation"), o["first_operation"]("operation")),
            name="press_answer_single_press")
        # Object ids stay within the largest tag read in the labeled image. Lower ids stay allowed:
        # a correct target can lack a visible tag.
        ifL(andL(o["scene_bound_read"]("operation"), o["has_target"]("operation")),
            o["target_within_scene_bound"]("operation"),
            name="scene_ids_bound_targets")
        # The plan is made of the subtask patterns the model named.
        ifL(o["patterns_chosen"]("operation"), o["continues_chosen_pattern"]("operation"),
            name="chosen_patterns_continue")
        ifL(p["plan_patterns_chosen"]("plan"), p["chosen_patterns_complete"]("plan"),
            name="chosen_patterns_complete")
        # An object the instruction grounds for a skill and role must be one of its candidates.
        requirement(o["instruction_candidates_known"]("operation"),
                    o["target_is_instruction_candidate"]("operation"),
                    name="instruction_candidates_bound_targets")
        requirement(o["visibility_supplied"]("operation"), o["target_seen_initially"]("operation"),
                    known=o["has_target"]("operation"), name="observation_supported_references")
    return DecodingGraph(graph, o, p)


def advance_chosen(patterns, prefixes, skill):
    """Keep both completed and extendible parses of an ambiguous prefix."""
    following = set()
    for prefix in prefixes:
        candidate = prefix + (skill,)
        for pattern in patterns:
            if pattern[:len(candidate)] == candidate:
                following.add(() if len(candidate) == len(pattern) else candidate)
    return tuple(sorted(following))


def can_finish_chosen(patterns, following, remaining):
    return remaining >= 0 and any(not prefix or any(
        pattern[:len(prefix)] == prefix and len(pattern) - len(prefix) <= remaining
        for pattern in patterns) for prefix in following)


@lru_cache(maxsize=1)
def episode_rules():
    """Isolate official LC events from the world graph's operation predicates."""
    program = build_decoding_graph("vlabench_planner_episode").compile()
    return tuple(replace(rule, domain="official_" + rule.domain) for rule in program.rules)


def episode_operation(request, entities, prefixes, skill, params, count, maximum):
    from domiknows.generation.dfa.predicate_monitor import PredicateEvent
    from test_regr.VLABenchAgentInterface.visibility import visible_entity_ids

    patterns = request.chosen_patterns
    following = advance_chosen(patterns, prefixes, skill) if patterns else prefixes
    common = {
        "press": skill == "press", "first_operation": count == 0,
        "press_answer_yes": request.press_answer,
        "scene_bound_read": request.scene_bound is not None,
        "patterns_chosen": bool(patterns),
        "continues_chosen_pattern": can_finish_chosen(patterns, following, maximum - count - 1),
        "visibility_supplied": request.visibility_complete and request.visible_entities is not None,
    }
    events = []
    for role, value in params.items() or [(None, None)]:
        pointer = value
        if isinstance(pointer, str):
            pointer, = visible_entity_ids((pointer,), entities)
        candidates = next((ids for s, r, ids in request.object_candidates or ()
                           if (s, r) == (skill, role)), None)
        events.append(PredicateEvent("official_operation", dict(
            common, has_target=pointer is not None,
            target_within_scene_bound=pointer is not None and request.scene_bound is not None
                                      and pointer < request.scene_bound,
            target_seen_initially=pointer in (request.visible_entities or ()),
            instruction_candidates_known=candidates is not None,
            target_is_instruction_candidate=pointer in (candidates or ()),
        )))
    return following, tuple(events)


def episode_end(request, prefixes):
    from domiknows.generation.dfa.predicate_monitor import PredicateEvent
    return PredicateEvent("official_plan", {
        "plan_patterns_chosen": bool(request.chosen_patterns),
        "chosen_patterns_complete": () in prefixes,
    })
