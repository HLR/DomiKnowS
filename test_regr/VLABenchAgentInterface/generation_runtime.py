"""Compilation, progress annotations, and request binding for the planner graph."""
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from itertools import count
from threading import RLock
from typing import Mapping

from domiknows.generation.dfa.core import DFA
from domiknows.generation.dfa.productive import ProductiveDFA

try:
    from .plan_codec import PlanVocabulary, plan_to_tokens
    from .graph import create_plan_grammar_graph, create_planner_generation_graph
    from .pattern_runtime import project_skill_progress
except ImportError:
    from plan_codec import PlanVocabulary, plan_to_tokens
    from graph import create_plan_grammar_graph, create_planner_generation_graph
    from pattern_runtime import project_skill_progress

_BUILD_IDS = count()
_REQUEST_GRAMMAR_LOCK = RLock()

def _legal_skill_sequences(world, max_operations: int):
    complete: set[tuple[str, ...]] = set()
    queue = deque([()])
    visited = {()}
    while queue:
        prefix = queue.popleft()
        for pattern in world.subtask_patterns:
            candidate = prefix + tuple(pattern)
            if len(candidate) > max_operations:
                continue
            complete.add(candidate)
            if candidate not in visited:
                visited.add(candidate)
                queue.append(candidate)
    prefixes = {sequence[:index] for sequence in complete for index in range(len(sequence) + 1)}
    return complete, prefixes


def _with_operation_history(dfa, vocabulary, max_operations):
    """Annotate accepted graph paths for task-completion pruning, without defining grammar."""
    from domiknows.generation.dfa.core import DFA
    from domiknows.generation.dfa.pattern_language import PatternProgress

    skills = {vocabulary.label_for_token(f"skill:{s}"): s for s in vocabulary.skills}
    history = PatternProgress(0, None, frozenset(), frozenset())
    start = (history, dfa.start_state, 0, "compiled", False)
    states, accepting, transitions = {start}, set(), {}
    queue = deque([start])
    while queue:
        source = queue.popleft()
        history, raw, _, _, ended = source
        if dfa.is_accepting(raw):
            accepting.add(source)
        for label in dfa.alphabet:
            next_raw = dfa.step(raw, label)
            if next_raw is None or next_raw in dfa.dead_states:
                continue
            next_history = history
            if label in skills:
                skill = skills[label]
                # Saturation keeps annotations finite if a caller removes a
                # length LC. It never adds a rejection beyond graph formulas.
                next_history = PatternProgress(min(len(history) + 1, max_operations + 1), skill,
                                               history.used | {skill}, frozenset())
            target = (next_history, next_raw, 0, "compiled", ended or label == vocabulary.eos_label)
            transitions[source, label] = target
            if target not in states:
                states.add(target)
                queue.append(target)
    return DFA(frozenset(states), dfa.alphabet, transitions, start, frozenset(accepting))


def _domain_dfa(world, vocabulary, max_operations, complete_sequences=None, *, include_pattern=False,
                annotate_history=True):
    """Compatibility helper: build and compile the same declarative graph."""
    from domiknows.generation import constraints_to_dfa_from_graph
    graph, bundle = create_planner_generation_graph(
        world, vocabulary, max_operations=max_operations,
        graph_name=f"vlabench_request_grammar_{next(_BUILD_IDS)}",
        skill_language=complete_sequences,
    )
    raw = constraints_to_dfa_from_graph(graph, bundle, on_unsupported="error")
    result = _with_operation_history(raw, vocabulary, max_operations) if annotate_history else raw
    if include_pattern:
        return result, project_skill_progress(raw, vocabulary)
    return result


@dataclass(frozen=True)
class PlanLanguage:
    """The compiled ``graph.py`` plan grammar of one vocabulary, with the states that can still end a plan."""
    vocabulary: PlanVocabulary
    graph: object
    bundle: object
    dfa: object
    live: frozenset

    @property
    def start(self):
        return self.dfa.start_state

    def advance(self, state, tokens):
        """The state after ``tokens`` (token strings), or ``None`` once no plan can be completed."""
        for token in tokens:
            state = self.dfa.step(state, self.vocabulary.label_for_token(token))
            if state not in self.live:
                return None
        return state

    def closes(self, state) -> bool:
        """The plan may end here (EOS is accepted)."""
        return self.dfa.is_accepting(self.dfa.step(state, self.vocabulary.eos_label))


def compile_plan_language(graph, bundle, vocabulary) -> PlanLanguage:
    """Compile a plan grammar graph (with its currently active LCs) and mark its live states."""
    from domiknows.generation import constraints_to_dfa_from_graph
    dfa = constraints_to_dfa_from_graph(graph, bundle, on_unsupported="error")
    predecessors = {}
    for (source, _label), target in dfa.transitions.items():
        predecessors.setdefault(target, set()).add(source)
    live, queue = set(dfa.accepting_states), deque(dfa.accepting_states)
    while queue:
        for source in predecessors.get(queue.popleft(), ()):
            if source not in live:
                live.add(source)
                queue.append(source)
    return PlanLanguage(vocabulary, graph, bundle, dfa, frozenset(live))


def profile_vocabulary(skill_arguments, max_entities: int) -> PlanVocabulary:
    """The plan vocabulary of a skill-argument table (no optional roles), in table order."""
    skill_arguments = tuple((skill, tuple(roles)) for skill, roles in dict(skill_arguments).items())
    return PlanVocabulary(
        skills=tuple(skill for skill, _roles in skill_arguments),
        argument_keys=tuple(sorted({role for _skill, roles in skill_arguments for role in roles})),
        skill_arguments=skill_arguments, max_entities=int(max_entities),
        domain_checksum="profile:" + hashlib.sha256(repr(skill_arguments).encode()).hexdigest()[:16],
    )


@lru_cache(maxsize=None)
def plan_language(skill_arguments: tuple, patterns: tuple, max_entities: int, max_operations: int) -> PlanLanguage:
    """The compiled plan grammar of a skill-argument table and pattern list (cached per process)."""
    vocabulary = profile_vocabulary(skill_arguments, max_entities)
    graph, bundle = create_plan_grammar_graph(vocabulary, patterns, max_operations=max_operations,
                                              graph_name=f"vlabench_profile_grammar_{next(_BUILD_IDS)}")
    return compile_plan_language(graph, bundle, vocabulary)


def compile_planner_dfa(graph, generation_bundle, world, vocabulary, *, max_operations: int = 12,
                        annotate_history: bool = True):
    """Intersect graph LCs with the complete language declared by the world."""
    from domiknows.generation.dfa.core import product_dfa, minimize_dfa

    from domiknows.generation.dfa.graph_discovery import analyze_generation_constraints
    from domiknows.generation.dfa._constraints import accept_all_dfa
    analyses = analyze_generation_constraints(graph, generation_bundle, on_unsupported="error")
    all_fragments = [dfa for result in analyses for dfa in result.dfas]
    graph_dfa = minimize_dfa(product_dfa(all_fragments)) if all_fragments else accept_all_dfa(generation_bundle.vocabulary)
    # Keep non-grammar LCs for request-specific grammar replacement.
    token_fragments = [dfa for result in analyses
                       if graph.logicalConstrains[result.lc_name] is not generation_bundle.planner_grammar
                       for dfa in result.dfas]
    token_dfa = product_dfa(token_fragments) if token_fragments else accept_all_dfa(generation_bundle.vocabulary)
    try:
        from .constraint_compiler import CompiledPlannerDFA, compile_world_constraints
    except ImportError:
        from constraint_compiler import CompiledPlannerDFA, compile_world_constraints
    program = compile_world_constraints(world)
    # History decorates states for optional completion bounds; it does not
    # define a restriction. Profiles without task-history rules can use the
    # identical compiled language without enumerating unused skill subsets.
    operation_dfa = (_with_operation_history(graph_dfa, vocabulary, max_operations)
                     if annotate_history else graph_dfa)
    # Preserve any explicit bounds/edits of this compiled policy when its
    # progress is also used to verify a materialized candidate plan.
    pattern_dfa = project_skill_progress(graph_dfa, vocabulary)
    grammar = product_dfa([token_dfa, operation_dfa])
    return CompiledPlannerDFA.from_dfa(grammar, program, world_constraint_bundle=world, token_dfa=token_dfa,
                                     max_operations=max_operations,
                                     operation_dfa=operation_dfa if annotate_history else None,
                                     pattern_dfa=pattern_dfa)


class ObservationPlanGrammar(ProductiveDFA):
    """Compiled plan syntax bound only to pointer IDs in the observation."""

    def __init__(self, grammar, vocabulary, entity_ids, *, completion_bound):
        self._unavailable = {
            vocabulary.label_for_token(f"obj:{index}")
            for index in range(vocabulary.max_entities) if index not in entity_ids
        }
        syntax = DFA(grammar.states, grammar.alphabet, grammar.transitions, grammar.start_state,
                     grammar.accepting_states, grammar.dead_states)
        super().__init__(syntax, completion_bound=completion_bound)
        self.alphabet = grammar.alphabet - self._unavailable
        self._device_tables = {}

    def device_table(self, label_count, device):
        from domiknows.generation.dfa.device_table import DeviceDFATable

        key = (label_count, device)
        if key not in self._device_tables:
            self._device_tables[key] = DeviceDFATable(self.base_dfa, label_count, device, blocked=self._unavailable)
        return self._device_tables[key]

    def step(self, state, symbol):
        if symbol in self._unavailable:
            return None
        return super().step(state, symbol)


def dfa_accepts_plan(dfa, bundle, plan, entity_table=None, *, world=None) -> bool:
    try:
        labels = [bundle.vocabulary.label_for_token(token) for token in plan_to_tokens(plan, entity_table, world=world)]
    except (KeyError, ValueError):
        return False
    if entity_table is not None:
        dfa = bind_vlabench_contextual_dfa(dfa, bundle.vocabulary, {"entities": entity_table})
    from domiknows.embodiedAgent.planning import accepts
    return bool(accepts(dfa, labels))


def _compiled_request_grammar(base_dfa, vocabulary, sequences):
    from domiknows.generation.dfa.core import product_dfa

    world = base_dfa.world_constraint_bundle
    if not sequences.allow_empty and frozenset(sequences.roots) == frozenset(world.subtask_patterns):
        return base_dfa
    cache = base_dfa.request_grammar_cache
    with _REQUEST_GRAMMAR_LOCK:
        if sequences in cache:
            cache.move_to_end(sequences)
            return cache[sequences]
        annotate = base_dfa.operation_dfa is not None
        operation_dfa, pattern_dfa = _domain_dfa(
            world, vocabulary, base_dfa.max_operations, sequences,
            include_pattern=True, annotate_history=annotate,
        )
        grammar = type(base_dfa).from_dfa(
            product_dfa([base_dfa.token_dfa, operation_dfa]), base_dfa.constraint_program,
            world_constraint_bundle=world, token_dfa=base_dfa.token_dfa,
            max_operations=base_dfa.max_operations, operation_dfa=operation_dfa if annotate else None,
            pattern_dfa=pattern_dfa,
        )
        cache[sequences] = grammar
        if len(cache) > 16:
            cache.popitem(last=False)
        return grammar


def bind_vlabench_contextual_dfa(base_dfa, vocabulary, context):
    """Bind explicit task and scene facts to compiled world constraints."""
    from test_regr.embodied_runtime import bind_native, require_world, reuse_bound
    if isinstance(base_dfa, ObservationPlanGrammar):
        if getattr(context, "get", lambda k: None)("safety_profile") == "safety-integrated":
            raise ValueError("A grammar-only policy cannot enforce integrated safety")
        require_world("vlabench")
        return base_dfa
    try:
        from .constraint_compiler import WorldConstraintDFA
        from .task_policy import task_requirements
    except ImportError:
        from constraint_compiler import WorldConstraintDFA
        from task_policy import task_requirements
    from domiknows.generation.dfa.predicate_monitor import find_predicate_monitor
    if find_predicate_monitor(base_dfa) is not None:
        return reuse_bound("vlabench", base_dfa, context)
    if not hasattr(base_dfa, "constraint_program"):
        raise TypeError("VLABench binding requires a compiled world constraint program")
    get = context.get if isinstance(context, Mapping) else lambda k, default=None: getattr(context, k, default)
    entities = get("entity_table") or get("entities") or ()
    from dataclasses import replace
    try:
        from .task_policy import request_sequences
    except ImportError:
        from task_policy import request_sequences
    world = base_dfa.world_constraint_bundle
    requirements = task_requirements(context, world, entities)
    sequences = request_sequences(world, base_dfa.max_operations, requirements)
    requirements = replace(requirements, allowed_sequences=sequences)
    grammar = _compiled_request_grammar(base_dfa, vocabulary, sequences)
    policy=WorldConstraintDFA(grammar, vocabulary, world, base_dfa.constraint_program, entities,
                              requirements=requirements, rule_revision=get("rule_revision"))
    from test_regr.VLABenchAgentInterface.planner_context import planner_context
    from domiknows.embodiedAgent.guidance import PointerGuide, role_hints
    from .semantics import entity_mapping
    from .knowledge import DEFAULT_TASK_KNOWLEDGE
    import re
    task = requirements.task or ""
    base = re.sub(r"_(common_sense|semantic|spatial)$", "", task)
    base = {"insert_bloom_flower": "insert_flower", "select_nth_largest_poker": "select_poker"}.get(base, base)
    variant = ()
    if task and not requirements.expected_skills and not requirements.schema and not requirements.chosen_patterns:
        knowledge = getattr(world, "task_knowledge", None) or DEFAULT_TASK_KNOWLEDGE
        variant = knowledge.expected(base, "compact") or ()
        if base == "select_billiards" and knowledge is DEFAULT_TASK_KNOWLEDGE:
            variant = ("pick", "place")
    roles = role_hints(get("instruction", ""), entity_mapping(entities)) if task and not requirements.schema else {}
    policy.decision_guide = PointerGuide(vocabulary, requirements.instruction_hint, roles=roles, sequence=variant)
    policy.research_context=planner_context("vlabench",context)
    if getattr(getattr(world,"research_config",None),"enabled",False):
        policy.research_context.setdefault("research_config",world.research_config.as_dict())
    from .research.config import observation_context
    policy.research_context=observation_context(policy.research_context,world.research_config)
    return bind_native("vlabench", policy, vocabulary, world, context)
