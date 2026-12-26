"""Ablate, restore and re-evaluate one downstream consumer per new equation."""
from dataclasses import replace
from types import SimpleNamespace
import json
from pathlib import Path
from domiknows.embodiedAgent.binding_lcs import ready, history_complete
from domiknows.embodiedAgent.interval_lcs import resource
from domiknows.embodiedAgent.obligations import ablate
from domiknows.generation.grounded_facts import PlanningFacts, Operation
from test_regr.EmbodiedAgentInterface.observed_reward import explicit_goal, score_observed_eai_goal, _combine
from test_regr.EmbodiedAgentInterface.test.test_grounded_constraints import ENTITIES, build_eai_world_graph
from test_regr.VLABenchAgentInterface.semantics import PlanSemantics
from test_regr.VLABenchAgentInterface.world_domain import SKILL_ARGUMENTS
from test_regr.VLABenchAgentInterface.task_policy import request_sequences
from test_regr.VLABenchAgentInterface.visibility import reference_is_candidate

results = {}


def probe(name, evaluate, expected, removed):
    before = evaluate()
    with ablate(name):
        disabled = evaluate()
    after = evaluate()
    assert before == after == expected and disabled == removed and disabled != before, (
        name, before, disabled, after)
    results[name] = dict(active=before, disabled=disabled, restored=after)


world = build_eai_world_graph("interval_ablation", include_default_constraints=True)
def score(text):
    goal = replace(explicit_goal(text, ENTITIES, {}, {}), positive=frozenset({
        ("holds_rh", "character", "cup"), ("pourable", "cup")}))
    return score_observed_eai_goal(["open", "apple", "pour", "bowl"], goal, world_bundle=world)["is_success"]


for rule in ("suffix_scope", "negative_context"):
    probe(rule, lambda: score("not (POUR(cup, bowl) or READ(apple)) then INSIDE(cup, bowl)"), False, True)
probe("covered", lambda: score("not POUR(apple, bowl)"), True, False)
probe("event_identity", lambda: score("POUR(cup, bowl)"), True, False)
probe("possible_truth", lambda: _combine("forn", (None,), 1), None, False)
probe("count_excluded", lambda: _combine("forn", (True, True, None), 1), False, None)
probe("domain_member", lambda: reference_is_candidate(0, "pick", "target_entity_name", {0: "apple"},
      {("pick", "target_entity_name"): {0}})[1], True, False)

sem = PlanSemantics(("apple", "bowl"), SKILL_ARGUMENTS)
initial = replace(sem.initial_state(), subtask_destinations=("bowl",))
def picked():
    return sem.advance(initial, "pick", {"target_entity_name": 0})

for rule in ("event_visible", "record_role", "ordered_event", "transition_commit"):
    probe(rule, lambda: "apple" in picked().visited_picks, True, False)
probe("reset_history", lambda: "bowl" in picked().subtask_destinations, False, True)
probe("count_met", lambda: history_complete(2, 2, ["pick", "pick"], ["pick", "pick"]), True, False)
probe("binding_ready", lambda: ready(None, "apple", True), False, True)
plan = PlanningFacts.parse({"initial_state": {"held": {"right": "cup"}},
                            "destinations": {"cup": "bowl"}}, entities=ENTITIES)
move = Operation("place", "cup", "apple", requires_held=True, release=True)
probe("valid_requirement", lambda: plan.evaluate(plan.initial, move)[0] == plan.initial, True, False)
probe("resource_proven", lambda: resource(True, True, True, True, strict=True), True, False)
probe("resource_allowed", lambda: resource(True, False, False, False, strict=True), False, True)


def can_resume():
    req = SimpleNamespace(planning=plan, expected_skills=None, schema=None,
                          sequence_complete=lambda n: True, required_skills=(), min_operations=0,
                          press_answer=None, chosen_patterns=())
    language = request_sequences(SimpleNamespace(subtask_patterns=(("pick", "place"),)), 3, req)
    return language.advance(language.start, "place") is not None


probe("resume_pick", can_resume, True, False)
assert len(results) == 18
Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2))
print(len(results), "downstream decisions changed and restored")
