import json
from dataclasses import replace
from pathlib import Path

import pytest

from domiknows.generation.grounded_facts import FactState
from domiknows.generation.rule_revision import (
    ActionSchema, GroundedAction, Literal, Outcome, PredicateSchema,
    Rule, RuleDomain, RuleEdit, RuleRevisionEngine, TransitionEvidence,
)
from test_regr.embodied_rule_revision import EAI_RULE_DOMAIN, VLABENCH_RULE_DOMAIN, observe_articulation


def facts(positive=(), negative=()):
    return FactState(frozenset(positive), frozenset(negative))


def sample(domain, action, prefix, *, effect=False):
    result = []
    for index in range(3):
        entity = f"container_{index}"
        closed = facts([("closed", entity), ("openable", entity)], [("locked", entity)])
        opened = facts([("open", entity), ("openable", entity)], [("locked", entity)])
        locked = facts([("closed", entity), ("locked", entity), ("openable", entity)])
        blocked = facts([("closed", entity)], [("openable", entity), ("locked", entity)])
        second = (locked, locked, Outcome.APPLIED) if effect else (opened, opened, Outcome.PRECONDITION_REJECTED)
        for step, (before, after, outcome) in enumerate((
            (closed, opened, Outcome.APPLIED), second, (blocked, blocked, Outcome.PRECONDITION_REJECTED),
        )):
            result.append(observe_articulation(
                domain, episode_id=f"{prefix}-{index}", step_id=step, action=action, entity=entity,
                before=before, after=after, outcome=outcome, provenance="fixture simulator observations",
            ))
    return tuple(result)


def learn(domain, action, regression):
    engine = RuleRevisionEngine(domain)
    for phase in ("precondition", "effect"):
        before = engine.active
        discovery = sample(domain, action, f"{phase}-discovery", effect=phase == "effect")
        held_out = sample(domain, action, f"{phase}-held-out", effect=phase == "effect")
        current = engine.revise(discovery, held_out, lambda candidate: regression(candidate, phase))
        assert current.version == before.version + 1
        assert len(engine.history[-1].supporting) == 3
    assert any(rule.action == action and rule.effect is None for rule in current.rules)
    assert next(rule for rule in current.rules if rule.id == f"{action}:open").conditions
    return current


def test_eai_revises_preconditions_and_effects_in_observed_plan_replay():
    from test_regr.EmbodiedAgentInterface.observed_reward import prepare_observed_eai_goal, score_observed_eai_goal
    from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph
    from test_regr.EmbodiedAgentInterface.test.test_grounded_constraints import encode, policy_for

    world = build_eai_world_graph(include_default_constraints=True)

    def score(snapshot, labels, initial):
        row = {"tl_goal": "open(fridge)", "transition_model": f"""(define (problem revision)
            (:domain virtualhome) (:objects fridge cabinet - object)
            (:init (can_open fridge) (can_open cabinet) {initial}) (:goal (open fridge)))"""}
        goal = prepare_observed_eai_goal(row, world_bundle=world)
        return score_observed_eai_goal(labels, goal, world_bundle=world, rule_revision=snapshot)["is_success"]

    def regression(snapshot, phase):
        initial = "(closed fridge) (closed cabinet) (not (locked fridge)) (not (locked cabinet))"
        outcomes = [
            score(snapshot, ["open", "fridge"], initial),
            score(snapshot, ["open", "cabinet", "open", "fridge"], initial),
            not score(snapshot, ["open", "cabinet"], initial),
            not score(snapshot, ["open", "fridge"], "(open fridge) (not (locked fridge))"),
            score(snapshot, ["open", "fridge"], "(closed fridge) (locked fridge)") == (phase == "precondition"),
        ]
        for initial, locked, expected in (("closed", False, True), ("open", False, False),
                                          ("closed", True, phase == "precondition")):
            lock = ("locked", "cooler")
            policy, vocabulary = policy_for(world, {
                "initial_state": {"positive": [(initial, "cooler")] + ([lock] if locked else []),
                                  "negative": [] if locked else [lock]},
                "entity_properties": {"cooler": {"openable": True}},
                "goals": {"positive": [("open", "cooler")]},
            }, rule_revision=snapshot)
            outcomes.append(policy.accepts(encode(vocabulary, ("open", "cooler"))) == expected)
        return all(outcomes)

    learn(EAI_RULE_DOMAIN, "open", regression)


def test_vlabench_revises_preconditions_and_effects_in_decoding_and_verification():
    from test_regr.VLABenchAgentInterface.graph import plan_to_tokens
    from test_regr.VLABenchAgentInterface.training import build_constraint_runtime
    from test_regr.VLABenchAgentInterface.world_graph import materialize_plan, verify_plan_constraints

    entities = ("apple", "cooler")
    runtime = build_constraint_runtime(max_entities=2, max_operations=2, name_prefix="revision_vla")
    plan = [{"name": "pick", "params": {"target_entity_name": 0}},
            {"name": "open_door", "params": {"target_entity_name": 1}}]
    labels = tuple(runtime.vocabulary.label_for_token(token) for token in
                   plan_to_tokens(plan, entities, world=runtime.world_bundle))

    def check(snapshot, initial, *, locked=False, protected=False, openable=True):
        planning_facts = {
            "initial_state": {"positive": [(initial, "cooler")] + ([("locked", "cooler")] if locked else []),
                              "negative": [] if locked else [("locked", "cooler")]},
            "goals": {"positive": [("open", "cooler")]},
            "entity_properties": {"cooler": {"openable": openable}},
            "protected_entities": ["cooler"] if protected else [],
        }
        context = {"entities": entities, "planning_facts": planning_facts, "rule_revision": snapshot}
        policy = runtime.dfa_for("vlabench", context)
        root = materialize_plan(plan, entities, runtime.world_bundle, task_context=context, policy=policy)
        verification = verify_plan_constraints(root, runtime.world_bundle)
        accepted = policy.accepts(labels)
        assert accepted == (verification.score == 1.0)
        return accepted

    def regression(snapshot, phase):
        return all((
            check(snapshot, "closed"),
            not check(snapshot, "open"),
            not check(snapshot, "closed", protected=True),
            not check(snapshot, "closed", openable=False),
            check(snapshot, "closed", locked=True) == (phase == "precondition"),
        ))

    learn(VLABENCH_RULE_DOMAIN, "open_door", regression)


def test_unknown_failure_disjoint_evidence_and_versioned_activation():
    domain = EAI_RULE_DOMAIN
    engine = RuleRevisionEngine(domain)
    active = engine.active
    discovery = sample(domain, "open", "learn")
    held_out = sample(domain, "open", "test")
    edit = engine.propose(active, discovery)[0]
    with pytest.raises(ValueError, match="disjoint"):
        engine.validate(active, edit, discovery, lambda _: True)
    rejected = next(row for row in held_out if row.outcome == Outcome.PRECONDITION_REJECTED)
    unknown = replace(rejected, episode_id="unknown", outcome=Outcome.OTHER_FAILURE)
    predicted = replace(rejected, episode_id="predicted", observed=False)
    no_observed_guard = replace(rejected, episode_id="occluded", before=FactState())
    needs_more = engine.validate(active, edit, (unknown, predicted, no_observed_guard), lambda _: True)
    assert not needs_more.passed and not needs_more.supporting
    assert set(needs_more.unknown) == {unknown.id, predicted.id, no_observed_guard.id}
    same_episode = tuple(replace(row, episode_id="one", step_id=i) for i, row in enumerate(held_out))
    assert not engine.validate(active, edit, same_episode, lambda _: True).passed
    assert not engine.validate(active, edit, held_out, lambda _: False).passed
    report = engine.validate(active, edit, held_out, lambda _: True)
    with pytest.raises(ValueError, match="passing report"):
        engine.activate(replace(report), 0)
    assert engine.activate(report, 0).version == 1
    with pytest.raises(ValueError, match="stale"):
        engine.activate(report, 0)
    assert engine.rollback(0, expected_version=1).rules == active.rules
    assert engine.active.version == 2


def test_protected_rules_and_conflicting_effect_aliases():
    action = ActionSchema("move", ("object", "object"))
    predicate = PredicateSchema("present", ("object",))
    left, right = Literal("present", (0,)), Literal("present", (1,), False)
    protected = Rule("protected", "move", effect=left)
    domain = RuleDomain("test", (action,), (predicate,), (protected,))
    engine = RuleRevisionEngine(domain)
    source = frozenset({"discovery"})
    with pytest.raises(ValueError, match="protected"):
        engine.validate(engine.active, RuleEdit("move", "protected", None, source), (), lambda _: True)
    conflict = Rule("alias", "move", effect=right, revisable=True)
    report = engine.validate(engine.active, RuleEdit("move", conflict.id, conflict, source), (), lambda _: True)
    action_alias = GroundedAction("move", ("parcel", "parcel"))
    assert report.candidate.effects(action_alias, FactState()).truth(("present", "parcel")) is True
    with pytest.raises(ValueError, match="incompatible predicate signature"):
        RuleDomain("typed", (ActionSchema("move", ("location",)),), (predicate,), (protected,))


def test_remove_effect_uses_frame_and_ignores_missing_post_state():
    action = "open"
    engine = RuleRevisionEngine(EAI_RULE_DOMAIN)
    active = engine.active
    before = facts([("closed", "cabinet")], [("open", "cabinet")])
    discovery = [TransitionEvidence("learn", 0, GroundedAction(action, ("cabinet",)), before, before,
                                    Outcome.APPLIED, "simulator observation")]
    edit = next(edit for edit in engine.propose(active, discovery) if edit.replacement is None)
    rows = [replace(discovery[0], episode_id=f"check-{i}") for i in range(3)]
    missing = [replace(row, after=FactState()) for row in rows]
    report = engine.validate(active, edit, missing, lambda _: True)
    assert report.unknown == tuple(row.id for row in rows) and not report.passed
    report = engine.validate(active, edit, rows, lambda _: True)
    assert report.passed
    new = engine.activate(report, 0)
    assert new.effects(rows[0].action, before) == FactState()
    assert before.truth(("open", "cabinet")) is False


def test_add_negative_effect_over_binary_predicate():
    domain = RuleDomain("transfer", (ActionSchema("lift", ("object", "surface")),),
                        (PredicateSchema("on", ("object", "surface")),))
    engine = RuleRevisionEngine(domain)
    action = GroundedAction("lift", ("parcel", "table"))
    fact = ("on", "parcel", "table")
    row = TransitionEvidence("discovery", 0, action, facts([fact]), facts(negative=[fact]),
                             Outcome.APPLIED, "simulator observation")
    held_out = [replace(row, episode_id=f"check-{i}") for i in range(3)]
    revised = engine.revise([row], held_out, lambda rules: rules.effects(action, row.before).truth(fact) is False)
    assert revised.version == 1
    assert revised.effects(action, row.before).negative == {fact}


def test_unknown_baseline_guard_does_not_hide_a_new_contradiction():
    target = ("object",)
    rule = Rule("move:result", "move", (Literal("ready", (0,)),), Literal("moved", (0,)), True)
    domain = RuleDomain("guards", (ActionSchema("move", target),),
                        (PredicateSchema("ready", target, writable=False), PredicateSchema("moved", target)),
                        (rule,))
    engine = RuleRevisionEngine(domain)
    edited = RuleEdit("move", rule.id, replace(rule, conditions=()), frozenset({"discovery"}))
    action = GroundedAction("move", ("parcel",))
    moved, ready = ("moved", "parcel"), ("ready", "parcel")
    support = TransitionEvidence("support", 0, action, facts(negative=[moved, ready]), facts([moved]),
                                 Outcome.APPLIED, "simulator observation")
    held_out = [replace(support, episode_id=f"held-out-{i}") for i in range(3)]
    before = facts(negative=[moved])
    contradiction = replace(support, episode_id="occluded", before=before, after=before)
    report = engine.validate(engine.active, edited, (*held_out, contradiction), lambda _: True)
    assert len(report.supporting) == 3
    assert report.counterexamples == (contradiction.id,) and not report.passed


def test_dedicated_audit_log_correlates_revision_evidence_and_versions(tmp_path):
    log = tmp_path / "logs" / "rule-revision.jsonl"
    engine = RuleRevisionEngine(EAI_RULE_DOMAIN, audit_log=log)
    active = engine.active
    discovery = sample(EAI_RULE_DOMAIN, "open", "discover")
    held_out = sample(EAI_RULE_DOMAIN, "open", "held-out")
    edit = engine.propose(active, discovery)[0]
    with pytest.raises(ValueError, match="disjoint"):
        engine.validate(active, edit, discovery, lambda _: True)
    failed = engine.validate(active, edit, held_out, lambda _: False)
    with pytest.raises(ValueError, match="passing report"):
        engine.activate(failed, 0)
    report = engine.validate(active, edit, held_out, lambda _: True)
    engine.activate(report, 0)
    with pytest.raises(ValueError, match="stale"):
        engine.activate(report, 0)
    engine.rollback(0, expected_version=1)

    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert {record["run_id"] for record in records} == {records[0]["run_id"]}
    assert [record["sequence"] for record in records] == list(range(1, len(records) + 1))
    assert records[0]["event"] == "initialized" and records[0]["version"] == 0
    revision_id = records[1]["revision_id"]
    trace = [record for record in records if record.get("revision_id") == revision_id]
    assert [record["event"] for record in trace] == [
        "proposed", "validation_error", "validated", "activation_rejected", "validated", "activated",
        "activation_rejected",
    ]
    assert trace[0]["edit"]["after"]["conditions"]
    assert trace[1]["stage"] == "inputs" and "disjoint" in trace[1]["error"]
    assert trace[2]["regression_passed"] is False
    assert trace[4]["supporting"] == [list(case) for case in report.supporting]
    assert trace[4]["provenance"] == [[list(case), source] for case, source in report.provenance]
    assert trace[5]["version"] == 1 and trace[6]["reason"] == "stale_version"
    rollback = records[-1]
    assert (rollback["event"], rollback["baseline_version"], rollback["restored_from"], rollback["version"]) == (
        "rolled_back", 1, 0, 2,
    )
    RuleRevisionEngine(VLABENCH_RULE_DOMAIN, audit_log=log)
    appended = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    assert appended["domain"] == VLABENCH_RULE_DOMAIN.name and appended["run_id"] != records[0]["run_id"]


def test_audit_write_failure_prevents_publication(tmp_path, monkeypatch):
    log = tmp_path / "rule-revision.jsonl"
    engine = RuleRevisionEngine(EAI_RULE_DOMAIN, audit_log=log)
    active = engine.active
    edit = engine.propose(active, sample(EAI_RULE_DOMAIN, "open", "discover"))[0]
    report = engine.validate(active, edit, sample(EAI_RULE_DOMAIN, "open", "held-out"), lambda _: True)
    path_open = Path.open

    def fail_audit(path, *args, **kwargs):
        if path == log:
            raise OSError("audit file unavailable")
        return path_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_audit)
    with pytest.raises(OSError, match="audit file unavailable"):
        engine.activate(report, 0)
    assert engine.active is active and engine.history == ()
