from dataclasses import replace
import json
from pathlib import Path

import pytest

from domiknows.generation.grounded_facts import FactState
from domiknows.generation.rule_revision import (
    ActionSchema, ActionTemplate, EvidenceRef, ExecutorRegistration, ExtensionChecks, GroundedAction,
    Literal, Outcome, PredicateDefinition, PredicateDiscovery, PredicateEdit, PredicateExample, PredicateSchema,
    ProtectedEdit, RevisionPolicy, Rule, RuleDomain, RuleEdit, RuleRevisionEngine, SkillDefinition, SkillDiscovery,
    SkillEdit, SkillExample, TaskEdit, TraceExample, TransitionEvidence,
)
from test_regr.embodied_rule_revision import EAI_RULE_DOMAIN, VLABENCH_RULE_DOMAIN


DISCOVERY = frozenset({"discovery"})


def fact_state(*positive, negative=()):
    return FactState(frozenset(positive), frozenset(negative))


def ref(index):
    return EvidenceRef(f"held-{index}", "case", "independent fixture")


def policy(*grants, revision=1, **options):
    return RevisionPolicy(revision, frozenset(grants), **options)


def compiled(candidate, edit):
    return ExtensionChecks(lambda: True)


def accepted(_):
    return True


def automatically(engine, edit, evidence, compiler=compiled):
    return engine.revise((), (), accepted, extensions=(edit,),
                         extension_held_out={(edit.kind, edit.key): evidence}, compile_extension=compiler)


def test_predicate_mining_provider_and_policy_recheck():
    domain = RuleDomain("logic", (ActionSchema("pick", ("entity",)),),
                        (PredicateSchema("ready", ("entity",), False),))
    schema = PredicateSchema("eligible", ("entity",), False)
    state = fact_state(("ready", "cup"), negative=[("ready", "plate")])
    held = tuple(PredicateExample(ref(i), (entity,), state, expected)
                 for i, (entity, expected) in enumerate((("cup", True), ("plate", False),
                                                        ("cup", True), ("mug", None))))
    discovery = tuple(replace(row, ref=EvidenceRef("discovery", str(i), "labeled discovery"))
                      for i, row in enumerate(held))
    engine = RuleRevisionEngine(domain)
    active = engine.active
    mined, = engine.propose(active, extensions=(PredicateDiscovery(schema, discovery),))
    assert not engine.validate(active, mined, held, accepted, compile_extension=compiled).passed
    engine.set_extension_policy(policy(("predicate", None)))
    report = engine.validate(active, mined, held, accepted, compile_extension=compiled)
    assert report.passed and report.unknown == (held[-1].ref.id,)
    assert report.policy_revision == 1
    engine.set_extension_policy(policy(("predicate", None), revision=2))
    with pytest.raises(ValueError, match="policy changed"):
        engine.activate(report, active.version)
    revised = automatically(engine, mined, held)
    assert revised.fact_truth(("eligible", "plate"), state) is False
    assert revised.fact_truth(("eligible", "mug"), state) is None
    cycle = replace(mined, definition=PredicateDefinition(schema, (Literal("eligible", (0,)),)))
    assert "cyclic" in engine.validate(revised, cycle, held, accepted, compile_extension=compiled).reason

    provider = PredicateEdit(PredicateDefinition(schema, provider="ready_sensor"), discovery_episodes=DISCOVERY)
    provider_engine = RuleRevisionEngine(domain, policy=policy(("predicate", None), providers={"ready_sensor"}),
                                         providers={"ready_sensor": lambda args, facts: facts.truth(("ready", *args))})
    bad_entity = replace(held[1], expected=True)
    failed = provider_engine.validate(provider_engine.active, provider, (held[0], bad_entity, *held[2:]),
                                      accepted, compile_extension=compiled)
    assert failed.counterexamples == (bad_entity.ref.id,)
    assert automatically(provider_engine, provider, held).version == 1


def test_direct_and_indirect_protected_edits_and_rollback(tmp_path):
    literal = Literal("ready", (0,))
    rule = Rule("pick:protected", "pick", (literal,))
    action = GroundedAction("pick", ("cup",))
    domain = RuleDomain("protected", (ActionSchema("pick", ("entity",)),),
                        (PredicateSchema("ready", ("entity",), False), PredicateSchema("signal", ("entity",), False)),
                        (rule,))
    path = tmp_path / "extended.jsonl"
    engine = RuleRevisionEngine(domain, audit_log=path, policy=policy(("predicate", None), ("protected", None)))
    edit = PredicateEdit(PredicateDefinition(domain.predicates[0], (Literal("signal", (0,)),)),
                         discovery_episodes=DISCOVERY)
    assert "protected dependency" in engine.validate(engine.active, edit, (), accepted, compile_extension=compiled).reason
    direct = ProtectedEdit(RuleEdit("pick", rule.id, None, DISCOVERY), discovery_episodes=DISCOVERY)
    assert "unauthorized" in engine.validate(engine.active, direct, (), accepted, compile_extension=compiled).reason
    engine.set_extension_policy(policy(("predicate", None), ("protected", None), revision=2,
                                       protected_edits={(rule.id, "remove"), (rule.id, "predicate_dependency")}))
    held = tuple(PredicateExample(ref(i), (item,), fact_state(("signal", "cup"), negative=[("signal", "plate")]), expected)
                 for i, (item, expected) in enumerate((("cup", True), ("plate", False), ("cup", True))))
    assert automatically(engine, edit, held).version == 1
    state = fact_state(negative=[("signal", "cup")])
    assert engine.active.applicability(action, state) is False
    transitions = tuple(TransitionEvidence(f"protected-{i}", 0, action, state, state, Outcome.APPLIED, "observed")
                        for i in range(3))
    blocked = engine.validate(engine.active, direct, transitions, accepted,
                              compile_extension=lambda *_: ExtensionChecks(lambda: False))
    assert not blocked.passed and "invariant or agent regression failed" == blocked.reason
    assert automatically(engine, direct, transitions).version == 2
    with pytest.raises(ValueError, match="protected"):
        engine.validate(engine.active, RuleEdit("pick", rule.id, replace(rule, revisable=True), DISCOVERY),
                        transitions, accepted)
    restored = engine.rollback(0, expected_version=2)
    assert restored.rules == (rule,) and not restored.extensions.predicates
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert any(event["event"] == "activated" and event["policy_revision"] == 2 for event in events)
    assert events[-1]["restored_from"] == 0


def test_eai_revises_and_scores_both_temporal_task_goals():
    from test_regr.EmbodiedAgentInterface.observed_reward import prepare_observed_eai_goal, score_versioned_eai_goal
    from test_regr.EmbodiedAgentInterface.revision import compile_revision
    from test_regr.EmbodiedAgentInterface.test.test_grounded_constraints import encode, policy_for
    from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph

    world = build_eai_world_graph(include_default_constraints=True)
    original = "open(cooler) then closed(cooler)"
    revised = "open(bowl) then closed(bowl)"
    scene = {"tl_goal": original, "transition_model": """(define (problem goals) (:domain virtualhome)
        (:objects cooler bowl cup - object) (:init (closed cooler) (closed bowl) (closed cup)
        (can_open cooler) (can_open bowl) (can_open cup)) (:goal (closed cooler)))"""}
    observed = prepare_observed_eai_goal(scene, world_bundle=world)
    before = FactState(observed.positive, observed.negative)
    plans = ((True, (("open", "bowl"), ("close", "bowl"))),
             (True, (("open", "cup"), ("open", "bowl"), ("close", "bowl"))),
             (False, (("open", "cooler"), ("close", "cooler"))),
             (False, (("close", "bowl"), ("open", "bowl"))))
    evidence = tuple(TraceExample(ref(i), tuple(GroundedAction(name, (entity,)) for name, entity in actions), before, ok)
                     for i, (ok, actions) in enumerate(plans))

    def decoder(candidate, labels, goal):
        monitor, vocabulary = policy_for(world, goal.policy_context()["planning_facts"], rule_revision=candidate)
        return monitor.accepts(encode(vocabulary, labels))

    def compiler(candidate, edit):
        return compile_revision(candidate, edit, scenes={row.ref.episode_id: scene for row in evidence},
                                world_bundle=world, decoder=decoder, max_actions=3, invariants=accepted)

    edit = TaskEdit("drawer", "task_goal", original, revised, discovery_episodes=DISCOVERY)
    engine = RuleRevisionEngine(EAI_RULE_DOMAIN, policy=policy(("task_goal", "other")))
    assert automatically(engine, edit, evidence, compiler).version == 0
    engine.set_extension_policy(policy(("task_goal", "drawer"), revision=2))
    snapshot = automatically(engine, edit, evidence, compiler)
    assert snapshot.version == 1, engine.validation_history[-1].reason
    scored = score_versioned_eai_goal(("open", "bowl", "close", "bowl"), scene, world_bundle=world,
                                      rule_revision=snapshot, task_scope="drawer")
    assert not scored["original_goal_success"] and scored["revised_goal_success"]
    from test_regr.JointEmbodiedAgentInterface.utils.planner_context import planner_context

    context = planner_context("eai", scene, context={"rule_revision": snapshot, "rule_task_scope": "drawer"})
    assert context["goal"] == revised
    assert planner_context("eai", context)["goal"] == revised


def test_vlabench_revises_sequence_in_decoder_and_verifier():
    from test_regr.VLABenchAgentInterface.revision import compile_revision

    engine = RuleRevisionEngine(VLABENCH_RULE_DOMAIN)
    opened = GroundedAction("open_door", ("cooler",))
    pick = GroundedAction("pick", ("apple",))
    close = GroundedAction("close_door", ("cooler",))
    before = fact_state(("closed", "cooler"), ("closed", "cabinet"))
    evidence = tuple(TraceExample(ref(i), actions, before, ok) for i, (actions, ok) in enumerate((
        ((opened,), True), ((GroundedAction("open_door", ("cabinet",)),), True),
        ((pick, opened), False), ((close,), False),
    )))
    edit = TaskEdit("arrange", "sequence", ("pick", "open_door"), ("open_door",), discovery_episodes=DISCOVERY)

    def compiler(candidate, proposal):
        return compile_revision(candidate, proposal,
                                context={"entities": ("apple", "cooler", "cabinet"), "rule_task_scope": "arrange",
                                         "task_skill_sequence": edit.original},
                                max_operations=2, invariants=accepted)

    assert automatically(engine, edit, evidence, compiler).version == 0
    engine.set_extension_policy(policy(("sequence", "arrange")))
    assert automatically(engine, edit, evidence, compiler).version == 1, engine.validation_history[-1].reason
    unreachable = replace(edit, replacement=("open_door", "open_door", "open_door"))
    assert not engine.validate(engine.active, unreachable, evidence, accepted, compile_extension=compiler).passed


def test_vlabench_registers_and_dispatches_primitive_and_mines_composed_skill():
    from test_regr.VLABenchAgentInterface.revision import compile_revision

    roles = ("entity",)
    native_open, native_close = (GroundedAction(name, ("cooler",)) for name in ("open_door", "close_door"))
    closed = fact_state(("openable", "cooler"), negative=[("open", "cooler")])
    opened = closed.update(positive=[("open", "cooler")])
    locked = closed.update(positive=[("locked", "cooler")])
    blocked = closed.update(negative=[("openable", "cooler")])

    def primitive(action, facts):
        assert action.name == "unseal"
        if facts.truth(("locked", "cooler")):
            return Outcome.OTHER_FAILURE, facts
        return Outcome.APPLIED, facts.update(positive=[("open", "cooler")])

    def native(action, facts):
        if action == native_open:
            return Outcome.APPLIED, facts.update(positive=[("open", "cooler")], negative=[("closed", "cooler")])
        assert action == native_close
        return Outcome.APPLIED, facts.update(positive=[("closed", "cooler")], negative=[("open", "cooler")])

    primitive_schema = ActionSchema("unseal", roles)
    primitive_def = SkillDefinition(primitive_schema, executor="fixture-unseal", rules=(
        Rule("unseal:capability", "unseal", (Literal("openable", (0,)),)),
        Rule("unseal:effect", "unseal", effect=Literal("open", (0,))),
    ))
    edit = SkillEdit(primitive_def, discovery_episodes=DISCOVERY)
    action = GroundedAction("unseal", ("cooler",))
    evidence = (SkillExample(ref(0), action, closed, opened, Outcome.APPLIED, (action,)),
                SkillExample(ref(1), action, blocked, blocked, Outcome.PRECONDITION_REJECTED),
                SkillExample(ref(2), action, locked, locked, Outcome.OTHER_FAILURE, (action,)))
    engine = RuleRevisionEngine(VLABENCH_RULE_DOMAIN, policy=policy(("skill", None)),
                                executors={"fixture-unseal": ExecutorRegistration(roles, primitive)})

    def compiler(candidate, proposal):
        return compile_revision(candidate, proposal, context={"entities": ("cooler",)}, max_operations=2,
                                invariants=accepted, native_executor=native)

    assert automatically(engine, edit, evidence, compiler).version == 0
    assert "executor is unauthorized" in engine.validation_history[-1].reason
    engine.set_extension_policy(policy(("skill", None), revision=2, executors={"fixture-unseal", "missing"}))
    missing = replace(edit, definition=replace(primitive_def, executor="missing"))
    assert "unavailable" in engine.validate(engine.active, missing, evidence, accepted, compile_extension=compiler).reason
    assert automatically(engine, edit, evidence, compiler).version == 1, engine.validation_history[-1].reason
    schema = ActionSchema("open_and_close", roles)
    composed = GroundedAction(schema.name, ("cooler",))
    after = native(native_close, native(native_open, closed)[1])[1]
    cases = tuple(SkillExample(ref(i), composed, closed, after, Outcome.APPLIED, (native_open, native_close)) for i in range(3))
    discovery = tuple(replace(row, ref=EvidenceRef(f"discover-{i}", "case", "independent discovery"))
                      for i, row in enumerate(cases))
    macro, = engine.propose(engine.active, extensions=(SkillDiscovery(schema, discovery),))
    snapshot = automatically(engine, macro, cases, compiler)
    assert snapshot.version == 2, engine.validation_history[-1].reason
    assert snapshot.expand(composed) == (native_open, native_close)
    cycle = SkillEdit(SkillDefinition(ActionSchema("cycle", roles), (ActionTemplate("cycle", (0,)),)),
                      discovery_episodes=DISCOVERY)
    assert "cyclic" in engine.validate(snapshot, cycle, cases, accepted, compile_extension=compiler).reason


def test_extension_audit_write_failure_and_stale_report(tmp_path, monkeypatch):
    path = tmp_path / "audit.jsonl"
    domain = RuleDomain("predicate", (), (PredicateSchema("seen", ("entity",), False),))
    engine = RuleRevisionEngine(domain, audit_log=path, policy=policy(("predicate", None)))
    schema = PredicateSchema("known", ("entity",), False)
    edit = PredicateEdit(PredicateDefinition(schema, (Literal("seen", (0,)),)), discovery_episodes=DISCOVERY)
    evidence = tuple(PredicateExample(ref(i), ("cup",), fact_state(("seen", "cup")) if value else
                                      fact_state(negative=[("seen", "cup")]), value)
                     for i, value in enumerate((True, False, True)))
    active = engine.active
    report = engine.validate(active, edit, evidence, accepted, compile_extension=compiled)
    assert report.passed
    path_open = Path.open

    def fail(path_to_open, *args, **kwargs):
        if path_to_open == path:
            raise OSError("trace unavailable")
        return path_open(path_to_open, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", fail)
        with pytest.raises(OSError, match="trace unavailable"):
            engine.activate(report, 0)
    assert engine.active is active
    engine.activate(report, 0)
    with pytest.raises(ValueError, match="stale"):
        engine.activate(report, 0)
