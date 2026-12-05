from dataclasses import replace
import json

import pytest

from domiknows.generation.grounded_facts import FactState
from domiknows.generation.rule_revision import (
    ActionSchema, ActionTemplate, CertaintyEdit, CertaintyEvidence, CertaintyTarget, EffectConflict,
    EvidenceRef, ExtensionChecks, GroundedAction, Literal, Outcome, PredicateDefinition, PredicateEdit,
    PredicateExample, PredicateSchema, ProtectedEdit, RevisionPolicy, Rule, RuleDomain, RuleEdit,
    RuleRevisionEngine, RuleSet, SkillDefinition, SkillEdit, SkillExample, TaskEdit, TraceCheck, TraceExample,
    TransitionEvidence,
)
from test_regr.embodied_rule_revision import EAI_RULE_DOMAIN, VLABENCH_RULE_DOMAIN


DISCOVERY = frozenset({"discovery"})


def facts(*positive, negative=()):
    return FactState(frozenset(positive), frozenset(negative))


def ref(index):
    return EvidenceRef(f"held-{index}", "case", "independent fixture")


def labels(engine, target, prefix, values):
    snapshot = engine.active
    identity = engine.certainty_definition_id(target, snapshot=snapshot)
    return tuple(CertaintyEvidence(target, snapshot.version, f"{prefix}-{i}", "case", truth, "independent labels", identity)
                 for i, truth in enumerate(values))


def test_certainty_normalization_and_ranked_effect_conflicts():
    action = ActionSchema("move", ("item", "item"))
    predicate = PredicateSchema("present", ("item",))
    guard = PredicateSchema("ready", ("item",), writable=False)
    low = Rule("low", "move", effect=Literal("present", (0,)), revisable=True, p=0)
    high = Rule("high", "move", (Literal("ready", (1,)),), Literal("present", (1,), False), True, 80)
    assert high.p == replace(high, p=0.8).p
    for invalid in (-1, 101, float("nan"), float("inf"), True, "80"):
        with pytest.raises(ValueError, match="finite number"):
            replace(high, p=invalid)
    domain = RuleDomain("priority", (action,), (predicate, guard), (low, high))
    snapshot = RuleSet(domain, 0, domain.initial_rules)
    parcel = GroundedAction("move", ("parcel", "parcel"))
    two = GroundedAction("move", ("parcel", "crate"))
    assert snapshot.effects(two, facts(("ready", "crate"))).positive == {("present", "parcel")}
    assert snapshot.effects(parcel, facts(("ready", "parcel"))).negative == {("present", "parcel")}
    assert snapshot.effects(parcel, facts(negative=[("ready", "parcel")])).positive == {("present", "parcel")}
    with pytest.raises(EffectConflict, match="unresolved"):
        snapshot.effects(parcel, facts())
    assert snapshot.dispatch(parcel, facts(), lambda *_: pytest.fail("dispatched unresolved write"))[0] \
        is Outcome.PRECONDITION_REJECTED
    tied = replace(snapshot, rules=(replace(low, p=0.8), high))
    with pytest.raises(EffectConflict):
        tied.effects(parcel, facts(("ready", "parcel")))
    protected = replace(snapshot, rules=(replace(low, revisable=False), high))
    assert protected.effects(parcel, facts(("ready", "parcel"))).positive == {("present", "parcel")}


def test_opposite_preconditions_preserve_other_requirements():
    action = ActionSchema("move", ("item", "item"))
    domain = RuleDomain("priority", (action,), tuple(PredicateSchema(name, ("item",), False)
                                                   for name in ("ready", "near")))
    low = Rule("low", "move", (Literal("ready", (0,)), Literal("near", (0,))), revisable=True, p=20)
    high = Rule("high", "move", (Literal("ready", (1,), False),), revisable=True, p=0.8)
    snapshot = RuleSet(domain, 0, (low, high))
    parcel = GroundedAction("move", ("parcel", "parcel"))
    state = facts(("near", "parcel"), negative=[("ready", "parcel")])
    assert snapshot.applicability(parcel, state) is True
    assert snapshot.applicability(parcel, facts(negative=[("ready", "parcel"), ("near", "parcel")])) is False
    assert replace(snapshot, rules=(replace(low, p=0.8), high)).applicability(parcel, state) is False
    assert replace(snapshot, rules=(replace(low, revisable=False), high)).applicability(parcel, state) is False


def test_weighted_regressions_and_prior_certainty():
    book = GroundedAction("open", ("book",))
    ready = Literal("ready", (0,))
    safe = Literal("safe", (0,))
    rule = Rule("ready", "open", (ready,), revisable=True, p=0.2)
    domain = RuleDomain("weights", (ActionSchema("open", ("item",)),),
                        tuple(PredicateSchema(name, ("item",), False) for name in ("ready", "safe")), (rule,))
    improves = facts(("safe", "book"), negative=[("ready", "book")])
    worsens = facts(("ready", "book"), negative=[("safe", "book")])
    held = tuple(TransitionEvidence(f"held-{i}", 0, book, before, facts(), Outcome.APPLIED, "observed")
                 for i, before in enumerate((improves, improves, improves, worsens)))
    duplicate_episode = replace(held[-1], step_id=1)
    engine = RuleRevisionEngine(domain)
    edit = RuleEdit("open", rule.id, replace(rule, conditions=(safe,)), DISCOVERY)
    result = engine.validate(engine.active, edit, (*held, duplicate_episode), lambda _: True)
    assert result.passed and result.weighted.support == pytest.approx(0.6)
    assert result.weighted.regression == 0.2
    for p in (1.0, 0.5):
        strict = RuleRevisionEngine(replace(domain, initial_rules=(replace(rule, p=p),)))
        report = strict.validate(strict.active, edit, held, lambda _: True)
        assert not report.passed and report.weighted.regression == p
        assert report.weighted.blocked == (p == 1.0)
    protected = replace(rule, revisable=False)
    authorized = RevisionPolicy(1, grants={('protected', None)}, protected_edits={(rule.id, "replace")})
    strict = RuleRevisionEngine(replace(domain, initial_rules=(protected,)), policy=authorized)
    protected_edit = ProtectedEdit(replace(edit, replacement=replace(protected, conditions=(safe,))),
                                   discovery_episodes=DISCOVERY)
    assert strict.validate(strict.active, protected_edit, held, lambda _: True,
                           compile_extension=lambda *_: ExtensionChecks(lambda: True)).weighted.blocked


def test_rank_by_weighted_benefit_and_log_rank(tmp_path):
    observed = PredicateSchema("ready", ("item",), writable=False)
    domain = RuleDomain("rank", (), (observed,))
    audit = tmp_path / "rank.jsonl"
    engine = RuleRevisionEngine(domain, audit_log=audit, policy=RevisionPolicy(1, grants={("predicate", None)}))
    low, high = (PredicateEdit(PredicateDefinition(PredicateSchema(name, ("item",), False),
                                                  (Literal("ready", (0,)),), p=p), discovery_episodes=DISCOVERY)
                 for name, p in (("low", 0.25), ("high", 80)))
    observed_cases = tuple(PredicateExample(ref(i), ("book",), facts(("ready", "book")) if expected else
                                           facts(negative=[("ready", "book")]), expected)
                           for i, expected in enumerate((True, False, True)))
    snapshot = engine.revise((), (), lambda _: True, extensions=(low, high),
                             extension_held_out={("predicate", edit.key): observed_cases for edit in (low, high)},
                             compile_extension=lambda *_: ExtensionChecks(lambda: True))
    assert snapshot.extensions.predicates == (high.definition,)
    log = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines()]
    ranked = [record for record in log if record["event"] == "ranked"]
    assert [(record["edit"]["key"], record["rank"]) for record in ranked] == [("high", 1), ("low", 2)]


def test_weighted_tolerance_still_requires_matching_extension_coverage():
    domain = RuleDomain("coverage", (), (PredicateSchema("ready", ("item",), False),))
    policy = RevisionPolicy(1, grants={("predicate", None)})
    engine = RuleRevisionEngine(domain, policy=policy)
    definition = PredicateDefinition(PredicateSchema("eligible", ("item",), False), (Literal("ready", (0,)),), p=0.2)
    edit = PredicateEdit(definition, discovery_episodes=DISCOVERY)
    state = facts(("ready", "book"), negative=[("ready", "phone")])
    positive = tuple(PredicateExample(ref(i), ("book",), state, True) for i in range(3))
    noisy_negative = PredicateExample(ref(3), ("book",), state, False)
    known_negative = PredicateExample(ref(4), ("phone",), state, False)
    compiler = lambda *_: ExtensionChecks(lambda: True)
    report = engine.validate(engine.active, edit, (*positive, noisy_negative), lambda _: True, compile_extension=compiler)
    assert report.weighted.passes and not report.passed
    report = engine.validate(engine.active, edit, (*positive, noisy_negative, known_negative), lambda _: True,
                             compile_extension=compiler)
    assert report.passed and report.weighted.regression == 0.2


def test_calibrate_with_disjoint_evidence_and_conflict_replay():
    action = GroundedAction("open", ("book",))
    lit = Literal("open", (0,))
    high = Rule("high", "open", effect=lit, revisable=True, p=80)
    low = Rule("low", "open", effect=replace(lit, positive=False), revisable=True, p=0.6)
    domain = RuleDomain("calibration", (ActionSchema("open", ("item",)),),
                        (PredicateSchema("open", ("item",)),), (high, low))
    engine = RuleRevisionEngine(domain)
    target = CertaintyTarget("rule", high.id)
    discovery = labels(engine, target, "discovery", (False, False, False, None))
    discovered = (*discovery, replace(discovery[0], case_id="again"),
                  replace(discovery[-1], case_id="predicted", supported=True, observed=False))
    holdout = labels(engine, target, "held", (False, False, False, None))
    edit = CertaintyEdit(target, discovered)
    report = engine.validate(engine.active, edit, holdout, lambda _: True)
    assert not report.passed and "conflict winner" in report.reason
    assert report.weighted.proposed_p == pytest.approx(0.32)
    assert not engine.validate(engine.active, edit, discovery, lambda _: True).passed
    assert not engine.validate(engine.active, edit, labels(engine, target, "held", (True,) * 3), lambda _: True).passed
    wrong_definition = (replace(holdout[0], definition_id="another definition"), *holdout[1:])
    assert "exact definition" in engine.validate(engine.active, edit, wrong_definition, lambda _: True).reason
    replay = tuple(TransitionEvidence(f"replay-{i}", 0, action, facts(("open", "book")),
                                      facts(negative=[("open", "book")]), Outcome.APPLIED, "independent")
                   for i in range(3))
    revised = engine.revise((), (), lambda s: s.effects(action, replay[0].before).negative == {("open", "book")},
                            certainty=(edit,), certainty_held_out={target: holdout}, certainty_replay={target: replay})
    assert revised.version == 1 and revised.rules[0].p == pytest.approx(0.32)
    assert engine.rollback(0, expected_version=1).rules[0].p == 0.8


def test_protected_certainty_requires_explicit_permission():
    target = CertaintyTarget("rule", "protected")
    rule = Rule(target.key, "open", (Literal("ready", (0,)),))
    domain = RuleDomain("protected", (ActionSchema("open", ("item",)),),
                        (PredicateSchema("ready", ("item",), False),), (rule,))
    engine = RuleRevisionEngine(domain, policy=RevisionPolicy(1, grants={("protected", None)}))
    edit = CertaintyEdit(target, labels(engine, target, "discovery", (False,) * 3))
    held_out = labels(engine, target, "test", (False,) * 3)
    assert "unauthorized" in engine.validate(engine.active, edit, held_out, lambda _: True).reason
    engine.set_extension_policy(RevisionPolicy(2, grants={("protected", None)}, protected_edits={(rule.id, "certainty")}))
    report = engine.validate(engine.active, edit, held_out, lambda _: True)
    assert report.passed and engine.activate(report, 0).rules[0].p == 0.4


@pytest.mark.parametrize("kind", ["predicate", "skill", "working_goal", "task_goal", "sequence"])
def test_calibrate_every_extension_definition(kind):
    domain = RuleDomain("extensions", (ActionSchema("open", ("item",)),),
                        (PredicateSchema("ready", ("item",), writable=False),))
    action = GroundedAction("open", ("book",))
    state = facts(("ready", "book"))
    scope = None if kind in ("predicate", "skill") else "task"
    policy = RevisionPolicy(1, grants={(kind, scope)})
    engine = RuleRevisionEngine(domain, policy=policy)
    if kind == "predicate":
        proposal = PredicateEdit(PredicateDefinition(PredicateSchema("eligible", ("item",), False),
                                                      (Literal("ready", (0,)),)), discovery_episodes=DISCOVERY)
        evidence = tuple(PredicateExample(ref(i), ("book",), state if value else facts(negative=[("ready", "book")]),
                                          value) for i, value in enumerate((True, False, True)))
    elif kind == "skill":
        schema = ActionSchema("repeat", ("item",))
        proposal = SkillEdit(SkillDefinition(schema, (ActionTemplate("open", (0,)),)), discovery_episodes=DISCOVERY)
        evidence = tuple(SkillExample(ref(i), GroundedAction("repeat", ("book",)), state, state,
                                      Outcome.APPLIED, (action,)) for i in range(3))
    else:
        original, revised = (("close",), ("open",)) if kind == "sequence" else ("closed(book)", "open(book)")
        proposal = TaskEdit(scope, kind, original, revised, discovery_episodes=DISCOVERY)
        evidence = tuple(TraceExample(ref(i), (action,) if value else (), state, value)
                         for i, value in enumerate((True, False, True)))

    def compiler(snapshot, _):
        def skill(row):
            executed = []
            outcome, after = snapshot.dispatch(row.action, row.before, lambda _, s: (Outcome.APPLIED, s),
                                               on_step=executed.append)
            return replace(row, steps=tuple(executed), outcome=outcome, after=after)

        return ExtensionChecks(lambda: True, skill=skill, trace=lambda row: TraceCheck(*(bool(row.actions),) * 3))

    active = engine.revise((), (), lambda _: True, extensions=(proposal,),
                           extension_held_out={(kind, proposal.key): evidence}, compile_extension=compiler)
    assert active.version == 1
    target = CertaintyTarget(kind, proposal.key)
    calibrate = CertaintyEdit(target, labels(engine, target, "discovery", (False,) * 3))
    result = engine.validate(active, calibrate, labels(engine, target, "held", (False,) * 3), lambda _: True,
                             compile_extension=lambda *_: pytest.fail("called structural extension compiler"))
    assert result.passed and result.weighted.proposed_p == 0.4
    assert engine.activate(result, 1).version == 2


@pytest.mark.parametrize("domain,opening", [(EAI_RULE_DOMAIN, "open"), (VLABENCH_RULE_DOMAIN, "open_door")])
def test_embodied_adapters_reject_indeterminate_winner(domain, opening):
    from test_regr.EmbodiedAgentInterface.observed_reward import prepare_observed_eai_goal, score_observed_eai_goal
    from test_regr.EmbodiedAgentInterface.test.test_grounded_constraints import encode, policy_for
    from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph
    from test_regr.VLABenchAgentInterface.plan_codec import plan_to_tokens
    from test_regr.VLABenchAgentInterface.training import build_constraint_runtime
    from test_regr.VLABenchAgentInterface.world_graph import materialize_plan, verify_plan_constraints

    rules = tuple(replace(rule, p=0.4) if rule.id == f"{opening}:open" else rule for rule in domain.initial_rules)
    reverse = Rule("reverse", opening, (Literal("locked", (0,)),), Literal("open", (0,), False), True, 0.8)
    engine = RuleRevisionEngine(replace(domain, initial_rules=(*rules, reverse)))
    snapshot = engine.active
    state = {"initial_state": {"positive": [("closed", "cooler")]}}
    known = {"initial_state": {"positive": [("closed", "cooler")], "negative": [("locked", "cooler")]}}

    def execute(_, state):
        return Outcome.APPLIED, state.update(positive=[("open", "cooler")], negative=[("closed", "cooler")])

    if opening == "open":
        wrong_calls = []
        world = build_eai_world_graph(include_default_constraints=True)
        monitor, vocabulary = policy_for(world, state, rule_revision=snapshot)
        assert not monitor.accepts(encode(vocabulary, (opening, "cooler")))
        sample = {"tl_goal": "open(cooler)", "transition_model": """(define (problem priority) (:domain virtualhome)
            (:objects cooler - object) (:init (closed cooler)) (:goal (open cooler)))"""}
        goal = prepare_observed_eai_goal(sample, world_bundle=world)
        assert not score_observed_eai_goal((opening, "cooler"), goal, world_bundle=world,
                                           rule_revision=snapshot)["is_success"]
        assert snapshot.dispatch(GroundedAction(opening, ("cooler",)), facts(),
                                 lambda *_: wrong_calls.append(True))[0] is Outcome.PRECONDITION_REJECTED
        assert not wrong_calls
        monitor, vocabulary = policy_for(world, known, rule_revision=snapshot)
        assert monitor.accepts(encode(vocabulary, (opening, "cooler")))
        observed = dict(sample, transition_model=sample["transition_model"].replace(
            "(closed cooler))", "(closed cooler) (not (locked cooler)))"))
        goal = prepare_observed_eai_goal(observed, world_bundle=world)
        assert score_observed_eai_goal((opening, "cooler"), goal, world_bundle=world,
                                       rule_revision=snapshot)["is_success"]
        assert snapshot.dispatch(GroundedAction(opening, ("cooler",)), facts(negative=[("locked", "cooler")]),
                                 execute)[0] is Outcome.APPLIED
    else:
        runtime = build_constraint_runtime(rule_revision=snapshot, max_entities=1, max_operations=2)
        entities = ("cooler",)
        policy = runtime.dfa_for("vlabench", {"entities": entities, "planning_facts": state})
        op = {"name": opening, "params": {"target_entity_name": 0}}
        encoded = tuple(runtime.vocabulary.label_for_token(token) for token in
                        plan_to_tokens([op], entities, world=runtime.world_bundle))
        assert not policy.accepts(encoded)
        root = materialize_plan([op], entities, runtime.world_bundle, policy=policy)
        assert verify_plan_constraints(root, runtime.world_bundle).score < 1
        assert runtime.dispatch_revision_skill(policy, op, native_executor=lambda *_: pytest.fail("unexpected dispatch"))[0] \
            is Outcome.PRECONDITION_REJECTED
        policy = runtime.dfa_for("vlabench", {"entities": entities, "planning_facts": known})
        assert policy.accepts(encoded)
        root = materialize_plan([op], entities, runtime.world_bundle, policy=policy)
        assert verify_plan_constraints(root, runtime.world_bundle).score == 1
        assert runtime.dispatch_revision_skill(policy, op, native_executor=execute)[0] is Outcome.APPLIED


def test_native_vlabench_operation_uses_revised_precondition_priority():
    from test_regr.VLABenchAgentInterface.semantics import PlanSemantics
    from test_regr.VLABenchAgentInterface.world_domain import SKILL_ARGUMENTS

    ready = Literal("locked", (0,), False)
    preferred = Rule("prefer-unlocked", "pick", (ready,), revisable=True, p=0.8)
    other = Rule("prefer-locked", "pick", (replace(ready, positive=True),), revisable=True, p=0.2)
    domain = replace(VLABENCH_RULE_DOMAIN, initial_rules=(*VLABENCH_RULE_DOMAIN.initial_rules, preferred, other))
    snapshot = RuleRevisionEngine(domain).active
    semantics = PlanSemantics(("box",), SKILL_ARGUMENTS, rule_revision=snapshot)
    state = semantics.initial_state()
    state = replace(state, grounded=replace(state.grounded, facts=facts(("locked", "box"))))
    params = {"target_entity_name": 0}
    _, checks = semantics.grounded_transition(state, "pick", params)
    assert any(check.satisfied is False for check in checks)
    assert semantics.dispatch_revision_skill("pick", params, state, lambda *_: pytest.fail("dispatched rejected pick"))[0] \
        is Outcome.PRECONDITION_REJECTED
