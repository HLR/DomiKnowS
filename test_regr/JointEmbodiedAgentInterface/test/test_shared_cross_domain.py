"""Counterexamples through the real compiled policies and public state transitions."""
from dataclasses import replace
from itertools import product

import pytest

from domiknows.embodiedAgent.interval_lcs import committed
from domiknows.embodiedAgent.obligations import ablate
from domiknows.embodiedAgent.shared_lcs import count_bounds
from domiknows.generation.grounded_facts import PlanningFacts, Operation
from test_regr.EmbodiedAgentInterface.test import test_grounded_constraints as eai
from test_regr.EmbodiedAgentInterface.observed_reward import explicit_goal, score_observed_eai_goal
from test_regr.VLABenchAgentInterface.semantics import PlanSemantics
from test_regr.VLABenchAgentInterface.world_domain import SKILL_ARGUMENTS


@pytest.fixture(scope="module")
def world():
    return eai.build_eai_world_graph("shared19", include_default_constraints=True)


def decode(world, facts, tokens, **kwargs):
    dfa, vocab = eai.policy_for(world, facts, **kwargs)
    return dfa.accepts(eai.encode(vocab, tokens))


@pytest.mark.parametrize("suffix", ["on", "off"])
@pytest.mark.parametrize("prefix", ["switch", "switch_", "toggle_", "turn_"])
@pytest.mark.parametrize("far", [False, True])
def test_contact(world, monkeypatch, prefix, suffix, far):
    name = prefix + suffix
    monkeypatch.setattr(eai, "TOKENS", eai.TOKENS + (name,))
    facts = [("far", "character", "cup")] if far else []
    if suffix == "off":
        facts.append(("on", "cup"))
    goal = suffix + "(cup)"
    g = replace(explicit_goal(goal, eai.ENTITIES, {}, {}), positive=frozenset(facts))
    tokens = [name, "cup"]
    assert decode(world, g.policy_context()["planning_facts"], tokens, tl_goal=goal) == (not far)
    assert score_observed_eai_goal(tokens, g, world_bundle=world)["is_success"] == (not far)


@pytest.mark.parametrize("spec,valid", [
    ({"required_skill_sequence": ["close"]}, False),
    ({"skill_cycle": ["close"]}, False),
    ({"skill_cycle": ["open", "close"]}, False),
    ({"required_skill_sequence": ["close", "open"], "completed_skill_prefix": ["close"]}, True),
    ({"required_skill_sequence": ["close", "open"], "completed_skill_prefix": ["open"]}, False),
    ({"shared_constraints": {"paths": [["close"], ["open"]]}}, True),
    ({"shared_constraints": {"expansions": [{"action": "open", "steps": [{"positive": [["open", "cup"]]}]}]}}, True),
    ({"shared_constraints": {"expansions": [{"action": "open", "steps": [{"negative": [["open", "cup"]]}]}]}}, False),
])
def test_sequence(world, spec, valid):
    assert decode(world, spec, ["open", "cup"]) == valid
    g = explicit_goal("open(cup)", eai.ENTITIES, {}, {})
    assert score_observed_eai_goal(["open", "cup"], g, world_bundle=world, planning_facts=spec)["is_success"] == valid


def plan(spec, positive=(), held=None):
    return PlanningFacts.parse({"initial_state": {"positive": positive, "held": held or {}},
                                "shared_constraints": spec}, entities=eai.ENTITIES)


def pick(spec, positive=()):
    planning = plan(spec, positive)
    model = PlanSemantics(eai.ENTITIES, SKILL_ARGUMENTS, planning)
    successor, checks = model.grounded_transition(model.initial_state(), "pick", {"target_entity_name": "cup"})
    return committed(checks), planning.completion(successor).satisfied


def test_visual_inputs():
    assert not pick({"contacts": ["pick"]}, [("far", "character", "cup")])[0]
    assert pick({"contacts": ["pick"]}, [("near", "character", "cup")])[0]
    spec = {"parts": [{"parent": "bowl", "part": "cup", "property": "clean"}]}
    atoms = [("decomposed", "bowl"), ("part_of", "cup", "bowl"), ("clean", "cup")]
    assert pick(spec, atoms)[0]
    for i in range(3):
        assert not pick(spec, atoms[:i] + atoms[i+1:])[0]


@pytest.mark.parametrize("row,expected", [
    ({"action": "pick", "source": "cup"}, True),
    ({"action": "pick", "source": "apple"}, False),
    ({"action": "pick", "start": 1}, False),
    ({"action": "pick", "stop": 0}, False),
    ({"action": "pick", "minimum": 2}, False),
    ({"action": "pick", "maximum": 1}, False),
    ({"action": "pick", "maximum": 1, "complete": True}, True),
    ({"action": "pick", "negative": True, "complete": True}, False),
    ({"action": "place", "negative": True}, False),
    ({"action": "place", "negative": True, "complete": True}, True),
])
def test_intervals(row, expected):
    assert pick({"ordered_groups": [[row]]}) == (True, expected)


def test_order():
    for actions, expected in [(("open", "close"), True), (("close", "open"), False)]:
        p = plan({"ordered_groups": [[{"action": action} for action in actions]]})
        state = p.initial
        for action in ("open", "close"):
            state, checks = p.evaluate(state, Operation(action, "cup"))
            assert committed(checks)
        assert p.completion(state).satisfied == expected


def test_resource():
    spec = {"paths": [["left_grasp", "left_place_inside"]],
            "resume": [{"path": 0, "source": "cup", "hand": "left", "acquisition": "left_grasp",
                        "consumer": "left_place_inside"}]}
    for hand, obj, valid in (("left", "cup", True), ("right", "cup", False), ("left", "apple", False)):
        p = plan(spec, held={hand: obj})
        state, checks = p.evaluate(p.initial, Operation("left_place_inside", obj, "bowl", hand, release=True))
        assert committed(checks) == valid
        assert p.completion(state).satisfied == valid


def test_effect_only_aliases():
    from domiknows.embodiedAgent.shared_lcs import requires_contact
    assert requires_contact("turnon") and requires_contact("turnoff")


def test_partial_counts():
    for n in range(5):
        for row in product((False, True, None), repeat=n):
            totals = {sum(r) for r in product(*[(True, False) if x is None else (x,) for x in row])}
            for low in range(n + 2):
                for high in (None, low, low + 1):
                    oracle = {t >= low and (high is None or t <= high) for t in totals}
                    assert count_bounds(row, low, high) == (oracle.pop() if len(oracle) == 1 else None)


def downstream():
    from domiknows.embodiedAgent.history import history_set, receipts
    from domiknows.embodiedAgent.shared_lcs import can_resume
    from domiknows.embodiedAgent.sources import choose_source
    from domiknows.embodiedAgent.guidance import physically_possible
    from domiknows.generation.grounded_facts import GroundedState
    owned = GroundedState(holdings=(("left", "cup"), ("right", "apple")))
    empty = GroundedState(holdings=(("right", None),))
    parts = {"parts": [{"parent": "bowl", "part": "cup"}]}
    atoms = [("part_of", "cup", "bowl"), ("decomposed", "bowl")]
    def proof(**kw):
        return pick({"ordered_groups": [[dict({"action": "pick"}, **kw)]]})[1]

    def expanded():
        p = plan({"expansions": [{"action": "open", "steps": [{"positive": [["open", "cup"]]}]}]})
        return committed(p.evaluate(p.initial, Operation("open", "cup"), positive=(("open", "cup"),))[1])

    def transfer():
        p = plan({"distinct": ["pour"]})
        return committed(p.evaluate(p.initial, Operation("pour", "cup", "cup"))[1])

    def resume(hand="right"):
        p = plan({"paths": [["pick", "place"]],
                  "resume": [{"path": 0, "source": "cup", "hand": "right",
                              "acquisition": "pick", "consumer": "place"}]}, held={"right": "cup"})
        return committed(p.evaluate(p.initial, Operation("place", "cup", "bowl", hand))[1])

    return [
        (29, "preferred", lambda: choose_source(("cup", "apple"), "bowl", ("apple",)), "apple", None),
        (30, "release_allowed", lambda: physically_possible("cup", "right", owned, release=True), False, True),
        (31, "contact_action", lambda: pick({"contacts": ["pick"]}, [("far", "character", "cup")])[0], False, True),
        (38, "interval_window", lambda: proof(start=0, stop=1), True, False),
        (43, "receipt", lambda: bool(receipts((), owned, empty, Operation("place", "apple", "bowl",
                                                 release=True, relation="inside"), ("bowl",))), True, False),
        (46, "sequence", lambda: pick({"cycle": ["pick"]})[0], True, False),
        (51, "part_evidence", lambda: pick(parts, atoms)[0], True, False),
        (55, "expansion_agrees", lambda: pick({"expansions": [{"action": "pick",
            "steps": [{"positive": [["open", "cup"]]}]}]})[0], False, True),
        (56, "position_proof", lambda: pick({"paths": [["pick"]]})[0], True, False),
        (58, "ordered_witness", lambda: proof(source="cup"), True, False),
        (69, "continuation_root", lambda: can_resume(True, True, ("place",), True, True), True, False),
        (71, "transfer_guard", transfer, False, True),
        (74, "signed_witness", lambda: proof(action="place", negative=True, complete=True), True, False),
        (75, "possible_truth", lambda: count_bounds((True, None), 2, 2), None, False),
        (76, "covered", lambda: proof(action="place", negative=True, complete=True), True, False),
        (77, "count_proven", lambda: proof(minimum=1, maximum=1, complete=True), True, False),
        (80, "record_role", lambda: expanded_role(), True, False),
        (83, "authorized_resume", resume, True, False),
        (85, "history_member", lambda: bool(history_set({"cup"}, set())), True, False),
        (55, "expansion_proof", expanded, True, False),
        (55, "effective_write", expanded, True, False),
        (38, "interval_member", lambda: proof(source="cup"), True, False),
        (58, "advance_witness", lambda: proof(source="cup"), True, False),
        (76, "interval_covered", lambda: proof(action="pour", negative=True, complete=True), True, False),
        (83, "resume_binding", lambda: resume("left"), False, True),
    ]


def expanded_role():
    planning = plan({})
    model = PlanSemantics(eai.ENTITIES, SKILL_ARGUMENTS, planning)
    return "cup" in model.advance(model.initial_state(), "pick", {"target_entity_name": "cup"}).visited_picks


@pytest.mark.parametrize("number,rule,check,normal,disabled", downstream())
def test_disable_restore(number, rule, check, normal, disabled):
    assert check() == normal
    with ablate(rule):
        assert check() == disabled
    assert check() == normal


@pytest.mark.parametrize("history,group,expected", [
    (["pick", "place", "pick"], [{"action": "pick", "minimum": 2}, {"action": "place"}], False),
    (["pick", "pick", "place"], [{"action": "pick", "minimum": 2}, {"action": "place"}], True),
    (["pick", "place"], [{"action": "pick", "reset_on": ["place"]}], False),
    (["pick", "place"], [{"action": "place", "reset_on": ["place"]}], True),
    (["pick", "place"], [{"action": "pick"}, {"action": "pick", "negative": True, "complete": True}], True),
    (["pick"], [{"action": "pour", "negative": True, "complete": True, "stop": 2}], False),
    (["pick"], [{"action": "pick"}, {"action": "pick"}], False),
])
def test_ordered_counts_and_scope(history, group, expected):
    p = plan({"ordered_groups": [group]})
    state = p.initial
    for action in history:
        state, checks = p.evaluate(state, Operation(action, "cup"))
        assert committed(checks)
    assert p.completion(state).satisfied == expected


def test_overwritten_effect():
    p = plan({"expansions": [{"action": "toggle", "steps": [
        {"positive": [["on", "cup"]]}, {"negative": [["on", "cup"]]}]}]})
    for sign, valid in (("negative", True), ("positive", False)):
        state, checks = p.evaluate(p.initial, Operation("toggle", "cup"), **{sign: (("on", "cup"),)})
        assert committed(checks) == valid
        assert bool(state.events) == valid


def test_eai_declared_continuation(world):
    spec = {"paths": [["left_grasp", "left_place_inside"]],
            "resume": [{"path": 0, "source": "cup", "hand": "left", "acquisition": "left_grasp",
                        "consumer": "left_place_inside"}]}
    for obj in ("apple", "cup"):
        raw = {"shared_constraints": spec, "initial_state": {"held": {"left": obj}}}
        assert decode(world, raw, ["left_place_inside", "bowl"]) == (obj == "cup")


def test_eai_ordered_completion(world):
    for obj in ("apple", "cup"):
        spec = {"ordered_groups": [[{"action": "open", "source": obj}]]}
        assert decode(world, {"shared_constraints": spec}, ["open", "cup"]) == (obj == "cup")


def test_contact_verifier(world):
    from test_regr.EmbodiedAgentInterface.reward import _ActionEvent
    raw = {"initial_state": {"positive": [("far", "character", "cup")]}}
    for action in ("switch_on", "toggle_on", "turn_on", "switchon"):
        assert not eai.verify(world, raw, [_ActionEvent(action, ("cup",))])


@pytest.fixture(scope="module")
def visual():
    from test_regr.VLABenchAgentInterface.training import build_constraint_runtime
    return build_constraint_runtime(max_entities=4, max_operations=4, name_prefix="cross_domain_vla")


@pytest.mark.parametrize("spec,positive,expected", [
    ({"contacts": ["pick"]}, [("far", "character", "cup")], False),
    ({"contacts": ["pick"]}, [("near", "character", "cup")], True),
    ({"ordered_groups": [[{"action": "pick", "source": "cup"},
                          {"action": "place", "source": "cup", "target": "bowl"}]]}, [], True),
    ({"ordered_groups": [[{"action": "pick", "source": "apple"}]]}, [], False),
    ({"ordered_groups": [[{"action": "pour", "negative": True}]]}, [], False),
    ({"ordered_groups": [[{"action": "pour", "negative": True, "complete": True}]]}, [], True),
    ({"ordered_groups": [[{"action": "pick", "minimum": 2}]]}, [], False),
    ({"ordered_groups": [[{"action": "pick", "reset_on": ["place"]}]]}, [], False),
    ({"expansions": [{"action": "place", "steps": [{"positive": [["at", "cup", "bowl"]]}]}]}, [], True),
    ({"expansions": [{"action": "place", "steps": [{"negative": [["at", "cup", "bowl"]]}]}]}, [], False),
    ({"parts": [{"parent": "apple", "part": "cup"}]}, [("decomposed", "apple")], False),
    ({"parts": [{"parent": "apple", "part": "cup"}]},
     [("decomposed", "apple"), ("part_of", "cup", "apple")], True),
])
def test_visual_policy_and_verifier(visual, spec, positive, expected):
    from test_regr.VLABenchAgentInterface.test import test_grounded_constraints as vla
    facts = {"initial_state": {"positive": positive}, "shared_constraints": spec}
    policy = visual.dfa_for("vlabench", {"entities": vla.ENTITIES, "planning_facts": facts})
    steps = [vla.operation("pick", 1), vla.operation("place", 2)]
    assert policy.accepts(vla.labels(visual, steps)) == expected
    assert vla.verified(visual, policy, steps) == expected


@pytest.mark.parametrize("rule", ["event_visible", "ordered_event", "history_member", "interval_window",
                                  "interval_member", "ordered_witness", "event_identity", "scope", "occurs"])
def test_missing_projection_cannot_certify_absence(rule):
    spec = {"ordered_groups": [[{"action": "place", "negative": True, "complete": True}]]}
    assert pick(spec)[1]
    with ablate(rule):
        assert not pick(spec)[1]
    assert pick(spec)[1]


def test_continuation_from_signed_hold(world):
    spec = {"paths": [["left_grasp", "left_place_inside"]],
            "resume": [{"path": 0, "source": "cup", "hand": "left", "acquisition": "left_grasp",
                        "consumer": "left_place_inside"}]}
    raw = {"shared_constraints": spec,
           "initial_state": {"positive": [("holds_lh", "character", "cup")]}}
    assert decode(world, raw, ["left_place_inside", "bowl"])

