"""What the kind axioms refuse at decode time, and what they deliberately leave alone."""

import pytest

from .decode_mask import (GRASPABLE, GUARDED_PROFILE, HAND_EFFECTS, PLAIN_PROFILE, RETAINS,
                          mask_bindings, ontology, refused_candidates, scene_properties)


CHEMISTRY = ("CuCl2", "CuCl2_tag", "chemistry_tube_stand", "table")
FRUIT = ("peach", "plate_seen", "table")


@pytest.fixture(scope="module")
def declared():
    return ontology()[0]


def test_a_kind_that_decides_the_question_becomes_a_capability(declared):
    rows = dict(((index, prop), truth) for index, prop, truth in scene_properties(CHEMISTRY, declared))
    assert rows[(0, GRASPABLE)] is True and rows[(0, RETAINS)] is True
    assert rows[(2, GRASPABLE)] is False and rows[(2, RETAINS)] is False
    assert rows[(3, GRASPABLE)] is False


def test_an_asset_no_table_names_contributes_nothing(declared):
    """The silence is the point: an undetermined predicate must not mask a candidate.

    A mask that fired on what nobody declared would refuse correct plans, which is the one
    failure a guard cannot have, so an unnamed asset leaves every pointer available.
    """
    assert scene_properties(("nonsuch_widget",), declared) == ()


def test_the_refused_pointers_are_the_ones_the_audit_calls_violations(declared):
    chemistry = refused_candidates(CHEMISTRY, declared)
    # Pouring the reagent into its own rack is the plan both arms repeat on every chemistry scene.
    assert 2 in chemistry["pour"] and 2 in chemistry["insert"]
    assert chemistry["pick"] == [2, 3]
    # Inserting a fruit into a plate is what the measured clearance turned into a violation.
    assert 1 in refused_candidates(FRUIT, declared)["insert"]


def test_the_guarded_profile_keeps_the_executor_s_own_actions(declared):
    assert ([action.name for action in GUARDED_PROFILE.actions]
            == [action.name for action in PLAIN_PROFILE.actions] == ["pick", "insert", "pour"])
    for guarded, plain in zip(GUARDED_PROFILE.actions, PLAIN_PROFILE.actions):
        assert (guarded.arguments, guarded.hand, guarded.grasp, guarded.requires_held,
                guarded.requires_empty, guarded.release) == (
            plain.arguments, plain.hand, plain.grasp, plain.requires_held,
            plain.requires_empty, plain.release)
        assert plain.affordances == ()
    assert GUARDED_PROFILE.capacities == PLAIN_PROFILE.capacities
    # Both arms carry the hand bookkeeping, so only the capabilities separate them.
    assert GUARDED_PROFILE.effects == PLAIN_PROFILE.effects == HAND_EFFECTS


def test_a_second_pick_is_refused_where_the_audit_refuses_a_regrasp(declared):
    """The grounded capacity test reads a same-object re-grasp as harmless; the catalogue does not.

    A pick with a full hand needs `regrasp_allowed`, which this adapter withholds, so a plan that
    picks twice is a violation the audit reports. The hand fact makes the decoder refuse the second
    pick instead, which is the only way the two can agree about the same plan.
    """
    from domiknows.generation.grounded_facts import FactState, GroundedState, PlanningFacts

    entities = ("peach", "plate_seen", "table")
    properties = tuple((entities[index], prop, truth)
                       for index, prop, truth in scene_properties(entities, declared))
    facts = PlanningFacts(initial=GroundedState(facts=FactState(frozenset({("hand_empty", "right")})),
                                                holdings=(("right", None),)),
                          capacities=GUARDED_PROFILE.capacities, properties=properties,
                          effects=GUARDED_PROFILE.effects, supplied=True)
    state, checks = facts.evaluate(facts.initial, GUARDED_PROFILE.operation("pick", "peach", None))
    assert {check.family: check.satisfied for check in checks}["affordance"] is True
    _, again = facts.evaluate(state, GUARDED_PROFILE.operation("pick", "peach", None))
    assert {check.family: check.satisfied for check in again}["affordance"] is False
    # An insert gives the hand back, so a later pick is not blocked by the same fact.
    released, _ = facts.evaluate(state, GUARDED_PROFILE.operation("insert", None, "CuCl2"))
    _, after = facts.evaluate(released, GUARDED_PROFILE.operation("pick", "peach", None))
    assert {check.family: check.satisfied for check in after}["affordance"] is True


def test_the_binding_adds_only_the_properties(declared):
    public = {"entities": list(CHEMISTRY), "movable": list(CHEMISTRY[:2])}
    bound = mask_bindings(declared)(None, public)
    assert set(bound) == {"executor_properties"}
    assert bound["executor_properties"] == scene_properties(CHEMISTRY, declared)


def test_a_declared_refusal_rejects_the_candidate_the_decoder_would_have_taken(declared):
    """The whole mask rests on this: declared false refuses, absent stays open."""
    from test_regr.VLABenchAgentInterface.plan_codec import PlanVocabulary
    from ...generalization.executor_policy import EXECUTOR, SUBJECT, bind_plan_policy

    entities = (*CHEMISTRY, "nonsuch_widget")
    context = {"entities": entities}
    context.update(mask_bindings(declared)(None, context))
    vocabulary = PlanVocabulary.default(max_entities=len(entities))
    policy = bind_plan_policy(EXECUTOR, vocabulary, 4, context, GUARDED_PROFILE)
    facts = policy.adapter.requirements.planning
    assert facts.initial.facts.truth(("hand_empty", "right")) is True

    def affordance(subject):
        entity = policy.adapter.entities[entities.index(subject)]
        operation = GUARDED_PROFILE.operation("pick", entity, None)
        _, checks = facts.evaluate(facts.initial, operation)
        return {check.family: check for check in checks}["affordance"].satisfied

    assert affordance("chemistry_tube_stand") is False
    assert affordance("CuCl2") is True
    # An asset the table does not name leaves the capability unknown, not refused.
    assert affordance("nonsuch_widget") is None

    def accepts_pick(subject):
        tokens = ("skill:pick", f"arg:{SUBJECT}", f"obj:{entities.index(subject)}", vocabulary.eos_token)
        return policy.accepts([vocabulary.label_for_token(token) for token in tokens])

    assert not accepts_pick("chemistry_tube_stand")
    assert accepts_pick("CuCl2")
    assert accepts_pick("nonsuch_widget")
