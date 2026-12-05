import pytest
import torch

from test_regr.VLABenchAgentInterface.plan_codec import PlanVocabulary
from test_regr.VLABenchAgentInterface.research.runtime import joint_log_bias

from ...generalization.executor_policy import EXECUTOR, bind_plan_policy, pick_place_profile
from .head import bias_for, request
from .pilot import PREFIX, preference
from .support_head import SupportHead, source_metrics
from .support_pairs import geometry, scene_xml, support_label
from .support_qualification import useful_decisions


@pytest.mark.parametrize("seed", [10000, 20079, 30031])
def test_named_support_swap_changes_label_with_same_object_and_instruction(seed):
    one, two = (geometry(seed, changed) for changed in (False, True))
    assert one["anchor"] == two["anchor"]
    assert one["item"] == two["item"]
    assert one["item_color"] == two["item_color"]
    assert {tuple(support[:2]) for support in one["supports"]} == {
        tuple(support[:2]) for support in two["supports"]
    }
    assert (support_label(one), support_label(two)) == (0, 1)
    assert all(sorted(scene["ids"]) == list(range(4)) for scene in (one, two))
    assert "observer" in scene_xml(one)


def test_ambiguous_support_has_unknown_label():
    assert support_label(geometry(10001, False, ambiguous=True)) == 2


def test_candidate_order_reverses_the_scores_and_preserves_unknown():
    features = torch.randn(4, 2, 12)
    head = SupportHead(features.shape[-1])
    logits = head(features)
    torch.testing.assert_close(head(features.flip(-2)), logits[..., (1, 0, 2)])


def test_validation_counts_only_pairs_with_both_scenes_correct():
    rows = [
        {"pair": "one", "private": {"target": 0}}, {"pair": "one", "private": {"target": 1}},
        {"pair": "two", "private": {"target": 0}}, {"pair": "two", "private": {"target": 1}},
        {"pair": "unknown", "private": {"target": 2}},
    ]
    scores = torch.tensor([[7., 0., 0.], [0., 7., 0.], [7., 0., 0.], [7., 0., 0.], [0., 0., 7.]])
    result = source_metrics(rows, scores, threshold=.85)
    assert result["correct_covered"] == 3
    assert result["both_scenes_correct"] == 1
    assert result["false_ambiguous_activations"] == 0


def test_support_query_excludes_the_destination_and_low_confidence_is_neutral():
    query = request("Pick the black dish on the green platform and place it on the plate")
    assert (query.object, query.relation, query.anchor) == ("black dish", "on", "green platform")
    assert bias_for((.45, .4, .15), threshold=.85) == (0., 0.)
    assert bias_for((.05, .91, .04), threshold=.85)[1] == 0.


def test_qualification_counts_correct_abstention_only_on_ambiguous_scenes():
    head = {"correct_covered": 60, "ambiguous_cases": 16, "false_ambiguous_activations": 0}
    native = {"correct_covered": 64, "ambiguous_cases": 16, "false_ambiguous_activations": 16}
    assert useful_decisions(head) == 76
    assert useful_decisions(native) == 64


def test_support_preference_reaches_the_decoder_without_removing_a_legal_pick():
    vocab = PlanVocabulary.default(max_entities=3)
    policy = bind_plan_policy(EXECUTOR, vocab, 12,
                              {"entity_table": ["a", "b", "fixture"],
                               "generation_static_fixture_ids": [2]}, pick_place_profile())
    state = policy.start_state
    for token in PREFIX:
        state = policy.step(state, vocab.label_for_token(token))
    allowed = policy.allowed_tokens(state)
    first, second, fixture = (vocab.label_for_token(f"obj:{index}") for index in range(3))
    assert set(allowed) == {first, second}
    with preference(policy, {first: -1.0, second: 0., fixture: 3.}):
        assert set(policy.allowed_tokens(state)) == {first, second}
        assert joint_log_bias(policy, state, allowed) == {first: -1.0, second: 0.}
    assert joint_log_bias(policy, state, allowed) == {}
