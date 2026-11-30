from PIL import Image
import pytest
import torch

from .head import PointerPreference, RelationHead, Request, align, bias_for, observer_prompt, request
from .source_cases import render


def test_public_request_separates_source_anchor_and_destination():
    assert request("Pick up the black bowl on the ramekin and place it on the plate.") == Request(
        "black bowl", "on", "ramekin"
    )
    assert request("Put the orange in tray_seen into the plate_seen.") == Request("orange", "in", "tray seen")
    assert request("Pick the mug to the right of the tray.") == Request("mug", "right of", "tray")
    assert request("Put the bottle on the tray.") is None
    assert request("Pick up the mug on the tray or the plate.") is None
    assert request("Pick up the mug from the table center.") is None


def test_observer_is_order_symmetric_and_unknown_is_neutral():
    left, right = torch.tensor([6., 2., 1.]), torch.tensor([3., 7., 0.])
    evidence = align(left, right)
    torch.testing.assert_close(align(right, left), evidence[(1, 0, 2),])
    head = RelationHead()
    posterior = head(evidence, torch.tensor(0)).softmax(-1).tolist()
    first, second = bias_for(posterior, .8)
    assert first == 0 and -4. <= second < -1
    assert bias_for((.05, .05, .9), .65) == (0., 0.)
    assert bias_for((.01, .98, .01), None) == (0., 0.)
    assert bias_for((.1, .8, .1), .65) == pytest.approx(bias_for((.8, .1, .1), .65)[::-1])
    with pytest.raises(ValueError, match="normalized"):
        bias_for((.9, .3, .3), .65)


def test_soft_preference_only_scores_existing_legal_pick_pointers():
    pref = PointerPreference({2: -1.3, 4: -2.})
    assert pref.log_bias("pick", "target_entity_name", [1, 2, 3], None) == {2: -1.3}
    assert not pref.log_bias("place", "target_container_name", [2, 4], None)


def test_source_counterfactual_keeps_images_and_changes_the_target(tmp_path):
    raw = tmp_path / "background.png"
    Image.new("RGB", (45, 45), "#a1bbd4").save(raw)
    rgb, numbered, ids, cases = render(raw, "on", 17)
    assert rgb.size == numbered.size and rgb.tobytes() != numbered.tobytes()
    assert len(set(ids)) == 2
    (a, target_a), (b, target_b) = cases
    assert a.object == b.object and a.relation == b.relation and a.anchor != b.anchor
    assert {target_a, target_b} == {0, 1}
    assert observer_prompt(a, *ids).splitlines()[1] == f"A = object {ids[0]}"
    assert [target for _, target in render(raw, "on", 17, unknown=True)[3]] == [2]
