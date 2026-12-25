from types import SimpleNamespace

import numpy as np
import torch

from domiknows.embodiedAgent.completion import CompletionGuide, certified_choices
from domiknows.embodiedAgent.controller import pose_retries
from domiknows.embodiedAgent.guidance import role_hints, PointerGuide, ranked_logits


def test_existential_grab_uses_observed_capabilities():
    from domiknows.embodiedAgent.completion import ManipulationGoals
    tokens = ("eos", "grab", "wash", "bathroom_1", "dish_soap_2", "plate_3")
    vocab = SimpleNamespace(tokens=tokens, eos_label=0, label_for_token=tokens.index)
    alternatives = [((True, "grab", ("x0",)), (True, "wash", ("x0",)))]
    planner = ManipulationGoals(vocab, (), alternatives=alternatives, entities=tokens[3:])
    facts = {("grabbable", "dish_soap_2"), ("pourable", "dish_soap_2")}
    sem = SimpleNamespace(grounded=SimpleNamespace(facts=SimpleNamespace(positive=facts)))
    state = SimpleNamespace(semantic=sem)
    adapter = SimpleNamespace(trace_goal=True, world=SimpleNamespace(actions={"grab", "wash"}))
    policy = SimpleNamespace(start_state=state, adapter=adapter)
    assert not list(planner.proposals(policy, state))
    facts.add(("grabbable", "plate_3"))
    assert set(planner.proposals(policy, state)) == {(1, 5, 2, 5, 0)}


def test_certificate_skips_loop_without_changing_original_mask():
    policy = SimpleNamespace(
        is_accepting=lambda state: state == 2,
        step=lambda state, label: {(0, 0): 0, (0, 1): 1, (1, 2): 2}.get((state, label)),
        allowed_tokens=lambda *args, **kwargs: {0, 1},
    )
    vocab = SimpleNamespace(token_for_label=str, eos_label=2)
    policy.decision_guide = CompletionGuide(policy, vocab, lambda _: [(0, 2), (1, 2)])
    scores = torch.tensor([15., 0., -1.])
    assert certified_choices(policy, 0, 1, scores) == {1}
    assert certified_choices(policy, 1, 0, scores) == {2}
    assert policy.allowed_tokens(0) == {0, 1}
    # A wrapper must validate its own additional restrictions.
    wrapper = SimpleNamespace(decision_guide=policy.decision_guide, allowed_tokens=lambda *a, **k: set())
    assert certified_choices(wrapper, 0, 1, scores) == set()


def test_unambiguous_spatial_roles_and_masked_preference():
    scene = {0: "banana", 1: "banana_inside", 2: "plate_seen"}
    hints = role_hints("Put the banana in the tray into the plate_seen", scene)
    assert hints == {"target_entity_name": 1, "target_container_name": 2}
    assert not role_hints("Do not select the banana", scene)
    assert not role_hints("Pick banana or pear", scene)
    vocab = SimpleNamespace(tokens=("obj:0", "obj:1"), token_for_label=str,
                            label_for_token=lambda x: int(x[-1]))
    policy = SimpleNamespace(decision_guide=PointerGuide(vocab, None, roles=hints))
    state = SimpleNamespace(semantic=SimpleNamespace(skill="pick", pending_argument="target_entity_name"))
    assert ranked_logits(policy, state, torch.tensor([0., -torch.inf]), 0).argmax() == 0


def test_pose_projection_stays_bounded_and_preserves_gripper():
    start = np.zeros(7)
    start[5] = np.pi - .02
    goal = np.array([.01, 0., 0., 0., 0., -np.pi + .02, 1.])
    poses = [p for _, p in pose_retries(start, goal)]
    assert len(list(pose_retries(start, goal, independent=False))) == 4
    assert any(p[0] == .01 and p[5] == start[5] for p in poses)
    assert any(p[0] == 0 and p[5] != start[5] for p in poses)
    assert all(0 <= p[0] <= .01 and abs(p[5] - start[5]) < .041 and p[6] == 1 for p in poses)
    assert all(np.linalg.norm(p[:6] - start[:6]) > 0 for p in poses)
