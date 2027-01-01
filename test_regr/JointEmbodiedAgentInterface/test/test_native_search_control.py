"""Regression cases for native search, supervision, recovery and grip sensing."""
from types import SimpleNamespace

import numpy as np
import torch

from domiknows.embodiedAgent.operations import paired_hands, dead_prefix
from domiknows.embodiedAgent.guidance import ranked_logits, training_margin, margin_loss
from domiknows.embodiedAgent.selection import validation_ce
from domiknows.embodiedAgent.control_learning import ProgressWindow, GraspFeedback


def test_rebind_grasp_before_destination_and_reject_dead_prefix():
    tokens = "left_grasp right_grasp cup open shelf left_place_inside right_place_inside".split()
    ids = {x:i for i,x in enumerate(tokens)}

    def transition(state, label):
        if state == 'bad' or (state == 'left_place_inside' and tokens[label] == 'shelf'):
            return 'bad'
        return tokens[label]

    g = SimpleNamespace(dead_states={'bad'}, step=transition)
    proposed = (("left_grasp", "cup"), ("open", "shelf"), ("left_place_inside", "shelf"))
    result = paired_hands(proposed, g, 'start', ids)
    assert result == (("right_grasp", "cup"), ("open", "shelf"), ("right_place_inside", "shelf"))
    assert dead_prefix(SimpleNamespace(base_dfa=g), SimpleNamespace(grammar='bad'))
    assert not paired_hands(proposed, g, 'start', {k:v for k,v in ids.items() if k != 'right_grasp'})


def test_certified_model_preference_survives_stalled_world():
    class Guide:
        ranked_state = 'checked'
        name = staticmethod(str)
        domain = 'eai'
        eos = 2
        def __call__(self, state):
            return 1, 'unchanged world'
    p = SimpleNamespace(decision_guide=Guide())
    scores = torch.tensor([3., 1., float('-inf')])
    assert ranked_logits(p, 'checked', scores, 0).argmax() == 0
    assert ranked_logits(p, 'other', scores, 0).argmax() == 1


def test_first_divergence_resets_across_plans():
    scores = torch.tensor([[0., 1., -2.]] * 6, requires_grad=True)
    labels = torch.tensor([0, 0, 2, 0, 0, 2])
    with training_margin(.15):
        margin_loss(scores, labels, eos=2).backward()
    g = scores.grad[:, 1]
    assert g[0] == g[3] and g[0] > g[1] and g[3] > g[4]


def test_validation_cross_entropy_ignores_everything_after_eos():
    logits = torch.tensor([[2., 0.], [0., 1.], [100., 0.], [0., 100.]])
    labels = torch.tensor([0, 1, 1, 0])
    assert torch.allclose(validation_ce(logits, labels, 1),
                          torch.nn.functional.cross_entropy(logits[:2], labels[:2]))


def test_open_pick_changes_direction_only_after_rejection():
    w = ProgressWindow()
    start = np.zeros(7)
    goal = np.array([.01, 0., -.02, 0., 0., 0., 1.])
    trials = list(w.retries(start, goal, True, rejected_chunks=1, approach=True))
    assert trials[0][1][2] > 0 and any(x[5] < 0 for _, x in trials)
    assert any(x[5] > 0 for _, x in trials)
    goal[6] = 0
    assert all(x[2] <= 0 for _, x in w.retries(start, goal, True, rejected_chunks=1, approach=True))


def test_visual_agreement_needs_executed_proximity_before_close():
    f = GraspFeedback()
    point = np.array([.022, 0., 0.])
    f.forecast(np.array([[*point, 0., 0., 0., 0.]]), point)
    hand = np.zeros(7)
    assert f.command(hand, hand, "pick")[6] == 1.
    for _ in range(2):
        f.track(hand, hand)
    assert f.command(hand, hand, "pick")[6] == 0.


def test_force_stability_and_slip_response():
    f = GraspFeedback()
    assert not any(f.stable_contact(True, x) for x in [None, .1, 4., 4.])
    assert f.stable_contact(True, 4.)
    assert not f.stable_contact(False, 4.)
    hand = np.zeros(7)
    f.observe(True, True, 0., actual=hand, measured_force=True)
    for _ in range(2):
        assert f.command(hand, hand, "place")[2] == 0.
        f.observe(True, False, 0., actual=hand, measured_force=True)
    assert f.command(hand, hand, "place")[2] > 0
    assert f.observe(False, False, -.021, actual=hand, measured_force=True)
    assert not f.confirmed and not f.retained
