from types import SimpleNamespace
import numpy as np
import torch

from domiknows.embodiedAgent.control_learning import GraspFeedback, ProgressWindow
from domiknows.embodiedAgent.operations import residual_options
from domiknows.embodiedAgent.selection import checkpoint_key, plan_similarity
from domiknows.embodiedAgent.guidance import training_margin, margin_loss


def test_forecast_requires_closure_and_expires():
    f = GraspFeedback()
    chunk = np.zeros((2, 7))
    chunk[:, 6] = 1
    point = np.array([.04, 0., 0.])
    f.forecast(chunk, point)
    assert f.target is None
    chunk[1, 6] = 0
    chunk[1, :3] = point
    f.forecast(chunk, np.ones(3))
    chunk[:, 6] = 1
    f.forecast(chunk)
    assert np.allclose(f.target, point)
    proposed = np.full(7, -.1)
    result = f.command(np.zeros(7), proposed, "pick")
    assert 0 < result[0] <= .025 and result[6] == 1
    for _ in range(3):
        f.forecast(chunk)
    assert f.target is None


def test_stalled_approach_preserves_wrist_then_recovers():
    f, window = GraspFeedback(), ProgressWindow()
    start, pose = np.zeros(7), np.ones(7) * .02
    f.target = pose[:3]
    for _ in range(4):
        f.track(start, start)
    window.off_target = f.stale
    _, trial = next(window.retries(start, pose, True))
    assert np.allclose(trial[3:6], 0) and np.allclose(trial[:3], pose[:3])
    f.track(start, pose)
    assert not f.stale


def test_height_before_acquisition_cannot_certify_lift():
    f = GraspFeedback()
    pose = np.zeros(7)
    f.observe(True, True, .09, actual=pose)
    pose[2] = .02
    for _ in range(4):
        f.observe(True, False, .11, actual=pose)
    assert not f.retained and not f.lifted
    pose[2] = .06
    for _ in range(3):
        f.observe(True, False, .15, actual=pose)
    assert f.retained


def test_residuals_preserve_existing_goals_and_prepare_before_placement():
    placed = True, 'inside', ('x', 'basket')
    move = True, 'inside', ('y', 'basket')
    clean = False, 'dirty', ('y',)
    world = SimpleNamespace(grounded=SimpleNamespace(facts=SimpleNamespace(
        positive={('inside', 'x', 'basket'), ('dirty', 'y')})))
    planner = SimpleNamespace(alternatives=[(placed, move, clean)])
    assert next(residual_options(planner, world)) == (clean, move)


def test_close_validation_scores_use_edit_similarity_after_goal():
    assert plan_similarity([1, 2, 3], [1, 3]) == 1 - 1/3
    a = dict(observed_success=1., exact_sequence=.21, plan_similarity=.4)
    b = dict(observed_success=1., exact_sequence=.20, plan_similarity=.6)
    assert checkpoint_key(b, 1) > checkpoint_key(a, 1)
    b['observed_success'] = .99
    assert checkpoint_key(b, 1) < checkpoint_key(a, 1)


def test_gradient_against_multiple_legal_alternatives():
    logits = torch.tensor([[1., 2., 1.5, 5.]], requires_grad=True)
    with training_margin(.15):
        margin_loss(logits, torch.tensor([0]), {0: [0, 1, 2]}).backward()
    assert logits.grad[0, 1] > logits.grad[0, 2] > 0 and logits.grad[0, 3] == 0
