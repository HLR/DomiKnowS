import numpy as np
import torch

from domiknows.embodiedAgent.selection import checkpoint_key
from domiknows.embodiedAgent.quantified import combine
from domiknows.embodiedAgent.operations import prerequisites
from domiknows.embodiedAgent.control_learning import GraspFeedback, relative_grasp_loss


def test_observed_goals_before_exact_then_recall():
    a = dict(observed_success=.95, exact_sequence=.4, goal_success=.1)
    b = dict(observed_success=.94, exact_sequence=.9, goal_success=1.)
    assert checkpoint_key(a, 2, visual=.9) > checkpoint_key(b, 1, visual=.9)
    b["observed_success"] = .95
    assert checkpoint_key(b, 2) > checkpoint_key(a, 1)


def test_matching_across_clauses():
    def edge(x, y):
        return ((True, "inside", (x, y)),)
    rows = combine([[edge("a", "u"), edge("a", "v")], [edge("a", "v")]])
    assert rows[0] == edge("a", "v") * 2


def test_outer_before_inner():
    facts = {("closed", "a"), ("closed", "b"), ("inside", "c", "b"), ("inside", "b", "a")}
    assert list(prerequisites([("right_grasp", "c")], facts, [])) == [
        ("open", "a"), ("open", "b"), ("right_grasp", "c")]


def test_visual_forecast_and_retention():
    feedback = GraspFeedback()
    feedback.forecast(np.array([[.2, 0, 0, 0, 0, 0, 0]]))
    cmd = feedback.command(np.zeros(7), np.zeros(7), "pick")
    assert cmd[0] > 0 and cmd[6] == 1
    assert not feedback.observe(True, True, 0)
    assert not feedback.observe(False, False, .1)
    assert not feedback.retained
    assert not feedback.observe(False, False, .1)
    assert feedback.observe(False, False, .1)
    feedback.observe(True, True, .06)
    assert not feedback.retained
    feedback.observe(True, False, .06)
    feedback.observe(True, False, .06)
    assert feedback.retained
    feedback.observe(False, False, .06)
    assert not feedback.retained


def test_grasp_forecast_gradient_and_mask():
    target = torch.zeros(2, 3, 7)
    pred = torch.ones_like(target, requires_grad=True)
    loss = relative_grasp_loss(pred, target, torch.zeros(2, 3), torch.tensor([2, 1]), torch.tensor([True, False]))
    loss.backward()
    assert pred.grad[0, 2].abs().sum() > 0 and pred.grad[1].abs().sum() == 0
