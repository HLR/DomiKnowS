import pytest
import torch
import torch.nn.functional as F

from test_regr.JointEmbodiedAgentInterface.transfer.fresh_metadata.preference_residual.evidence import pick_source_evidence
from test_regr.JointEmbodiedAgentInterface.transfer.fresh_metadata.preference_residual.objective import loss_for_pointer


class Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.correction = torch.nn.Parameter(torch.tensor([1., 0., .3, .2, .1, 0.]))

    def forward(self, query, features, visible):
        return self.correction + query

    def residual(self, scores, role, visible, vocabulary):
        return scores


def test_rank_mines_combined_scores_and_detaches_planner():
    model = Head()
    logits = torch.tensor([0., 7., 1., 2., 0., 100.], requires_grad=True)
    query = torch.tensor(0., requires_grad=True)
    step = {
        "query": query, "logits": logits, "role": 0, "target": 0,
        "allowed": torch.arange(5), "evidence_negative_labels": [1, 2, 3, 4],
    }
    ce, rank, count = loss_for_pointer(model, step, None, None, None, preference=True)
    expected = .5 * F.softplus(torch.tensor([6., 1.2, .3])).mean()
    assert count == 3
    assert rank.item() == pytest.approx(expected.item())
    (ce + rank).backward()
    assert logits.grad is None and query.grad is None
    assert model.correction.grad[1] > 0
    assert model.correction.grad[5] == 0


def test_absent_evidence_is_same_ce_and_adds_zero():
    model = Head()
    step = {
        "query": torch.tensor(0.), "logits": torch.zeros(6), "role": 0, "target": 0,
        "allowed": torch.arange(6), "evidence_negative_labels": [],
    }
    ce, rank, count = loss_for_pointer(model, step, None, None, None, preference=True)
    control, _, _ = loss_for_pointer(model, step, None, None, None, preference=False)
    assert rank == 0 and count == 0 and ce == control


def test_ordinal_uses_compiled_selection_and_abstains_on_incomplete_or_overlapping_tags():
    scene = {"task": {"components": [
        {"name": "history", "class": "Book"}, {"name": "biology", "class": "Book"},
        {"name": "table", "class": "Table"},
    ]}}
    markers = [
        {"id": 0, "view": 0, "box": [10, 10, 15, 15]},
        {"id": 1, "view": 0, "box": [50, 10, 15, 15]},
        {"id": 2, "view": 0, "box": [70, 40, 15, 15]},
    ]
    entities = ["history", "biology", "table"]
    query = "Pick the 2nd book from the left"
    assert pick_source_evidence(query, scene, entities, markers) == ("compiled_ordinal", 1, {0})
    assert pick_source_evidence(query, scene, entities, markers[1:]) is None
    markers[1]["box"][0] = 15
    assert pick_source_evidence(query, scene, entities, markers) is None
