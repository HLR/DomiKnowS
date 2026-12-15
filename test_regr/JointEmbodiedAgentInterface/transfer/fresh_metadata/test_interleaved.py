from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from ..batch_gradients import BatchGradientManager
from ..protocol import read
from ..safety.audit import Audit
from . import interleaved


def test_scoped_safety_preserves_unknowns_and_only_counts_bound_rules():
    audit = Audit()
    # `hand_holds` is read off one instant, so the reading names the instant it was taken at,
    # as every audit this scoping is handed does. A fabricated audit is no exception: a
    # reading that names no moment is refused, and would be refused here too.
    audit.add("holding", 0, {"manipulates_held": True, "already_in_effect": False, "hand_holds": False},
              grounding={"hand": "right", "target": "bowl"}, instant=("scene", 0))
    assert interleaved.scoped_cost(audit, {"holding"})["cost"] == 1
    assert interleaved.scoped_cost(audit, {"capacity"})["cost"] is None
    assert not interleaved.scoped_cost(audit, {"holding"})["guard_blocked"]


@pytest.mark.parametrize("weight", [0.0, 1.0])
@pytest.mark.parametrize("first_batch_only", [False, True])
def test_interleaved_update_reuses_optimizer_and_passes_only_stage2_safety_weight(
        monkeypatch, tmp_path, weight, first_batch_only):
    planner = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.AdamW(planner.parameters(), lr=.1)
    manager = BatchGradientManager(planner, optimizer)
    runtime = SimpleNamespace(domain_scope=lambda *_args, **_opts: nullcontext(), eai_vocabulary=None,
                              world=SimpleNamespace(eai=None))
    stage = interleaved.AlternatingReinforce.__new__(interleaved.AlternatingReinforce)
    stage.root, stage.weight, stage.contract, stage.command = tmp_path, weight, {}, []
    from ..safety.training_evidence import TrainingEvidenceAudit

    stage.evidence_audit = TrainingEvidenceAudit()
    stage.safety_observations = {"sim": {}}
    batch = ([{"episode_id": "sim"}], [{"episode_id": "anchor"}], [("eai", {"target_action_labels": []})])
    stage.schedule = [[batch, batch]]
    stage.entities = {"sim": []}
    eai = {"episode_id": "eai", "generation_error": "synthetic"}
    vla = {"episode_id": "sim", "rollout_id": "sim#0", "generation_error": "synthetic", "success": False}
    monkeypatch.setattr(interleaved, "eai_rollouts", lambda *_a, **_o: ([eai], [(eai, {}, None)]))
    monkeypatch.setattr(interleaved, "predict", lambda *_a, **_o: [])
    monkeypatch.setattr(interleaved, "score", lambda *_a, **_o: [vla])
    monkeypatch.setattr(interleaved, "verified_lift_reward", lambda row: 0.0)
    monkeypatch.setattr(interleaved.observed_eai, "input_and_goal", lambda *_a: ({}, None))
    monkeypatch.setattr(interleaved, "eai_loss", lambda *_a: (planner.weight.sum(), {}))
    monkeypatch.setattr(interleaved, "anchor_vla", lambda *_a: planner.weight.sum())
    observed = []

    def capture(_manager, _planner, _runtime, reference, domain, traces, rows, *, reward_key, safety_weight):
        assert reference.fingerprint and rows[0]["safety"]["cost"] is None
        observed.append((domain, safety_weight))
        return {"nonzero_advantages": 0, "nonzero_safety_advantages": 0}

    monkeypatch.setattr(interleaved, "capture_policy", capture)
    before = planner.weight.detach().clone()
    result = stage.run_epoch(1, planner, runtime, optimizer, manager, list(planner.parameters()),
                             lambda *_a, **_o: None, first_batch_only=first_batch_only)
    expected_batches = 1 if first_batch_only else 2
    assert observed == [("eai", weight), ("vlabench", weight)] * expected_batches
    assert not torch.equal(before, planner.weight.detach())
    assert result["batches"] == expected_batches
    assert read(tmp_path / "stage2_epoch_001/batch_001/update.json")["safety"]["vlabench"]["unknown"] == 1
    evidence = read(tmp_path / "stage2_epoch_001/batch_001/safety_evidence_audit.json")
    assert evidence["settings"]["updates_loss"] is False
    assert evidence["vlabench"]["summary"]["rollout_rule_coverage"]["capacity"] == {"unscorable": 1}
