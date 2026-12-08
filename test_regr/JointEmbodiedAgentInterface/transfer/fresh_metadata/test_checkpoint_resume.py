from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from ..protocol import freeze, read, sha
from . import evaluate
from .checkpoint import restore_stage1_training, stage1_resume_record
from .train import save_snapshot


def training_state():
    planner = torch.nn.Module()
    planner.lora_example = torch.nn.Parameter(torch.rand(2))
    planner.label_heads = torch.nn.Linear(1, 1)
    planner.base = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
    heads = torch.nn.ModuleList([torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)])
    pmd = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW([p for p in planner.parameters() if p.requires_grad])
    head_optimizer = torch.optim.AdamW(heads.parameters())
    dual_optimizer = torch.optim.Adam(pmd.parameters())
    program = SimpleNamespace(pmd_programs={'vlabench': SimpleNamespace(cmodel=pmd)},
                              dual_optimizers={'vlabench': dual_optimizer}, dfa_loss_rounds=0)
    return planner, heads, optimizer, head_optimizer, program


def test_stage1_resume_restores_both_heads_and_all_optimizers(tmp_path):
    config = {'interleaved': {'safety_weight': 1}, 'source_manifest_sha256': 'source'}
    freeze(tmp_path/'config.json', config)
    freeze(tmp_path/'settings.json', {'config_sha256': sha(tmp_path/'config.json'),
                                     'source_manifest_sha256': 'source', 'epochs': 8})
    freeze(tmp_path/'permutation_audit.json', {'passed': True})
    freeze(tmp_path/'stage2_schedule.json', [['first']])
    path = tmp_path/'joint_epoch_001.pt'
    freeze(tmp_path/'epoch_001.json', {'epoch': 1, 'checkpoint': str(path)})
    planner, heads, optimizer, head_optimizer, program = training_state()
    original_optimizers = (optimizer, head_optimizer, program.dual_optimizers['vlabench'])
    for opt in original_optimizers:
        for parameter in opt.param_groups[0]['params']:
            parameter.sum().backward()
        opt.step()
    program.dfa_loss_rounds = 450
    save_snapshot(path, planner, heads, optimizer, head_optimizer, program, tmp_path, 1)

    with pytest.raises(ValueError, match='safety arm'):
        stage1_resume_record(path, {**config, 'interleaved': {'safety_weight': 0}})
    record = stage1_resume_record(path, config)
    resumed = training_state()
    restore_stage1_training(record, *resumed)
    new_planner, new_heads, new_opt, new_head_opt, new_program = resumed
    assert torch.equal(new_planner.lora_example, planner.lora_example)
    assert torch.equal(new_planner.label_heads.weight, planner.label_heads.weight)
    assert not new_planner.base.requires_grad
    for old_head, new_head in zip(heads, new_heads):
        assert torch.equal(old_head.weight, new_head.weight)
    assert torch.equal(program.pmd_programs['vlabench'].cmodel.weight,
                       new_program.pmd_programs['vlabench'].cmodel.weight)
    assert new_program.dfa_loss_rounds == 450
    for old, new in zip(original_optimizers, (new_opt, new_head_opt, new_program.dual_optimizers['vlabench'])):
        old_state, new_state = old.state_dict()['state'], new.state_dict()['state']
        assert old_state.keys() == new_state.keys()
        for index, state in old_state.items():
            assert all(torch.equal(value, new_state[index][key]) for key, value in state.items())


@pytest.mark.parametrize("epoch", [1, 2])
def test_snapshot_validation_loads_supervised_and_rl_epochs(tmp_path, monkeypatch, epoch):
    root = tmp_path / "training"
    config = {"interleaved": {"safety_weight": 1}}
    freeze(root / "config.json", config)
    freeze(root / "settings.json", {"config_sha256": sha(root / "config.json")})
    snapshot = root / f"joint_epoch_{epoch:03d}.pt"
    trained = training_state()
    save_snapshot(snapshot, *trained, root, epoch)

    planner, *_ = training_state()
    runtime = object()
    eai_valid = ["eai-example"]
    splits = {"validation": ["vla-example"]}
    monkeypatch.setattr(evaluate, "verify", lambda actual: None)
    monkeypatch.setattr(evaluate, "build_runtime",
                        lambda *_: (None, (runtime, None, eai_valid, splits, None)))
    monkeypatch.setattr(evaluate, "fresh_planner", lambda *_: planner)
    monkeypatch.setattr(evaluate, "common_prompt", lambda _: nullcontext())

    def views(split, view_epoch, permute):
        assert (split, view_epoch) == ("validation", 0)
        return None, None, ["permuted" if permute else "canonical"]

    monkeypatch.setattr(evaluate, "source_data", lambda *_: (views, None, None))
    output = tmp_path / "validation"

    def score(model, world, canonical, permuted, vla, eai, out, number):
        assert not model.training
        torch.testing.assert_close(model.lora_example, trained[0].lora_example)
        assert (world, canonical, permuted) == (runtime, ["canonical"], ["permuted"])
        assert (vla, eai, out, number) == (splits["validation"], eai_valid, output, epoch)
        return {"epoch": number, "eai_successes": 37}

    monkeypatch.setattr(evaluate, "validate", score)
    report = evaluate.validate_snapshot(root, epoch, output)
    assert report == read(output / "report.json")
    assert report["checkpoint_sha256"] == sha(snapshot)
    assert read(output / "status.json")["stage"] == "validation-complete"
    with pytest.raises(FileExistsError):
        evaluate.validate_snapshot(root, epoch, output)
