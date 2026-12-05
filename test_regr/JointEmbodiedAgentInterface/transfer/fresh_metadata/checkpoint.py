"""Load verified Fresh Joint snapshots for evaluation or continued training."""

from pathlib import Path

import torch

from ..protocol import read, sha
from ..repair.common import fresh_planner


FORMAT = "fresh-joint-metadata-preference-v1"


def checkpoint_record(archive, epoch, *, verify_base=True):
    archive = Path(archive)
    config_file = archive / "config.json"
    config, protocol = read(config_file), read(archive / "protocol.json")
    path = protocol["checkpoint"]
    settings = Path(protocol["training_root"]) / "settings.json"
    if (protocol["epoch"] != epoch or sha(config_file) != protocol["config_sha256"]
            or sha(path) != protocol["checkpoint_sha256"]
            or sha(settings) != protocol["training_settings_sha256"]):
        raise ValueError("Stage 1 checkpoint or archived ancestry differs")
    model_source = read(config["model_source"])
    base_files = model_source["planner_files"]
    if model_source["planner_model"] != config["model"] or not base_files:
        raise ValueError("pretrained base model identity differs")
    if verify_base:
        for relative, expected in base_files.items():
            if sha(Path(config["model"]) / relative) != expected:
                raise ValueError(f"pretrained base model file changed: {relative}")
    return config, {"path": path, "epoch": epoch, "sha256": protocol["checkpoint_sha256"],
                    "settings_sha256": protocol["training_settings_sha256"],
                    "config_sha256": protocol["config_sha256"], "pretrained_base_files": base_files}


def _load_snapshot(record):
    if sha(record["path"]) != record["sha256"]:
        raise ValueError("Stage 1 weights changed before loading")
    snapshot = torch.load(record["path"], map_location="cpu", weights_only=True)
    if (snapshot.get("format"), snapshot.get("epoch"), snapshot.get("settings_sha256")) != (
            FORMAT, record["epoch"], record["settings_sha256"]):
        raise ValueError("incompatible Stage 1 format, epoch, or lineage")
    return snapshot


def _restore_planner(planner, state):
    expected = {name for name, _ in planner.named_parameters()
                if "lora_" in name or name.startswith("label_heads.")}
    if not expected or set(state) != expected:
        raise ValueError("Stage 1 LoRA or label-head parameters differ")
    loaded = planner.load_state_dict(state, strict=False)
    if loaded.unexpected_keys or expected.intersection(loaded.missing_keys):
        raise ValueError("Stage 1 weights did not load")
    for name, parameter in planner.named_parameters():
        if name not in expected and parameter.requires_grad:
            raise ValueError(f"pretrained base parameter is trainable: {name}")


def load_planner_snapshot(planner, record):
    _restore_planner(planner, _load_snapshot(record)["planner"])
    planner.eval()
    return planner


def stage1_resume_record(path, config):
    """Identify an interleaved Stage 1 boundary and bind the saved training protocol."""
    path = Path(path).resolve()
    archived = path.parent
    prior_config = read(archived / "config.json")
    locations = {"output", "source", "source_manifest", "source_manifest_sha256"}
    if ("interleaved" not in config or
            {k: v for k, v in config.items() if k not in locations} !=
            {k: v for k, v in prior_config.items() if k not in locations}):
        raise ValueError("interleaved recipe, safety arm, or immutable training inputs changed")
    settings_file = archived / "settings.json"
    settings = read(settings_file)
    if (settings["config_sha256"] != sha(archived / "config.json") or
            settings["source_manifest_sha256"] != prior_config["source_manifest_sha256"]):
        raise ValueError("archived Stage 1 settings and configuration differ")
    meta = read(path.with_suffix(".json"))
    epoch = meta["epoch"]
    if (type(epoch) is not int or epoch < 1 or epoch % 2 != 1 or epoch >= settings["epochs"] or
            path.name != f"joint_epoch_{epoch:03d}.pt" or meta["format"] != FORMAT):
        raise ValueError("resume requires a completed interleaved Stage 1 epoch checkpoint")
    report = archived / f"epoch_{epoch:03d}.json"
    validation = read(report)
    if validation["epoch"] != epoch or Path(validation["checkpoint"]).resolve() != path:
        raise ValueError("Stage 1 validation report does not match the checkpoint")
    audit = archived / "permutation_audit.json"
    if not read(audit)["passed"]:
        raise ValueError("archived source permutation audit did not pass")
    return {"path": str(path), "sha256": meta["sha256"], "epoch": epoch,
            "settings_sha256": sha(settings_file), "validation_sha256": sha(report),
            "permutation_audit_sha256": sha(audit), "schedule_sha256": sha(archived / "stage2_schedule.json")}


def restore_stage1_training(record, planner, heads, optimizer, head_optimizer, program):
    snapshot = _load_snapshot(record)
    _restore_planner(planner, snapshot["planner"])
    heads[0].load_state_dict(snapshot["grounding"])
    heads[1].load_state_dict(snapshot["preference"])
    optimizer.load_state_dict(snapshot["planner_optimizer"])
    head_optimizer.load_state_dict(snapshot["head_optimizer"])
    program.pmd_programs["vlabench"].cmodel.load_state_dict(snapshot["pmd"])
    program.dual_optimizers["vlabench"].load_state_dict(snapshot["dual_optimizer"])
    program.dfa_loss_rounds = snapshot["dual_rounds"]


def load_frozen_planner(config, record, runtime):
    planner = load_planner_snapshot(fresh_planner(config, runtime, "joint"), record)
    planner.requires_grad_(False)
    planner._base_parameter_requires_grad = {parameter: False for parameter in planner.parameters()}
    return planner
