"""Freeze the matched Joint input cohorts and bind their evidence receipts."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil

from test_regr.EmbodiedAgentInterface.dataset import load_eai_dataset
from test_regr.VLABenchAgentInterface.dataset import load_planning_examples, planning_metadata
from test_regr.VLABenchAgentInterface.dataset_protocol import dataset_episodes, scene_fingerprint
from test_regr.VLABenchAgentInterface.world_graph import PRIMITIVE_TASK_PATTERNS

from .rule_revision import FORMAT, JointRuleRevision, eai_identities, vlabench_identity


def _order(seed, identity):
    return sha256(f"{seed}:{identity}".encode()).digest()


def _partition_groups(rows, seed):
    groups = sorted({row["group"] for row in rows}, key=lambda group: _order(seed, group))
    if len(groups) < 2:
        raise ValueError("optimizer and development require separate scene groups")
    development = set(groups[:max(1, len(groups) // 5)])
    return {"optimizer": [row for row in rows if row["group"] not in development],
            "development": [row for row in rows if row["group"] in development]}


def _freeze_eai(source, destination, evidence_rows, seed, max_steps=60):
    import pyarrow.parquet as parquet

    behavior = parquet.ParquetFile(source / "behavior.parquet").read().to_pylist()
    virtualhome = parquet.ParquetFile(source / "virtualhome.parquet").read().to_pylist()
    if (len(behavior), len(virtualhome)) != (100, 338):
        raise ValueError("the ordered EAI benchmark requires 100 BEHAVIOR and 338 VirtualHome rows")
    raw = [*behavior, *virtualhome]
    serialized = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in raw)
    if destination.exists() and destination.read_text(encoding="utf-8") != serialized:
        raise ValueError("frozen EAI corpus differs")
    destination.write_text(serialized, encoding="utf-8")

    groups = []
    for row in behavior:
        match = re.search(r"_\d+_(.+?)_int_\d+_", row["task_id"])
        if match is None:
            raise ValueError(f"cannot identify BEHAVIOR scene for {row['task_id']}")
        groups.append(f"behavior-{match.group(1)}")
    groups.extend(f"virtualhome-program-{row['task_id'].rsplit('_', 1)[0]}" for row in virtualhome)
    evidence_groups = {row["group"] for row in evidence_rows}
    evidence_ids = {row["episode_id"].split(":")[-1] for row in evidence_rows}
    evidence_groups.update(group for row, group in zip(raw, groups) if row["task_id"] in evidence_ids)
    examples = load_eai_dataset(data_path=destination, max_steps=max_steps)
    entries = [{**entry, "group": group} for entry, group in zip(eai_identities(examples), groups)]
    canonical = entries[-88:]
    if evidence_groups & {row["group"] for row in canonical}:
        raise ValueError("EAI rule evidence shares a program family with the canonical final cohort")
    behavior_groups = {row["group"] for row in entries[:100]} - evidence_groups
    supplemental_group = min(behavior_groups, key=lambda group: _order(seed, group))
    supplemental = [row for row in entries[:100] if row["group"] == supplemental_group]
    unique_final_groups = {row["group"] for row in (*canonical, *supplemental)}
    reserved = unique_final_groups | evidence_groups
    partitions = _partition_groups([row for row in entries if row["group"] not in reserved], seed)
    partitions["final"] = [*canonical, *supplemental]
    return partitions


def _freeze_vlabench(training, official, destination, evidence_rows, seed):
    training_rows = load_planning_examples(training)
    scene_hashes = {scene_fingerprint(training / row.episode_id) for row in training_rows}
    evidence_groups = {row["group"] for row in evidence_rows}
    if scene_hashes & evidence_groups:
        raise ValueError("VLABench training overlaps revision evidence")
    by_task = defaultdict(list)
    for path in dataset_episodes(official):
        identity = path.relative_to(official).as_posix()
        task, _ = planning_metadata(identity)
        if task in PRIMITIVE_TASK_PATTERNS:
            by_task[task].append((identity, path))
    seen = scene_hashes | evidence_groups
    selected = set()
    for task in PRIMITIVE_TASK_PATTERNS:
        matches = sorted(by_task[task], key=lambda item: _order(seed, item[0]))
        task_count = 0
        for identity, path in matches:
            group = scene_fingerprint(path)
            if group in seen:
                continue
            destination_path = destination / identity
            if not destination_path.exists():
                shutil.copytree(path, destination_path)
            if scene_fingerprint(destination_path) != group:
                raise ValueError(f"frozen planning scene differs for {identity}")
            selected.add(identity)
            seen.add(group)
            task_count += 1
            if task_count == 20:
                break
    if not selected:
        raise ValueError("no independent official planning scenes for the Joint native tasks")
    final_rows = load_planning_examples(destination)
    if len(final_rows) != len(selected) or {row.episode_id for row in final_rows} != selected:
        raise ValueError("final planning directory differs from the frozen selection")

    def entries(rows, root):
        return [{"id": row.episode_id, "identity": vlabench_identity(row),
                 "group": row.scene_group or scene_fingerprint(root / row.episode_id)} for row in rows]

    partitions = _partition_groups(entries(training_rows, training), seed)
    partitions["final"] = entries(final_rows, destination)
    return partitions


def freeze(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    receipt_root = args.receipts.resolve()
    fragment = json.loads((receipt_root / "evidence-fragment.json").read_text(encoding="utf-8"))["evidence"]
    measured = defaultdict(list)
    for domain, splits in fragment.items():
        for receipts in splits.values():
            for receipt in receipts:
                relative = Path(receipt["path"])
                source = (receipt_root / relative).resolve()
                target = (output / relative).resolve()
                if not source.is_relative_to(receipt_root) or not target.is_relative_to(output):
                    raise ValueError("receipt is outside its frozen input root")
                content = source.read_bytes()
                if sha256(content).hexdigest() != receipt["sha256"]:
                    raise ValueError(f"receipt checksum differs: {relative}")
                if target.exists() and target.read_bytes() != content:
                    raise ValueError(f"frozen receipt differs: {relative}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
                measured[domain].extend(json.loads(content)["transitions"])
    eai_path = output / "eai.jsonl"
    final_planning = output / "vlabench-final-planning"
    eai = _freeze_eai(args.parquet, eai_path, measured["eai"], args.split_seed, args.eai_max_steps)
    vla = _freeze_vlabench(args.vla_train.resolve(), args.vla_official.resolve(), final_planning,
                          measured["vlabench"], args.split_seed)
    native = {split: [] for split in ("optimizer", "development", "final")}
    for index, task in enumerate(PRIMITIVE_TASK_PATTERNS):
        for split, offset, count in (("optimizer", 0, 12), ("development", 100, 3), ("final", 200, 20)):
            for i in range(count):
                seed = 97000000 + 1000 * index + offset + i
                native[split].append({"task": task, "seed": seed, "episode_id": f"joint-native:{task}:{seed}"})
    manifest = {"format": FORMAT, "split_seed": args.split_seed, "eai_max_steps": args.eai_max_steps,
                "datasets": {"eai": eai, "vlabench": vla},
                "native_rollouts": native, "evidence": fragment}
    path = output / "joint-rule-revision.json"
    data = json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != data:
        raise ValueError("refusing to replace a different frozen manifest")
    path.write_text(data, encoding="utf-8")
    campaign = JointRuleRevision(path, "frozen", training_seed=args.split_seed)
    campaign.final_eai = campaign.partition_eai(
        load_eai_dataset(data_path=eai_path, max_steps=args.eai_max_steps))["final"]
    report = campaign.preflight(PRIMITIVE_TASK_PATTERNS, require_full=True)
    report["datasets"] = {name: {split: len(rows) for split, rows in partitions.items()}
                          for name, partitions in manifest["datasets"].items()}
    report["vlabench_final_planning_tasks"] = dict(sorted(
        (task, sum(planning_metadata(row["id"])[0] == task for row in vla["final"]))
        for task in PRIMITIVE_TASK_PATTERNS
    ))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("parquet", "vla-train", "vla-official", "receipts", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--eai-max-steps", type=int, default=60)
    freeze(parser.parse_args())


if __name__ == "__main__":
    main()
