"""Train-split reward coverage and matched source replay diagnostics."""

from collections import defaultdict
import json
import math
import random
import time

from .protocol import freeze, read, sha


PROGRESS_WEIGHT = 0.25
PROBE_SIGMAS = (0.001, 0.002, 0.004)
PROBE_DRAWS = 8
PROBE_EAI_EPISODES = 32
SCALEUP_EPOCHS = 3


def verified_progress(row):
    """Reward gained top-level goal credit from the independent EAI evaluator."""
    if row.get("generation_error") or row.get("execution_error") or row.get("unresolved"):
        return 0.0
    if row["success"]:
        return 1.0
    return PROGRESS_WEIGHT * max(0.0, row["recall"] - row["initial_recall"])


def matched_schedule(rows, anchors, train_eai, rng, *, generations, schedule_batches, unique_eai=False):
    schedule = []
    for _ in range(generations):
        batches = schedule_batches(rows, anchors, rng)
        pool = iter(rng.sample(range(len(train_eai)), sum(len(batch) for batch, _ in batches))) if unique_eai else None
        epoch = []
        for batch, replay in batches:
            indices = (rng.sample(range(len(train_eai)), len(batch)) if pool is None else
                       [next(pool) for _ in batch])
            epoch.append((batch, replay, [(f"eai/train/{index:03d}", train_eai[index]) for index in indices]))
        schedule.append(epoch)
    return schedule


def probe_eai_items(train_eai, rng):
    groups = defaultdict(list)
    for index, item in enumerate(train_eai):
        group = str(item.get("task_name") or item.get("task") or "unspecified")
        groups[group].append((f"eai/train/{index:03d}", item))
    buckets = list(groups.values())
    rng.shuffle(buckets)
    for bucket in buckets:
        rng.shuffle(bucket)
    items = []
    while buckets and len(items) < PROBE_EAI_EPISODES:
        items.extend(bucket.pop() for bucket in buckets[:PROBE_EAI_EPISODES - len(items)])
        buckets = [bucket for bucket in buckets if bucket]
    if len(items) != PROBE_EAI_EPISODES:
        raise ValueError("insufficient EAI training identities for the reward probe")
    return items


def pair_coverage(records, population, *, plan_key, progress=False):
    cases = defaultdict(dict)
    for row in records:
        cases[row["episode_id"]][row["es_candidate"]] = row
    fitness = population.reward_differences(records)
    details = []
    for pair in range(len(population.noise_seeds)):
        signs = [(case[2 * pair], case[2 * pair + 1]) for case in cases.values()]
        result = {
            "changed_plans": sum(x[plan_key] != y[plan_key] for x, y in signs),
            "different_success": sum(x["success"] != y["success"] for x, y in signs),
            "success_count_delta": fitness["pair_success_differences"][pair],
        }
        if progress:
            reward = "verified_progress_reward"
            delta = math.fsum(x[reward] - y[reward] for x, y in signs)
            result.update(
                different_progress_reward=sum(x[reward] != y[reward] for x, y in signs),
                tied_success_with_different_progress=sum(
                    x["success"] == y["success"] and x[reward] != y[reward] for x, y in signs),
                progress_reward_sum_delta=delta,
            )
        details.append(result)
    return {**fitness, "pair_details": details, "generation_errors": sum(bool(r["generation_error"]) for r in records)}


def probe(args):
    from . import source_stage2 as stage2
    from .batch_gradients import BatchGradientManager
    from .fresh_metadata.checkpoint import load_planner_snapshot
    from .repair.common import build_runtime, fresh_planner

    config, initialization, rows, contract, command, settings = stage2.source_inputs(args)
    training = [row for row in rows if row["split"] == "training"]
    settings["probe"] = {"sigmas": PROBE_SIGMAS, "draws": PROBE_DRAWS, "eai_count": PROBE_EAI_EPISODES,
                         "partial_credit_weight": PROGRESS_WEIGHT, "optimizer_updates": False,
                         "source_sim_ids": [row["episode_id"] for row in training]}
    if args.validate_only:
        print(json.dumps(settings))
        return
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    freeze(root / "settings.json", settings)
    _, (runtime, train_eai, *_) = build_runtime(config, root / "runtime", args.device)
    planner = load_planner_snapshot(fresh_planner(config, runtime, "joint"), initialization)
    eai_items = probe_eai_items(train_eai, random.Random(stage2.RECIPE["seed"]))
    freeze(root / "eai_sample.json", [key for key, _ in eai_items])
    parameters = BatchGradientManager(planner)
    for sigma in PROBE_SIGMAS:
        print(f"[source-stage2-probe] sigma={sigma} pairs={PROBE_DRAWS // 2} starts", flush=True)
        step = root / f"sigma_{sigma:g}"
        # Keep the same noise directions and sampling seeds at every scale.
        eai, _, vla, _, domains = stage2.evolution_rollouts(
            planner, runtime, parameters, eai_items, training, step, {**contract, "split": "training"},
            command, 0, 0, sigma=sigma, draws=PROBE_DRAWS, progress=True,
        )
        freeze(step / "eai_rollouts.json", eai)
        result = {"sigma": sigma,
                  "eai": pair_coverage(eai, domains["eai"][0], plan_key="labels", progress=True),
                  "vlabench": pair_coverage(vla, domains["vlabench"][0], plan_key="prediction")}
        freeze(step / "coverage.json", result)
        print(f"[source-stage2-probe] sigma={sigma} complete: binary informative pairs "
              f"EAI={result['eai']['informative_pairs']} VLABench={result['vlabench']['informative_pairs']}", flush=True)
    freeze(root / "report.json", {"settings_sha256": sha(root / "settings.json"), "optimizer_updates": 0,
                                  "results": [read(root / f"sigma_{sigma:g}" / "coverage.json")
                                              for sigma in PROBE_SIGMAS]})


def matched_comparison(reinforce, replay, *, epoch=None):
    from .source_stage2 import MATCHED_RECIPE, RECIPE
    from .target_rl import paired_report

    settings = {}
    reports = {}
    for mode, root in (("reinforce", reinforce), ("replay", replay)):
        settings[mode] = read(root / "settings.json")
        reports[mode] = read((root if epoch is None else root / f"generation_{epoch}") / "report.json")
        if (settings[mode].pop("optimizer_mode") != mode or reports[mode]["optimizer_mode"] != mode or
                settings[mode].get("matched_recipe") != MATCHED_RECIPE or
                sha(reports[mode]["checkpoint"]) != reports[mode]["checkpoint_sha256"]):
            raise ValueError(f"invalid matched {mode} run")
    schedule = read(replay / "schedule.json")
    if settings["reinforce"] != settings["replay"] or read(reinforce / "schedule.json") != schedule:
        raise ValueError("the comparison arms must match on settings and batch identities")
    if epoch is not None:
        schedule = [row for row in schedule if row["generation"] <= epoch]
    for root in (reinforce, replay):
        for row in schedule:
            update = read(root / f"generation_{row['generation']}" / f"step_{row['batch']}" / "update.json")
            if update.get("skipped") or not update.get("shared_update", {}).get("finite"):
                raise ValueError("matched comparison requires every scheduled optimizer step")
    for file in ("eai.json", "native/scores.json"):
        left, right = [read(root / "baseline" / file) for root in (replay, reinforce)]
        identity = lambda rows: [(row["episode_id"], row["input_hash"], row.get("policy_hash"),
                                  row["labels"], row["success"]) for row in rows]
        if identity(left) != identity(right):
            raise ValueError("the arms did not reproduce the same Epoch 6 baseline")
    validation = "final" if epoch is None else f"generation_{epoch}/validation"
    replay_eai, reinforce_eai = [read(root / validation / "eai.json") for root in (replay, reinforce)]
    if [(r["episode_id"], r["input_hash"]) for r in replay_eai] != [
            (r["episode_id"], r["input_hash"]) for r in reinforce_eai]:
        raise ValueError("evaluation EAI inputs differ")
    pairs = [(left["success"], right["success"]) for left, right in zip(replay_eai, reinforce_eai, strict=True)]
    native = [read(root / validation / "native/scores.json") for root in (replay, reinforce)]
    if {r["episode_id"]: r["policy_hash"] for r in native[0]} != {
            r["episode_id"]: r["policy_hash"] for r in native[1]}:
        raise ValueError("evaluation VLABench constraints differ")
    return {
        "settings": settings["reinforce"], "reports": reports, "source_only": True,
        "optimizer_steps_per_arm": len(schedule), "generations": RECIPE["generations"] if epoch is None else epoch,
        "replay_control": "supervised replay plus the common Epoch 6 KL term",
        "reinforce_minus_replay": {
            "eai": {"wins": pairs.count((False, True)), "losses": pairs.count((True, False)),
                    "unchanged": sum(x == y for x, y in pairs)},
            "vlabench": paired_report(*native, clustered=True),
        },
    }


def compare(args):
    freeze(args.output, matched_comparison(args.reinforce, args.replay, epoch=args.epoch))


def continuation(comparison):
    rl, control = (comparison["reports"][arm] for arm in ("reinforce", "replay"))
    contrast = comparison["reinforce_minus_replay"]["vlabench"]
    reasons = []
    if not rl["qualified"]:
        reasons.append("reinforce_source_qualification")
    if contrast["gains"] <= contrast["losses"]:
        reasons.append("no_net_native_gain_over_replay")
    if rl["eai"]["after"]["successes"] < control["eai"]["after"]["successes"]:
        reasons.append("eai_success_below_replay")
    return {"continue": not reasons, "reasons": reasons}


def campaign_gate(root, arm):
    """Pause after epoch 1 until both immutable epoch reports are available."""
    gate = root / "epoch_1_decision.json"
    reports = {name: root / name / "generation_1" / "report.json" for name in ("reinforce", "replay")}
    print(f"[source-stage2] {arm} waiting for the matched epoch-1 decision", flush=True)
    while True:
        abort = root / "abort.json"
        if abort.exists():
            raise RuntimeError(f"matched campaign aborted: {read(abort)['error']}")
        if gate.exists():
            result = read(gate)
            if (result["epoch_report_sha256"] != {name: sha(path) for name, path in reports.items()} or
                    result["comparison_sha256"] != sha(root / "epoch_1_comparison.json")):
                raise ValueError("matched campaign gate refers to different epoch-1 reports")
            return result
        if arm == "reinforce" and all(path.exists() for path in reports.values()):
            comparison = matched_comparison(root / "reinforce", root / "replay", epoch=1)
            freeze(root / "epoch_1_comparison.json", comparison)
            freeze(gate, {**continuation(comparison), "comparison_sha256": sha(root / "epoch_1_comparison.json"),
                          "epoch_report_sha256": {name: sha(path) for name, path in reports.items()}})
        else:
            time.sleep(10)
