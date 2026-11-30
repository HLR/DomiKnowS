"""Population-normalized direct ES for the source-only Joint planner."""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import math
import multiprocessing
import random
import traceback

import torch

from .fresh_metadata.checkpoint import load_planner_snapshot
from .protocol import digest, freeze, sha
from .repair.common import build_runtime, save_checkpoint, seed
from .source_stage2_es import _seed


DENSE_FORMAT = "joint-source-es-dense-v1"
DENSE_POLICY = "dense-pretrained-merged-e6"


@dataclass(frozen=True)
class PaperES:
    population: int = 30
    sigma: float = .001
    alpha: float = .0005
    parameters: str = "full"

    def __post_init__(self):
        if (self.population < 2 or self.parameters not in ("full", "adapters") or
                any(not math.isfinite(value) or value <= 0 for value in (self.sigma, self.alpha))):
            raise ValueError("ES requires a population >= 2 and positive finite sigma and alpha")

    def seeds(self, iteration, seed_value):
        return tuple(_seed("paper-es", seed_value, iteration, n) for n in range(self.population))

    def normalize(self, rewards):
        if len(rewards) != self.population or not all(math.isfinite(value) for value in rewards):
            raise ValueError("every ES candidate must have a finite reward")
        if len(set(rewards)) == 1:
            return [0.] * len(rewards), rewards[0], 0.
        mean = math.fsum(rewards) / len(rewards)
        std = math.sqrt(math.fsum((value - mean) ** 2 for value in rewards) / len(rewards))
        return [(value - mean) / std for value in rewards], mean, std


class PlannerWeights:
    """Stream reproducible noise and restore an exact on-device center."""

    def __init__(self, planner, scope):
        self.tensors = tuple(sorted(
            (name, parameter) for name, parameter in planner.named_parameters()
            if scope == "full" or "lora_" in name or name.startswith("label_heads.")
        ))
        if (not self.tensors or any(not p.is_floating_point() for _, p in self.tensors) or
                len({p.device for _, p in self.tensors}) != 1):
            raise ValueError("ES requires floating-point parameters on exactly one device")
        self.device = self.tensors[0][1].device
        self.generator = torch.Generator(device=self.device)
        self.schema = digest([(name, list(p.shape), str(p.dtype)) for name, p in self.tensors])

    def noise(self, seed_value, name, parameter):
        self.generator.manual_seed(_seed(seed_value, name))
        return torch.randn(parameter.shape, generator=self.generator, device=self.device, dtype=torch.float32)

    @contextmanager
    def candidates(self, sigma):
        # Avoid full host allocations, and preserve BF16 bits on restoration.
        center = tuple(p.detach().clone() for _, p in self.tensors)

        @contextmanager
        def perturb(seed_value):
            with torch.no_grad():
                try:
                    for name, p in self.tensors:
                        noise = self.noise(seed_value, name, p)
                        p.copy_(noise.mul_(sigma).add_(p))
                    yield
                finally:
                    for (_, p), original in zip(self.tensors, center, strict=True):
                        p.copy_(original)

        yield perturb

    @torch.no_grad()
    def apply(self, seeds, z_scores, alpha):
        if not seeds or len(seeds) != len(z_scores) or not all(math.isfinite(z) for z in z_scores):
            raise ValueError("invalid normalized ES population")
        if not any(z_scores):
            return False
        weighted = [(s, z * alpha / len(seeds)) for s, z in zip(seeds, z_scores, strict=True) if z]
        shared_changed = False
        for name, p in self.tensors:
            update = torch.zeros_like(p, dtype=torch.float32)
            for seed_value, scale in weighted:
                update.add_(self.noise(seed_value, name, p), alpha=scale)
            updated = update.add_(p).to(p.dtype)
            if not shared_changed and name.startswith("model."):
                shared_changed = not torch.equal(updated, p)
            p.copy_(updated)
        return shared_changed

    @torch.no_grad()
    def center_signature(self):
        # Probe across the first, middle, and last entries of every tensor.
        samples = []
        for _, p in self.tensors:
            v = p.reshape(-1)
            indices = [0, v.numel() // 2, v.numel() - 1]
            samples.append(v[indices].float())
        return digest(torch.cat(samples).cpu().tolist())


def load_center(config, initialization, runtime, scope, device):
    from ..models import JointQwenVLPlanner
    from .repair.precision import default_policy

    seed()
    planner = JointQwenVLPlanner.from_pretrained(
        eai_vocabulary=runtime.eai_vocabulary, vlabench_vocabulary=runtime.vlabench_vocabulary,
        model_id=config["model"], load_in_4bit=scope == "adapters", gradient_checkpointing=False,
        decoder_hidden_size=config["decoder_hidden_size"], device=device,
    )
    load_planner_snapshot(planner, initialization)
    if scope == "full":
        planner.model = planner.model.merge_and_unload(safe_merge=True)
        planner.quant_matmul_policy = DENSE_POLICY
    else:
        planner.quant_matmul_policy = default_policy()
    planner.eval()
    planner.free_decoding = False
    return planner


def save_center(path, planner, runtime, recipe, iteration, settings_sha, provenance):
    if recipe.parameters == "adapters":
        save_checkpoint(path, planner, runtime, "joint", iteration, settings_sha, provenance=provenance)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError("preserve existing ES checkpoint")
    payload = {"format": DENSE_FORMAT, "iteration": iteration, "settings_sha256": settings_sha,
               "vocabularies": {d: list(planner.vocabulary(d).tokens) for d in ("eai", "vlabench")},
               "provenance": provenance, "precision": str(next(planner.model.parameters()).dtype)}
    staged = path.with_suffix(".tmp")
    # The zip serializer stages one device storage to host at a time.
    torch.save({**payload, "planner": planner.state_dict()}, staged)
    staged.replace(path)
    freeze(path.with_suffix(".json"), payload)


def load_dense_checkpoint(path, config, initialization, runtime, settings_sha, device):
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (data.get("format"), data.get("settings_sha256")) != (DENSE_FORMAT, settings_sha):
        raise ValueError("ES dense checkpoint format or settings differ")
    if data.get("provenance", {}).get("initial_checkpoint_sha256") != initialization["sha256"]:
        raise ValueError("ES dense checkpoint lineage differs")
    planner = load_center(config, initialization, runtime, "full", device)
    if (data["vocabularies"] != {d: list(planner.vocabulary(d).tokens) for d in ("eai", "vlabench")} or
            data["precision"] != str(next(planner.model.parameters()).dtype)):
        raise ValueError("ES dense checkpoint vocabulary or loading precision differs")
    planner.load_state_dict(data["planner"], strict=True)
    return planner


def collect(planner, runtime, weights, recipe, indexed_seeds, eai_items, vla_batch):
    from . import source_stage2 as stage

    scored, traces = [], []
    with weights.candidates(recipe.sigma) as perturb:
        for candidate, seed_value in indexed_seeds:
            with perturb(seed_value):
                eai, _ = stage.eai_rollouts(planner, runtime, eai_items, 1, greedy=True, log_progress=False)
                with stage.common_prompt(planner):
                    vla = stage.predict(planner, runtime, vla_batch, stage.EXECUTOR, 1, True,
                                        profile=stage.SOURCE_PROFILE)
            for row in eai:
                row["es_candidate"] = candidate
            for row, _, _ in vla:
                row["es_candidate"] = candidate
                row["rollout_id"] = f"{row['episode_id']}#{candidate}"
                # Scoring runs in a separate process and uses public emissions only.
                traces.append((row, None, None))
            scored.extend(eai)
    return scored, traces


def candidate_rewards(records, population, episode_ids):
    expected = set(episode_ids)
    per_candidate = [{} for _ in range(population)]
    fingerprints = {}
    for row in records:
        episode, number = row["episode_id"], row["es_candidate"]
        if not 0 <= number < population or episode not in expected or episode in per_candidate[number]:
            raise ValueError("unexpected or repeated ES candidate outcome")
        identity = (row["input_hash"], row.get("policy_hash"))
        if fingerprints.setdefault(episode, identity) != identity:
            raise ValueError("ES candidates used different observations or constraints")
        per_candidate[number][episode] = bool(row["success"])
    if not expected or any(set(candidate) != expected for candidate in per_candidate):
        raise ValueError("ES population is missing scored episodes")
    return [sum(candidate.values()) / len(expected) for candidate in per_candidate]


def epoch_batches(training, eai_count, rng, *, unique_eai):
    groups = [[i for i, row in enumerate(training) if row["task"] == task]
              for task in sorted({row["task"] for row in training})]
    if not groups or len({len(group) for group in groups}) != 1:
        raise ValueError("paper ES requires balanced VLABench task cohorts")
    draws = [rng.sample(group, len(group)) for group in groups]
    pool = iter(rng.sample(range(eai_count), len(training))) if unique_eai else None
    return [(indices, (rng.sample(range(eai_count), len(indices)) if pool is None else
                       [next(pool) for _ in indices])) for indices in zip(*draws, strict=True)]


def variable_success_cases(rows):
    outcomes = defaultdict(set)
    for row in rows:
        outcomes[row["episode_id"]].add(row["success"])
    return sorted(episode for episode, results in outcomes.items() if len(results) > 1)


def _worker(connection, config, initialization, rows, recipe, device, root):
    try:
        torch.cuda.set_device(device)
        _, (runtime, train_eai, *_) = build_runtime(config, root / "runtime", device)
        planner = load_center(config, initialization, runtime, recipe.parameters, device)
        weights = PlannerWeights(planner, recipe.parameters)
        connection.send((weights.schema, weights.center_signature()))
        while (request := connection.recv()) is not None:
            mode, *args = request
            if mode == "collect":
                indexed, eai_indices, vla_indices = args
                items = [(f"eai/train/{i:03d}", train_eai[i]) for i in eai_indices]
                connection.send(collect(planner, runtime, weights, recipe, indexed, items,
                                        [rows[i] for i in vla_indices]))
            elif mode == "update":
                weights.apply(*args)
                connection.send(weights.center_signature())
            else:
                raise ValueError("unknown ES worker request")
    except Exception:
        connection.send({"error": traceback.format_exc()})
    finally:
        connection.close()


def receive(connection):
    value = connection.recv()
    if isinstance(value, dict) and "error" in value:
        raise RuntimeError(f"ES worker failed\n{value['error']}")
    return value


@contextmanager
def replicas(config, initialization, rows, recipe, devices, root, weights):
    context = multiprocessing.get_context("spawn")
    running = []
    try:
        for index, device in enumerate(devices):
            parent, child = context.Pipe()
            process = context.Process(target=_worker, args=(child, config, initialization, rows, recipe, device,
                                                             root / f"replica_{index + 1}"))
            process.start()
            child.close()
            running.append((parent, process))
        initial_signature = (weights.schema, weights.center_signature())
        for pipe, _ in running:
            if receive(pipe) != initial_signature:
                raise ValueError("ES replicas started with different planner weights")
        yield [pipe for pipe, _ in running]
    finally:
        for pipe, process in running:
            if process.is_alive():
                try:
                    pipe.send(None)
                except (BrokenPipeError, EOFError, OSError):
                    pass
            pipe.close()
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join()


def run(args, config, initialization, rows, contract, command, settings, recipe, devices):
    from . import source_stage2 as stage

    gpu_properties = {device: torch.cuda.get_device_properties(device) for device in devices
                      if torch.device(device).type == "cuda"}
    gpu_types = {(p.major, p.minor, p.multi_processor_count) for p in gpu_properties.values()}
    if len(gpu_types) > 1:
        raise ValueError("ES replicas must use matching CUDA architectures and multiprocessor counts")
    if torch.device(devices[0]).type == "cuda":
        torch.cuda.set_device(devices[0])
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    freeze(root / "settings.json", settings)
    freeze(root / "launch.json", {"devices": {device: str(getattr(p, "uuid", None))
                                             for device, p in gpu_properties.items()}})
    _, (runtime, train_eai, valid_eai, *_) = build_runtime(config, root / "runtime", devices[0])
    if len(valid_eai) != 88:
        raise ValueError("full 88-example EAI validation is required")
    planner = load_center(config, initialization, runtime, recipe.parameters, devices[0])
    weights = PlannerWeights(planner, recipe.parameters)
    parent = {"method": "paper-es-v1", "optimizer_mode": "es", "initial_checkpoint_sha256": initialization["sha256"],
              "parameter_scope": recipe.parameters, "parameter_schema": weights.schema}
    valid = [(f"eai/validation/{i:03d}", item) for i, item in enumerate(valid_eai)]
    training = [row for row in rows if row["split"] == "training"]
    validation = [row for row in rows if row["split"] == "validation"]
    validation_contract = {**contract, "split": "validation"}
    print("[source-stage2-es] Greedy baseline on the ES starting weights", flush=True)
    baseline = stage.validate(planner, runtime, valid, validation, root / "baseline", validation_contract, command)
    repeated = stage.validate(planner, runtime, valid, validation, root / "baseline_repeat", validation_contract, command)
    identify = lambda batch: [(r["episode_id"], r["input_hash"], r["labels"], r["success"]) for r in batch]
    if any(identify(a) != identify(b) for a, b in zip(baseline, repeated, strict=True)):
        raise ValueError("ES starting baseline was not repeatable")
    freeze(root / "baseline_verified.json", {**parent, "center_signature": weights.center_signature()})
    experiment = settings["recipe"]
    rng = random.Random(experiment["seed"])
    epochs = experiment["generations"]
    schedule = [epoch_batches(training, len(train_eai), rng, unique_eai=experiment["unique_eai_per_epoch"])
                for _ in range(epochs)]
    freeze(root / "schedule.json", [{"epoch": epoch,
                                     "batches": [{"vlabench_training": [training[i]["episode_id"] for i in vla],
                                                  "eai_training": [f"eai/train/{i:03d}" for i in eai]}
                                                 for vla, eai in batches]}
                                    for epoch, batches in enumerate(schedule, 1)])
    updates = {"eai": 0, "vlabench": 0}
    cumulative_cases = set()
    applied = 0
    shared_changed = False
    iteration = 0
    with replicas(config, initialization, training, recipe, devices[1:], root, weights) as workers:
        epoch_reports = []
        for generation, batches in enumerate(schedule, 1):
            folder = root / f"generation_{generation}"
            epoch_cases = set()
            for index, (indices, eai_indices) in enumerate(batches):
                iteration += 1
                step = folder / f"step_{index}"
                seeds = recipe.seeds(iteration, experiment["seed"])
                items = [(f"eai/train/{i:03d}", train_eai[i]) for i in eai_indices]
                batch = [training[i] for i in indices]
                indexed = list(enumerate(seeds))
                parts = [indexed[i::len(devices)] for i in range(len(devices))]
                print(f"[source-stage2-es] epoch {generation}/{epochs}, batch {index + 1}/{len(batches)}, "
                      f"iteration {iteration}, population {recipe.population}", flush=True)
                for pipe, part in zip(workers, parts[1:], strict=True):
                    pipe.send(("collect", part, eai_indices, indices))
                eai, traces = collect(planner, runtime, weights, recipe, parts[0], items, batch)
                for pipe in workers:
                    other_eai, other_traces = receive(pipe)
                    eai.extend(other_eai)
                    traces.extend(other_traces)
                eai.sort(key=lambda row: (row["es_candidate"], row["episode_id"]))
                traces.sort(key=lambda trace: (trace[0]["es_candidate"], trace[0]["episode_id"]))
                freeze(step / "eai_rollouts.json", eai)
                vla = stage.score(traces, step / "native", {**contract, "split": "training"}, command)
                eai_scores = candidate_rewards(eai, recipe.population, [identity for identity, _ in items])
                vla_scores = candidate_rewards(vla, recipe.population, [row["episode_id"] for row in batch])
                variable_vla = variable_success_cases(vla)
                epoch_cases.update(variable_vla)
                rewards = [(a + b) / 2 for a, b in zip(eai_scores, vla_scores, strict=True)]
                z, mean, std = recipe.normalize(rewards)
                freeze(step / "es_population.json", {"seeds": seeds, "eai_rewards": eai_scores,
                       "vlabench_rewards": vla_scores, "reward": rewards, "mean": mean, "std": std, "z": z,
                       "eai_variable_success_cases": variable_success_cases(eai),
                       "vlabench_variable_success_cases": variable_vla})
                if std:
                    applied += 1
                    for pipe in workers:
                        pipe.send(("update", seeds, z, recipe.alpha))
                    shared_changed |= weights.apply(seeds, z, recipe.alpha)
                    expected_signature = weights.center_signature()
                    for pipe in workers:
                        if receive(pipe) != expected_signature:
                            raise ValueError("ES replica center diverged after update")
                    updates["eai"] += int(len(set(eai_scores)) > 1)
                    updates["vlabench"] += int(len(set(vla_scores)) > 1)
                freeze(step / "update.json", {"applied": bool(std), "nonzero_reward_variance": bool(std),
                                              "shared_update_seen": shared_changed})
            checkpoint = folder / "planner.pt"
            save_center(checkpoint, planner, runtime, recipe, iteration, sha(root / "settings.json"), parent)
            cumulative_cases.update(epoch_cases)
            if experiment["unique_eai_per_epoch"] or generation == epochs:
                validation_output = root / "final" if generation == epochs else folder / "validation"
                result = stage.qualify(
                    baseline, stage.validate(planner, runtime, valid, validation, validation_output,
                                             validation_contract, command), updates.copy(), optimizer_mode="es"
                )
                if not shared_changed:
                    result["qualified"] = False
                    result["rejections"].append("no_shared_parameter_change")
                result.update(epoch=generation, attempted_iterations=iteration, applied_updates=applied,
                              vlabench_training_episodes=len(training),
                              vlabench_variable_success_cases=sorted(epoch_cases),
                              cumulative_vlabench_variable_success_cases=sorted(cumulative_cases),
                              validation_artifacts=str(validation_output),
                              checkpoint=str(checkpoint.resolve()), checkpoint_sha256=sha(checkpoint))
                freeze(folder / "report.json", result)
                epoch_reports.append(str(folder / "report.json"))
                print(f"[source-stage2-es] epoch {generation} evaluated: "
                      f"EAI={result['eai']['after']['successes']}/{len(valid)} "
                      f"VLABench={result['vlabench']['adapted']['successes']}/{len(validation)}, "
                      f"reward distinguished {len(epoch_cases)}/{len(training)} simulator scenes", flush=True)
    freeze(root / "report.json", {**result, "epoch_reports": epoch_reports, "epochs_completed": epochs})
